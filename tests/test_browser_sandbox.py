"""Offline tests for the isolated browser sandbox and its SSRF/domain/T2 safety checks."""

from __future__ import annotations

import socket
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.browser_sandbox import PlaywrightBrowser
from agent.context import ToolContext
from agent.net import UrlBlocked, check_browser_url
from agent.permissions import CappedGate, PermissionGate, deny_all
from agent.registry import Registry, Tier, ToolCall
from tests.fakes import FakeBrowser, ScriptedConfirm


def _public_resolver(host, port, type=0):  # noqa: A002
    if host in ("localhost", "intranet.local"):
        ip = "127.0.0.1" if host == "localhost" else "10.0.0.9"
    else:
        ip = "93.184.216.34"
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]


def test_check_browser_url_blocks_private_and_enforces_domain_allowlist() -> None:
    check_browser_url("https://docs.python.org/3/", resolve=_public_resolver)
    check_browser_url(
        "https://docs.python.org/3/",
        allowed_domains=("python.org",),
        resolve=_public_resolver,
    )
    with pytest.raises(UrlBlocked, match="browser_allowed_domains"):
        check_browser_url(
            "https://evil.example/",
            allowed_domains=("python.org",),
            resolve=_public_resolver,
        )
    with pytest.raises(UrlBlocked):
        check_browser_url("http://127.0.0.1:8080/", resolve=_public_resolver)
    with pytest.raises(UrlBlocked):
        check_browser_url("file:///C:/Windows/win.ini", resolve=_public_resolver)


def test_browser_open_read_screenshot_close_flow(
    registry: Registry,
    ctx: ToolContext,
    browser: FakeBrowser,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("socket.getaddrinfo", _public_resolver)
    gate = PermissionGate(registry, ctx, confirm=deny_all)

    # T0 open allowed for public URL
    open_call = ToolCall(id="1", name="browser_open", input={"url": "https://example.com"})
    assert gate.check(open_call).allowed
    opened = registry.run(open_call, ctx)
    assert opened.ok and "Hello example page." in opened.content
    assert "[0] <button> #go" in opened.content

    # T0 screenshot saves strictly inside .agent/sandbox/screenshots/
    shot_call = ToolCall(id="2", name="browser_screenshot", input={"name": "../escape-attempt"})
    assert gate.check(shot_call).allowed
    shot = registry.run(shot_call, ctx)
    assert shot.ok
    shots = list((workdir / ".agent" / "sandbox" / "screenshots").glob("*.png"))
    assert len(shots) == 1

    # T0 close wipes session
    closed = registry.run(ToolCall(id="3", name="browser_close", input={}), ctx)
    assert closed.ok and browser.closed


def test_browser_open_blocks_private_and_disallowed_domains_at_gate(
    registry: Registry, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("socket.getaddrinfo", _public_resolver)
    ctx.config = replace(ctx.config, browser_allowed_domains=("python.org",))
    gate = PermissionGate(registry, ctx, confirm=ScriptedConfirm(["y"]), auto_approve_edits=True)

    d1 = gate.check(ToolCall(id="1", name="browser_open", input={"url": "http://127.0.0.1/"}))
    assert not d1.allowed and "blocked" in d1.reason.lower()

    d2 = gate.check(ToolCall(id="2", name="browser_open", input={"url": "https://other.com/"}))
    assert not d2.allowed and "browser_allowed_domains" in d2.reason

    d3 = gate.check(ToolCall(id="3", name="browser_open", input={"url": "https://docs.python.org/"}))
    assert d3.allowed


def test_browser_click_and_type_are_t2_never_auto_approved(
    registry: Registry, ctx: ToolContext, browser: FakeBrowser
) -> None:
    browser.open("https://example.com")
    confirm = ScriptedConfirm(["a", "n", "y", "y"])
    gate = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)

    click_call = ToolCall(id="1", name="browser_click", input={"selector": "#go"})
    # 'a' denied on T2, 'n' denied
    assert not gate.check(click_call).allowed
    assert confirm.requests[0].allow_always is False
    assert "https://example.com" in confirm.requests[0].preview
    assert "#go" in confirm.requests[0].preview
    assert not gate.check(click_call).allowed

    # 'y' approves once
    assert gate.check(click_call).allowed
    res = registry.run(click_call, ctx)
    assert res.ok and "Clicked #go" in res.content

    # browser_type also T2 with preview
    type_call = ToolCall(
        id="2",
        name="browser_type",
        input={"selector": "#q", "text": "python", "submit": True},
    )
    assert gate.check(type_call).allowed
    assert "Submit (press Enter): True" in confirm.requests[-1].preview
    typed = registry.run(type_call, ctx)
    assert typed.ok and "Typed python into #q" in typed.content


def test_playwright_route_guard_aborts_ssrf_and_allows_public(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def counting_resolver(host, port, type=0):  # noqa: A002
        nonlocal calls
        calls += 1
        return _public_resolver(host, port, type)

    monkeypatch.setattr("socket.getaddrinfo", counting_resolver)
    pb = PlaywrightBrowser(sandbox_dir=tmp_path / "sandbox", allowed_domains=("example.com",))

    events: list[str] = []

    def make_route(url: str, resource_type: str = "document"):
        return SimpleNamespace(
            request=SimpleNamespace(url=url, resource_type=resource_type),
            continue_=lambda: events.append(f"allow:{url}"),
            abort=lambda reason: events.append(f"abort:{url}:{reason}"),
        )

    pb._route_guard(make_route("https://example.com/page"))
    pb._route_guard(make_route("https://example.com/img.png", "image"))
    pb._route_guard(make_route("data:image/png;base64,AA==", "image"))
    pb._route_guard(make_route("data:text/html,<h1>x</h1>", "document"))
    pb._route_guard(make_route("http://127.0.0.1:9000/admin"))
    pb._route_guard(make_route("https://evil.test/exfil"))
    assert events == [
        "allow:https://example.com/page",
        "allow:https://example.com/img.png",
        "allow:data:image/png;base64,AA==",
        "abort:data:text/html,<h1>x</h1>:blockedbyclient",
        "abort:http://127.0.0.1:9000/admin:blockedbyclient",
        "abort:https://evil.test/exfil:blockedbyclient",
    ]
    # Second request to example.com reused the cached DNS decision
    assert calls == 2


def test_subagent_cannot_click_or_type_in_browser(
    registry: Registry, ctx: ToolContext
) -> None:
    parent = PermissionGate(
        registry, ctx, confirm=ScriptedConfirm(["y", "y"]), auto_approve_edits=True
    )
    sub = CappedGate(parent, max_tier=Tier.T0)
    assert not sub.check(ToolCall(id="1", name="browser_click", input={"selector": "#x"})).allowed
    assert not sub.check(
        ToolCall(id="2", name="browser_type", input={"selector": "#x", "text": "hi"})
    ).allowed
