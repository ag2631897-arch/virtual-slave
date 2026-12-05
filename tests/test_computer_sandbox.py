"""Offline tests for the hardened Docker computer sandbox and its T2 confirmation rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.app import build_session
from agent.computer_sandbox import ComputerSandboxError, build_docker_run_args
from agent.config import ConfigError, load_config
from agent.context import ToolContext
from agent.permissions import CappedGate, PermissionGate
from agent.registry import Registry, Tier, ToolCall
from tests.fakes import FakeBrowser, FakeComputer, FakeModel, ScriptedConfirm


def test_build_docker_run_args_enforces_hardening_and_isolated_mount(tmp_path: Path) -> None:
    ws = tmp_path / ".agent" / "sandbox" / "workspace"
    args = build_docker_run_args(
        container_name="vslave-test",
        image="virtual-slave-sandbox:latest",
        workspace_dir=ws,
        network="none",
    )
    assert "--rm" in args
    assert "--cap-drop=ALL" in args
    assert "--security-opt=no-new-privileges" in args
    assert "--memory=2g" in args
    assert "--cpus=2" in args
    assert "--pids-limit=256" in args
    assert "--network=none" in args
    assert f"{ws.resolve()}:/workspace:rw" in args

    with pytest.raises(ComputerSandboxError, match="Disallowed sandbox network"):
        build_docker_run_args(
            container_name="bad",
            image="img",
            workspace_dir=ws,
            network="host",
        )


def test_config_rejects_host_sandbox_network(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('sandbox_network = "host"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="sandbox_network"):
        load_config(cfg_file, cwd=tmp_path)


def test_sandbox_lifecycle_and_t2_confirmation(
    registry: Registry, ctx: ToolContext, computer: FakeComputer, workdir: Path
) -> None:
    # Cannot screenshot before start
    early = registry.run(ToolCall(id="0", name="sandbox_screenshot", input={}), ctx)
    assert not early.ok and "not running" in early.content

    confirm = ScriptedConfirm(["a", "y", "y", "y", "y", "y"])
    gate = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)

    # sandbox_start is T2: 'a' rejected, 'y' allowed
    start_call = ToolCall(id="1", name="sandbox_start", input={})
    assert not gate.check(start_call).allowed
    assert confirm.requests[0].allow_always is False
    assert "--cap-drop=ALL" in confirm.requests[0].preview
    assert gate.check(start_call).allowed
    assert registry.run(start_call, ctx).ok and computer.running

    # sandbox_exec is T2
    exec_call = ToolCall(id="2", name="sandbox_exec", input={"command": "python3 --version"})
    assert gate.check(exec_call).allowed
    out = registry.run(exec_call, ctx)
    assert out.ok and "ran: python3 --version" in out.content

    # sandbox_screenshot is T0 and saves strictly under .agent/sandbox/screenshots/
    shot_call = ToolCall(id="3", name="sandbox_screenshot", input={"name": "desktop"})
    assert gate.check(shot_call).allowed
    shot = registry.run(shot_call, ctx)
    assert shot.ok
    assert len(list((workdir / ".agent" / "sandbox" / "screenshots").glob("*.png"))) == 1

    # sandbox_click, sandbox_type, sandbox_key are all T2
    click_call = ToolCall(id="4", name="sandbox_click", input={"x": 100, "y": 200})
    assert gate.check(click_call).allowed and registry.run(click_call, ctx).ok

    type_call = ToolCall(
        id="5", name="sandbox_type", input={"text": "hello", "press_enter": True}
    )
    assert gate.check(type_call).allowed and registry.run(type_call, ctx).ok

    key_call = ToolCall(id="6", name="sandbox_key", input={"keys": "ctrl+l"})
    assert gate.check(key_call).allowed and registry.run(key_call, ctx).ok

    # sandbox_stop is T0
    stop_call = ToolCall(id="7", name="sandbox_stop", input={})
    assert gate.check(stop_call).allowed
    assert registry.run(stop_call, ctx).ok and not computer.running


def test_subagent_cannot_control_computer_sandbox(
    registry: Registry, ctx: ToolContext
) -> None:
    parent = PermissionGate(
        registry, ctx, confirm=ScriptedConfirm(["y"] * 5), auto_approve_edits=True
    )
    sub = CappedGate(parent, max_tier=Tier.T0)
    for name, args in [
        ("sandbox_start", {}),
        ("sandbox_exec", {"command": "id"}),
        ("sandbox_click", {"x": 10, "y": 10}),
        ("sandbox_type", {"text": "hi"}),
        ("sandbox_key", {"keys": "Return"}),
    ]:
        assert not sub.check(ToolCall(id="1", name=name, input=args)).allowed


def test_session_close_tears_down_browser_and_sandbox(tmp_path: Path) -> None:
    browser = FakeBrowser()
    computer = FakeComputer()
    browser.open("https://example.com")
    computer.start()

    session = build_session(
        load_config(cwd=tmp_path),
        tmp_path,
        model=FakeModel([]),
        browser=browser,
        computer=computer,
    )
    session.close()
    assert browser.closed
    assert not computer.running
