"""Tests for permissions.py: decision order, tiers, confirmation, paths, and safety rules."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent.config import load_config
from agent.context import ToolContext
from agent.loop import Agent
from agent.permissions import ConfirmRequest, PermissionGate, deny_all
from agent.registry import Registry, Tier, ToolCall, ToolResult
from tests.fakes import FakeModel, ScriptedConfirm, text_reply, tool_reply

EMPTY_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}
PATH_SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Path."}},
    "required": ["path"],
    "additionalProperties": False,
}


def make_link(link_path: Path, target_dir: Path) -> None:
    """Create a symlink, or an NTFS junction on Windows when symlink privilege is absent."""
    try:
        os.symlink(target_dir, link_path, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str(target_dir), str(link_path))


def make_tier_registry() -> tuple[Registry, list[str]]:
    reg = Registry()
    ran: list[str] = []

    @reg.tool(name="read_it", description="Read test.", schema=PATH_SCHEMA, tier=Tier.T0,
              path_args=("path",))
    def read_it(ctx, path: str) -> str:
        ran.append(f"T0:{path}")
        return "ok"

    @reg.tool(
        name="write_it",
        description="Write test.",
        schema=PATH_SCHEMA,
        tier=Tier.T1,
        path_args=("path",),
        preview=lambda ctx, args: f"+++ {args['path']}",
    )
    def write_it(ctx, path: str) -> str:
        ran.append(f"T1:{path}")
        return "written"

    @reg.tool(name="send_it", description="Send test.", schema=EMPTY_SCHEMA, tier=Tier.T2)
    def send_it(ctx) -> str:
        ran.append("T2")
        return "sent"

    @reg.tool(name="destroy_it", description="Destroy test.", schema=PATH_SCHEMA, tier=Tier.T3,
              path_args=("path",))
    def destroy_it(ctx, path: str) -> str:
        ran.append("T3")
        return "gone"

    return reg, ran


def test_t0_runs_without_prompt(ctx: ToolContext) -> None:
    reg, _ = make_tier_registry()
    confirm = ScriptedConfirm([])
    gate = PermissionGate(reg, ctx, confirm=confirm)
    decision = gate.check(ToolCall(id="1", name="read_it", input={"path": "a.txt"}))
    assert decision.allowed and decision.tier == "T0"
    assert confirm.requests == []


def test_t1_without_confirmation_never_executes(ctx: ToolContext) -> None:
    reg, ran = make_tier_registry()
    gate = PermissionGate(reg, ctx, confirm=deny_all)
    model = FakeModel([tool_reply(("write_it", {"path": "a.txt"})), text_reply("ok")])
    Agent(model=model, registry=reg, gate=gate, ctx=ctx, system_prompt="s", max_turns=3).run("go")
    assert ran == []


@pytest.mark.parametrize("reply", ["n", "", "no", "yes", "maybe", "x"])
def test_anything_other_than_y_or_a_denies(ctx: ToolContext, reply: str) -> None:
    reg, _ = make_tier_registry()
    gate = PermissionGate(reg, ctx, confirm=ScriptedConfirm([reply]))
    decision = gate.check(ToolCall(id="1", name="write_it", input={"path": "a.txt"}))
    assert not decision.allowed


def test_t1_y_approves_once_and_a_approves_exact_pattern_for_session(ctx: ToolContext) -> None:
    reg, _ = make_tier_registry()
    confirm = ScriptedConfirm(["y", "a"])
    gate = PermissionGate(reg, ctx, confirm=confirm)
    call_a = ToolCall(id="1", name="write_it", input={"path": "a.txt"})
    call_b = ToolCall(id="2", name="write_it", input={"path": "b.txt"})

    assert gate.check(call_a).allowed
    assert confirm.requests[0].preview == "+++ a.txt"
    assert confirm.requests[0].allow_always is True
    # Second call with "a" caches call_b for the session
    assert gate.check(call_b).allowed
    assert gate.check(call_b).allowed
    assert len(confirm.requests) == 2  # third check did not re-prompt
    # Different args still prompt
    assert not gate.check(call_a).allowed
    assert len(confirm.requests) == 3


def test_t1_auto_approved_under_memory_dir(ctx: ToolContext) -> None:
    reg, _ = make_tier_registry()
    confirm = ScriptedConfirm([])
    gate = PermissionGate(reg, ctx, confirm=confirm)
    decision = gate.check(
        ToolCall(id="1", name="write_it", input={"path": ".agent/memory/topics/x.md"})
    )
    assert decision.allowed and decision.via == "auto"
    assert confirm.requests == []


def test_t1_auto_approve_edits_allows_non_destructive_in_root(ctx: ToolContext) -> None:
    reg, _ = make_tier_registry()
    confirm = ScriptedConfirm([])
    gate = PermissionGate(reg, ctx, confirm=confirm, auto_approve_edits=True)
    assert gate.check(ToolCall(id="1", name="write_it", input={"path": "a.txt"})).allowed
    assert confirm.requests == []


def test_t2_never_auto_approved_and_never_offers_always(ctx: ToolContext) -> None:
    reg, ran = make_tier_registry()
    confirm = ScriptedConfirm(["a", "y", "n"])
    gate = PermissionGate(reg, ctx, confirm=confirm, auto_approve_edits=True)

    # 'a' is rejected for T2 because allow_always is False
    first = gate.check(ToolCall(id="1", name="send_it", input={}))
    assert not first.allowed
    assert confirm.requests[0].allow_always is False

    # 'y' approves once, then the next call prompts again
    assert gate.check(ToolCall(id="2", name="send_it", input={})).allowed
    assert not gate.check(ToolCall(id="3", name="send_it", input={})).allowed
    assert len(confirm.requests) == 3
    assert ran == []


def test_t3_is_always_denied_without_prompt(ctx: ToolContext) -> None:
    reg, _ = make_tier_registry()
    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(reg, ctx, confirm=confirm, auto_approve_edits=True)
    decision = gate.check(ToolCall(id="1", name="destroy_it", input={"path": "a.txt"}))
    assert not decision.allowed and decision.tier == "T3"
    assert confirm.requests == []


def test_unknown_tool_and_bad_schema_denied_before_prompt(ctx: ToolContext) -> None:
    reg, _ = make_tier_registry()
    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(reg, ctx, confirm=confirm)
    assert not gate.check(ToolCall(id="1", name="ghost", input={})).allowed
    assert not gate.check(ToolCall(id="2", name="write_it", input={"wrong": 1})).allowed
    assert confirm.requests == []


def test_dotdot_escape_denied(ctx: ToolContext) -> None:
    reg, _ = make_tier_registry()
    gate = PermissionGate(reg, ctx, confirm=ScriptedConfirm(["y"]), auto_approve_edits=True)
    decision = gate.check(ToolCall(id="1", name="write_it", input={"path": "../escape.txt"}))
    assert not decision.allowed and "outside the allowed roots" in decision.reason


def test_symlink_escape_denied(ctx: ToolContext, workdir: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    link = workdir / "escape_link"
    make_link(link, outside)

    reg, _ = make_tier_registry()
    gate = PermissionGate(reg, ctx, confirm=ScriptedConfirm(["y"]), auto_approve_edits=True)
    decision = gate.check(
        ToolCall(id="1", name="write_it", input={"path": "escape_link/pwned.txt"})
    )
    assert not decision.allowed and "outside the allowed roots" in decision.reason


@pytest.mark.parametrize(
    "protected",
    [
        ".git/HEAD",
        ".env",
        "~/.ssh/id_rsa",
        "~/.aws/credentials",
        "~/.config/something",
        ".agent/config.toml",
        ".agent/logs/2026-12-05.jsonl",
    ],
)
def test_every_protected_path_denied_for_writes(
    ctx: ToolContext, protected: str
) -> None:
    reg, _ = make_tier_registry()
    gate = PermissionGate(reg, ctx, confirm=ScriptedConfirm(["y"]), auto_approve_edits=True)
    decision = gate.check(ToolCall(id="1", name="write_it", input={"path": protected}))
    assert not decision.allowed
    assert "protected" in decision.reason or "outside the allowed roots" in decision.reason


def test_home_protected_path_denied_even_if_home_is_allowed_root(tmp_path: Path) -> None:
    home = Path.home().resolve()
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(f'allowed_roots = ["{home.as_posix()}"]\n', encoding="utf-8")
    cfg = load_config(cfg_file, cwd=tmp_path)
    ctx = ToolContext(config=cfg, cwd=tmp_path)
    reg, _ = make_tier_registry()
    gate = PermissionGate(reg, ctx, confirm=ScriptedConfirm(["y"]), auto_approve_edits=True)
    for rel in ("~/.ssh/id_rsa", "~/.aws/credentials", "~/.config/app.toml"):
        decision = gate.check(ToolCall(id="1", name="write_it", input={"path": rel}))
        assert not decision.allowed and "protected" in decision.reason


def test_guard_runs_and_denies(ctx: ToolContext) -> None:
    reg = Registry()

    @reg.tool(
        name="guarded",
        description="Guarded tool.",
        schema=EMPTY_SCHEMA,
        tier=Tier.T2,
        guard=lambda c, a: "blocked by guard",
    )
    def guarded(c) -> ToolResult:
        return ToolResult.success("ok")

    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(reg, ctx, confirm=confirm)
    decision = gate.check(ToolCall(id="1", name="guarded", input={}))
    assert not decision.allowed and "blocked by guard" in decision.reason
    assert confirm.requests == []


def test_confirm_request_fields_for_cli(ctx: ToolContext, capsys) -> None:
    from agent.cli import TerminalUI

    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    ui = TerminalUI(input_fn=fake_input)
    req = ConfirmRequest(
        tool="write_file",
        args={"path": "a.txt", "content": "hi"},
        tier="T1",
        preview="+++ b/a.txt\n+hi",
        allow_always=True,
        destructive=False,
    )
    assert ui.confirm(req) == "y"
    out = capsys.readouterr().out
    assert "write_file" in out and "+++ b/a.txt" in out
    assert "[a]" in prompts[0]
