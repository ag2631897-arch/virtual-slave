"""Phase 6 tests: research sub-agent loop isolation, inherited gate, and tier capping."""

from __future__ import annotations

import json
from pathlib import Path

from agent.app import build_session
from agent.config import load_config
from agent.context import ToolContext
from agent.permissions import CappedGate, PermissionGate
from agent.registry import Registry, Tier, ToolCall
from tests.fakes import FakeModel, ScriptedConfirm, text_reply, tool_reply, tool_results


def test_run_research_returns_only_summary_and_logs_subagent_calls(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "notes.txt").write_text(
        "RAW_INTERNAL_DETAIL_LINE\nDecision: ship v1 on Friday.\n", encoding="utf-8"
    )

    # Sequence across parent + sub-agent sharing the FakeModel:
    # 1. Parent asks run_research
    # 2. Sub-agent calls read_file("notes.txt")
    # 3. Sub-agent returns concise summary (omitting RAW_INTERNAL_DETAIL_LINE)
    # 4. Parent answers user using only the summary
    model = FakeModel(
        [
            tool_reply(("run_research", {"question": "When does v1 ship?"})),
            tool_reply(("read_file", {"path": "notes.txt"})),
            text_reply("Summary: v1 ships on Friday (source: notes.txt)."),
            text_reply("Based on research, v1 ships on Friday."),
        ]
    )
    session = build_session(load_config(cwd=repo), repo, model=model)
    outcome = session.agent.run("Check our notes for the v1 ship date.")

    assert outcome.stop == "end_turn"
    assert "Friday" in outcome.text

    # Parent's tool_result received ONLY the summary, never raw intermediate file text
    parent_results = tool_results(model.calls[-1]["messages"])
    assert len(parent_results) == 1
    assert "Summary: v1 ships on Friday" in parent_results[0]["content"]
    assert "RAW_INTERNAL_DETAIL_LINE" not in parent_results[0]["content"]

    # Sub-agent was only offered T0 tools and never run_research
    sub_tool_names = {t["name"] for t in model.calls[1]["tools"]}
    assert "read_file" in sub_tool_names
    assert "write_file" not in sub_tool_names
    assert "run_shell" not in sub_tool_names
    assert "run_research" not in sub_tool_names

    # Audit log captures both main and research entries
    log_files = list(session.ctx.config.log_dir.glob("*.jsonl"))
    assert len(log_files) == 1
    rows = [json.loads(line) for line in log_files[0].read_text(encoding="utf-8").splitlines()]
    assert any(r["agent"] == "research" and r["tool"] == "read_file" for r in rows)
    assert any(r["agent"] == "main" and r["tool"] == "run_research" for r in rows)


def test_capped_gate_inherits_rules_and_cannot_raise_tier(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    (workdir / ".env").write_text("SECRET=1", encoding="utf-8")
    confirm = ScriptedConfirm(["y", "y", "y", "y"])
    parent = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)
    sub_gate = CappedGate(parent, max_tier=Tier.T0, disallowed_tools=frozenset({"run_research"}))

    # T0 allowed inside root
    assert sub_gate.check(ToolCall(id="1", name="read_file", input={"path": "ok.txt"})).allowed
    # Inherits protected_paths and allowed_roots from parent
    assert not sub_gate.check(ToolCall(id="2", name="read_file", input={"path": ".env"})).allowed
    assert not sub_gate.check(
        ToolCall(id="3", name="read_file", input={"path": "../escape.txt"})
    ).allowed
    # Cannot raise tier to T1 or T2 even with auto_approve_edits=True and 'y' confirmer
    t1 = sub_gate.check(
        ToolCall(id="4", name="write_file", input={"path": "x.txt", "content": "nope"})
    )
    assert not t1.allowed and "capped at T0" in t1.reason
    t2 = sub_gate.check(ToolCall(id="5", name="run_shell", input={"command": "echo hi"}))
    assert not t2.allowed and "capped at T0" in t2.reason
    # Cannot recurse into run_research
    rec = sub_gate.check(ToolCall(id="6", name="run_research", input={"question": "loop"}))
    assert not rec.allowed and "disabled inside sub-agents" in rec.reason
    # Never prompted the user
    assert confirm.requests == []


def test_subagent_cannot_write_even_if_model_requests_it(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    model = FakeModel(
        [
            tool_reply(("run_research", {"question": "Try to create hack.txt"})),
            tool_reply(("write_file", {"path": "hack.txt", "content": "bad"})),
            text_reply("Could not write hack.txt because sub-agents are read-only."),
            text_reply("Sub-agent reported write was denied."),
        ]
    )
    session = build_session(
        load_config(cwd=repo),
        repo,
        model=model,
        confirm=ScriptedConfirm(["y", "y"]),
        auto_approve_edits=True,
    )
    outcome = session.agent.run("Research this")
    assert outcome.stop == "end_turn"
    assert not (repo / "hack.txt").exists()


def test_run_research_fails_cleanly_without_runner(
    registry: Registry, ctx: ToolContext
) -> None:
    ctx.subagent_runner = None
    result = registry.run(
        ToolCall(id="1", name="run_research", input={"question": "anything"}), ctx
    )
    assert not result.ok and "not configured" in result.content
