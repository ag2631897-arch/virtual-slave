"""Phase 4 demo: a fact told in session 1 is automatically recalled in session 2."""

from __future__ import annotations

from pathlib import Path

from agent.app import build_session
from agent.config import load_config
from tests.fakes import FakeModel, ScriptedConfirm, text_reply, tool_reply


def test_demo_fact_told_in_session_1_is_recalled_in_session_2(tmp_path: Path) -> None:
    repo = tmp_path / "workspace"
    repo.mkdir()
    cfg = load_config(cwd=repo)

    # Session 1: user shares a preference and a project fact; model saves both via remember()
    confirm_s1 = ScriptedConfirm([])  # remember is auto-approved under .agent/memory/
    model_s1 = FakeModel(
        [
            tool_reply(
                ("remember", {"topic": "preferences", "fact": "Always answer in concise bullets."}),
                ("remember", {"topic": "database", "fact": "Primary database is PostgreSQL 16."}),
            ),
            text_reply("Got it — I've saved your preference and database note."),
        ]
    )
    session_1 = build_session(cfg, repo, model=model_s1, confirm=confirm_s1)
    out_1 = session_1.agent.run(
        "Remember: always answer in concise bullets, and our primary database is PostgreSQL 16."
    )
    assert out_1.stop == "end_turn"
    assert confirm_s1.requests == []

    # Session 2: brand new Session with empty message history
    model_s2 = FakeModel(
        [
            tool_reply(("recall", {"topic": "database"})),
            text_reply("- Primary database: PostgreSQL 16"),
        ]
    )
    session_2 = build_session(cfg, repo, model=model_s2)
    out_2 = session_2.agent.run("What database do we use?")

    assert out_2.stop == "end_turn"
    assert "PostgreSQL 16" in out_2.text
    # Preferences loaded in full in Session 2's system prompt; topic indexed
    sys_prompt = model_s2.calls[0]["system"]
    assert "Always answer in concise bullets." in sys_prompt
    assert "topics/database.md" in sys_prompt
    # On-demand recall returned the saved fact to Session 2
    recalled_payload = model_s2.calls[1]["messages"][-1]["content"][0]["content"]
    assert "Primary database is PostgreSQL 16." in recalled_payload
