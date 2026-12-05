"""Phase 3 demo: agent inspects, runs pytest, fixes a bug, and verifies passing tests."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from agent.app import build_session
from agent.config import load_config
from tests.fakes import FakeModel, ScriptedConfirm, text_reply, tool_reply, tool_results

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "sample_repo"


def test_demo_agent_fixes_failing_test_in_sample_repo(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    shutil.copytree(FIXTURE_REPO, repo)

    pytest_cmd = f'"{sys.executable}" -m pytest -q'
    model = FakeModel(
        [
            tool_reply(("list_dir", {"path": "."})),
            tool_reply(
                ("read_file", {"path": "pricing.py"}),
                ("read_file", {"path": "test_pricing.py"}),
            ),
            tool_reply(("run_shell", {"command": pytest_cmd})),
            tool_reply(
                (
                    "edit_file",
                    {
                        "path": "pricing.py",
                        "old": "return round(subtotal * (1 - tax_rate), 2)",
                        "new": "return round(subtotal * (1 + tax_rate), 2)",
                    },
                )
            ),
            tool_reply(("run_shell", {"command": pytest_cmd})),
            text_reply("Fixed total_with_tax to add tax instead of subtracting. Tests now pass."),
        ]
    )
    # 3 confirmations: first pytest (T2), edit_file (T1), second pytest (T2)
    confirm = ScriptedConfirm(["y", "y", "y"])
    session = build_session(load_config(cwd=repo), repo, model=model, confirm=confirm)
    outcome = session.agent.run("Fix the failing test in this repo and verify it passes.")

    assert outcome.stop == "end_turn"
    assert "Tests now pass" in outcome.text
    assert len(confirm.requests) == 3

    # Verify the first pytest failed (Exit code: 1) and the second passed (Exit code: 0)
    results = tool_results(model.calls[-1]["messages"])
    shell_outputs = [r["content"] for r in results if "Exit code:" in r["content"]]
    assert len(shell_outputs) == 2
    assert "Exit code: 1" in shell_outputs[0]
    assert "Exit code: 0" in shell_outputs[1]
    assert "1 passed" in shell_outputs[1]

    # Only pricing.py was modified
    assert "(1 + tax_rate)" in (repo / "pricing.py").read_text(encoding="utf-8")
