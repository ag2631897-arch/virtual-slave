"""Tests for context trimming with one-line stubs in Agent loop."""

from __future__ import annotations

from pathlib import Path

from agent.context import ToolContext
from agent.loop import Agent, trim_messages
from agent.permissions import PermissionGate
from agent.registry import Registry
from tests.fakes import FakeModel, text_reply, tool_reply


def test_trim_messages_replaces_oldest_tool_results_and_keeps_recent_6() -> None:
    messages: list[dict] = []
    for idx in range(5):
        messages.append({"role": "user", "content": [{"type": "text", "text": f"turn {idx}"}]})
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"call_{idx}",
                        "name": "read_file",
                        "input": {"path": f"src/file_{idx}.py"},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"call_{idx}",
                        "content": f"BODY_{idx}_" + ("x" * 1000),
                        "is_error": False,
                    }
                ],
            }
        )

    trimmed = trim_messages(messages, budget_chars=3500, keep_recent=6)

    # Full history in RAM is untouched
    assert "BODY_0_" in messages[2]["content"][0]["content"]
    # Oldest tool results became one-line stubs
    old_stub = trimmed[2]["content"][0]["content"]
    assert old_stub.startswith("[omitted: read_file src/file_0.py, ")
    assert old_stub.endswith(" chars]")
    # Latest 6 messages are NEVER touched
    assert trimmed[-6:] == messages[-6:]


def test_agent_keeps_full_ram_history_while_sending_trimmed_context(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    for i in range(4):
        (workdir / f"f{i}.txt").write_text(f"FILE{i}_" + ("a" * 800), encoding="utf-8")

    model = FakeModel(
        [
            tool_reply(("read_file", {"path": "f0.txt"})),
            tool_reply(("read_file", {"path": "f1.txt"})),
            tool_reply(("read_file", {"path": "f2.txt"})),
            tool_reply(("read_file", {"path": "f3.txt"})),
            text_reply("all read"),
        ]
    )
    agent = Agent(
        model=model,
        registry=registry,
        gate=PermissionGate(registry, ctx),
        ctx=ctx,
        system_prompt="SYSTEM_MUST_STAY",
        max_turns=10,
        context_budget_chars=2500,
    )
    outcome = agent.run("read all files")
    assert outcome.stop == "end_turn"

    # Last model call still received the full system prompt and trimmed earliest result
    last_call = model.calls[-1]
    assert last_call["system"] == "SYSTEM_MUST_STAY"
    earliest_sent = last_call["messages"][2]["content"][0]["content"]
    assert earliest_sent.startswith("[omitted: read_file f0.txt, ")
    # Full message in RAM still contains the real file content
    assert "FILE0_" in agent.messages[2]["content"][0]["content"]
