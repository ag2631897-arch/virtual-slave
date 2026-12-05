"""Agent loop behaviour with a scripted FakeModel (no network, no API key)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.context import ToolContext
from agent.loop import MAX_CONSECUTIVE_TOOL_ERRORS, Agent
from agent.permissions import Decision
from agent.registry import Registry, Tier, ToolCall
from tests.fakes import FakeModel, text_reply, tool_reply, tool_results

SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string", "description": "Text."}},
    "required": ["text"],
    "additionalProperties": False,
}


class AllowAll:
    def __init__(self) -> None:
        self.checked: list[ToolCall] = []

    def check(self, call: ToolCall) -> Decision:
        self.checked.append(call)
        return Decision(True, "test", "T0")


class DenyAll:
    def check(self, call: ToolCall) -> Decision:
        return Decision(False, "not today", "T1")


@pytest.fixture
def tools() -> tuple[Registry, list[str]]:
    reg = Registry()
    ran: list[str] = []

    @reg.tool(name="echo", description="Echo text.", schema=SCHEMA, tier=Tier.T0)
    def echo(ctx, text: str) -> str:
        ran.append(text)
        return f"echo:{text}"

    @reg.tool(name="fail", description="Always fails.", schema=SCHEMA, tier=Tier.T0)
    def fail(ctx, text: str) -> str:
        ran.append("fail")
        raise RuntimeError("broken tool")

    return reg, ran


def make_agent(model, reg, ctx, gate=None, max_turns=5, **kw) -> Agent:
    return Agent(
        model=model,
        registry=reg,
        gate=gate or AllowAll(),
        ctx=ctx,
        system_prompt="system",
        max_turns=max_turns,
        **kw,
    )


def test_stops_on_end_turn(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    model = FakeModel([text_reply("all done")])
    outcome = make_agent(model, reg, ctx).run("hi")
    assert (outcome.text, outcome.stop, outcome.turns) == ("all done", "end_turn", 1)
    assert model.calls[0]["messages"][0]["content"][0]["text"] == "hi"
    assert {t["name"] for t in model.calls[0]["tools"]} == {"echo", "fail"}


def test_executes_tool_use_and_feeds_back_result(tools, ctx: ToolContext) -> None:
    reg, ran = tools
    gate = AllowAll()
    model = FakeModel([tool_reply(("echo", {"text": "a"})), text_reply("finished")])
    outcome = make_agent(model, reg, ctx, gate=gate).run("go")
    assert outcome.text == "finished"
    assert ran == ["a"]
    assert [c.name for c in gate.checked] == ["echo"]
    results = tool_results(model.calls[1]["messages"])
    tool_use_id = model.calls[1]["messages"][1]["content"][0]["id"]
    assert results[0]["tool_use_id"] == tool_use_id
    assert results[0]["is_error"] is False
    assert 'trust="untrusted"' in results[0]["content"]
    assert "echo:a" in results[0]["content"]


def test_stops_at_max_turns(tools, ctx: ToolContext) -> None:
    reg, ran = tools
    model = FakeModel([tool_reply(("echo", {"text": str(i)}), text="working") for i in range(3)])
    outcome = make_agent(model, reg, ctx, max_turns=3).run("loop forever")
    assert outcome.stop == "max_turns"
    assert "turn limit (3)" in outcome.text
    assert "working" in outcome.text
    assert len(ran) == 3


def test_survives_failing_tool(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    model = FakeModel([tool_reply(("fail", {"text": "x"})), text_reply("recovered")])
    outcome = make_agent(model, reg, ctx).run("try")
    assert outcome.text == "recovered"
    result = tool_results(model.calls[1]["messages"])[0]
    assert result["is_error"] is True
    assert "broken tool" in result["content"]


def test_survives_bad_tool_input_and_unknown_tool(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    model = FakeModel(
        [tool_reply(("echo", {"wrong": 1}), ("nope", {})), text_reply("ok")]
    )
    outcome = make_agent(model, reg, ctx).run("try")
    assert outcome.stop == "end_turn"
    assert all(r["is_error"] for r in tool_results(model.calls[1]["messages"]))


def test_stops_after_consecutive_tool_errors(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    model = FakeModel([tool_reply(("fail", {"text": "x"})) for _ in range(5)])
    outcome = make_agent(model, reg, ctx, max_turns=10).run("try")
    assert outcome.stop == "tool_errors"
    assert outcome.turns == MAX_CONSECUTIVE_TOOL_ERRORS
    assert "How would you like me to proceed" in outcome.text


def test_denied_call_is_not_executed(tools, ctx: ToolContext) -> None:
    reg, ran = tools
    model = FakeModel([tool_reply(("echo", {"text": "a"})), text_reply("ok")])
    make_agent(model, reg, ctx, gate=DenyAll()).run("go")
    assert ran == []
    result = tool_results(model.calls[1]["messages"])[0]
    assert result["is_error"] and "Permission denied: not today" in result["content"]


def test_tool_outside_allowlist_is_denied(tools, ctx: ToolContext) -> None:
    reg, ran = tools
    model = FakeModel([tool_reply(("fail", {"text": "a"})), text_reply("ok")])
    agent = make_agent(model, reg, ctx, tool_names=["echo"])
    agent.run("go")
    assert ran == []
    assert [t["name"] for t in model.calls[0]["tools"]] == ["echo"]


def test_model_error_does_not_crash(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    model = FakeModel([ConnectionError("network down"), text_reply("back")])
    agent = make_agent(model, reg, ctx)
    first = agent.run("hi")
    assert first.stop == "model_error" and "network down" in first.text
    second = agent.run("again")
    assert second.text == "back"
    roles = [m["role"] for m in model.calls[1]["messages"]]
    assert roles == ["user"]


def test_history_persists_and_clear_resets(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    model = FakeModel([text_reply("one"), text_reply("two"), text_reply("three")])
    agent = make_agent(model, reg, ctx)
    agent.run("first")
    agent.run("second")
    assert [m["role"] for m in model.calls[1]["messages"]] == ["user", "assistant", "user"]
    agent.clear()
    agent.run("third")
    assert len(model.calls[2]["messages"]) == 1


def test_interrupt_leaves_valid_history(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    model = FakeModel([tool_reply(("echo", {"text": "a"})), text_reply("after")])

    def on_event(event, data):
        if event == "tool_start":
            raise KeyboardInterrupt

    agent = make_agent(model, reg, ctx, on_event=on_event)
    with pytest.raises(KeyboardInterrupt):
        agent.run("go")
    agent.on_event = None
    agent.run("continue")
    results = tool_results(model.calls[1]["messages"])
    assert results and results[0]["is_error"]


def test_streaming_uses_on_text(tools, ctx: ToolContext) -> None:
    reg, _ = tools
    chunks: list[str] = []
    model = FakeModel([text_reply("streamed")])
    make_agent(model, reg, ctx, on_text=chunks.append).run("hi")
    assert chunks == ["streamed"]


def test_events_report_tool_activity(tools, ctx: ToolContext, tmp_path: Path) -> None:
    reg, _ = tools
    events: list[str] = []
    model = FakeModel([tool_reply(("echo", {"text": "a"})), text_reply("ok")])
    make_agent(model, reg, ctx, on_event=lambda e, d: events.append(e)).run("go")
    assert events == ["tool_start", "tool_end"]
