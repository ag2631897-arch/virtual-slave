"""Registry: registration rules, schema validation, safe execution."""

from __future__ import annotations

import pytest

from agent.registry import (
    MAX_OUTPUT_CHARS,
    Registry,
    Tier,
    ToolCall,
    ToolError,
    ToolResult,
)

SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string", "description": "Text to echo."}},
    "required": ["text"],
    "additionalProperties": False,
}


def make_registry() -> Registry:
    reg = Registry()

    @reg.tool(name="echo", description="Echo the text back.", schema=SCHEMA, tier=Tier.T0)
    def echo(ctx, text: str) -> str:
        return text

    @reg.tool(name="boom", description="Always crashes.", schema=SCHEMA, tier=Tier.T0)
    def boom(ctx, text: str) -> str:
        raise RuntimeError("kaboom")

    @reg.tool(name="refuse", description="Always fails cleanly.", schema=SCHEMA, tier=Tier.T0)
    def refuse(ctx, text: str) -> ToolResult:
        raise ToolError("nope: " + text)

    return reg


def call(name: str, **args) -> ToolCall:
    return ToolCall(id="t1", name=name, input=args)


def test_definitions_have_api_shape() -> None:
    reg = make_registry()
    defs = reg.definitions()
    assert {d["name"] for d in defs} == {"echo", "boom", "refuse"}
    assert defs[0]["input_schema"] == SCHEMA
    assert reg.definitions(["echo"]) == [reg.get("echo").definition()]


def test_duplicate_name_rejected() -> None:
    reg = make_registry()
    with pytest.raises(ValueError, match="already registered"):
        reg.tool(name="echo", description="Again.", schema=SCHEMA, tier=Tier.T0)(lambda ctx: "")


@pytest.mark.parametrize(
    ("name", "description", "schema"),
    [
        ("BadName", "Fine.", SCHEMA),
        ("good_name", "", SCHEMA),
        ("good_name", "word " * 60, SCHEMA),
        ("good_name", "Fine.", {**SCHEMA, "additionalProperties": True}),
        ("good_name", "Fine.", {**SCHEMA, "properties": {"text": {"type": "string"}}}),
        ("good_name", "Fine.", {**SCHEMA, "properties": {"t": {"type": 5, "description": "x"}}}),
    ],
)
def test_bad_definitions_rejected(name: str, description: str, schema: dict) -> None:
    with pytest.raises(ValueError):
        Registry().tool(name=name, description=description, schema=schema, tier=Tier.T0)(
            lambda ctx, text: text
        )


def test_validate_rejects_bad_input() -> None:
    reg = make_registry()
    assert reg.validate(call("echo", text="hi")) is None
    assert "Unknown tool" in reg.validate(call("missing"))
    assert "Invalid input" in reg.validate(call("echo"))
    assert "Invalid input" in reg.validate(call("echo", text=5))
    assert "Invalid input" in reg.validate(call("echo", text="a", extra=1))


def test_run_success_and_errors_never_raise() -> None:
    reg = make_registry()
    assert reg.run(call("echo", text="hi"), ctx=None) == ToolResult(True, "hi")
    unknown = reg.run(call("missing"), ctx=None)
    assert not unknown.ok and "Unknown tool" in unknown.content
    crashed = reg.run(call("boom", text="x"), ctx=None)
    assert not crashed.ok and "kaboom" in crashed.content
    refused = reg.run(call("refuse", text="x"), ctx=None)
    assert refused == ToolResult(False, "nope: x")
    invalid = reg.run(call("echo", text=1), ctx=None)
    assert not invalid.ok


def test_run_truncates_long_output() -> None:
    reg = make_registry()
    result = reg.run(call("echo", text="x" * (MAX_OUTPUT_CHARS + 50)), ctx=None)
    assert result.ok
    assert result.content.startswith("x" * MAX_OUTPUT_CHARS)
    assert "output truncated" in result.content


def test_builtin_tools_follow_definition_rules(registry: Registry) -> None:
    for spec in registry:
        assert spec.schema["additionalProperties"] is False
        assert len(spec.description.split()) < 60
