"""Research sub-agent tool: runs the shared agent loop read-only and returns only a summary."""

from __future__ import annotations

from agent.context import ToolContext
from agent.registry import Tier, ToolError, ToolResult, tool

DEFAULT_SUBAGENT_TURNS = 8


@tool(
    name="run_research",
    description=(
        "Delegate a multi-step read-only research question to an isolated sub-agent loop "
        "that can search and read files, docs, memory and the web, and returns only a "
        "concise summary with citations. Inherits the permission gate and is capped at T0."
    ),
    schema={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "minLength": 1,
                "description": "Self-contained research question for the sub-agent to investigate.",
            },
            "max_turns": {
                "type": "integer",
                "minimum": 1,
                "maximum": 15,
                "description": f"Turn cap for the sub-agent (default {DEFAULT_SUBAGENT_TURNS}).",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def run_research(
    ctx: ToolContext,
    question: str,
    max_turns: int = DEFAULT_SUBAGENT_TURNS,
) -> ToolResult:
    if ctx.subagent_runner is None:
        raise ToolError("Sub-agent runner is not configured in this session.")
    summary = ctx.subagent_runner(question, max_turns)
    if not summary.strip():
        raise ToolError("Research sub-agent finished without returning a summary.")
    return ToolResult.success(summary)
