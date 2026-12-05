"""Multi-phase task planning tools: set_plan, update_phase, get_plan (session-only T0)."""

from __future__ import annotations

from agent.context import ToolContext
from agent.plan import VALID_PHASE_STATUSES
from agent.registry import Tier, ToolError, ToolResult, tool


@tool(
    name="set_plan",
    description=(
        "Break a non-trivial project or coding task into ordered, verifiable phases in session "
        "memory. Use at the start of multi-step work before editing code. Marks Phase 1 "
        "in_progress and returns the compact phase checklist."
    ),
    schema={
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "minLength": 1,
                "description": "Concise overall goal for the task or project.",
            },
            "phases": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "description": "Ordered list of implementation phases to execute and verify.",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Short phase title (2-6 words).",
                        },
                        "goal": {
                            "type": "string",
                            "minLength": 1,
                            "description": "What this phase builds and its algorithm target.",
                        },
                        "verify": {
                            "type": "string",
                            "description": "Verification check (tests, analyze_code, lint).",
                        },
                    },
                    "required": ["title", "goal"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["goal", "phases"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def set_plan(ctx: ToolContext, goal: str, phases: list[dict[str, str]]) -> ToolResult:
    try:
        summary = ctx.plan.set_plan(goal, phases)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(summary)


@tool(
    name="update_phase",
    description=(
        "Update one phase's status (pending, in_progress, done, blocked) and brief verification "
        "notes. Call after verifying a phase; marking done auto-advances the next pending phase "
        "and returns the updated checklist."
    ),
    schema={
        "type": "object",
        "properties": {
            "phase_id": {
                "type": "integer",
                "minimum": 1,
                "description": "1-based phase number from set_plan.",
            },
            "status": {
                "type": "string",
                "enum": sorted(VALID_PHASE_STATUSES),
                "description": "New status: pending, in_progress, done, or blocked.",
            },
            "notes": {
                "type": "string",
                "description": "Short evidence of verification, complexity achieved, or blocker.",
            },
        },
        "required": ["phase_id", "status"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def update_phase(
    ctx: ToolContext,
    phase_id: int,
    status: str,
    notes: str = "",
) -> ToolResult:
    try:
        summary = ctx.plan.update_phase(phase_id, status, notes)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(summary)


@tool(
    name="get_plan",
    description=(
        "Return the current multi-phase execution checklist and next active phase. Use when "
        "resuming work or checking remaining phases."
    ),
    schema={
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def get_plan(ctx: ToolContext) -> ToolResult:
    return ToolResult.success(ctx.plan.format_summary())
