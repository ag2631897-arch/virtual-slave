"""Permission gate. Every tool call goes through check() before it runs.

Decision order (docs/safety.md): unknown tool, schema, paths, tool guard, then risk tier.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agent.context import ToolContext
from agent.paths import check_path, is_within
from agent.registry import Registry, Tier, ToolCall, ToolSpec


@dataclass(frozen=True)
class Decision:
    """Outcome of a permission check. via: policy, auto, session or user."""

    allowed: bool
    reason: str
    tier: str = ""
    via: str = "policy"


@dataclass(frozen=True)
class ConfirmRequest:
    """What the confirmation prompt shows the user."""

    tool: str
    args: dict[str, Any]
    tier: str
    preview: str
    allow_always: bool
    destructive: bool


@dataclass(frozen=True)
class Verdict:
    action: Literal["allow", "ask", "deny"]
    reason: str
    tier: str = ""
    via: str = "policy"
    paths: list[Path] = field(default_factory=list)
    destructive: bool = False


Confirmer = Callable[[ConfirmRequest], str]


def deny_all(request: ConfirmRequest) -> str:
    """Default confirmer for non-interactive use: always answers no."""
    return "n"


def deny(reason: str, tier: str = "", via: str = "policy") -> Decision:
    return Decision(False, reason, tier, via)


def allow(reason: str, tier: str = "", via: str = "policy") -> Decision:
    return Decision(True, reason, tier, via)


class PermissionGate:
    """Implements the decision order in docs/safety.md and asks the user when required."""

    def __init__(
        self,
        registry: Registry,
        ctx: ToolContext,
        confirm: Confirmer = deny_all,
        *,
        auto_approve_edits: bool = False,
    ) -> None:
        self.registry = registry
        self.ctx = ctx
        self.confirm = confirm
        self.auto_approve_edits = auto_approve_edits
        self._session_allowed: set[str] = set()

    def check(self, call: ToolCall) -> Decision:
        """Return allow or deny for a call, prompting the user when the tier requires it."""
        verdict = self.evaluate(call)
        if verdict.action == "allow":
            return allow(verdict.reason, verdict.tier, verdict.via)
        if verdict.action == "deny":
            return deny(verdict.reason, verdict.tier, verdict.via)
        spec = self.registry.get(call.name)
        assert spec is not None  # evaluate() denies unknown tools
        return self._ask(call, spec, verdict)

    def evaluate(self, call: ToolCall) -> Verdict:
        """Decide allow, ask or deny without prompting."""
        spec = self.registry.get(call.name)
        if spec is None:
            return Verdict("deny", f"Unknown tool: {call.name!r}.")
        tier = spec.tier.value
        problem = self.registry.validate(call)
        if problem:
            return Verdict("deny", problem, tier)
        try:
            raw_paths = spec.target_paths(self.ctx, call.input)
            paths = [self.ctx.resolve(raw) for raw in raw_paths]
        except Exception as exc:  # a bad argument must deny, never crash
            return Verdict("deny", f"Could not check paths: {exc}", tier)
        for path in paths:
            reason = check_path(path, self.ctx.config)
            if reason:
                return Verdict("deny", reason, tier)
        if spec.guard is not None:
            try:
                reason = spec.guard(self.ctx, call.input)
            except Exception as exc:
                reason = f"Policy check failed: {exc}"
            if reason:
                return Verdict("deny", reason, tier)
        return self._tier_verdict(call, spec, paths)

    def _tier_verdict(self, call: ToolCall, spec: ToolSpec, paths: list[Path]) -> Verdict:
        tier = spec.tier
        if tier is Tier.T0:
            return Verdict("allow", "read-only tool", tier.value)
        if tier is Tier.T3:
            return Verdict("deny", "T3 (destructive) tools are disabled in v1.", tier.value)
        if tier is Tier.T2:
            return Verdict("ask", "T2 always needs confirmation", tier.value, paths=paths)
        destructive = spec.is_destructive(self.ctx, call.input)
        if not destructive and paths:
            memory_dir = self.ctx.config.memory_dir
            if all(is_within(p, memory_dir) for p in paths):
                return Verdict("allow", "memory path is auto-approved", tier.value, "auto")
            if self.auto_approve_edits or "T1" in self.ctx.config.auto_approve_tiers:
                return Verdict("allow", "T1 edit auto-approved", tier.value, "auto")
        if not destructive and self._key(call) in self._session_allowed:
            return Verdict("allow", "allowed earlier this session", tier.value, "session")
        return Verdict(
            "ask", "T1 needs confirmation", tier.value, paths=paths, destructive=destructive
        )

    def _ask(self, call: ToolCall, spec: ToolSpec, verdict: Verdict) -> Decision:
        tier = verdict.tier
        try:
            preview = spec.preview(self.ctx, call.input) if spec.preview else ""
        except Exception as exc:
            return deny(f"Could not build the confirmation preview: {exc}", tier)
        allow_always = spec.tier is Tier.T1 and not verdict.destructive
        request = ConfirmRequest(
            tool=call.name,
            args=call.input,
            tier=tier,
            preview=preview,
            allow_always=allow_always,
            destructive=verdict.destructive,
        )
        try:
            answer = self.confirm(request).strip().lower()
        except EOFError:
            answer = "n"
        if answer == "y":
            return allow("approved by the user", tier, "user")
        if answer == "a" and allow_always:
            self._session_allowed.add(self._key(call))
            return allow("approved by the user for this session", tier, "user")
        return deny("The user declined this call.", tier, "user")

    @staticmethod
    def _key(call: ToolCall) -> str:
        return f"{call.name}:{json.dumps(call.input, sort_keys=True, ensure_ascii=False)}"


_TIER_RANK: dict[Tier, int] = {Tier.T0: 0, Tier.T1: 1, Tier.T2: 2, Tier.T3: 3}


class CappedGate:
    """Wraps a parent PermissionGate so a sub-agent inherits all rules and cannot raise its tier."""

    def __init__(
        self,
        parent: PermissionGate,
        max_tier: Tier = Tier.T0,
        *,
        disallowed_tools: frozenset[str] = frozenset(),
    ) -> None:
        self.parent = parent
        self.max_tier = max_tier
        self.disallowed_tools = disallowed_tools

    def check(self, call: ToolCall) -> Decision:
        if call.name in self.disallowed_tools:
            return deny(f"Tool {call.name!r} is disabled inside sub-agents.")
        spec = self.parent.registry.get(call.name)
        if spec is None:
            return self.parent.check(call)
        if _TIER_RANK[spec.tier] > _TIER_RANK[self.max_tier]:
            return deny(
                f"Sub-agent cannot run {spec.tier.value} tool {call.name!r} "
                f"(capped at {self.max_tier.value}).",
                spec.tier.value,
            )
        return self.parent.check(call)
