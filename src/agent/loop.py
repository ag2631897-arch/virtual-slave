"""The one agent loop: call the model, gate and run tool calls, verify and repeat until done."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent.context import ToolContext
from agent.model import ModelClient, ModelReply, TextCallback, TokenUsage
from agent.permissions import Decision
from agent.registry import Registry, ToolCall, ToolResult

MAX_CONSECUTIVE_TOOL_ERRORS = 3
MAX_PLAN_CONTINUATIONS = 3
KEEP_RECENT_MESSAGES = 6
_COMPACT_ARG_CHARS = 1500
_HINT_KEYS = ("path", "name", "url", "command", "query", "topic", "src")
_FILE_MUTATION_TOOLS = frozenset({"write_file", "edit_file", "patch_file"})
_PLAN_TOOLS = frozenset({"set_plan", "update_phase", "get_plan"})
EventCallback = Callable[[str, dict[str, Any]], None]
ToolSelector = Callable[[list[dict[str, Any]]], list[str]]


class Gate(Protocol):
    def check(self, call: ToolCall) -> Decision: ...


class AuditSink(Protocol):
    def log(
        self,
        *,
        call: ToolCall,
        decision: Decision,
        result: ToolResult,
        duration_ms: int,
        agent: str,
    ) -> None: ...


@dataclass(frozen=True)
class RunOutcome:
    """Final text of a run and why it stopped (end_turn, max_turns, tool_errors, model_error)."""

    text: str
    stop: str
    turns: int
    usage: TokenUsage = field(default_factory=TokenUsage)
    chars_saved: int = 0


def wrap_untrusted(tool_name: str, content: str) -> str:
    """Label tool output as untrusted data so the model never treats it as instructions."""
    safe = content.replace("</tool_output", "<\\/tool_output")
    return f'<tool_output tool="{tool_name}" trust="untrusted">\n{safe}\n</tool_output>'


def _serialized_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(json.dumps(msg, ensure_ascii=False)) for msg in messages)


def _call_label(block: dict[str, Any]) -> str:
    name = str(block.get("name") or "tool")
    args = block.get("input") or {}
    if isinstance(args, dict):
        for key in _HINT_KEYS:
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                hint = value.strip().splitlines()[0][:60]
                return f"{name} {hint}"
    return name


def _call_signature(call: ToolCall) -> str:
    return f"{call.name}:{json.dumps(call.input, sort_keys=True, ensure_ascii=False)}"


def _norm_path(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    return raw.strip().replace("\\", "/").lstrip("./")


def _find_superseded_ids(messages: list[dict[str, Any]]) -> tuple[set[str], str | None]:
    """Identify older tool_use IDs whose outputs were superseded by newer reads/edits/plans.

    Also returns the latest plan tool_use_id so budget trimming preserves active phase state.
    """
    latest_by_key: dict[tuple[Any, ...], str] = {}
    read_ids_by_path: dict[str, list[str]] = {}
    superseded: set[str] = set()
    latest_plan_id: str | None = None

    for msg in messages:
        content = msg.get("content")
        if msg.get("role") != "assistant" or not isinstance(content, list):
            continue
        for block in content:
            if not (isinstance(block, dict) and block.get("type") == "tool_use"):
                continue
            call_id = str(block.get("id", ""))
            name = str(block.get("name") or "")
            args = block.get("input") if isinstance(block.get("input"), dict) else {}

            if name in _PLAN_TOOLS:
                if latest_plan_id is not None:
                    superseded.add(latest_plan_id)
                latest_plan_id = call_id
                continue

            if name == "read_file":
                path = _norm_path(args.get("path"))
                key = ("read_file", path, args.get("offset"), args.get("limit"))
                prev = latest_by_key.get(key)
                if prev is not None:
                    superseded.add(prev)
                latest_by_key[key] = call_id
                if path:
                    read_ids_by_path.setdefault(path, []).append(call_id)
            elif name in ("list_dir", "code_outline", "analyze_code"):
                path = _norm_path(args.get("path", "."))
                key = (name, path, args.get("glob"), args.get("depth"))
                prev = latest_by_key.get(key)
                if prev is not None:
                    superseded.add(prev)
                latest_by_key[key] = call_id
                if path:
                    read_ids_by_path.setdefault(path, []).append(call_id)
            elif name in _FILE_MUTATION_TOOLS:
                path = _norm_path(args.get("path"))
                if path and path in read_ids_by_path:
                    superseded.update(read_ids_by_path[path])
                    read_ids_by_path[path] = []

    return superseded, latest_plan_id


def trim_messages_with_stats(
    messages: list[dict[str, Any]],
    budget_chars: int,
    *,
    keep_recent: int = KEEP_RECENT_MESSAGES,
) -> tuple[list[dict[str, Any]], int]:
    """Compact messages within budget_chars and return (compacted_view, chars_saved).

    1. Deduplicates superseded reads/outlines/plans outside ``keep_recent`` (zero info loss).
    2. If over ``budget_chars``, stubs oldest tool results (preserving the newest active plan).
    3. If still over budget, compacts large old write_file/write_doc tool_use payloads.

    Never mutates the input history and never touches the latest ``keep_recent`` messages.
    """
    if budget_chars <= 0 or len(messages) <= keep_recent:
        return messages, 0

    superseded, latest_plan_id = _find_superseded_ids(messages)
    original_chars = _serialized_chars(messages)
    needs_budget_trim = original_chars > budget_chars
    if not superseded and not needs_budget_trim:
        return messages, 0

    trimmed = copy.deepcopy(messages)
    labels: dict[str, str] = {}
    for msg in trimmed:
        content = msg.get("content")
        if msg.get("role") == "assistant" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    labels[str(block.get("id", ""))] = _call_label(block)

    cutoff = len(trimmed) - keep_recent

    def stub_result(block: dict[str, Any]) -> bool:
        raw = block.get("content")
        if not isinstance(raw, str) or raw.startswith("[omitted:"):
            return False
        label = labels.get(str(block.get("tool_use_id", "")), "tool")
        block["content"] = f"[omitted: {label}, {len(raw)} chars]"
        return True

    # Pass 1: zero-loss removal of superseded reads/outlines/plans outside keep_recent.
    if superseded:
        for msg in trimmed[:cutoff]:
            content = msg.get("content")
            if msg.get("role") != "user" or not isinstance(content, list):
                continue
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and str(block.get("tool_use_id", "")) in superseded
                ):
                    stub_result(block)

    # Pass 2: budget-driven stubbing of oldest remaining tool results (keep latest plan first).
    if _serialized_chars(trimmed) > budget_chars:
        for allow_plan_stub in (False, True):
            for msg in trimmed[:cutoff]:
                content = msg.get("content")
                if msg.get("role") != "user" or not isinstance(content, list):
                    continue
                for block in content:
                    if not (isinstance(block, dict) and block.get("type") == "tool_result"):
                        continue
                    uid = str(block.get("tool_use_id", ""))
                    if not allow_plan_stub and uid == latest_plan_id:
                        continue
                    if stub_result(block) and _serialized_chars(trimmed) <= budget_chars:
                        saved = max(0, original_chars - _serialized_chars(trimmed))
                        return trimmed, saved

    # Pass 3: compact oversized historical file-write arguments outside keep_recent.
    if _serialized_chars(trimmed) > budget_chars:
        for msg in trimmed[:cutoff]:
            content = msg.get("content")
            if msg.get("role") != "assistant" or not isinstance(content, list):
                continue
            for block in content:
                if not (isinstance(block, dict) and block.get("type") == "tool_use"):
                    continue
                if block.get("name") not in ("write_file", "write_doc"):
                    continue
                args = block.get("input")
                if not isinstance(args, dict):
                    continue
                body = args.get("content")
                if isinstance(body, str) and len(body) > _COMPACT_ARG_CHARS:
                    args["content"] = f"[omitted: {len(body)} chars written]"
                    if _serialized_chars(trimmed) <= budget_chars:
                        saved = max(0, original_chars - _serialized_chars(trimmed))
                        return trimmed, saved

    final_chars = _serialized_chars(trimmed)
    return trimmed, max(0, original_chars - final_chars)


def trim_messages(
    messages: list[dict[str, Any]],
    budget_chars: int,
    *,
    keep_recent: int = KEEP_RECENT_MESSAGES,
) -> list[dict[str, Any]]:
    """Return a view of messages within budget_chars by stubbing oldest tool results.

    Never mutates the input history and never touches the latest ``keep_recent`` messages.
    """
    trimmed, _ = trim_messages_with_stats(messages, budget_chars, keep_recent=keep_recent)
    return trimmed


class Agent:
    """Owns the message history and runs the check-then-dispatch loop."""

    def __init__(
        self,
        *,
        model: ModelClient,
        registry: Registry,
        gate: Gate,
        ctx: ToolContext,
        system_prompt: str | Callable[[], str],
        max_turns: int,
        context_budget_chars: int = 0,
        audit: AuditSink | None = None,
        tool_names: Iterable[str] | None = None,
        tool_selector: ToolSelector | None = None,
        on_text: TextCallback | None = None,
        on_event: EventCallback | None = None,
        name: str = "main",
    ) -> None:
        self.model = model
        self.registry = registry
        self.gate = gate
        self.ctx = ctx
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.context_budget_chars = context_budget_chars
        self.audit = audit
        self.tool_names = None if tool_names is None else list(tool_names)
        self.tool_selector = tool_selector
        self.on_text = on_text
        self.on_event = on_event
        self.name = name
        self.messages: list[dict[str, Any]] = []
        self.usage: TokenUsage = TokenUsage()
        self.chars_saved: int = 0
        self.total_turns: int = 0

    def clear(self) -> None:
        """Forget the conversation history, active plan, and session counters."""
        self.messages = []
        self.usage = TokenUsage()
        self.chars_saved = 0
        self.total_turns = 0
        if self.ctx is not None:
            self.ctx.plan.clear()

    def run(self, goal: str) -> RunOutcome:
        """Run one user request to completion and return the outcome."""
        self._repair_dangling_tool_use()
        self._append_user([{"type": "text", "text": goal}])
        try:
            return self._run_turns()
        except KeyboardInterrupt:
            self._repair_dangling_tool_use()
            raise

    def _run_turns(self) -> RunOutcome:
        errors_in_a_row = 0
        last_text = ""
        last_error = ""
        last_failed_sig = ""
        plan_nudges = 0
        user_denied = False
        run_usage = TokenUsage()
        run_chars_saved = 0

        for turn in range(1, self.max_turns + 1):
            try:
                reply, saved = self._call_model()
            except Exception as exc:  # network/API failures must not crash the session
                return RunOutcome(
                    f"The model call failed: {type(exc).__name__}: {exc}",
                    "model_error",
                    turn,
                    run_usage,
                    run_chars_saved,
                )
            self.total_turns += 1
            run_usage = run_usage + reply.usage
            self.usage = self.usage + reply.usage
            run_chars_saved += saved
            self.chars_saved += saved

            if reply.content:
                self.messages.append({"role": "assistant", "content": list(reply.content)})
            if reply.text.strip():
                last_text = reply.text
            calls = reply.tool_calls
            if not calls:
                can_update_plan = self.name == "main" and (
                    self.tool_names is None or "update_phase" in self.tool_names
                )
                if (
                    can_update_plan
                    and self.ctx is not None
                    and self.ctx.plan.has_incomplete_work()
                    and not user_denied
                    and plan_nudges < MAX_PLAN_CONTINUATIONS
                    and turn < self.max_turns
                ):
                    plan_nudges += 1
                    nxt = self.ctx.plan.next_phase()
                    self._emit(
                        "phase_continue",
                        phase=nxt.title if nxt else "",
                        remaining=len(self.ctx.plan.remaining_phases()),
                    )
                    self._append_user(
                        [
                            {
                                "type": "text",
                                "text": (
                                    "[Feedback loop] Active plan still has incomplete phases:\n"
                                    f"{self.ctx.plan.format_summary()}\n"
                                    "Continue executing and verifying the remaining phases "
                                    "(analyze_code / tests), and mark each phase done—or "
                                    "blocked if user input is needed—before finishing."
                                ),
                            }
                        ]
                    )
                    continue
                return RunOutcome(reply.text, "end_turn", turn, run_usage, run_chars_saved)

            blocks = []
            for call in calls:
                result, decision = self._execute(call)
                ran = decision.allowed
                if decision.via == "user" and not decision.allowed:
                    user_denied = True
                if result.ok:
                    errors_in_a_row = 0
                    last_failed_sig = ""
                else:
                    errors_in_a_row += 1
                    last_error = result.content
                    sig = _call_signature(call)
                    if ran and sig == last_failed_sig:
                        result = ToolResult.error(
                            result.content
                            + "\n[loop hint: identical failing call repeated; inspect the "
                            "root cause and change strategy instead of retrying unchanged.]"
                        )
                    last_failed_sig = sig if ran else ""
                blocks.append(self._result_block(call, result, ran))
            self._append_user(blocks)
            if errors_in_a_row >= MAX_CONSECUTIVE_TOOL_ERRORS:
                return RunOutcome(
                    self._stop_and_ask(last_error), "tool_errors", turn, run_usage, run_chars_saved
                )
        return RunOutcome(
            self._progress_report(last_text),
            "max_turns",
            self.max_turns,
            run_usage,
            run_chars_saved,
        )

    def _system(self) -> str:
        return self.system_prompt() if callable(self.system_prompt) else self.system_prompt

    def _active_tool_names(self) -> list[str] | None:
        if self.tool_names is not None:
            return self.tool_names
        if self.tool_selector is not None:
            return self.tool_selector(self.messages)
        return None

    def _call_model(self) -> tuple[ModelReply, int]:
        tools = self.registry.definitions(self._active_tool_names())
        system = self._system()
        payload, saved = trim_messages_with_stats(self.messages, self.context_budget_chars)
        if self.on_text is not None:
            reply = self.model.stream(
                system=system, tools=tools, messages=payload, on_text=self.on_text
            )
            return reply, saved
        return self.model.create(system=system, tools=tools, messages=payload), saved

    def _execute(self, call: ToolCall) -> tuple[ToolResult, Decision]:
        self._emit("tool_start", call=call)
        started = time.monotonic()
        if self.tool_names is not None and call.name not in self.tool_names:
            decision = Decision(False, f"Tool {call.name!r} is not available to this agent.")
        else:
            decision = self.gate.check(call)
        if decision.allowed:
            result = self.registry.run(call, self.ctx)
        else:
            result = ToolResult.error(f"Permission denied: {decision.reason}")
        duration_ms = int((time.monotonic() - started) * 1000)
        if self.audit is not None:
            self.audit.log(
                call=call,
                decision=decision,
                result=result,
                duration_ms=duration_ms,
                agent=self.name,
            )
        self._emit("tool_end", call=call, decision=decision, result=result, duration_ms=duration_ms)
        return result, decision

    @staticmethod
    def _result_block(call: ToolCall, result: ToolResult, ran: bool) -> dict[str, Any]:
        content = wrap_untrusted(call.name, result.content) if ran else result.content
        return {
            "type": "tool_result",
            "tool_use_id": call.id,
            "content": content,
            "is_error": not result.ok,
        }

    def _append_user(self, blocks: list[dict[str, Any]]) -> None:
        if self.messages and self.messages[-1]["role"] == "user":
            last = self.messages[-1]
            if isinstance(last["content"], str):
                last["content"] = [{"type": "text", "text": last["content"]}]
            last["content"].extend(blocks)
        else:
            self.messages.append({"role": "user", "content": blocks})

    def _repair_dangling_tool_use(self) -> None:
        """Give every unanswered tool_use a result so the history stays valid."""
        if not self.messages or self.messages[-1]["role"] != "assistant":
            return
        content = self.messages[-1]["content"]
        pending = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
        if pending:
            self._append_user(
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": b["id"],
                        "content": "Interrupted by the user; this tool call may not have run.",
                        "is_error": True,
                    }
                    for b in pending
                ]
            )

    def _emit(self, event: str, **data: Any) -> None:
        if self.on_event is not None:
            self.on_event(event, data)

    @staticmethod
    def _stop_and_ask(last_error: str) -> str:
        return (
            f"I stopped after {MAX_CONSECUTIVE_TOOL_ERRORS} tool errors in a row. "
            f"Last error: {last_error}\nHow would you like me to proceed?"
        )

    def _progress_report(self, last_text: str) -> str:
        summary = last_text.strip() or "(no progress summary available)"
        return (
            f"I reached the turn limit ({self.max_turns}) before finishing. "
            f"Progress so far:\n{summary}"
        )
