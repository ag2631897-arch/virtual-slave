"""Multi-model parallel ensemble: query N models concurrently, pick the best or merge best parts."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from agent.model import Messages, ModelClient, ModelReply, TextCallback, TokenUsage
from agent.registry import ToolCall

VALID_ENSEMBLE_MODES: frozenset[str] = frozenset({"synthesize", "best"})
_CODE_WRITE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "patch_file"})
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_WINNER_NUM_RE = re.compile(r"\b(\d+)\b")

_JUDGE_SYSTEM = (
    "You are an impartial principal software engineer judging responses from multiple AI models. "
    "Evaluate correctness, algorithmic time/space complexity, edge-case safety, clarity, and "
    "direct usefulness. Reply ONLY with compact JSON: "
    '{"winner": <1-based candidate number>, "reason": "<under 15 words>"}.'
)

_SYNTHESIZE_TEXT_SYSTEM = (
    "You are a principal software and backend engineer synthesizing outputs from multiple AI "
    "models into ONE superior response.\n"
    "Rules:\n"
    "- Compare every candidate for correctness, optimal time/space complexity (O(...)), edge "
    "cases, security, and clarity.\n"
    "- Choose the strongest overall foundation and merge in the best algorithms, edge-case "
    "guards, fixes, and clearer details from the other candidates.\n"
    "- Output ONLY the final unified response directly answering the user. Do not mention "
    "candidates, voting, or meta-commentary about combining models unless explicitly asked."
)

_SYNTHESIZE_TOOL_SYSTEM = (
    "You are a principal software and backend engineer merging proposed tool calls from multiple "
    "AI models into the single best tool call(s).\n"
    "Rules:\n"
    "- Compare the proposed code/edits across all candidates for correctness, optimal time/space "
    "complexity, edge-case handling, type safety, and security.\n"
    "- Combine the best algorithm and cleanest fixes from every candidate into ONE optimal tool "
    "call (or minimal batch of tool calls) using the provided tool definitions.\n"
    "- Always emit valid tool calls matching the tool schemas."
)


@dataclass(frozen=True)
class ModelMember:
    """One participating model client in an ensemble."""

    label: str
    client: ModelClient


@dataclass(frozen=True)
class CandidateResult:
    """Outcome of querying one member model during an ensemble round."""

    label: str
    reply: ModelReply | None = None
    error: str = ""
    duration_ms: int = 0


@dataclass(frozen=True)
class EnsembleRound:
    """Summary of one completed multi-model round."""

    mode: str
    decision: str  # "synthesized" | "winner" | "consensus" | "single_survivor" | "fallback"
    judge_label: str
    winner_label: str
    reason: str
    candidates: tuple[CandidateResult, ...]
    judge_usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def ok_count(self) -> int:
        return sum(1 for c in self.candidates if c.reply is not None)

    @property
    def total_count(self) -> int:
        return len(self.candidates)


RoundCallback = Callable[[EnsembleRound], None]


def _extract_latest_user_context(messages: Messages, limit: int = 4000) -> str:
    """Extract the most recent user prompt (plus brief recent tool context) for the judge."""
    latest_text = ""
    recent_tool_snippets: list[str] = []
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            if not latest_text:
                latest_text = content.strip()
                break
        elif isinstance(content, list):
            texts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text" and str(block.get("text", "")).strip():
                    texts.append(str(block["text"]).strip())
                elif kind == "tool_result" and len(recent_tool_snippets) < 3:
                    snippet = str(block.get("content", "")).strip()[:600]
                    if snippet:
                        recent_tool_snippets.append(snippet)
            if texts and not latest_text:
                latest_text = "\n".join(texts)
                break
    parts: list[str] = []
    if latest_text:
        parts.append(f"User request:\n{latest_text[:limit]}")
    if recent_tool_snippets:
        joined = "\n---\n".join(reversed(recent_tool_snippets))
        parts.append(f"Recent tool output context:\n{joined[:2000]}")
    return "\n\n".join(parts) if parts else "(continue the current engineering task)"


def _tool_signature(calls: list[ToolCall]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (c.name, json.dumps(c.input, sort_keys=True, ensure_ascii=False)) for c in calls
    )


def _format_tool_calls(calls: list[ToolCall], arg_limit: int = 3500) -> str:
    lines: list[str] = []
    for tc in calls:
        raw_args = json.dumps(tc.input, indent=2, ensure_ascii=False)
        if len(raw_args) > arg_limit:
            raw_args = raw_args[:arg_limit] + "\n... [truncated]"
        lines.append(f"Tool call: {tc.name}\nArguments:\n{raw_args}")
    return "\n\n".join(lines)


def _format_candidate(idx: int, cand: CandidateResult, *, arg_limit: int = 3500) -> str:
    assert cand.reply is not None
    parts = [f"=== Candidate {idx} [{cand.label}] ==="]
    text = cand.reply.text.strip()
    if text:
        parts.append(text)
    calls = cand.reply.tool_calls
    if calls:
        parts.append(_format_tool_calls(calls, arg_limit=arg_limit))
    if not text and not calls:
        parts.append("(empty response)")
    return "\n".join(parts)


def _parse_winner_verdict(raw: str, count: int) -> tuple[int, str]:
    """Parse 1-based winner index and reason from judge output; safely defaults to 1."""
    cleaned = raw.strip()
    for match in _JSON_OBJECT_RE.finditer(cleaned):
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "winner" in data:
            try:
                idx = int(data["winner"])
            except (TypeError, ValueError):
                continue
            if 1 <= idx <= count:
                reason = str(data.get("reason") or "").strip()[:120]
                return idx, reason
    num = _WINNER_NUM_RE.search(cleaned)
    if num:
        idx = int(num.group(1))
        if 1 <= idx <= count:
            return idx, cleaned[:100]
    return 1, "defaulted to primary candidate"


def _has_code_write_calls(candidates: list[CandidateResult]) -> bool:
    write_cands = sum(
        1
        for c in candidates
        if c.reply is not None
        and any(tc.name in _CODE_WRITE_TOOLS for tc in c.reply.tool_calls)
    )
    return write_cands >= 2


class EnsembleModel:
    """ModelClient that queries N models concurrently and picks or merges the best output."""

    provider_name = "ensemble"

    def __init__(
        self,
        members: Sequence[ModelMember],
        *,
        mode: str = "synthesize",
        judge: ModelMember | None = None,
        on_round: RoundCallback | None = None,
    ) -> None:
        if len(members) < 1:
            raise ValueError("EnsembleModel requires at least 1 member model.")
        if mode not in VALID_ENSEMBLE_MODES:
            allowed = ", ".join(sorted(VALID_ENSEMBLE_MODES))
            raise ValueError(f"Unknown ensemble mode {mode!r}; choose from: {allowed}.")
        self.members: list[ModelMember] = list(members)
        self.mode: str = mode
        self.judge: ModelMember = judge if judge is not None else self.members[0]
        self.on_round = on_round
        self.last_round: EnsembleRound | None = None
        self.rounds: int = 0
        self.consensus_skips: int = 0
        self.syntheses: int = 0
        self.wins_by_model: Counter[str] = Counter()
        self.failures_by_model: Counter[str] = Counter()

    @property
    def model(self) -> str:
        """Compact display string of active ensemble members and mode."""
        labels = [m.label for m in self.members]
        summary = " + ".join(labels[:3])
        if len(labels) > 3:
            summary += f" (+{len(labels) - 3})"
        return f"{summary} [{self.mode}]"

    def create(self, *, system: str, tools: Messages, messages: Messages) -> ModelReply:
        return self._run_round(system=system, tools=tools, messages=messages, on_text=None)

    def stream(
        self, *, system: str, tools: Messages, messages: Messages, on_text: TextCallback
    ) -> ModelReply:
        return self._run_round(system=system, tools=tools, messages=messages, on_text=on_text)

    def _query_all(
        self, *, system: str, tools: Messages, messages: Messages
    ) -> list[CandidateResult]:
        if len(self.members) == 1:
            return [self._query_one(self.members[0], system=system, tools=tools, messages=messages)]

        ordered: list[CandidateResult | None] = [None] * len(self.members)
        with ThreadPoolExecutor(max_workers=len(self.members)) as pool:
            future_map = {
                pool.submit(
                    self._query_one, member, system=system, tools=tools, messages=messages
                ): idx
                for idx, member in enumerate(self.members)
            }
            for fut in as_completed(future_map):
                idx = future_map[fut]
                ordered[idx] = fut.result()
        return [item for item in ordered if item is not None]

    def _query_one(
        self,
        member: ModelMember,
        *,
        system: str,
        tools: Messages,
        messages: Messages,
    ) -> CandidateResult:
        started = time.monotonic()
        try:
            reply = member.client.create(system=system, tools=tools, messages=messages)
            duration_ms = int((time.monotonic() - started) * 1000)
            return CandidateResult(label=member.label, reply=reply, duration_ms=duration_ms)
        except Exception as exc:
            duration_ms = int((time.monotonic() - started) * 1000)
            self.failures_by_model[member.label] += 1
            return CandidateResult(
                label=member.label,
                reply=None,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=duration_ms,
            )

    def _record_round(self, info: EnsembleRound) -> None:
        self.last_round = info
        self.rounds += 1
        if self.on_round is not None:
            self.on_round(info)

    def _emit_if_streaming(self, text: str, on_text: TextCallback | None) -> None:
        if on_text is not None and text:
            on_text(text)

    def _run_round(
        self,
        *,
        system: str,
        tools: Messages,
        messages: Messages,
        on_text: TextCallback | None,
    ) -> ModelReply:
        candidates = self._query_all(system=system, tools=tools, messages=messages)
        healthy = [c for c in candidates if c.reply is not None]
        if not healthy:
            details = "; ".join(f"{c.label}: {c.error}" for c in candidates)
            raise RuntimeError(f"All ensemble models failed ({details}).")

        total_usage = TokenUsage()
        for cand in healthy:
            assert cand.reply is not None
            total_usage = total_usage + cand.reply.usage

        # Fast path 1: only 1 healthy candidate -> skip judge completely.
        if len(healthy) == 1:
            only = healthy[0]
            assert only.reply is not None
            self.wins_by_model[only.label] += 1
            self._emit_if_streaming(only.reply.text, on_text)
            self._record_round(
                EnsembleRound(
                    mode=self.mode,
                    decision="single_survivor",
                    judge_label=self.judge.label,
                    winner_label=only.label,
                    reason="only healthy response",
                    candidates=tuple(candidates),
                )
            )
            return ModelReply(
                content=only.reply.content,
                stop_reason=only.reply.stop_reason,
                usage=total_usage,
            )

        tool_candidates = [c for c in healthy if c.reply is not None and c.reply.tool_calls]

        # Branch A: Pure text responses (no tool calls).
        if not tool_candidates:
            return self._resolve_text_round(
                all_candidates=candidates,
                healthy=healthy,
                messages=messages,
                total_usage=total_usage,
                on_text=on_text,
            )

        # Branch B: At least one candidate requested tool_use.
        return self._resolve_tool_round(
            all_candidates=candidates,
            healthy=healthy,
            tool_candidates=tool_candidates,
            tools=tools,
            messages=messages,
            total_usage=total_usage,
            on_text=on_text,
        )

    def _resolve_text_round(
        self,
        *,
        all_candidates: list[CandidateResult],
        healthy: list[CandidateResult],
        messages: Messages,
        total_usage: TokenUsage,
        on_text: TextCallback | None,
    ) -> ModelReply:
        # Fast path 2: identical text across all healthy models -> skip judge.
        unique_texts = {c.reply.text.strip() for c in healthy if c.reply is not None}
        if len(unique_texts) == 1:
            first = healthy[0]
            assert first.reply is not None
            self.consensus_skips += 1
            self.wins_by_model[first.label] += 1
            self._emit_if_streaming(first.reply.text, on_text)
            self._record_round(
                EnsembleRound(
                    mode=self.mode,
                    decision="consensus",
                    judge_label=self.judge.label,
                    winner_label=first.label,
                    reason="all models agreed",
                    candidates=tuple(all_candidates),
                )
            )
            return ModelReply(
                content=first.reply.content,
                stop_reason=first.reply.stop_reason,
                usage=total_usage,
            )

        context_text = _extract_latest_user_context(messages)
        if self.mode == "synthesize":
            return self._synthesize_text(
                all_candidates=all_candidates,
                healthy=healthy,
                context_text=context_text,
                total_usage=total_usage,
                on_text=on_text,
            )

        return self._pick_best_candidate(
            all_candidates=all_candidates,
            healthy=healthy,
            context_text=context_text,
            total_usage=total_usage,
            on_text=on_text,
        )

    def _resolve_tool_round(
        self,
        *,
        all_candidates: list[CandidateResult],
        healthy: list[CandidateResult],
        tool_candidates: list[CandidateResult],
        tools: Messages,
        messages: Messages,
        total_usage: TokenUsage,
        on_text: TextCallback | None,
    ) -> ModelReply:
        # Fast path 3: majority consensus on exact tool call(s) -> skip judge.
        sig_counts: Counter[tuple[tuple[str, str], ...]] = Counter()
        sig_first: dict[tuple[tuple[str, str], ...], CandidateResult] = {}
        for cand in tool_candidates:
            assert cand.reply is not None
            sig = _tool_signature(cand.reply.tool_calls)
            sig_counts[sig] += 1
            sig_first.setdefault(sig, cand)
        top_sig, top_count = sig_counts.most_common(1)[0]
        needed = (len(healthy) // 2) + 1
        if top_count >= needed and top_count >= 2:
            chosen = sig_first[top_sig]
            assert chosen.reply is not None
            self.consensus_skips += 1
            self.wins_by_model[chosen.label] += 1
            self._emit_if_streaming(chosen.reply.text, on_text)
            self._record_round(
                EnsembleRound(
                    mode=self.mode,
                    decision="consensus",
                    judge_label=self.judge.label,
                    winner_label=chosen.label,
                    reason=f"{top_count}/{len(healthy)} models agreed on tool call",
                    candidates=tuple(all_candidates),
                )
            )
            return ModelReply(
                content=chosen.reply.content,
                stop_reason=chosen.reply.stop_reason,
                usage=total_usage,
            )

        context_text = _extract_latest_user_context(messages)

        # In synthesize mode, when multiple models propose code writes/patches,
        # let the synthesizer merge the best algorithm & edge cases into one tool call.
        if self.mode == "synthesize" and tools and _has_code_write_calls(tool_candidates):
            merged = self._synthesize_code_tools(
                all_candidates=all_candidates,
                healthy=healthy,
                tools=tools,
                context_text=context_text,
                total_usage=total_usage,
                on_text=on_text,
            )
            if merged is not None:
                return merged

        # Otherwise run a tiny low-token judge vote to pick the sharpest candidate.
        return self._pick_best_candidate(
            all_candidates=all_candidates,
            healthy=healthy,
            context_text=context_text,
            total_usage=total_usage,
            on_text=on_text,
        )

    def _synthesize_text(
        self,
        *,
        all_candidates: list[CandidateResult],
        healthy: list[CandidateResult],
        context_text: str,
        total_usage: TokenUsage,
        on_text: TextCallback | None,
    ) -> ModelReply:
        joined = "\n\n".join(_format_candidate(i, c) for i, c in enumerate(healthy, start=1))
        prompt = (
            f"{context_text}\n\n"
            f"Candidate responses from {len(healthy)} models:\n\n"
            f"{joined}\n\n"
            "Synthesize the single best unified response combining the strongest parts from all "
            "candidates."
        )
        synth_msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        try:
            if on_text is not None:
                synth_reply = self.judge.client.stream(
                    system=_SYNTHESIZE_TEXT_SYSTEM,
                    tools=[],
                    messages=synth_msgs,
                    on_text=on_text,
                )
            else:
                synth_reply = self.judge.client.create(
                    system=_SYNTHESIZE_TEXT_SYSTEM,
                    tools=[],
                    messages=synth_msgs,
                )
        except Exception as exc:
            fallback = healthy[0]
            assert fallback.reply is not None
            self.wins_by_model[fallback.label] += 1
            self._emit_if_streaming(fallback.reply.text, on_text)
            self._record_round(
                EnsembleRound(
                    mode=self.mode,
                    decision="fallback",
                    judge_label=self.judge.label,
                    winner_label=fallback.label,
                    reason=f"synthesizer failed: {type(exc).__name__}",
                    candidates=tuple(all_candidates),
                )
            )
            return ModelReply(
                content=fallback.reply.content,
                stop_reason=fallback.reply.stop_reason,
                usage=total_usage,
            )

        if not synth_reply.text.strip():
            fallback = healthy[0]
            assert fallback.reply is not None
            self.wins_by_model[fallback.label] += 1
            self._emit_if_streaming(fallback.reply.text, on_text)
            self._record_round(
                EnsembleRound(
                    mode=self.mode,
                    decision="fallback",
                    judge_label=self.judge.label,
                    winner_label=fallback.label,
                    reason="synthesizer returned empty text",
                    candidates=tuple(all_candidates),
                    judge_usage=synth_reply.usage,
                )
            )
            return ModelReply(
                content=fallback.reply.content,
                stop_reason=fallback.reply.stop_reason,
                usage=total_usage + synth_reply.usage,
            )

        self.syntheses += 1
        self._record_round(
            EnsembleRound(
                mode=self.mode,
                decision="synthesized",
                judge_label=self.judge.label,
                winner_label="synthesized",
                reason=f"merged best parts from {len(healthy)} models",
                candidates=tuple(all_candidates),
                judge_usage=synth_reply.usage,
            )
        )
        return ModelReply(
            content=[{"type": "text", "text": synth_reply.text}],
            stop_reason="end_turn",
            usage=total_usage + synth_reply.usage,
        )

    def _synthesize_code_tools(
        self,
        *,
        all_candidates: list[CandidateResult],
        healthy: list[CandidateResult],
        tools: Messages,
        context_text: str,
        total_usage: TokenUsage,
        on_text: TextCallback | None,
    ) -> ModelReply | None:
        joined = "\n\n".join(
            _format_candidate(i, c, arg_limit=6000) for i, c in enumerate(healthy, start=1)
        )
        prompt = (
            f"{context_text}\n\n"
            f"Proposed tool actions from {len(healthy)} models:\n\n"
            f"{joined}\n\n"
            "Emit the single best synthesized tool call(s) combining the most optimal algorithm, "
            "cleanest structure, and best edge-case handling across all candidates."
        )
        synth_msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        try:
            synth_reply = self.judge.client.create(
                system=_SYNTHESIZE_TOOL_SYSTEM,
                tools=tools,
                messages=synth_msgs,
            )
        except Exception:
            return None
        if not synth_reply.tool_calls:
            return None

        self.syntheses += 1
        self._emit_if_streaming(synth_reply.text, on_text)
        self._record_round(
            EnsembleRound(
                mode=self.mode,
                decision="synthesized",
                judge_label=self.judge.label,
                winner_label="synthesized",
                reason=f"synthesized optimal code edit from {len(healthy)} models",
                candidates=tuple(all_candidates),
                judge_usage=synth_reply.usage,
            )
        )
        return ModelReply(
            content=synth_reply.content,
            stop_reason="tool_use",
            usage=total_usage + synth_reply.usage,
        )

    def _pick_best_candidate(
        self,
        *,
        all_candidates: list[CandidateResult],
        healthy: list[CandidateResult],
        context_text: str,
        total_usage: TokenUsage,
        on_text: TextCallback | None,
    ) -> ModelReply:
        joined = "\n\n".join(
            _format_candidate(i, c, arg_limit=2500) for i, c in enumerate(healthy, start=1)
        )
        prompt = (
            f"{context_text}\n\n"
            f"Candidates ({len(healthy)}):\n\n"
            f"{joined}\n\n"
            "Pick the single best candidate. Respond ONLY with JSON: "
            '{"winner": <int>, "reason": "..."}'
        )
        judge_msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        judge_usage = TokenUsage()
        try:
            verdict_reply = self.judge.client.create(
                system=_JUDGE_SYSTEM,
                tools=[],
                messages=judge_msgs,
            )
            judge_usage = verdict_reply.usage
            winner_idx, reason = _parse_winner_verdict(verdict_reply.text, len(healthy))
            decision = "winner"
        except Exception as exc:
            winner_idx = 1
            reason = f"judge failed ({type(exc).__name__}); used primary"
            decision = "fallback"

        winner = healthy[winner_idx - 1]
        assert winner.reply is not None
        self.wins_by_model[winner.label] += 1
        self._emit_if_streaming(winner.reply.text, on_text)
        self._record_round(
            EnsembleRound(
                mode=self.mode,
                decision=decision,
                judge_label=self.judge.label,
                winner_label=winner.label,
                reason=reason,
                candidates=tuple(all_candidates),
                judge_usage=judge_usage,
            )
        )
        return ModelReply(
            content=winner.reply.content,
            stop_reason=winner.reply.stop_reason,
            usage=total_usage + judge_usage,
        )
