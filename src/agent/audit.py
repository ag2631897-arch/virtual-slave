"""Audit log: one redacted JSON line per tool call in <log_dir>/YYYY-MM-DD.jsonl."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from agent.permissions import Decision
from agent.registry import ToolCall, ToolResult
from agent.secrets import redact, redact_text


class AuditLog:
    """Appends tool-call records. Never blocks or alters a call; write failures are reported."""

    def __init__(self, log_dir: Path, clock: Callable[[], datetime] = datetime.now) -> None:
        self.log_dir = log_dir
        self._clock = clock
        self._warned = False

    def path_for(self, moment: datetime) -> Path:
        return self.log_dir / f"{moment.date().isoformat()}.jsonl"

    def log(
        self,
        *,
        call: ToolCall,
        decision: Decision,
        result: ToolResult,
        duration_ms: int,
        agent: str = "main",
    ) -> None:
        moment = self._clock()
        record = {
            "timestamp": moment.isoformat(timespec="seconds"),
            "agent": agent,
            "tool": call.name,
            "args": redact(call.input),
            "tier": decision.tier,
            "decision": "allow" if decision.allowed else "deny",
            "via": decision.via,
            "reason": redact_text(decision.reason),
            "duration_ms": duration_ms,
            "ok": result.ok,
        }
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with self.path_for(moment).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            if not self._warned:
                print(f"warning: could not write audit log: {exc}", file=sys.stderr)
                self._warned = True
