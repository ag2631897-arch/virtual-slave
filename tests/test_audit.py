"""Tests for audit logging and secret redaction."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from agent.audit import AuditLog
from agent.context import ToolContext
from agent.loop import Agent
from agent.permissions import Decision, PermissionGate
from agent.registry import Registry, ToolCall, ToolResult
from agent.secrets import REDACTED, contains_secret, redact, redact_text
from tests.fakes import FakeModel, text_reply, tool_reply


@pytest.mark.parametrize(
    "secret",
    [
        "sk-ant-api03-1234567890abcdef",
        "sk-proj-abcdefghijklmnopqrstuvwxyz",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_1234567890abcdefghij1234567890abcdef",
        "xoxb-1234567890-abcdef",
        "Bearer abcdefghijklmnopqrstuvwxyz123456",
        "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----",
    ],
)
def test_redact_text_masks_known_key_patterns(secret: str) -> None:
    out = redact_text(f"prefix {secret} suffix")
    assert secret not in out
    assert REDACTED in out
    assert contains_secret(secret)


def test_redact_masks_sensitive_dict_keys_and_env_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_CUSTOM_API_KEY", "super-secret-env-val-999")
    cleaned = redact(
        {
            "password": "hunter2",
            "note": "leaked super-secret-env-val-999 here",
            "safe": "hello",
        }
    )
    assert cleaned["password"] == REDACTED
    assert "super-secret-env-val-999" not in cleaned["note"]
    assert cleaned["safe"] == "hello"


def test_audit_log_writes_redacted_jsonl(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    clock = lambda: datetime(2026, 12, 5, 18, 30, 0)  # noqa: E731
    audit = AuditLog(log_dir, clock=clock)
    call = ToolCall(
        id="t1",
        name="write_file",
        input={"path": "a.txt", "content": "key=sk-ant-api03-abcdefghijklmno"},
    )
    audit.log(
        call=call,
        decision=Decision(True, "approved by the user", "T1", "user"),
        result=ToolResult.success("Created a.txt"),
        duration_ms=12,
        agent="main",
    )

    log_file = log_dir / "2026-12-05.jsonl"
    assert log_file.is_file()
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["timestamp"] == "2026-12-05T18:30:00"
    assert row["tool"] == "write_file"
    assert row["tier"] == "T1"
    assert row["decision"] == "allow"
    assert row["duration_ms"] == 12
    assert row["ok"] is True
    assert "sk-ant-" not in json.dumps(row)
    assert REDACTED in row["args"]["content"]


def test_loop_logs_every_tool_call(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    (workdir / "hello.txt").write_text("hi", encoding="utf-8")
    audit = AuditLog(ctx.config.log_dir)
    gate = PermissionGate(registry, ctx)
    model = FakeModel(
        [
            tool_reply(("read_file", {"path": "hello.txt"})),
            tool_reply(("write_file", {"path": "x.txt", "content": "1"})),
            text_reply("done"),
        ]
    )
    Agent(
        model=model,
        registry=registry,
        gate=gate,
        ctx=ctx,
        audit=audit,
        system_prompt="s",
        max_turns=5,
    ).run("go")

    files = list(ctx.config.log_dir.glob("*.jsonl"))
    assert len(files) == 1
    rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    assert [(r["tool"], r["decision"], r["ok"]) for r in rows] == [
        ("read_file", "allow", True),
        ("write_file", "deny", False),
    ]
