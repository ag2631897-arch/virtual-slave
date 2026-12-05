"""Secret detection and redaction, shared by the audit log and memory."""

from __future__ import annotations

import os
import re
from typing import Any

REDACTED = "[REDACTED]"
MAX_LOGGED_STRING = 2_000

SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"\bya29\.[0-9A-Za-z_\-]{10,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
]
SENSITIVE_NAME = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|passwd|authorization|credential|private[_-]?key)"
)


def _env_secret_values() -> list[str]:
    return [
        value
        for name, value in os.environ.items()
        if SENSITIVE_NAME.search(name) and len(value) >= 8
    ]


def redact_text(text: str) -> str:
    """Replace known secret patterns and secret environment values with [REDACTED]."""
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    for value in _env_secret_values():
        text = text.replace(value, REDACTED)
    return text


def contains_secret(text: str) -> bool:
    """True when text matches a secret pattern or contains a secret environment value."""
    return redact_text(text) != text


def redact(value: Any, *, max_string: int | None = MAX_LOGGED_STRING) -> Any:
    """Recursively redact a JSON-like value; values under sensitive keys are dropped."""
    if isinstance(value, dict):
        return {
            key: REDACTED
            if SENSITIVE_NAME.search(str(key)) and isinstance(item, str)
            else redact(item, max_string=max_string)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(item, max_string=max_string) for item in value]
    if isinstance(value, str):
        text = redact_text(value)
        if max_string is not None and len(text) > max_string:
            text = f"{text[:max_string]}...[{len(text)} chars]"
        return text
    return value
