"""Unified diff previews for confirmation prompts."""

from __future__ import annotations

import difflib

MAX_PREVIEW_CHARS = 8_000


def unified_diff(old: str, new: str, name: str) -> str:
    """Return a unified diff of old -> new, cut to a readable size."""
    lines = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{name}" if old else "/dev/null",
        tofile=f"b/{name}",
    )
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    if not text:
        return f"(no changes to {name})"
    if len(text) > MAX_PREVIEW_CHARS:
        text = text[:MAX_PREVIEW_CHARS] + f"\n... [diff truncated, {len(text)} chars total]\n"
    return text.rstrip("\n")
