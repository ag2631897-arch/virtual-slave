"""Docs and memory tools: write_doc, update_doc, remember, recall."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.context import ToolContext
from agent.diffs import unified_diff
from agent.paths import is_within
from agent.registry import Tier, ToolError, ToolResult, tool
from agent.tools.files import apply_exact_edit


def _docs_root(ctx: ToolContext) -> Path:
    return (ctx.cwd / "docs").resolve()


def _resolve_doc_path(ctx: ToolContext, name: str) -> Path:
    raw = name.strip().replace("\\", "/")
    if not raw or raw.startswith("/") or ".." in raw.split("/"):
        raise ToolError(f"Invalid doc name {name!r}: must stay inside docs/.")
    if not raw.endswith(".md"):
        raw = f"{raw}.md"
    docs_dir = _docs_root(ctx)
    target = (docs_dir / raw).resolve()
    if not is_within(target, docs_dir):
        raise ToolError(f"Doc path {target} escapes docs/.")
    return target


def _extract_summary(content: str, fallback: str) -> str:
    """Pull a one-line purpose from the doc (first non-heading paragraph line, or heading)."""
    title = ""
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("---"):
            continue
        if line.startswith("#"):
            if not title:
                title = line.lstrip("#").strip()
            continue
        if line.lower().startswith("updated:") or line.lower().startswith("date:"):
            continue
        clean = line.lstrip("-* ").strip()
        if clean:
            return clean[:140]
    return title[:140] if title else fallback


def update_docs_index(ctx: ToolContext, doc_path: Path, content: str) -> Path:
    """Ensure docs/index.md exists and lists doc_path with a one-line description."""
    docs_dir = _docs_root(ctx)
    index_path = ctx.safe_path(docs_dir / "index.md")
    rel = doc_path.relative_to(docs_dir).as_posix()
    if rel == "index.md":
        return index_path
    summary = _extract_summary(content, fallback=doc_path.stem)
    entry_line = f"- [{rel}]({rel}): {summary}"

    if index_path.is_file():
        lines = index_path.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        lines = ["# Docs index", ""]

    prefix = f"- [{rel}]("
    updated = False
    for idx, line in enumerate(lines):
        if line.startswith(prefix):
            lines[idx] = entry_line
            updated = True
            break
    if not updated:
        lines.append(entry_line)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return index_path


def read_docs_index_summary(cwd: Path, max_chars: int = 4_000) -> str:
    """Return docs/index.md contents when present, truncated cleanly for the system prompt."""
    index_path = (cwd / "docs" / "index.md").resolve()
    if not index_path.is_file():
        return ""
    text = index_path.read_text(encoding="utf-8", errors="replace").strip()
    if len(text) > max_chars:
        return text[:max_chars] + "\n... [docs/index.md truncated]"
    return text


def _write_doc_targets(ctx: ToolContext, args: dict[str, Any]) -> list[str | Path]:
    target = _resolve_doc_path(ctx, args["name"])
    return [target, _docs_root(ctx) / "index.md"]


def _write_doc_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    target = _resolve_doc_path(ctx, args["name"])
    return unified_diff("", args["content"], ctx.display(target))


@tool(
    name="write_doc",
    description=(
        "Create a new markdown doc at docs/<name>.md and register it in docs/index.md. "
        "Include a title, one-line purpose and last-updated date in content. Fails if the doc "
        "already exists (use update_doc instead). Returns the created path."
    ),
    schema={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "minLength": 1,
                "description": "Doc slug or relative path under docs/ (without or with .md).",
            },
            "content": {
                "type": "string",
                "minLength": 1,
                "description": "Full markdown content for the new doc.",
            },
        },
        "required": ["name", "content"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    targets=_write_doc_targets,
    preview=_write_doc_preview,
)
def write_doc(ctx: ToolContext, name: str, content: str) -> ToolResult:
    target = ctx.safe_path(_resolve_doc_path(ctx, name))
    if target.exists():
        raise ToolError(f"{ctx.display(target)} already exists; use update_doc to edit it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    update_docs_index(ctx, target, content)
    return ToolResult.success(
        f"Created {ctx.display(target)} ({len(content)} chars) and updated docs/index.md."
    )


def _update_doc_targets(ctx: ToolContext, args: dict[str, Any]) -> list[str | Path]:
    return [_resolve_doc_path(ctx, args["name"])]


def _update_doc_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    target = _resolve_doc_path(ctx, args["name"])
    if not target.is_file():
        return f"(doc not found: {ctx.display(target)})"
    original = target.read_text(encoding="utf-8", errors="replace")
    count = original.count(args["old"])
    if count != 1:
        return f"(preview unavailable: target text matched {count} times in {ctx.display(target)})"
    updated = original.replace(args["old"], args["new"], 1)
    return unified_diff(original, updated, ctx.display(target))


@tool(
    name="update_doc",
    description=(
        "Make a targeted exact-match edit inside an existing markdown doc under docs/. "
        "Same semantics as edit_file: fails if 'old' is missing or not unique. Shows a diff "
        "for confirmation. Returns a summary of the edit."
    ),
    schema={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "minLength": 1,
                "description": "Existing doc slug or relative path under docs/.",
            },
            "old": {
                "type": "string",
                "minLength": 1,
                "description": "Exact existing text to replace (must be unique in the doc).",
            },
            "new": {"type": "string", "description": "Replacement text."},
        },
        "required": ["name", "old", "new"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    targets=_update_doc_targets,
    preview=_update_doc_preview,
)
def update_doc(ctx: ToolContext, name: str, old: str, new: str) -> ToolResult:
    target = ctx.safe_path(_resolve_doc_path(ctx, name))
    if not target.is_file():
        raise ToolError(f"Doc not found: {ctx.display(target)}")
    original = target.read_text(encoding="utf-8", errors="replace")
    updated = apply_exact_edit(original, old, new, ctx.display(target))
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(updated)
    return ToolResult.success(f"Updated {ctx.display(target)}.")


def _remember_targets(ctx: ToolContext, args: dict[str, Any]) -> list[str | Path]:
    if ctx.memory is None:
        return [ctx.config.memory_dir]
    return [ctx.memory.resolve_topic_path(args["topic"])]


@tool(
    name="remember",
    description=(
        "Save one user-stated fact or decision into persistent memory under .agent/memory/. "
        "Use 'profile', 'preferences', 'projects/<name>', or a topic slug. Never save secrets, "
        "guesses or tool output. Auto-approved by the memory path rule."
    ),
    schema={
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "minLength": 1,
                "description": "Memory topic (e.g. 'preferences', 'projects/app', or 'python').",
            },
            "fact": {
                "type": "string",
                "minLength": 1,
                "description": "Single concise fact or decision stated by the user.",
            },
        },
        "required": ["topic", "fact"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    targets=_remember_targets,
)
def remember(ctx: ToolContext, topic: str, fact: str) -> ToolResult:
    if ctx.memory is None:
        raise ToolError("Memory is disabled for this session (--no-memory).")
    try:
        path = ctx.memory.remember(topic, fact)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(f"Remembered in {ctx.display(path)}.")


@tool(
    name="recall",
    description=(
        "List available persistent memory files or read a specific memory topic on demand. "
        "Call without 'topic' to see all stored files and descriptions, or pass a topic name "
        "to read its saved facts."
    ),
    schema={
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Optional topic or file path to read (omit to list all).",
            },
        },
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def recall(ctx: ToolContext, topic: str | None = None) -> ToolResult:
    if ctx.memory is None:
        raise ToolError("Memory is disabled for this session (--no-memory).")
    try:
        return ToolResult.success(ctx.memory.recall(topic))
    except (FileNotFoundError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
