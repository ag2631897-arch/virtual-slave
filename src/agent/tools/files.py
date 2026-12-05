"""File tools: read, list, search, write, edit, patch, move, and delete (to trash)."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.code_intel import quick_python_feedback
from agent.context import ToolContext
from agent.diffs import unified_diff
from agent.paths import check_path, contains_protected, is_within
from agent.registry import Tier, ToolError, ToolResult, tool

READ_CHAR_LIMIT = 19_500
DEFAULT_SKIP_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "dist",
        "build",
        ".tox",
        ".next",
        "target",
    }
)
PATH_FIELD = {"type": "string", "description": "File path, absolute or relative to the cwd."}


def _is_skipped_dir(name: str) -> bool:
    return name in DEFAULT_SKIP_DIRS or name.endswith(".egg-info")


def read_text_if_exists(ctx: ToolContext, raw: str) -> str:
    path = ctx.resolve(raw)
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    return ""


def _is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\x00" in handle.read(8192)
    except OSError:
        return True


def _guard_not_containing_protected(ctx: ToolContext, raw: str) -> str | None:
    target = ctx.resolve(raw)
    inner = contains_protected(target, ctx.config)
    if inner is not None:
        return f"Path {target} contains protected or root path {inner}; access denied."
    return None


@tool(
    name="read_file",
    description=(
        "Read a text file and return its contents with line numbers. Use it to inspect code, "
        "docs or config before answering or editing. Long files stop at about 20,000 characters "
        "with a note giving the offset to continue from."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": PATH_FIELD,
            "offset": {"type": "integer", "minimum": 1, "description": "1-based first line."},
            "limit": {"type": "integer", "minimum": 1, "description": "Max lines to return."},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
    path_args=("path",),
)
def read_file(ctx: ToolContext, path: str, offset: int = 1, limit: int | None = None) -> ToolResult:
    target = ctx.safe_path(path)
    if not target.exists():
        raise ToolError(f"File not found: {path}")
    if target.is_dir():
        raise ToolError(f"{path} is a directory; use list_dir instead.")
    data = target.read_bytes()
    if b"\x00" in data[:8192]:
        raise ToolError(f"{path} looks like a binary file; read_file only handles text.")
    lines = data.decode("utf-8", errors="replace").splitlines()
    total = len(lines)
    if total == 0:
        return ToolResult.success(f"{path} is empty.")
    if offset > total:
        raise ToolError(f"offset {offset} is past the end of {path} ({total} lines).")
    end = total if limit is None else min(total, offset - 1 + limit)
    out: list[str] = []
    size = 0
    last = offset - 1
    for index in range(offset - 1, end):
        line = f"{index + 1:>6}\t{lines[index]}"
        if out and size + len(line) + 1 > READ_CHAR_LIMIT:
            break
        out.append(line)
        size += len(line) + 1
        last = index + 1
    note = ""
    if last < end:
        note = (
            f"\n\n[truncated: showing lines {offset}-{last} of {total}. "
            f"Call read_file with offset={last + 1} to continue.]"
        )
    elif offset > 1 or end < total:
        note = f"\n\n[showing lines {offset}-{end} of {total}]"
    return ToolResult.success("\n".join(out) + note)


@tool(
    name="list_dir",
    description=(
        "List files and subdirectories under a directory up to a given depth, skipping .git "
        "and node_modules by default. Use it to explore a repository layout. Returns one "
        "relative path per line with trailing slashes on directories."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": PATH_FIELD,
            "depth": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "How many directory levels to descend (default 2).",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
    path_args=("path",),
)
def list_dir(ctx: ToolContext, path: str, depth: int = 2) -> ToolResult:
    root = ctx.safe_path(path)
    if not root.exists():
        raise ToolError(f"Directory not found: {path}")
    if not root.is_dir():
        raise ToolError(f"{path} is a file, not a directory.")

    entries: list[str] = []

    def walk(current: Path, remaining: int) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for child in children:
            if _is_skipped_dir(child.name):
                continue
            resolved = child.resolve()
            if check_path(resolved, ctx.config) is not None:
                continue
            rel = child.relative_to(root).as_posix()
            if child.is_dir():
                entries.append(rel + "/")
                if remaining > 1:
                    walk(child, remaining - 1)
            else:
                entries.append(rel)

    walk(root, depth)
    if not entries:
        return ToolResult.success(f"{ctx.display(root)} is empty.")
    return ToolResult.success("\n".join(entries))


@tool(
    name="search_files",
    description=(
        "Search text files under a directory using a regular expression, optionally filtered "
        "by a filename glob. Use it to find definitions, references or phrases across a repo. "
        "Returns matching lines as path:line: text."
    ),
    schema={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "minLength": 1,
                "description": "Regular expression to search for.",
            },
            "path": {
                "type": "string",
                "description": "Directory or file to search (default '.').",
            },
            "glob": {
                "type": "string",
                "description": "Optional filename glob filter, e.g. '*.py'.",
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
    path_args=("path",),
)
def search_files(
    ctx: ToolContext,
    pattern: str,
    path: str = ".",
    glob: str | None = None,
) -> ToolResult:
    target = ctx.safe_path(path)
    if not target.exists():
        raise ToolError(f"Path not found: {path}")
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"Invalid regex {pattern!r}: {exc}") from exc

    files_to_search: list[Path] = []
    if target.is_file():
        files_to_search.append(target)
    else:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not _is_skipped_dir(d)
                and check_path((Path(dirpath) / d).resolve(), ctx.config) is None
            )
            for fname in sorted(filenames):
                candidate = Path(dirpath) / fname
                resolved = candidate.resolve()
                if check_path(resolved, ctx.config) is not None:
                    continue
                if glob is not None:
                    rel_str = candidate.relative_to(target).as_posix()
                    if not (fnmatch.fnmatch(fname, glob) or fnmatch.fnmatch(rel_str, glob)):
                        continue
                files_to_search.append(candidate)

    matches: list[str] = []
    size = 0
    truncated = False
    for file_path in files_to_search:
        if _is_binary(file_path):
            continue
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        display_name = ctx.display(file_path.resolve())
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                entry = f"{display_name}:{lineno}: {line}"
                if matches and size + len(entry) + 1 > READ_CHAR_LIMIT:
                    truncated = True
                    break
                matches.append(entry)
                size += len(entry) + 1
        if truncated:
            break

    if not matches:
        return ToolResult.success(f"No matches for {pattern!r} in {ctx.display(target)}.")
    output = "\n".join(matches)
    if truncated:
        output += "\n\n[matches truncated; narrow path, glob or pattern to see more.]"
    return ToolResult.success(output)


def _write_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    path = ctx.resolve(args["path"])
    return unified_diff(read_text_if_exists(ctx, args["path"]), args["content"], ctx.display(path))


def _write_is_destructive(ctx: ToolContext, args: dict[str, Any]) -> bool:
    return ctx.resolve(args["path"]).exists()


@tool(
    name="write_file",
    description=(
        "Create a text file with the given content. Use it for new files; use edit_file for "
        "small changes to existing ones. Refuses to replace an existing file unless "
        "overwrite=true. The user sees a diff and must approve. Returns what was written."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": PATH_FIELD,
            "content": {"type": "string", "description": "Full text content of the file."},
            "overwrite": {
                "type": "boolean",
                "description": "Set true to replace an existing file. Default false.",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    path_args=("path",),
    preview=_write_preview,
    destructive=_write_is_destructive,
)
def write_file(ctx: ToolContext, path: str, content: str, overwrite: bool = False) -> ToolResult:
    target = ctx.safe_path(path)
    if target.is_dir():
        raise ToolError(f"{path} is a directory.")
    existed = target.exists()
    if existed and not overwrite:
        raise ToolError(
            f"{path} already exists. Use edit_file for a targeted change, or call write_file "
            "with overwrite=true to replace it."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    verb = "Overwrote" if existed else "Created"
    feedback = quick_python_feedback(target, content)
    return ToolResult.success(f"{verb} {ctx.display(target)} ({len(content)} chars).{feedback}")


def apply_exact_edit(text: str, old: str, new: str, label: str) -> str:
    """Replace an exact unique substring or raise ToolError."""
    count = text.count(old)
    if count == 0:
        raise ToolError(f"Could not find the target text in {label}.")
    if count > 1:
        raise ToolError(
            f"Target text matched {count} times in {label}; include more surrounding context "
            "so it is unique."
        )
    return text.replace(old, new, 1)


def _edit_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"(file not found: {ctx.display(path)})"
    original = path.read_text(encoding="utf-8", errors="replace")
    count = original.count(args["old"])
    if count != 1:
        return f"(preview unavailable: target text matched {count} times in {ctx.display(path)})"
    updated = original.replace(args["old"], args["new"], 1)
    return unified_diff(original, updated, ctx.display(path))


@tool(
    name="edit_file",
    description=(
        "Make a targeted exact-match replacement in an existing text file. Fails if 'old' "
        "does not appear or appears more than once. Shows a unified diff for confirmation. "
        "Returns a summary of the edit."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": PATH_FIELD,
            "old": {
                "type": "string",
                "minLength": 1,
                "description": "Exact existing text to replace (must be unique in the file).",
            },
            "new": {"type": "string", "description": "Replacement text."},
        },
        "required": ["path", "old", "new"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    path_args=("path",),
    preview=_edit_preview,
)
def edit_file(ctx: ToolContext, path: str, old: str, new: str) -> ToolResult:
    target = ctx.safe_path(path)
    if not target.exists():
        raise ToolError(f"File not found: {path}")
    if target.is_dir():
        raise ToolError(f"{path} is a directory.")
    if _is_binary(target):
        raise ToolError(f"{path} looks like a binary file; edit_file only handles text.")
    original = target.read_text(encoding="utf-8", errors="replace")
    updated = apply_exact_edit(original, old, new, ctx.display(target))
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(updated)
    feedback = quick_python_feedback(target, updated)
    return ToolResult.success(f"Edited {ctx.display(target)}.{feedback}")


def apply_patch_edits(text: str, edits: list[dict[str, str]], label: str) -> str:
    """Apply an ordered list of exact unique edits atomically, or raise ToolError."""
    updated = text
    for idx, edit in enumerate(edits, start=1):
        try:
            updated = apply_exact_edit(updated, edit["old"], edit["new"], label)
        except ToolError as exc:
            raise ToolError(f"Edit #{idx} failed: {exc}") from exc
    return updated


def _patch_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    path = ctx.resolve(args["path"])
    if not path.is_file():
        return f"(file not found: {ctx.display(path)})"
    original = path.read_text(encoding="utf-8", errors="replace")
    try:
        updated = apply_patch_edits(original, args["edits"], ctx.display(path))
    except ToolError as exc:
        return f"(preview unavailable: {exc})"
    return unified_diff(original, updated, ctx.display(path))


@tool(
    name="patch_file",
    description=(
        "Apply multiple exact-match replacements to one existing text file atomically in a single "
        "call. Use instead of repeated edit_file calls or full-file rewrites. Fails cleanly "
        "without writing if any hunk fails. Shows one unified diff for confirmation."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": PATH_FIELD,
            "edits": {
                "type": "array",
                "minItems": 1,
                "maxItems": 20,
                "description": "Ordered list of targeted replacements applied sequentially.",
                "items": {
                    "type": "object",
                    "properties": {
                        "old": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Exact existing text to replace (unique in file).",
                        },
                        "new": {
                            "type": "string",
                            "description": "Replacement text.",
                        },
                    },
                    "required": ["old", "new"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["path", "edits"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    path_args=("path",),
    preview=_patch_preview,
)
def patch_file(ctx: ToolContext, path: str, edits: list[dict[str, str]]) -> ToolResult:
    target = ctx.safe_path(path)
    if not target.exists():
        raise ToolError(f"File not found: {path}")
    if target.is_dir():
        raise ToolError(f"{path} is a directory.")
    if _is_binary(target):
        raise ToolError(f"{path} looks like a binary file; patch_file only handles text.")
    original = target.read_text(encoding="utf-8", errors="replace")
    updated = apply_patch_edits(original, edits, ctx.display(target))
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(updated)
    feedback = quick_python_feedback(target, updated)
    return ToolResult.success(
        f"Patched {ctx.display(target)} ({len(edits)} edit(s)).{feedback}"
    )


def _move_guard(ctx: ToolContext, args: dict[str, Any]) -> str | None:
    return _guard_not_containing_protected(ctx, args["src"])


def _move_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    src = ctx.display(ctx.resolve(args["src"]))
    dst = ctx.display(ctx.resolve(args["dst"]))
    return f"Move: {src} -> {dst}"


@tool(
    name="move_file",
    description=(
        "Move or rename a file or directory inside allowed_roots. Refuses to clobber an "
        "existing destination and always asks the user for confirmation. Returns the new path."
    ),
    schema={
        "type": "object",
        "properties": {
            "src": {"type": "string", "description": "Existing source path."},
            "dst": {"type": "string", "description": "New destination path (must not exist)."},
        },
        "required": ["src", "dst"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    path_args=("src", "dst"),
    destructive=True,
    guard=_move_guard,
    preview=_move_preview,
)
def move_file(ctx: ToolContext, src: str, dst: str) -> ToolResult:
    src_path = ctx.safe_path(src)
    dst_path = ctx.safe_path(dst)
    reason = _guard_not_containing_protected(ctx, src)
    if reason:
        raise ToolError(reason)
    if not src_path.exists():
        raise ToolError(f"Source not found: {src}")
    if dst_path.exists():
        raise ToolError(f"Destination already exists: {dst}. Refusing to overwrite.")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_path), str(dst_path))
    return ToolResult.success(f"Moved {ctx.display(src_path)} -> {ctx.display(dst_path)}.")


def _trash_dir(ctx: ToolContext) -> Path:
    return (ctx.cwd / ".agent" / "trash").resolve()


def _delete_guard(ctx: ToolContext, args: dict[str, Any]) -> str | None:
    reason = _guard_not_containing_protected(ctx, args["path"])
    if reason:
        return reason
    target = ctx.resolve(args["path"])
    trash = _trash_dir(ctx)
    if is_within(target, trash) or is_within(trash, target):
        return f"Refusing to delete inside or above {trash}."
    return None


def _delete_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    src = ctx.resolve(args["path"])
    return f"Move to trash: {ctx.display(src)} -> .agent/trash/<timestamp>-{src.name}"


@tool(
    name="delete_file",
    description=(
        "Safely remove a file or directory by moving it into .agent/trash/ with a timestamp "
        "instead of permanently deleting it. Always asks the user for confirmation. Returns "
        "the trash location."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": PATH_FIELD,
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    tier=Tier.T1,
    path_args=("path",),
    destructive=True,
    guard=_delete_guard,
    preview=_delete_preview,
)
def delete_file(ctx: ToolContext, path: str) -> ToolResult:
    target = ctx.safe_path(path)
    reason = _delete_guard(ctx, {"path": path})
    if reason:
        raise ToolError(reason)
    if not target.exists():
        raise ToolError(f"Path not found: {path}")
    trash = _trash_dir(ctx)
    trash.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = trash / f"{stamp}-{target.name}"
    counter = 1
    while dest.exists():
        dest = trash / f"{stamp}-{counter}-{target.name}"
        counter += 1
    shutil.move(str(target), str(dest))
    return ToolResult.success(f"Moved {ctx.display(target)} to {ctx.display(dest)}.")
