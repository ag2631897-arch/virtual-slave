"""Code and shell tools: run_shell, code_outline, and analyze_code."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

from agent.code_intel import analyze_path, collect_code_files, outline_file
from agent.context import ToolContext
from agent.paths import check_path, resolve_path
from agent.registry import MAX_OUTPUT_CHARS, Tier, ToolError, ToolResult, tool

DEFAULT_TIMEOUT = 60
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
SHELL_DENYLIST: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)(?:^|[;&|(\s])rm\s+(?:-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r"
            r"|-[a-zA-Z]*r\b.*\s+-[a-zA-Z]*f\b|--recursive\b.*--force\b)"
        ),
        "rm -rf is blocked by the shell denylist.",
    ),
    (re.compile(r"(?i)(?:^|[;&|(\s])sudo(?:\s|$)"), "sudo is blocked by the shell denylist."),
    (re.compile(r"(?i)(?:^|[;&|(\s])mkfs(?:\.[a-z0-9]+)?(?:\s|$)"), "mkfs is blocked."),
    (re.compile(r"(?i)(?:^|[;&|(\s])dd\s+(?:if|of)="), "dd is blocked by the shell denylist."),
    (
        re.compile(
            r"(?i)\b(?:curl|wget|irm|iwr|Invoke-WebRequest|Invoke-RestMethod)\b"
            r"[^;&]*\|\s*(?:env\s+)?(?:sh|bash|zsh|dash|ksh|fish|cmd|powershell|pwsh|iex)\b"
        ),
        "Piping a download into a shell is blocked by the shell denylist.",
    ),
    (
        re.compile(r"(?i)(?:^|[;&|(\s])chmod\s+(?:-[a-zA-Z]*R|--recursive)\b"),
        "chmod -R is blocked by the shell denylist.",
    ),
    (
        re.compile(
            r"(?i)(?:^|[;&|(\s])git\s+push\b[^\n;&|]*(?:\s--force(?:-with-lease)?\b|\s-f\b)"
        ),
        "git push --force is blocked by the shell denylist.",
    ),
    (
        re.compile(r"(?i)\bRemove-Item\b[^\n;&|]*-Recurse"),
        "Remove-Item -Recurse is blocked by the shell denylist.",
    ),
    (
        re.compile(r"(?i)(?:^|[;&|(\s])(?:rmdir|rd)\s+[^\n;&|]*/s\b"),
        "rmdir /s is blocked by the shell denylist.",
    ),
    (
        re.compile(r"(?i)(?:^|[;&|(\s])del\s+[^\n;&|]*/s\b"),
        "del /s is blocked by the shell denylist.",
    ),
)

_REDIRECT_RE = re.compile(r"(?:^|[^0-9])(?:[12&]?)>>?\s*([^\s;&|]+)")
_WRITE_CMD_RE = re.compile(
    r"(?i)(?:^|[;&|(\s])(?:tee|cp|mv|copy|move|Out-File|Set-Content|Add-Content)\s+([^;&|\n]+)"
)
_PROTECTED_TOKENS = (
    ".env",
    ".git/",
    ".git\\",
    "~/.ssh",
    "~/.aws",
    "~/.config",
    ".agent/config.toml",
    ".agent\\config.toml",
    ".agent/logs",
    ".agent\\logs",
)


def _split_tokens(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=False)
    except ValueError:
        return text.split()


def _strip_quotes(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    return token


def _check_target_token(token: str, run_cwd: Path, ctx: ToolContext) -> str | None:
    cleaned = _strip_quotes(token)
    if not cleaned or cleaned.startswith("-") or cleaned.startswith("&"):
        return None
    if cleaned in ("/dev/null", "NUL", "nul"):
        return None
    resolved = resolve_path(cleaned, run_cwd)
    return check_path(resolved, ctx.config)


def check_shell_command(ctx: ToolContext, args: dict[str, Any]) -> str | None:
    """Deny shell commands on the denylist or writing outside allowed_roots / protected paths."""
    command = args["command"]
    run_cwd = ctx.resolve(args.get("cwd", "."))

    for pattern, reason in SHELL_DENYLIST:
        if pattern.search(command):
            return reason

    for match in _REDIRECT_RE.finditer(command):
        target = match.group(1)
        reason = _check_target_token(target, run_cwd, ctx)
        if reason:
            return f"Shell redirection blocked: {reason}"

    for match in _WRITE_CMD_RE.finditer(command):
        tokens = [t for t in _split_tokens(match.group(1)) if not t.startswith("-")]
        if tokens:
            reason = _check_target_token(tokens[-1], run_cwd, ctx)
            if reason:
                return f"Shell write target blocked: {reason}"

    lower_cmd = command.lower()
    for token in _PROTECTED_TOKENS:
        if token.lower() in lower_cmd:
            return f"Shell command references protected path {token!r}; access denied."

    return None


def _shell_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    run_cwd = ctx.display(ctx.resolve(args.get("cwd", ".")))
    timeout = args.get("timeout", DEFAULT_TIMEOUT)
    return f"Command: {args['command']}\nDirectory: {run_cwd}\nTimeout: {timeout}s"


def compact_shell_output(output: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Strip ANSI noise and preserve both head and tail when shell output exceeds limit."""
    cleaned = _MULTI_BLANK_RE.sub("\n\n", _ANSI_RE.sub("", output))
    if len(cleaned) <= limit:
        return cleaned
    total = len(cleaned)
    note_template = (
        "\n\n[shell output truncated: omitted {omitted} of {total} chars; "
        "run a narrower command to see more.]\n\n"
    )
    # Estimate note length conservatively with full total digits.
    sample_note = note_template.format(omitted=total, total=total)
    available = max(0, limit - len(sample_note))
    head_len = int(available * 0.35)
    tail_len = available - head_len
    omitted = max(0, total - head_len - tail_len)
    note = note_template.format(omitted=omitted, total=total)
    if tail_len > 0:
        combined = cleaned[:head_len] + note + cleaned[-tail_len:]
    else:
        combined = cleaned[: max(0, limit - len(note))] + note
    return combined[:limit]


@tool(
    name="code_outline",
    description=(
        "Return a compact structural map of classes, function signatures, imports and line "
        "ranges for a source file or directory without dumping full bodies. Use before "
        "read_file to navigate codebases with minimal tokens."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File or directory to outline (default '.').",
            },
            "glob": {
                "type": "string",
                "description": "Optional filename glob filter, e.g. '*.py' or 'src/*.ts'.",
            },
            "max_files": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "description": "Max files to outline for a directory (default 30).",
            },
        },
        "additionalProperties": False,
    },
    tier=Tier.T0,
    path_args=("path",),
)
def code_outline(
    ctx: ToolContext,
    path: str = ".",
    glob: str | None = None,
    max_files: int = 30,
) -> ToolResult:
    target = ctx.safe_path(path)
    if not target.exists():
        raise ToolError(f"Path not found: {path}")
    files, truncated = collect_code_files(target, ctx, glob=glob, max_files=max_files)
    if not files:
        return ToolResult.success(f"No source files found under {ctx.display(target)}.")
    blocks: list[str] = []
    size = 0
    for file_path in files:
        block = outline_file(file_path, ctx.display(file_path.resolve()))
        if blocks and size + len(block) + 2 > MAX_OUTPUT_CHARS - 200:
            truncated = True
            break
        blocks.append(block)
        size += len(block) + 2
    output = "\n\n".join(blocks)
    if truncated:
        output += "\n\n[outline truncated; narrow path, glob or max_files to see more.]"
    return ToolResult.success(output)


@tool(
    name="analyze_code",
    description=(
        "Run fast static analysis on Python files for syntax errors, algorithmic complexity "
        "hotspots (nested loops, O(n^2) list/string patterns, unmemoized recursion), high "
        "cyclomatic complexity, and backend pitfalls. Returns exact line findings."
    ),
    schema={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Python file or directory to analyze (default '.').",
            },
            "glob": {
                "type": "string",
                "description": "Optional filename glob filter when analyzing a directory.",
            },
            "max_files": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "description": "Maximum files to analyze (default 30).",
            },
        },
        "additionalProperties": False,
    },
    tier=Tier.T0,
    path_args=("path",),
)
def analyze_code(
    ctx: ToolContext,
    path: str = ".",
    glob: str | None = None,
    max_files: int = 30,
) -> ToolResult:
    target = ctx.safe_path(path)
    if not target.exists():
        raise ToolError(f"Path not found: {path}")
    return ToolResult.success(analyze_path(target, ctx, glob=glob, max_files=max_files))


@tool(
    name="run_shell",
    description=(
        "Run a shell command inside an allowed directory and return its exit code and combined "
        "stdout/stderr. Use it to run tests, linters or git status. Always asks for user "
        "confirmation; dangerous commands and writes outside allowed_roots are blocked."
    ),
    schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "minLength": 1,
                "description": "Shell command to execute.",
            },
            "cwd": {
                "type": "string",
                "description": "Working directory inside allowed_roots (default '.').",
            },
            "timeout": {
                "type": "integer",
                "minimum": 1,
                "maximum": 600,
                "description": f"Timeout in seconds (default {DEFAULT_TIMEOUT}).",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    tier=Tier.T2,
    path_args=("cwd",),
    guard=check_shell_command,
    preview=_shell_preview,
)
def run_shell(
    ctx: ToolContext,
    command: str,
    cwd: str = ".",
    timeout: int = DEFAULT_TIMEOUT,
) -> ToolResult:
    run_cwd = ctx.safe_path(cwd)
    if not run_cwd.is_dir():
        raise ToolError(f"Working directory not found: {cwd}")
    blocked = check_shell_command(ctx, {"command": command, "cwd": cwd})
    if blocked:
        raise ToolError(blocked)
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=run_cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"Command timed out after {timeout}s.") from exc
    except OSError as exc:
        raise ToolError(f"Could not start command: {exc}") from exc

    parts: list[str] = [f"Exit code: {proc.returncode}"]
    if proc.stdout:
        parts.append(f"STDOUT:\n{proc.stdout.rstrip()}")
    if proc.stderr:
        parts.append(f"STDERR:\n{proc.stderr.rstrip()}")
    if not proc.stdout and not proc.stderr:
        parts.append("(no output)")
    output = compact_shell_output("\n\n".join(parts), MAX_OUTPUT_CHARS)
    return ToolResult.success(output)
