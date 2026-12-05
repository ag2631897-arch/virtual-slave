"""The shared path check. Every tool that takes a path goes through these functions."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.config import AgentConfig

_WINDOWS = os.name == "nt"
_RESERVED_NAMES = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?$", re.IGNORECASE)


def _strip_windows_suffixes(path: Path) -> Path:
    """Win32 ignores trailing dots and spaces in names, so '.env.' would open '.env'."""
    parts = [path.parts[0]] + [
        p if p in (".", "..") else (p.rstrip(". ") or p) for p in path.parts[1:]
    ]
    return Path(*parts)


def resolve_path(raw: str | Path, cwd: Path) -> Path:
    """Resolve a raw path to an absolute path, following symlinks and junctions and '..'."""
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = cwd / path
    if _WINDOWS:
        path = _strip_windows_suffixes(path)
    return path.resolve()


def is_within(path: Path, root: Path) -> bool:
    """True when path equals root or is inside it (case-insensitive on Windows)."""
    p = os.path.normcase(str(path))
    r = os.path.normcase(str(root))
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:  # different drives
        return False


def _windows_problem(path: Path) -> str | None:
    if not _WINDOWS:
        return None
    if ":" in str(path)[2:]:
        return f"Path {path} contains ':' (alternate data streams are not allowed); access denied."
    for part in path.parts[1:]:
        if _RESERVED_NAMES.match(part):
            return f"Path {path} uses the reserved device name {part!r}; access denied."
    return None


def check_path(path: Path, config: AgentConfig) -> str | None:
    """Return a deny reason for a resolved path, or None when it may be used."""
    problem = _windows_problem(path)
    if problem:
        return problem
    for protected in config.protected_paths:
        if is_within(path, protected):
            return f"Path {path} is protected ({protected}); access denied."
    if not any(is_within(path, root) for root in config.allowed_roots):
        roots = ", ".join(str(r) for r in config.allowed_roots)
        return f"Path {path} is outside the allowed roots ({roots}); access denied."
    return None


def contains_protected(path: Path, config: AgentConfig) -> Path | None:
    """Return a protected path or allowed root that lies inside path, if any."""
    for inner in (*config.protected_paths, *config.allowed_roots):
        if is_within(inner, path):
            return inner
    return None
