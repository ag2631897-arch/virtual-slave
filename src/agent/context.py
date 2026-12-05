"""ToolContext: what a tool may use at run time (config, working directory, clients)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from agent.config import AgentConfig
from agent.net import HttpClient, UrllibHttp
from agent.paths import check_path, resolve_path
from agent.plan import TaskPlan
from agent.registry import ToolError

if TYPE_CHECKING:
    from agent.browser_sandbox import BrowserBackend
    from agent.computer_sandbox import ComputerBackend
    from agent.google_api import GoogleClient
    from agent.memory import MemoryStore

SubagentRunner = Callable[[str, int], str]


@dataclass
class ToolContext:
    """Shared runtime state handed to every tool call."""

    config: AgentConfig
    cwd: Path
    http: HttpClient = field(default_factory=UrllibHttp)
    memory: MemoryStore | None = None
    google: GoogleClient | None = None
    browser: BrowserBackend | None = None
    computer: ComputerBackend | None = None
    subagent_runner: SubagentRunner | None = None
    plan: TaskPlan = field(default_factory=TaskPlan)

    def resolve(self, raw: str | Path) -> Path:
        """Resolve a raw path against the working directory (no permission check)."""
        return resolve_path(raw, self.cwd)

    def safe_path(self, raw: str | Path) -> Path:
        """Resolve a path and run the shared path check; raise ToolError if denied."""
        path = self.resolve(raw)
        reason = check_path(path, self.config)
        if reason:
            raise ToolError(reason)
        return path

    def display(self, path: Path) -> str:
        """Show a path relative to the working directory when possible."""
        try:
            return path.relative_to(self.cwd).as_posix() or "."
        except ValueError:
            return str(path)
