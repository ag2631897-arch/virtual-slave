"""Wires config, registry, gate, audit log, memory, sandboxes, sub-agents and model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agent.audit import AuditLog
from agent.browser_sandbox import BrowserBackend, PlaywrightBrowser
from agent.computer_sandbox import ComputerBackend, DockerComputerSandbox
from agent.config import AgentConfig
from agent.context import ToolContext
from agent.google_api import GoogleApiClient, GoogleClient
from agent.loop import Agent, EventCallback
from agent.memory import MemoryStore
from agent.model import ModelClient, TextCallback
from agent.net import HttpClient, UrllibHttp
from agent.permissions import CappedGate, Confirmer, PermissionGate, deny_all
from agent.prompt import build_system_prompt
from agent.registry import Registry, Tier
from agent.tools import load_builtin_tools, select_tool_names
from agent.tools.docs import read_docs_index_summary

_SUBAGENT_DISALLOWED: frozenset[str] = frozenset(
    {"run_research", "set_plan", "update_phase", "get_plan"}
)

SUBAGENT_INSTRUCTIONS = (
    "You are a read-only research sub-agent. Investigate the question using the read-only tools "
    "available to you, then return ONLY a concise, factual summary with file paths or source URLs. "
    "Do not attempt to edit files, run commands or send messages."
)


@dataclass
class Session:
    """Everything one interactive or one-shot run needs."""

    agent: Agent
    ctx: ToolContext
    registry: Registry
    gate: PermissionGate
    audit: AuditLog
    memory: MemoryStore | None

    def close(self) -> None:
        """Tear down any running browser or Docker computer sandbox cleanly."""
        if self.ctx.browser is not None:
            self.ctx.browser.close()
        if self.ctx.computer is not None:
            self.ctx.computer.stop()


def build_session(
    config: AgentConfig,
    cwd: Path,
    *,
    model: ModelClient,
    confirm: Confirmer = deny_all,
    auto_approve_edits: bool = False,
    no_memory: bool = False,
    http: HttpClient | None = None,
    google: GoogleClient | None = None,
    browser: BrowserBackend | None = None,
    computer: ComputerBackend | None = None,
    on_text: TextCallback | None = None,
    on_event: EventCallback | None = None,
) -> Session:
    """Create a ready-to-run session rooted at cwd."""
    registry = load_builtin_tools()
    resolved_cwd = cwd.resolve()
    sandbox_dir = (resolved_cwd / ".agent" / "sandbox").resolve()
    memory = None if no_memory else MemoryStore(config.memory_dir)
    ctx = ToolContext(
        config=config,
        cwd=resolved_cwd,
        http=http or UrllibHttp(),
        memory=memory,
        google=google if google is not None else GoogleApiClient(resolved_cwd),
        browser=browser
        if browser is not None
        else PlaywrightBrowser(
            sandbox_dir=sandbox_dir,
            allowed_domains=config.browser_allowed_domains,
            headless=config.browser_headless,
        ),
        computer=computer
        if computer is not None
        else DockerComputerSandbox(
            sandbox_dir=sandbox_dir,
            image=config.sandbox_image,
            network=config.sandbox_network,
        ),
    )
    gate = PermissionGate(registry, ctx, confirm, auto_approve_edits=auto_approve_edits)
    audit = AuditLog(config.log_dir)

    def system_prompt() -> str:
        mem_text = memory.load_startup_prompt() if memory is not None else None
        docs_idx = read_docs_index_summary(resolved_cwd) or None
        return build_system_prompt(ctx, memory_text=mem_text, docs_index=docs_idx)

    fixed_tools = (
        select_tool_names(registry, "coding", []) if config.tool_profile == "coding" else None
    )
    tool_selector = (
        (lambda msgs: select_tool_names(registry, ctx.config.tool_profile, msgs))
        if fixed_tools is None and config.tool_profile != "all"
        else None
    )

    agent = Agent(
        model=model,
        registry=registry,
        gate=gate,
        ctx=ctx,
        audit=audit,
        system_prompt=system_prompt,
        max_turns=config.max_turns,
        context_budget_chars=config.context_budget_chars,
        tool_names=fixed_tools,
        tool_selector=tool_selector,
        on_text=on_text,
        on_event=on_event,
    )

    def run_research_subagent(question: str, max_turns: int) -> str:
        capped_turns = min(max_turns, config.max_turns)
        read_only_tools = [
            spec.name
            for spec in registry
            if spec.tier is Tier.T0 and spec.name not in _SUBAGENT_DISALLOWED
        ]
        sub_gate = CappedGate(gate, max_tier=Tier.T0, disallowed_tools=_SUBAGENT_DISALLOWED)

        def sub_prompt() -> str:
            return f"{system_prompt()}\n\n## Sub-agent role\n{SUBAGENT_INSTRUCTIONS}"

        sub_agent = Agent(
            model=agent.model,
            registry=registry,
            gate=sub_gate,
            ctx=ctx,
            audit=audit,
            tool_names=read_only_tools,
            system_prompt=sub_prompt,
            max_turns=capped_turns,
            context_budget_chars=config.context_budget_chars,
            on_text=None,
            on_event=on_event,
            name="research",
        )
        outcome = sub_agent.run(question)
        agent.usage = agent.usage + outcome.usage
        agent.chars_saved += outcome.chars_saved
        return outcome.text

    ctx.subagent_runner = run_research_subagent

    return Session(
        agent=agent,
        ctx=ctx,
        registry=registry,
        gate=gate,
        audit=audit,
        memory=memory,
    )
