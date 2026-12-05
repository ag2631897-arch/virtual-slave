"""Command-line entry point: REPL with slash commands and one-shot mode."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent import __version__
from agent.app import Session, build_session
from agent.config import (
    PROVIDER_DEFAULTS,
    VALID_PROVIDERS,
    VALID_TOOL_PROFILES,
    ConfigError,
    load_config,
    load_dotenv,
    parse_model_spec,
    validate_env_var_name,
)
from agent.model import (
    ModelClient,
    ModelConfigError,
    OpenAICompatModel,
    available_providers,
    create_model,
)
from agent.tools.docs import read_docs_index_summary
from agent.ui import APP_NAME, InputFn, TerminalUI, short_args

__all__ = ["TerminalUI", "build_parser", "handle_slash_command", "main", "short_args"]

GLOBAL_ENV_PATH = Path.home() / ".config" / "agent" / ".env"

HELP_TEXT = """Slash commands:
  /help             Show this help message
  /model [spec]     Show active model, list providers, '/model list', or switch live
                    (e.g. /model ollama/qwen2.5-coder:7b, /model groq/llama-3.3-70b-versatile)
  /plan             Show the current multi-phase execution plan and progress
  /stats            Show token usage, prompt cache hit rate, compaction savings and profile
  /tools            List registered tools and their risk tiers
  /memory           Show loaded persistent memory and index
  /docs             Show docs/index.md and list markdown files in docs/
  /clear            Clear the current conversation history and active plan
  /exit             Exit the REPL"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent", description=f"{APP_NAME} terminal AI agent.")
    parser.add_argument("task", nargs="*", help="Task to run once. Omit to start the REPL.")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDER_DEFAULTS),
        help="Model provider (e.g. openai, anthropic, gemini, groq, openrouter, ollama, lmstudio).",
    )
    parser.add_argument(
        "--model",
        help="Model name or provider/model shorthand (e.g. groq/llama-3.3-70b-versatile).",
    )
    parser.add_argument(
        "--base-url",
        metavar="URL",
        help="Custom OpenAI-compatible API base URL (e.g. http://localhost:1234/v1).",
    )
    parser.add_argument(
        "--api-key-env",
        metavar="VAR",
        help="Environment variable name holding the API key for a custom endpoint.",
    )
    parser.add_argument("--config", metavar="PATH", help="Path to a config.toml file.")
    parser.add_argument(
        "--tool-profile",
        choices=sorted(VALID_TOOL_PROFILES),
        help="Tool schema profile: auto (token-saving default), coding, or all.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        metavar="N",
        help="Override max model turns per task (integer >= 1).",
    )
    parser.add_argument("--no-memory", action="store_true", help="Do not load or save memory.")
    parser.add_argument(
        "--auto-approve-edits",
        action="store_true",
        help="Auto-approve non-destructive T1 edits inside allowed_roots.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show tool results and timings.")
    parser.add_argument("--version", action="store_true", help="Print the version and exit.")
    return parser


def _handle_model_command(arg: str, session: Session) -> None:
    current = session.agent.model
    active_provider = str(getattr(current, "provider_name", session.ctx.config.provider))
    active_model = str(getattr(current, "model", session.ctx.config.model))
    active_url = str(getattr(current, "base_url", ""))

    if not arg:
        loc = f" ({active_url})" if active_url else ""
        print(f"Active: {active_provider} / {active_model}{loc}")
        print("Built-in providers:")
        for name, default_model, ready in available_providers():
            env_var = PROVIDER_DEFAULTS[name]["env_var"]
            status = "ready" if ready else f"needs {env_var}"
            print(f"  {name:<14} default={default_model:<44} [{status}]")
        print("Tip: /model <provider>/<model> to switch, or /model list to query the endpoint.")
        return

    if arg.lower() == "list":
        if not isinstance(current, OpenAICompatModel):
            print("Listing endpoint models is supported on OpenAI-compatible providers.")
            return
        try:
            models = current.list_models()
        except RuntimeError as exc:
            print(f"Error: {exc}")
            return
        if not models:
            print("No models returned by the endpoint.")
            return
        for item in models[:40]:
            print(f"  - {item}")
        if len(models) > 40:
            print(f"  ... and {len(models) - 40} more")
        return

    low = arg.lower()
    cfg = session.ctx.config
    if low in VALID_PROVIDERS:
        preset = PROVIDER_DEFAULTS[low]
        new_cfg = replace(cfg, provider=low, model=preset["model"], base_url=preset["base_url"])
        explicit_provider = True
    else:
        spec_provider, spec_model = parse_model_spec(arg)
        if spec_provider is not None:
            preset = PROVIDER_DEFAULTS[spec_provider]
            new_cfg = replace(
                cfg,
                provider=spec_provider,
                model=spec_model,
                base_url=preset["base_url"],
            )
            explicit_provider = True
        else:
            # Keep active provider & endpoint, just change the model name
            new_cfg = replace(
                cfg,
                provider=active_provider if active_provider in VALID_PROVIDERS else cfg.provider,
                model=arg,
                base_url=active_url or cfg.base_url,
            )
            explicit_provider = True

    try:
        new_model = create_model(new_cfg, explicit_provider=explicit_provider, explicit_model=True)
    except ModelConfigError as exc:
        print(f"Could not switch model: {exc}")
        return
    session.agent.model = new_model
    session.ctx.config = new_cfg
    switched_provider = str(getattr(new_model, "provider_name", new_cfg.provider))
    switched_model = str(getattr(new_model, "model", new_cfg.model))
    print(f"Switched to {switched_provider} / {switched_model}.")


def handle_slash_command(line: str, session: Session) -> bool:
    """Handle one REPL slash command. Returns True to exit the REPL."""
    parts = line.strip().split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd in ("/exit", "/quit"):
        return True
    if cmd == "/help":
        print(HELP_TEXT)
    elif cmd == "/model":
        _handle_model_command(arg, session)
    elif cmd == "/plan":
        print(session.ctx.plan.format_summary())
    elif cmd == "/stats":
        usage = session.agent.usage
        cfg = session.ctx.config
        print(
            f"Profile: {cfg.tool_profile} | prompt_caching={cfg.prompt_caching} | "
            f"turns={session.agent.total_turns}"
        )
        print(f"Tokens:  {usage.format_compact()} | total={usage.total_tokens:,}")
        print(f"Context: compacted {session.agent.chars_saved:,} chars across session")
    elif cmd == "/tools":
        for spec in sorted(session.registry, key=lambda s: (s.tier.value, s.name)):
            print(f"  [{spec.tier.value}] {spec.name}: {spec.description}")
    elif cmd == "/memory":
        if session.memory is None:
            print("Memory is disabled (--no-memory).")
        else:
            loaded = session.memory.load_startup_prompt()
            print(loaded if loaded else "No memory files stored yet.")
    elif cmd == "/docs":
        index = read_docs_index_summary(session.ctx.cwd)
        docs_dir = session.ctx.cwd / "docs"
        md_files = sorted(docs_dir.rglob("*.md")) if docs_dir.is_dir() else []
        if index:
            print(index)
        elif md_files:
            for path in md_files:
                print(f"  - {path.relative_to(session.ctx.cwd).as_posix()}")
        else:
            print("No docs/ folder or markdown docs found.")
    elif cmd == "/clear":
        session.agent.clear()
        print("Conversation cleared.")
    else:
        print(f"Unknown command {cmd!r}. Type /help to see available commands.")
    return False


def run_once(session: Session, task: str, ui: TerminalUI) -> int:
    outcome = session.agent.run(task)
    ui.finish(outcome)
    return 0 if outcome.stop == "end_turn" else 1


def repl(session: Session, ui: TerminalUI, *, provider: str, model_name: str) -> int:
    ui.show_banner(provider=provider, model=model_name, cwd=session.ctx.cwd)
    while True:
        try:
            line = ui.input_fn(ui.prompt_text()).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.startswith("/"):
            if handle_slash_command(line, session):
                return 0
            continue
        try:
            outcome = session.agent.run(line)
        except KeyboardInterrupt:
            ui._break_line()
            print("[interrupted]")
            continue
        ui.finish(outcome)


def main(
    argv: Sequence[str] | None = None,
    *,
    model: ModelClient | None = None,
    input_fn: InputFn = input,
) -> int:
    """Run the CLI. Tests pass a fake model and input function."""
    args = build_parser().parse_args(argv)
    if args.version:
        print(f"agent {__version__}")
        return 0
    cwd = Path.cwd()
    load_dotenv(cwd / ".env")
    load_dotenv(GLOBAL_ENV_PATH)
    try:
        config = load_config(Path(args.config) if args.config else None, cwd=cwd)
        api_key_env = validate_env_var_name(args.api_key_env) if args.api_key_env else ""
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    explicit_provider = bool(args.provider)
    explicit_model = bool(args.model)
    updates: dict[str, Any] = {}

    chosen_provider = args.provider.strip().lower() if args.provider else None
    chosen_model = args.model.strip() if args.model else None
    if chosen_model and not chosen_provider:
        spec_provider, spec_model = parse_model_spec(chosen_model)
        if spec_provider is not None:
            chosen_provider = spec_provider
            chosen_model = spec_model
            explicit_provider = True

    if args.base_url and not chosen_provider:
        chosen_provider = "openai_compat"
        explicit_provider = True

    if chosen_provider:
        preset = PROVIDER_DEFAULTS[chosen_provider]
        updates["provider"] = chosen_provider
        if config.provider != chosen_provider:
            updates["base_url"] = preset["base_url"]
            if not chosen_model:
                updates["model"] = preset["model"]
    if chosen_model:
        updates["model"] = chosen_model
    if args.base_url:
        updates["base_url"] = args.base_url.strip().rstrip("/")
    if api_key_env:
        updates["api_key_env"] = api_key_env
    if args.tool_profile:
        updates["tool_profile"] = args.tool_profile
    if args.max_turns is not None:
        if args.max_turns < 1:
            print("Config error: --max-turns must be an integer >= 1.", file=sys.stderr)
            return 2
        updates["max_turns"] = args.max_turns
    if updates:
        config = replace(config, **updates)

    if model is None:
        try:
            model = create_model(
                config,
                explicit_provider=explicit_provider,
                explicit_model=explicit_model,
            )
        except ModelConfigError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    active_provider = str(getattr(model, "provider_name", config.provider))
    active_model = str(getattr(model, "model", config.model))
    ui = TerminalUI(verbose=args.verbose, input_fn=input_fn)
    session = build_session(
        config,
        cwd,
        model=model,
        confirm=ui.confirm,
        auto_approve_edits=args.auto_approve_edits,
        no_memory=args.no_memory,
        on_text=ui.on_text,
        on_event=ui.on_event,
    )
    try:
        if args.task:
            return run_once(session, " ".join(args.task), ui)
        return repl(session, ui, provider=active_provider, model_name=active_model)
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
