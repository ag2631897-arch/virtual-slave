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
    VALID_ENSEMBLE_MODES,
    VALID_PROVIDERS,
    VALID_TOOL_PROFILES,
    ConfigError,
    load_config,
    load_dotenv,
    parse_model_spec,
    validate_env_var_name,
)
from agent.ensemble import EnsembleModel, ModelMember, RoundCallback
from agent.model import (
    ModelClient,
    ModelConfigError,
    OpenAICompatModel,
    available_providers,
    create_model,
    create_model_for_spec,
    create_session_model,
)
from agent.tools.docs import read_docs_index_summary
from agent.ui import APP_NAME, InputFn, TerminalUI, short_args

__all__ = ["TerminalUI", "build_parser", "handle_slash_command", "main", "short_args"]

GLOBAL_ENV_PATH = Path.home() / ".config" / "agent" / ".env"

HELP_TEXT = """Slash commands:
  /help             Show this help message
  /model [spec]     Show active model, list providers, '/model list', or switch live
                    (e.g. /model ollama/qwen2.5-coder:7b, /model groq/llama-3.3-70b-versatile)
  /ensemble [...]   Manage multi-model parallel mode:
                    /ensemble                      Show active models, mode, judge & win stats
                    /ensemble add <m1> [m2 ...]    Add 1+ models to run simultaneously
                    /ensemble set <m1> <m2> [...]  Set exact list of parallel models
                    /ensemble remove <idx|name>    Remove a model from the ensemble
                    /ensemble mode <synthesize|best>  Merge best parts or pick single winner
                    /ensemble judge <spec|auto>    Set or reset the judge/synthesizer model
                    /ensemble off                  Return to single-model mode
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
        "--models",
        action="append",
        metavar="SPECS",
        help=(
            "Run multiple AI models simultaneously (comma-separated or repeatable, e.g. "
            "--models openai/gpt-4.1,gemini/gemini-2.5-pro,ollama/qwen2.5-coder:7b)."
        ),
    )
    parser.add_argument(
        "--ensemble-mode",
        choices=sorted(VALID_ENSEMBLE_MODES),
        help="Multi-model mode: synthesize (merge best parts, default) or best (pick winner).",
    )
    parser.add_argument(
        "--judge",
        metavar="SPEC",
        help="Judge/synthesizer model for multi-model mode (defaults to first model).",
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
    session.ctx.config = replace(new_cfg, ensemble_models=(), judge_model="")
    switched_provider = str(getattr(new_model, "provider_name", new_cfg.provider))
    switched_model = str(getattr(new_model, "model", new_cfg.model))
    print(f"Switched to {switched_provider} / {switched_model}.")


def _split_model_specs(items: Sequence[str]) -> list[str]:
    specs: list[str] = []
    for item in items:
        for piece in item.replace(",", " ").split():
            cleaned = piece.strip()
            if cleaned and cleaned not in specs:
                specs.append(cleaned)
    return specs


def _member_label(client: ModelClient, fallback_provider: str, fallback_model: str) -> str:
    prov = str(getattr(client, "provider_name", fallback_provider))
    mod = str(getattr(client, "model", fallback_model))
    return f"{prov}/{mod}"


def _handle_ensemble_command(
    arg: str,
    session: Session,
    *,
    on_round: RoundCallback | None = None,
) -> None:
    current = session.agent.model
    cfg = session.ctx.config
    is_ensemble = isinstance(current, EnsembleModel)

    if not arg:
        if not is_ensemble:
            label = _member_label(current, cfg.provider, cfg.model)
            print(f"Ensemble: off (single model: {label})")
            print("Tip: /ensemble add <provider/model> [<provider/model> ...] to run multiple AI")
            print("     models in parallel, or /ensemble set <m1> <m2> [m3 ...].")
            return
        print(
            f"Ensemble: {len(current.members)} models | mode={current.mode} | "
            f"judge={current.judge.label}"
        )
        for idx, member in enumerate(current.members, start=1):
            wins = current.wins_by_model.get(member.label, 0)
            fails = current.failures_by_model.get(member.label, 0)
            mark = " (judge)" if member.label == current.judge.label else ""
            print(f"  {idx}. {member.label}{mark}  [wins={wins}, fails={fails}]")
        print(
            f"Rounds: {current.rounds} | synthesized={current.syntheses} | "
            f"consensus_skips={current.consensus_skips}"
        )
        return

    tokens = arg.split()
    sub = tokens[0].lower()
    rest = tokens[1:]

    if sub == "off":
        if not is_ensemble:
            print("Ensemble is already off.")
            return
        primary = current.members[0]
        session.agent.model = primary.client
        session.ctx.config = replace(cfg, ensemble_models=(), judge_model="")
        print(f"Ensemble disabled. Active single model: {primary.label}.")
        return

    if sub == "mode":
        if not rest or rest[0].lower() not in VALID_ENSEMBLE_MODES:
            choices = ", ".join(sorted(VALID_ENSEMBLE_MODES))
            print(f"Usage: /ensemble mode <{choices}>")
            return
        new_mode = rest[0].lower()
        session.ctx.config = replace(cfg, ensemble_mode=new_mode)
        if is_ensemble:
            current.mode = new_mode
        print(f"Ensemble mode set to {new_mode!r}.")
        return

    if sub == "judge":
        if not rest:
            print("Usage: /ensemble judge <provider/model|auto>")
            return
        target_spec = rest[0].strip()
        if target_spec.lower() == "auto":
            session.ctx.config = replace(cfg, judge_model="")
            if is_ensemble:
                current.judge = current.members[0]
                print(f"Ensemble judge reset to primary ({current.judge.label}).")
            else:
                print("Ensemble judge reset to auto.")
            return
        try:
            j_label, j_client = create_model_for_spec(cfg, target_spec)
        except ModelConfigError as exc:
            print(f"Could not configure judge model: {exc}")
            return
        session.ctx.config = replace(cfg, judge_model=j_label)
        if is_ensemble:
            existing = next((m for m in current.members if m.label == j_label), None)
            current.judge = existing if existing is not None else ModelMember(j_label, j_client)
        print(f"Ensemble judge set to {j_label}.")
        return

    if sub in ("add", "set"):
        specs = _split_model_specs(rest)
        if not specs:
            print(f"Usage: /ensemble {sub} <provider/model> [<provider/model> ...]")
            return
        members: list[ModelMember] = []
        if sub == "add":
            if is_ensemble:
                members.extend(current.members)
            else:
                members.append(
                    ModelMember(_member_label(current, cfg.provider, cfg.model), current)
                )
        seen = {m.label for m in members}
        added: list[str] = []
        for spec in specs:
            try:
                label, client = create_model_for_spec(cfg, spec)
            except ModelConfigError as exc:
                print(f"Could not add {spec!r}: {exc}")
                return
            if label not in seen:
                seen.add(label)
                members.append(ModelMember(label, client))
                added.append(label)
        if len(members) == 1:
            session.agent.model = members[0].client
            session.ctx.config = replace(cfg, ensemble_models=(members[0].label,))
            print(f"Active single model: {members[0].label} (add another to run in parallel).")
            return
        existing_judge = current.judge if is_ensemble else None
        callback = current.on_round if is_ensemble and current.on_round is not None else on_round
        ensemble = EnsembleModel(
            members,
            mode=cfg.ensemble_mode,
            judge=existing_judge,
            on_round=callback,
        )
        session.agent.model = ensemble
        session.ctx.config = replace(cfg, ensemble_models=tuple(m.label for m in members))
        note = f"Added {', '.join(added)}. " if sub == "add" and added else ""
        print(
            f"{note}Ensemble active ({len(members)} models, mode={ensemble.mode}, "
            f"judge={ensemble.judge.label})."
        )
        return

    if sub == "remove":
        if not is_ensemble:
            print("Ensemble is not active.")
            return
        if not rest:
            print("Usage: /ensemble remove <index|model_name>")
            return
        needle = rest[0].strip()
        removed: ModelMember | None = None
        if needle.isdigit():
            idx = int(needle) - 1
            if 0 <= idx < len(current.members):
                removed = current.members[idx]
        else:
            low_needle = needle.lower()
            removed = next(
                (m for m in current.members if m.label.lower() == low_needle),
                None,
            ) or next((m for m in current.members if low_needle in m.label.lower()), None)
        if removed is None:
            print(f"Model {needle!r} not found in active ensemble.")
            return
        remaining = [m for m in current.members if m.label != removed.label]
        if len(remaining) == 1:
            session.agent.model = remaining[0].client
            session.ctx.config = replace(cfg, ensemble_models=(), judge_model="")
            print(f"Removed {removed.label}. Back to single model: {remaining[0].label}.")
            return
        new_judge = current.judge if current.judge.label != removed.label else remaining[0]
        current.members = remaining
        current.judge = new_judge
        session.ctx.config = replace(cfg, ensemble_models=tuple(m.label for m in remaining))
        print(f"Removed {removed.label}. Ensemble now has {len(remaining)} models.")
        return

    print("Unknown /ensemble action. Use: add, set, remove, mode, judge, off (or /ensemble).")


def handle_slash_command(
    line: str,
    session: Session,
    *,
    on_round: RoundCallback | None = None,
) -> bool:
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
    elif cmd == "/ensemble":
        _handle_ensemble_command(arg, session, on_round=on_round)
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
        if isinstance(session.agent.model, EnsembleModel):
            ens = session.agent.model
            print(
                f"Ensemble: {len(ens.members)} models ({ens.mode}) | rounds={ens.rounds} | "
                f"synthesized={ens.syntheses} | consensus_skips={ens.consensus_skips}"
            )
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
            if handle_slash_command(line, session, on_round=ui.on_ensemble_round):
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
    if args.models:
        parsed_models = _split_model_specs(args.models)
        if chosen_model:
            primary_spec = (
                f"{chosen_provider}/{chosen_model}"
                if chosen_provider and "/" not in chosen_model
                else chosen_model
            )
            if primary_spec not in parsed_models:
                parsed_models.insert(0, primary_spec)
        updates["ensemble_models"] = tuple(parsed_models)
    if args.ensemble_mode:
        updates["ensemble_mode"] = args.ensemble_mode
    if args.judge:
        updates["judge_model"] = args.judge.strip()
    if args.max_turns is not None:
        if args.max_turns < 1:
            print("Config error: --max-turns must be an integer >= 1.", file=sys.stderr)
            return 2
        updates["max_turns"] = args.max_turns
    if updates:
        config = replace(config, **updates)

    ui = TerminalUI(verbose=args.verbose, input_fn=input_fn)
    if model is None:
        try:
            model = create_session_model(
                config,
                explicit_provider=explicit_provider,
                explicit_model=explicit_model,
                on_round=ui.on_ensemble_round,
            )
        except ModelConfigError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    active_provider = str(getattr(model, "provider_name", config.provider))
    active_model = str(getattr(model, "model", config.model))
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
