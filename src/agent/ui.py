"""Terminal presentation: ASCII logo banner, ANSI styling, and confirmation prompts."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent import __version__
from agent.ensemble import EnsembleRound
from agent.loop import RunOutcome
from agent.permissions import ConfirmRequest

APP_NAME = "Virtual Slave"
CLI_NAME = "virtual-slave"
InputFn = Callable[[str], str]

ROBOT_LINES: tuple[str, ...] = (
    "   .---------.  ",
    "  /  [o] [o]  \\ ",
    "  |   \\___/   | ",
    "  '---=====---' ",
    "     /|:::|\\    ",
    "    (_|:::|_)   ",
    "     _/   \\_    ",
    "                ",
)

WORDMARK_LINES: tuple[str, ...] = (
    r"__   __  ___  ___   _____  _   _    _    _     ",
    r"\ \ / / |_ _|| _ \ |_   _|| | | |  /_\  | |    ",
    r" \ V /   | | |   /   | |  | |_| | / _ \ | |__  ",
    r"  \_/   |___||_|_\   |_|   \___/ /_/ \_\|____| ",
    r" ___  _       _    __   __  ___                ",
    r"/ __|| |     /_\   \ \ / / | __|               ",
    r"\__ \| |__  / _ \   \ V /  | _|                ",
    r"|___/|____|/_/ \_\   \_/   |___|               ",
)


def _enable_windows_ansi() -> bool:
    """Enable Virtual Terminal Processing on Windows consoles when available."""
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        enable_vt = 0x0004
        return bool(kernel32.SetConsoleMode(handle, mode.value | enable_vt))
    except Exception:
        return False


def supports_color() -> bool:
    """True when stdout is an interactive terminal and NO_COLOR is not set."""
    if os.environ.get("NO_COLOR"):
        return False
    if not hasattr(sys.stdout, "isatty") or not sys.stdout.isatty():
        return False
    return _enable_windows_ansi()


class Palette:
    """Small ANSI color helper that becomes a no-op when color is disabled."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold_cyan(self, text: str) -> str:
        return self.wrap(text, "1;36")

    def bold_magenta(self, text: str) -> str:
        return self.wrap(text, "1;35")

    def bold_yellow(self, text: str) -> str:
        return self.wrap(text, "1;33")

    def bold_white(self, text: str) -> str:
        return self.wrap(text, "1;37")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36")

    def green(self, text: str) -> str:
        return self.wrap(text, "32")

    def red(self, text: str) -> str:
        return self.wrap(text, "31")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")


def short_args(args: dict[str, Any], limit: int = 80) -> str:
    text = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _fit_path(cwd: Path, limit: int = 54) -> str:
    text = str(cwd)
    if len(text) <= limit:
        return text
    return "..." + text[-(limit - 3) :]


def render_banner(
    *,
    provider: str,
    model: str,
    cwd: Path,
    color: bool = False,
) -> str:
    """Build the Virtual Slave ASCII logo and session status banner."""
    pal = Palette(color)
    rule = pal.dim("=" * 68)
    lines = ["", rule]
    for idx, (robot, word) in enumerate(zip(ROBOT_LINES, WORDMARK_LINES, strict=True)):
        styled_robot = pal.bold_magenta(robot)
        styled_word = pal.bold_cyan(word) if idx < 4 else pal.bold_yellow(word)
        lines.append(f" {styled_robot} {styled_word}")
    lines.append(rule)
    meta = f" {APP_NAME} v{__version__}  |  {provider}: {model}"
    if len(meta) > 78:
        meta = meta[:75] + "..."
    where = f" Workspace: {_fit_path(cwd)}"
    tips = " Commands: /help /model /ensemble /plan /stats /tools /memory /clear"
    lines.append(pal.bold_white(meta))
    lines.append(pal.dim(where))
    lines.append(pal.dim(tips))
    lines.append(rule)
    return "\n".join(lines)


def colorize_preview(preview: str, pal: Palette) -> str:
    """Colorize unified diff lines (+ green, - red, @@ cyan) while keeping plain text intact."""
    if not pal.enabled:
        return preview
    out: list[str] = []
    for line in preview.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            out.append(pal.bold_white(line))
        elif line.startswith("+"):
            out.append(pal.green(line))
        elif line.startswith("-"):
            out.append(pal.red(line))
        elif line.startswith("@@"):
            out.append(pal.cyan(line))
        else:
            out.append(line)
    return "\n".join(out)


class TerminalUI:
    """Streams model text, shows styled tool activity and asks confirmation prompts."""

    def __init__(
        self,
        verbose: bool = False,
        input_fn: InputFn = input,
        *,
        color: bool | None = None,
    ) -> None:
        self.verbose = verbose
        self.input_fn = input_fn
        self.palette = Palette(supports_color() if color is None else color)
        self._mid_line = False

    def prompt_text(self) -> str:
        return self.palette.bold_cyan(f"\n{CLI_NAME}> ")

    def show_banner(self, *, provider: str, model: str, cwd: Path) -> None:
        print(render_banner(provider=provider, model=model, cwd=cwd, color=self.palette.enabled))

    def on_text(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()
        self._mid_line = not text.endswith("\n")

    def _break_line(self) -> None:
        if self._mid_line:
            sys.stdout.write("\n")
            self._mid_line = False

    def on_event(self, event: str, data: dict[str, Any]) -> None:
        pal = self.palette
        if event == "phase_continue":
            self._break_line()
            phase = data.get("phase") or "next phase"
            remaining = data.get("remaining", 0)
            note = f"  [feedback loop] continuing to {phase} ({remaining} phase(s) left)"
            print(pal.dim(note), flush=True)
            return
        call = data["call"]
        if event == "tool_start":
            self._break_line()
            arrow = pal.bold_yellow("->")
            name = pal.cyan(call.name)
            args = pal.dim(f"({short_args(call.input)})")
            print(f"  {arrow} {name}{args}", flush=True)
        elif event == "tool_end":
            decision, result = data["decision"], data["result"]
            if not decision.allowed:
                print(f"     {pal.red('denied:')} {decision.reason}", flush=True)
            elif self.verbose:
                status = pal.green("ok") if result.ok else pal.red("error")
                preview = result.content[:300].replace("\n", " ")
                ms = pal.dim(f"in {data['duration_ms']} ms:")
                print(f"     {status} {ms} {preview}", flush=True)

    def on_ensemble_round(self, info: EnsembleRound) -> None:
        """Show a concise status line after a multi-model parallel round."""
        self._break_line()
        failed = info.total_count - info.ok_count
        health = f"{info.ok_count}/{info.total_count} ok"
        if failed:
            health += f", {failed} failed"
        if info.decision == "synthesized":
            detail = f"synthesized via {info.judge_label}"
        elif info.decision == "consensus":
            detail = f"consensus ({info.reason}; 0 judge tokens)"
        elif info.decision == "winner":
            suffix = f" - {info.reason}" if info.reason else ""
            detail = f"winner: {info.winner_label}{suffix}"
        else:
            detail = f"{info.decision}: {info.winner_label}"
        print(self.palette.dim(f"  [ensemble {health} | {detail}]"), flush=True)

    def finish(self, outcome: RunOutcome) -> None:
        self._break_line()
        if outcome.stop != "end_turn" or not outcome.text:
            if outcome.text:
                print(outcome.text)
        if self.verbose and (outcome.usage.total_tokens > 0 or outcome.chars_saved > 0):
            stats = (
                f"  [turns={outcome.turns} | {outcome.usage.format_compact()}"
                f" | compacted={outcome.chars_saved:,} chars]"
            )
            print(self.palette.dim(stats), flush=True)

    def confirm(self, request: ConfirmRequest) -> str:
        """Show the tool, its exact arguments and a preview, then ask y / n / a."""
        self._break_line()
        pal = self.palette
        label = " (replaces or moves existing data)" if request.destructive else ""
        header = f"[approval needed] {request.tool} - tier {request.tier}{label}"
        print(f"\n{pal.bold_yellow(header)}")
        print(pal.dim(json.dumps(request.args, indent=2, ensure_ascii=False)))
        if request.preview:
            print(colorize_preview(request.preview, pal))
        choices = (
            "[y] / [n] / [a] (always for this exact call)"
            if request.allow_always
            else "[y] / [n]"
        )
        try:
            return self.input_fn(pal.bold_white(f"Allow? {choices}: "))
        except EOFError:
            return "n"
