"""Tests for Virtual Slave ASCII banner and ANSI terminal styling."""

from __future__ import annotations

from pathlib import Path

from agent.ui import (
    APP_NAME,
    CLI_NAME,
    ROBOT_LINES,
    WORDMARK_LINES,
    Palette,
    TerminalUI,
    colorize_preview,
    render_banner,
)


def test_render_banner_plain_and_colored(tmp_path: Path) -> None:
    plain = render_banner(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        cwd=tmp_path,
        color=False,
    )
    assert "\x1b[" not in plain
    assert APP_NAME in plain
    assert "gemini: gemini-3.5-flash-lite" in plain
    assert "[o] [o]" in plain
    # Banner stays pure ASCII and fits comfortably in an 80-column terminal
    assert plain.isascii()
    assert max(len(line) for line in plain.splitlines()) <= 80

    colored = render_banner(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        cwd=tmp_path,
        color=True,
    )
    assert "\x1b[" in colored
    assert APP_NAME in colored


def test_robot_and_wordmark_align() -> None:
    assert len(ROBOT_LINES) == len(WORDMARK_LINES)


def test_colorize_preview_colors_diff_lines() -> None:
    diff = "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n context"
    assert colorize_preview(diff, Palette(False)) == diff
    colored = colorize_preview(diff, Palette(True))
    assert "\x1b[31m-old\x1b[0m" in colored
    assert "\x1b[32m+new\x1b[0m" in colored
    assert "\x1b[36m@@ -1 +1 @@\x1b[0m" in colored


def test_terminal_ui_prompt_uses_virtual_slave_name() -> None:
    ui = TerminalUI(color=False)
    assert f"{CLI_NAME}> " in ui.prompt_text()
