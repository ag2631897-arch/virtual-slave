"""Tests for REPL slash commands (/help, /tools, /memory, /docs, /clear, /exit) & --no-memory."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from agent.cli import main
from tests.fakes import FakeModel, text_reply


def inputs(*lines: str):
    it: Iterator[str] = iter(lines)

    def fake_input(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return fake_input


def test_repl_slash_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "index.md").write_text("# Docs index\n- [api.md](api.md): API\n")

    model = FakeModel([text_reply("hi there"), text_reply("fresh start")])
    code = main(
        [],
        model=model,
        input_fn=inputs(
            "/help",
            "/tools",
            "/memory",
            "/docs",
            "hello",
            "/clear",
            "after clear",
            "/nope",
            "/exit",
        ),
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "/help" in out and "/clear" in out
    assert "[T0] read_file" in out and "[T2] run_shell" in out
    assert "No memory files stored yet." in out
    assert "[api.md](api.md): API" in out
    assert "Conversation cleared." in out
    assert "Unknown command '/nope'" in out
    # After /clear, second prompt starts a fresh message list of length 1
    assert len(model.calls[1]["messages"]) == 1


def test_no_memory_flag_skips_memory_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    mem_dir = tmp_path / ".agent" / "memory"
    mem_dir.mkdir(parents=True)
    (mem_dir / "preferences.md").write_text(
        "---\nname: preferences\ndescription: prefs\nupdated: 2026-12-05\n---\n- SecretPref\n",
        encoding="utf-8",
    )

    model = FakeModel([text_reply("ok")])
    assert main(["--no-memory", "hi"], model=model) == 0
    assert "SecretPref" not in model.calls[0]["system"]
