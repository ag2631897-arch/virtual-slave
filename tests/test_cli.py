"""CLI: one-shot and REPL modes with a fake model, run inside a temp directory."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.cli import main
from agent.model import AnthropicModel
from tests.fakes import FakeModel, text_reply, tool_reply


def inputs(*lines: str):
    it: Iterator[str] = iter(lines)

    def fake_input(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return fake_input


@pytest.fixture(autouse=True)
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_one_shot_prints_streamed_answer(capsys) -> None:
    model = FakeModel([text_reply("the answer")])
    assert main(["what", "is", "it"], model=model) == 0
    assert "the answer" in capsys.readouterr().out
    assert model.calls[0]["messages"][0]["content"][0]["text"] == "what is it"


def test_one_shot_shows_tool_calls(capsys, tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    model = FakeModel([tool_reply(("read_file", {"path": "notes.txt"})), text_reply("read it")])
    assert main(["read notes"], model=model) == 0
    out = capsys.readouterr().out
    assert '-> read_file(path="notes.txt")' in out
    assert "read it" in out


def test_repl_runs_until_exit(capsys) -> None:
    model = FakeModel([text_reply("first answer"), text_reply("second answer")])
    assert main([], model=model, input_fn=inputs("hello", "", "again", "/exit")) == 0
    out = capsys.readouterr().out
    assert "first answer" in out and "second answer" in out
    assert len(model.calls[1]["messages"]) == 3


def test_repl_exits_on_eof() -> None:
    assert main([], model=FakeModel([]), input_fn=inputs()) == 0


def test_missing_api_key_is_reported(capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["hi"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_bad_config_is_reported(capsys, tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("max_turns = 0\n", encoding="utf-8")
    assert main(["--config", str(bad), "hi"], model=FakeModel([])) == 2
    assert "Config error" in capsys.readouterr().err


def test_model_flag_overrides_config(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_build_session(config, cwd, **kwargs):
        seen["model"] = config.model
        raise SystemExit(0)

    monkeypatch.setattr("agent.cli.build_session", fake_build_session)
    with pytest.raises(SystemExit):
        main(["--model", "my-model", "hi"], model=FakeModel([]))
    assert seen["model"] == "my-model"


def test_anthropic_model_converts_sdk_response() -> None:
    message = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(type="text", text="Let me look."),
            SimpleNamespace(type="tool_use", id="toolu_9", name="read_file", input={"path": "a"}),
        ],
    )
    captured = {}

    def create(**params):
        captured.update(params)
        return message

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    reply = AnthropicModel("model-x", 100, client=client).create(
        system="s", tools=[], messages=[{"role": "user", "content": "hi"}]
    )
    assert captured["model"] == "model-x" and "tools" not in captured
    assert reply.text == "Let me look."
    assert reply.tool_calls[0].name == "read_file"
    assert reply.stop_reason == "tool_use"
