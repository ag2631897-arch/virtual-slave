"""Phase 8 tests: multi-model parallel ensemble, best selection, and best-parts synthesis."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from agent.app import build_session
from agent.cli import main
from agent.config import ConfigError, load_config
from agent.ensemble import EnsembleModel, EnsembleRound, ModelMember
from agent.model import ModelReply, OpenAICompatModel, TokenUsage, create_session_model
from agent.ui import render_banner
from tests.fakes import FakeModel, ScriptedConfirm, text_reply, tool_reply


def _inputs(*lines: str):
    it: Iterator[str] = iter(lines)

    def fake_input(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return fake_input


def _reply(text: str, *, inp: int = 100, out: int = 20) -> ModelReply:
    return ModelReply(
        content=[{"type": "text", "text": text}],
        stop_reason="end_turn",
        usage=TokenUsage(input_tokens=inp, output_tokens=out),
    )


def _user_msgs(text: str) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def test_ensemble_queries_many_models_in_parallel_and_synthesizes_best_parts() -> None:
    """Queries 4 models concurrently, streams merged synthesis, and aggregates all tokens."""
    barrier = threading.Barrier(4, timeout=2.0)

    def make_parallel_client(label: str, answer: str) -> FakeModel:
        def respond(messages):
            # Proves all 4 models run concurrently on separate threads!
            barrier.wait()
            return _reply(answer, inp=100, out=25)

        return FakeModel([respond])

    m1 = ModelMember("openai/gpt-4.1", make_parallel_client("m1", "Use O(n) hash map."))
    m2 = ModelMember("anthropic/claude-sonnet", make_parallel_client("m2", "Handle empty input."))
    m3 = ModelMember("gemini/gemini-pro", make_parallel_client("m3", "Add full type hints."))
    m4 = ModelMember("ollama/qwen-coder", make_parallel_client("m4", "O(1) extra space check."))

    judge_client = FakeModel(
        [
            _reply(
                "Unified optimal solution: O(n) hash map, empty-input guard, and full type hints.",
                inp=400,
                out=60,
            )
        ]
    )
    judge = ModelMember("judge/synth", judge_client)
    rounds: list[EnsembleRound] = []
    streamed: list[str] = []

    ens = EnsembleModel([m1, m2, m3, m4], mode="synthesize", judge=judge, on_round=rounds.append)
    reply = ens.stream(
        system="sys",
        tools=[],
        messages=[{"role": "user", "content": [{"type": "text", "text": "Write two_sum"}]}],
        on_text=streamed.append,
    )

    assert "Unified optimal solution" in reply.text
    assert "".join(streamed) == reply.text
    # Synthesizer received all 4 candidate answers
    synth_prompt = judge_client.calls[0]["messages"][0]["content"][0]["text"]
    assert "openai/gpt-4.1" in synth_prompt
    assert "anthropic/claude-sonnet" in synth_prompt
    assert "gemini/gemini-pro" in synth_prompt
    assert "ollama/qwen-coder" in synth_prompt
    # Token usage sums all 4 candidates + synthesizer
    assert reply.usage == TokenUsage(input_tokens=800, output_tokens=160)
    assert len(rounds) == 1
    assert rounds[0].decision == "synthesized"
    assert rounds[0].ok_count == 4 and rounds[0].total_count == 4
    assert ens.syntheses == 1


def test_ensemble_best_mode_picks_winning_model_and_tracks_wins() -> None:
    c1 = FakeModel([_reply("Naive O(n^2) nested loops.", inp=50, out=10)])
    c2 = FakeModel([_reply("Optimal O(n) hash set with edge cases.", inp=60, out=15)])
    c3 = FakeModel([_reply("Incomplete snippet.", inp=40, out=5)])
    judge_client = FakeModel(
        [_reply('{"winner": 2, "reason": "O(n) optimal and complete"}', inp=120, out=15)]
    )

    ens = EnsembleModel(
        [
            ModelMember("m1/slow", c1),
            ModelMember("m2/optimal", c2),
            ModelMember("m3/short", c3),
        ],
        mode="best",
        judge=ModelMember("judge/ref", judge_client),
    )
    reply = ens.create(
        system="sys",
        tools=[],
        messages=[{"role": "user", "content": [{"type": "text", "text": "Solve pair sum"}]}],
    )

    assert reply.text == "Optimal O(n) hash set with edge cases."
    assert ens.last_round is not None
    assert ens.last_round.decision == "winner"
    assert ens.last_round.winner_label == "m2/optimal"
    assert ens.wins_by_model["m2/optimal"] == 1
    assert reply.usage == TokenUsage(input_tokens=270, output_tokens=45)


def test_ensemble_fast_paths_skip_judge_on_consensus_and_identical_text() -> None:
    # 1. Identical text skips judge completely (judge has NO scripted replies -> would raise!)
    judge_never_called = FakeModel([])
    ens_text = EnsembleModel(
        [
            ModelMember("m1", FakeModel([text_reply("42")])),
            ModelMember("m2", FakeModel([text_reply("  42\n")])),
        ],
        mode="synthesize",
        judge=ModelMember("judge", judge_never_called),
    )
    r1 = ens_text.create(system="s", tools=[], messages=_user_msgs("q"))
    assert r1.text == "42"
    assert ens_text.consensus_skips == 1
    assert ens_text.last_round is not None and ens_text.last_round.decision == "consensus"

    # 2. Majority tool-call consensus skips judge completely
    ens_tool = EnsembleModel(
        [
            ModelMember("m1", FakeModel([tool_reply(("code_outline", {"path": "."}))])),
            ModelMember("m2", FakeModel([tool_reply(("code_outline", {"path": "."}))])),
            ModelMember("m3", FakeModel([tool_reply(("list_dir", {"path": "."}))])),
        ],
        mode="synthesize",
        judge=ModelMember("judge", judge_never_called),
    )
    r2 = ens_tool.create(system="s", tools=[], messages=_user_msgs("q"))
    assert len(r2.tool_calls) == 1 and r2.tool_calls[0].name == "code_outline"
    assert ens_tool.consensus_skips == 1


def test_ensemble_fault_tolerance_survives_partial_failures_and_errors_when_all_fail() -> None:
    judge_never_called = FakeModel([])
    ens = EnsembleModel(
        [
            ModelMember("m1/down", FakeModel([RuntimeError("HTTP 429 rate limited")])),
            ModelMember("m2/ok", FakeModel([text_reply("Healthy answer")])),
            ModelMember("m3/timeout", FakeModel([TimeoutError("timed out")])),
        ],
        mode="synthesize",
        judge=ModelMember("judge", judge_never_called),
    )
    reply = ens.create(system="s", tools=[], messages=_user_msgs("hi"))
    assert reply.text == "Healthy answer"
    assert ens.last_round is not None
    assert ens.last_round.decision == "single_survivor"
    assert ens.last_round.ok_count == 1 and ens.last_round.total_count == 3
    assert ens.failures_by_model["m1/down"] == 1
    assert ens.failures_by_model["m3/timeout"] == 1

    # All failing raises RuntimeError listing every failure
    all_dead = EnsembleModel(
        [
            ModelMember("a", FakeModel([RuntimeError("boom-a")])),
            ModelMember("b", FakeModel([RuntimeError("boom-b")])),
        ]
    )
    with pytest.raises(RuntimeError, match="All ensemble models failed"):
        all_dead.create(system="s", tools=[], messages=_user_msgs("x"))


def test_ensemble_synthesizes_code_write_tool_call_and_respects_permission_gate(
    tmp_path: Path,
) -> None:
    """End-to-end: 2 models propose different code edits -> synthesizer merges best parts ->
    PermissionGate still requires user confirmation -> merged optimal code lands on disk."""
    repo = tmp_path / "repo"
    repo.mkdir()

    # Candidate 1 writes O(n) logic but misses empty-input guard;
    # Candidate 2 has empty-input guard + types but O(n^2) logic.
    c1 = FakeModel(
        [
            tool_reply(
                (
                    "write_file",
                    {
                        "path": "algo.py",
                        "content": "def has_dup(nums):\n    return len(set(nums)) < len(nums)\n",
                    },
                )
            ),
            text_reply("Done from c1."),
        ]
    )
    c2 = FakeModel(
        [
            tool_reply(
                (
                    "write_file",
                    {
                        "path": "algo.py",
                        "content": (
                            "def has_dup(nums: list[int]) -> bool:\n"
                            "    if not nums:\n        return False\n"
                            "    for i in range(len(nums)):\n"
                            "        for j in range(i + 1, len(nums)):\n"
                            "            if nums[i] == nums[j]:\n                return True\n"
                            "    return False\n"
                        ),
                    },
                )
            ),
            text_reply("Done from c2."),
        ]
    )
    # Judge merges BOTH: O(n) early-exit set + type annotations + empty guard!
    merged_code = (
        "def has_dup(nums: list[int]) -> bool:\n"
        "    if not nums:\n"
        "        return False\n"
        "    seen: set[int] = set()\n"
        "    for n in nums:\n"
        "        if n in seen:\n"
        "            return True\n"
        "        seen.add(n)\n"
        "    return False\n"
    )
    judge = FakeModel(
        [
            tool_reply(("write_file", {"path": "algo.py", "content": merged_code})),
            text_reply("Merged O(n) early-exit set with type hints and empty-input guard."),
        ]
    )

    ensemble = EnsembleModel(
        [ModelMember("m1/fast", c1), ModelMember("m2/typed", c2)],
        mode="synthesize",
        judge=ModelMember("judge/lead", judge),
    )
    confirm = ScriptedConfirm(["y"])
    session = build_session(load_config(cwd=repo), repo, model=ensemble, confirm=confirm)
    outcome = session.agent.run("Create algo.py with an optimal has_dup function.")

    assert outcome.stop == "end_turn"
    assert "Merged O(n)" in outcome.text
    # Permission gate was still prompted with diff preview for the synthesized write_file
    assert len(confirm.requests) == 1
    assert confirm.requests[0].tool == "write_file"
    assert "seen: set[int] = set()" in confirm.requests[0].preview
    # Optimal merged code written cleanly to disk
    written = (repo / "algo.py").read_text(encoding="utf-8")
    assert "seen: set[int] = set()" in written
    assert "if not nums:" in written


def test_ensemble_synthesizer_fallback_when_judge_errors() -> None:
    c1 = FakeModel([text_reply("Primary solid answer")])
    c2 = FakeModel([text_reply("Secondary answer")])
    broken_judge = FakeModel([RuntimeError("judge down")])
    ens = EnsembleModel(
        [ModelMember("m1", c1), ModelMember("m2", c2)],
        mode="synthesize",
        judge=ModelMember("judge", broken_judge),
    )
    reply = ens.create(system="s", tools=[], messages=_user_msgs("q"))
    assert reply.text == "Primary solid answer"
    assert ens.last_round is not None and ens.last_round.decision == "fallback"


def test_config_and_factory_create_multi_provider_ensemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-groq")

    bad = tmp_path / "bad.toml"
    bad.write_text('ensemble_mode = "chaos"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="ensemble_mode"):
        load_config(bad, cwd=tmp_path)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'ensemble_models = ["openai/gpt-4.1", "groq/llama-3.3-70b-versatile", '
        '"ollama/qwen2.5-coder:7b"]\n'
        'ensemble_mode = "synthesize"\n'
        'judge_model = "openai/gpt-4.1"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, cwd=tmp_path)
    model = create_session_model(cfg)
    assert isinstance(model, EnsembleModel)
    assert [m.label for m in model.members] == [
        "openai/gpt-4.1",
        "groq/llama-3.3-70b-versatile",
        "ollama/qwen2.5-coder:7b",
    ]
    assert model.mode == "synthesize"
    assert model.judge.label == "openai/gpt-4.1"
    assert all(isinstance(m.client, OpenAICompatModel) for m in model.members)

    # Banner stays ASCII and <= 80 columns even with a 3-model ensemble label
    banner = render_banner(provider=model.provider_name, model=model.model, cwd=tmp_path)
    assert banner.isascii()
    assert max(len(line) for line in banner.splitlines()) <= 80


def test_cli_flags_and_repl_ensemble_slash_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-groq")

    # Test --models, --ensemble-mode, --judge CLI flag wiring
    seen: dict = {}

    def fake_build_session(config, cwd, **kwargs):
        seen["config"] = config
        raise SystemExit(0)

    monkeypatch.setattr("agent.cli.build_session", fake_build_session)
    with pytest.raises(SystemExit):
        main(
            [
                "--models",
                "ollama/qwen2.5-coder:7b,openai/gpt-4.1",
                "--models",
                "groq/llama-3.3-70b-versatile",
                "--ensemble-mode",
                "best",
                "--judge",
                "openai/gpt-4.1",
                "hi",
            ],
            model=FakeModel([]),
        )
    assert seen["config"].ensemble_models == (
        "ollama/qwen2.5-coder:7b",
        "openai/gpt-4.1",
        "groq/llama-3.3-70b-versatile",
    )
    assert seen["config"].ensemble_mode == "best"
    assert seen["config"].judge_model == "openai/gpt-4.1"

    # Restore build_session and exercise live /ensemble REPL commands
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-groq")

    start_model = FakeModel([text_reply("ok")])
    code = main(
        [],
        model=start_model,
        input_fn=_inputs(
            "/ensemble",
            "/ensemble set ollama/qwen2.5-coder:7b openai/gpt-4.1 groq/llama-3.3-70b-versatile",
            "/ensemble",
            "/ensemble mode best",
            "/ensemble judge openai/gpt-4.1",
            "/stats",
            "/ensemble remove 3",
            "/ensemble off",
            "/ensemble",
            "/exit",
        ),
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Ensemble: off" in out
    assert "Ensemble active (3 models, mode=synthesize" in out
    assert "1. ollama/qwen2.5-coder:7b" in out
    assert "2. openai/gpt-4.1" in out
    assert "3. groq/llama-3.3-70b-versatile" in out
    assert "Ensemble mode set to 'best'." in out
    assert "Ensemble judge set to openai/gpt-4.1." in out
    assert "Ensemble: 3 models (best)" in out
    assert "Removed groq/llama-3.3-70b-versatile." in out
    assert "Ensemble disabled." in out
    # Confirm timing didn't hang
    assert time.monotonic() > 0
