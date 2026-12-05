"""Phase 7 tests: phased planning, feedback loops, AST analysis, patching & token efficiency."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.app import build_session
from agent.cli import main
from agent.config import ConfigError, load_config
from agent.context import ToolContext
from agent.loop import Agent, trim_messages_with_stats
from agent.model import AnthropicModel, ModelReply, OpenAICompatModel, TokenUsage
from agent.permissions import PermissionGate, deny_all
from agent.registry import MAX_OUTPUT_CHARS, Registry, ToolCall
from agent.tools import CORE_CODING_TOOLS, select_tool_names
from agent.tools.code import compact_shell_output
from tests.fakes import FakeModel, ScriptedConfirm, text_reply, tool_reply, tool_results


def _run(registry: Registry, ctx: ToolContext, name: str, **args):
    return registry.run(ToolCall(id="1", name=name, input=args), ctx)


def _inputs(*lines: str):
    it: Iterator[str] = iter(lines)

    def fake_input(prompt: str) -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    return fake_input


# --- Planning tools (set_plan, update_phase, get_plan) ---


def test_plan_tools_lifecycle_and_errors(registry: Registry, ctx: ToolContext) -> None:
    empty = _run(registry, ctx, "get_plan")
    assert empty.ok and "No active task plan" in empty.content

    no_plan = _run(registry, ctx, "update_phase", phase_id=1, status="done")
    assert not no_plan.ok and "No active plan" in no_plan.content

    created = _run(
        registry,
        ctx,
        "set_plan",
        goal="Build O(1) LRU cache",
        phases=[
            {
                "title": "Core data structure",
                "goal": "Hash map + doubly linked list",
                "verify": "analyze_code",
            },
            {
                "title": "Unit tests",
                "goal": "Test eviction and edge cases",
                "verify": "pytest -q",
            },
        ],
    )
    assert created.ok
    assert "[>] P1 Core data structure" in created.content
    assert "[ ] P2 Unit tests" in created.content

    # Completing P1 auto-advances P2 to in_progress
    step1 = _run(
        registry, ctx, "update_phase", phase_id=1, status="done", notes="O(1) get/put verified"
    )
    assert step1.ok
    assert "[x] P1 Core data structure" in step1.content
    assert "[>] P2 Unit tests" in step1.content
    assert "Next: P2" in step1.content

    # Invalid phase id fails cleanly
    bad_id = _run(registry, ctx, "update_phase", phase_id=9, status="done")
    assert not bad_id.ok and "not found" in bad_id.content

    # Complete P2
    step2 = _run(registry, ctx, "update_phase", phase_id=2, status="done", notes="pytest green")
    assert step2.ok and "all phases complete" in step2.content
    assert not ctx.plan.has_incomplete_work()


def test_loop_continues_until_all_phases_complete(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    events: list[str] = []

    model = FakeModel(
        [
            tool_reply(
                (
                    "set_plan",
                    {
                        "goal": "Two-phase build",
                        "phases": [
                            {"title": "Phase one", "goal": "First step"},
                            {"title": "Phase two", "goal": "Second step"},
                        ],
                    },
                )
            ),
            tool_reply(("update_phase", {"phase_id": 1, "status": "done"})),
            # Model tries to stop early while Phase 2 is still in_progress!
            text_reply("Finished phase 1."),
            # Feedback loop nudges it back in; it finishes Phase 2 and stops cleanly.
            tool_reply(("update_phase", {"phase_id": 2, "status": "done", "notes": "verified"})),
            text_reply("All phases built and verified."),
        ]
    )
    session = build_session(
        load_config(cwd=repo), repo, model=model, on_event=lambda e, d: events.append(e)
    )
    outcome = session.agent.run("Build two phases")

    assert outcome.stop == "end_turn"
    assert "All phases built" in outcome.text
    assert "phase_continue" in events
    assert not session.ctx.plan.has_incomplete_work()


def test_loop_does_not_nag_when_user_denies_call_or_phase_blocked(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    # Case 1: user denies a T1 write -> loop respects denial and stops on end_turn
    model = FakeModel(
        [
            tool_reply(
                (
                    "set_plan",
                    {"goal": "Edit file", "phases": [{"title": "Write", "goal": "Write a.py"}]},
                )
            ),
            tool_reply(("write_file", {"path": "a.py", "content": "x = 1\n"})),
            text_reply("Write was denied by user; stopping as requested."),
        ]
    )
    session = build_session(load_config(cwd=repo), repo, model=model, confirm=deny_all)
    outcome = session.agent.run("Write a.py")
    assert outcome.stop == "end_turn"
    assert "denied" in outcome.text

    # Case 2: phase marked blocked -> loop stops cleanly without continuing
    model2 = FakeModel(
        [
            tool_reply(
                (
                    "set_plan",
                    {"goal": "Blocked task", "phases": [{"title": "Clarify", "goal": "Ask user"}]},
                )
            ),
            tool_reply(
                ("update_phase", {"phase_id": 1, "status": "blocked", "notes": "Need spec"})
            ),
            text_reply("Blocked pending specification."),
        ]
    )
    session2 = build_session(load_config(cwd=repo), repo, model=model2)
    outcome2 = session2.agent.run("Do blocked task")
    assert outcome2.stop == "end_turn"
    assert outcome2.turns == 3


# --- code_outline ---


def test_code_outline_maps_python_and_js_and_skips_noise(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    (workdir / "src").mkdir()
    (workdir / "src" / "cache.py").write_text(
        "from collections import OrderedDict\n\n"
        "class LRUCache:\n"
        "    def __init__(self, cap: int) -> None:\n"
        "        self.cap = cap\n\n"
        "    def get(self, key: str) -> int | None:\n"
        "        return None\n",
        encoding="utf-8",
    )
    (workdir / "src" / "util.ts").write_text(
        "export class RateLimiter {}\n"
        "export async function checkLimit(id: string) { return true; }\n",
        encoding="utf-8",
    )
    (workdir / "__pycache__").mkdir()
    (workdir / "__pycache__" / "junk.py").write_text("def hidden(): pass\n", encoding="utf-8")

    res = _run(registry, ctx, "code_outline", path=".")
    assert res.ok
    assert "class LRUCache" in res.content
    assert "def get(self, key: str) -> int | None" in res.content
    assert "imports: collections" in res.content
    assert "RateLimiter" in res.content and "checkLimit" in res.content
    assert "hidden" not in res.content

    missing = _run(registry, ctx, "code_outline", path="no_such_dir")
    assert not missing.ok and "Path not found" in missing.content

    escaped = _run(registry, ctx, "code_outline", path="../outside")
    assert not escaped.ok and "outside the allowed roots" in escaped.content


# --- analyze_code ---


def test_analyze_code_detects_complexity_and_backend_pitfalls(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    bad_code = (
        "import re, requests\n\n"
        "def slow_fn(items: list[int], seen: list[int], acc=[]):\n"
        "    out = ''\n"
        "    for x in items:\n"
        "        if x in seen:\n"
        "            out += str(x)\n"
        "        re.compile(r'\\d+')\n"
        "        sorted(items)\n"
        "        seen.pop(0)\n"
        "        requests.get('https://example.com')\n"
        "        for y in items:\n"
        "            pass\n"
        "    try:\n"
        "        cursor.execute(f'SELECT * FROM users WHERE id = {x}')\n"
        "    except:\n"
        "        pass\n"
        "    return out\n\n"
        "def fib(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
    )
    (workdir / "bad.py").write_text(bad_code, encoding="utf-8")

    res = _run(registry, ctx, "analyze_code", path="bad.py")
    assert res.ok
    assert "mutable default" in res.content
    assert "Linear 'in list'" in res.content
    assert "Repeated string '+='" in res.content
    assert "re.compile()" in res.content
    assert "sorted() inside loop" in res.content
    assert "list.pop(0)" in res.content
    assert "without explicit timeout" in res.content
    assert "Dynamic SQL string interpolation" in res.content
    assert "Bare 'except:'" in res.content
    assert "nested loop depth 2" in res.content
    assert "branching recursion" in res.content

    # Optimal clean Python file passes cleanly
    clean_code = (
        "from functools import cache\n\n"
        "@cache\n"
        "def fib(n: int) -> int:\n"
        "    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n\n"
        "def dedupe(items: list[int]) -> list[int]:\n"
        "    seen: set[int] = set()\n"
        "    out: list[int] = []\n"
        "    labels = {1: 'one'}\n"
        "    for x in items:\n"
        "        msg = labels.get(x, '')\n"
        "        if msg:\n"
        "            msg += '!'\n"
        "        if x not in seen:\n"
        "            seen.add(x)\n"
        "            out.append(x)\n"
        "    return out\n"
    )
    (workdir / "clean.py").write_text(clean_code, encoding="utf-8")
    clean = _run(registry, ctx, "analyze_code", path="clean.py")
    assert clean.ok and "All checks clean" in clean.content

    # Failure cases
    assert not _run(registry, ctx, "analyze_code", path="missing.py").ok
    assert not _run(registry, ctx, "analyze_code", path="../escape.py").ok


# --- patch_file + inline feedback ---


def test_patch_file_atomic_multi_hunk_diff_and_rollback(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    target = workdir / "service.py"
    original = (
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    target.write_text(original, encoding="utf-8")

    # T1 confirmation denied -> never modifies file
    deny_gate = PermissionGate(registry, ctx, confirm=deny_all)
    call = ToolCall(
        id="1",
        name="patch_file",
        input={
            "path": "service.py",
            "edits": [
                {"old": "return a - b", "new": "return a + b"},
                {"old": "return a + b\n", "new": "return a * b\n"},
            ],
        },
    )
    assert not deny_gate.check(call).allowed
    assert target.read_text(encoding="utf-8") == original

    # Rollback on second edit failing -> file stays completely unchanged
    bad_patch = _run(
        registry,
        ctx,
        "patch_file",
        path="service.py",
        edits=[
            {"old": "return a - b", "new": "return a + b"},
            {"old": "DOES_NOT_EXIST", "new": "nope"},
        ],
    )
    assert not bad_patch.ok and "Edit #2 failed" in bad_patch.content
    assert target.read_text(encoding="utf-8") == original

    # Approved atomic patch shows unified diff and returns inline syntax+complexity check
    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(registry, ctx, confirm=confirm)
    good_call = ToolCall(
        id="2",
        name="patch_file",
        input={
            "path": "service.py",
            "edits": [
                {
                    "old": "def add(a: int, b: int) -> int:\n    return a - b",
                    "new": "def add(a: int, b: int) -> int:\n    return a + b",
                },
                {
                    "old": "def mul(a: int, b: int) -> int:\n    return a + b",
                    "new": "def mul(a: int, b: int) -> int:\n    return a * b",
                },
            ],
        },
    )
    assert gate.check(good_call).allowed
    assert "-    return a - b" in confirm.requests[0].preview
    assert "+    return a * b" in confirm.requests[0].preview

    res = registry.run(good_call, ctx)
    assert res.ok
    assert "Patched service.py (2 edit(s))" in res.content
    assert "[syntax: ok | complexity: clean]" in res.content
    assert "return a * b" in target.read_text(encoding="utf-8")

    # Protected path denied
    env_call = ToolCall(
        id="3", name="patch_file", input={"path": ".env", "edits": [{"old": "a", "new": "b"}]}
    )
    assert not gate.check(env_call).allowed


def test_inline_syntax_feedback_catches_broken_python_immediately(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    res = _run(registry, ctx, "write_file", path="broken.py", content="def bad(:\n    pass\n")
    assert res.ok
    assert "CHECK FAILED" in res.content and "SyntaxError" in res.content


# --- Token efficiency: caching, usage, compaction, tool profiles, shell head+tail ---


def test_anthropic_prompt_caching_breakpoints_and_usage() -> None:
    message = SimpleNamespace(
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="done")],
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=45,
            cache_read_input_tokens=900,
            cache_creation_input_tokens=80,
        ),
    )
    captured: dict = {}

    def create(**params):
        captured.update(params)
        return message

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    tools = [
        {"name": "t1", "description": "d1", "input_schema": {}},
        {"name": "t2", "description": "d2", "input_schema": {}},
    ]
    messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]

    reply = AnthropicModel("claude-sonnet-4-5", 1024, client=client, prompt_caching=True).create(
        system="SYS", tools=tools, messages=messages
    )
    assert captured["system"] == [
        {"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}
    ]
    assert "cache_control" not in captured["tools"][0]
    assert captured["tools"][1]["cache_control"] == {"type": "ephemeral"}
    assert captured["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # Original caller objects were never mutated
    assert "cache_control" not in tools[1]
    assert "cache_control" not in messages[0]["content"][0]
    # Usage captured accurately
    assert reply.usage == TokenUsage(120, 45, 900, 80)
    assert reply.usage.total_input_tokens == 1100
    assert "82% hit" in reply.usage.format_compact()

    # Disabling prompt_caching sends plain system/tools/messages
    captured.clear()
    AnthropicModel("claude-sonnet-4-5", 1024, client=client, prompt_caching=False).create(
        system="SYS", tools=tools, messages=messages
    )
    assert captured["system"] == "SYS"
    assert "cache_control" not in captured["tools"][1]


def test_openai_compat_usage_extraction_sync_and_stream() -> None:
    body = {
        "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 300},
        },
    }
    model = OpenAICompatModel(
        model="gpt-4.1-mini",
        max_tokens=256,
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        provider_name="openai",
        transport=lambda url, h, p: [json.dumps(body).encode("utf-8")],
    )
    reply = model.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}])
    assert reply.usage == TokenUsage(input_tokens=200, output_tokens=50, cache_read_tokens=300)

    sse = [
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20}}\n',
        b"data: [DONE]\n",
    ]
    stream_model = OpenAICompatModel(
        model="gpt-4.1-mini",
        max_tokens=256,
        base_url="https://api.openai.com/v1",
        provider_name="openai",
        transport=lambda url, h, p: sse,
    )
    sreply = stream_model.stream(
        system="s", tools=[], messages=[{"role": "user", "content": "hi"}], on_text=lambda _: None
    )
    assert sreply.usage == TokenUsage(input_tokens=100, output_tokens=20)


def test_zero_loss_compaction_dedupes_stale_reads_and_compacts_old_writes() -> None:
    big_body = "x" * 3000
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "optimize app.py"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "c_read1",
                    "name": "read_file",
                    "input": {"path": "app.py"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c_read1",
                    "content": "OLD_READ_" + big_body,
                    "is_error": False,
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "c_write",
                    "name": "write_file",
                    "input": {"path": "app.py", "content": big_body},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c_write",
                    "content": "Overwrote app.py",
                    "is_error": False,
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "c_plan",
                    "name": "set_plan",
                    "input": {"goal": "G", "phases": []},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c_plan",
                    "content": "Plan: G (0/1 done)",
                    "is_error": False,
                }
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "t4"}]},
        {"role": "user", "content": [{"type": "text", "text": "u4"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "t5"}]},
        {"role": "user", "content": [{"type": "text", "text": "u5"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "t6"}]},
        {"role": "user", "content": [{"type": "text", "text": "u6"}]},
    ]

    # Even with a huge budget (100_000), Pass 1 deduplicates the superseded read_file!
    compacted, saved = trim_messages_with_stats(messages, budget_chars=100_000, keep_recent=6)
    assert saved > 2500
    assert compacted[2]["content"][0]["content"].startswith("[omitted: read_file app.py, ")
    # RAM history untouched
    assert "OLD_READ_" in messages[2]["content"][0]["content"]
    # Latest plan preserved
    assert "Plan: G" in compacted[6]["content"][0]["content"]

    # Tight budget also compacts huge old write_file input content outside keep_recent
    tight, tight_saved = trim_messages_with_stats(messages, budget_chars=2500, keep_recent=6)
    assert tight_saved > 5000
    assert tight[3]["content"][0]["input"]["content"].startswith("[omitted: 3000 chars written]")
    assert messages[3]["content"][0]["input"]["content"] == big_body


def test_tool_profile_selection_reduces_schema_tokens(registry: Registry) -> None:
    all_names = select_tool_names(registry, "all", [])
    coding_names = select_tool_names(registry, "coding", [])
    auto_coding = select_tool_names(
        registry,
        "auto",
        [{"role": "user", "content": [{"type": "text", "text": "Implement Dijkstra in graph.py"}]}],
    )
    assert set(coding_names) <= CORE_CODING_TOOLS
    assert len(auto_coding) < len(all_names)
    assert "browser_open" not in auto_coding
    assert "sandbox_start" not in auto_coding
    assert "email_search" not in auto_coding
    assert {"code_outline", "analyze_code", "patch_file"} <= set(auto_coding)

    # Auto profile activates domain tools on demand
    auto_email = select_tool_names(
        registry,
        "auto",
        [{"role": "user", "content": [{"type": "text", "text": "Check my Gmail inbox"}]}],
    )
    assert "email_search" in auto_email and "browser_open" not in auto_email

    browser_msg = "Take a browser screenshot of https://example.com"
    auto_browser = select_tool_names(
        registry,
        "auto",
        [{"role": "user", "content": [{"type": "text", "text": browser_msg}]}],
    )
    assert "browser_open" in auto_browser and "fetch_url" in auto_browser


def test_compact_shell_output_strips_ansi_and_preserves_head_and_tail() -> None:
    raw = (
        "\x1b[32mHEAD_START\x1b[0m\n\n\n\n"
        + ("noise_line\n" * 3000)
        + "FAILED test_algo.py::test_fast"
    )
    compacted = compact_shell_output(raw, limit=MAX_OUTPUT_CHARS)
    assert "\x1b[" not in compacted
    assert len(compacted) <= MAX_OUTPUT_CHARS
    assert "HEAD_START" in compacted
    assert "FAILED test_algo.py::test_fast" in compacted
    assert "truncated" in compacted


def test_duplicate_failing_call_injects_loop_hint(registry: Registry, ctx: ToolContext) -> None:
    model = FakeModel(
        [
            tool_reply(("read_file", {"path": "missing.py"})),
            tool_reply(("read_file", {"path": "missing.py"})),
            text_reply("Switching strategy."),
        ]
    )
    agent = Agent(
        model=model,
        registry=registry,
        gate=PermissionGate(registry, ctx),
        ctx=ctx,
        system_prompt="s",
        max_turns=5,
    )
    outcome = agent.run("read missing")
    assert outcome.stop == "end_turn"
    results = tool_results(model.calls[-1]["messages"])
    assert "identical failing call repeated" in results[1]["content"]


def test_config_cli_and_slash_commands_for_plan_and_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)

    # Config validation
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('tool_profile = "turbo"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="tool_profile"):
        load_config(bad_cfg, cwd=tmp_path)

    good_cfg = tmp_path / "good.toml"
    good_cfg.write_text('tool_profile = "coding"\nprompt_caching = false\n', encoding="utf-8")
    loaded = load_config(good_cfg, cwd=tmp_path)
    assert loaded.tool_profile == "coding" and loaded.prompt_caching is False

    # Invalid --max-turns rejected
    assert main(["--max-turns", "0", "hi"], model=FakeModel([])) == 2

    # REPL /plan and /stats work and show real token usage
    model = FakeModel(
        [
            ModelReply(
                content=[{"type": "text", "text": "ready"}],
                stop_reason="end_turn",
                usage=TokenUsage(input_tokens=150, output_tokens=30, cache_read_tokens=450),
            )
        ]
    )
    code = main(
        ["--tool-profile", "coding", "--max-turns", "10"],
        model=model,
        input_fn=_inputs("hello", "/plan", "/stats", "/exit"),
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "No active task plan." in out
    assert "Profile: coding" in out
    assert "in=600 out=30 (cached=450, 75% hit)" in out


def test_end_to_end_phased_feedback_loop_optimizes_algorithm_and_passes_tests(
    tmp_path: Path,
) -> None:
    """End-to-end: outline -> plan -> optimize O(n^2) -> analyze_code -> pytest -> done."""
    repo = tmp_path / "algo_repo"
    repo.mkdir()
    (repo / "finder.py").write_text(
        "def has_pair_sum(nums: list[int], target: int) -> bool:\n"
        "    for i in range(len(nums)):\n"
        "        for j in range(i + 1, len(nums)):\n"
        "            if nums[i] + nums[j] == target:\n"
        "                return True\n"
        "    return False\n",
        encoding="utf-8",
    )
    (repo / "test_finder.py").write_text(
        "from finder import has_pair_sum\n\n"
        "def test_pair_sum():\n"
        "    assert has_pair_sum([2, 7, 11, 15], 9) is True\n"
        "    assert has_pair_sum([1, 2, 3], 10) is False\n",
        encoding="utf-8",
    )

    pytest_cmd = f'"{sys.executable}" -m pytest -q'
    model = FakeModel(
        [
            tool_reply(("code_outline", {"path": "."}), ("analyze_code", {"path": "finder.py"})),
            tool_reply(
                (
                    "set_plan",
                    {
                        "goal": "Optimize has_pair_sum from O(n^2) to O(n)",
                        "phases": [
                            {
                                "title": "Refactor to hash set",
                                "goal": "O(n) time, O(n) space",
                                "verify": "analyze_code",
                            },
                            {
                                "title": "Run test suite",
                                "goal": "Verify correctness",
                                "verify": "pytest -q",
                            },
                        ],
                    },
                )
            ),
            tool_reply(
                (
                    "patch_file",
                    {
                        "path": "finder.py",
                        "edits": [
                            {
                                "old": (
                                    "    for i in range(len(nums)):\n"
                                    "        for j in range(i + 1, len(nums)):\n"
                                    "            if nums[i] + nums[j] == target:\n"
                                    "                return True\n"
                                    "    return False"
                                ),
                                "new": (
                                    "    seen: set[int] = set()\n"
                                    "    for value in nums:\n"
                                    "        if target - value in seen:\n"
                                    "            return True\n"
                                    "        seen.add(value)\n"
                                    "    return False"
                                ),
                            }
                        ],
                    },
                )
            ),
            tool_reply(
                ("analyze_code", {"path": "finder.py"}),
                ("update_phase", {"phase_id": 1, "status": "done", "notes": "O(n) clean"}),
            ),
            tool_reply(("run_shell", {"command": pytest_cmd})),
            tool_reply(("update_phase", {"phase_id": 2, "status": "done", "notes": "1 passed"})),
            text_reply("Optimized has_pair_sum to O(n) time / O(n) space; tests pass."),
        ]
    )
    confirm = ScriptedConfirm(["y", "y"])
    session = build_session(load_config(cwd=repo), repo, model=model, confirm=confirm)
    outcome = session.agent.run("Optimize finder.py to optimal time complexity and verify tests.")

    assert outcome.stop == "end_turn"
    assert not session.ctx.plan.has_incomplete_work()
    # First turn sent compact auto coding schema (omitting browser/sandbox/email)
    sent_tools = {t["name"] for t in model.calls[0]["tools"]}
    assert "browser_open" not in sent_tools and "sandbox_start" not in sent_tools
    # RAM history retains the initial O(n^2) finding AND the final clean analysis & passing test
    ram_results = tool_results(session.agent.messages)
    assert any("nested loop depth 2" in r["content"] for r in ram_results)
    assert any("All checks clean" in r["content"] for r in ram_results)
    assert any("1 passed" in r["content"] for r in ram_results)
    # Meanwhile, zero-loss compaction automatically stubbed the superseded analyze_code in calls[-1]
    last_sent = tool_results(model.calls[-1]["messages"])
    assert any(r["content"].startswith("[omitted: analyze_code finder.py,") for r in last_sent)
    assert outcome.chars_saved > 0


def test_research_subagent_cannot_mutate_parent_plan(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    model = FakeModel(
        [
            tool_reply(
                (
                    "set_plan",
                    {"goal": "Parent goal", "phases": [{"title": "P1", "goal": "Keep intact"}]},
                )
            ),
            tool_reply(("run_research", {"question": "Look around"})),
            tool_reply(
                (
                    "set_plan",
                    {"goal": "Hijack", "phases": [{"title": "Bad", "goal": "Overwrite"}]},
                )
            ),
            text_reply("Sub-agent summary."),
            tool_reply(("update_phase", {"phase_id": 1, "status": "done"})),
            text_reply("Finished cleanly."),
        ]
    )
    session = build_session(load_config(cwd=repo), repo, model=model)
    outcome = session.agent.run("Research and keep my plan intact.")
    assert outcome.stop == "end_turn"
    assert session.ctx.plan.goal == "Parent goal"
    sub_tools = {t["name"] for t in model.calls[2]["tools"]}
    assert "set_plan" not in sub_tools and "update_phase" not in sub_tools
    assert "code_outline" in sub_tools and "analyze_code" in sub_tools
