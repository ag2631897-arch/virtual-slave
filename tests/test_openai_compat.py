"""Offline tests for OpenAICompatModel (Ollama, Groq, Gemini, OpenRouter, custom endpoints)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent.app import build_session
from agent.config import ConfigError, load_config
from agent.model import (
    ModelConfigError,
    OpenAICompatModel,
    create_model,
    to_openai_messages,
    to_openai_tools,
)


def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "ANTHROPIC_API_KEY",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OLLAMA_HOST",
    ):
        monkeypatch.delenv(var, raising=False)


def test_to_openai_messages_and_tools_translation() -> None:
    tools = [
        {
            "name": "read_file",
            "description": "Read a file.",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Path."}},
                "required": ["path"],
                "additionalProperties": False,
            },
        }
    ]
    translated_tools = to_openai_tools(tools)
    assert translated_tools[0]["type"] == "function"
    assert translated_tools[0]["function"]["name"] == "read_file"
    assert translated_tools[0]["function"]["parameters"] == tools[0]["input_schema"]

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Read a.txt"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "read_file",
                    "input": {"path": "a.txt"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": "hello world",
                    "is_error": False,
                }
            ],
        },
    ]
    converted = to_openai_messages("You are helpful.", messages)
    assert converted[0] == {"role": "system", "content": "You are helpful."}
    assert converted[1] == {"role": "user", "content": "Read a.txt"}
    assert converted[2]["role"] == "assistant"
    assert converted[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(converted[2]["tool_calls"][0]["function"]["arguments"]) == {"path": "a.txt"}
    assert converted[3] == {"role": "tool", "tool_call_id": "call_1", "content": "hello world"}


def test_openai_compat_create_parses_text_and_tool_calls() -> None:
    seen: dict[str, Any] = {}

    def transport(url: str, headers: dict[str, str], payload: dict[str, Any]):
        seen.update(url=url, headers=headers, payload=payload)
        body = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "Let me check.",
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                            }
                        ],
                    },
                }
            ]
        }
        return [json.dumps(body).encode("utf-8")]

    model = OpenAICompatModel(
        model="llama-3.3-70b-versatile",
        max_tokens=512,
        base_url="https://api.groq.com/openai/v1/",
        api_key="gsk_test",
        provider_name="groq",
        transport=transport,
    )
    reply = model.create(system="sys", tools=[], messages=[{"role": "user", "content": "hi"}])
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer gsk_test"
    assert reply.stop_reason == "tool_use"
    assert reply.text == "Let me check."
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0].id == "call_abc"
    assert reply.tool_calls[0].input == {"path": "a.txt"}


def test_openai_compat_stream_reassembles_text_and_chunked_tool_calls() -> None:
    chunk1 = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "function": {"name": "read_file", "arguments": '{"path":'},
                        }
                    ]
                }
            }
        ]
    }
    chunk2 = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [{"index": 0, "function": {"arguments": '"a.txt"}'}}]
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    sse_lines = [
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"lo "}}]}\n',
        f"data: {json.dumps(chunk1)}\n".encode(),
        f"data: {json.dumps(chunk2)}\n".encode(),
        b"data: [DONE]\n",
    ]
    model = OpenAICompatModel(
        model="qwen2.5-coder:7b",
        max_tokens=256,
        base_url="http://localhost:11434/v1",
        provider_name="ollama",
        transport=lambda url, headers, payload: sse_lines,
    )
    streamed: list[str] = []
    reply = model.stream(
        system="sys",
        tools=[],
        messages=[{"role": "user", "content": "go"}],
        on_text=streamed.append,
    )
    assert "".join(streamed) == "Hello "
    assert reply.stop_reason == "tool_use"
    assert reply.tool_calls[0].name == "read_file"
    assert reply.tool_calls[0].input == {"path": "a.txt"}


def test_agent_loop_end_to_end_with_openai_compat_model(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "hello.txt").write_text("free model works!\n", encoding="utf-8")

    turns = [
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_read",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "hello.txt"}',
                                },
                            }
                        ],
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "The file says: free model works!"},
                }
            ]
        },
    ]
    requests: list[dict[str, Any]] = []

    def transport(url: str, headers: dict[str, str], payload: dict[str, Any]):
        requests.append(payload)
        return [json.dumps(turns.pop(0)).encode("utf-8")]

    model = OpenAICompatModel(
        model="qwen2.5-coder:7b",
        max_tokens=256,
        base_url="http://localhost:11434/v1",
        provider_name="ollama",
        transport=transport,
    )
    session = build_session(load_config(cwd=repo), repo, model=model)
    outcome = session.agent.run("Read hello.txt")

    assert outcome.stop == "end_turn"
    assert "free model works!" in outcome.text
    # Second request sent the tool result back as OpenAI role="tool"
    second_msgs = requests[1]["messages"]
    tool_msgs = [m for m in second_msgs if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_read"
    assert "free model works!" in tool_msgs[0]["content"]


def test_config_provider_presets_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('provider = "ollama"\n', encoding="utf-8")
    cfg = load_config(cfg_file, cwd=tmp_path)
    assert cfg.provider == "ollama"
    assert cfg.model == "qwen2.5-coder:7b"
    assert cfg.base_url == "http://localhost:11434/v1"

    bad = tmp_path / "bad.toml"
    bad.write_text('provider = "unknown_cloud"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown provider"):
        load_config(bad, cwd=tmp_path)


def test_create_model_ollama_requires_no_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_provider_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('provider = "ollama"\n', encoding="utf-8")
    model = create_model(load_config(cfg_file, cwd=tmp_path), explicit_provider=True)
    assert isinstance(model, OpenAICompatModel)
    assert model.base_url == "http://localhost:11434/v1"
    assert model.api_key == ""


def test_create_model_auto_detects_free_providers_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestKeyValue123456789012345678901")
    model = create_model(load_config(cwd=tmp_path))
    assert isinstance(model, OpenAICompatModel)
    assert model.provider_name == "gemini"
    assert model.model == "gemini-3.5-flash-lite"

    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_value")
    model = create_model(load_config(cwd=tmp_path))
    assert isinstance(model, OpenAICompatModel)
    assert model.provider_name == "groq"
    assert model.model == "llama-3.3-70b-versatile"

    _clear_provider_env(monkeypatch)
    with pytest.raises(ModelConfigError, match="ollama"):
        create_model(load_config(cwd=tmp_path))


def test_openai_compat_preserves_gemini_thought_signature_across_turns() -> None:
    sig = {"google": {"thought_signature": "abc123sig"}}
    chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "extra_content": sig,
                            "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                        }
                    ]
                }
            }
        ]
    }
    sse = [f"data: {json.dumps(chunk)}\n".encode(), b"data: [DONE]\n"]
    model = OpenAICompatModel(
        model="gemini-3.5-flash-lite",
        max_tokens=256,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key="test",
        provider_name="gemini",
        transport=lambda url, headers, payload: sse,
    )
    reply = model.stream(
        system="s", tools=[], messages=[{"role": "user", "content": "ls"}], on_text=lambda _: None
    )
    assert reply.content[0]["_extra_content"] == sig
    next_msgs = to_openai_messages(
        "s",
        [
            {"role": "user", "content": "ls"},
            {"role": "assistant", "content": reply.content},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": "a.py",
                        "is_error": False,
                    }
                ],
            },
        ],
    )
    assert next_msgs[2]["tool_calls"][0]["extra_content"] == sig
