"""Offline tests for universal AI model support (any provider, custom URLs, /model switching)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent.app import build_session
from agent.cli import handle_slash_command, main
from agent.config import (
    PROVIDER_DEFAULTS,
    ConfigError,
    load_config,
    parse_model_spec,
    validate_env_var_name,
)
from agent.model import (
    ModelConfigError,
    OpenAICompatModel,
    _MaxCompletionTokensRequired,
    _sanitize_anthropic_messages,
    create_model,
)
from tests.fakes import FakeModel


def _clear_all_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for preset in PROVIDER_DEFAULTS.values():
        if preset["env_var"]:
            monkeypatch.delenv(preset["env_var"], raising=False)
    for extra in ("GOOGLE_API_KEY", "OPENAI_BASE_URL", "OLLAMA_HOST", "MY_CUSTOM_KEY"):
        monkeypatch.delenv(extra, raising=False)


def test_parse_model_spec_handles_known_and_slash_models() -> None:
    assert parse_model_spec("groq/llama-3.3-70b-versatile") == ("groq", "llama-3.3-70b-versatile")
    assert parse_model_spec("openrouter/deepseek/deepseek-r1:free") == (
        "openrouter",
        "deepseek/deepseek-r1:free",
    )
    assert parse_model_spec("ollama/qwen2.5-coder:7b") == ("ollama", "qwen2.5-coder:7b")
    # Unknown prefix (like org/model on OpenRouter) is NOT stripped
    assert parse_model_spec("meta-llama/llama-3.3-70b") == (None, "meta-llama/llama-3.3-70b")


def test_api_key_env_rejects_raw_secrets() -> None:
    assert validate_env_var_name("CEREBRAS_API_KEY") == "CEREBRAS_API_KEY"
    with pytest.raises(ConfigError, match="environment variable name"):
        validate_env_var_name("sk-1234567890abcdef")


def test_custom_base_url_and_api_key_env_works_for_any_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_model_env(monkeypatch)
    monkeypatch.setenv("CEREBRAS_API_KEY", "csk_secret_test")
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'base_url = "https://api.cerebras.ai/v1"\n'
        'api_key_env = "CEREBRAS_API_KEY"\n'
        'model = "llama-3.3-70b"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file, cwd=tmp_path)
    assert cfg.provider == "openai_compat"
    model = create_model(cfg, explicit_provider=True, explicit_model=True)
    assert isinstance(model, OpenAICompatModel)
    assert model.base_url == "https://api.cerebras.ai/v1"
    assert model.model == "llama-3.3-70b"
    assert model.api_key == "csk_secret_test"


@pytest.mark.parametrize(
    ("provider", "env_var"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("deepseek", "DEEPSEEK_API_KEY"),
        ("mistral", "MISTRAL_API_KEY"),
        ("xai", "XAI_API_KEY"),
        ("together", "TOGETHER_API_KEY"),
        ("fireworks", "FIREWORKS_API_KEY"),
        ("github", "GITHUB_TOKEN"),
        ("huggingface", "HF_TOKEN"),
    ],
)
def test_all_builtin_cloud_providers_auto_detect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, env_var: str
) -> None:
    _clear_all_model_env(monkeypatch)
    monkeypatch.setenv(env_var, "test-token-value")
    model = create_model(load_config(cwd=tmp_path))
    assert isinstance(model, OpenAICompatModel)
    assert model.provider_name == provider
    assert model.base_url == PROVIDER_DEFAULTS[provider]["base_url"]
    assert model.model == PROVIDER_DEFAULTS[provider]["model"]


def test_lmstudio_local_provider_requires_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_model_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text('model = "lmstudio/qwen2.5-7b"\n', encoding="utf-8")
    cfg = load_config(cfg_file, cwd=tmp_path)
    model = create_model(cfg, explicit_provider=True, explicit_model=True)
    assert isinstance(model, OpenAICompatModel)
    assert model.provider_name == "lmstudio"
    assert model.model == "qwen2.5-7b"
    assert model.base_url == "http://localhost:1234/v1"
    assert model.api_key == ""


def test_max_completion_tokens_fallback_retries_automatically() -> None:
    payloads: list[dict[str, Any]] = []

    def transport(url: str, headers: dict[str, str], payload: dict[str, Any]):
        payloads.append(payload)
        if "max_tokens" in payload:
            raise _MaxCompletionTokensRequired
        body = {"choices": [{"finish_reason": "stop", "message": {"content": "o3 ok"}}]}
        return [json.dumps(body).encode("utf-8")]

    model = OpenAICompatModel(
        model="o3-mini",
        max_tokens=512,
        base_url="https://api.openai.com/v1",
        api_key="sk-test",
        provider_name="openai",
        transport=transport,
    )
    reply = model.create(system="s", tools=[], messages=[{"role": "user", "content": "hi"}])
    assert reply.text == "o3 ok"
    assert "max_tokens" in payloads[0]
    assert payloads[1]["max_completion_tokens"] == 512
    assert "max_tokens" not in payloads[1]


def test_list_models_parses_openai_models_endpoint() -> None:
    raw = json.dumps({"data": [{"id": "zeta"}, {"id": "alpha"}]}).encode("utf-8")
    model = OpenAICompatModel(
        model="local",
        max_tokens=100,
        base_url="http://localhost:11434/v1",
        provider_name="ollama",
        get_transport=lambda url, headers: raw,
    )
    assert model.list_models() == ["alpha", "zeta"]


def test_sanitize_anthropic_messages_strips_internal_keys() -> None:
    msgs = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "c1",
                    "name": "list_dir",
                    "input": {"path": "."},
                    "_extra_content": {"google": {"thought_signature": "sig"}},
                }
            ],
        }
    ]
    sanitized = _sanitize_anthropic_messages(msgs)
    assert "_extra_content" not in sanitized[0]["content"][0]
    assert sanitized[0]["content"][0]["name"] == "list_dir"


def test_slash_model_switches_live_and_lists_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_all_model_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    session = build_session(load_config(cwd=tmp_path), tmp_path, model=FakeModel([]))

    # Show status
    assert handle_slash_command("/model", session) is False
    out = capsys.readouterr().out
    assert "Built-in providers:" in out and "groq" in out

    # Switch to Ollama (no key needed)
    assert handle_slash_command("/model ollama/llama3.2", session) is False
    assert isinstance(session.agent.model, OpenAICompatModel)
    assert session.agent.model.provider_name == "ollama"
    assert session.agent.model.model == "llama3.2"
    assert "Switched to ollama / llama3.2." in capsys.readouterr().out

    # Switch to Groq using configured env var
    assert handle_slash_command("/model groq", session) is False
    assert session.agent.model.provider_name == "groq"
    assert "Switched to groq / llama-3.3-70b-versatile." in capsys.readouterr().out

    # List models on active OpenAI-compatible client
    session.agent.model._get_transport = lambda u, h: json.dumps(
        {"data": [{"id": "llama-3.3-70b-versatile"}, {"id": "qwen-qwq-32b"}]}
    ).encode("utf-8")
    assert handle_slash_command("/model list", session) is False
    listed = capsys.readouterr().out
    assert "llama-3.3-70b-versatile" in listed and "qwen-qwq-32b" in listed

    # Missing key reports error without crashing
    assert handle_slash_command("/model deepseek/deepseek-chat", session) is False
    assert "Could not switch model" in capsys.readouterr().out
    assert session.agent.model.provider_name == "groq"


def test_cli_flags_base_url_and_api_key_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_model_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MY_CUSTOM_KEY", "secret123")
    seen: dict[str, Any] = {}

    def fake_build_session(config, cwd, **kwargs):
        seen["config"] = config
        seen["model"] = kwargs["model"]
        raise SystemExit(0)

    monkeypatch.setattr("agent.cli.build_session", fake_build_session)
    with pytest.raises(SystemExit):
        main(
            [
                "--base-url",
                "https://my-gateway.example/v1",
                "--api-key-env",
                "MY_CUSTOM_KEY",
                "--model",
                "custom-llm-70b",
                "hi",
            ]
        )
    assert seen["config"].provider == "openai_compat"
    assert seen["model"].base_url == "https://my-gateway.example/v1"
    assert seen["model"].model == "custom-llm-70b"
    assert seen["model"].api_key == "secret123"


def test_create_model_missing_custom_api_key_env_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_all_model_env(monkeypatch)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'base_url = "https://example.test/v1"\napi_key_env = "MISSING_VAR"\n',
        encoding="utf-8",
    )
    with pytest.raises(ModelConfigError, match="MISSING_VAR"):
        create_model(load_config(cfg_file, cwd=tmp_path), explicit_provider=True)
