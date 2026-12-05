"""Unit tests for agent.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.config import (
    DEFAULT_AUTO_APPROVE_TIERS,
    DEFAULT_CONTEXT_BUDGET_CHARS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TURNS,
    DEFAULT_MODEL,
    DEFAULT_SEARCH_PROVIDER,
    ConfigError,
    load_config,
)


def test_load_config_defaults_when_missing(tmp_path: Path) -> None:
    cfg = load_config(cwd=tmp_path)

    assert cfg.model == DEFAULT_MODEL
    assert cfg.max_turns == DEFAULT_MAX_TURNS
    assert cfg.max_tokens == DEFAULT_MAX_TOKENS
    assert cfg.allowed_roots == (tmp_path.resolve(),)
    assert (tmp_path / ".git").resolve() in cfg.protected_paths
    assert (tmp_path / ".env").resolve() in cfg.protected_paths
    assert (tmp_path / ".agent" / "config.toml").resolve() in cfg.protected_paths
    assert (tmp_path / ".agent" / "logs").resolve() in cfg.protected_paths
    assert Path("~/.ssh").expanduser().resolve() in cfg.protected_paths
    assert Path("~/.aws").expanduser().resolve() in cfg.protected_paths
    assert Path("~/.config").expanduser().resolve() in cfg.protected_paths
    assert cfg.auto_approve_tiers == DEFAULT_AUTO_APPROVE_TIERS
    assert cfg.memory_dir == (tmp_path / ".agent" / "memory").resolve()
    assert cfg.log_dir == (tmp_path / ".agent" / "logs").resolve()
    assert cfg.search_provider == DEFAULT_SEARCH_PROVIDER
    assert cfg.context_budget_chars == DEFAULT_CONTEXT_BUDGET_CHARS


def test_load_config_reads_toml_overrides(tmp_path: Path) -> None:
    agent_dir = tmp_path / ".agent"
    agent_dir.mkdir()
    config_file = agent_dir / "config.toml"
    config_file.write_text(
        """
model = "claude-opus-4-5"
max_turns = 12
max_tokens = 2048
allowed_roots = [".", "extra"]
protected_paths = [".env", ".git/"]
auto_approve_tiers = ["T0"]
memory_dir = "custom_memory"
log_dir = "custom_logs"
search_provider = "brave"
context_budget_chars = 50000
""".strip(),
        encoding="utf-8",
    )

    cfg = load_config(cwd=tmp_path)

    assert cfg.model == "claude-opus-4-5"
    assert cfg.max_turns == 12
    assert cfg.max_tokens == 2048
    assert cfg.allowed_roots == (tmp_path.resolve(), (tmp_path / "extra").resolve())
    assert cfg.protected_paths == ((tmp_path / ".env").resolve(), (tmp_path / ".git").resolve())
    assert cfg.auto_approve_tiers == ("T0",)
    assert cfg.memory_dir == (tmp_path / "custom_memory").resolve()
    assert cfg.log_dir == (tmp_path / "custom_logs").resolve()
    assert cfg.search_provider == "brave"
    assert cfg.context_budget_chars == 50_000


def test_load_config_explicit_path_missing_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.toml"
    with pytest.raises(ConfigError, match="not found"):
        load_config(missing, cwd=tmp_path)


def test_load_config_rejects_unknown_key(tmp_path: Path) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text('api_key = "sk-ant-secret"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="Unknown config key"):
        load_config(config_file, cwd=tmp_path)


@pytest.mark.parametrize("bad_tier", ["T2", "T3", "T9"])
def test_load_config_rejects_disallowed_auto_approve_tier(tmp_path: Path, bad_tier: str) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(f'auto_approve_tiers = ["{bad_tier}"]\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="disallowed tier"):
        load_config(config_file, cwd=tmp_path)


@pytest.mark.parametrize(
    "toml_text",
    [
        "max_turns = 0\n",
        "max_turns = true\n",
        "max_tokens = -5\n",
        "allowed_roots = []\n",
        'model = "   "\n',
        "this is not valid toml = = =\n",
    ],
)
def test_load_config_rejects_invalid_values(tmp_path: Path, toml_text: str) -> None:
    config_file = tmp_path / "config.toml"
    config_file.write_text(toml_text, encoding="utf-8")

    with pytest.raises(ConfigError):
        load_config(config_file, cwd=tmp_path)
