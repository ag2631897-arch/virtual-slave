"""Configuration loader and validator for .agent/config.toml."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PROVIDER = "anthropic"
DEFAULT_MODEL = "claude-sonnet-4-5"
DEFAULT_BASE_URL = ""
DEFAULT_API_KEY_ENV = ""
DEFAULT_MAX_TURNS = 25
DEFAULT_MAX_TOKENS = 4096
DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
    ".git/",
    ".env",
    "~/.ssh",
    "~/.aws",
    "~/.config",
    ".agent/config.toml",
    ".agent/logs/",
)
DEFAULT_AUTO_APPROVE_TIERS: tuple[str, ...] = ("T0",)
DEFAULT_MEMORY_DIR = ".agent/memory"
DEFAULT_LOG_DIR = ".agent/logs"
DEFAULT_SEARCH_PROVIDER = "duckduckgo"
DEFAULT_CONTEXT_BUDGET_CHARS = 100_000
DEFAULT_BROWSER_ALLOWED_DOMAINS: tuple[str, ...] = ()
DEFAULT_BROWSER_HEADLESS = True
DEFAULT_SANDBOX_IMAGE = "virtual-slave-sandbox:latest"
DEFAULT_SANDBOX_NETWORK = "none"
VALID_SANDBOX_NETWORKS: frozenset[str] = frozenset({"none", "bridge"})
DEFAULT_TOOL_PROFILE = "auto"
VALID_TOOL_PROFILES: frozenset[str] = frozenset({"auto", "coding", "all"})
DEFAULT_PROMPT_CACHING = True
DEFAULT_ENSEMBLE_MODELS: tuple[str, ...] = ()
DEFAULT_ENSEMBLE_MODE = "synthesize"
VALID_ENSEMBLE_MODES: frozenset[str] = frozenset({"synthesize", "best"})
DEFAULT_JUDGE_MODEL = ""

_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "anthropic": {
        "model": DEFAULT_MODEL,
        "base_url": "",
        "env_var": "ANTHROPIC_API_KEY",
    },
    "openai": {
        "model": "gpt-4.1-mini",
        "base_url": "https://api.openai.com/v1",
        "env_var": "OPENAI_API_KEY",
    },
    "gemini": {
        "model": "gemini-3.5-flash-lite",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "env_var": "GEMINI_API_KEY",
    },
    "groq": {
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
        "env_var": "GROQ_API_KEY",
    },
    "openrouter": {
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "base_url": "https://openrouter.ai/api/v1",
        "env_var": "OPENROUTER_API_KEY",
    },
    "deepseek": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "mistral": {
        "model": "mistral-small-latest",
        "base_url": "https://api.mistral.ai/v1",
        "env_var": "MISTRAL_API_KEY",
    },
    "xai": {
        "model": "grok-3-mini",
        "base_url": "https://api.x.ai/v1",
        "env_var": "XAI_API_KEY",
    },
    "together": {
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "base_url": "https://api.together.xyz/v1",
        "env_var": "TOGETHER_API_KEY",
    },
    "fireworks": {
        "model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "env_var": "FIREWORKS_API_KEY",
    },
    "github": {
        "model": "gpt-4o-mini",
        "base_url": "https://models.inference.ai.azure.com",
        "env_var": "GITHUB_TOKEN",
    },
    "huggingface": {
        "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
        "base_url": "https://router.huggingface.co/v1",
        "env_var": "HF_TOKEN",
    },
    "ollama": {
        "model": "qwen2.5-coder:7b",
        "base_url": "http://localhost:11434/v1",
        "env_var": "",
    },
    "lmstudio": {
        "model": "local-model",
        "base_url": "http://localhost:1234/v1",
        "env_var": "",
    },
    "openai_compat": {
        "model": "default",
        "base_url": "http://localhost:1234/v1",
        "env_var": "OPENAI_API_KEY",
    },
}
VALID_PROVIDERS: frozenset[str] = frozenset(PROVIDER_DEFAULTS)
LOCAL_PROVIDERS: frozenset[str] = frozenset({"ollama", "lmstudio", "openai_compat"})

VALID_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "provider",
        "base_url",
        "api_key_env",
        "model",
        "max_turns",
        "max_tokens",
        "allowed_roots",
        "protected_paths",
        "auto_approve_tiers",
        "memory_dir",
        "log_dir",
        "search_provider",
        "context_budget_chars",
        "browser_allowed_domains",
        "browser_headless",
        "sandbox_image",
        "sandbox_network",
        "tool_profile",
        "prompt_caching",
        "ensemble_models",
        "ensemble_mode",
        "judge_model",
    }
)
ALLOWED_AUTO_APPROVE_TIERS: frozenset[str] = frozenset({"T0", "T1"})


class ConfigError(ValueError):
    """Raised when configuration cannot be loaded or fails validation."""


@dataclass(frozen=True)
class AgentConfig:
    """Validated runtime configuration for the agent."""

    model: str
    max_turns: int
    max_tokens: int
    allowed_roots: tuple[Path, ...]
    protected_paths: tuple[Path, ...]
    auto_approve_tiers: tuple[str, ...]
    memory_dir: Path
    log_dir: Path
    search_provider: str
    context_budget_chars: int
    provider: str = DEFAULT_PROVIDER
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str = DEFAULT_API_KEY_ENV
    browser_allowed_domains: tuple[str, ...] = DEFAULT_BROWSER_ALLOWED_DOMAINS
    browser_headless: bool = DEFAULT_BROWSER_HEADLESS
    sandbox_image: str = DEFAULT_SANDBOX_IMAGE
    sandbox_network: str = DEFAULT_SANDBOX_NETWORK
    tool_profile: str = DEFAULT_TOOL_PROFILE
    prompt_caching: bool = DEFAULT_PROMPT_CACHING
    ensemble_models: tuple[str, ...] = DEFAULT_ENSEMBLE_MODELS
    ensemble_mode: str = DEFAULT_ENSEMBLE_MODE
    judge_model: str = DEFAULT_JUDGE_MODEL


def parse_model_spec(spec: str) -> tuple[str | None, str]:
    """Split 'provider/model' shorthand when the prefix is a known provider name."""
    cleaned = spec.strip()
    if "/" in cleaned:
        prefix, rest = cleaned.split("/", 1)
        low = prefix.lower()
        if low in VALID_PROVIDERS and rest.strip():
            return low, rest.strip()
    return None, cleaned


def validate_env_var_name(name: str) -> str:
    """Ensure api_key_env holds only an env variable name, never a raw secret value."""
    cleaned = name.strip()
    if not cleaned:
        return ""
    if not _ENV_VAR_NAME_RE.match(cleaned):
        raise ConfigError(
            f"Config key 'api_key_env' must be an environment variable name (like 'MY_API_KEY'), "
            f"not a secret value: got {name!r}."
        )
    return cleaned


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _validate_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"Config key '{key}' must be a boolean.")
    return value


def _validate_positive_int(data: dict[str, Any], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"Config key '{key}' must be an integer >= 1.")
    return value


def _validate_str(
    data: dict[str, Any],
    key: str,
    default: str,
    *,
    allow_empty: bool = False,
) -> str:
    value = data.get(key, default)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        qualifier = "a string" if allow_empty else "a non-empty string"
        raise ConfigError(f"Config key '{key}' must be {qualifier}.")
    return value


def _validate_str_list(
    data: dict[str, Any],
    key: str,
    default: tuple[str, ...],
    *,
    allow_empty: bool = True,
) -> tuple[str, ...]:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ConfigError(f"Config key '{key}' must be a list of non-empty strings.")
    if not allow_empty and not value:
        raise ConfigError(f"Config key '{key}' must not be empty.")
    return tuple(value)


def _validate_auto_approve_tiers(data: dict[str, Any]) -> tuple[str, ...]:
    tiers = _validate_str_list(data, "auto_approve_tiers", DEFAULT_AUTO_APPROVE_TIERS)
    invalid = [tier for tier in tiers if tier not in ALLOWED_AUTO_APPROVE_TIERS]
    if invalid:
        raise ConfigError(
            f"Config key 'auto_approve_tiers' contains disallowed tier(s): {', '.join(invalid)}. "
            "Only T0 and T1 may be configured; T2 and T3 can never be auto-approved."
        )
    return tiers


def _parse_toml(path: Path) -> dict[str, Any]:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Failed to read config file {path}: {exc}") from exc
    try:
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"Config file {path} must contain a top-level table.")
    return parsed


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file into os.environ without overriding existing vars.

    Secrets stay in the environment; they are never stored on AgentConfig.
    """
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(
    config_path: Path | None = None,
    *,
    cwd: Path | None = None,
) -> AgentConfig:
    """Load and validate agent configuration from TOML, applying spec defaults.

    If ``config_path`` is omitted and ``.agent/config.toml`` does not exist under
    ``cwd``, default settings are returned. If an explicit ``config_path`` is
    provided and does not exist, ``ConfigError`` is raised.
    """
    base_dir = (cwd if cwd is not None else Path.cwd()).resolve()
    data: dict[str, Any] = {}

    if config_path is not None:
        target = Path(config_path)
        if not target.is_file():
            raise ConfigError(f"Config file not found: {target}")
        data = _parse_toml(target)
    else:
        default_path = base_dir / ".agent" / "config.toml"
        if default_path.is_file():
            data = _parse_toml(default_path)

    unknown_keys = sorted(set(data) - VALID_CONFIG_KEYS)
    if unknown_keys:
        raise ConfigError(f"Unknown config key(s): {', '.join(unknown_keys)}")

    provider = _validate_str(data, "provider", DEFAULT_PROVIDER).strip().lower()
    if provider not in VALID_PROVIDERS:
        choices = ", ".join(sorted(VALID_PROVIDERS))
        raise ConfigError(f"Unknown provider {provider!r}. Choose one of: {choices}.")

    preset = PROVIDER_DEFAULTS[provider]
    raw_model = _validate_str(data, "model", preset["model"])
    spec_provider, model = parse_model_spec(raw_model)
    if spec_provider is not None and "provider" not in data:
        provider = spec_provider
        preset = PROVIDER_DEFAULTS[provider]
    base_url = _validate_str(data, "base_url", preset["base_url"], allow_empty=True).rstrip("/")
    api_key_env = validate_env_var_name(
        _validate_str(data, "api_key_env", DEFAULT_API_KEY_ENV, allow_empty=True)
    )
    if "base_url" in data and "provider" not in data and spec_provider is None and base_url:
        provider = "openai_compat"
    max_turns = _validate_positive_int(data, "max_turns", DEFAULT_MAX_TURNS)
    max_tokens = _validate_positive_int(data, "max_tokens", DEFAULT_MAX_TOKENS)

    raw_allowed_roots = _validate_str_list(
        data,
        "allowed_roots",
        (str(base_dir),),
        allow_empty=False,
    )
    allowed_roots = tuple(_resolve_path(root, base_dir) for root in raw_allowed_roots)

    raw_protected_paths = _validate_str_list(
        data,
        "protected_paths",
        DEFAULT_PROTECTED_PATHS,
    )
    protected_paths = tuple(_resolve_path(p, base_dir) for p in raw_protected_paths)

    auto_approve_tiers = _validate_auto_approve_tiers(data)
    memory_dir = _resolve_path(_validate_str(data, "memory_dir", DEFAULT_MEMORY_DIR), base_dir)
    log_dir = _resolve_path(_validate_str(data, "log_dir", DEFAULT_LOG_DIR), base_dir)
    search_provider = _validate_str(
        data,
        "search_provider",
        DEFAULT_SEARCH_PROVIDER,
        allow_empty=True,
    )
    context_budget_chars = _validate_positive_int(
        data,
        "context_budget_chars",
        DEFAULT_CONTEXT_BUDGET_CHARS,
    )
    browser_allowed_domains = tuple(
        d.strip().lower().lstrip(".")
        for d in _validate_str_list(
            data, "browser_allowed_domains", DEFAULT_BROWSER_ALLOWED_DOMAINS
        )
    )
    browser_headless = _validate_bool(data, "browser_headless", DEFAULT_BROWSER_HEADLESS)
    sandbox_image = _validate_str(data, "sandbox_image", DEFAULT_SANDBOX_IMAGE)
    sandbox_network = (
        _validate_str(data, "sandbox_network", DEFAULT_SANDBOX_NETWORK).strip().lower()
    )
    if sandbox_network not in VALID_SANDBOX_NETWORKS:
        raise ConfigError(
            f"Config key 'sandbox_network' must be one of {sorted(VALID_SANDBOX_NETWORKS)} "
            "(host networking is never allowed)."
        )
    tool_profile = _validate_str(data, "tool_profile", DEFAULT_TOOL_PROFILE).strip().lower()
    if tool_profile not in VALID_TOOL_PROFILES:
        raise ConfigError(
            f"Config key 'tool_profile' must be one of {sorted(VALID_TOOL_PROFILES)}."
        )
    prompt_caching = _validate_bool(data, "prompt_caching", DEFAULT_PROMPT_CACHING)
    ensemble_models = tuple(
        item.strip()
        for item in _validate_str_list(data, "ensemble_models", DEFAULT_ENSEMBLE_MODELS)
    )
    ensemble_mode = _validate_str(data, "ensemble_mode", DEFAULT_ENSEMBLE_MODE).strip().lower()
    if ensemble_mode not in VALID_ENSEMBLE_MODES:
        raise ConfigError(
            f"Config key 'ensemble_mode' must be one of {sorted(VALID_ENSEMBLE_MODES)}."
        )
    judge_model = _validate_str(
        data, "judge_model", DEFAULT_JUDGE_MODEL, allow_empty=True
    ).strip()

    return AgentConfig(
        model=model,
        max_turns=max_turns,
        max_tokens=max_tokens,
        allowed_roots=allowed_roots,
        protected_paths=protected_paths,
        auto_approve_tiers=auto_approve_tiers,
        memory_dir=memory_dir,
        log_dir=log_dir,
        search_provider=search_provider,
        context_budget_chars=context_budget_chars,
        provider=provider,
        base_url=base_url,
        api_key_env=api_key_env,
        browser_allowed_domains=browser_allowed_domains,
        browser_headless=browser_headless,
        sandbox_image=sandbox_image,
        sandbox_network=sandbox_network,
        tool_profile=tool_profile,
        prompt_caching=prompt_caching,
        ensemble_models=ensemble_models,
        ensemble_mode=ensemble_mode,
        judge_model=judge_model,
    )
