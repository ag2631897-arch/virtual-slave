"""Model clients: Anthropic SDK and universal OpenAI-compatible client for any AI model."""

from __future__ import annotations

import itertools
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from agent.config import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    LOCAL_PROVIDERS,
    PROVIDER_DEFAULTS,
    VALID_PROVIDERS,
    AgentConfig,
    parse_model_spec,
)
from agent.registry import ToolCall

TextCallback = Callable[[str], None]
Messages = list[dict[str, Any]]
OpenAITransport = Callable[[str, dict[str, str], dict[str, Any]], Iterable[bytes]]
GetTransport = Callable[[str, dict[str, str]], bytes]

_FALLBACK_IDS = itertools.count(1)
_AUTO_DETECT_ORDER: tuple[str, ...] = (
    "anthropic",
    "openai",
    "gemini",
    "groq",
    "openrouter",
    "deepseek",
    "mistral",
    "xai",
    "together",
    "fireworks",
    "github",
    "huggingface",
)


class ModelConfigError(ValueError):
    """Raised when no model provider credentials or endpoint are configured."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by a model provider (uncached input, output, and cache stats)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_creation_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens

    @property
    def cache_hit_rate(self) -> float:
        total_in = self.total_input_tokens
        return (self.cache_read_tokens / total_in) if total_in > 0 else 0.0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
        )

    def format_compact(self) -> str:
        """One-line summary suitable for CLI stats output."""
        base = f"in={self.total_input_tokens:,} out={self.output_tokens:,}"
        if self.cache_read_tokens or self.cache_creation_tokens:
            pct = int(round(self.cache_hit_rate * 100))
            base += f" (cached={self.cache_read_tokens:,}, {pct}% hit)"
        return base


@dataclass(frozen=True)
class ModelReply:
    """One assistant turn: content blocks in Anthropic message format plus the stop reason."""

    content: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [
            ToolCall(id=b["id"], name=b["name"], input=dict(b.get("input") or {}))
            for b in self.content
            if b.get("type") == "tool_use"
        ]


class ModelClient(Protocol):
    """Anything that can answer a conversation turn. Tests use a scripted FakeModel."""

    def create(self, *, system: str, tools: Messages, messages: Messages) -> ModelReply: ...

    def stream(
        self, *, system: str, tools: Messages, messages: Messages, on_text: TextCallback
    ) -> ModelReply: ...


def _sanitize_anthropic_messages(messages: Messages) -> Messages:
    """Strip internal underscore-prefixed keys (such as _extra_content) for Anthropic SDK."""
    cleaned: Messages = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            blocks = [
                {k: v for k, v in b.items() if not k.startswith("_")}
                if isinstance(b, dict)
                else b
                for b in content
            ]
            cleaned.append({**msg, "content": blocks})
        else:
            cleaned.append(msg)
    return cleaned


def _int_attr(obj: Any, name: str) -> int:
    val = getattr(obj, name, 0)
    return int(val) if isinstance(val, int) and val > 0 else 0


def _usage_from_anthropic(message: Any) -> TokenUsage:
    raw = getattr(message, "usage", None)
    if raw is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=_int_attr(raw, "input_tokens"),
        output_tokens=_int_attr(raw, "output_tokens"),
        cache_read_tokens=_int_attr(raw, "cache_read_input_tokens"),
        cache_creation_tokens=_int_attr(raw, "cache_creation_input_tokens"),
    )


def _usage_from_openai(raw: Any) -> TokenUsage:
    if not isinstance(raw, dict):
        return TokenUsage()
    prompt = int(raw.get("prompt_tokens") or 0)
    completion = int(raw.get("completion_tokens") or 0)
    details = raw.get("prompt_tokens_details")
    cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    uncached = max(0, prompt - cached)
    return TokenUsage(
        input_tokens=uncached,
        output_tokens=max(0, completion),
        cache_read_tokens=max(0, cached),
    )


def _apply_anthropic_cache_breakpoints(
    system: str,
    tools: Messages,
    messages: Messages,
) -> tuple[Any, Messages, Messages]:
    """Attach ephemeral prompt-caching markers to system, last tool, and latest user turn."""
    cache = {"type": "ephemeral"}
    cached_system: Any = (
        [{"type": "text", "text": system, "cache_control": dict(cache)}] if system else system
    )
    cached_tools = [dict(t) for t in tools]
    if cached_tools:
        cached_tools[-1]["cache_control"] = dict(cache)

    cached_messages = _sanitize_anthropic_messages(messages)
    for idx in range(len(cached_messages) - 1, -1, -1):
        msg = cached_messages[idx]
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            cached_messages[idx] = {
                **msg,
                "content": [{"type": "text", "text": content, "cache_control": dict(cache)}],
            }
            break
        if isinstance(content, list) and content:
            blocks = [dict(b) if isinstance(b, dict) else b for b in content]
            if isinstance(blocks[-1], dict):
                blocks[-1]["cache_control"] = dict(cache)
                cached_messages[idx] = {**msg, "content": blocks}
                break
    return cached_system, cached_tools, cached_messages


def reply_from_message(message: Any) -> ModelReply:
    """Convert an Anthropic SDK Message into a ModelReply holding plain dict blocks."""
    blocks: list[dict[str, Any]] = []
    for block in message.content:
        kind = getattr(block, "type", None)
        if kind == "text":
            blocks.append({"type": "text", "text": block.text})
        elif kind == "tool_use":
            blocks.append(
                {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
            )
    return ModelReply(
        content=blocks,
        stop_reason=message.stop_reason or "end_turn",
        usage=_usage_from_anthropic(message),
    )


class AnthropicModel:
    """ModelClient backed by the official anthropic SDK. Reads ANTHROPIC_API_KEY from env."""

    provider_name = "anthropic"

    def __init__(
        self,
        model: str,
        max_tokens: int,
        client: Any | None = None,
        *,
        prompt_caching: bool = True,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.prompt_caching = prompt_caching

    def _params(self, system: str, tools: Messages, messages: Messages) -> dict[str, Any]:
        if self.prompt_caching:
            req_system, req_tools, req_messages = _apply_anthropic_cache_breakpoints(
                system, tools, messages
            )
        else:
            req_system = system
            req_tools = tools
            req_messages = _sanitize_anthropic_messages(messages)
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": req_system,
            "messages": req_messages,
        }
        if req_tools:
            params["tools"] = req_tools
        return params

    def create(self, *, system: str, tools: Messages, messages: Messages) -> ModelReply:
        response = self._client.messages.create(**self._params(system, tools, messages))
        return reply_from_message(response)

    def stream(
        self, *, system: str, tools: Messages, messages: Messages, on_text: TextCallback
    ) -> ModelReply:
        with self._client.messages.stream(**self._params(system, tools, messages)) as stream:
            for text in stream.text_stream:
                on_text(text)
            response = stream.get_final_message()
        return reply_from_message(response)


def to_openai_messages(system: str, messages: Messages) -> list[dict[str, Any]]:
    """Translate internal Anthropic-style message history to OpenAI Chat Completions format."""
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "user":
            texts: list[str] = []
            for block in content:
                kind = block.get("type")
                if kind == "tool_result":
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": str(block.get("content", "")),
                        }
                    )
                elif kind == "text":
                    texts.append(str(block.get("text", "")))
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
        elif role == "assistant":
            texts = [str(b.get("text", "")) for b in content if b.get("type") == "text"]
            tool_calls = []
            for b in content:
                if b.get("type") != "tool_use":
                    continue
                tc_entry: dict[str, Any] = {
                    "id": b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                    },
                }
                if "_extra_content" in b:
                    tc_entry["extra_content"] = b["_extra_content"]
                tool_calls.append(tc_entry)
            entry: dict[str, Any] = {"role": "assistant"}
            joined = "".join(texts)
            entry["content"] = joined if joined else (None if tool_calls else "")
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
    return out


def to_openai_tools(tools: Messages) -> list[dict[str, Any]]:
    """Translate Anthropic-style tool definitions to OpenAI function tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"_invalid_json": raw}
    return parsed if isinstance(parsed, dict) else {"_invalid_json": raw}


def _build_reply(
    text: str,
    raw_calls: list[dict[str, Any]],
    finish_reason: str | None,
    usage: TokenUsage | None = None,
) -> ModelReply:
    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    for item in raw_calls:
        func = item.get("function") or {}
        name = str(func.get("name") or "")
        if not name:
            continue
        call_id = str(item.get("id") or f"call_{next(_FALLBACK_IDS)}")
        block: dict[str, Any] = {
            "type": "tool_use",
            "id": call_id,
            "name": name,
            "input": _parse_tool_arguments(func.get("arguments")),
        }
        if item.get("extra_content") is not None:
            block["_extra_content"] = item["extra_content"]
        blocks.append(block)
    has_calls = any(b["type"] == "tool_use" for b in blocks)
    stop = "tool_use" if (has_calls or finish_reason == "tool_calls") else "end_turn"
    return ModelReply(content=blocks, stop_reason=stop, usage=usage or TokenUsage())


class _MaxCompletionTokensRequired(Exception):
    """Internal signal to retry once using max_completion_tokens instead of max_tokens."""


class OpenAICompatModel:
    """Universal ModelClient for any OpenAI-compatible API (local or cloud)."""

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        base_url: str,
        api_key: str = "",
        provider_name: str = "openai_compat",
        timeout: float = 120.0,
        transport: OpenAITransport | None = None,
        get_transport: GetTransport | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.provider_name = provider_name
        self.timeout = timeout
        self._transport = transport
        self._get_transport = get_transport
        self._use_max_completion_tokens = False

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "agent/0.1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider_name == "openrouter":
            headers["X-Title"] = "Virtual Slave"
        return headers

    def _payload(
        self, *, system: str, tools: Messages, messages: Messages, stream: bool
    ) -> dict[str, Any]:
        token_key = "max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"
        body: dict[str, Any] = {
            "model": self.model,
            token_key: self.max_tokens,
            "messages": to_openai_messages(system, messages),
            "stream": stream,
        }
        if tools:
            body["tools"] = to_openai_tools(tools)
        return body

    def _endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _open_lines(self, payload: dict[str, Any]) -> Iterable[bytes]:
        url = self._endpoint()
        headers = self._headers()
        if self._transport is not None:
            return self._transport(url, headers, payload)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            if (
                exc.code == 400
                and "max_completion_tokens" in detail
                and not self._use_max_completion_tokens
            ):
                raise _MaxCompletionTokensRequired from exc
            raise RuntimeError(
                f"{self.provider_name} API error (HTTP {exc.code}): {detail}"
            ) from exc
        except (urllib.error.URLError, OSError) as exc:
            hint = ""
            if self.provider_name == "ollama":
                hint = " — is Ollama running?"
            elif self.provider_name == "lmstudio":
                hint = " — is LM Studio's local server running?"
            raise RuntimeError(
                f"Could not reach {self.provider_name} at {self.base_url}: {exc}{hint}"
            ) from exc

        def _iter_and_close() -> Iterable[bytes]:
            with resp:
                yield from resp

        return _iter_and_close()

    def _request_lines(
        self, *, system: str, tools: Messages, messages: Messages, stream: bool
    ) -> Iterable[bytes]:
        payload = self._payload(system=system, tools=tools, messages=messages, stream=stream)
        try:
            return self._open_lines(payload)
        except _MaxCompletionTokensRequired:
            self._use_max_completion_tokens = True
            retry_payload = self._payload(
                system=system, tools=tools, messages=messages, stream=stream
            )
            return self._open_lines(retry_payload)

    def create(self, *, system: str, tools: Messages, messages: Messages) -> ModelReply:
        lines = self._request_lines(system=system, tools=tools, messages=messages, stream=False)
        raw = b"".join(lines).decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON from {self.provider_name}: {raw[:200]}") from exc
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices returned by {self.provider_name}.")
        choice = choices[0]
        message = choice.get("message") or {}
        text = str(message.get("content") or "")
        usage = _usage_from_openai(body.get("usage"))
        return _build_reply(
            text, message.get("tool_calls") or [], choice.get("finish_reason"), usage
        )

    def stream(
        self, *, system: str, tools: Messages, messages: Messages, on_text: TextCallback
    ) -> ModelReply:
        lines = self._request_lines(system=system, tools=tools, messages=messages, stream=True)
        text_parts: list[str] = []
        tool_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage = TokenUsage()

        for raw_line in lines:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk.get("usage"), dict):
                usage = _usage_from_openai(chunk["usage"])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if isinstance(piece, str) and piece:
                text_parts.append(piece)
                on_text(piece)
            for pos, tc in enumerate(delta.get("tool_calls") or []):
                idx = int(tc.get("index", pos))
                entry = tool_acc.setdefault(
                    idx, {"id": "", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    entry["id"] = str(tc["id"])
                if tc.get("extra_content") is not None:
                    entry["extra_content"] = tc["extra_content"]
                func = tc.get("function") or {}
                if func.get("name"):
                    entry["function"]["name"] += str(func["name"])
                if func.get("arguments"):
                    entry["function"]["arguments"] += str(func["arguments"])

        ordered_calls = [tool_acc[i] for i in sorted(tool_acc)]
        return _build_reply("".join(text_parts), ordered_calls, finish_reason, usage)

    def list_models(self) -> list[str]:
        """Query GET {base_url}/models and return sorted model IDs."""
        url = f"{self.base_url}/models"
        headers = self._headers()
        if self._get_transport is not None:
            raw = self._get_transport(url, headers)
        else:
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    raw = resp.read()
            except (urllib.error.URLError, OSError) as exc:
                raise RuntimeError(
                    f"Could not list models from {self.provider_name} ({url}): {exc}"
                ) from exc
        try:
            body = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid model list response from {self.provider_name}.") from exc
        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list):
            return []
        ids = [str(item["id"]) for item in items if isinstance(item, dict) and item.get("id")]
        return sorted(ids)


def _api_key_for(provider: str, api_key_env: str = "") -> str:
    if api_key_env:
        return os.environ.get(api_key_env, "").strip()
    if provider == "gemini":
        return (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )
    env_var = PROVIDER_DEFAULTS[provider]["env_var"]
    return os.environ.get(env_var, "").strip() if env_var else ""


def _auto_detect_provider() -> str | None:
    for candidate in _AUTO_DETECT_ORDER:
        if _api_key_for(candidate):
            return candidate
    if os.environ.get("OPENAI_BASE_URL", "").strip():
        return "openai_compat"
    return None


def _base_url_for(provider: str, configured: str) -> str:
    if configured:
        return configured.rstrip("/")
    if provider == "ollama" and os.environ.get("OLLAMA_HOST", "").strip():
        host = os.environ["OLLAMA_HOST"].strip().rstrip("/")
        return host if host.endswith("/v1") else f"{host}/v1"
    if provider == "openai_compat" and os.environ.get("OPENAI_BASE_URL", "").strip():
        return os.environ["OPENAI_BASE_URL"].strip().rstrip("/")
    return PROVIDER_DEFAULTS[provider]["base_url"]


def available_providers() -> list[tuple[str, str, bool]]:
    """Return (provider, default_model, ready) for every built-in provider."""
    rows: list[tuple[str, str, bool]] = []
    for name in sorted(PROVIDER_DEFAULTS):
        preset = PROVIDER_DEFAULTS[name]
        ready = (name in LOCAL_PROVIDERS) or bool(_api_key_for(name))
        rows.append((name, preset["model"], ready))
    return rows


def create_model(
    config: AgentConfig,
    *,
    explicit_provider: bool = False,
    explicit_model: bool = False,
) -> ModelClient:
    """Create the configured ModelClient, auto-detecting configured providers from env."""
    provider = config.provider
    model_name = config.model
    base_url = config.base_url
    api_key_env = config.api_key_env

    spec_provider, spec_model = parse_model_spec(model_name)
    if spec_provider is not None and not explicit_provider:
        provider = spec_provider
        model_name = spec_model
        explicit_provider = True
        if not base_url or base_url == PROVIDER_DEFAULTS[config.provider]["base_url"]:
            base_url = PROVIDER_DEFAULTS[provider]["base_url"]

    if not explicit_provider and provider == "anthropic" and not base_url:
        detected = _auto_detect_provider()
        if detected is None:
            raise ModelConfigError(
                "No API key found (ANTHROPIC_API_KEY is not set). "
                "Use any model by setting a key (OPENAI_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, "
                "OPENROUTER_API_KEY, DEEPSEEK_API_KEY, MISTRAL_API_KEY, XAI_API_KEY, etc.), "
                "or run locally with --provider ollama / --provider lmstudio / --base-url URL."
            )
        if detected != "anthropic":
            provider = detected
            if not explicit_model and model_name == DEFAULT_MODEL:
                model_name = PROVIDER_DEFAULTS[provider]["model"]
            base_url = ""

    if provider == "anthropic":
        key_var = api_key_env or "ANTHROPIC_API_KEY"
        if not os.environ.get(key_var, "").strip():
            raise ModelConfigError(f"{key_var} is not set (environment or .env).")
        return AnthropicModel(
            model_name, config.max_tokens, prompt_caching=config.prompt_caching
        )

    api_key = _api_key_for(provider, api_key_env)
    required_var = api_key_env or PROVIDER_DEFAULTS[provider]["env_var"]
    if provider not in LOCAL_PROVIDERS and not api_key:
        raise ModelConfigError(
            f"{required_var} is not set for provider {provider!r} (set it in environment or .env)."
        )
    if api_key_env and not api_key:
        raise ModelConfigError(
            f"{api_key_env} is not set (set it in environment or .env)."
        )
    resolved_url = _base_url_for(provider, base_url)
    return OpenAICompatModel(
        model=model_name,
        max_tokens=config.max_tokens,
        base_url=resolved_url,
        api_key=api_key,
        provider_name=provider,
    )


def create_model_for_spec(
    base_config: AgentConfig,
    spec: str,
    *,
    explicit_provider: bool = False,
) -> tuple[str, ModelClient]:
    """Instantiate one ModelClient from a 'provider/model', 'provider', or bare model spec."""
    cleaned = spec.strip()
    if not cleaned:
        raise ModelConfigError("Model specification must not be empty.")
    low = cleaned.lower()
    if low in VALID_PROVIDERS:
        preset = PROVIDER_DEFAULTS[low]
        cfg = replace(
            base_config,
            provider=low,
            model=preset["model"],
            base_url=preset["base_url"],
            api_key_env="",
        )
        client = create_model(cfg, explicit_provider=True, explicit_model=True)
    else:
        spec_provider, spec_model = parse_model_spec(cleaned)
        if spec_provider is not None:
            preset = PROVIDER_DEFAULTS[spec_provider]
            cfg = replace(
                base_config,
                provider=spec_provider,
                model=spec_model,
                base_url=preset["base_url"],
                api_key_env="",
            )
            client = create_model(cfg, explicit_provider=True, explicit_model=True)
        else:
            use_explicit = (
                explicit_provider
                or base_config.provider != DEFAULT_PROVIDER
                or bool(base_config.base_url)
            )
            cfg = replace(base_config, model=cleaned)
            client = create_model(cfg, explicit_provider=use_explicit, explicit_model=True)
    resolved_provider = str(getattr(client, "provider_name", cfg.provider))
    resolved_model = str(getattr(client, "model", cfg.model))
    return (f"{resolved_provider}/{resolved_model}", client)


def create_session_model(
    config: AgentConfig,
    *,
    explicit_provider: bool = False,
    explicit_model: bool = False,
    on_round: Callable[[Any], None] | None = None,
) -> ModelClient:
    """Create either a single ModelClient or a parallel EnsembleModel from AgentConfig."""
    specs = list(dict.fromkeys(s.strip() for s in config.ensemble_models if s.strip()))
    if not specs:
        return create_model(
            config, explicit_provider=explicit_provider, explicit_model=explicit_model
        )
    if len(specs) == 1:
        _, client = create_model_for_spec(config, specs[0], explicit_provider=explicit_provider)
        return client

    from agent.ensemble import EnsembleModel, ModelMember

    members: list[ModelMember] = []
    seen_labels: set[str] = set()
    for spec in specs:
        label, client = create_model_for_spec(config, spec, explicit_provider=explicit_provider)
        if label not in seen_labels:
            seen_labels.add(label)
            members.append(ModelMember(label=label, client=client))
    if len(members) == 1:
        return members[0].client

    judge_member: ModelMember | None = None
    if config.judge_model.strip():
        j_label, j_client = create_model_for_spec(
            config, config.judge_model, explicit_provider=explicit_provider
        )
        existing = next((m for m in members if m.label == j_label), None)
        judge_member = existing if existing is not None else ModelMember(j_label, j_client)

    return EnsembleModel(
        members,
        mode=config.ensemble_mode,
        judge=judge_member,
        on_round=on_round,
    )
