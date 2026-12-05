"""Tool registry: the @tool decorator, schema validation, lookup and safe execution."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, best_match

if TYPE_CHECKING:
    from agent.context import ToolContext

MAX_OUTPUT_CHARS = 20_000
MAX_DESCRIPTION_WORDS = 60
_NAME_RE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")


class Tier(StrEnum):
    """Risk tier of a tool. See docs/safety.md for what each tier means."""

    T0 = "T0"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the model."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """The result contract every tool returns: {"ok": bool, "content": str}."""

    ok: bool
    content: str

    @classmethod
    def success(cls, content: str) -> ToolResult:
        return cls(ok=True, content=content)

    @classmethod
    def error(cls, content: str) -> ToolResult:
        return cls(ok=False, content=content)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "content": self.content}


class ToolError(Exception):
    """Raise inside a tool to return a short, actionable error result to the model."""


ArgsHook = Callable[["ToolContext", dict[str, Any]], Any]


@dataclass(frozen=True)
class ToolSpec:
    """Everything the registry and the permission gate need to know about a tool.

    path_args: names of arguments that are filesystem paths (checked by the gate).
    targets: extra paths the call touches that are not plain arguments.
    preview: text shown in the confirmation prompt (for example a diff).
    destructive: True when the call overwrites, moves or removes existing user data.
    guard: extra policy check; returns a deny reason or None.
    """

    name: str
    description: str
    schema: dict[str, Any]
    tier: Tier
    func: Callable[..., ToolResult | str]
    path_args: tuple[str, ...] = ()
    targets: ArgsHook | None = None
    preview: ArgsHook | None = None
    destructive: bool | ArgsHook = False
    guard: ArgsHook | None = None

    def definition(self) -> dict[str, Any]:
        """Return the tool definition in the format the model API expects."""
        return {"name": self.name, "description": self.description, "input_schema": self.schema}

    def target_paths(self, ctx: ToolContext, args: dict[str, Any]) -> list[str | Path]:
        """Return every raw path this call touches. Missing path args default to '.'."""
        raw: list[str | Path] = [args.get(name, ".") for name in self.path_args]
        if self.targets is not None:
            raw.extend(self.targets(ctx, args))
        return raw

    def is_destructive(self, ctx: ToolContext, args: dict[str, Any]) -> bool:
        if callable(self.destructive):
            return bool(self.destructive(ctx, args))
        return bool(self.destructive)


def _check_definition(name: str, description: str, schema: dict[str, Any]) -> None:
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"Tool name {name!r} must be snake_case.")
    words = len(description.split())
    if words == 0 or words >= MAX_DESCRIPTION_WORDS:
        raise ValueError(f"Tool {name!r} description must be 1-{MAX_DESCRIPTION_WORDS - 1} words.")
    if schema.get("type") != "object" or schema.get("additionalProperties") is not False:
        raise ValueError(f"Tool {name!r} schema must be an object with additionalProperties false.")
    for prop, prop_schema in schema.get("properties", {}).items():
        if not str(prop_schema.get("description", "")).strip():
            raise ValueError(f"Tool {name!r} field {prop!r} needs a description.")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Tool {name!r} has an invalid schema: {exc.message}") from exc


def truncate_result(result: ToolResult, limit: int = MAX_OUTPUT_CHARS) -> ToolResult:
    """Cut oversized output and add a note telling the model how to get the rest."""
    if len(result.content) <= limit:
        return result
    note = (
        f"\n\n[output truncated: showing {limit} of {len(result.content)} chars. "
        "Request a smaller range (for example offset/limit or a narrower query) to see the rest.]"
    )
    return ToolResult(ok=result.ok, content=result.content[:limit] + note)


class Registry:
    """Holds tool specs by name, validates inputs and runs tools without ever raising."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._validators: dict[str, Draft202012Validator] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"Tool {spec.name!r} is already registered.")
        _check_definition(spec.name, spec.description, spec.schema)
        self._tools[spec.name] = spec
        self._validators[spec.name] = Draft202012Validator(spec.schema)
        return spec

    def tool(
        self,
        *,
        name: str,
        description: str,
        schema: dict[str, Any],
        tier: Tier,
        path_args: tuple[str, ...] = (),
        targets: ArgsHook | None = None,
        preview: ArgsHook | None = None,
        destructive: bool | ArgsHook = False,
        guard: ArgsHook | None = None,
    ) -> Callable[[Callable[..., ToolResult | str]], Callable[..., ToolResult | str]]:
        """Decorator that registers a function as a tool. The function receives ctx first."""

        def decorator(func: Callable[..., ToolResult | str]) -> Callable[..., ToolResult | str]:
            self.register(
                ToolSpec(
                    name=name,
                    description=description,
                    schema=schema,
                    tier=tier,
                    func=func,
                    path_args=path_args,
                    targets=targets,
                    preview=preview,
                    destructive=destructive,
                    guard=guard,
                )
            )
            return func

        return decorator

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[ToolSpec]:
        return iter(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools)

    def definitions(self, names: Iterable[str] | None = None) -> list[dict[str, Any]]:
        """Return model-facing definitions, optionally limited to the given tool names."""
        allowed = None if names is None else set(names)
        specs = self._tools.values()
        return [s.definition() for s in specs if allowed is None or s.name in allowed]

    def validate(self, call: ToolCall) -> str | None:
        """Return an error message if the call is unknown or its input fails the schema."""
        validator = self._validators.get(call.name)
        if validator is None:
            return f"Unknown tool: {call.name!r}."
        error = best_match(validator.iter_errors(call.input))
        if error is None:
            return None
        where = "/".join(str(p) for p in error.absolute_path) or "input"
        return f"Invalid input for {call.name} at {where}: {error.message}"

    def run(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        """Run a tool. Exceptions become error results; output is truncated to the limit."""
        problem = self.validate(call)
        if problem is not None:
            return ToolResult.error(problem)
        spec = self._tools[call.name]
        try:
            output = spec.func(ctx, **call.input)
        except ToolError as exc:
            return ToolResult.error(str(exc))
        except Exception as exc:  # tools must never raise into the loop
            return ToolResult.error(f"{call.name} failed unexpectedly: {type(exc).__name__}: {exc}")
        if isinstance(output, str):
            output = ToolResult.success(output)
        if not isinstance(output, ToolResult):
            return ToolResult.error(f"{call.name} returned an invalid result type.")
        return truncate_result(output)


REGISTRY = Registry()
tool = REGISTRY.tool
