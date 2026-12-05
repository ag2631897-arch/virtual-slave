"""Docker-contained virtual desktop & shell tools (closed computer sandbox)."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.computer_sandbox import (
    DEFAULT_EXEC_TIMEOUT,
    SANDBOX_HEIGHT,
    SANDBOX_WIDTH,
    ComputerBackend,
    ComputerSandboxError,
)
from agent.context import ToolContext
from agent.registry import Tier, ToolError, ToolResult, tool

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_BUTTON_MAP = {"left": 1, "middle": 2, "right": 3}


def _computer(ctx: ToolContext) -> ComputerBackend:
    if ctx.computer is None:
        raise ToolError("Docker computer sandbox is not configured.")
    return ctx.computer


def _sandbox_screenshot_path(ctx: ToolContext, name: str | None) -> Path:
    shots_dir = (ctx.cwd / ".agent" / "sandbox" / "screenshots").resolve()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if name:
        slug = _SAFE_NAME_RE.sub("-", name.strip().removesuffix(".png")).strip("-") or "screen"
        filename = f"{stamp}-{slug}.png"
    else:
        filename = f"{stamp}-sandbox.png"
    return (shots_dir / filename).resolve()


def _start_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    ws = ctx.display((ctx.cwd / ".agent" / "sandbox" / "workspace").resolve())
    return (
        "START ISOLATED DOCKER SANDBOX:\n"
        f"Image: {ctx.config.sandbox_image}\n"
        f"Network: {ctx.config.sandbox_network}\n"
        "Limits: --rm --cap-drop=ALL --security-opt=no-new-privileges --memory=2g --cpus=2\n"
        f"Mounted workspace (only): {ws} -> /workspace"
    )


@tool(
    name="sandbox_start",
    description=(
        "Start an ephemeral hardened Docker virtual-desktop container isolated from the host "
        "OS (--rm, no capabilities, only .agent/sandbox/workspace mounted). Always requires "
        "user confirmation (T2). Returns container details."
    ),
    schema={"type": "object", "properties": {}, "additionalProperties": False},
    tier=Tier.T2,
    preview=_start_preview,
)
def sandbox_start(ctx: ToolContext) -> ToolResult:
    try:
        return ToolResult.success(_computer(ctx).start())
    except ComputerSandboxError as exc:
        raise ToolError(str(exc)) from exc


def _exec_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    timeout = args.get("timeout", DEFAULT_EXEC_TIMEOUT)
    return (
        "SANDBOX SHELL (inside Docker /workspace):\n"
        f"Command: {args['command']}\nTimeout: {timeout}s"
    )


@tool(
    name="sandbox_exec",
    description=(
        "Run a shell command strictly inside the isolated Docker sandbox container at "
        "/workspace (never on the host OS). Always requires user confirmation (T2). Returns "
        "exit code and stdout/stderr."
    ),
    schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "minLength": 1,
                "description": "Shell command to run inside the Docker container.",
            },
            "timeout": {
                "type": "integer",
                "minimum": 1,
                "maximum": 300,
                "description": f"Timeout in seconds (default {DEFAULT_EXEC_TIMEOUT}).",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    tier=Tier.T2,
    preview=_exec_preview,
)
def sandbox_exec(
    ctx: ToolContext, command: str, timeout: int = DEFAULT_EXEC_TIMEOUT
) -> ToolResult:
    try:
        res = _computer(ctx).exec_command(command, timeout=timeout)
    except ComputerSandboxError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(res.format_for_model())


@tool(
    name="sandbox_screenshot",
    description=(
        "Capture a PNG screenshot of the virtual 1280x720 desktop inside the Docker sandbox "
        "(never the host Windows screen) and save it to .agent/sandbox/screenshots/."
    ),
    schema={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Optional short label for the screenshot filename.",
            },
        },
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def sandbox_screenshot(ctx: ToolContext, name: str | None = None) -> ToolResult:
    target = _sandbox_screenshot_path(ctx, name)
    try:
        w, h = _computer(ctx).screenshot(target)
    except ComputerSandboxError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(
        f"Saved virtual desktop screenshot ({w}x{h}) to {ctx.display(target)}."
    )


def _click_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    btn = args.get("button", "left")
    dbl = " (double-click)" if args.get("double") else ""
    return f"SANDBOX CLICK (virtual desktop): ({args['x']}, {args['y']}) button={btn}{dbl}"


@tool(
    name="sandbox_click",
    description=(
        "Click coordinates (x, y) on the virtual 1280x720 display inside the Docker sandbox "
        "(never moves the host mouse). Always requires user confirmation (T2)."
    ),
    schema={
        "type": "object",
        "properties": {
            "x": {
                "type": "integer",
                "minimum": 0,
                "maximum": SANDBOX_WIDTH - 1,
                "description": f"Horizontal pixel coordinate (0-{SANDBOX_WIDTH - 1}).",
            },
            "y": {
                "type": "integer",
                "minimum": 0,
                "maximum": SANDBOX_HEIGHT - 1,
                "description": f"Vertical pixel coordinate (0-{SANDBOX_HEIGHT - 1}).",
            },
            "button": {
                "type": "string",
                "enum": ["left", "middle", "right"],
                "description": "Mouse button (default 'left').",
            },
            "double": {
                "type": "boolean",
                "description": "Double-click instead of single-click (default false).",
            },
        },
        "required": ["x", "y"],
        "additionalProperties": False,
    },
    tier=Tier.T2,
    preview=_click_preview,
)
def sandbox_click(
    ctx: ToolContext,
    x: int,
    y: int,
    button: str = "left",
    double: bool = False,
) -> ToolResult:
    try:
        msg = _computer(ctx).click(x, y, button=_BUTTON_MAP[button], double=double)
    except ComputerSandboxError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(msg)


def _type_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    enter = bool(args.get("press_enter", False))
    return f"SANDBOX TYPE (virtual desktop):\nText: {args['text']}\nPress Enter: {enter}"


@tool(
    name="sandbox_type",
    description=(
        "Type text into the focused window of the virtual desktop inside the Docker sandbox "
        "(never types on the host OS). Always requires user confirmation (T2)."
    ),
    schema={
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 1, "description": "Text to type."},
            "press_enter": {
                "type": "boolean",
                "description": "Press Enter after typing (default false).",
            },
        },
        "required": ["text"],
        "additionalProperties": False,
    },
    tier=Tier.T2,
    preview=_type_preview,
)
def sandbox_type(ctx: ToolContext, text: str, press_enter: bool = False) -> ToolResult:
    try:
        msg = _computer(ctx).type_text(text, press_enter=press_enter)
    except ComputerSandboxError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(msg)


def _key_preview(ctx: ToolContext, args: dict[str, Any]) -> str:
    return f"SANDBOX KEY (virtual desktop): {args['keys']}"


@tool(
    name="sandbox_key",
    description=(
        "Send a key or key combination (e.g. 'Return', 'Tab', 'ctrl+l', 'alt+F4') to the "
        "virtual desktop inside the Docker sandbox. Always requires user confirmation (T2)."
    ),
    schema={
        "type": "object",
        "properties": {
            "keys": {
                "type": "string",
                "minLength": 1,
                "description": "xdotool key name or combo (e.g. 'Return', 'ctrl+c', 'Tab').",
            },
        },
        "required": ["keys"],
        "additionalProperties": False,
    },
    tier=Tier.T2,
    preview=_key_preview,
)
def sandbox_key(ctx: ToolContext, keys: str) -> ToolResult:
    try:
        msg = _computer(ctx).press_key(keys)
    except ComputerSandboxError as exc:
        raise ToolError(str(exc)) from exc
    return ToolResult.success(msg)


@tool(
    name="sandbox_stop",
    description=(
        "Stop and destroy the ephemeral Docker computer sandbox container. Safe to call even "
        "if no sandbox container is running."
    ),
    schema={"type": "object", "properties": {}, "additionalProperties": False},
    tier=Tier.T0,
)
def sandbox_stop(ctx: ToolContext) -> ToolResult:
    _computer(ctx).stop()
    return ToolResult.success("Stopped and removed the isolated Docker computer sandbox.")
