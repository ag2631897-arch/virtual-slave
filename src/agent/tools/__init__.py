"""Built-in tools and token-saving tool-profile selection."""

from __future__ import annotations

import re
from typing import Any

from agent.registry import REGISTRY, Registry

CORE_CODING_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "list_dir",
        "search_files",
        "write_file",
        "edit_file",
        "patch_file",
        "move_file",
        "delete_file",
        "code_outline",
        "analyze_code",
        "run_shell",
        "set_plan",
        "update_phase",
        "get_plan",
        "write_doc",
        "update_doc",
        "remember",
        "recall",
        "run_research",
    }
)

OPTIONAL_TOOL_GROUPS: dict[str, tuple[frozenset[str], re.Pattern[str]]] = {
    "web": (
        frozenset({"web_search", "fetch_url"}),
        re.compile(
            r"(?i)\b(?:https?://|www\.|web|internet|online|fetch|url|website|search\s+for|"
            r"google|duckduckgo|research|latest|release\s+notes|documentation\s+online|news|pricing)\b"
        ),
    ),
    "email_calendar": (
        frozenset(
            {
                "email_search",
                "email_read",
                "email_draft",
                "email_send",
                "calendar_list",
                "calendar_create",
            }
        ),
        re.compile(
            r"(?i)\b(?:email|emails|gmail|inbox|mail|draft|calendar|schedule|meeting|"
            r"meetings|event|events|invite|attendee|appointment)\b"
        ),
    ),
    "browser": (
        frozenset(
            {
                "browser_open",
                "browser_read",
                "browser_screenshot",
                "browser_click",
                "browser_type",
                "browser_close",
            }
        ),
        re.compile(
            r"(?i)\b(?:browser|playwright|webpage|website|screenshot|click|button|"
            r"scrape|navigate|open\s+https?://|youtube|login\s+page)\b"
        ),
    ),
    "computer": (
        frozenset(
            {
                "sandbox_start",
                "sandbox_exec",
                "sandbox_screenshot",
                "sandbox_click",
                "sandbox_type",
                "sandbox_key",
                "sandbox_stop",
            }
        ),
        re.compile(
            r"(?i)\b(?:sandbox|docker|container|desktop|gui|xvfb|virtual\s+machine|computer)\b"
        ),
    ),
}


def load_builtin_tools() -> Registry:
    """Import every built-in tool module and return the populated registry."""
    from agent.tools import (  # noqa: F401
        browser,
        code,
        computer,
        docs,
        email,
        files,
        plan,
        research,
        web,
    )

    return REGISTRY


def _conversation_signals(messages: list[dict[str, Any]]) -> tuple[str, set[str]]:
    """Collect user text and already-used tool names from conversation history."""
    user_chunks: list[str] = []
    used_tools: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            if isinstance(content, str):
                user_chunks.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        user_chunks.append(str(block.get("text", "")))
        elif role == "assistant" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = str(block.get("name") or "")
                    if name:
                        used_tools.add(name)
    return ("\n".join(user_chunks), used_tools)


def select_tool_names(
    registry: Registry,
    profile: str,
    messages: list[dict[str, Any]],
) -> list[str]:
    """Choose which tool schemas to send to the model to minimize per-turn token overhead."""
    all_names = registry.names()
    if profile == "all":
        return all_names
    if profile == "coding":
        return [name for name in all_names if name in CORE_CODING_TOOLS]

    # "auto": include core coding/planning/docs/memory/research tools plus any custom
    # unregistered-group tools, and activate optional heavy groups only when relevant.
    all_optional = set().union(*(tools for tools, _ in OPTIONAL_TOOL_GROUPS.values()))
    selected: set[str] = {name for name in all_names if name not in all_optional}
    user_text, used_tools = _conversation_signals(messages)
    for group_tools, trigger in OPTIONAL_TOOL_GROUPS.values():
        if (used_tools & group_tools) or (user_text and trigger.search(user_text)):
            selected.update(group_tools)
    return [name for name in all_names if name in selected]
