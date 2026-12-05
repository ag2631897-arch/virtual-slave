"""Unit tests for MemoryStore: frontmatter, dedup, forget, secrets, 8 KB consolidation, startup."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.memory import MAX_MEMORY_FILE_BYTES, MemoryStore


def test_remember_roundtrip_and_frontmatter(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    path = store.remember("python", "Prefers ruff and pytest", today="2026-12-05")

    assert path == (tmp_path / "memory" / "topics" / "python.md").resolve()
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\nname: python\n")
    assert "updated: 2026-12-05" in text
    assert "- Prefers ruff and pytest" in text

    recalled = store.recall("python")
    assert "Prefers ruff and pytest" in recalled
    listing = store.recall()
    assert "topics/python.md" in listing


def test_remember_updates_without_duplicating(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    store.remember("preferences", "Tone: formal")
    store.remember("preferences", "Tone: concise and direct")
    store.remember("preferences", "Use bullet lists")
    store.remember("preferences", "use bullet lists")

    text = store.recall("preferences")
    assert "Tone: formal" not in text
    assert text.count("Tone:") == 1
    assert "Tone: concise and direct" in text
    assert text.lower().count("use bullet lists") == 1


def test_forget_removes_line_completely(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    store.remember("python", "Uses Python 3.12")
    store.remember("python", "Dislikes tabs")

    removed = store.forget("tabs")
    assert removed == 1
    text = store.recall("python")
    assert "tabs" not in text.lower()
    assert "Uses Python 3.12" in text


def test_remember_refuses_secrets_and_path_escape(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    with pytest.raises(ValueError, match="secrets"):
        store.remember("keys", "API key is sk-ant-api03-1234567890abcdef")
    with pytest.raises(ValueError, match="secrets"):
        store.remember("profile", "SSN is 123-45-6789")
    with pytest.raises(ValueError, match="Invalid memory topic"):
        store.remember("../escape", "bad")


def test_consolidation_keeps_file_under_8kb(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    for idx in range(120):
        path = store.remember("notes", f"Decision {idx}: " + ("detail " * 20))
    assert path.stat().st_size <= MAX_MEMORY_FILE_BYTES
    text = path.read_text(encoding="utf-8")
    assert "Decision 119:" in text
    assert "Decision 0:" not in text


def test_startup_prompt_loads_profile_and_preferences_full_and_indexes_rest(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory")
    store.remember("profile", "Name: Aryan")
    store.remember("preferences", "Keep answers short")
    store.remember("projects/agent", "Single loop architecture", description="Terminal AI agent")
    store.remember("sql", "Uses Postgres 16", description="Database notes")

    prompt = store.load_startup_prompt()
    assert "Name: Aryan" in prompt
    assert "Keep answers short" in prompt
    assert "projects/agent.md: Terminal AI agent" in prompt
    assert "topics/sql.md: Database notes" in prompt
    # Topic body is NOT dumped in full at startup (recalled on demand)
    assert "Uses Postgres 16" not in prompt
