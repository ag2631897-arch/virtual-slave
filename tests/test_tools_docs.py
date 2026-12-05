"""Tests for write_doc, update_doc, remember, and recall tools."""

from __future__ import annotations

from pathlib import Path

from agent.context import ToolContext
from agent.permissions import PermissionGate
from agent.registry import Registry, ToolCall
from tests.fakes import ScriptedConfirm


def run(registry: Registry, ctx: ToolContext, tool_name: str, **args):
    return registry.run(ToolCall(id="1", name=tool_name, input=args), ctx)


def test_write_doc_creates_doc_and_updates_index(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    content = "# Design Note\n\nPurpose: capture v1 API decisions.\nUpdated: 2026-12-05\n"
    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(registry, ctx, confirm=confirm)
    call = ToolCall(id="1", name="write_doc", input={"name": "design-note", "content": content})

    assert gate.check(call).allowed
    assert "+# Design Note" in confirm.requests[0].preview

    result = registry.run(call, ctx)
    assert result.ok
    assert (workdir / "docs" / "design-note.md").read_text(encoding="utf-8") == content
    index_text = (workdir / "docs" / "index.md").read_text(encoding="utf-8")
    assert "[design-note.md](design-note.md): Purpose: capture v1 API decisions." in index_text


def test_write_doc_refuses_existing_and_escape(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    first = run(registry, ctx, "write_doc", name="dup", content="# Dup\n\nOne line.\n")
    assert first.ok
    second = run(registry, ctx, "write_doc", name="dup", content="# Again\n")
    assert not second.ok and "already exists" in second.content

    escape = run(registry, ctx, "write_doc", name="../outside", content="# Bad\n")
    assert not escape.ok and "docs/" in escape.content


def test_update_doc_edits_target_and_fails_on_missing_or_ambiguous(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    run(registry, ctx, "write_doc", name="plan", content="# Plan\n\nStatus: draft\n")
    ok = run(registry, ctx, "update_doc", name="plan", old="Status: draft", new="Status: final")
    assert ok.ok
    assert "Status: final" in (workdir / "docs" / "plan.md").read_text(encoding="utf-8")

    missing = run(registry, ctx, "update_doc", name="ghost", old="a", new="b")
    assert not missing.ok and "Doc not found" in missing.content


def test_remember_is_auto_approved_and_recall_reads_it(
    registry: Registry, ctx: ToolContext
) -> None:
    confirm = ScriptedConfirm([])  # zero prompts expected for memory path!
    gate = PermissionGate(registry, ctx, confirm=confirm)
    call = ToolCall(
        id="1", name="remember", input={"topic": "editor", "fact": "Prefers Neovim"}
    )
    decision = gate.check(call)
    assert decision.allowed and decision.via == "auto"
    assert confirm.requests == []

    saved = registry.run(call, ctx)
    assert saved.ok
    recalled = run(registry, ctx, "recall", topic="editor")
    assert recalled.ok and "Prefers Neovim" in recalled.content


def test_remember_and_recall_fail_when_memory_disabled(
    registry: Registry, ctx: ToolContext
) -> None:
    ctx.memory = None
    assert not run(registry, ctx, "remember", topic="x", fact="y").ok
    assert not run(registry, ctx, "recall").ok
