"""Tests for list_dir, search_files, edit_file, move_file, and delete_file."""

from __future__ import annotations

from pathlib import Path

from agent.context import ToolContext
from agent.permissions import PermissionGate
from agent.registry import Registry, ToolCall
from tests.fakes import ScriptedConfirm


def run(registry: Registry, ctx: ToolContext, name: str, **args):
    return registry.run(ToolCall(id="1", name=name, input=args), ctx)


def test_list_dir_skips_git_and_node_modules_and_respects_depth(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    (workdir / ".git").mkdir()
    (workdir / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (workdir / "node_modules").mkdir()
    (workdir / "node_modules" / "pkg.js").write_text("", encoding="utf-8")
    (workdir / "src" / "deep").mkdir(parents=True)
    (workdir / "src" / "app.py").write_text("x = 1", encoding="utf-8")
    (workdir / "src" / "deep" / "leaf.py").write_text("y = 2", encoding="utf-8")
    (workdir / "README.md").write_text("hi", encoding="utf-8")

    shallow = run(registry, ctx, "list_dir", path=".", depth=1)
    assert shallow.ok
    assert shallow.content.splitlines() == ["src/", "README.md"]

    deeper = run(registry, ctx, "list_dir", path=".", depth=3)
    assert deeper.ok
    assert "src/deep/leaf.py" in deeper.content
    assert ".git" not in deeper.content and "node_modules" not in deeper.content


def test_list_dir_errors(registry: Registry, ctx: ToolContext, workdir: Path) -> None:
    (workdir / "a.txt").write_text("hi", encoding="utf-8")
    assert not run(registry, ctx, "list_dir", path="missing").ok
    assert not run(registry, ctx, "list_dir", path="a.txt").ok


def test_search_files_regex_and_glob(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    (workdir / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (workdir / "b.md").write_text("def alpha in docs\n", encoding="utf-8")
    (workdir / ".env").write_text("def alpha_secret=1\n", encoding="utf-8")

    result = run(registry, ctx, "search_files", pattern=r"def\s+alpha", glob="*.py")
    assert result.ok
    assert "a.py:1: def alpha():" in result.content
    assert "b.md" not in result.content
    assert ".env" not in result.content


def test_search_files_invalid_regex_and_missing_path(
    registry: Registry, ctx: ToolContext
) -> None:
    bad_re = run(registry, ctx, "search_files", pattern="[unclosed")
    assert not bad_re.ok and "Invalid regex" in bad_re.content
    missing = run(registry, ctx, "search_files", pattern="abc", path="nope")
    assert not missing.ok and "Path not found" in missing.content


def test_edit_file_replaces_unique_match_and_shows_diff(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    target = workdir / "code.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(registry, ctx, confirm=confirm)
    call = ToolCall(
        id="1",
        name="edit_file",
        input={"path": "code.py", "old": "y = 2", "new": "y = 3"},
    )
    assert gate.check(call).allowed
    assert "-y = 2" in confirm.requests[0].preview
    assert "+y = 3" in confirm.requests[0].preview

    result = registry.run(call, ctx)
    assert result.ok
    assert target.read_text(encoding="utf-8") == "x = 1\ny = 3\n"


def test_edit_file_fails_when_missing_or_ambiguous(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    (workdir / "dup.txt").write_text("same\nsame\n", encoding="utf-8")
    not_found = run(registry, ctx, "edit_file", path="dup.txt", old="other", new="x")
    assert not not_found.ok and "Could not find" in not_found.content
    ambig = run(registry, ctx, "edit_file", path="dup.txt", old="same", new="x")
    assert not ambig.ok and "matched 2 times" in ambig.content


def test_move_file_moves_and_refuses_clobber(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    (workdir / "a.txt").write_text("data", encoding="utf-8")
    (workdir / "existing.txt").write_text("keep", encoding="utf-8")

    clobber = run(registry, ctx, "move_file", src="a.txt", dst="existing.txt")
    assert not clobber.ok and "already exists" in clobber.content

    confirm = ScriptedConfirm(["y"])
    # Moving user files always requires confirmation even with auto_approve_edits=True
    gate = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)
    call = ToolCall(id="1", name="move_file", input={"src": "a.txt", "dst": "sub/b.txt"})
    assert gate.check(call).allowed
    assert len(confirm.requests) == 1
    assert confirm.requests[0].allow_always is False

    result = registry.run(call, ctx)
    assert result.ok
    assert not (workdir / "a.txt").exists()
    assert (workdir / "sub" / "b.txt").read_text(encoding="utf-8") == "data"


def test_delete_file_moves_to_trash_and_always_prompts(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    target = workdir / "old.txt"
    target.write_text("bye", encoding="utf-8")

    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)
    call = ToolCall(id="1", name="delete_file", input={"path": "old.txt"})
    assert gate.check(call).allowed
    assert len(confirm.requests) == 1
    assert "trash" in confirm.requests[0].preview

    result = registry.run(call, ctx)
    assert result.ok
    assert not target.exists()
    trashed = list((workdir / ".agent" / "trash").glob("*-old.txt"))
    assert len(trashed) == 1
    assert trashed[0].read_text(encoding="utf-8") == "bye"


def test_delete_file_missing_and_protected_refused(
    registry: Registry, ctx: ToolContext, workdir: Path
) -> None:
    assert not run(registry, ctx, "delete_file", path="ghost.txt").ok
    (workdir / ".env").write_text("SECRET=1", encoding="utf-8")
    gate = PermissionGate(registry, ctx, confirm=ScriptedConfirm(["y"]), auto_approve_edits=True)
    assert not gate.check(ToolCall(id="1", name="delete_file", input={"path": ".env"})).allowed
    assert not gate.check(ToolCall(id="2", name="delete_file", input={"path": "."})).allowed
