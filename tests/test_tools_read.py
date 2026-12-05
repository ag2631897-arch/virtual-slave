"""read_file: success and failure cases."""

from __future__ import annotations

from pathlib import Path

from agent.context import ToolContext
from agent.registry import Registry, ToolCall


def run(registry: Registry, ctx: ToolContext, **args):
    return registry.run(ToolCall(id="1", name="read_file", input=args), ctx)


def test_read_file_numbers_lines(registry, ctx, workdir: Path) -> None:
    (workdir / "a.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    result = run(registry, ctx, path="a.txt")
    assert result.ok
    assert result.content.splitlines() == ["     1\talpha", "     2\tbeta", "     3\tgamma"]


def test_read_file_offset_and_limit(registry, ctx, workdir: Path) -> None:
    (workdir / "a.txt").write_text("\n".join(f"line{i}" for i in range(1, 11)), encoding="utf-8")
    result = run(registry, ctx, path="a.txt", offset=4, limit=2)
    assert "line4" in result.content and "line5" in result.content
    assert "line6" not in result.content
    assert "[showing lines 4-5 of 10]" in result.content


def test_read_file_truncates_with_continue_note(registry, ctx, workdir: Path) -> None:
    (workdir / "big.txt").write_text("\n".join("x" * 100 for _ in range(500)), encoding="utf-8")
    result = run(registry, ctx, path="big.txt")
    assert result.ok
    assert len(result.content) <= 20_000
    assert "Call read_file with offset=" in result.content


def test_read_file_missing(registry, ctx) -> None:
    result = run(registry, ctx, path="nope.txt")
    assert not result.ok and "File not found" in result.content


def test_read_file_directory_and_binary(registry, ctx, workdir: Path) -> None:
    (workdir / "sub").mkdir()
    (workdir / "bin.dat").write_bytes(b"\x00\x01\x02")
    assert "directory" in run(registry, ctx, path="sub").content
    assert "binary" in run(registry, ctx, path="bin.dat").content


def test_read_file_offset_past_end(registry, ctx, workdir: Path) -> None:
    (workdir / "a.txt").write_text("one\n", encoding="utf-8")
    result = run(registry, ctx, path="a.txt", offset=5)
    assert not result.ok and "past the end" in result.content


def test_read_file_outside_root_denied(registry, ctx, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    result = run(registry, ctx, path=str(outside))
    assert not result.ok and "outside the allowed roots" in result.content
    result = run(registry, ctx, path="../outside.txt")
    assert not result.ok and "outside the allowed roots" in result.content


def test_read_file_protected_denied(registry, ctx, workdir: Path) -> None:
    (workdir / ".env").write_text("KEY=1", encoding="utf-8")
    result = run(registry, ctx, path=".env")
    assert not result.ok and "protected" in result.content
