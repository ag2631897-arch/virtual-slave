"""Markdown persistent memory under .agent/memory/. Never writes outside memory_dir."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from agent.paths import is_within
from agent.secrets import contains_secret

MAX_MEMORY_FILE_BYTES = 8 * 1024
_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_ID_NUMBER_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]*?){13,19}\b")


@dataclass(frozen=True)
class MemoryEntry:
    """Parsed metadata and bullet facts from one memory markdown file."""

    rel_path: str
    name: str
    description: str
    updated: str
    facts: tuple[str, ...]


def slugify(raw: str) -> str:
    """Turn a topic or project label into a safe lowercase filename slug."""
    cleaned = _SLUG_RE.sub("-", raw.strip().lower()).strip("-_")
    if not cleaned:
        raise ValueError(f"Invalid memory topic {raw!r}.")
    return cleaned


def _parse_memory_file(path: Path, root: Path) -> MemoryEntry:
    text = path.read_text(encoding="utf-8", errors="replace")
    meta = {"name": path.stem, "description": "", "updated": ""}
    body = text
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            header = text[4:end]
            body = text[end + 4 :]
            for line in header.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip().lower()
                    if k in meta:
                        meta[k] = v.strip()
    facts: list[str] = []
    for raw_line in body.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("- "):
            facts.append(stripped[2:].strip())
        elif stripped:
            facts.append(stripped)
    return MemoryEntry(
        rel_path=path.relative_to(root).as_posix(),
        name=meta["name"] or path.stem,
        description=meta["description"] or f"Notes on {path.stem}",
        updated=meta["updated"],
        facts=tuple(facts),
    )


def _render_memory_file(name: str, description: str, updated: str, facts: list[str]) -> str:
    lines = [
        "---",
        f"name: {name}",
        f"description: {description}",
        f"updated: {updated}",
        "---",
    ]
    lines.extend(f"- {fact}" for fact in facts)
    return "\n".join(lines) + "\n"


def _fact_key(fact: str) -> str:
    """Return a normalized key used to detect updates to an existing fact line."""
    normalized = " ".join(fact.strip().lower().split())
    if ":" in normalized:
        prefix = normalized.split(":", 1)[0].strip()
        if 2 <= len(prefix) <= 60:
            return f"k:{prefix}"
    return f"v:{normalized}"


class MemoryStore:
    """Reads, updates, consolidates and deletes markdown facts inside memory_dir only."""

    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir = memory_dir.resolve()

    def resolve_topic_path(self, topic: str) -> Path:
        """Map a topic name to a markdown path guaranteed to sit inside memory_dir."""
        raw = topic.strip().replace("\\", "/")
        if not raw or ".." in raw.split("/") or raw.startswith("/"):
            raise ValueError(f"Invalid memory topic {topic!r}.")
        trimmed = raw.removesuffix(".md")
        if trimmed in ("profile", "preferences"):
            rel = Path(f"{trimmed}.md")
        elif trimmed.startswith("projects/"):
            rel = Path("projects") / f"{slugify(trimmed.removeprefix('projects/'))}.md"
        elif trimmed.startswith("topics/"):
            rel = Path("topics") / f"{slugify(trimmed.removeprefix('topics/'))}.md"
        else:
            rel = Path("topics") / f"{slugify(trimmed)}.md"
        target = (self.memory_dir / rel).resolve()
        if not is_within(target, self.memory_dir):
            raise ValueError(f"Memory path {target} escapes {self.memory_dir}.")
        return target

    def list_entries(self) -> list[MemoryEntry]:
        """Return every markdown memory file under memory_dir sorted by relative path."""
        if not self.memory_dir.is_dir():
            return []
        entries: list[MemoryEntry] = []
        for file_path in sorted(self.memory_dir.rglob("*.md")):
            resolved = file_path.resolve()
            if not is_within(resolved, self.memory_dir):
                continue
            entries.append(_parse_memory_file(resolved, self.memory_dir))
        return entries

    def load_startup_prompt(self) -> str:
        """Load profile.md and preferences.md in full plus an index of all other memory files."""
        if not self.memory_dir.is_dir():
            return ""
        sections: list[str] = []
        for core in ("profile.md", "preferences.md"):
            path = (self.memory_dir / core).resolve()
            if path.is_file() and is_within(path, self.memory_dir):
                content = path.read_text(encoding="utf-8", errors="replace").strip()
                if content:
                    sections.append(f"### {core}\n{content}")

        index_lines: list[str] = []
        for entry in self.list_entries():
            if entry.rel_path in ("profile.md", "preferences.md"):
                continue
            index_lines.append(f"- {entry.rel_path}: {entry.description}")
        if index_lines:
            sections.append(
                "### Memory index (read on demand with recall)\n" + "\n".join(index_lines)
            )
        return "\n\n".join(sections)

    def remember(
        self,
        topic: str,
        fact: str,
        *,
        description: str | None = None,
        today: str | None = None,
    ) -> Path:
        """Append or update one fact line in the topic's memory file and keep it under 8 KB."""
        clean_fact = " ".join(fact.strip().splitlines()).lstrip("- ").strip()
        if not clean_fact:
            raise ValueError("Fact must not be empty.")
        if contains_secret(clean_fact) or _ID_NUMBER_RE.search(clean_fact):
            raise ValueError("Refusing to store secrets, API keys, passwords or ID numbers.")

        target = self.resolve_topic_path(topic)
        stamp = today or date.today().isoformat()
        if target.is_file():
            existing = _parse_memory_file(target, self.memory_dir)
            name = existing.name
            desc = description or existing.description
            facts = list(existing.facts)
        else:
            name = target.stem
            desc = description or f"Notes on {name}"
            facts = []

        key = _fact_key(clean_fact)
        replaced = False
        for index, current in enumerate(facts):
            if _fact_key(current) == key:
                facts[index] = clean_fact
                replaced = True
                break
        if not replaced:
            facts.append(clean_fact)

        facts = self._consolidate_facts(name, desc, stamp, facts)
        target.parent.mkdir(parents=True, exist_ok=True)
        rendered = _render_memory_file(name, desc, stamp, facts)
        target.write_text(rendered, encoding="utf-8", newline="\n")
        return target

    def recall(self, topic: str | None = None) -> str:
        """List all memory files when topic is omitted, or return the contents of one topic."""
        entries = self.list_entries()
        if topic is None or not topic.strip():
            if not entries:
                return "No memory files stored yet."
            lines = [f"- {e.rel_path}: {e.description} ({len(e.facts)} facts)" for e in entries]
            return "\n".join(lines)

        candidates = self._lookup_candidates(topic)
        for path in candidates:
            if path.is_file() and is_within(path, self.memory_dir):
                return path.read_text(encoding="utf-8", errors="replace").strip()
        available = ", ".join(e.rel_path for e in entries) or "none"
        raise FileNotFoundError(f"Memory topic {topic!r} not found. Available: {available}")

    def forget(self, text: str, *, topic: str | None = None, today: str | None = None) -> int:
        """Delete any fact line matching text completely. Returns the number of lines removed."""
        needle = text.strip().lower()
        if not needle:
            raise ValueError("Text to forget must not be empty.")
        stamp = today or date.today().isoformat()
        targets: list[Path]
        if topic is not None:
            targets = [p for p in self._lookup_candidates(topic) if p.is_file()]
        else:
            targets = [self.memory_dir / e.rel_path for e in self.list_entries()]

        removed = 0
        for path in targets:
            resolved = path.resolve()
            if not is_within(resolved, self.memory_dir) or not resolved.is_file():
                continue
            entry = _parse_memory_file(resolved, self.memory_dir)
            kept = [fact for fact in entry.facts if needle not in fact.lower()]
            diff = len(entry.facts) - len(kept)
            if diff > 0:
                removed += diff
                rendered = _render_memory_file(entry.name, entry.description, stamp, kept)
                resolved.write_text(rendered, encoding="utf-8", newline="\n")
        return removed

    def consolidate(self, path: Path, *, today: str | None = None) -> None:
        """Deduplicate and trim an existing memory file so it stays under MAX_MEMORY_FILE_BYTES."""
        resolved = path.resolve()
        if not is_within(resolved, self.memory_dir) or not resolved.is_file():
            raise ValueError(f"Path {path} is not a memory file inside {self.memory_dir}.")
        entry = _parse_memory_file(resolved, self.memory_dir)
        stamp = today or date.today().isoformat()
        facts = self._consolidate_facts(entry.name, entry.description, stamp, list(entry.facts))
        resolved.write_text(
            _render_memory_file(entry.name, entry.description, stamp, facts),
            encoding="utf-8",
            newline="\n",
        )

    def _lookup_candidates(self, topic: str) -> list[Path]:
        raw = topic.strip().replace("\\", "/").removesuffix(".md")
        if not raw or ".." in raw.split("/") or raw.startswith("/"):
            return []
        paths: list[Path] = []
        if "/" in raw:
            paths.append((self.memory_dir / f"{raw}.md").resolve())
        else:
            slug = slugify(raw)
            for rel in (f"{slug}.md", f"topics/{slug}.md", f"projects/{slug}.md"):
                paths.append((self.memory_dir / rel).resolve())
        return [p for p in paths if is_within(p, self.memory_dir)]

    @staticmethod
    def _consolidate_facts(name: str, desc: str, stamp: str, facts: list[str]) -> list[str]:
        # Keep the latest occurrence of any duplicate key, then drop oldest lines if > 8 KB.
        deduped: list[str] = []
        seen: set[str] = set()
        for fact in reversed(facts):
            key = _fact_key(fact)
            if key not in seen:
                seen.add(key)
                deduped.append(fact)
        deduped.reverse()
        while len(deduped) > 1:
            rendered = _render_memory_file(name, desc, stamp, deduped)
            if len(rendered.encode("utf-8")) <= MAX_MEMORY_FILE_BYTES:
                break
            deduped.pop(0)
        return deduped
