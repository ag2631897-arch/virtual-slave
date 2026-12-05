"""Multi-phase execution plan tracker kept in session memory."""

from __future__ import annotations

from dataclasses import dataclass

VALID_PHASE_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "done", "blocked"})
_STATUS_MARK: dict[str, str] = {
    "pending": "[ ]",
    "in_progress": "[>]",
    "done": "[x]",
    "blocked": "[!]",
}


@dataclass
class Phase:
    """One verifiable phase of a multi-phase coding or engineering task."""

    id: int
    title: str
    goal: str
    verify: str = ""
    status: str = "pending"
    notes: str = ""


class TaskPlan:
    """Tracks a phased breakdown of a project or task inside a session."""

    def __init__(self) -> None:
        self.goal: str = ""
        self.phases: list[Phase] = []

    def clear(self) -> None:
        """Reset the active plan."""
        self.goal = ""
        self.phases = []

    def has_plan(self) -> bool:
        """True when at least one phase is registered."""
        return bool(self.phases)

    def set_plan(self, goal: str, phases: list[dict[str, str]]) -> str:
        """Replace the active plan with a new ordered list of phases."""
        cleaned_goal = goal.strip()
        if not cleaned_goal:
            raise ValueError("Plan goal must not be empty.")
        if not phases:
            raise ValueError("Plan must include at least one phase.")
        built: list[Phase] = []
        for idx, raw in enumerate(phases, start=1):
            title = str(raw.get("title", "")).strip()
            phase_goal = str(raw.get("goal", "")).strip()
            verify = str(raw.get("verify", "")).strip()
            if not title or not phase_goal:
                raise ValueError(f"Phase {idx} must include both title and goal.")
            status = "in_progress" if idx == 1 else "pending"
            built.append(Phase(id=idx, title=title, goal=phase_goal, verify=verify, status=status))
        self.goal = cleaned_goal
        self.phases = built
        return self.format_summary()

    def update_phase(self, phase_id: int, status: str, notes: str = "") -> str:
        """Update the status and optional verification notes of one phase."""
        if not self.phases:
            raise ValueError("No active plan. Call set_plan first.")
        if status not in VALID_PHASE_STATUSES:
            allowed = ", ".join(sorted(VALID_PHASE_STATUSES))
            raise ValueError(f"Invalid status {status!r}; choose from: {allowed}.")
        target = next((p for p in self.phases if p.id == phase_id), None)
        if target is None:
            raise ValueError(f"Phase {phase_id} not found (valid ids: 1..{len(self.phases)}).")
        target.status = status
        if notes.strip():
            target.notes = notes.strip()
        # Automatically advance the next pending phase to in_progress when finishing one.
        if status == "done" and not any(p.status == "in_progress" for p in self.phases):
            for nxt in self.phases:
                if nxt.status == "pending":
                    nxt.status = "in_progress"
                    break
        return self.format_summary()

    def remaining_phases(self) -> list[Phase]:
        """Return phases that are still pending or in_progress."""
        return [p for p in self.phases if p.status in ("pending", "in_progress")]

    def has_incomplete_work(self) -> bool:
        """True when there is an active plan with at least one pending or in_progress phase."""
        return bool(self.remaining_phases())

    def next_phase(self) -> Phase | None:
        """Return the active in_progress phase, or the first pending phase."""
        for phase in self.phases:
            if phase.status == "in_progress":
                return phase
        for phase in self.phases:
            if phase.status == "pending":
                return phase
        return None

    def format_summary(self) -> str:
        """Render a compact, token-efficient checklist of all phases."""
        if not self.phases:
            return "No active task plan."
        done_count = sum(1 for p in self.phases if p.status == "done")
        lines = [f"Plan: {self.goal} ({done_count}/{len(self.phases)} done)"]
        for phase in self.phases:
            mark = _STATUS_MARK.get(phase.status, "[ ]")
            line = f"  {mark} P{phase.id} {phase.title}: {phase.goal}"
            if phase.verify:
                line += f" | verify: {phase.verify}"
            if phase.notes:
                line += f" | notes: {phase.notes}"
            lines.append(line)
        nxt = self.next_phase()
        if nxt is not None:
            lines.append(f"Next: P{nxt.id} ({nxt.title})")
        elif done_count == len(self.phases):
            lines.append("Status: all phases complete.")
        return "\n".join(lines)
