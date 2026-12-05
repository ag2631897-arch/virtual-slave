"""Tests for email and calendar tools, including T2 full-message confirmation rules."""

from __future__ import annotations

from datetime import UTC, datetime

from agent.context import ToolContext
from agent.google_api import CalendarEvent, EmailDetail
from agent.loop import Agent
from agent.permissions import PermissionGate, deny_all
from agent.registry import Registry, ToolCall
from agent.tools.email import parse_calendar_range
from tests.fakes import FakeGoogleClient, FakeModel, ScriptedConfirm, text_reply, tool_reply


def run(registry: Registry, ctx: ToolContext, tool_name: str, **args):
    return registry.run(ToolCall(id="1", name=tool_name, input=args), ctx)


def test_email_search_and_read_are_t0_and_handle_errors(
    registry: Registry, ctx: ToolContext, google: FakeGoogleClient
) -> None:
    google.messages["m1"] = EmailDetail(
        id="m1",
        sender="alice@example.com",
        to="me@example.com",
        subject="Roadmap Q1",
        date="2026-12-05",
        body="Let us review the Q1 roadmap tomorrow.",
    )
    confirm = ScriptedConfirm([])
    gate = PermissionGate(registry, ctx, confirm=confirm)

    search_call = ToolCall(id="1", name="email_search", input={"query": "roadmap"})
    assert gate.check(search_call).allowed and confirm.requests == []
    found = registry.run(search_call, ctx)
    assert found.ok and "m1" in found.content and "Roadmap Q1" in found.content

    read_call = ToolCall(id="2", name="email_read", input={"id": "m1"})
    assert gate.check(read_call).allowed and confirm.requests == []
    detail = registry.run(read_call, ctx)
    assert detail.ok and "review the Q1 roadmap" in detail.content

    missing = run(registry, ctx, "email_read", id="does_not_exist")
    assert not missing.ok and "not found" in missing.content


def test_email_draft_saves_without_sending(
    registry: Registry, ctx: ToolContext, google: FakeGoogleClient
) -> None:
    confirm = ScriptedConfirm(["y"])
    gate = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)
    call = ToolCall(
        id="1",
        name="email_draft",
        input={"to": "bob@example.com", "subject": "Hi", "body": "Checking in."},
    )
    # Even with auto_approve_edits=True, email_draft still prompts because it has no file path
    assert gate.check(call).allowed
    assert len(confirm.requests) == 1
    assert "SAVE DRAFT" in confirm.requests[0].preview

    res = registry.run(call, ctx)
    assert res.ok and "draft_1" in res.content
    assert "draft_1" in google.drafts
    assert google.sent == []


def test_email_send_is_t2_shows_full_message_and_never_auto_approves(
    registry: Registry, ctx: ToolContext, google: FakeGoogleClient
) -> None:
    draft = google.create_draft(
        to="ceo@example.com",
        subject="Launch Update",
        body="Everything is green for Friday.",
    )
    confirm = ScriptedConfirm(["a", "n", "y"])
    gate = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)
    call = ToolCall(id="1", name="email_send", input={"draft_id": draft.draft_id})

    # 'a' denied (T2 never offers always)
    assert not gate.check(call).allowed
    assert confirm.requests[0].allow_always is False
    assert "ceo@example.com" in confirm.requests[0].preview
    assert "Launch Update" in confirm.requests[0].preview
    assert "Everything is green for Friday." in confirm.requests[0].preview

    # 'n' denied -> nothing sent
    assert not gate.check(call).allowed
    assert google.sent == []

    # 'y' approved -> sends the draft
    assert gate.check(call).allowed
    res = registry.run(call, ctx)
    assert res.ok and len(google.sent) == 1
    assert google.sent[0].subject == "Launch Update"


def test_email_send_never_runs_without_confirmation_in_loop(
    registry: Registry, ctx: ToolContext, google: FakeGoogleClient
) -> None:
    draft = google.create_draft(to="a@b.com", subject="Sub", body="Body")
    model = FakeModel([tool_reply(("email_send", {"draft_id": draft.draft_id})), text_reply("ok")])
    Agent(
        model=model,
        registry=registry,
        gate=PermissionGate(registry, ctx, confirm=deny_all, auto_approve_edits=True),
        ctx=ctx,
        system_prompt="s",
        max_turns=3,
    ).run("send it")
    assert google.sent == []


def test_calendar_list_and_range_parsing(
    registry: Registry, ctx: ToolContext, google: FakeGoogleClient
) -> None:
    google.events.append(
        CalendarEvent(
            id="ev1",
            title="Design Review",
            start="2026-12-05T14:00:00+00:00",
            end="2026-12-05T15:00:00+00:00",
            attendees=("alice@example.com",),
        )
    )
    t0, t1 = parse_calendar_range("today", now=datetime(2026, 12, 5, 10, 0, tzinfo=UTC))
    assert t0.startswith("2026-12-05T00:00:00") and t1.startswith("2026-12-05T23:59:59")

    ok = run(registry, ctx, "calendar_list", range="2026-12-05..2026-12-06")
    assert ok.ok and "Design Review" in ok.content

    bad = run(registry, ctx, "calendar_list", range="not-a-range")
    assert not bad.ok and "Unrecognized calendar range" in bad.content


def test_calendar_create_is_t2_with_full_preview_and_time_validation(
    registry: Registry, ctx: ToolContext, google: FakeGoogleClient
) -> None:
    confirm = ScriptedConfirm(["n", "y"])
    gate = PermissionGate(registry, ctx, confirm=confirm, auto_approve_edits=True)

    bad_times = ToolCall(
        id="1",
        name="calendar_create",
        input={
            "title": "Backwards",
            "start": "2026-12-06T12:00:00Z",
            "end": "2026-12-06T11:00:00Z",
        },
    )
    assert not gate.check(bad_times).allowed
    assert confirm.requests == []

    call = ToolCall(
        id="2",
        name="calendar_create",
        input={
            "title": "Sync",
            "start": "2026-12-06T10:00:00Z",
            "end": "2026-12-06T10:30:00Z",
            "attendees": ["bob@example.com"],
        },
    )
    assert not gate.check(call).allowed
    assert confirm.requests[0].allow_always is False
    assert "Sync" in confirm.requests[0].preview
    assert "bob@example.com" in confirm.requests[0].preview
    assert google.events == []

    assert gate.check(call).allowed
    res = registry.run(call, ctx)
    assert res.ok and len(google.events) == 1
    assert google.events[0].title == "Sync"
