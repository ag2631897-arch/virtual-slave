"""Offline test doubles: a scripted model, an HTTP client and a confirmation prompt."""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Iterable
from typing import Any

from agent.model import ModelReply
from agent.net import HttpResponse

_ids = itertools.count(1)
Scripted = ModelReply | Exception | Callable[[list[dict[str, Any]]], ModelReply]


def text_reply(text: str) -> ModelReply:
    return ModelReply(content=[{"type": "text", "text": text}], stop_reason="end_turn")


def tool_reply(*calls: tuple[str, dict[str, Any]], text: str = "") -> ModelReply:
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    for name, args in calls:
        call_id = f"toolu_{next(_ids)}"
        blocks.append({"type": "tool_use", "id": call_id, "name": name, "input": args})
    return ModelReply(content=blocks, stop_reason="tool_use")


class FakeModel:
    """Returns scripted replies in order and records every request it receives."""

    def __init__(self, replies: Iterable[Scripted]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]):
        self.calls.append(
            {"system": system, "tools": copy.deepcopy(tools), "messages": copy.deepcopy(messages)}
        )
        if not self._replies:
            raise AssertionError("FakeModel ran out of scripted replies")
        nxt = self._replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        if callable(nxt):
            return nxt(messages)
        return nxt

    def stream(self, *, system, tools, messages, on_text):  # type: ignore[no-untyped-def]
        reply = self.create(system=system, tools=tools, messages=messages)
        if reply.text:
            on_text(reply.text)
        return reply

    @property
    def remaining(self) -> int:
        return len(self._replies)


def tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """All tool_result blocks in a message list."""
    found = []
    for message in messages:
        if message["role"] == "user" and isinstance(message["content"], list):
            found.extend(b for b in message["content"] if b.get("type") == "tool_result")
    return found


def html_response(url: str, html: str, status: int = 200) -> HttpResponse:
    return HttpResponse(status=status, url=url, content_type="text/html", text=html)


class FakeHttp:
    """Maps URL prefixes to canned responses; records every request."""

    def __init__(self, responses: dict[str, HttpResponse | Exception] | None = None) -> None:
        self.responses = responses or {}
        self.requests: list[tuple[str, dict[str, str] | None]] = []

    def get(self, url, *, params=None, timeout=20.0, max_bytes=2_000_000):  # type: ignore[no-untyped-def]
        self.requests.append((url, params))
        for prefix, response in self.responses.items():
            if url.startswith(prefix):
                if isinstance(response, Exception):
                    raise response
                return response
        raise ConnectionError(f"FakeHttp has no response for {url}")


class ScriptedConfirm:
    """Answers confirmation prompts from a list; anything left over answers 'n'."""

    def __init__(self, answers: Iterable[str] = ()) -> None:
        self.answers = list(answers)
        self.requests: list[Any] = []

    def __call__(self, request: Any) -> str:
        self.requests.append(request)
        return self.answers.pop(0) if self.answers else "n"


class FakeGoogleClient:
    """In-memory Gmail and Google Calendar client for offline tests."""

    def __init__(self) -> None:
        from agent.google_api import CalendarEvent, EmailDetail, EmailDraft

        self.messages: dict[str, EmailDetail] = {}
        self.drafts: dict[str, EmailDraft] = {}
        self.sent: list[EmailDraft] = []
        self.events: list[CalendarEvent] = []
        self._draft_seq = 1
        self._event_seq = 1

    def search_messages(self, query: str, max_results: int = 10):
        from agent.google_api import EmailSummary

        needle = query.lower()
        found = []
        for msg in self.messages.values():
            hay = f"{msg.sender} {msg.subject} {msg.body}".lower()
            if needle in hay:
                found.append(
                    EmailSummary(
                        id=msg.id,
                        sender=msg.sender,
                        subject=msg.subject,
                        date=msg.date,
                        snippet=msg.body[:80],
                    )
                )
        return found[:max_results]

    def read_message(self, message_id: str):
        from agent.google_api import GoogleApiError

        if message_id not in self.messages:
            raise GoogleApiError(f"Message {message_id!r} not found.")
        return self.messages[message_id]

    def create_draft(self, *, to: str, subject: str, body: str):
        from agent.google_api import EmailDraft

        draft_id = f"draft_{self._draft_seq}"
        self._draft_seq += 1
        draft = EmailDraft(draft_id=draft_id, to=to, subject=subject, body=body)
        self.drafts[draft_id] = draft
        return draft

    def get_draft(self, draft_id: str):
        from agent.google_api import GoogleApiError

        if draft_id not in self.drafts:
            raise GoogleApiError(f"Draft {draft_id!r} not found.")
        return self.drafts[draft_id]

    def send_draft(self, draft_id: str) -> str:
        draft = self.get_draft(draft_id)
        self.sent.append(draft)
        del self.drafts[draft_id]
        return f"sent_{draft_id}"

    def list_events(self, *, time_min: str, time_max: str):
        return [ev for ev in self.events if ev.end >= time_min and ev.start <= time_max]

    def create_event(
        self,
        *,
        title: str,
        start: str,
        end: str,
        attendees: list[str] | None = None,
    ):
        from agent.google_api import CalendarEvent

        ev = CalendarEvent(
            id=f"ev_{self._event_seq}",
            title=title,
            start=start,
            end=end,
            attendees=tuple(attendees or ()),
        )
        self._event_seq += 1
        self.events.append(ev)
        return ev


class FakeBrowser:
    """In-memory browser backend for offline tests."""

    def __init__(self, pages: dict[str, tuple[str, str]] | None = None) -> None:
        self.pages = pages or {"https://example.com": ("Example", "Hello example page.")}
        self.url = "(no page open)"
        self.title = ""
        self.text = ""
        self.actions: list[tuple[str, Any]] = []
        self.closed = False

    def current_url(self) -> str:
        return self.url

    def _snap(self):
        from agent.browser_sandbox import PageElement, PageSnapshot

        return PageSnapshot(
            url=self.url,
            title=self.title,
            text=self.text,
            elements=(PageElement("button", "#go", "Go"),),
        )

    def open(self, url: str, wait_ms: int = 500):
        self.actions.append(("open", url))
        self.url = url
        self.title, self.text = self.pages.get(url, ("Untitled", f"Loaded {url}"))
        self.closed = False
        return self._snap()

    def read(self, selector: str | None = None):
        from agent.browser_sandbox import BrowserSandboxError

        if self.url == "(no page open)":
            raise BrowserSandboxError("No browser page is open.")
        self.actions.append(("read", selector))
        return self._snap()

    def screenshot(self, path, full_page: bool = False) -> tuple[int, int]:
        from agent.browser_sandbox import BrowserSandboxError

        if self.url == "(no page open)":
            raise BrowserSandboxError("No browser page is open.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x89PNG\r\n\x1a\nFAKE")
        self.actions.append(("screenshot", str(path)))
        return (1280, 720)

    def click(self, selector: str):
        self.actions.append(("click", selector))
        self.text += f"\nClicked {selector}"
        return self._snap()

    def type_text(self, selector: str, text: str, submit: bool = False):
        self.actions.append(("type", (selector, text, submit)))
        self.text += f"\nTyped {text} into {selector}"
        return self._snap()

    def close(self) -> None:
        self.actions.append(("close", None))
        self.url = "(no page open)"
        self.closed = True


class FakeComputer:
    """In-memory Docker computer sandbox for offline tests."""

    def __init__(self) -> None:
        self.running = False
        self.actions: list[tuple[str, Any]] = []

    def is_running(self) -> bool:
        return self.running

    def start(self) -> str:
        self.running = True
        self.actions.append(("start", None))
        return "Started fake sandbox container."

    def _require(self) -> None:
        from agent.computer_sandbox import ComputerSandboxError

        if not self.running:
            raise ComputerSandboxError("Computer sandbox is not running. Call sandbox_start first.")

    def exec_command(self, command: str, timeout: int = 60):
        from agent.computer_sandbox import SandboxCommandResult

        self._require()
        self.actions.append(("exec", command))
        return SandboxCommandResult(0, f"ran: {command}\n", "")

    def screenshot(self, path) -> tuple[int, int]:
        self._require()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_DESKTOP")
        self.actions.append(("screenshot", str(path)))
        return (1280, 720)

    def click(self, x: int, y: int, *, button: int = 1, double: bool = False) -> str:
        self._require()
        self.actions.append(("click", (x, y, button, double)))
        return f"Clicked ({x}, {y})"

    def type_text(self, text: str, *, press_enter: bool = False) -> str:
        self._require()
        self.actions.append(("type", (text, press_enter)))
        return f"Typed {text}"

    def press_key(self, keys: str) -> str:
        self._require()
        self.actions.append(("key", keys))
        return f"Pressed {keys}"

    def stop(self) -> None:
        self.running = False
        self.actions.append(("stop", None))
