"""Gmail v1 and Google Calendar v3 client using stdlib HTTP and external OAuth credentials."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage as MimeEmail
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlencode

from agent.paths import is_within

GMAIL_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
CALENDAR_BASE = "https://www.googleapis.com/calendar/v3/calendars/primary"
DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
DEFAULT_TOKEN_PATH = Path.home() / ".config" / "agent" / "google_token.json"
TOKEN_PATH_ENV = "AGENT_GOOGLE_TOKEN_PATH"
ACCESS_TOKEN_ENV = "GOOGLE_ACCESS_TOKEN"


class GoogleAuthError(Exception):
    """Raised when Google OAuth credentials are missing, misplaced or expired."""


class GoogleApiError(Exception):
    """Raised when a Gmail or Google Calendar API request fails."""


@dataclass(frozen=True)
class EmailSummary:
    id: str
    sender: str
    subject: str
    date: str
    snippet: str


@dataclass(frozen=True)
class EmailDetail:
    id: str
    sender: str
    to: str
    subject: str
    date: str
    body: str


@dataclass(frozen=True)
class EmailDraft:
    draft_id: str
    to: str
    subject: str
    body: str


@dataclass(frozen=True)
class CalendarEvent:
    id: str
    title: str
    start: str
    end: str
    attendees: tuple[str, ...] = ()
    location: str = ""


class GoogleClient(Protocol):
    """Interface for Gmail and Google Calendar operations. Tests use FakeGoogleClient."""

    def search_messages(self, query: str, max_results: int = 10) -> list[EmailSummary]: ...
    def read_message(self, message_id: str) -> EmailDetail: ...
    def create_draft(self, *, to: str, subject: str, body: str) -> EmailDraft: ...
    def get_draft(self, draft_id: str) -> EmailDraft: ...
    def send_draft(self, draft_id: str) -> str: ...
    def list_events(self, *, time_min: str, time_max: str) -> list[CalendarEvent]: ...
    def create_event(
        self,
        *,
        title: str,
        start: str,
        end: str,
        attendees: list[str] | None = None,
    ) -> CalendarEvent: ...


def resolve_token_path(repo_root: Path, explicit: Path | None = None) -> Path:
    """Return the external OAuth token path, refusing any path inside the repository."""
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
    elif os.environ.get(TOKEN_PATH_ENV):
        candidate = Path(os.environ[TOKEN_PATH_ENV]).expanduser().resolve()
    else:
        candidate = DEFAULT_TOKEN_PATH.expanduser().resolve()
    if is_within(candidate, repo_root.resolve()):
        raise GoogleAuthError(
            f"OAuth token path {candidate} is inside the repository ({repo_root}); "
            "keep credentials outside the repo."
        )
    return candidate


def _is_expired(expiry_raw: str | None) -> bool:
    if not expiry_raw:
        return False
    try:
        cleaned = expiry_raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return datetime.now(UTC) >= dt - timedelta(seconds=60)
    except ValueError:
        return False


def _refresh_access_token(token_data: dict[str, Any]) -> tuple[str, str]:
    refresh_token = token_data.get("refresh_token") or os.environ.get("GOOGLE_REFRESH_TOKEN")
    client_id = token_data.get("client_id") or os.environ.get("GOOGLE_CLIENT_ID")
    client_secret = token_data.get("client_secret") or os.environ.get("GOOGLE_CLIENT_SECRET")
    if not (refresh_token and client_id and client_secret):
        raise GoogleAuthError(
            "Access token is missing or expired and refresh_token/client_id/client_secret "
            "are not available to refresh it."
        )
    token_uri = str(token_data.get("token_uri") or DEFAULT_TOKEN_URI)
    payload = urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        token_uri,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        raise GoogleAuthError(f"Failed to refresh Google OAuth token: {exc}") from exc
    access_token = body.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise GoogleAuthError("Google OAuth refresh response did not contain access_token.")
    expires_in = int(body.get("expires_in", 3600))
    expiry = (datetime.now(UTC) + timedelta(seconds=expires_in)).isoformat()
    return access_token, expiry


def load_google_access_token(repo_root: Path, token_path: Path | None = None) -> str:
    """Obtain a Google OAuth bearer token from env or an external OAuth JSON file."""
    env_token = os.environ.get(ACCESS_TOKEN_ENV, "").strip()
    if env_token:
        return env_token

    path = resolve_token_path(repo_root, token_path)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GoogleAuthError(f"Could not read Google token file {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise GoogleAuthError(f"Invalid Google token file {path}: expected JSON object.")
        token = data.get("token") or data.get("access_token")
        if isinstance(token, str) and token.strip() and not _is_expired(data.get("expiry")):
            return token.strip()
        new_token, new_expiry = _refresh_access_token(data)
        data["token"] = new_token
        data["expiry"] = new_expiry
        try:
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass
        return new_token

    if os.environ.get("GOOGLE_REFRESH_TOKEN"):
        new_token, _ = _refresh_access_token({})
        return new_token

    raise GoogleAuthError(
        f"Google credentials not configured. Set {ACCESS_TOKEN_ENV} or place an OAuth token "
        f"file outside the repo at {path} (or set {TOKEN_PATH_ENV})."
    )


def _header(headers: list[dict[str, Any]], name: str) -> str:
    target = name.lower()
    for item in headers:
        if str(item.get("name", "")).lower() == target:
            return str(item.get("value", ""))
    return ""


def _decode_b64url(data: str) -> str:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")


def _extract_body(payload: dict[str, Any]) -> str:
    mime_type = str(payload.get("mimeType", "")).lower()
    body_data = (payload.get("body") or {}).get("data")
    if isinstance(body_data, str) and body_data and mime_type in ("text/plain", ""):
        return _decode_b64url(body_data)
    for part in payload.get("parts") or []:
        if str(part.get("mimeType", "")).lower() == "text/plain":
            part_data = (part.get("body") or {}).get("data")
            if isinstance(part_data, str) and part_data:
                return _decode_b64url(part_data)
    for part in payload.get("parts") or []:
        nested = _extract_body(part)
        if nested:
            return nested
    if isinstance(body_data, str) and body_data:
        return _decode_b64url(body_data)
    return ""


def _encode_mime_email(to: str, subject: str, body: str) -> str:
    msg = MimeEmail()
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")


class GoogleApiClient:
    """Calls Gmail REST v1 and Google Calendar REST v3 using external OAuth credentials."""

    def __init__(self, repo_root: Path, token_path: Path | None = None) -> None:
        self._repo_root = repo_root.resolve()
        self._token_path = token_path

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        token = load_google_access_token(self._repo_root, self._token_path)
        if params:
            url = f"{url}?{urlencode(params, doseq=True)}"
        data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20.0) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise GoogleApiError(f"Google API HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise GoogleApiError(f"Google API request failed: {exc}") from exc

    def search_messages(self, query: str, max_results: int = 10) -> list[EmailSummary]:
        listed = self._request(
            "GET",
            f"{GMAIL_BASE}/messages",
            params={"q": query, "maxResults": max_results},
        )
        summaries: list[EmailSummary] = []
        for stub in listed.get("messages") or []:
            msg_id = str(stub["id"])
            meta = self._request(
                "GET",
                f"{GMAIL_BASE}/messages/{quote(msg_id, safe='')}",
                params={"format": "metadata", "metadataHeaders": ["From", "Subject", "Date"]},
            )
            headers = (meta.get("payload") or {}).get("headers") or []
            summaries.append(
                EmailSummary(
                    id=msg_id,
                    sender=_header(headers, "From"),
                    subject=_header(headers, "Subject") or "(no subject)",
                    date=_header(headers, "Date"),
                    snippet=str(meta.get("snippet", "")),
                )
            )
        return summaries

    def read_message(self, message_id: str) -> EmailDetail:
        raw = self._request(
            "GET",
            f"{GMAIL_BASE}/messages/{quote(message_id, safe='')}",
            params={"format": "full"},
        )
        payload = raw.get("payload") or {}
        headers = payload.get("headers") or []
        return EmailDetail(
            id=str(raw.get("id", message_id)),
            sender=_header(headers, "From"),
            to=_header(headers, "To"),
            subject=_header(headers, "Subject") or "(no subject)",
            date=_header(headers, "Date"),
            body=_extract_body(payload) or str(raw.get("snippet", "")),
        )

    def create_draft(self, *, to: str, subject: str, body: str) -> EmailDraft:
        created = self._request(
            "POST",
            f"{GMAIL_BASE}/drafts",
            json_body={"message": {"raw": _encode_mime_email(to, subject, body)}},
        )
        return EmailDraft(draft_id=str(created["id"]), to=to, subject=subject, body=body)

    def get_draft(self, draft_id: str) -> EmailDraft:
        raw = self._request(
            "GET",
            f"{GMAIL_BASE}/drafts/{quote(draft_id, safe='')}",
            params={"format": "full"},
        )
        message = raw.get("message") or {}
        payload = message.get("payload") or {}
        headers = payload.get("headers") or []
        return EmailDraft(
            draft_id=str(raw.get("id", draft_id)),
            to=_header(headers, "To"),
            subject=_header(headers, "Subject") or "(no subject)",
            body=_extract_body(payload) or str(message.get("snippet", "")),
        )

    def send_draft(self, draft_id: str) -> str:
        sent = self._request("POST", f"{GMAIL_BASE}/drafts/send", json_body={"id": draft_id})
        return str(sent.get("id", draft_id))

    def list_events(self, *, time_min: str, time_max: str) -> list[CalendarEvent]:
        data = self._request(
            "GET",
            f"{CALENDAR_BASE}/events",
            params={
                "timeMin": time_min,
                "timeMax": time_max,
                "singleEvents": "true",
                "orderBy": "startTime",
            },
        )
        events: list[CalendarEvent] = []
        for item in data.get("items") or []:
            start_obj = item.get("start") or {}
            end_obj = item.get("end") or {}
            attendees = tuple(
                str(a["email"]) for a in item.get("attendees") or [] if a.get("email")
            )
            events.append(
                CalendarEvent(
                    id=str(item.get("id", "")),
                    title=str(item.get("summary") or "(untitled)"),
                    start=str(start_obj.get("dateTime") or start_obj.get("date") or ""),
                    end=str(end_obj.get("dateTime") or end_obj.get("date") or ""),
                    attendees=attendees,
                    location=str(item.get("location") or ""),
                )
            )
        return events

    def create_event(
        self,
        *,
        title: str,
        start: str,
        end: str,
        attendees: list[str] | None = None,
    ) -> CalendarEvent:
        body: dict[str, Any] = {
            "summary": title,
            "start": {"dateTime": start},
            "end": {"dateTime": end},
        }
        if attendees:
            body["attendees"] = [{"email": addr} for addr in attendees]
        created = self._request("POST", f"{CALENDAR_BASE}/events", json_body=body)
        return CalendarEvent(
            id=str(created.get("id", "")),
            title=str(created.get("summary", title)),
            start=start,
            end=end,
            attendees=tuple(attendees or ()),
        )
