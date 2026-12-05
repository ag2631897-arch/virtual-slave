"""Unit tests for Google OAuth token loading and path safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.google_api import (
    ACCESS_TOKEN_ENV,
    TOKEN_PATH_ENV,
    GoogleAuthError,
    load_google_access_token,
    resolve_token_path,
)


def test_resolve_token_path_rejects_file_inside_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    inside = repo / "google_token.json"
    with pytest.raises(GoogleAuthError, match="outside the repo"):
        resolve_token_path(repo, inside)


def test_load_token_from_external_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ACCESS_TOKEN_ENV, raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    external = tmp_path / "outside_creds" / "google_token.json"
    external.parent.mkdir()
    external.write_text(
        json.dumps({"token": "ya29.test-token-value", "expiry": "2099-01-01T00:00:00Z"}),
        encoding="utf-8",
    )
    monkeypatch.setenv(TOKEN_PATH_ENV, str(external))
    assert load_google_access_token(repo) == "ya29.test-token-value"


def test_load_token_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ACCESS_TOKEN_ENV, "ya29.env-token")
    assert load_google_access_token(tmp_path) == "ya29.env-token"


def test_missing_credentials_raises_actionable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ACCESS_TOKEN_ENV, raising=False)
    monkeypatch.delenv("GOOGLE_REFRESH_TOKEN", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    missing = tmp_path / "missing_token.json"
    monkeypatch.setenv(TOKEN_PATH_ENV, str(missing))
    with pytest.raises(GoogleAuthError, match="not configured"):
        load_google_access_token(repo)
