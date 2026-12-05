"""Phase 0 smoke tests."""

from __future__ import annotations

import anthropic
import pytest

from agent import __version__
from agent.cli import main


def test_anthropic_sdk_importable() -> None:
    assert hasattr(anthropic, "Anthropic")


def test_cli_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--version"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out.strip() == f"agent {__version__}"
