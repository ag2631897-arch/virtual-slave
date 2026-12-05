"""Shared fixtures. Everything lives under tmp_path; the real .agent/ is never touched."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.config import AgentConfig, load_config
from agent.context import ToolContext
from agent.memory import MemoryStore
from agent.registry import Registry
from agent.tools import load_builtin_tools
from tests.fakes import FakeBrowser, FakeComputer, FakeGoogleClient, FakeHttp


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def config(workdir: Path) -> AgentConfig:
    return load_config(cwd=workdir)


@pytest.fixture
def http() -> FakeHttp:
    return FakeHttp()


@pytest.fixture
def google() -> FakeGoogleClient:
    return FakeGoogleClient()


@pytest.fixture
def browser() -> FakeBrowser:
    return FakeBrowser()


@pytest.fixture
def computer() -> FakeComputer:
    return FakeComputer()


@pytest.fixture
def ctx(
    workdir: Path,
    config: AgentConfig,
    http: FakeHttp,
    google: FakeGoogleClient,
    browser: FakeBrowser,
    computer: FakeComputer,
) -> ToolContext:
    return ToolContext(
        config=config,
        cwd=workdir,
        http=http,
        memory=MemoryStore(config.memory_dir),
        google=google,
        browser=browser,
        computer=computer,
    )


@pytest.fixture
def registry() -> Registry:
    return load_builtin_tools()
