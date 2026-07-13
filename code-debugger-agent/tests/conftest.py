"""Shared pytest fixtures.

We do not depend on the live server here — the smoke tests in
``test_server.py`` use ``fastapi.testclient.TestClient`` for an
in-process run. The fixtures just create temp workspace directories
and clear the LRU caches between tests so singleton state from
``main.py`` doesn't leak.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest


def _agent_api_available() -> bool:
    """True iff the tool-calling agent API is importable in this env.

    Tests that drive the agent (and would otherwise raise a hard
    ``ImportError`` on langchain 1.x without ``langchain-classic``) use
    this to skip with a clear message instead of failing the run.
    """
    try:
        from main import load_tool_calling_agent
        load_tool_calling_agent()
        return True
    except RuntimeError:
        return False


# Apply to every agent-driving test module via an autouse marker.
requires_agent_api = pytest.mark.skipif(
    not _agent_api_available(),
    reason=(
        "langchain tool-calling agent API is not available in this env. "
        "Install 'langchain-classic' (langchain>=1) or pin 'langchain<1'."
    ),
)


@pytest.fixture()
def workspace(tmp_path: Path) -> Iterator[Path]:
    """A fresh temp directory to use as the agent workspace root."""
    yield tmp_path


@pytest.fixture()
def sandbox(workspace: Path):
    """A PathSandbox rooted at the temp workspace."""
    from agent_tools import PathSandbox

    return PathSandbox(root=workspace)


@pytest.fixture(autouse=True)
def _clear_singletons() -> Iterator[None]:
    """Reset module-level LRU caches between tests.

    ``main.get_settings`` and ``main.get_llm`` are ``@lru_cache``'d, so
    env-var changes in a test would otherwise be ignored on the next
    call. ``cache_clear()`` is the supported escape hatch.
    """
    yield
    try:
        from main import get_llm, get_settings

        get_settings.cache_clear()
        get_llm.cache_clear()
    except ImportError:
        # ``main`` may not import cleanly in CI without optional deps;
        # that's fine — these tests don't need it.
        pass


@pytest.fixture()
def sample_script(workspace: Path) -> Path:
    """A tiny, known-good Python file the executor can run."""
    p = workspace / "hello.py"
    p.write_text("print('hello, world')\n", encoding="utf-8")
    return p
