"""Tests for the /debug/session multi-file endpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from tests.conftest import requires_agent_api  # noqa: F401

from main import get_settings


@pytest.fixture()
def client(monkeypatch, tmp_path) -> Iterator[TestClient]:
    monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
    get_settings.cache_clear()

    from server import app

    with TestClient(app) as c:
        yield c


def _patch_simple_agent(monkeypatch, output_text: str = "fixed"):
    """Patch create_debugging_agent to return an agent with a fake LLM."""
    from tests._fake_llm import ScriptedToolCallingModel, _ai
    from main import load_tool_calling_agent  # noqa: F401
    AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()
    from main import _build_prompt
    from agent_tools import (
        CodeExecutorTool, FileReaderTool, FileWriterTool,
        PatchTool, RenameTool, PathSandbox,
        set_default_sandbox,
    )

    def fake_create_agent(file_path=None):
        # We need the workspace from settings, not tmp_path directly,
        # because the endpoint resolves through the sandbox.
        from main import get_settings as _gs
        sandbox = PathSandbox(root=_gs().workspace_root)
        set_default_sandbox(sandbox)
        tools = [
            CodeExecutorTool(sandbox=sandbox),
            FileReaderTool(sandbox=sandbox),
            FileWriterTool(sandbox=sandbox),
            PatchTool(sandbox=sandbox),
            RenameTool(sandbox=sandbox),
        ]
        model = ScriptedToolCallingModel(responses=[_ai(output_text)])
        agent = create_tool_calling_agent(model, tools, _build_prompt())
        return AgentExecutor(agent=agent, tools=tools, max_iterations=2, handle_parsing_errors=True)

    monkeypatch.setattr("server.create_debugging_agent", fake_create_agent)


@requires_agent_api
class TestSessionEndpoint:
    def test_session_runs_against_single_file(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        _patch_simple_agent(monkeypatch, "fixed entry point")
        (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")

        r = client.post(
            "/debug/session",
            json={"file_paths": ["main.py"]},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["corrected_code"] == "fixed entry point"
        assert body["request_id"]
        assert body["project_context_lines"] >= 1

    def test_session_includes_project_context(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        _patch_simple_agent(monkeypatch, "fixed")
        # Create a project with multiple files so the context is non-trivial.
        (tmp_path / "main.py").write_text("from helpers import greet\n", encoding="utf-8")
        (tmp_path / "helpers.py").write_text(
            "def greet(name):\n    return f'hi {name}'\n",
            encoding="utf-8",
        )

        r = client.post(
            "/debug/session",
            json={"file_paths": ["main.py", "helpers.py"]},
        )
        assert r.status_code == 200
        body = r.json()
        # The project context should mention both files.
        assert body["project_context_lines"] > 1

    def test_session_uses_explicit_entry_point(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        _patch_simple_agent(monkeypatch, "fixed")
        (tmp_path / "main.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "other.py").write_text("y = 2\n", encoding="utf-8")

        r = client.post(
            "/debug/session",
            json={
                "file_paths": ["other.py", "main.py"],
                "entry_point": "main.py",
            },
        )
        assert r.status_code == 200

    def test_session_rejects_escape_attempt(
        self, client: TestClient, tmp_path
    ):
        r = client.post(
            "/debug/session",
            json={"file_paths": ["../escape.py"]},
        )
        assert r.status_code == 403
        assert r.json()["detail"]["code"] == "sandbox_violation"

    def test_session_rejects_missing_entry_point(
        self, client: TestClient, tmp_path
    ):
        r = client.post(
            "/debug/session",
            json={"file_paths": ["nope.py"]},
        )
        assert r.status_code == 404
        assert r.json()["detail"]["code"] == "file_not_found"

    def test_session_rejects_empty_file_list(
        self, client: TestClient
    ):
        r = client.post(
            "/debug/session",
            json={"file_paths": []},
        )
        # Pydantic validation: min_length=1.
        assert r.status_code == 422

    def test_session_requires_auth(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        monkeypatch.setenv("ASSISTANT_AUTH_TOKEN", "tok")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        get_settings.cache_clear()

        from server import app

        with TestClient(app) as c:
            r = c.post(
                "/debug/session",
                json={"file_paths": ["x.py"]},
            )
        assert r.status_code == 401

    def test_session_surfaces_agent_runtime_error(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        from tests._fake_llm import ScriptedToolCallingModel, _ai
        from main import load_tool_calling_agent  # noqa: F401
        AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()
        from main import _build_prompt
        from agent_tools import (
            CodeExecutorTool, FileReaderTool, FileWriterTool,
            PatchTool, RenameTool, PathSandbox, set_default_sandbox,
        )

        def broken_agent(file_path=None):
            from main import get_settings as _gs
            sandbox = PathSandbox(root=_gs().workspace_root)
            set_default_sandbox(sandbox)
            tools = [
                CodeExecutorTool(sandbox=sandbox),
                FileReaderTool(sandbox=sandbox),
                FileWriterTool(sandbox=sandbox),
                PatchTool(sandbox=sandbox),
                RenameTool(sandbox=sandbox),
            ]

            class BrokenModel(ScriptedToolCallingModel):
                def _generate(self, *args, **kwargs):
                    raise RuntimeError("simulated provider error")

            model = BrokenModel(responses=[_ai("never")])
            agent = create_tool_calling_agent(model, tools, _build_prompt())
            return AgentExecutor(agent=agent, tools=tools, max_iterations=1, handle_parsing_errors=True)

        monkeypatch.setattr("server.create_debugging_agent", broken_agent)
        (tmp_path / "x.py").write_text("x = 1\n", encoding="utf-8")

        r = client.post(
            "/debug/session",
            json={"file_paths": ["x.py"]},
        )
        assert r.status_code == 500
        assert r.json()["detail"]["code"] == "agent_runtime_error"
