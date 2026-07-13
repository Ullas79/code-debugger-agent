"""In-process smoke + integration tests for ``server.py``.

Uses ``fastapi.testclient.TestClient`` so we don't need a live uvicorn
process. These tests are fast and safe to run in CI — and they
deliberately drive the agent through a fake LLM for the /debug
integration tests.
"""

from __future__ import annotations

import os
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from tests.conftest import requires_agent_api  # noqa: F401

from main import get_settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def client(monkeypatch, tmp_path) -> Iterator[TestClient]:
    """A test client with auth off and a temp workspace."""
    monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
    get_settings.cache_clear()

    from server import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def authed_client(monkeypatch, tmp_path) -> Iterator[TestClient]:
    """A test client with a fixed auth token."""
    monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("ASSISTANT_AUTH_TOKEN", "s3cret")
    monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
    get_settings.cache_clear()

    from server import app

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Health probes
# ---------------------------------------------------------------------------
@requires_agent_api
class TestHealthz:
    def test_healthz_returns_200_and_payload(self, client: TestClient):
        r = client.get("/healthz")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "model" in body
        assert "workspace" in body


@requires_agent_api
class TestReadyz:
    def test_readyz_returns_200_and_skips_probe(self, client: TestClient):
        # AGENT_DISABLE_LLM_PROBE=1 in the fixture.
        r = client.get("/readyz")
        assert r.status_code == 200
        body = r.json()
        assert body["lms_reachable"] is True
        assert "model" in body
        assert body["status"] == "ok"

    def test_readyz_returns_degraded_on_probe_failure(self, monkeypatch, tmp_path):
        # Force the probe path: unset the disable flag, then mock the
        # ChatOpenAI.invoke to raise.
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        monkeypatch.delenv("AGENT_DISABLE_LLM_PROBE", raising=False)
        get_settings.cache_clear()

        from server import app
        from langchain_openai import ChatOpenAI

        original_invoke = ChatOpenAI.invoke

        def broken_invoke(self, *args, **kwargs):
            raise RuntimeError("simulated network failure")

        monkeypatch.setattr(ChatOpenAI, "invoke", broken_invoke)
        with TestClient(app) as c:
            r = c.get("/readyz")
        # Restore for other tests.
        ChatOpenAI.invoke = original_invoke
        assert r.status_code == 200
        body = r.json()
        assert body["lms_reachable"] is False
        assert "simulated" in body.get("detail", "").lower()


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
@requires_agent_api
class TestAuth:
    def test_root_open_when_no_token(self, client: TestClient):
        r = client.get("/")
        assert r.status_code == 200

    def test_root_401_when_token_set_no_header(self, authed_client: TestClient):
        r = authed_client.get("/")
        assert r.status_code == 401
        body = r.json()["detail"]
        assert body["code"] == "unauthorized"

    def test_root_401_when_token_wrong(self, authed_client: TestClient):
        r = authed_client.get("/", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401

    def test_root_200_with_right_token(self, authed_client: TestClient):
        r = authed_client.get("/", headers={"Authorization": "Bearer s3cret"})
        assert r.status_code == 200

    def test_healthz_does_not_require_auth(self, authed_client: TestClient):
        # Health probes must stay open even when auth is enforced.
        r = authed_client.get("/healthz")
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# /debug — error paths
# ---------------------------------------------------------------------------
@requires_agent_api
class TestDebugErrors:
    def test_401_when_token_missing(self, authed_client: TestClient, workspace):
        r = authed_client.post("/debug", json={"file_path": str(workspace / "x.py")})
        assert r.status_code == 401

    def test_422_on_invalid_body(self, client: TestClient):
        r = client.post("/debug", json={})  # missing file_path
        assert r.status_code == 422

    def test_500_on_missing_api_key(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        get_settings.cache_clear()

        from server import app

        with TestClient(app) as c:
            r = c.post("/debug", json={"file_path": str(tmp_path / "x.py")})
        assert r.status_code == 500
        body = r.json()["detail"]
        assert body["code"] == "agent_init_failed"
        assert "request_id" in body


# ---------------------------------------------------------------------------
# /debug — idempotency
# ---------------------------------------------------------------------------
@requires_agent_api
class TestDebugIdempotency:
    def test_same_request_id_returns_same_response(self, client: TestClient, monkeypatch, workspace):
        """Drive /debug twice with the same X-Request-ID; the second
        call must return the cached body even if the agent would
        otherwise produce something different.
        """
        from tests._fake_llm import ScriptedToolCallingModel, _ai
        from main import load_tool_calling_agent  # noqa: F401
        AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()
        from main import _build_prompt, build_tool_list
        from agent_tools import CodeExecutorTool, FileReaderTool, FileWriterTool, PatchTool, RenameTool, PathSandbox

        def fake_create_agent_v1(file_path=None):
            sandbox = PathSandbox(root=workspace)
            tools = [
                CodeExecutorTool(sandbox=sandbox),
                FileReaderTool(sandbox=sandbox),
                FileWriterTool(sandbox=sandbox),
                PatchTool(sandbox=sandbox),
                RenameTool(sandbox=sandbox),
            ]
            model = ScriptedToolCallingModel(responses=[_ai("fixed agent output")])
            agent = create_tool_calling_agent(model, tools, _build_prompt())
            return AgentExecutor(agent=agent, tools=tools, max_iterations=2, handle_parsing_errors=True)

        monkeypatch.setattr("server.create_debugging_agent", fake_create_agent_v1)

        r1 = client.post(
            "/debug",
            json={"file_path": str(workspace / "x.py")},
            headers={"X-Request-ID": "stable-id-1"},
        )
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["corrected_code"] == "fixed agent output"
        assert body1["request_id"] == "stable-id-1"

        # Now change the agent to return something different — if the
        # cache works, the second call still returns the original.
        def fake_create_agent_v2(file_path=None):
            sandbox = PathSandbox(root=workspace)
            tools = [
                CodeExecutorTool(sandbox=sandbox),
                FileReaderTool(sandbox=sandbox),
                FileWriterTool(sandbox=sandbox),
                PatchTool(sandbox=sandbox),
                RenameTool(sandbox=sandbox),
            ]
            model = ScriptedToolCallingModel(responses=[_ai("DIFFERENT output")])
            agent = create_tool_calling_agent(model, tools, _build_prompt())
            return AgentExecutor(agent=agent, tools=tools, max_iterations=2, handle_parsing_errors=True)

        monkeypatch.setattr("server.create_debugging_agent", fake_create_agent_v2)

        r2 = client.post(
            "/debug",
            json={"file_path": str(workspace / "x.py")},
            headers={"X-Request-ID": "stable-id-1"},
        )
        assert r2.status_code == 200
        body2 = r2.json()
        # The cache hit must return the original, NOT the new output.
        assert body2["corrected_code"] == "fixed agent output"
        assert body2["request_id"] == "stable-id-1"


# ---------------------------------------------------------------------------
# /debug — sandbox violation → 403
# ---------------------------------------------------------------------------
@requires_agent_api
class TestDebugSandboxMapping:
    def test_server_escaping_sandbox_returns_403(self, client: TestClient, monkeypatch, workspace):
        """If the agent itself raises SandboxViolation (not a tool),
        the server must map it to 403 — not 500.
        """
        from agent_tools import SandboxViolation

        class ExplodingExecutor:
            def invoke(self, *args, **kwargs):
                raise SandboxViolation("escaped the agent")

        def fake_create_agent(file_path=None):
            return ExplodingExecutor()

        monkeypatch.setattr("server.create_debugging_agent", fake_create_agent)

        r = client.post("/debug", json={"file_path": str(workspace / "x.py")})
        assert r.status_code == 403
        body = r.json()["detail"]
        assert body["code"] == "sandbox_violation"
        assert "request_id" in body


# ---------------------------------------------------------------------------
# Idempotency cache — eviction
# ---------------------------------------------------------------------------
@requires_agent_api
class TestIdempotencyCache:
    def test_evicts_oldest(self):
        from server import _IdempotencyCache

        c = _IdempotencyCache()
        c.MAX_ENTRIES = 3
        c.put("a", {"v": 1})
        c.put("b", {"v": 2})
        c.put("c", {"v": 3})
        c.put("d", {"v": 4})  # should evict "a"
        assert c.get("a") is None
        assert c.get("b") == {"v": 2}
        assert c.get("d") == {"v": 4}

    def test_returns_none_for_missing(self):
        from server import _IdempotencyCache

        c = _IdempotencyCache()
        assert c.get("never-set") is None

    def test_clear(self):
        from server import _IdempotencyCache

        c = _IdempotencyCache()
        c.put("k", {"v": 1})
        c.clear()
        assert c.get("k") is None
