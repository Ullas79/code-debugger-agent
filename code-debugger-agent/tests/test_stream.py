"""Integration tests for the streaming debug endpoint and cancel."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path
from typing import Iterator, List

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from tests.conftest import requires_agent_api  # noqa: F401

from main import get_settings


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def client(monkeypatch, tmp_path) -> Iterator[TestClient]:
    monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
    get_settings.cache_clear()

    from server import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def live_server(monkeypatch, tmp_path) -> Iterator[str]:
    """Spin up the FastAPI app on a real port via uvicorn, in a thread.

    The TestClient buffers streaming responses, so it can't be used to
    test cancel-while-streaming. This fixture gives us a real HTTP
    endpoint that supports incremental reads.
    """
    monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
    get_settings.cache_clear()

    from server import app

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)

    t = threading.Thread(target=server.run, daemon=True)
    t.start()

    # Wait for the server to accept connections.
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            r = httpx.get(f"{base_url}/healthz", timeout=0.5)
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.1)
    else:
        server.should_exit = True
        t.join(timeout=5)
        pytest.fail("uvicorn did not start in time")

    try:
        yield base_url
    finally:
        server.should_exit = True
        t.join(timeout=5)


def _parse_sse(text: str) -> List[dict]:
    """Parse a complete SSE stream body into a list of events.

    Each event is the JSON payload of a ``data:`` line. ``:`` lines
    (keepalives) are skipped.
    """
    out: List[dict] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data: "):
            payload = line.removeprefix("data: ")
            try:
                out.append(json.loads(payload))
            except json.JSONDecodeError:
                out.append({"raw": payload})
    return out


def _make_streaming_agent_v1(monkeypatch, workspace: Path, output_text: str = "fixed output"):
    """Patch server.create_debugging_agent to return an agent that
    produces a single final output via the fake LLM.
    """
    from tests._fake_llm import ScriptedToolCallingModel, _ai
    from main import load_tool_calling_agent  # noqa: F401
    AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()
    from main import _build_prompt
    from agent_tools import (
        CodeExecutorTool, FileReaderTool, FileWriterTool,
        PatchTool, RenameTool, PathSandbox,
    )

    def fake_create_agent(file_path=None):
        sandbox = PathSandbox(root=workspace)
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
    monkeypatch.setattr("server_stream.create_debugging_agent", fake_create_agent)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@requires_agent_api
class TestDebugStream:
    def test_streams_started_token_final_events(
        self, client: TestClient, monkeypatch, workspace: Path
    ):
        _make_streaming_agent_v1(monkeypatch, workspace, output_text="hello world")

        with client.stream("POST", "/debug/stream", json={"file_path": str(workspace / "x.py")}) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            body = "".join(r.iter_text())

        events = _parse_sse(body)
        names = [e["event"] for e in events]
        # Must include the lifecycle events in order.
        assert names[0] == "started"
        assert "final" in names
        assert names[-1] == "final"
        # The final event carries the agent's output.
        final = next(e for e in events if e["event"] == "final")
        assert final["corrected_code"] == "hello world"

    def test_started_event_carries_job_id(
        self, client: TestClient, monkeypatch, workspace: Path
    ):
        _make_streaming_agent_v1(monkeypatch, workspace)

        with client.stream(
            "POST",
            "/debug/stream",
            json={"file_path": str(workspace / "x.py")},
            headers={"X-Request-ID": "my-job-1"},
        ) as r:
            body = "".join(r.iter_text())

        events = _parse_sse(body)
        started = events[0]
        assert started["event"] == "started"
        assert started["job_id"] == "my-job-1"

    def test_emits_tool_call_and_tool_result_events(
        self, client: TestClient, monkeypatch, workspace: Path
    ):
        """An agent that calls a tool should emit tool_call + tool_result
        events, with the tool name and the tool's return value.
        """
        from tests._fake_llm import ScriptedToolCallingModel, _ai, make_tool_call
        from main import load_tool_calling_agent  # noqa: F401
        AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()
        from main import _build_prompt
        from agent_tools import (
            FileReaderTool, FileWriterTool, PatchTool, RenameTool,
            CodeExecutorTool, PathSandbox,
        )

        def fake_create_agent(file_path=None):
            sandbox = PathSandbox(root=workspace)
            # Write a known file so FileReader can read it back.
            (workspace / "exists.py").write_text("x = 1\n", encoding="utf-8")
            tools = [
                CodeExecutorTool(sandbox=sandbox),
                FileReaderTool(sandbox=sandbox),
                FileWriterTool(sandbox=sandbox),
                PatchTool(sandbox=sandbox),
                RenameTool(sandbox=sandbox),
            ]
            responses = [
                _ai("", tool_calls=[make_tool_call("FileReader", {"file_path": "exists.py"})]),
                _ai("done"),
            ]
            model = ScriptedToolCallingModel(responses=responses)
            agent = create_tool_calling_agent(model, tools, _build_prompt())
            return AgentExecutor(agent=agent, tools=tools, max_iterations=3, handle_parsing_errors=True)

        monkeypatch.setattr("server.create_debugging_agent", fake_create_agent)
        monkeypatch.setattr("server_stream.create_debugging_agent", fake_create_agent)

        with client.stream("POST", "/debug/stream", json={"file_path": str(workspace / "x.py")}) as r:
            body = "".join(r.iter_text())

        events = _parse_sse(body)
        names = [e["event"] for e in events]
        assert "tool_call" in names
        assert "tool_result" in names
        # The tool_call event names the tool.
        tc = next(e for e in events if e["event"] == "tool_call")
        assert tc["tool"] == "FileReader"
        # The tool_result includes the file content.
        tr = next(e for e in events if e["event"] == "tool_result")
        assert "x = 1" in tr["output"]

    def test_streams_error_when_agent_init_fails(
        self, client: TestClient, monkeypatch, workspace: Path
    ):
        def fake_create_agent(file_path=None):
            raise RuntimeError("simulated init failure")

        monkeypatch.setattr("server.create_debugging_agent", fake_create_agent)
        monkeypatch.setattr("server_stream.create_debugging_agent", fake_create_agent)

        with client.stream("POST", "/debug/stream", json={"file_path": str(workspace / "x.py")}) as r:
            body = "".join(r.iter_text())

        events = _parse_sse(body)
        # Should have started, then error.
        assert events[0]["event"] == "started"
        err = next(e for e in events if e["event"] == "error")
        assert err["code"] == "agent_init_failed"
        assert "simulated init failure" in err["message"]

    def test_requires_auth_when_token_set(
        self, monkeypatch, tmp_path, workspace
    ):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(workspace))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        monkeypatch.setenv("ASSISTANT_AUTH_TOKEN", "tok")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        get_settings.cache_clear()

        from server import app

        with TestClient(app) as c:
            r = c.post("/debug/stream", json={"file_path": str(workspace / "x.py")})
        assert r.status_code == 401


@requires_agent_api
class TestCancelEndpoint:
    def test_cancel_unknown_job_returns_404(self, client: TestClient):
        r = client.post("/debug/never-existed/cancel")
        assert r.status_code == 404
        body = r.json()["detail"]
        assert body["code"] == "job_not_found"

    def test_cancel_active_job(
        self, live_server: str, monkeypatch, workspace: Path
    ):
        """Start a stream that pauses inside the model, then cancel.

        The model uses an async ``_agenerate`` that awaits an
        ``asyncio.Event``. Because the await yields control to the
        event loop, the streaming response can keep flowing and the
        cancel endpoint can fire while the model is still waiting.
        """
        from tests._fake_llm import ScriptedToolCallingModel, _ai
        from main import load_tool_calling_agent  # noqa: F401
        AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()
        from main import _build_prompt
        from agent_tools import (
            CodeExecutorTool, FileReaderTool, FileWriterTool,
            PatchTool, RenameTool, PathSandbox,
        )

        # Shared asyncio primitives. ``_agenerate`` runs inside the
        # server's event loop (uvicorn), and the test drives a httpx
        # client from a background thread, so we use threading.Event
        # for cross-thread synchronisation.
        import threading
        started = threading.Event()
        proceed = threading.Event()

        class CancellableModel(ScriptedToolCallingModel):
            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                # Signal that the model has been entered.
                started.set()
                # Wait for the test to signal cancellation (or a hard
                # timeout in case cancel never fires).
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, proceed.wait, 10.0)
                # After cancel, fall through to the sync scripted reply
                # so the agent can finish cleanly.
                return await loop.run_in_executor(
                    None, super()._generate, messages, stop, run_manager
                )

        def fake_create_agent(file_path=None):
            sandbox = PathSandbox(root=workspace)
            tools = [
                CodeExecutorTool(sandbox=sandbox),
                FileReaderTool(sandbox=sandbox),
                FileWriterTool(sandbox=sandbox),
                PatchTool(sandbox=sandbox),
                RenameTool(sandbox=sandbox),
            ]
            model = CancellableModel(responses=[_ai("never reached")])
            agent = create_tool_calling_agent(model, tools, _build_prompt())
            return AgentExecutor(agent=agent, tools=tools, max_iterations=2, handle_parsing_errors=True)

        monkeypatch.setattr("server.create_debugging_agent", fake_create_agent)
        monkeypatch.setattr("server_stream.create_debugging_agent", fake_create_agent)

        import server_stream

        body_chunks: list[str] = []

        def reader_thread() -> None:
            with httpx.stream(
                "POST",
                f"{live_server}/debug/stream",
                json={"file_path": str(workspace / "x.py")},
                headers={"X-Request-ID": "to-cancel"},
                timeout=10.0,
            ) as r:
                assert r.status_code == 200
                for chunk in r.iter_text():
                    body_chunks.append(chunk)
                    if "cancelled" in chunk:
                        return

        t = threading.Thread(target=reader_thread, daemon=True)
        t.start()

        # Wait for the model to be running.
        assert started.wait(timeout=5), "model never started"

        # The job must be in the registry.
        assert "to-cancel" in server_stream._jobs, (
            f"job not registered; keys={list(server_stream._jobs)}"
        )

        # Cancel.
        cancel_r = httpx.post(f"{live_server}/debug/to-cancel/cancel")
        assert cancel_r.status_code == 200, (
            f"cancel got {cancel_r.status_code}: {cancel_r.text}"
        )
        assert cancel_r.json()["status"] == "cancelled"

        # Let the model finish.
        proceed.set()
        # Wait for the reader to finish.
        t.join(timeout=10)

        body = "".join(body_chunks)
        events = _parse_sse(body)
        names = [e["event"] for e in events]
        assert "cancelled" in names
        assert "final" not in names
