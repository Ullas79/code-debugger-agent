"""Tests for the /explain endpoint and its LRU cache integration."""

from __future__ import annotations

from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from agent_cache import get_default_cache, reset_default_cache
from main import get_settings


@pytest.fixture()
def client(monkeypatch, tmp_path) -> Iterator[TestClient]:
    monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
    get_settings.cache_clear()
    reset_default_cache()

    from server import app

    with TestClient(app) as c:
        yield c


class TestExplainEndpoint:
    def test_explain_returns_explanation_from_fake_llm(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        """A simple explain call: file exists, LLM returns text, we
        return it with ``cached=False``.
        """
        from tests._fake_llm import ScriptedToolCallingModel, _ai

        (tmp_path / "hello.py").write_text("print('hi')\n", encoding="utf-8")

        # Patch the LLM to return a known string.
        from langchain_core.outputs import ChatGeneration, ChatResult

        class FakeLLM:
            def invoke(self, prompt):
                return _ai("This file prints hi to stdout.")

        monkeypatch.setattr("server.get_llm", lambda: FakeLLM())

        r = client.post("/explain", json={"file_path": "hello.py"})
        assert r.status_code == 200
        body = r.json()
        assert body["explanation"] == "This file prints hi to stdout."
        assert body["cached"] is False

    def test_explain_caches_response(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        """A second call with the same file should be a cache hit."""
        from tests._fake_llm import _ai

        (tmp_path / "hello.py").write_text("print('hi')\n", encoding="utf-8")

        call_count = {"n": 0}

        class CountingLLM:
            def invoke(self, prompt):
                call_count["n"] += 1
                return _ai(f"call #{call_count['n']}")

        monkeypatch.setattr("server.get_llm", lambda: CountingLLM())

        r1 = client.post("/explain", json={"file_path": "hello.py"})
        assert r1.status_code == 200
        assert r1.json()["cached"] is False

        r2 = client.post("/explain", json={"file_path": "hello.py"})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        # Same explanation as the first call.
        assert r2.json()["explanation"] == r1.json()["explanation"]
        # LLM was only called once.
        assert call_count["n"] == 1

    def test_explain_cache_invalidates_on_file_change(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        """Editing the file should produce a new cache key, so the
        second call is a miss.
        """
        from tests._fake_llm import _ai

        path = tmp_path / "hello.py"
        path.write_text("print('hi')\n", encoding="utf-8")

        monkeypatch.setattr("server.get_llm", lambda: _FixedLLM("first"))

        r1 = client.post("/explain", json={"file_path": "hello.py"})
        assert r1.json()["cached"] is False

        # Change the file.
        path.write_text("print('bye')\n", encoding="utf-8")
        monkeypatch.setattr("server.get_llm", lambda: _FixedLLM("second"))

        r2 = client.post("/explain", json={"file_path": "hello.py"})
        assert r2.json()["cached"] is False
        assert r2.json()["explanation"] == "second"

    def test_explain_cache_invalidates_on_prompt_version(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        """Bumping the prompt version produces a new cache key."""
        from tests._fake_llm import _ai

        (tmp_path / "hello.py").write_text("print('hi')\n", encoding="utf-8")
        monkeypatch.setattr("server.get_llm", lambda: _FixedLLM("v1"))

        r1 = client.post("/explain", json={"file_path": "hello.py", "prompt_version": "v1"})
        assert r1.json()["cached"] is False

        monkeypatch.setattr("server.get_llm", lambda: _FixedLLM("v2"))
        r2 = client.post("/explain", json={"file_path": "hello.py", "prompt_version": "v2"})
        assert r2.json()["cached"] is False
        assert r2.json()["explanation"] == "v2"

    def test_explain_returns_404_for_missing_file(self, client: TestClient, tmp_path):
        r = client.post("/explain", json={"file_path": "nope.py"})
        assert r.status_code == 404
        assert r.json()["detail"]["code"] == "file_not_found"

    def test_explain_returns_403_for_escape(self, client: TestClient, tmp_path):
        r = client.post("/explain", json={"file_path": "../etc/passwd"})
        assert r.status_code == 403
        assert r.json()["detail"]["code"] == "sandbox_violation"

    def test_explain_returns_500_on_llm_error(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        (tmp_path / "hello.py").write_text("print('hi')\n", encoding="utf-8")

        class BrokenLLM:
            def invoke(self, prompt):
                raise RuntimeError("provider down")

        monkeypatch.setattr("server.get_llm", lambda: BrokenLLM())

        r = client.post("/explain", json={"file_path": "hello.py"})
        assert r.status_code == 500
        assert r.json()["detail"]["code"] == "llm_error"

    def test_explain_requires_auth_when_token_set(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        monkeypatch.setenv("ASSISTANT_AUTH_TOKEN", "tok")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        get_settings.cache_clear()
        reset_default_cache()

        from server import app

        with TestClient(app) as c:
            r = c.post("/explain", json={"file_path": "hello.py"})
        assert r.status_code == 401

    def test_explain_increments_cache_stats(
        self, client: TestClient, monkeypatch, tmp_path
    ):
        from tests._fake_llm import _ai

        (tmp_path / "hello.py").write_text("print('hi')\n", encoding="utf-8")
        monkeypatch.setattr("server.get_llm", lambda: _FixedLLM("cached"))

        # First call: miss.
        client.post("/explain", json={"file_path": "hello.py"})
        # Second call: hit.
        client.post("/explain", json={"file_path": "hello.py"})

        stats = get_default_cache().stats()
        assert stats.misses == 1
        assert stats.hits == 1
        assert stats.inserts == 1


class _FixedLLM:
    """Minimal LLM stub that returns the same text every time."""
    def __init__(self, text: str) -> None:
        self._text = text

    def invoke(self, prompt):
        from tests._fake_llm import _ai
        return _ai(self._text)
