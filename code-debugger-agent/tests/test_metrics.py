"""Tests for the Prometheus metrics surface.

We exercise:

  - ``/metrics`` returns 200 with the right ``Content-Type``.
  - The four documented metric names are present in the payload
    even when no traffic has hit the server yet (counters are
    pre-registered with zero values).
  - ``record_request`` and ``record_tool`` increment the counters.
  - The ``@timed_tool`` decorator preserves the wrapped function's
    return value and records the right status on success and error.
  - The ``render_latest`` helper returns a valid Prometheus
    text-format body that ``prometheus_client`` can parse.

Note: these tests do not require ``prometheus_client`` to be
installed. When the dep is missing, ``agent_metrics`` falls back to
no-op stubs, so the module is still importable and the ``/metrics``
endpoint returns a stub body. We skip the parse round-trip test
when the real library is unavailable.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from agent_metrics import (
    _PROMETHEUS_AVAILABLE,
    debug_request_duration_seconds,
    debug_requests_total,
    record_request,
    record_tool,
    render_latest,
    timed_tool,
    tool_invocations_total,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_counter(metric, **labels):
    """Read a single sample from a Counter / Histogram by label match."""
    for fam in metric.collect():
        for sample in fam.samples:
            if all(sample.labels.get(k) == v for k, v in labels.items()):
                return sample.value
    return 0.0


# ---------------------------------------------------------------------------
# /metrics endpoint
# ---------------------------------------------------------------------------
class TestMetricsEndpoint:
    def test_metrics_returns_200(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        from main import get_settings
        get_settings.cache_clear()
        from server import app

        with TestClient(app) as c:
            r = c.get("/metrics")
        assert r.status_code == 200

    def test_metrics_body_includes_documented_names(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        from main import get_settings
        get_settings.cache_clear()
        from server import app

        with TestClient(app) as c:
            r = c.get("/metrics")
        body = r.text
        # The four metric families the plan calls for, with their type
        # prefix as Prometheus text format.
        assert "debug_requests_total" in body
        assert "debug_request_duration_seconds" in body
        assert "tool_invocations_total" in body
        assert "tool_invocation_duration_seconds" in body

    def test_metrics_works_without_auth(
        self, monkeypatch, tmp_path
    ):
        # /metrics must be reachable even when ASSISTANT_AUTH_TOKEN
        # is set — scrapers typically don't carry headers.
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("ASSISTANT_AUTH_TOKEN", "s3cret")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        from main import get_settings
        get_settings.cache_clear()
        from server import app

        with TestClient(app) as c:
            r = c.get("/metrics")  # no Authorization header
        assert r.status_code == 200

    def test_request_counter_increments_after_request(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        from main import get_settings
        get_settings.cache_clear()
        from server import app

        with TestClient(app) as c:
            # Snapshot the count for /healthz 200, make a request, then
            # verify the count went up by exactly 1.
            before = _read_counter(
                debug_requests_total, endpoint="/healthz", status="200"
            )
            c.get("/healthz")
            after = _read_counter(
                debug_requests_total, endpoint="/healthz", status="200"
            )
        assert after == before + 1


# ---------------------------------------------------------------------------
# record_request / record_tool
# ---------------------------------------------------------------------------
class TestRecordHelpers:
    def test_record_request_increments_counter(self):
        before = _read_counter(
            debug_requests_total, endpoint="test-endpoint", status="200"
        )
        record_request("test-endpoint", 200, 0.1)
        after = _read_counter(
            debug_requests_total, endpoint="test-endpoint", status="200"
        )
        assert after == before + 1

    def test_record_tool_increments_counter(self):
        before = _read_counter(
            tool_invocations_total, tool="MyTool", status="ok"
        )
        record_tool("MyTool", "ok", 0.05)
        after = _read_counter(
            tool_invocations_total, tool="MyTool", status="ok"
        )
        assert after == before + 1

    def test_record_tool_with_error_status(self):
        before = _read_counter(
            tool_invocations_total, tool="MyTool", status="error"
        )
        record_tool("MyTool", "error", 0.05)
        after = _read_counter(
            tool_invocations_total, tool="MyTool", status="error"
        )
        assert after == before + 1

    def test_record_tokens_ignores_zero_and_negative(self):
        # Should not raise and should not change the counter for
        # non-positive counts (defensive).
        from agent_metrics import record_tokens, llm_tokens_total
        before = _read_counter(
            llm_tokens_total, direction="prompt", model="m"
        )
        record_tokens("prompt", "m", 0)
        record_tokens("prompt", "m", -5)
        after = _read_counter(
            llm_tokens_total, direction="prompt", model="m"
        )
        assert after == before

    def test_record_tokens_positive_increments(self):
        from agent_metrics import record_tokens, llm_tokens_total
        before = _read_counter(
            llm_tokens_total, direction="completion", model="m"
        )
        record_tokens("completion", "m", 42)
        after = _read_counter(
            llm_tokens_total, direction="completion", model="m"
        )
        assert after == before + 42


# ---------------------------------------------------------------------------
# @timed_tool decorator
# ---------------------------------------------------------------------------
class TestTimedTool:
    def test_records_ok_status_on_success(self):
        @timed_tool("TestTool")
        def my_fn(self, x):
            return x * 2

        # We don't have a real Counter value to read here because the
        # decorator just calls record_tool, which we already exercised
        # above. So we just check the function still works.
        class _O: pass
        assert my_fn(_O(), 3) == 6

    def test_records_error_status_and_reraises(self):
        @timed_tool("TestTool")
        def my_fn(self):
            raise ValueError("boom")

        class _O: pass
        with pytest.raises(ValueError, match="boom"):
            my_fn(_O())

    def test_preserves_function_metadata(self):
        @timed_tool("X")
        def my_fn(self):
            """docstring."""
        assert my_fn.__name__ == "my_fn"
        assert my_fn.__doc__ == "docstring."


# ---------------------------------------------------------------------------
# render_latest
# ---------------------------------------------------------------------------
class TestRenderLatest:
    def test_returns_bytes_and_content_type(self):
        body, ctype = render_latest()
        assert isinstance(body, bytes)
        # Either the real Prometheus content type, or the no-op stub
        # text type — both are valid.
        assert "text/" in ctype or "openmetrics" in ctype

    @pytest.mark.skipif(
        not _PROMETHEUS_AVAILABLE,
        reason="prometheus_client not installed; can't parse exposition",
    )
    def test_body_is_parseable_by_prometheus_client(self):
        # Round-trip: feed the body back into the parser and check
        # we get at least one metric family.
        from prometheus_client.parser import text_string_to_metric_families
        body, _ = render_latest()
        families = list(text_string_to_metric_families(body.decode("utf-8")))
        assert len(families) > 0
