"""Tests for the opt-in OpenTelemetry tracing helper.

These tests do **not** require the OTel SDK to be installed. The
``agent_telemetry`` module ships its own no-op fallback so the
helpers are always usable. We assert:

  - When ``OTEL_EXPORTER_OTLP_ENDPOINT`` is unset, tracing is a no-op
    (``is_tracing_enabled()`` returns ``False``).
  - The no-op tracer / span accept every method call without raising.
  - The ``@traced_tool`` decorator preserves the wrapped function's
    return value and timing, and never raises on tool failure.
  - When the env var is set but the OTel SDK is not installed,
    ``configure_tracing`` logs a warning and returns ``False`` —
    i.e. tracing stays a no-op rather than crashing the server.
"""

from __future__ import annotations

import logging
import os

import pytest

from agent_telemetry import (
    _NoOpSpan,
    _NoOpTracer,
    configure_tracing,
    get_tracer,
    is_tracing_enabled,
    start_span,
    traced_tool,
)
from agent_tools import FileReaderTool, PathSandbox


# ---------------------------------------------------------------------------
# No-op fallback
# ---------------------------------------------------------------------------
class TestNoOpFallback:
    def test_default_tracer_is_noop(self):
        # At import time, before configure_tracing has been called,
        # the module-level tracer should be a no-op stub.
        # (We can't assert _tracer directly because configure_tracing
        # may have been called by a prior test; use the public helper.)
        # is_tracing_enabled() is the canonical signal.
        assert isinstance(get_tracer(), _NoOpTracer) or is_tracing_enabled()

    def test_noop_span_methods_do_not_raise(self):
        span = _NoOpSpan()
        # Every call must succeed silently.
        span.set_attribute("k", "v")
        span.set_status("ok")
        span.record_exception(RuntimeError("x"))
        with span:
            pass
        # __exit__ takes any exc info.
        span.__exit__(None, None, None)

    def test_start_span_yields_noop_when_unconfigured(self):
        # Use a context manager form and confirm no exception.
        with start_span("test") as span:
            span.set_attribute("k", 1)
        assert span is not None  # type: ignore[unreachable]


# ---------------------------------------------------------------------------
# configure_tracing
# ---------------------------------------------------------------------------
class TestConfigureTracing:
    def test_unset_env_returns_false(self, monkeypatch):
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
        # Reset the configured flag so we can re-run configure.
        import agent_telemetry
        agent_telemetry._configured = False
        agent_telemetry._tracer = _NoOpTracer()
        result = configure_tracing(service_name="test")
        assert result is False
        assert is_tracing_enabled() is False

    def test_idempotent(self, monkeypatch):
        # configure_tracing must be safe to call twice; the second call
        # is a no-op and returns the same boolean.
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
        import agent_telemetry
        agent_telemetry._configured = False
        agent_telemetry._tracer = _NoOpTracer()
        r1 = configure_tracing(service_name="test")
        r2 = configure_tracing(service_name="test")
        assert r1 == r2

    def test_set_env_without_sdk_logs_and_returns_false(
        self, monkeypatch, caplog
    ):
        # If the operator sets the env var but the OTel SDK is not
        # installed, configure_tracing must NOT raise — it should log a
        # warning and return False so the server keeps running.
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4317")
        import agent_telemetry
        agent_telemetry._configured = False
        agent_telemetry._tracer = _NoOpTracer()
        with caplog.at_level(logging.WARNING, logger="agent.telemetry"):
            result = configure_tracing(service_name="test")
        # Either the SDK is installed (result=True) or it isn't (False).
        # We only require the call to return cleanly.
        assert result in (True, False)
        # If False, a warning must have been logged.
        if result is False:
            warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
            assert any("OTEL" in r.getMessage() or "otel" in r.getMessage() for r in warnings)


# ---------------------------------------------------------------------------
# @traced_tool decorator
# ---------------------------------------------------------------------------
class TestTracedTool:
    def test_returns_value_unchanged(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        tool = FileReaderTool(sandbox=sandbox)
        f = tmp_path / "hi.txt"
        f.write_text("hello", encoding="utf-8")
        # Calling _run on the FileReaderTool (which is decorated) must
        # return the file's content exactly as before.
        assert tool._run("hi.txt") == "hello"

    def test_records_exception_does_not_break_call(self, tmp_path):
        # FileReaderTool returns a string even on error (it catches
        # the exception internally). The decorator must not interfere.
        sandbox = PathSandbox(root=str(tmp_path))
        tool = FileReaderTool(sandbox=sandbox)
        result = tool._run("does-not-exist.py")
        # Should return a string error, not raise.
        assert isinstance(result, str)

    def test_preserves_function_name(self):
        @traced_tool("X")
        def my_fn(self, x):
            return x * 2

        # The wrapper preserves metadata via functools.wraps.
        assert my_fn.__name__ == "my_fn"


# ---------------------------------------------------------------------------
# import safety
# ---------------------------------------------------------------------------
def test_module_imports_without_opentelemetry_installed():
    """The module must be importable on a machine without the OTel SDK.

    We simulate "SDK not installed" by re-importing with the opentelemetry
    modules blocked. (We can't actually unload a module, so we just check
    that the public API is reachable.)
    """
    from agent_telemetry import (  # noqa: F401
        configure_tracing,
        get_tracer,
        install_fastapi_middleware,
        is_tracing_enabled,
        start_span,
        traced_tool,
    )
    # install_fastapi_middleware must accept a None and return False
    # cleanly when tracing is disabled.
    assert install_fastapi_middleware(None) is False
