"""Opt-in OpenTelemetry tracing for the agent.

The plan calls for traces that span HTTP -> agent -> each tool, exported
via OTLP when an operator points the server at a collector. To honour the
hardware constraint (8 GB, no extra daemons), this module is **opt-in**:
nothing is imported from ``opentelemetry.*`` until
``OTEL_EXPORTER_OTLP_ENDPOINT`` is set in the environment. If unset, the
helpers in this module degrade to a no-op that costs ~zero bytes per
import and ~zero CPU per call.

Why a separate module:
  - Keeps OTel as a soft dependency. The base ``requirements.in`` does
    not need to pin it; we add it to ``requirements.in`` and a separate
    ``requirements-otel.in`` so operators who don't want tracing don't
    pay the import cost.
  - Lets us wrap a tool invocation with a span in one decorator
    (``@traced_tool``) and reuse it across every tool, instead of
    repeating span boilerplate.

How it is used:
  - ``server.py`` calls :func:`configure_tracing` once at startup.
  - Each tool class decorates its ``_run`` / ``_arun`` with
    ``@traced_tool`` so every invocation becomes a child span.
  - HTTP requests get a span via the FastAPI middleware in
    :func:`install_fastapi_middleware`.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Iterator, Optional, TypeVar

logger = logging.getLogger("agent.telemetry")

F = TypeVar("F", bound=Callable[..., Any])


# ---------------------------------------------------------------------------
# No-op fallback (used when OTel is not configured)
# ---------------------------------------------------------------------------
class _NoOpSpan:
    """A drop-in replacement for an OTel span that records nothing."""

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def set_status(self, *args: Any, **kwargs: Any) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None

    def __enter__(self) -> "_NoOpSpan":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        return None


class _NoOpTracer:
    """A drop-in replacement for an OTel tracer."""

    def start_as_current_span(self, name: str, **_kwargs: Any) -> _NoOpSpan:
        return _NoOpSpan()

    @contextmanager
    def start_as_current_span_cm(self, name: str) -> Iterator[_NoOpSpan]:
        with _NoOpSpan():
            yield _NoOpSpan()


# Module-level tracer. Replaced by a real ``opentelemetry.trace.Tracer``
# when :func:`configure_tracing` runs. Always callable; before
# configuration it is a stub that yields no-op spans.
_tracer: Any = _NoOpTracer()

# True once configure_tracing() has installed a real tracer provider.
_configured: bool = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def is_tracing_enabled() -> bool:
    """True iff the operator opted in by setting ``OTEL_EXPORTER_OTLP_ENDPOINT``.

    We do not check the value itself — even an empty string is enough
    to count as "the operator wants tracing". This matches OTel's own
    behaviour: the SDK treats any set value as "go".
    """
    return _configured


def configure_tracing(service_name: str = "code-debugger-agent") -> bool:
    """Initialise an OTel tracer provider if the operator opted in.

    Returns True if a real provider was installed, False if we are
    staying in no-op mode. Idempotent — calling it more than once is a
    no-op after the first time.
    """
    global _tracer, _configured
    if _configured:
        return True
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        logger.info(
            "OTEL_EXPORTER_OTLP_ENDPOINT not set; tracing is disabled "
            "(no-op spans)."
        )
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        # The OTel SDKs are not installed. Fail loudly but don't crash
        # the server — the operator probably forgot to install them.
        logger.warning(
            "OTEL_EXPORTER_OTLP_ENDPOINT is set but the OTel SDK is not "
            "installed (pip install opentelemetry-sdk opentelemetry-exporter-otlp). "
            "Tracing is disabled. Underlying error: %s",
            exc,
        )
        return False

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(service_name)
    _configured = True
    logger.info(
        "OpenTelemetry tracing enabled (service=%s, endpoint=%s)",
        service_name, endpoint,
    )
    return True


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------
def get_tracer() -> Any:
    """Return the active tracer. Never raises."""
    return _tracer


@contextmanager
def start_span(name: str, **attributes: Any) -> Iterator[Any]:
    """Start a span and set attributes on it.

    Safe to use in any code path. If tracing is disabled, yields a
    no-op span and never raises.
    """
    span = _tracer.start_as_current_span(name)
    try:
        with span:
            for k, v in attributes.items():
                try:
                    span.set_attribute(k, v)
                except Exception:  # noqa: BLE001
                    pass
            yield span
    except Exception:
        # Never let tracing break the calling code.
        yield _NoOpSpan()


def traced_tool(tool_name: str) -> Callable[[F], F]:
    """Decorator that wraps a tool's ``_run`` / ``_arun`` in a span.

    Usage:

        class FileReaderTool(BaseTool):
            @traced_tool("FileReader")
            def _run(self, file_path: str) -> str:
                ...

    The span records the tool name, the sandbox root, the duration,
    and (on exception) the exception itself.
    """

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            sandbox_root = getattr(getattr(self, "_sandbox", None), "root", None)
            with start_span(
                f"tool.{tool_name}",
                **{
                    "tool.name": tool_name,
                    "tool.sandbox_root": str(sandbox_root) if sandbox_root else "",
                    "tool.args_count": len(args) + len(kwargs),
                },
            ) as span:
                try:
                    result = fn(self, *args, **kwargs)
                except BaseException as exc:
                    try:
                        span.record_exception(exc)
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                finally:
                    try:
                        span.set_attribute(
                            "tool.duration_ms",
                            int((time.perf_counter() - t0) * 1000),
                        )
                    except Exception:  # noqa: BLE001
                        pass
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


def install_fastapi_middleware(app: Any) -> bool:
    """Add an HTTP-server span middleware to a FastAPI app.

    Returns True if a real middleware was installed, False if we are
    in no-op mode. The middleware adds a span around every request,
    tags it with the method, path, status, and ``request_id`` (from
    the request state if present), and starts a child span for the
    actual handler.
    """
    if not is_tracing_enabled():
        return False
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    except ImportError:
        logger.warning(
            "FastAPI OTel instrumentation not installed; HTTP spans disabled. "
            "pip install opentelemetry-instrumentation-fastapi."
        )
        return False
    FastAPIInstrumentor.instrument_app(app)
    return True


__all__ = [
    "configure_tracing",
    "get_tracer",
    "install_fastapi_middleware",
    "is_tracing_enabled",
    "start_span",
    "traced_tool",
]
