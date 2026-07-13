"""Prometheus metrics for the agent.

Exposes:

  - ``debug_requests_total{endpoint,status}`` — counter
  - ``debug_request_duration_seconds{endpoint}`` — histogram
  - ``tool_invocations_total{tool,status}`` — counter
  - ``tool_invocation_duration_seconds{tool}`` — histogram
  - ``llm_tokens_total{direction,model}`` — counter (best-effort)

A FastAPI ``/metrics`` endpoint serves the standard text exposition.
All metrics live in this module so the rest of the code base only
imports the small helper functions (``record_request``, ``record_tool``)
without touching the prometheus_client API directly.

Why this lives in its own module:
  - Keeps the metric names in one place — easier to keep dashboards
    and alert rules in sync.
  - Lets us wrap a tool invocation with a metrics call in one
    decorator (``@timed_tool``) and reuse it across tools.

Memory budget: the prometheus_client library is ~150 KB on disk
and the in-process metric state is bounded by the number of unique
label combinations — at the rate of a single 8 GB machine, a few KB
per label series. The plan's "no background daemons" constraint is
preserved: there is no separate metrics server; ``/metrics`` is
served by the same FastAPI process.
"""

from __future__ import annotations

import time
from functools import wraps
from typing import Any, Callable, Optional, TypeVar

# ``prometheus_client`` is required to use this module, but the import
# is isolated here so the rest of the code base can call the public
# helpers without crashing when the package isn't installed. If it
# is missing, all helpers become no-ops and ``render_latest`` returns
# a minimal empty payload.
try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        Counter,
        Histogram,
        generate_latest,
    )
    _PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when dep missing
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"  # type: ignore[assignment]
    _PROMETHEUS_AVAILABLE = False

    class _NoOpMetric:
        """A no-op stand-in for ``Counter`` / ``Histogram`` instances.

        Accepts and discards all positional and keyword args so calls
        like ``Counter("name", "help", ["labels"])`` work.
        """

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def labels(self, **_kwargs: Any) -> "_NoOpMetric":
            return self

        def inc(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def observe(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    Counter = _NoOpMetric  # type: ignore[assignment,misc]
    Histogram = _NoOpMetric  # type: ignore[assignment,misc]

    def generate_latest() -> bytes:  # type: ignore[no-redef]
        return b"# prometheus_client not installed; no metrics available\n"

F = TypeVar("F", bound=Callable[..., Any])

# --- Counters --------------------------------------------------------------
debug_requests_total = Counter(
    "debug_requests_total",
    "Total HTTP debug requests, by endpoint and status code.",
    ["endpoint", "status"],
)

debug_request_duration_seconds = Histogram(
    "debug_request_duration_seconds",
    "Duration of HTTP debug requests, by endpoint.",
    ["endpoint"],
    # Reasonable buckets for an LLM-driven endpoint that can take
    # 1-30 seconds. Smaller buckets at the low end so we can see
    # cache hits and "no tool" cases clearly.
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

tool_invocations_total = Counter(
    "tool_invocations_total",
    "Total tool invocations, by tool name and outcome.",
    ["tool", "status"],
)

tool_invocation_duration_seconds = Histogram(
    "tool_invocation_duration_seconds",
    "Duration of tool invocations, by tool name.",
    ["tool"],
    buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

llm_tokens_total = Counter(
    "llm_tokens_total",
    "Approximate LLM token usage, by direction (prompt|completion) and model.",
    ["direction", "model"],
)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------
def record_request(endpoint: str, status_code: int, duration_seconds: float) -> None:
    """Update the request counter and histogram for one HTTP call.

    Args:
        endpoint: short route name (e.g. "debug", "debug/stream"). Do
            not pass full paths with query strings — high cardinality
            blows up the metric.
        status_code: HTTP status, used as a string label.
        duration_seconds: wall-clock duration of the handler.
    """
    debug_requests_total.labels(endpoint=endpoint, status=str(status_code)).inc()
    debug_request_duration_seconds.labels(endpoint=endpoint).observe(duration_seconds)


def record_tool(tool: str, status: str, duration_seconds: float) -> None:
    """Update the tool counter and histogram for one tool invocation.

    Args:
        tool: tool name (e.g. "FileReader").
        status: "ok" or "error" (or "violation" for sandbox violations).
        duration_seconds: wall-clock duration of the tool call.
    """
    tool_invocations_total.labels(tool=tool, status=status).inc()
    tool_invocation_duration_seconds.labels(tool=tool).observe(duration_seconds)


def record_tokens(direction: str, model: str, count: int) -> None:
    """Record LLM token usage.

    Args:
        direction: "prompt" or "completion".
        model: model identifier (e.g. "mistralai/mistral-7b-instruct:free").
        count: number of tokens (non-negative integer).
    """
    if count <= 0:
        return
    llm_tokens_total.labels(direction=direction, model=model).inc(count)


def timed_tool(tool_name: str) -> Callable[[F], F]:
    """Decorator that times a tool call and records the result in metrics.

    Pair this with ``@traced_tool`` (in ``agent_telemetry``) for a tool
    that wants both metrics and a tracing span. The two decorators are
    independent and stack cleanly.

    Usage:

        class FileReaderTool(BaseTool):
            @timed_tool("FileReader")
            @traced_tool("FileReader")
            def _run(self, file_path: str) -> str:
                ...
    """

    def decorator(fn: F) -> F:
        @wraps(fn)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            status = "ok"
            try:
                return fn(self, *args, **kwargs)
            except BaseException:
                status = "error"
                raise
            finally:
                record_tool(
                    tool_name,
                    status,
                    time.perf_counter() - t0,
                )

        return wrapper  # type: ignore[return-value]

    return decorator


def render_latest() -> tuple[bytes, str]:
    """Return the current metrics snapshot as ``(body, content_type)``."""
    return generate_latest(), CONTENT_TYPE_LATEST


__all__ = [
    "debug_request_duration_seconds",
    "debug_requests_total",
    "llm_tokens_total",
    "record_request",
    "record_tokens",
    "record_tool",
    "render_latest",
    "timed_tool",
    "tool_invocation_duration_seconds",
    "tool_invocations_total",
]
