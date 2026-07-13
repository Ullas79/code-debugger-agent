"""FastAPI server for the AI Coding Assistant.

The server is intentionally small: one debug endpoint, two health
probes, one auth-protected root. Every other concern (auth, sandbox,
idempotency, correlation IDs, logging) is owned by a dedicated helper
so the route handlers stay readable.

Bind defaults to 127.0.0.1 — never expose this server to the network
without an explicit ``ASSISTANT_HOST=0.0.0.0`` opt-in.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from agent_tools import SandboxViolation
from agent_cache import CacheKey, get_default_cache, hash_file_content
from main import Settings, create_debugging_agent, get_llm, get_settings

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)
logger = logging.getLogger("server")


# ---------------------------------------------------------------------------
# App + models
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Coding Assistant Server",
    description="An API server for the AI Coding Assistant.",
    version="0.2.0",
)

# Opt-in OpenTelemetry tracing. This is a no-op unless
# ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set in the environment — then it
# installs a real TracerProvider and FastAPI middleware that emit spans
# to the configured OTLP collector.
from agent_telemetry import configure_tracing, install_fastapi_middleware

_configured_tracing = configure_tracing(service_name="code-debugger-agent")
if _configured_tracing:
    install_fastapi_middleware(app)


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
# Always on. The ``/metrics`` endpoint serves the standard text
# exposition format. We use a per-request middleware to record
# counters + duration histograms, with the route template as the
# endpoint label (e.g. ``/debug/{request_id}/cancel``) so cardinality
# stays bounded.
import time as _time
from fastapi import Request as _Request
from fastapi.responses import Response as _Response
from agent_metrics import record_request, render_latest as _render_metrics


@app.get("/metrics", include_in_schema=False)
async def _metrics_endpoint() -> _Response:
    """Prometheus scrape endpoint. Never requires auth — scrapers
    typically can't carry headers, and the metrics contain no secrets."""
    body, content_type = _render_metrics()
    return _Response(content=body, media_type=content_type)


@app.middleware("http")
async def _metrics_middleware(request: _Request, call_next):
    """Record ``debug_requests_total`` + duration histogram for every
    request. The endpoint label is the route *template* (``/debug``)
    rather than the literal path (``/debug/abc-123``) to bound
    cardinality on routes that embed ids in the URL.
    """
    t0 = _time.perf_counter()
    # ``request.scope`` is populated by Starlette before the handler runs.
    endpoint = request.scope.get("path", request.url.path)
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception:
        status_code = 500
        raise
    finally:
        # If a route matched, prefer the template; otherwise fall back
        # to the literal path. We do this after the handler so the
        # route is resolved.
        route = request.scope.get("route")
        if route is not None and getattr(route, "path", None):
            endpoint = route.path
        try:
            record_request(
                endpoint=endpoint,
                status_code=status_code,
                duration_seconds=_time.perf_counter() - t0,
            )
        except Exception:  # noqa: BLE001
            # Never let metrics break a request.
            pass


class DebugRequest(BaseModel):
    file_path: str = Field(..., description="Absolute or workspace-relative path to the Python file to debug.")


class DebugResponse(BaseModel):
    corrected_code: str
    request_id: str = Field(..., description="Server-assigned (or client-supplied) correlation ID for this request.")


class ErrorResponse(BaseModel):
    code: str
    message: str
    detail: Optional[str] = None
    request_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    model: str
    workspace: str


class ExplainRequest(BaseModel):
    file_path: str = Field(..., description="Workspace-relative path to the Python file to explain.")
    # Bumped when the explain prompt template changes. Clients can pin
    # to a specific version to invalidate stale cache entries without
    # waiting for a file edit.
    prompt_version: str = Field(default="v1", description="Prompt template version.")


class ExplainResponse(BaseModel):
    explanation: str
    cached: bool = Field(..., description="True if the response was served from the LLM cache.")
    request_id: str


class ReadyResponse(BaseModel):
    status: str
    model: str
    lms_reachable: bool
    detail: Optional[str] = None


# ---------------------------------------------------------------------------
# Correlation IDs
# ---------------------------------------------------------------------------
@contextmanager
def correlation_context(request_id: str) -> Iterator[None]:
    """Bind a correlation ID to the current call chain.

    We don't yet have structlog; the lightweight version is a
    thread-local that ``agent_tools`` can read in Phase 3. For now the
    context yields a logger adapter so the request ID is included in
    every log line we emit while the request is being handled.
    """
    adapter = logging.LoggerAdapter(logger, {"request_id": request_id})
    # Stash on a thread-local so nested code can find it without
    # re-passing the id.
    token = _current_request_id.set(request_id)
    try:
        yield adapter
    finally:
        _current_request_id.reset(token)


import contextvars  # noqa: E402

_current_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_request_id", default="-"
)


def get_request_id() -> str:
    return _current_request_id.get()


# ---------------------------------------------------------------------------
# Tracing helpers
# ---------------------------------------------------------------------------
def _invoke_with_span(agent_executor: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run ``agent_executor.invoke`` inside a span if tracing is enabled.

    No-op (no measurable cost) when tracing is disabled. We keep this in
    ``server.py`` rather than ``main.py`` because the request_id and
    HTTP context are already in scope here, so the span carries the
    right correlation id without further plumbing.
    """
    from agent_telemetry import start_span

    with start_span(
        "agent.invoke",
        **{
            "agent.model": get_settings().model,
            "agent.workspace": get_settings().workspace_root,
            "request.id": get_request_id(),
        },
    ):
        return agent_executor.invoke(payload)


# ---------------------------------------------------------------------------
# Idempotency cache
# ---------------------------------------------------------------------------
class _IdempotencyCache:
    """Tiny in-memory TTL cache for /debug responses.

    Keys are the X-Request-ID header; values are (expires_at, result).
    The cache is bounded: at most ``MAX_ENTRIES`` items, oldest first.
    A 60-second TTL is the default — long enough that a retried request
    returns the same body, short enough that we don't grow unbounded.
    """

    MAX_ENTRIES = 1024
    TTL_SECONDS = 60

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: Dict[str, tuple] = {}

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at < time.monotonic():
                del self._data[key]
                return None
            return value

    def put(self, key: str, value: Dict[str, Any]) -> None:
        with self._lock:
            if len(self._data) >= self.MAX_ENTRIES:
                # Evict the oldest by monotonic expiry.
                oldest_key = min(self._data, key=lambda k: self._data[k][0])
                del self._data[oldest_key]
            self._data[key] = (time.monotonic() + self.TTL_SECONDS, value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_idempotency_cache = _IdempotencyCache()


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def require_auth(authorization: Optional[str] = Header(default=None)) -> None:
    """Reject the request if ``ASSISTANT_AUTH_TOKEN`` is set and the
    ``Authorization`` header doesn't match it.

    If the env var is unset (e.g. local dev), the endpoint is open. In
    production always set ``ASSISTANT_AUTH_TOKEN`` to a long random
    string — the VS Code extension will read the same value from its
    own settings.
    """
    s = get_settings()
    expected = s.auth_token
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ErrorResponse(
                code="unauthorized",
                message="Missing Authorization: Bearer <token>",
                request_id=get_request_id(),
            ).model_dump(),
        )
    token = authorization.removeprefix("Bearer ").strip()
    if token != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ErrorResponse(
                code="unauthorized",
                message="Invalid auth token",
                request_id=get_request_id(),
            ).model_dump(),
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_model=Dict[str, str], dependencies=[Depends(require_auth)])
def read_root() -> Dict[str, str]:
    return {"status": "AI assistant server is online"}


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    """Liveness probe. Does not call the LLM (kept cheap)."""
    s = get_settings()
    return HealthResponse(status="ok", model=s.model, workspace=s.workspace_root)


@app.get("/readyz", response_model=ReadyResponse)
def readyz() -> ReadyResponse:
    """Readiness probe.

    Returns 200 if the LLM is reachable with a 1-token ping. We use a
    very short timeout (2 s) and never raise — a failing LLM returns
    200 with ``lms_reachable: false`` so the orchestrator can decide
    what to do (k8s readiness will mark the pod NotReady via the
    status field; load balancers can use the field directly).

    If ``AGENT_DISABLE_LLM_PROBE=1`` is set, we skip the probe and
    return ``lms_reachable: true``. Useful for air-gapped CI.
    """
    s = get_settings()
    if os.getenv("AGENT_DISABLE_LLM_PROBE") == "1":
        return ReadyResponse(status="ok", model=s.model, lms_reachable=True, detail="probe skipped")
    try:
        from langchain_openai import ChatOpenAI

        probe = ChatOpenAI(
            model=s.model,
            api_key=s.api_key or "no-key",
            base_url=s.base_url,
            max_tokens=1,
            timeout=2.0,
        )
        # Just constructing the client is not enough to know whether
        # the endpoint is reachable; call the cheapest possible method.
        probe.invoke("ok")
        return ReadyResponse(status="ok", model=s.model, lms_reachable=True)
    except Exception as exc:  # noqa: BLE001
        return ReadyResponse(
            status="degraded",
            model=s.model,
            lms_reachable=False,
            detail=str(exc)[:200],
        )


@app.post(
    "/debug",
    response_model=DebugResponse,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    dependencies=[Depends(require_auth)],
)
async def debug_code_endpoint(
    request: DebugRequest,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
) -> DebugResponse:
    """Run the debugging agent on a single Python file.

    Idempotency: if the client supplies ``X-Request-ID`` and we already
    have a result for that id (within the 60 s TTL window), we return
    the cached response. Same id on a retried call → same body.
    """
    request_id = x_request_id or uuid4().hex
    with correlation_context(request_id):
        s = get_settings()
        logger.info("debug request: file_path=%s model=%s", request.file_path, s.model)

        # Idempotency: short-circuit if we already ran this request.
        if x_request_id is not None:
            cached = _idempotency_cache.get(x_request_id)
            if cached is not None:
                logger.info("debug cache hit: request_id=%s", x_request_id)
                return DebugResponse(
                    corrected_code=cached["corrected_code"],
                    request_id=request_id,
                )

        try:
            agent_executor = create_debugging_agent(request.file_path)
        except RuntimeError as exc:
            logger.exception("Failed to create agent")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    code="agent_init_failed",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc

        try:
            result: Dict[str, Any] = await asyncio.to_thread(
                _invoke_with_span,
                agent_executor,
                {"input": f"Debug the python script at {request.file_path}"},
            )
        except SandboxViolation as exc:
            # Tool-level sandbox escape attempt. Surface as 403 so the
            # client can distinguish "we refused" from "the LLM errored".
            logger.warning("Sandbox violation during debug: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ErrorResponse(
                    code="sandbox_violation",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("Agent invocation failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    code="agent_runtime_error",
                    message="Agent failed to complete",
                    detail=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc

        corrected_code = result.get("output") or "No output from agent"
        if x_request_id is not None:
            _idempotency_cache.put(
                x_request_id,
                {"corrected_code": corrected_code, "request_id": request_id},
            )
        return DebugResponse(corrected_code=corrected_code, request_id=request_id)


# ---------------------------------------------------------------------------
# /debug/session — multi-file debug session
# ---------------------------------------------------------------------------
class SessionRequest(BaseModel):
    """A multi-file debug session.

    ``file_paths`` lists the files the agent should be aware of. The
    first entry is the entry point — the file the user actually wants
    to debug. The others are context (imported modules, helpers, etc.).

    The agent gets a project-context summary injected into its prompt
    so it can see the structure of all the files without reading
    every one of them.
    """
    file_paths: List[str] = Field(
        ...,
        min_length=1,
        description="Files the agent should know about. First is the entry point.",
    )
    entry_point: Optional[str] = Field(
        default=None,
        description="The file to debug. Defaults to file_paths[0].",
    )


class SessionResponse(BaseModel):
    corrected_code: str
    project_context_lines: int = Field(
        ...,
        description="How many lines of project context we injected into the prompt.",
    )
    request_id: str


def _build_session_prompt(context_text: str, entry: str) -> str:
    """Build the user message for a multi-file session.

    We separate the project context from the entry-point focus so
    the LLM doesn't conflate them.
    """
    return (
        f"Project structure (use this to understand which files exist "
        f"and how they relate):\n\n{context_text}\n\n"
        f"Debug the Python file at {entry}. Read it, understand the "
        f"error, and propose a minimal fix. You may read other files "
        f"in the project for context. Return the complete corrected "
        f"code for the entry-point file when done."
    )


@app.post(
    "/debug/session",
    response_model=SessionResponse,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    dependencies=[Depends(require_auth)],
)
async def debug_session_endpoint(
    request: SessionRequest,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
) -> SessionResponse:
    """Run the debugging agent across multiple files.

    The agent gets a project-context summary (AST-derived) injected
    into its prompt, plus the normal file tools. It can read any
    file in the project for context, but the corrected-code output
    is the entry-point file.

    Sandbox: every file in ``file_paths`` is resolved through the
    workspace sandbox before the session starts. Any path that
    escapes is rejected with 403.
    """
    from agent_project import load_project_context, render_for_prompt
    from agent_tools import PathSandbox

    request_id = x_request_id or uuid4().hex
    with correlation_context(request_id):
        s = get_settings()
        entry = request.entry_point or request.file_paths[0]
        logger.info(
            "debug session: entry=%s files=%d model=%s",
            entry, len(request.file_paths), s.model,
        )

        # Validate every file through the sandbox up front. A 403
        # here is better than a mid-session sandbox violation.
        sandbox = PathSandbox(root=s.workspace_root)
        for fp in request.file_paths:
            try:
                sandbox.resolve(fp)
            except SandboxViolation as exc:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=ErrorResponse(
                        code="sandbox_violation",
                        message=f"{fp}: {exc}",
                        request_id=request_id,
                    ).model_dump(),
                ) from exc
        try:
            sandbox.resolve(entry)
        except SandboxViolation as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ErrorResponse(
                    code="sandbox_violation",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc

        # Check the entry point exists.
        try:
            entry_resolved = sandbox.resolve(entry)
        except SandboxViolation as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ErrorResponse(
                    code="sandbox_violation",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc
        if not entry_resolved.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=ErrorResponse(
                    code="file_not_found",
                    message=f"Entry point not found: {entry}",
                    request_id=request_id,
                ).model_dump(),
            )

        # Build the project context (AST summary of the workspace).
        try:
            project_ctx = load_project_context(
                s.workspace_root, sandbox=sandbox
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=ErrorResponse(
                    code="workspace_not_found",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc
        context_text = render_for_prompt(project_ctx)
        context_lines = context_text.count("\n") + 1

        # Build the agent and run it.
        try:
            agent_executor = create_debugging_agent(entry)
        except RuntimeError as exc:
            logger.exception("Failed to create session agent")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    code="agent_init_failed",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc

        user_message = _build_session_prompt(context_text, entry)
        try:
            result: Dict[str, Any] = await asyncio.to_thread(
                _invoke_with_span,
                agent_executor,
                {"input": user_message},
            )
        except SandboxViolation as exc:
            logger.warning("Sandbox violation during session: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ErrorResponse(
                    code="sandbox_violation",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("Session agent failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    code="agent_runtime_error",
                    message="Agent failed to complete",
                    detail=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc

        corrected_code = result.get("output") or "No output from agent"
        return SessionResponse(
            corrected_code=corrected_code,
            project_context_lines=context_lines,
            request_id=request_id,
        )


# ---------------------------------------------------------------------------
# /explain — read-only LLM call with LRU cache
# ---------------------------------------------------------------------------
EXPLAIN_PROMPT = """You are a senior Python code reviewer. Read the file below and write a concise explanation (3-6 sentences) covering:
  1. What the file does (one sentence).
  2. The main functions/classes and their roles.
  3. Any obvious bugs, edge cases, or smells you notice.

File: {file_path}

```python
{file_content}
```

Explanation:"""


@app.post(
    "/explain",
    response_model=ExplainResponse,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    dependencies=[Depends(require_auth)],
)
async def explain_code_endpoint(
    request: ExplainRequest,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
) -> ExplainResponse:
    """Explain a Python file's purpose and structure.

    This is a read-only operation: we never modify the file. Responses
    are cached in an LRU keyed by ``(file_hash, prompt_version, model)``
    — if the file hasn't changed and the prompt template is the same,
    we return the cached explanation without calling the LLM.

    The cache is process-local. On a busy server with many distinct
    files, cache misses dominate and the LLM is called every time.
    On a single-file edit-debug cycle, the second explain is a hit.
    """
    from agent_tools import PathSandbox

    request_id = x_request_id or uuid4().hex
    with correlation_context(request_id):
        s = get_settings()
        logger.info("explain request: file_path=%s model=%s", request.file_path, s.model)

        # Read the file through the sandbox so an escaped path is
        # rejected before we ever hash it.
        sandbox = PathSandbox(root=s.workspace_root)
        try:
            resolved = sandbox.resolve(request.file_path)
        except SandboxViolation as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ErrorResponse(
                    code="sandbox_violation",
                    message=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc
        if not resolved.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=ErrorResponse(
                    code="file_not_found",
                    message=f"No such file: {request.file_path}",
                    request_id=request_id,
                ).model_dump(),
            )
        file_content = resolved.read_text(encoding="utf-8")

        # Cache lookup.
        cache = get_default_cache()
        key = CacheKey(
            file_hash=hash_file_content(file_content),
            prompt_version=request.prompt_version,
            model=s.model,
        )
        cached = cache.get(key)
        if cached is not None:
            logger.info("explain cache hit: key=%s", key)
            return ExplainResponse(explanation=cached, cached=True, request_id=request_id)

        # Cache miss — call the LLM.
        prompt = EXPLAIN_PROMPT.format(file_path=request.file_path, file_content=file_content)
        try:
            llm = get_llm()
            response = await asyncio.to_thread(llm.invoke, prompt)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Explain LLM call failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    code="llm_error",
                    message="LLM call failed",
                    detail=str(exc),
                    request_id=request_id,
                ).model_dump(),
            ) from exc

        # The response is an AIMessage; the text is in ``content``.
        explanation = getattr(response, "content", str(response))
        cache.put(key, explanation)
        return ExplainResponse(explanation=explanation, cached=False, request_id=request_id)


# ---------------------------------------------------------------------------
# /debug/propose + /debug/apply — diff preview before write
# ---------------------------------------------------------------------------
# The agent normally writes changes directly to disk. The propose
# endpoint runs the agent in "collect" mode: write tools compute
# the diff but don't touch the filesystem. The client gets a list
# of proposed changes, the user reviews them, and /debug/apply
# writes them.
from agent_propose import (  # noqa: E402
    ApplyRequest as _ApplyRequest,
    ApplyResponse,
    ProposedChange as _ProposedChange,
    ProposedChangeOut,
    apply_changes,
    build_propose_tool_list,
    end_proposal,
    start_proposal,
)


class ProposeRequest(BaseModel):
    file_path: str = Field(..., description="Absolute or workspace-relative path to the Python file to debug.")


class ProposedChangeWire(BaseModel):
    change_id: str
    file_path: str
    diff: str
    old_content: str
    new_content: str
    tool: str


class ProposeResponse(BaseModel):
    request_id: str
    changes: List[ProposedChangeWire]
    summary: str = Field(..., description="The agent's final text output (the corrected code).")


def _build_propose_agent(sandbox):
    """Build an agent that uses propose-mode write tools."""
    from main import _build_prompt, get_llm, get_settings, load_tool_calling_agent
    from agent_tools import CodeExecutorTool, set_default_sandbox
    from agent_permissions import filter_tools
    AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()

    set_default_sandbox(sandbox)
    raw_tools = [
        CodeExecutorTool(sandbox=sandbox),
        *build_propose_tool_list(sandbox),
    ]
    tools = filter_tools(raw_tools, get_settings().tools_allowed)
    return AgentExecutor(
        agent=create_tool_calling_agent(get_llm(), tools, _build_prompt()),
        tools=tools,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=8,
    )


@app.post(
    "/debug/propose",
    response_model=ProposeResponse,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    dependencies=[Depends(require_auth)],
)
async def debug_propose_endpoint(
    request: ProposeRequest,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
) -> ProposeResponse:
    """Run the debugging agent in propose mode and return the diffs.

    The agent's write tools compute their changes but never touch
    disk. We return the list of ``ProposedChange`` records so the
    caller can show a diff to the user. To actually apply the
    changes, the caller must POST them to ``/debug/apply``.

    Note: the agent's full tool result strings are NOT returned —
    only the structured diffs. This keeps the response small and
    gives the client a stable contract.
    """
    from agent_tools import PathSandbox

    request_id = x_request_id or uuid4().hex
    with correlation_context(request_id):
        s = get_settings()
        logger.info("debug propose: file_path=%s model=%s", request.file_path, s.model)

        sandbox = PathSandbox(root=s.workspace_root)
        start_proposal(sandbox)
        try:
            agent = _build_propose_agent(sandbox)
            try:
                result: Dict[str, Any] = await asyncio.to_thread(
                    agent.invoke,
                    {"input": f"Debug the python script at {request.file_path}"},
                )
            except SandboxViolation as exc:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=ErrorResponse(
                        code="sandbox_violation",
                        message=str(exc),
                        request_id=request_id,
                    ).model_dump(),
                ) from exc
            except Exception as exc:  # noqa: BLE001
                logger.exception("Propose agent failed")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=ErrorResponse(
                        code="agent_runtime_error",
                        message="Agent failed to complete",
                        detail=str(exc),
                        request_id=request_id,
                    ).model_dump(),
                ) from exc
        finally:
            changes = end_proposal()

        summary = result.get("output") or "No output from agent"
        wire_changes = [
            ProposedChangeWire(
                change_id=c.change_id,
                file_path=c.file_path,
                diff=c.diff,
                old_content=c.old_content,
                new_content=c.new_content,
                tool=c.tool,
            )
            for c in changes
        ]
        return ProposeResponse(
            request_id=request_id,
            changes=wire_changes,
            summary=summary,
        )


@app.post(
    "/debug/apply",
    response_model=ApplyResponse,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
    dependencies=[Depends(require_auth)],
)
async def debug_apply_endpoint(
    request: _ApplyRequest,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
) -> ApplyResponse:
    """Apply a set of proposed changes from a prior /debug/propose.

    Each change is applied independently. If a change's
    ``expected_old_content`` is set, the server verifies the file
    still matches before writing — if it doesn't, the change is
    rejected (the file changed since propose). Rejected changes
    don't block other changes; the response lists which ones
    succeeded and which were refused.
    """
    from agent_tools import PathSandbox

    request_id = x_request_id or uuid4().hex
    with correlation_context(request_id):
        s = get_settings()
        sandbox = PathSandbox(root=s.workspace_root)
        logger.info(
            "debug apply: %d change(s) workspace=%s",
            len(request.changes), s.workspace_root,
        )
        applied, rejected = apply_changes(sandbox, request.changes)
        return ApplyResponse(applied=applied, rejected=rejected)


# ---------------------------------------------------------------------------
# Streaming variant
# ---------------------------------------------------------------------------
# ``server_stream`` adds /debug/stream and /debug/{job_id}/cancel. It
# is mounted on the same app so the two endpoints share auth, settings,
# and middleware.
from server_stream import router as stream_router  # noqa: E402

app.include_router(stream_router)


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("server:app", host=s.bind_host, port=s.bind_port, reload=False)
