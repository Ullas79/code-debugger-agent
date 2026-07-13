"""Streaming debug endpoint.

The non-streaming ``/debug`` endpoint (defined in ``server.py``) is kept
for backward compatibility — it still returns the full response in one
shot, which is useful for CLI clients and for the test suite.

This module adds the streaming variant at ``/debug/stream``:

    POST /debug/stream
        → ``text/event-stream`` (Server-Sent Events)
        → First event: ``{"event": "started", "job_id": "..."}``
        → Intermediate events: ``token``, ``tool_call``, ``tool_result``
        → Final event: ``{"event": "final", "corrected_code": "..."}``
        → On error: ``{"event": "error", "code": "...", "message": "..."}``

Job IDs are also registered in a shared ``_JobRegistry`` so the
``/debug/{job_id}/cancel`` endpoint can stop a running agent.

Why not the simpler "return job_id, then client subscribes" pattern?
A single SSE endpoint means the client doesn't have to poll, and
there's no race between "the job is registered" and "the client tries
to subscribe". Tradeoff: the request must stay open. Clients that
want a fire-and-forget job can use the non-streaming ``/debug`` and
just call ``/debug/{job_id}/cancel`` later if the id was returned.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
from typing import Any, AsyncIterator, Dict, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from main import create_debugging_agent
from server import (
    DebugRequest,
    ErrorResponse,
    Settings,
    correlation_context,
    get_request_id,
    get_settings,
    require_auth,
)

logger = logging.getLogger("server.stream")

# Job registry: job_id -> asyncio.Event (cancelled when set)
# asyncio.Event is asyncio-safe; we use it from a single task at a time
# (the SSE handler), so plain dict access is fine.
_jobs: Dict[str, asyncio.Event] = {}
_jobs_lock = asyncio.Lock()


async def register_job(job_id: str) -> asyncio.Event:
    async with _jobs_lock:
        evt = asyncio.Event()
        _jobs[job_id] = evt
        return evt


async def unregister_job(job_id: str) -> None:
    async with _jobs_lock:
        _jobs.pop(job_id, None)


async def cancel_job(job_id: str) -> bool:
    async with _jobs_lock:
        evt = _jobs.get(job_id)
        if evt is None:
            return False
        evt.set()
        return True


# ---------------------------------------------------------------------------
# SSE event formatting
# ---------------------------------------------------------------------------
def sse(event: str, data: Dict[str, Any]) -> str:
    """Format one SSE event.

    Each event is a single ``data:`` line carrying JSON, terminated by
    two newlines (per the SSE spec). We use ``json.dumps`` so the
    client can ``JSON.parse`` each chunk.
    """
    payload = {"event": event, **data}
    return f"data: {json.dumps(payload, default=str)}\n\n"


# ---------------------------------------------------------------------------
# Stream generator
# ---------------------------------------------------------------------------
class StreamDebugRequest(DebugRequest):
    """Same as DebugRequest, kept separate so the route handlers can
    diverge later (e.g. SSE-only fields) without breaking the
    non-streaming endpoint.
    """


async def _stream_agent(
    request: StreamDebugRequest,
    request_id: str,
    cancel_event: asyncio.Event,
) -> AsyncIterator[str]:
    """Generate SSE events from a running agent.

    Yields:
        ``started`` → ``tool_call`` (per tool invocation) → ``tool_result``
        → ``final`` (with the corrected code) → DONE.
    """
    yield sse("started", {"job_id": request_id, "request_id": request_id})

    s = get_settings()
    logger.info("debug stream: file_path=%s model=%s", request.file_path, s.model)

    try:
        agent_executor = create_debugging_agent(request.file_path)
    except RuntimeError as exc:
        logger.exception("Failed to create agent")
        yield sse("error", {"code": "agent_init_failed", "message": str(exc)})
        return

    final_output: Optional[str] = None
    input_payload: Dict[str, Any] = {"input": f"Debug the python script at {request.file_path}"}

    try:
        async for event in agent_executor.astream_events(input_payload, version="v2"):
            # Cooperative cancellation: if the event is set, stop
            # iterating. We don't try to abort mid-tool-call because
            # we don't have a way to interrupt the tool itself; the
            # next event loop turn we exit cleanly.
            if cancel_event.is_set():
                logger.info("debug stream cancelled: job_id=%s", request_id)
                yield sse("cancelled", {"request_id": request_id})
                return

            ev_type = event.get("event", "")
            ev_name = event.get("name", "")
            ev_data = event.get("data", {})

            if ev_type == "on_chat_model_stream" and ev_name != "ToolsAgentOutputParser":
                # LLM token. chunk is an AIMessageChunk.
                chunk = ev_data.get("chunk")
                if chunk is not None:
                    token = getattr(chunk, "content", "")
                    if token:
                        yield sse("token", {"content": token, "request_id": request_id})

            elif ev_type == "on_tool_start":
                # Tool invocation about to start. ev_name is the tool class name.
                tool_input = ev_data.get("input", {})
                yield sse("tool_call", {
                    "tool": ev_name,
                    "input": tool_input,
                    "request_id": request_id,
                })

            elif ev_type == "on_tool_end":
                # Tool finished. ``output`` is the tool's return value (a string here).
                tool_output = ev_data.get("output")
                yield sse("tool_result", {
                    "tool": ev_name,
                    "output": str(tool_output) if tool_output is not None else "",
                    "request_id": request_id,
                })

            elif ev_type == "on_chain_end" and ev_name == "AgentExecutor":
                # The agent's final answer.
                output = ev_data.get("output", {})
                if isinstance(output, dict):
                    final_output = output.get("output") or output.get("corrected_code")
                else:
                    final_output = str(output)
                # Don't break — let the loop drain, but mark the final.
                # We don't yield yet because the AgentExecutor's own
                # ``on_chain_stream`` may emit a final chunk too.

        if final_output is None:
            final_output = "No output from agent"
        yield sse("final", {"corrected_code": final_output, "request_id": request_id})

    except asyncio.CancelledError:
        logger.info("debug stream cancelled (CancelledError): job_id=%s", request_id)
        yield sse("cancelled", {"request_id": request_id})
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Agent stream failed")
        yield sse("error", {
            "code": "agent_runtime_error",
            "message": "Agent failed to complete",
            "detail": str(exc),
            "request_id": request_id,
        })


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
router = APIRouter()


@router.post(
    "/debug/stream",
    responses={401: {"model": ErrorResponse}},
    dependencies=[Depends(require_auth)],
)
async def debug_stream(
    request: StreamDebugRequest,
    x_request_id: Optional[str] = Header(default=None, alias="X-Request-ID"),
) -> StreamingResponse:
    """Stream a debug run as Server-Sent Events.

    The first event is ``started`` and includes the ``job_id`` (= the
    request id). Clients can then call ``POST /debug/{job_id}/cancel``
    to stop the run.
    """
    job_id = x_request_id or uuid4().hex
    cancel_event = await register_job(job_id)

    async def event_source() -> AsyncIterator[str]:
        try:
            with correlation_context(job_id):
                # ``keepalive`` ping every 15s so the client knows the
                # connection is alive even during long LLM calls.
                last_ping = time.monotonic()
                # We have to interleave the agent stream with keepalive
                # pings. The simplest correct approach is a small
                # consumer task that the event source awaits.
                queue: asyncio.Queue = asyncio.Queue(maxsize=64)

                async def producer() -> None:
                    try:
                        async for ev in _stream_agent(request, job_id, cancel_event):
                            await queue.put(ev)
                    finally:
                        await queue.put(None)  # sentinel

                prod_task = asyncio.create_task(producer())
                try:
                    while True:
                        try:
                            ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                        except asyncio.TimeoutError:
                            if time.monotonic() - last_ping >= 15:
                                yield ": keepalive\n\n"
                                last_ping = time.monotonic()
                            continue
                        if ev is None:
                            break
                        yield ev
                finally:
                    if not prod_task.done():
                        prod_task.cancel()
                        try:
                            await prod_task
                        except (asyncio.CancelledError, Exception):
                            pass
        finally:
            await unregister_job(job_id)

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
            "X-Request-ID": job_id,
        },
    )


@router.post(
    "/debug/{job_id}/cancel",
    dependencies=[Depends(require_auth)],
)
async def cancel_debug(job_id: str) -> Dict[str, str]:
    """Cancel a running /debug/stream job by id.

    Returns 200 with ``{"status": "cancelled"}`` if the job was found
    and signalled. Returns 404 if the job is unknown (already
    completed, or never started).
    """
    cancelled = await cancel_job(job_id)
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ErrorResponse(
                code="job_not_found",
                message=f"No active job with id {job_id}",
                request_id=get_request_id(),
            ).model_dump(),
        )
    return {"status": "cancelled", "job_id": job_id}
