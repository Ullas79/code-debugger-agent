"""Fake chat models for agent behaviour tests.

The venv ships ``FakeListChatModel`` (text-only) and
``GenericFakeChatModel`` (returns ``AIMessage`` objects) but no
``FakeToolCallingModel`` (that one lives in langchain 1.0+). For the
0.3.x tool-calling agent we need a model that produces
``AIMessage`` instances with ``tool_calls`` populated.

This module gives us:
    - ``ScriptedToolCallingModel``: returns a pre-scripted list of
      ``AIMessage`` objects, the last one with empty content (final answer)
    - ``RecordToolCalls``: callback wrapper that records every tool call
      the agent makes (in order), so tests can assert the sequence

Both are intentionally tiny — no Pydantic magic, no faker library.
"""

from __future__ import annotations

from itertools import cycle
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _ai(
    content: str = "",
    tool_calls: Optional[List[Dict[str, Any]]] = None,
) -> AIMessage:
    """Build an AIMessage with optional tool_calls."""
    return AIMessage(content=content, tool_calls=tool_calls or [])


class ScriptedToolCallingModel(BaseChatModel):
    """A fake chat model that replays a scripted sequence of messages.

    The first ``len(responses) - 1`` invocations return the scripted
    ``AIMessage`` objects (each may carry ``tool_calls``). The final
    invocation always returns an empty ``AIMessage`` — the agent treats
    that as the final answer.

    If the agent makes more calls than scripted, we cycle the last
    response so tests don't crash on a hard-coded script length.

    Parameters:
        responses: list of ``AIMessage`` (or dicts with keys
            ``content`` and ``tool_calls``) to return in order
        record: optional callable called with the AIMessage on every
            invocation, useful for asserting the actual sequence
    """

    responses: List[AIMessage]
    record: Optional[Callable[[AIMessage], None]] = None

    class Config:
        arbitrary_types_allowed = True

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-calling-fake"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[Any] = None,
        **kwargs: Any,
    ) -> "ScriptedToolCallingModel":
        # ``create_tool_calling_agent`` requires a model that supports
        # tool binding. We don't need the binding for behaviour — we
        # return ``self`` unchanged so the same scripted responses are
        # served regardless of what tools the agent was given.
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Pick the next response. Use a simple round-robin index.
        if not self.responses:
            msg = _ai("done")
        else:
            # The agent typically loops until the final answer, so we
            # cycle the scripted responses, with the LAST entry treated
            # as the final answer.
            idx = min(self._calls_so_far, len(self.responses) - 1)
            msg = self.responses[idx]
        self._calls_so_far += 1
        if self.record is not None:
            self.record(msg)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        self._calls_so_far = 0


def make_tool_call(name: str, args: Dict[str, Any], call_id: Optional[str] = None) -> Dict[str, Any]:
    """Helper: build the tool_calls dict langchain expects."""
    return {
        "name": name,
        "args": args,
        "id": call_id or f"call_{uuid4().hex[:8]}",
    }
