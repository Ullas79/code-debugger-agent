"""Per-tool permissions: server-side whitelist for the agent's tool set.

The extension sends a per-workspace ``tools.allowed`` setting to the
server. The server enforces it: any tool not in the whitelist is
silently dropped before the agent runs. This is defence in depth —
the user can disable ``FileWriter`` from the UI and the server will
not pass it to the agent even if a prompt injection tries to use it.

How it works:

  - ``AGENT_TOOLS_ALLOWED`` env var: comma-separated whitelist of
    tool names. Empty / unset means "all tools allowed".
  - ``filter_tools(tools, allowed)``: returns a new list containing
    only the tools whose ``name`` is in ``allowed``. If ``allowed``
    is empty, the input list is returned unchanged.
  - The filter logs a warning for every dropped tool so an operator
    can see what was removed (and why the agent might be confused).

Why not raise an error on disallowed tools? The agent might still
be useful with fewer tools (e.g. "explain this code" only needs
``FileReader``). We degrade gracefully.
"""

from __future__ import annotations

import logging
from typing import Iterable, List

from langchain.tools import BaseTool

logger = logging.getLogger("agent.permissions")


def filter_tools(tools: Iterable[BaseTool], allowed: List[str]) -> List[BaseTool]:
    """Return a new list of tools filtered by the whitelist.

    Args:
        tools: the full tool list the agent could use.
        allowed: tool names the user has approved. Empty list = no
            filtering (all tools allowed). An explicit name that
            doesn't match any tool is silently ignored — better than
            raising on a typo in the extension settings.

    Returns:
        A list of tools whose ``name`` is in ``allowed``. If
        ``allowed`` is empty, the input iterable is returned
        unchanged (typed as ``list``).
    """
    tool_list = list(tools)
    if not allowed:
        return tool_list
    allowed_set = set(allowed)
    kept: List[BaseTool] = []
    for t in tool_list:
        if t.name in allowed_set:
            kept.append(t)
        else:
            logger.info(
                "Tool %r dropped by permissions whitelist (allowed=%s)",
                t.name, sorted(allowed_set),
            )
    return kept


__all__ = ["filter_tools"]
