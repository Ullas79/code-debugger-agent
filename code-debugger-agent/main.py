"""LangChain agent factory for the debugging assistant.

This module owns the LLM client and the tool list. ``server.py`` imports
:func:`create_debugging_agent` to build an agent per request, but the
underlying ``ChatOpenAI`` client is a module-level singleton — so we
share an HTTP connection pool across requests instead of opening a new
one on every call.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import List, Optional

from dotenv import load_dotenv
# ``langchain.agents`` changed shape in langchain 1.x. We import
# lazily inside :func:`create_debugging_agent` so the rest of this
# module (Settings, ``build_tool_list``, ``get_llm``) can still be
# imported in environments where the new API isn't available.
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from agent_tools import (
    CodeExecutorTool,
    FileReaderTool,
    FileWriterTool,
    PatchTool,
    RenameTool,
    PathSandbox,
    set_default_sandbox,
)

# Load .env once at import time. The server can override anything here
# with real environment variables (e.g. in CI / Docker).
load_dotenv()

logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class Settings:
    """Runtime configuration. Read from env on each attribute access.

    Why not a frozen dataclass: env vars are how users (and tests)
    configure the server at runtime, and we want ``setenv`` in
    ``conftest.py`` to take effect immediately without re-importing
    the module. Each attribute is a property that calls ``os.getenv``.
    """

    @property
    def provider(self) -> str:
        return os.getenv("AGENT_PROVIDER", "openai_compatible")

    @property
    def model(self) -> str:
        return os.getenv("AGENT_MODEL", "mistralai/mistral-7b-instruct:free")

    @property
    def api_key(self) -> Optional[str]:
        return os.getenv("OPENROUTER_API_KEY")

    @property
    def base_url(self) -> str:
        return os.getenv("AGENT_BASE_URL", "https://openrouter.ai/api/v1")

    @property
    def temperature(self) -> float:
        return float(os.getenv("AGENT_TEMPERATURE", "0"))

    @property
    def workspace_root(self) -> str:
        return os.getenv("AGENT_WORKSPACE_ROOT", os.getcwd())

    @property
    def auth_token(self) -> Optional[str]:
        return os.getenv("ASSISTANT_AUTH_TOKEN")

    @property
    def bind_host(self) -> str:
        return os.getenv("ASSISTANT_HOST", "127.0.0.1")

    @property
    def bind_port(self) -> int:
        return int(os.getenv("ASSISTANT_PORT", "8000"))

    @property
    def tools_allowed(self) -> List[str]:
        """Comma-separated list of tool names the agent is allowed to use.

        Defence in depth: the extension surfaces a UI toggle for which
        tools the user wants to enable, and the server enforces that
        whitelist on every agent invocation. An empty string or
        unset value means "all tools allowed" (the default).

        Tool names match the ``name`` attribute on each ``BaseTool``
        subclass: ``CodeExecutor``, ``FileReader``, ``FileWriter``,
        ``PatchTool``, ``RenameTool``.
        """
        raw = os.getenv("AGENT_TOOLS_ALLOWED", "")
        return [t.strip() for t in raw.split(",") if t.strip()]

    def require_api_key(self) -> str:
        """Fail fast if the LLM API key is missing. Returns the key."""
        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Export it in your shell or add it to .env."
            )
        return self.api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# ---------------------------------------------------------------------------
# LLM client (singleton)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Return a shared LLM client.

    Singleton: built once per process, reused across requests. This lets
    the underlying ``httpx.AsyncClient`` pool connections to the provider.
    """
    s = get_settings()
    s.require_api_key()
    if s.provider == "openai_compatible":
        return ChatOpenAI(
            model=s.model,
            api_key=s.api_key,
            base_url=s.base_url,
            temperature=s.temperature,
        )
    raise NotImplementedError(f"Unknown AGENT_PROVIDER: {s.provider}")


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert Python debugging assistant. Your goal is to find and fix a bug in a Python script.
You have access to tools for reading, writing, executing, and patching files inside a workspace.
When asked to debug a file:
  1. Read it to understand the code.
  2. Execute it to see any errors.
  3. Analyse the error and propose a minimal fix.
  4. Apply the fix using the patch or write tools.
  5. Re-execute to verify.
Return the complete corrected code when done. Never write or read outside the workspace.
"""


def _build_prompt() -> ChatPromptTemplate:
    """Construct the chat prompt the tool-calling agent expects.

    The tool-calling agent requires:
      - a system message
      - a ``chat_history`` placeholder
      - a ``HumanMessage`` slot (filled by ``agent_executor.invoke``)
      - an ``agent_scratchpad`` placeholder for tool observations
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )


def build_tool_list() -> list:
    """Construct the tool list the agent will see.

    Tools share a single ``PathSandbox`` rooted at the configured
    workspace, so they all enforce the same allowlist.
    """
    sandbox = PathSandbox(root=get_settings().workspace_root)
    return [
        CodeExecutorTool(sandbox=sandbox),
        FileReaderTool(sandbox=sandbox),
        FileWriterTool(sandbox=sandbox),
        PatchTool(sandbox=sandbox),
        RenameTool(sandbox=sandbox),
    ]


def create_debugging_agent(file_path: Optional[str] = None):  # noqa: D401
    """Build a LangChain agent executor for the configured workspace.

    ``file_path`` is accepted for API compatibility (the original
    implementation took it as a positional arg) but is no longer used to
    pin a single file — the agent reads any path the user gives it,
    subject to the workspace allowlist.
    """
    # Make the default sandbox match this agent's workspace, so any tool
    # that falls back to ``get_default_sandbox()`` also uses the right root.
    sandbox = PathSandbox(root=get_settings().workspace_root)
    set_default_sandbox(sandbox)

    llm = get_llm()
    raw_tools = build_tool_list()
    # Defence in depth: server-side enforcement of the tool whitelist.
    # If ``AGENT_TOOLS_ALLOWED`` is empty, this is a no-op.
    from agent_permissions import filter_tools
    tools = filter_tools(raw_tools, get_settings().tools_allowed)

    logger.info(
        "Creating debugging agent (model=%s, workspace=%s, tools=%d)",
        get_settings().model,
        get_settings().workspace_root,
        len(tools),
    )

    # Lazy import: ``langchain.agents`` is unavailable in langchain 1.x.
    # The new tool-calling helpers live elsewhere; importing them here
    # means the rest of the module still loads on the new API. If the
    # import fails, we surface a clear error so the operator can pin
    # ``langchain<1`` or install ``langchain-classic``.
    AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()

    return AgentExecutor(
        agent=create_tool_calling_agent(llm, tools, _build_prompt()),
        tools=tools,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=8,
    )


__all__ = [
    "Settings",
    "get_settings",
    "get_llm",
    "build_tool_list",
    "create_debugging_agent",
    "load_tool_calling_agent",
]


# ---------------------------------------------------------------------------
# langchain compatibility shim
# ---------------------------------------------------------------------------
def load_tool_calling_agent():
    """Import the tool-calling agent helpers from langchain, with a clear error.

    Why this lives here: ``langchain.agents`` was removed in langchain 1.x
    and the helpers moved to ``langchain-classic``. Many places in this
    codebase (server, tests) need those symbols, so we centralise the
    import + error message rather than repeating the try/except everywhere.
    Returns a 2-tuple ``(AgentExecutor, create_tool_calling_agent)``.

    Tries, in order:
      1. ``langchain.agents`` (langchain<1; original location)
      2. ``langchain_classic.agents`` (the official split-out package)
    """
    try:
        from langchain.agents import (  # type: ignore
            AgentExecutor,
            create_tool_calling_agent,
        )
        return AgentExecutor, create_tool_calling_agent
    except ImportError:
        pass

    try:
        from langchain_classic.agents import (  # type: ignore
            AgentExecutor,
            create_tool_calling_agent,
        )
        return AgentExecutor, create_tool_calling_agent
    except ImportError as exc:  # pragma: no cover - depends on langchain version
        raise RuntimeError(
            "The tool-calling agent API is missing. On langchain 1.x, install "
            "'langchain-classic' (pip install langchain-classic) or pin "
            "'langchain<1' in your environment. "
            f"Underlying error: {exc}"
        ) from exc
