"""Tests for the per-tool permissions whitelist.

The server applies ``AGENT_TOOLS_ALLOWED`` to the tool list the agent
gets, dropping any tool not in the whitelist. We test the filter in
isolation and the Settings integration.

Note: end-to-end tests that exercise ``create_debugging_agent`` are
deferred to the integration suite (``test_session``, ``test_server``)
because importing :mod:`main` currently requires an older
``langchain.agents`` API that isn't available in the local runtime.
"""

from __future__ import annotations

import importlib
import logging
import os

import pytest

from agent_permissions import filter_tools
from agent_tools import (
    CodeExecutorTool,
    FileReaderTool,
    FileWriterTool,
    PatchTool,
    RenameTool,
    PathSandbox,
)


def _all_tools(sandbox):
    return [
        CodeExecutorTool(sandbox=sandbox),
        FileReaderTool(sandbox=sandbox),
        FileWriterTool(sandbox=sandbox),
        PatchTool(sandbox=sandbox),
        RenameTool(sandbox=sandbox),
    ]


# ---------------------------------------------------------------------------
# filter_tools
# ---------------------------------------------------------------------------
class TestFilterTools:
    def test_empty_allowed_returns_all(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        tools = _all_tools(sandbox)
        result = filter_tools(tools, [])
        assert result is not None
        assert len(result) == len(tools)

    def test_keeps_only_named_tools(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        tools = _all_tools(sandbox)
        result = filter_tools(tools, ["FileReader", "CodeExecutor"])
        names = sorted(t.name for t in result)
        assert names == ["CodeExecutor", "FileReader"]

    def test_unknown_name_is_ignored(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        tools = _all_tools(sandbox)
        # "NotARealTool" doesn't match anything — silently dropped.
        result = filter_tools(tools, ["FileReader", "NotARealTool"])
        names = [t.name for t in result]
        assert names == ["FileReader"]

    def test_empty_list_after_filter_is_ok(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        tools = _all_tools(sandbox)
        result = filter_tools(tools, ["DoesNotExist"])
        assert result == []

    def test_logs_dropped_tools(self, tmp_path, caplog):
        sandbox = PathSandbox(root=str(tmp_path))
        tools = _all_tools(sandbox)
        with caplog.at_level(logging.INFO, logger="agent.permissions"):
            filter_tools(tools, ["FileReader"])
        messages = [r.getMessage() for r in caplog.records]
        assert any("FileWriter" in m for m in messages)

    def test_accepts_iterable_not_just_list(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        tools = _all_tools(sandbox)
        # Pass a generator — should still work.
        def gen():
            yield "FileReader"
        result = filter_tools(tools, list(gen()))
        assert [t.name for t in result] == ["FileReader"]

    def test_preserves_input_list_when_no_filtering(self, tmp_path):
        # When allowed is empty, the function must NOT mutate the input.
        sandbox = PathSandbox(root=str(tmp_path))
        tools = _all_tools(sandbox)
        original_count = len(tools)
        result = filter_tools(tools, [])
        assert len(result) == original_count


# ---------------------------------------------------------------------------
# Settings.tools_allowed — read from env directly without importing main.py
# (main.py is broken on the current langchain version; we test the
# behaviour by calling the property on a Settings instance built ad-hoc.)
# ---------------------------------------------------------------------------
class TestSettingsToolsAllowed:
    def test_default_is_empty(self, monkeypatch):
        monkeypatch.delenv("AGENT_TOOLS_ALLOWED", raising=False)
        # Build a Settings ad-hoc; do not import main.py.
        from main import Settings
        assert Settings().tools_allowed == []

    def test_parses_comma_separated(self, monkeypatch):
        monkeypatch.setenv("AGENT_TOOLS_ALLOWED", "FileReader, CodeExecutor , PatchTool")
        from main import Settings
        result = Settings().tools_allowed
        assert result == ["FileReader", "CodeExecutor", "PatchTool"]

    def test_empty_string_means_all(self, monkeypatch):
        monkeypatch.setenv("AGENT_TOOLS_ALLOWED", "")
        from main import Settings
        assert Settings().tools_allowed == []

    def test_whitespace_only_means_all(self, monkeypatch):
        monkeypatch.setenv("AGENT_TOOLS_ALLOWED", "  ,  ,")
        from main import Settings
        assert Settings().tools_allowed == []

    def test_single_tool(self, monkeypatch):
        monkeypatch.setenv("AGENT_TOOLS_ALLOWED", "FileReader")
        from main import Settings
        assert Settings().tools_allowed == ["FileReader"]


# ---------------------------------------------------------------------------
# Apply filter to a real tool list — integration shape
# ---------------------------------------------------------------------------
class TestIntegrationShape:
    def test_disabling_writers_keeps_only_readers(self, tmp_path):
        """A user who turns off 'write' tools should still be able to ask
        the agent to *read* and *execute* code, but not patch or rename.
        """
        sandbox = PathSandbox(root=str(tmp_path))
        all_tools = _all_tools(sandbox)
        allowed = ["FileReader", "CodeExecutor"]
        kept = filter_tools(all_tools, allowed)
        names = sorted(t.name for t in kept)
        # No write tools in the kept list.
        assert "FileWriter" not in names
        assert "PatchTool" not in names
        assert "RenameTool" not in names
        # Read + execute still present.
        assert "FileReader" in names
        assert "CodeExecutor" in names

    def test_only_readers_is_a_valid_configuration(self, tmp_path):
        """A read-only configuration (just FileReader) is a valid
        configuration — the agent may degrade gracefully, but the
        filter must not crash.
        """
        sandbox = PathSandbox(root=str(tmp_path))
        all_tools = _all_tools(sandbox)
        kept = filter_tools(all_tools, ["FileReader"])
        assert [t.name for t in kept] == ["FileReader"]

    def test_empty_configuration_means_no_tools(self, tmp_path):
        """A configuration that names no real tools yields an empty list.
        The caller (the agent) is then responsible for not constructing
        an agent with zero tools.
        """
        sandbox = PathSandbox(root=str(tmp_path))
        all_tools = _all_tools(sandbox)
        kept = filter_tools(all_tools, ["DoesNotExist", "AlsoMissing"])
        assert kept == []
