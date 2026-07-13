"""Tests for the /debug/propose and /debug/apply endpoints.

The propose/apply flow lets the user review a diff before the
agent writes to disk. We test the tool collectors and the HTTP
endpoints in isolation — no real LLM.
"""

from __future__ import annotations

from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from agent_propose import (
    ApplyRequest,
    ProposedChangeOut,
    apply_changes,
    build_propose_tool_list,
    end_proposal,
    start_proposal,
)
from agent_tools import PathSandbox
from main import get_settings


@pytest.fixture()
def client(monkeypatch, tmp_path) -> Iterator[TestClient]:
    monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
    get_settings.cache_clear()

    from server import app

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Propose tool collectors
# ---------------------------------------------------------------------------
class TestProposeTools:
    def test_propose_file_writer_records_change(self, tmp_path):
        (tmp_path / "x.py").write_text("old = 1\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        start_proposal(sandbox)
        try:
            tools = build_propose_tool_list(sandbox)
            writer = next(t for t in tools if t.name == "FileWriter")
            result = writer._run(path="x.py", content="new = 2\n")
        finally:
            changes = end_proposal()

        # The original file is unchanged.
        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "old = 1\n"
        # We collected one change.
        assert len(changes) == 1
        c = changes[0]
        assert c.file_path == "x.py"
        assert c.tool == "FileWriter"
        assert c.old_content == "old = 1\n"
        assert c.new_content == "new = 2\n"
        assert "---" in c.diff
        # The tool result mentions "PROPOSED".
        assert "PROPOSED" in result

    def test_propose_patch_records_change(self, tmp_path):
        (tmp_path / "x.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        start_proposal(sandbox)
        try:
            tools = build_propose_tool_list(sandbox)
            patch = next(t for t in tools if t.name == "PatchTool")
            result = patch._run(
                path="x.py",
                edits=[{"action": "replace", "start_line": 2, "end_line": 2, "new_text": "REPLACED\n"}],
            )
        finally:
            changes = end_proposal()

        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "line1\nline2\nline3\n"
        assert len(changes) == 1
        c = changes[0]
        assert c.tool == "PatchTool"
        assert c.new_content == "line1\nREPLACED\nline3\n"
        assert "PROPOSED" in result

    def test_propose_rename_records_change(self, tmp_path):
        (tmp_path / "x.py").write_text("foo = 1\nbar = foo\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        start_proposal(sandbox)
        try:
            tools = build_propose_tool_list(sandbox)
            rename = next(t for t in tools if t.name == "RenameTool")
            result = rename._run(old_name="foo", new_name="baz")
        finally:
            changes = end_proposal()

        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "foo = 1\nbar = foo\n"
        assert len(changes) == 1
        c = changes[0]
        assert c.tool == "RenameTool"
        assert c.new_content == "baz = 1\nbar = baz\n"
        assert "PROPOSED" in result

    def test_propose_without_active_context_writes_normally(self, tmp_path):
        """If propose() wasn't called, the tools fall back to the
        real implementation (no collector active).
        """
        (tmp_path / "x.py").write_text("old\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        # No start_proposal call.
        tools = build_propose_tool_list(sandbox)
        writer = next(t for t in tools if t.name == "FileWriter")
        writer._run(path="x.py", content="new\n")
        # File was actually written.
        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "new\n"

    def test_propose_no_changes_returns_empty(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        start_proposal(sandbox)
        changes = end_proposal()
        assert changes == []

    def test_propose_assigns_unique_change_ids(self, tmp_path):
        (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("b = 1\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        start_proposal(sandbox)
        try:
            tools = build_propose_tool_list(sandbox)
            writer = next(t for t in tools if t.name == "FileWriter")
            writer._run(path="a.py", content="a = 2\n")
            writer._run(path="b.py", content="b = 2\n")
        finally:
            changes = end_proposal()
        assert [c.change_id for c in changes] == ["c1", "c2"]


# ---------------------------------------------------------------------------
# apply_changes
# ---------------------------------------------------------------------------
class TestApplyChanges:
    def test_applies_valid_changes(self, tmp_path):
        (tmp_path / "x.py").write_text("old\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        changes = [
            ProposedChangeOut(file_path="x.py", new_content="new\n", expected_old_content="old\n")
        ]
        applied, rejected = apply_changes(sandbox, changes)
        assert applied == ["x.py"]
        assert rejected == []
        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "new\n"

    def test_rejects_when_file_changed(self, tmp_path):
        (tmp_path / "x.py").write_text("current\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        # Client thinks the file is "old" but it's actually "current".
        changes = [
            ProposedChangeOut(file_path="x.py", new_content="new\n", expected_old_content="old\n")
        ]
        applied, rejected = apply_changes(sandbox, changes)
        assert applied == []
        assert len(rejected) == 1
        assert rejected[0]["file_path"] == "x.py"
        assert "changed" in rejected[0]["reason"].lower()
        # File is unchanged.
        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "current\n"

    def test_applies_without_verification(self, tmp_path):
        (tmp_path / "x.py").write_text("current\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        changes = [ProposedChangeOut(file_path="x.py", new_content="new\n")]
        applied, rejected = apply_changes(sandbox, changes)
        assert applied == ["x.py"]
        assert rejected == []

    def test_rejects_sandbox_violation(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        changes = [ProposedChangeOut(file_path="../escape.py", new_content="x")]
        applied, rejected = apply_changes(sandbox, changes)
        assert applied == []
        assert len(rejected) == 1
        assert "escape" in rejected[0]["reason"].lower() or "outside" in rejected[0]["reason"].lower()

    def test_continues_after_rejection(self, tmp_path):
        (tmp_path / "a.py").write_text("a\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("b\n", encoding="utf-8")
        sandbox = PathSandbox(root=str(tmp_path))
        changes = [
            ProposedChangeOut(file_path="../bad.py", new_content="x"),
            ProposedChangeOut(file_path="a.py", new_content="A\n"),
            ProposedChangeOut(file_path="b.py", new_content="B\n"),
        ]
        applied, rejected = apply_changes(sandbox, changes)
        assert applied == ["a.py", "b.py"]
        assert len(rejected) == 1
        assert rejected[0]["file_path"] == "../bad.py"
        assert (tmp_path / "a.py").read_text(encoding="utf-8") == "A\n"
        assert (tmp_path / "b.py").read_text(encoding="utf-8") == "B\n"

    def test_creates_parent_directories(self, tmp_path):
        sandbox = PathSandbox(root=str(tmp_path))
        changes = [ProposedChangeOut(file_path="new/dir/x.py", new_content="x\n")]
        applied, rejected = apply_changes(sandbox, changes)
        assert applied == ["new/dir/x.py"]
        assert (tmp_path / "new" / "dir" / "x.py").read_text(encoding="utf-8") == "x\n"


# ---------------------------------------------------------------------------
# /debug/apply endpoint
# ---------------------------------------------------------------------------
class TestApplyEndpoint:
    def test_apply_writes_files(
        self, client: TestClient, tmp_path, monkeypatch
    ):
        (tmp_path / "x.py").write_text("old\n", encoding="utf-8")
        r = client.post(
            "/debug/apply",
            json={
                "changes": [
                    {"file_path": "x.py", "new_content": "new\n", "expected_old_content": "old\n"}
                ]
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["applied"] == ["x.py"]
        assert body["rejected"] == []
        assert (tmp_path / "x.py").read_text(encoding="utf-8") == "new\n"

    def test_apply_rejects_stale_change(
        self, client: TestClient, tmp_path, monkeypatch
    ):
        (tmp_path / "x.py").write_text("current\n", encoding="utf-8")
        r = client.post(
            "/debug/apply",
            json={
                "changes": [
                    {"file_path": "x.py", "new_content": "new\n", "expected_old_content": "stale\n"}
                ]
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["applied"] == []
        assert len(body["rejected"]) == 1

    def test_apply_rejects_sandbox_violation(
        self, client: TestClient, tmp_path, monkeypatch
    ):
        r = client.post(
            "/debug/apply",
            json={
                "changes": [
                    {"file_path": "../escape.py", "new_content": "x"}
                ]
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["applied"] == []
        assert len(body["rejected"]) == 1

    def test_apply_requires_auth(self, monkeypatch, tmp_path):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
        monkeypatch.setenv("ASSISTANT_AUTH_TOKEN", "tok")
        monkeypatch.setenv("AGENT_DISABLE_LLM_PROBE", "1")
        get_settings.cache_clear()

        from server import app

        with TestClient(app) as c:
            r = c.post(
                "/debug/apply",
                json={"changes": [{"file_path": "x.py", "new_content": "y"}]},
            )
        assert r.status_code == 401
