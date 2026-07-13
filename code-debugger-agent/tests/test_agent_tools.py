"""Smoke tests for the file tools.

These don't hit the LLM. They exercise the boundary behaviour of each
tool in ``agent_tools.py`` so we can refactor the internals with
confidence.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_tools import (
    CodeExecutorTool,
    FileReaderTool,
    FileWriterTool,
    PatchTool,
    RenameTool,
    SandboxViolation,
)


@pytest.fixture()
def tools(sandbox):
    return {
        "exec": CodeExecutorTool(sandbox=sandbox),
        "read": FileReaderTool(sandbox=sandbox),
        "write": FileWriterTool(sandbox=sandbox),
        "patch": PatchTool(sandbox=sandbox),
        "rename": RenameTool(sandbox=sandbox),
    }


# Tools now take **kwargs (driven by Pydantic args_schema). Direct
# calls in tests pass the same kwargs the LLM would.
def call(tool, **kwargs):
    return tool._run(**kwargs)


class TestFileReader:
    def test_reads_existing_file(self, tools, workspace: Path):
        target = workspace / "a.py"
        target.write_text("x = 1\n", encoding="utf-8")
        out = tools["read"]._run("a.py")
        assert out == "x = 1\n"

    def test_rejects_path_outside_workspace(self, tools, tmp_path: Path):
        outside = tmp_path.parent / "nope.py"
        out = tools["read"]._run(str(outside))
        assert out.startswith("SandboxViolation:")


class TestFileWriter:
    def test_writes_new_file_with_diff(self, tools, workspace: Path):
        out = call(tools["write"], path="new.py", content="y = 2\n")
        assert "Wrote file" in out
        assert "DIFF" in out
        assert (workspace / "new.py").read_text(encoding="utf-8") == "y = 2\n"

    def test_no_op_when_unchanged(self, tools, workspace: Path):
        target = workspace / "stable.py"
        target.write_text("z = 3\n", encoding="utf-8")
        out = call(tools["write"], path="stable.py", content="z = 3\n")
        assert "No changes required" in out

    def test_creates_backup_by_default(self, tools, workspace: Path):
        target = workspace / "b.py"
        target.write_text("v1\n", encoding="utf-8")
        call(tools["write"], path="b.py", content="v2\n")
        bak = target.with_suffix(".py.bak")
        assert bak.exists()
        assert bak.read_text(encoding="utf-8") == "v1\n"

    def test_rejects_path_outside_workspace(self, tools, tmp_path: Path):
        out = call(
            tools["write"],
            path=str(tmp_path.parent / "evil.py"),
            content="pwned",
        )
        assert out.startswith("SandboxViolation:")

    def test_force_overwrites_unchanged(self, tools, workspace: Path):
        target = workspace / "force.py"
        target.write_text("same\n", encoding="utf-8")
        out = call(tools["write"], path="force.py", content="same\n", force=True)
        assert "Wrote file" in out

    def test_no_backup_when_disabled(self, tools, workspace: Path):
        target = workspace / "nobak.py"
        target.write_text("v1\n", encoding="utf-8")
        call(tools["write"], path="nobak.py", content="v2\n", backup=False)
        bak = target.with_suffix(".py.bak")
        assert not bak.exists()

    def test_creates_parent_directories(self, tools, workspace: Path):
        out = call(tools["write"], path="deep/nested/dir/file.py", content="x\n")
        assert "Wrote file" in out
        assert (workspace / "deep" / "nested" / "dir" / "file.py").exists()


class TestPatchTool:
    def test_preview_only_does_not_write(self, tools, workspace: Path):
        target = workspace / "p.py"
        target.write_text("a\nb\nc\n", encoding="utf-8")
        out = call(
            tools["patch"],
            path="p.py",
            edits=[{"action": "replace", "start_line": 2, "end_line": 2, "new_text": "B\n"}],
            apply=False,
        )
        assert "PREVIEW" in out
        assert target.read_text(encoding="utf-8") == "a\nb\nc\n"

    def test_apply_writes_file(self, tools, workspace: Path):
        target = workspace / "p2.py"
        target.write_text("a\nb\nc\n", encoding="utf-8")
        out = call(
            tools["patch"],
            path="p2.py",
            edits=[{"action": "replace", "start_line": 2, "end_line": 2, "new_text": "B\n"}],
            apply=True,
        )
        assert "APPLIED" in out
        assert target.read_text(encoding="utf-8") == "a\nB\nc\n"

    def test_delete_edits(self, tools, workspace: Path):
        target = workspace / "d.py"
        target.write_text("a\nb\nc\n", encoding="utf-8")
        out = call(
            tools["patch"],
            path="d.py",
            edits=[{"action": "delete", "start_line": 2, "end_line": 2}],
            apply=True,
        )
        assert "APPLIED" in out
        assert target.read_text(encoding="utf-8") == "a\nc\n"

    def test_insert_edits(self, tools, workspace: Path):
        target = workspace / "i.py"
        target.write_text("a\nc\n", encoding="utf-8")
        out = call(
            tools["patch"],
            path="i.py",
            edits=[{"action": "insert", "line": 1, "position": "after", "new_text": "b\n"}],
            apply=True,
        )
        assert "APPLIED" in out
        assert target.read_text(encoding="utf-8") == "a\nb\nc\n"

    def test_rejects_path_outside_workspace(self, tools, tmp_path: Path):
        out = call(
            tools["patch"],
            path=str(tmp_path.parent / "evil.py"),
            edits=[{"action": "replace", "start_line": 1, "end_line": 1, "new_text": "x\n"}],
        )
        assert out.startswith("SandboxViolation:")

    def test_missing_path_returns_error(self, tools):
        out = call(tools["patch"], path="", edits=[])
        assert "Missing" in out or "Invalid" in out


class TestRenameTool:
    def test_renames_in_single_file(self, tools, workspace: Path):
        target = workspace / "calc.py"
        target.write_text("messege = 1\nprint(messege)\n", encoding="utf-8")
        out = call(
            tools["rename"],
            old_name="messege",
            new_name="message",
            paths=[str(target)],
            apply=True,
        )
        assert "APPLIED" in out
        new = target.read_text(encoding="utf-8")
        assert "messege" not in new
        assert "message" in new

    def test_rejects_invalid_names(self, tools):
        out = call(tools["rename"], old_name="not valid", new_name="ok")
        assert "Invalid" in out

    def test_renames_only_in_line_range(self, tools, workspace: Path):
        target = workspace / "r.py"
        target.write_text("foo = 1\nfoo = 2\nfoo = 3\n", encoding="utf-8")
        out = call(
            tools["rename"],
            old_name="foo",
            new_name="bar",
            paths=[str(target)],
            start_line=2,
            end_line=2,
            apply=True,
        )
        assert "APPLIED" in out
        # Only line 2 was renamed.
        assert target.read_text(encoding="utf-8") == "foo = 1\nbar = 2\nfoo = 3\n"

    def test_no_occurrences(self, tools, workspace: Path):
        target = workspace / "none.py"
        target.write_text("x = 1\n", encoding="utf-8")
        out = call(tools["rename"], old_name="missing", new_name="present", paths=[str(target)])
        assert "No occurrences" in out

    def test_preview_does_not_write(self, tools, workspace: Path):
        target = workspace / "p.py"
        target.write_text("foo = 1\n", encoding="utf-8")
        out = call(
            tools["rename"],
            old_name="foo",
            new_name="bar",
            paths=[str(target)],
            apply=False,
        )
        assert "PREVIEW" in out
        # File unchanged.
        assert target.read_text(encoding="utf-8") == "foo = 1\n"


class TestCodeExecutor:
    def test_executes_real_script(self, tools, sample_script: Path):
        out = tools["exec"]._run(str(sample_script))
        assert "hello, world" in out

    def test_rejects_path_outside_workspace(self, tools, tmp_path: Path):
        outside = tmp_path.parent / "evil.py"
        out = tools["exec"]._run(str(outside))
        assert out.startswith("SandboxViolation:")

    def test_reports_missing_file(self, tools, workspace: Path):
        out = tools["exec"]._run(str(workspace / "nope.py"))
        assert "not found" in out.lower() or "FileNotFound" in out

    def test_captures_stderr(self, tools, workspace: Path):
        p = workspace / "fail.py"
        p.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
        out = tools["exec"]._run(str(p))
        assert "RuntimeError" in out or "boom" in out


class TestSandboxViolationExported:
    """The server maps SandboxViolation to a 403 — make sure the
    exception class is importable from the public API.
    """

    def test_can_import(self):
        from agent_tools import SandboxViolation  # noqa: F401
