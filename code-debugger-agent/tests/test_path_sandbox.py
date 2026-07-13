"""Unit tests for the workspace allowlist (``PathSandbox``).

The allowlist is the single most important security boundary in the
backend: every file-touching tool funnels through it. These tests
verify the boundary is tight.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent_tools import PathSandbox, SandboxViolation


class TestPathSandbox:
    def test_resolves_relative_path_inside_workspace(self, sandbox: PathSandbox, workspace: Path):
        result = sandbox.resolve("foo/bar.py")
        assert result == (workspace / "foo" / "bar.py").resolve()
        # ``is_relative_to`` is the public way to ask "is this under that?"
        assert result.is_relative_to(workspace)

    def test_resolves_absolute_path_inside_workspace(self, sandbox: PathSandbox, workspace: Path):
        target = workspace / "abs.py"
        target.write_text("x = 1\n", encoding="utf-8")
        # On Windows, ``os.path.join(absolute, '') == absolute``; we want
        # to test that an absolute path that is *inside* the workspace
        # is accepted.
        absolute_inside = str(target.resolve())
        result = sandbox.resolve(absolute_inside)
        assert result == target.resolve()

    def test_rejects_path_outside_workspace(self, sandbox: PathSandbox, tmp_path: Path):
        # An absolute path that lives next to the workspace, not under it.
        outside = tmp_path.parent / "definitely_not_inside.py"
        # Build the path string the test expects to be rejected.
        # If our workspace is itself the FS root, this test is meaningless.
        if sandbox.root == outside.parent.resolve():
            pytest.skip("workspace is filesystem root; cannot test 'outside'")
        with pytest.raises(SandboxViolation):
            sandbox.resolve(str(outside))

    def test_rejects_dotdot_escape(self, sandbox: PathSandbox, workspace: Path):
        # Build a path that, after resolution, points outside the workspace.
        escape = workspace / "sub" / ".." / ".." / "escape.py"
        with pytest.raises(SandboxViolation):
            sandbox.resolve(str(escape))

    def test_rejects_empty_path(self, sandbox: PathSandbox):
        with pytest.raises(SandboxViolation):
            sandbox.resolve("")

    def test_rejects_symlink_pointing_outside(self, sandbox: PathSandbox, tmp_path: Path):
        if os.name == "nt":
            # On Windows, creating a symlink needs either admin or
            # developer mode. Skip on Windows CI; the same logic is
            # exercised on POSIX runners.
            pytest.skip("symlink creation is unreliable on Windows CI")
        outside_dir = tmp_path.parent / "outside_target"
        outside_dir.mkdir(exist_ok=True)
        link = sandbox.root / "evil_link"
        try:
            link.symlink_to(outside_dir)
        except OSError:
            pytest.skip("symlink not supported in this environment")
        with pytest.raises(SandboxViolation):
            sandbox.resolve(str(link))

    def test_env_var_overrides_root(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("AGENT_WORKSPACE_ROOT", str(tmp_path))
        sb = PathSandbox()
        assert sb.root == tmp_path.resolve()

    def test_relativize(self, sandbox: PathSandbox, workspace: Path):
        target = workspace / "a" / "b" / "c.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")
        assert sandbox.relativize(target) == os.path.join("a", "b", "c.py")
