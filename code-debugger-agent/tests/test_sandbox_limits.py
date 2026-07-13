"""Tests for the Tier 1 sandbox (memory + CPU + env stripping).

The sandbox lives in :mod:`agent_sandbox`. We test it directly (no
LLM, no FastAPI) so failures here are unambiguous.

Why so many small tests? The sandbox is a security boundary. Each
guarantee — memory cap, CPU cap, env strip, no escape — is its own
invariant and gets its own test. If one fails, the test name points
straight at what broke.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from agent_sandbox import (
    ResourceLimits,
    _posix_preexec,
    _safe_child_env,
    get_default_limits,
    run_sandboxed,
)


# ---------------------------------------------------------------------------
# ResourceLimits
# ---------------------------------------------------------------------------
class TestResourceLimits:
    def test_defaults(self):
        limits = ResourceLimits()
        assert limits.memory_mb == 256
        assert limits.wall_timeout == 10.0

    def test_frozen(self):
        limits = ResourceLimits()
        with pytest.raises(Exception):
            limits.memory_mb = 999  # type: ignore[misc]

    def test_zero_memory_disables_cap(self):
        # 0 means "no limit" — used to opt out of the memory cap.
        limits = ResourceLimits(memory_mb=0)
        assert limits.memory_mb == 0

    def test_get_default_limits_reads_env(self, monkeypatch):
        monkeypatch.setenv("AGENT_EXEC_MEMORY_MB", "128")
        monkeypatch.setenv("AGENT_EXEC_TIMEOUT", "5")
        monkeypatch.setenv("AGENT_EXEC_CPU_SECONDS", "3")
        monkeypatch.setenv("AGENT_EXEC_CPU_CORES", "2")
        limits = get_default_limits()
        assert limits.memory_mb == 128
        assert limits.wall_timeout == 5.0
        assert limits.cpu_seconds == 3
        assert limits.cpu_affinity_cores == 2


# ---------------------------------------------------------------------------
# Env stripping
# ---------------------------------------------------------------------------
class TestEnvStripping:
    def test_strips_api_key(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-secret")
        env = _safe_child_env()
        assert "OPENROUTER_API_KEY" not in env

    def test_strips_arbitrary_secrets(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "gh-test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-test")
        env = _safe_child_env()
        assert "GITHUB_TOKEN" not in env
        assert "AWS_SECRET_ACCESS_KEY" not in env

    def test_keeps_path(self, monkeypatch):
        monkeypatch.setenv("PATH", "/usr/bin")
        env = _safe_child_env()
        assert env.get("PATH") == "/usr/bin"

    def test_keeps_pythonpath_when_set(self, monkeypatch):
        monkeypatch.setenv("PYTHONPATH", "/opt/site-packages")
        env = _safe_child_env()
        assert env.get("PYTHONPATH") == "/opt/site-packages"

    def test_drops_empty_values(self, monkeypatch):
        # PATH must remain (even if empty) — Python needs it to find
        # the interpreter. Empty other vars are dropped.
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setenv("TMP", "")
        env = _safe_child_env()
        assert "TMP" not in env


# ---------------------------------------------------------------------------
# run_sandboxed — happy path
# ---------------------------------------------------------------------------
class TestRunSandboxed:
    def test_runs_a_simple_script(self, tmp_path: Path):
        script = tmp_path / "hello.py"
        script.write_text("print('hi from sandbox')\n", encoding="utf-8")
        limits = ResourceLimits(memory_mb=128, wall_timeout=5.0)
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
        )
        assert result.returncode == 0
        assert "hi from sandbox" in result.stdout

    def test_captures_stderr(self, tmp_path: Path):
        script = tmp_path / "err.py"
        script.write_text("import sys; sys.stderr.write('oops\\n')\n", encoding="utf-8")
        limits = ResourceLimits(memory_mb=128, wall_timeout=5.0)
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
        )
        assert "oops" in result.stderr

    def test_cwd_is_workspace_root(self, tmp_path: Path):
        # The child sees ``tmp_path`` as its cwd, NOT the agent's cwd.
        marker = tmp_path / "marker.txt"
        marker.write_text("here\n", encoding="utf-8")
        script = tmp_path / "whereami.py"
        script.write_text(
            textwrap.dedent(
                """
                import os
                print(os.path.realpath(os.getcwd()))
                print(os.path.exists('marker.txt'))
                """
            ),
            encoding="utf-8",
        )
        limits = ResourceLimits(memory_mb=128, wall_timeout=5.0)
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
        )
        assert str(tmp_path.resolve()) in result.stdout
        assert "True" in result.stdout

    def test_child_does_not_inherit_api_key(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-leak-test")
        script = tmp_path / "leak.py"
        script.write_text(
            "import os; print('API=' + os.environ.get('OPENROUTER_API_KEY', ''))\n",
            encoding="utf-8",
        )
        limits = ResourceLimits(memory_mb=128, wall_timeout=5.0)
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
        )
        assert "sk-leak-test" not in result.stdout
        # The child prints "API=" but nothing after it.
        assert "API=" in result.stdout
        assert "API=\n" in result.stdout or result.stdout.strip() == "API="

    def test_nonzero_exit_is_returned_not_raised(self, tmp_path: Path):
        script = tmp_path / "fail.py"
        script.write_text("import sys; sys.exit(7)\n", encoding="utf-8")
        limits = ResourceLimits(memory_mb=128, wall_timeout=5.0)
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
        )
        assert result.returncode == 7

    def test_default_limits(self, tmp_path: Path):
        # run_sandboxed accepts limits=None and falls back to defaults.
        script = tmp_path / "noop.py"
        script.write_text("print('ok')\n", encoding="utf-8")
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=None
        )
        assert result.returncode == 0


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------
class TestTimeout:
    def test_timeout_raises_subprocess_timeout(self, tmp_path: Path):
        script = tmp_path / "slow.py"
        # Sleep longer than the wall timeout.
        script.write_text(
            "import time; time.sleep(30)\n", encoding="utf-8"
        )
        limits = ResourceLimits(memory_mb=128, wall_timeout=0.5, cpu_seconds=0)
        with pytest.raises(subprocess.TimeoutExpired):
            run_sandboxed(
                [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
            )


# ---------------------------------------------------------------------------
# POSIX: memory + CPU limits via resource.setrlimit
# ---------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only")
class TestPosixLimits:
    def test_memory_cap_kills_allocating_process(self, tmp_path: Path):
        # 32 MB cap, script tries to allocate 256 MB.
        # The kernel will SIGKILL the child via RLIMIT_AS.
        script = tmp_path / "alloc.py"
        script.write_text(
            textwrap.dedent(
                """
                x = []
                while True:
                    x.append(b' ' * (10 * 1024 * 1024))  # 10 MB chunks
                """
            ),
            encoding="utf-8",
        )
        limits = ResourceLimits(
            memory_mb=64, wall_timeout=10.0, cpu_seconds=0
        )
        # We expect a non-zero exit (SIGKILL=137 on POSIX, or the
        # process returns -signal). Anything but a clean 0 means
        # the cap kicked in.
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
        )
        assert result.returncode != 0, (
            f"Process should have been killed by RLIMIT_AS; got {result.returncode}\n"
            f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        )

    def test_cpu_cap_kills_cpu_bound_process(self, tmp_path: Path):
        # 1 second of CPU time. A tight infinite loop should hit
        # SIGXCPU and die.
        script = tmp_path / "busy.py"
        script.write_text(
            "while True: pass\n", encoding="utf-8"
        )
        limits = ResourceLimits(
            memory_mb=0, wall_timeout=30.0, cpu_seconds=1
        )
        result = run_sandboxed(
            [sys.executable, str(script)], cwd=str(tmp_path), limits=limits
        )
        # SIGXCPU typically yields returncode = -24, or the process
        # is killed and we see any non-zero exit. We don't assert the
        # exact code because Python signal handling varies.
        assert result.returncode != 0

    def test_preexec_fn_runs(self):
        # Sanity: the preexec hook itself can be called in the child
        # without raising. We don't have a great way to assert the
        # limits were *applied* here (we did that above), but we can
        # at least make sure the call is well-formed.
        import resource
        before = resource.getrlimit(resource.RLIMIT_AS)
        try:
            limits = ResourceLimits(memory_mb=128, cpu_seconds=0)
            _posix_preexec(limits)
            after = resource.getrlimit(resource.RLIMIT_AS)
            # We should now have a real cap.
            assert after[0] == 128 * 1024 * 1024
        finally:
            # Restore so we don't break subsequent tests in the same process.
            resource.setrlimit(resource.RLIMIT_AS, before)
