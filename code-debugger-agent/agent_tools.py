# agent_tools.py
#
# LangChain tools the debugging agent uses to read, write, patch, rename, and
# execute Python files. Every file-touching tool is gated by a workspace
# allowlist (see ``PathSandbox`` below) so the agent can never escape the
# directory it was started in.

from __future__ import annotations

import difflib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain.tools import BaseTool
from pydantic import BaseModel, Field

# Module-level logger. We do NOT call ``logging.basicConfig`` here — that's
# the application's job (see ``server.py`` / ``main.py``). Library code
# should only fetch a logger.
logger = logging.getLogger("agent_tools")

# Tier-1 sandbox: resource limits for the executor (memory, CPU, env).
# We import lazily inside ``_run`` so test environments without
# ``agent_sandbox`` can still patch ``CodeExecutorTool`` directly.
try:
    from agent_sandbox import (
        ResourceLimits,
        get_default_limits as _get_default_limits,
        run_sandboxed as _run_sandboxed,
    )
except Exception:  # noqa: BLE001
    ResourceLimits = None  # type: ignore[assignment]
    _get_default_limits = None  # type: ignore[assignment]
    _run_sandboxed = None  # type: ignore[assignment]


# Opt-in tracing decorator. The agent_telemetry module ships its own
# no-op fallback, so importing it is always safe and never raises.
# We assign to ``_traced_tool`` so tool classes can decorate their
# ``_run`` methods without re-importing the helper in every method body.
from agent_telemetry import traced_tool as _traced_tool  # noqa: E402


# ---------------------------------------------------------------------------
# Workspace sandbox
# ---------------------------------------------------------------------------

class SandboxViolation(Exception):
    """Raised when a tool is asked to read or write a path outside the
    configured workspace root.

    The server maps this exception to an HTTP 403 with a stable ``code``.
    """


class PathSandbox:
    """Resolve a user-supplied path against a workspace root and refuse to
    operate on anything outside it.

    The workspace root is set once at construction (typically the directory
    the agent was started in) and never changes for the lifetime of the
    sandbox. All file tools in this module call :meth:`resolve` before any
    I/O, so the LLM cannot use ``..``, absolute paths, or symlinks to
    escape the workspace.

    Configuration:
        - ``AGENT_WORKSPACE_ROOT`` env var overrides the auto-detected root
        - Symlinks are resolved before the boundary check (so a symlink
          inside the workspace that points outside is still rejected)
    """

    def __init__(self, root: Optional[os.PathLike[str] | str] = None) -> None:
        if root is None:
            root = os.environ.get("AGENT_WORKSPACE_ROOT")
        if root is None:
            # Default: the directory this module lives in. ``server.py``
            # overrides this with the user's project root.
            root = Path(__file__).resolve().parent
        self._root = Path(root).resolve()

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, raw_path: str | os.PathLike[str]) -> Path:
        """Resolve ``raw_path`` to an absolute, real path inside the workspace.

        Raises:
            SandboxViolation: if the path escapes the workspace root.
        """
        if raw_path is None or raw_path == "":
            raise SandboxViolation("Empty path")
        candidate = Path(os.path.expandvars(os.path.expanduser(str(raw_path))))
        # If the path is relative, anchor it at the workspace root.
        # If it's absolute, leave it absolute — we'll check it against the root.
        if not candidate.is_absolute():
            candidate = self._root / candidate
        # ``resolve()`` follows symlinks and normalises ``..`` components.
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise SandboxViolation(f"Cannot resolve path: {exc}") from exc
        # Boundary check. ``is_relative_to`` is the public, supported way
        # in Python 3.9+ to ask "is this path under that path?".
        if not self._is_inside(resolved):
            raise SandboxViolation(
                f"Path {resolved!s} is outside the workspace root {self._root!s}"
            )
        return resolved

    def _is_inside(self, candidate: Path) -> bool:
        try:
            return candidate.is_relative_to(self._root)
        except ValueError:
            return False

    def relativize(self, absolute_path: Path) -> str:
        """Return a path string relative to the workspace root, for display
        in diffs and tool output. Safe to call on any path inside the root.
        """
        return str(absolute_path.relative_to(self._root))


# A module-level default sandbox. ``server.py`` replaces this at startup
# via :func:`set_default_sandbox` so the workspace root matches the
# user's project, not the package directory.
_default_sandbox: PathSandbox = PathSandbox()


def get_default_sandbox() -> PathSandbox:
    return _default_sandbox


def set_default_sandbox(sandbox: PathSandbox) -> None:
    global _default_sandbox
    _default_sandbox = sandbox


# ---------------------------------------------------------------------------
# Pydantic schemas for tools with structured input.
#
# The BaseTool framework inspects ``_run``'s signature to decide how to
# pass a tool call's ``args`` dict. Without a schema, the dict is
# passed as ``**kwargs`` and any tool whose ``_run`` has a single
# positional argument (``raw_input``) crashes with
# ``TypeError: _run() got an unexpected keyword argument 'path'``.
# Declaring ``args_schema`` makes the framework validate the dict
# against this Pydantic model and pass fields as kwargs.
# ---------------------------------------------------------------------------

class FileWriterInput(BaseModel):
    """Input for FileWriterTool."""
    path: str = Field(..., description="Path of the file to write (workspace-relative or absolute, must be inside the workspace).")
    content: str = Field(..., description="Full new file content.")
    backup: bool = Field(default=True, description="Create a .bak of the existing file before overwriting.")
    diff: bool = Field(default=True, description="Include a unified diff in the response.")
    force: bool = Field(default=False, description="Overwrite even if content is unchanged.")


class PatchInput(BaseModel):
    """Input for PatchTool."""
    path: str = Field(..., description="Path of the file to patch.")
    edits: List[Dict[str, Any]] = Field(..., description="Sequence of edits, each with action='replace'|'insert'|'delete', start_line/end_line, and new_text.")
    apply: bool = Field(default=False, description="Write the file. False = preview only.")
    backup: bool = Field(default=True, description="Create a .bak of the existing file before applying.")
    force: bool = Field(default=False, description="Apply even if there are no changes.")


class RenameInput(BaseModel):
    """Input for RenameTool."""
    old_name: str = Field(..., description="Identifier to rename (must be a valid Python identifier).")
    new_name: str = Field(..., description="Replacement identifier (must be a valid Python identifier).")
    paths: Optional[List[str]] = Field(default=None, description="Files or directories to scan. Default = all .py files under the workspace.")
    start_line: Optional[int] = Field(default=None, description="1-based start line to restrict the rename to.")
    end_line: Optional[int] = Field(default=None, description="1-based inclusive end line.")
    apply: bool = Field(default=False, description="Write changes to disk. False = preview only.")
    backup: bool = Field(default=True, description="Create .bak of each modified file.")


# ---------------------------------------------------------------------------
# Tool 1: Code Executor
# ---------------------------------------------------------------------------

class CodeExecutorTool(BaseTool):
    name: str = "CodeExecutor"
    description: str = (
        "Use this to execute a Python file inside the workspace. "
        "Input should be a path (relative to the workspace, or absolute). "
        "The tool returns standard output and standard error, or a sandbox "
        "violation message if the path is outside the workspace."
    )

    def __init__(self, sandbox: Optional[PathSandbox] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._sandbox = sandbox or get_default_sandbox()

    def _run(self, file_path: str) -> str:
        try:
            safe = self._sandbox.resolve(file_path)
        except SandboxViolation as exc:
            return f"SandboxViolation: {exc}"
        if not safe.exists():
            return f"File not found: {safe}"

        # Tier 1 sandbox: run with resource limits (memory, CPU) inside
        # a stripped environment. Falls back to plain ``subprocess.run``
        # if the sandbox module isn't importable (e.g. during early
        # bootstrap).
        if _run_sandboxed is not None and _get_default_limits is not None:
            try:
                limits = _get_default_limits()
                process = _run_sandboxed(
                    [sys.executable, str(safe)],
                    cwd=str(self._sandbox.root),
                    limits=limits,
                )
            except subprocess.TimeoutExpired:
                return f"Timeout: execution exceeded {limits.wall_timeout}s for {safe}"
            except Exception as exc:  # noqa: BLE001
                return f"An error occurred: {exc}"
            if process.returncode != 0:
                return (
                    f"STDOUT:\n{process.stdout}\n"
                    f"STDERR:\n{process.stderr}\n"
                    f"Exit code: {process.returncode}"
                )
            return f"STDOUT:\n{process.stdout}\nSTDERR:\n{process.stderr}"

        # Fallback: plain subprocess (no Tier 1 limits).
        try:
            process = subprocess.run(
                [sys.executable, str(safe)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return f"STDOUT:\n{process.stdout}\nSTDERR:\n{process.stderr}"
        except subprocess.TimeoutExpired:
            return "Timeout: execution exceeded 10s"
        except Exception as exc:  # noqa: BLE001
            return f"An error occurred: {exc}"

    async def _arun(self, file_path: str) -> str:
        return self._run(file_path)


# ---------------------------------------------------------------------------
# Tool 2: File Reader
# ---------------------------------------------------------------------------

class FileReaderTool(BaseTool):
    name: str = "FileReader"
    description: str = (
        "Use this to read the contents of a file inside the workspace. "
        "Input should be a path (relative to the workspace, or absolute). "
        "Returns the file's content, or a sandbox violation if the path is outside."
    )

    def __init__(self, sandbox: Optional[PathSandbox] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._sandbox = sandbox or get_default_sandbox()

    @_traced_tool("FileReader")
    def _run(self, file_path: str) -> str:
        try:
            safe = self._sandbox.resolve(file_path)
        except SandboxViolation as exc:
            return f"SandboxViolation: {exc}"
        try:
            return safe.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            return f"An error occurred while reading the file: {exc}"

    async def _arun(self, file_path: str) -> str:
        return self._run(file_path)


# ---------------------------------------------------------------------------
# Tool 3: File Writer
# ---------------------------------------------------------------------------

class FileWriterTool(BaseTool):
    """Write corrected code to a file and produce a unified diff.

    Input is a JSON string or a dict with keys:
        - ``path`` (str): path of the file (relative to workspace, or absolute)
        - ``content`` (str): new content to write
        - ``backup`` (bool): create ``.bak`` of the old file (default True)
        - ``diff`` (bool): include a unified diff in the response (default True)
        - ``force`` (bool): overwrite even if content is unchanged (default False)

    Returns a status string plus a unified diff if ``diff`` is true.
    """

    name: str = "FileWriter"
    description: str = (
        "Write corrected code to a file. Input should be a JSON string or dict "
        "with 'path' and 'content', plus optional 'backup', 'diff', 'force' flags. "
        "Returns a unified diff and a status message."
    )
    args_schema: type[BaseModel] = FileWriterInput

    def __init__(self, sandbox: Optional[PathSandbox] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._sandbox = sandbox or get_default_sandbox()

    def _run(
        self,
        path: str,
        content: str,
        backup: bool = True,
        diff: bool = True,
        force: bool = False,
        **_: Any,
    ) -> str:
        # ``_`` swallows any extra kwargs the LLM adds that aren't in the
        # schema — better to ignore them than crash mid-fix.
        if not path or content is None:
            return "Missing 'path' or 'content' in input."

        try:
            candidate = self._sandbox.resolve(path)
        except SandboxViolation as exc:
            return f"SandboxViolation: {exc}"

        # Read previous content (if any)
        old_content = ""
        if candidate.exists():
            try:
                old_content = candidate.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:  # noqa: BLE001
                return f"An error occurred while reading the file: {exc}"

        if old_content == content and not force:
            return "No changes required."

        # Create backup
        backup_path: Optional[Path] = None
        if backup and candidate.exists():
            backup_path = candidate.with_suffix(candidate.suffix + ".bak")
            try:
                shutil.copy2(candidate, backup_path)
            except Exception as exc:  # noqa: BLE001
                return f"Failed to create backup: {exc}"

        # Write
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_text(content, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return f"An error occurred while writing the file: {exc}"

        # Diff
        diff_text = ""
        if diff:
            rel = self._sandbox.relativize(candidate)
            diff_text = "".join(
                difflib.unified_diff(
                    old_content.splitlines(keepends=True),
                    content.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )

        status = f"Wrote file: {candidate}"
        if backup_path:
            status += f" (backup: {backup_path})"
        if diff:
            return f"{status}\n\nDIFF:\n{diff_text}"
        return status

    async def _arun(self, *args: Any, **kwargs: Any) -> str:
        return self._run(*args, **kwargs)


# ---------------------------------------------------------------------------
# Tool 4: Patch Tool
# ---------------------------------------------------------------------------

class PatchTool(BaseTool):
    """Cursor-style line-based edits (replace/insert/delete) with preview mode.

    Input is a JSON string or a dict with keys:
        - ``path`` (str): file path (relative to workspace, or absolute)
        - ``edits`` (list): each edit is an object with:
            - ``action``: 'replace' | 'insert' | 'delete'
            - ``start_line`` / ``end_line`` (int, 1-based, inclusive) for replace/delete
            - ``line`` (int, 1-based) and ``position`` ('before'|'after') for insert
            - ``new_text`` (str): replacement / insert content
        - ``apply`` (bool): write to disk (default False, preview only)
        - ``backup`` (bool): create ``.bak`` before applying (default True)
        - ``force`` (bool): apply even if no changes (default False)

    The tool always resolves ``path`` through the workspace sandbox first.
    """

    name: str = "PatchTool"
    description: str = (
        "Do cursor-style line-based edits (replace/insert/delete) to a file. "
        "Preview by default; set 'apply': true to write. Returns a unified diff."
    )
    args_schema: type[BaseModel] = PatchInput

    def __init__(self, sandbox: Optional[PathSandbox] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._sandbox = sandbox or get_default_sandbox()

    @staticmethod
    def _apply_edits_to_lines(lines: List[str], edits: List[Dict[str, Any]]) -> List[str]:
        """Apply a list of edits in descending line order so indices stay valid."""
        normalised: List[Tuple[int, Dict[str, Any]]] = []
        for e in edits:
            action = e.get("action")
            if action in ("replace", "delete"):
                start = int(e.get("start_line", 1))
                end = int(e.get("end_line", start))
                normalised.append(
                    (start, {"type": action, "start": start, "end": end,
                             "text": e.get("new_text", "")})
                )
            elif action == "insert":
                line = int(e.get("line", 1))
                position = e.get("position", "after")
                normalised.append(
                    (line, {"type": action, "line": line, "position": position,
                            "text": e.get("new_text", "")})
                )
            else:
                # Unknown action — treat as a no-op replace of zero lines.
                start = int(e.get("start_line", 1))
                end = int(e.get("end_line", start))
                normalised.append(
                    (start, {"type": "replace", "start": start, "end": end,
                             "text": e.get("new_text", "")})
                )
        normalised.sort(key=lambda t: t[0], reverse=True)

        for _key, op in normalised:
            t = op["type"]
            if t == "replace":
                start = max(0, op["start"] - 1)
                end = max(0, op["end"])
                start = min(start, len(lines))
                end = min(end, len(lines))
                new_lines = op["text"].splitlines(keepends=True)
                if new_lines and not new_lines[-1].endswith("\n"):
                    new_lines[-1] = new_lines[-1] + "\n"
                lines[start:end] = new_lines
            elif t == "delete":
                start = max(0, op["start"] - 1)
                end = max(0, op["end"])
                start = min(start, len(lines))
                end = min(end, len(lines))
                lines[start:end] = []
            elif t == "insert":
                insert_at = max(0, op["line"] - 1)
                if op["position"] == "after":
                    insert_at += 1
                insert_at = min(insert_at, len(lines))
                new_lines = op["text"].splitlines(keepends=True)
                if new_lines and not new_lines[-1].endswith("\n"):
                    new_lines[-1] = new_lines[-1] + "\n"
                lines[insert_at:insert_at] = new_lines
        return lines

    @staticmethod
    def _compute_diff(old: str, new: str, rel_path: str) -> str:
        return "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )

    def _run(
        self,
        path: str,
        edits: List[Dict[str, Any]],
        apply: bool = False,
        backup: bool = True,
        force: bool = False,
        **_: Any,
    ) -> str:
        if not path or not isinstance(edits, list):
            return "Missing 'path' or 'edits' must be a list."

        try:
            candidate = self._sandbox.resolve(path)
        except SandboxViolation as exc:
            return f"SandboxViolation: {exc}"

        old_content = ""
        if candidate.exists():
            try:
                old_content = candidate.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:  # noqa: BLE001
                return f"An error occurred while reading the file: {exc}"

        working = old_content.splitlines(keepends=True)
        working = self._apply_edits_to_lines(working, edits)
        new_content = "".join(working)

        if new_content == old_content and not force:
            return "No changes required."

        rel = self._sandbox.relativize(candidate)
        diff_text = self._compute_diff(old_content, new_content, rel)

        if not apply:
            return f"PREVIEW: Changes for {rel}\n\nDIFF:\n{diff_text}"

        backup_path: Optional[Path] = None
        if backup and candidate.exists():
            backup_path = candidate.with_suffix(candidate.suffix + f".bak.{int(time.time())}")
            try:
                shutil.copy2(candidate, backup_path)
            except Exception as exc:  # noqa: BLE001
                return f"Failed to create backup: {exc}"

        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_text(new_content, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return f"An error occurred while writing the file: {exc}"

        result = f"APPLIED: Changes written to {candidate}"
        if backup_path:
            result += f" (backup: {backup_path})"
        if diff_text:
            result += "\n\nDIFF:\n" + diff_text
        return result

    async def _arun(self, *args: Any, **kwargs: Any) -> str:
        return self._run(*args, **kwargs)


# ---------------------------------------------------------------------------
# Tool 5: Rename Tool
# ---------------------------------------------------------------------------

class RenameTool(BaseTool):
    """Rename a Python identifier across one or more files in the workspace.

    Input is a JSON string or a dict with keys:
        - ``old_name`` (str): the identifier to rename (must be a valid Python identifier)
        - ``new_name`` (str): the replacement identifier
        - ``paths`` (list, optional): files or directories to scan; default = all ``*.py`` under workspace
        - ``start_line`` / ``end_line`` (int, optional): restrict the rename to a 1-based inclusive range
        - ``apply`` (bool): write changes to disk (default False, preview only)
        - ``backup`` (bool): create ``.bak`` of each modified file (default True)
    """

    name: str = "RenameTool"
    description: str = (
        "Rename a Python identifier across files in the workspace. "
        "Provide 'old_name' and 'new_name', optional 'paths', 'start_line'/'end_line', "
        "and 'apply' (true to write, default false to preview)."
    )
    args_schema: type[BaseModel] = RenameInput

    def __init__(self, sandbox: Optional[PathSandbox] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._sandbox = sandbox or get_default_sandbox()

    @staticmethod
    def _is_valid_name(name: Optional[str]) -> bool:
        return bool(name) and isinstance(name, str) and name.isidentifier()

    def _find_python_files(self, paths: Optional[List[str]] = None) -> List[Path]:
        root = self._sandbox.root
        if paths:
            found: List[Path] = []
            for p in paths:
                try:
                    candidate = self._sandbox.resolve(p)
                except SandboxViolation as exc:
                    logger.warning("RenameTool: skipping %s — %s", p, exc)
                    continue
                if candidate.is_dir():
                    found.extend(sorted(candidate.rglob("*.py")))
                elif candidate.is_file() and candidate.suffix == ".py":
                    found.append(candidate)
            return found
        return sorted(root.rglob("*.py"))

    @staticmethod
    def _rename_in_text(
        text: str,
        old_name: str,
        new_name: str,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
    ) -> Tuple[str, List[int]]:
        lines = text.splitlines(keepends=True)
        s = 0 if start_line is None else max(0, start_line - 1)
        e = len(lines) if end_line is None else min(len(lines), end_line)
        changed: List[int] = []
        for i in range(s, e):
            line = lines[i]
            if old_name not in line:
                continue
            out: List[str] = []
            idx = 0
            in_single = False
            in_double = False
            replaced_any = False
            while idx < len(line):
                ch = line[idx]
                if ch == '"' and not in_single:
                    in_double = not in_double
                    out.append(ch)
                    idx += 1
                    continue
                if ch == "'" and not in_double:
                    in_single = not in_single
                    out.append(ch)
                    idx += 1
                    continue
                if in_single or in_double:
                    out.append(line[idx:])
                    break
                if ch == "#":
                    out.append(line[idx:])
                    break
                if line.startswith(old_name, idx):
                    before_ok = idx == 0 or not (line[idx - 1].isalnum() or line[idx - 1] == "_")
                    after_idx = idx + len(old_name)
                    after_ok = after_idx == len(line) or not (
                        line[after_idx].isalnum() or line[after_idx] == "_"
                    )
                    if before_ok and after_ok:
                        out.append(new_name)
                        idx += len(old_name)
                        replaced_any = True
                        continue
                out.append(ch)
                idx += 1
            new_line = "".join(out)
            if replaced_any and new_line != line:
                lines[i] = new_line
                changed.append(i + 1)
        return "".join(lines), changed

    def _run(
        self,
        old_name: str,
        new_name: str,
        paths: Optional[List[str]] = None,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        apply: bool = False,
        backup: bool = True,
        **_: Any,
    ) -> str:
        if not (self._is_valid_name(old_name) and self._is_valid_name(new_name)):
            return "Invalid old_name or new_name. Must be valid Python identifiers."

        files = self._find_python_files(paths)
        if not files:
            return "No target files found for renaming."

        root = self._sandbox.root
        diffs: List[str] = []
        files_changed: List[Path] = []
        for fpath in files:
            try:
                original = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:  # noqa: BLE001
                logger.debug("RenameTool: skipping %s due to read error: %s", fpath, exc)
                continue

            new_text, _changed = self._rename_in_text(
                original, old_name, new_name, start_line, end_line
            )
            if new_text == original:
                continue
            rel = str(fpath.relative_to(root))
            diffs.append(
                "".join(
                    difflib.unified_diff(
                        original.splitlines(keepends=True),
                        new_text.splitlines(keepends=True),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                    )
                )
            )
            files_changed.append(fpath)
            if apply:
                bak: Optional[Path] = None
                if backup:
                    bak = fpath.with_suffix(fpath.suffix + f".bak.{int(time.time())}")
                    try:
                        shutil.copy2(fpath, bak)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("RenameTool: failed to backup %s: %s", fpath, exc)
                try:
                    fpath.write_text(new_text, encoding="utf-8")
                except Exception as exc:  # noqa: BLE001
                    logger.debug("RenameTool: failed to write %s: %s", fpath, exc)
                    if bak and bak.exists():
                        shutil.copy2(bak, fpath)

        if not diffs:
            return "No occurrences of the target identifier were found."

        header = (
            f"APPLIED: Renamed '{old_name}' to '{new_name}' in {len(files_changed)} files:\n"
            if apply
            else f"PREVIEW: Proposed rename of '{old_name}' to '{new_name}' in {len(diffs)} files:\n"
        )
        body = "\n".join(f"--- {f.relative_to(root)}\n{d}" for f, d in zip(files_changed, diffs))
        return header + body

    async def _arun(self, *args: Any, **kwargs: Any) -> str:
        return self._run(*args, **kwargs)


__all__ = [
    "CodeExecutorTool",
    "FileReaderTool",
    "FileWriterTool",
    "PatchTool",
    "RenameTool",
    "PathSandbox",
    "SandboxViolation",
    "get_default_sandbox",
    "set_default_sandbox",
]
