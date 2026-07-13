"""Diff preview before write — propose/apply flow.

The debugging agent normally writes changes directly to disk via
``FileWriterTool`` / ``PatchTool`` / ``RenameTool``. That's convenient
but risky — the user can't review what the LLM is about to do.

This module adds a two-step flow:

1. ``POST /debug/propose`` — run the agent with write tools in
   *collect* mode. The tools compute the diff but don't touch disk.
   The response includes a list of ``ProposedChange`` records (one
   per file the agent wanted to modify), each carrying the unified
   diff and the proposed new content.
2. ``POST /debug/apply`` — take a list of ``ProposedChange`` ids
   (from a previous propose) and apply them to disk. The server
   re-runs the writes — it doesn't trust the client to have
   already applied them.

The tools themselves are unchanged in behaviour. We swap them for
"propose" variants that share the same sandbox and the same
``_run`` logic, but route writes through a thread-local collector
instead of touching the filesystem.

Why thread-local? The agent runs in ``asyncio.to_thread`` inside
the server. The collector lives for the duration of one request,
set in the route handler, read by the tool's ``_run`` via
``threading.local``. This avoids passing the collector through
every tool signature.

Why not just set ``apply=False`` on the existing tools? The
``FileWriterTool`` doesn't have an ``apply`` parameter — it always
writes. Adding one is a behaviour change that could break the
non-propose flow. The propose variants keep the original tools
untouched.

Why a separate ``apply`` endpoint instead of letting the agent
re-run? The propose/apply split is a contract: the client gets
the diff, the user confirms, the server applies. Re-running the
agent would be non-deterministic (temperature=0 helps but the
LLM can still vary). The apply step is pure: take a list of
changes, write them.
"""

from __future__ import annotations

import difflib
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field

from agent_tools import (
    FileReaderTool,
    FileWriterTool,
    PatchInput,
    PatchTool,
    PathSandbox,
    RenameInput,
    RenameTool,
    SandboxViolation,
)

logger = logging.getLogger("agent.propose")


# ---------------------------------------------------------------------------
# Proposed change model
# ---------------------------------------------------------------------------
@dataclass
class ProposedChange:
    """A single file change the agent wants to make."""
    change_id: str
    file_path: str          # relative to workspace
    old_content: str
    new_content: str
    diff: str
    tool: str               # "FileWriter" | "PatchTool" | "RenameTool"


# ---------------------------------------------------------------------------
# Thread-local proposal state
# ---------------------------------------------------------------------------
_proposal_state = threading.local()


@dataclass
class _ProposalContext:
    """Active proposal collection for the current request."""
    sandbox: PathSandbox
    changes: List[ProposedChange] = field(default_factory=list)
    counter: int = 0

    def add(self, change: ProposedChange) -> ProposedChange:
        self.counter += 1
        change.change_id = f"c{self.counter}"
        self.changes.append(change)
        return change


def start_proposal(sandbox: PathSandbox) -> None:
    """Begin collecting proposed changes on this thread.

    Call from the route handler before invoking the agent.
    """
    _proposal_state.ctx = _ProposalContext(sandbox=sandbox)


def end_proposal() -> List[ProposedChange]:
    """Stop collecting and return the list of changes.

    Call from the route handler after the agent finishes.
    """
    ctx = getattr(_proposal_state, "ctx", None)
    if ctx is None:
        return []
    changes = list(ctx.changes)
    _proposal_state.ctx = None
    return changes


def _current_proposal() -> Optional[_ProposalContext]:
    return getattr(_proposal_state, "ctx", None)


# ---------------------------------------------------------------------------
# Propose variants of the write tools
# ---------------------------------------------------------------------------
def _make_diff(old: str, new: str, rel: str) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
    )


class ProposeFileWriterTool(FileWriterTool):
    """FileWriterTool that records the proposed write instead of applying it."""

    def _run(
        self,
        path: str,
        content: str,
        backup: bool = True,
        diff: bool = True,
        force: bool = False,
        **_: object,
    ) -> str:
        ctx = _current_proposal()
        if ctx is None:
            return super()._run(
                path=path, content=content, backup=backup, diff=diff, force=force
            )
        if not path or content is None:
            return "Missing 'path' or 'content' in input."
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
        if old_content == content and not force:
            return "No changes required."
        rel = self._sandbox.relativize(candidate)
        diff_text = _make_diff(old_content, content, rel)
        change = ProposedChange(
            change_id="",
            file_path=rel,
            old_content=old_content,
            new_content=content,
            diff=diff_text,
            tool="FileWriter",
        )
        ctx.add(change)
        return f"PROPOSED: Would write {candidate} ({len(content)} chars)\n\nDIFF:\n{diff_text}"


class ProposePatchTool(PatchTool):
    """PatchTool that records the proposed edit instead of applying it."""

    def _run(
        self,
        path: str,
        edits: list,
        apply: bool = False,
        backup: bool = True,
        force: bool = False,
        **_: object,
    ) -> str:
        ctx = _current_proposal()
        if ctx is None:
            return super()._run(
                path=path, edits=edits, apply=apply, backup=backup, force=force
            )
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
        change = ProposedChange(
            change_id="",
            file_path=rel,
            old_content=old_content,
            new_content=new_content,
            diff=diff_text,
            tool="PatchTool",
        )
        ctx.add(change)
        return f"PROPOSED: Would patch {rel}\n\nDIFF:\n{diff_text}"


class ProposeRenameTool(RenameTool):
    """RenameTool that records the proposed renames instead of applying them."""

    def _run(
        self,
        old_name: str,
        new_name: str,
        paths=None,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        apply: bool = False,
        backup: bool = True,
        **_: object,
    ) -> str:
        ctx = _current_proposal()
        if ctx is None:
            return super()._run(
                old_name=old_name, new_name=new_name, paths=paths,
                start_line=start_line, end_line=end_line,
                apply=apply, backup=backup,
            )
        if not (self._is_valid_name(old_name) and self._is_valid_name(new_name)):
            return "Invalid old_name or new_name. Must be valid Python identifiers."
        files = self._find_python_files(paths)
        if not files:
            return "No target files found for renaming."
        root = self._sandbox.root
        any_proposed = False
        for fpath in files:
            try:
                original = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:  # noqa: BLE001
                logger.debug("ProposeRename: skipping %s: %s", fpath, exc)
                continue
            new_text, _changed = self._rename_in_text(
                original, old_name, new_name, start_line, end_line
            )
            if new_text == original:
                continue
            rel = str(fpath.relative_to(root))
            diff_text = "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
            change = ProposedChange(
                change_id="",
                file_path=rel,
                old_content=original,
                new_content=new_text,
                diff=diff_text,
                tool="RenameTool",
            )
            ctx.add(change)
            any_proposed = True
        if not any_proposed:
            return "No occurrences of the target identifier were found."
        return f"PROPOSED: Would rename '{old_name}' to '{new_name}' in {len(ctx.changes)} file(s). See response."


# ---------------------------------------------------------------------------
# Build the propose-mode tool list
# ---------------------------------------------------------------------------
def build_propose_tool_list(sandbox: PathSandbox) -> list:
    """Return the tool list the propose-mode agent should use.

    Read tools are the real ones (we need to read the current file
    to compute a diff). Write tools are the propose variants.
    """
    return [
        FileReaderTool(sandbox=sandbox),
        ProposeFileWriterTool(sandbox=sandbox),
        ProposePatchTool(sandbox=sandbox),
        ProposeRenameTool(sandbox=sandbox),
    ]


# ---------------------------------------------------------------------------
# Apply step
# ---------------------------------------------------------------------------
class ApplyRequest(BaseModel):
    """A list of changes the client wants to apply."""
    changes: List[ProposedChangeOut] = Field(..., description="Changes to apply.")


class ProposedChangeOut(BaseModel):
    """Wire model for a proposed change."""
    file_path: str
    new_content: str
    expected_old_content: Optional[str] = Field(
        default=None,
        description=(
            "If set, the server verifies the file still matches this "
            "content before applying. If it doesn't, the apply is "
            "rejected with 409 — the file changed since propose."
        ),
    )


class ApplyResponse(BaseModel):
    applied: List[str] = Field(..., description="File paths that were written.")
    rejected: List[dict] = Field(
        default_factory=list,
        description="Entries with {file_path, reason} for any change that was refused.",
    )


def apply_changes(
    sandbox: PathSandbox,
    changes: List[ProposedChangeOut],
) -> Tuple[List[str], List[dict]]:
    """Write each change to disk, verifying the old content first.

    Returns (applied_paths, rejected_entries). We never partially
    apply a single change — a rejected change is all-or-nothing
    per file. But we DO continue after a rejection so the client
    sees which ones succeeded.
    """
    applied: List[str] = []
    rejected: List[dict] = []
    for c in changes:
        try:
            candidate = sandbox.resolve(c.file_path)
        except SandboxViolation as exc:
            rejected.append({"file_path": c.file_path, "reason": str(exc)})
            continue
        if c.expected_old_content is not None:
            current = ""
            if candidate.exists():
                try:
                    current = candidate.read_text(encoding="utf-8", errors="replace")
                except Exception as exc:  # noqa: BLE001
                    rejected.append({
                        "file_path": c.file_path,
                        "reason": f"read failed: {exc}",
                    })
                    continue
            if current != c.expected_old_content:
                rejected.append({
                    "file_path": c.file_path,
                    "reason": "file changed since propose",
                })
                continue
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_text(c.new_content, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            rejected.append({
                "file_path": c.file_path,
                "reason": f"write failed: {exc}",
            })
            continue
        applied.append(c.file_path)
    return applied, rejected


__all__ = [
    "ProposedChange",
    "ProposedChangeOut",
    "ApplyRequest",
    "ApplyResponse",
    "ProposeFileWriterTool",
    "ProposePatchTool",
    "ProposeRenameTool",
    "build_propose_tool_list",
    "start_proposal",
    "end_proposal",
    "apply_changes",
]
