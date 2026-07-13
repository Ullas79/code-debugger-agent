"""AST-based project context loader.

When the agent is asked to debug a file inside a project, it benefits
from knowing what else is in the project: what functions exist, what
classes, what modules import what. Loading every file on every request
is wasteful — the project structure changes infrequently, and parsing
is expensive.

This module:

1. Walks a directory tree (respecting the ``PathSandbox`` allowlist).
2. Parses each ``.py`` file with the ``ast`` module.
3. Extracts a compact summary: module docstring, top-level functions,
   top-level classes (and their methods), top-level assignments.
4. Caches the result keyed by directory mtime (max mtime across all
   ``.py`` files in the tree). If the mtime hasn't changed, we
   return the cached summary.

Why mtime and not file content hash? Parsing every file to compute a
hash would defeat the purpose of caching. Mtime is a cheap proxy:
"nothing changed since the last parse." It's not perfect (mtime can
go backwards, or change without content changing), but it's the
standard heuristic and good enough for a local debugging tool.

Why not use the AST cache from the standard library? Python 3.9+
ships ``ast.PyCF_ONLY_AST`` which is fast, but it returns the full
AST — we want a compact summary. Parsing to AST and walking it is
the same cost as using the cache flag, and gives us control over
what we keep.

Hardware note: this runs inside the FastAPI process. On an 8 GB
machine, parsing a few hundred files is fine (a few hundred ms at
most). We don't spawn subprocesses.
"""

from __future__ import annotations

import ast
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from agent_tools import PathSandbox

logger = logging.getLogger("agent.project_context")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FunctionSummary:
    """Compact view of a function or method."""
    name: str
    args: str  # e.g. "(self, x: int, y: str = 'hi')"
    docstring: str
    line: int
    decorators: Tuple[str, ...] = field(default_factory=tuple)
    is_async: bool = False
    is_method: bool = False


@dataclass(frozen=True)
class ClassSummary:
    """Compact view of a class."""
    name: str
    bases: Tuple[str, ...]
    docstring: str
    methods: Tuple[FunctionSummary, ...]
    line: int


@dataclass(frozen=True)
class ModuleSummary:
    """Compact view of a single .py file."""
    path: str  # relative to project root
    docstring: str
    functions: Tuple[FunctionSummary, ...]
    classes: Tuple[ClassSummary, ...]
    # Top-level ``name = ...`` assignments whose right-hand side is a
    # constant. Useful for "what constants does this module define".
    constants: Tuple[str, ...]


@dataclass(frozen=True)
class ProjectContext:
    """Summary of every Python file under a project root."""
    root: str
    modules: Tuple[ModuleSummary, ...]
    # Max mtime across all .py files we parsed. Cache key: if this
    # value is unchanged on the next call, the cache is fresh.
    mtime: float
    # Wall-clock time we spent building this context.
    build_seconds: float


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def _fmt_args(args: ast.arguments) -> str:
    """Render an ``ast.arguments`` as a compact string.

    Keeps the full signature: arg names, annotations, defaults. We
    don't try to be clever — the agent uses this to understand
    call sites, so fidelity matters more than brevity.
    """
    parts: List[str] = []

    posonly = list(getattr(args, "posonlyargs", []))
    regular = list(args.args)
    all_pos = posonly + regular
    defaults = list(args.defaults)

    # Defaults align right: fill missing slots at the start.
    pad = len(all_pos) - len(defaults)
    defaults = [None] * pad + defaults

    for arg, default in zip(all_pos, defaults):
        ann = ast.unparse(arg.annotation) if arg.annotation else ""
        piece = arg.arg
        if ann:
            piece += f": {ann}"
        if default is not None:
            piece += f" = {ast.unparse(default)}"
        parts.append(piece)

    if args.vararg:
        ann = ast.unparse(args.vararg.annotation) if args.vararg.annotation else ""
        piece = "*" + args.vararg.arg
        if ann:
            piece += f": {ann}"
        parts.append(piece)
    elif args.kwonlyargs:
        parts.append("*")

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        ann = ast.unparse(arg.annotation) if arg.annotation else ""
        piece = arg.arg
        if ann:
            piece += f": {ann}"
        if default is not None:
            piece += f" = {ast.unparse(default)}"
        parts.append(piece)

    if args.kwarg:
        ann = ast.unparse(args.kwarg.annotation) if args.kwarg.annotation else ""
        piece = "**" + args.kwarg.arg
        if ann:
            piece += f": {ann}"
        parts.append(piece)

    return "(" + ", ".join(parts) + ")"


def _get_docstring(node: ast.AST) -> str:
    """Return the docstring of a module/class/function, or empty."""
    if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return ""
    body = node.body
    if not body:
        return ""
    first = body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return first.value.value.strip()
    return ""


def _get_decorators(node: ast.AST) -> Tuple[str, ...]:
    """Render the decorators on a function or class as strings."""
    if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return ()
    return tuple(ast.unparse(d) for d in node.decorator_list)


def _summarise_function(node: ast.AST, is_method: bool = False) -> FunctionSummary:
    """Build a FunctionSummary from a FunctionDef or AsyncFunctionDef."""
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    return FunctionSummary(
        name=node.name,
        args=_fmt_args(node.args),
        docstring=_get_docstring(node),
        line=node.lineno,
        decorators=_get_decorators(node),
        is_async=isinstance(node, ast.AsyncFunctionDef),
        is_method=is_method,
    )


def _summarise_class(node: ast.ClassDef) -> ClassSummary:
    """Build a ClassSummary from a ClassDef, recursing into methods."""
    methods: List[FunctionSummary] = []
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods.append(_summarise_function(child, is_method=True))
    bases = tuple(ast.unparse(b) for b in node.bases)
    return ClassSummary(
        name=node.name,
        bases=bases,
        docstring=_get_docstring(node),
        methods=tuple(methods),
        line=node.lineno,
    )


def _summarise_module(path: Path, source: str) -> Optional[ModuleSummary]:
    """Parse one file and return its ModuleSummary, or None on syntax error."""
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        logger.debug("Skipping %s: syntax error at line %d", path, exc.lineno or 0)
        return None

    functions: List[FunctionSummary] = []
    classes: List[ClassSummary] = []
    constants: List[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(_summarise_function(node))
        elif isinstance(node, ast.ClassDef):
            classes.append(_summarise_class(node))
        elif isinstance(node, ast.Assign):
            # Top-level ``NAME = <const>`` — capture the name.
            for target in node.targets:
                if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                    constants.append(f"{target.id} = {ast.unparse(node.value)}")

    return ModuleSummary(
        path=str(path),
        docstring=_get_docstring(tree),
        functions=tuple(functions),
        classes=tuple(classes),
        constants=tuple(constants),
    )


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
class _ContextCache:
    """Thread-safe mtime-keyed cache for ProjectContext.

    One entry per (root_path, max_mtime). We keep at most one entry
    per root — the cache is small (one project per server typically)
    and we want O(1) lookups.

    Thread safety: the lock is held only for the dict access, not for
    the parse — concurrent calls with different roots can parse in
    parallel. Concurrent calls with the same root serialise on the
    lock; the second one will see the first's result if the mtime
    matches.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: Dict[str, ProjectContext] = {}

    def get(self, root: str, mtime: float) -> Optional[ProjectContext]:
        with self._lock:
            entry = self._data.get(root)
            if entry is None:
                return None
            if entry.mtime < mtime:
                return None
            return entry

    def put(self, ctx: ProjectContext) -> None:
        with self._lock:
            self._data[ctx.root] = ctx

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_cache = _ContextCache()


def clear_cache() -> None:
    """Drop all cached contexts. Test-only."""
    _cache.clear()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _max_mtime(root: Path) -> float:
    """Return the max mtime of any ``.py`` file under ``root``.

    We don't recurse into hidden dirs, ``__pycache__``, virtualenvs,
    or anything that's obviously not source. The 5-second ``os.stat``
    is the same on POSIX and Windows.
    """
    max_mt = 0.0
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune: skip hidden dirs, caches, virtualenvs, build dirs.
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".")
            and d not in {"__pycache__", "node_modules", "venv", ".venv", "out", "build", "dist"}
        ]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            p = Path(dirpath) / name
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            if mt > max_mt:
                max_mt = mt
    return max_mt


def load_project_context(
    root: str,
    sandbox: Optional[PathSandbox] = None,
    *,
    force: bool = False,
) -> ProjectContext:
    """Build a ProjectContext for ``root``.

    Args:
        root: absolute or sandbox-relative path to the project root.
        sandbox: if given, paths that escape the sandbox are skipped
            (defence in depth — the sandbox is the same one the
            agent's tools use).
        force: if True, ignore the cache and re-parse.

    Returns:
        A ProjectContext with one ModuleSummary per parseable .py file.

    Raises:
        FileNotFoundError: ``root`` doesn't exist or isn't a directory.
    """
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Project root not found: {root}")

    mtime = _max_mtime(root_path)
    if not force:
        cached = _cache.get(str(root_path), mtime)
        if cached is not None:
            return cached

    start = time.monotonic()
    modules: List[ModuleSummary] = []

    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".")
            and d not in {"__pycache__", "node_modules", "venv", ".venv", "out", "build", "dist"}
        ]
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            p = Path(dirpath) / name
            # Sandbox check: the file's absolute path must be inside
            # the sandbox root. We don't go through ``sandbox.resolve``
            # because that interprets the path as relative to the
            # sandbox root — we want to check the absolute file path.
            if sandbox is not None:
                try:
                    if not p.resolve().is_relative_to(Path(sandbox.root).resolve()):
                        continue
                except OSError:
                    continue
            try:
                source = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = p.relative_to(root_path)
            summary = _summarise_module(rel, source)
            if summary is not None:
                modules.append(summary)

    ctx = ProjectContext(
        root=str(root_path),
        modules=tuple(modules),
        mtime=mtime,
        build_seconds=time.monotonic() - start,
    )
    _cache.put(ctx)
    return ctx


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_for_prompt(ctx: ProjectContext, max_lines: int = 400) -> str:
    """Render a ProjectContext as a human-readable string for the LLM.

    The agent injects this into its prompt so it can see the project
    structure. We keep it compact (``max_lines`` cap) — the agent
    should ask for full file content via FileReaderTool when it needs
    details, not get everything up front.
    """
    lines: List[str] = [f"Project: {ctx.root}", f"Modules: {len(ctx.modules)}", ""]
    for mod in ctx.modules:
        lines.append(f"== {mod.path} ==")
        if mod.docstring:
            lines.append(f"  {mod.docstring.splitlines()[0]}")
        for cls in mod.classes:
            bases = f"({', '.join(cls.bases)})" if cls.bases else ""
            lines.append(f"  class {cls.name}{bases}:  (line {cls.line})")
            if cls.docstring:
                lines.append(f"    {cls.docstring.splitlines()[0]}")
            for m in cls.methods:
                async_kw = "async " if m.is_async else ""
                lines.append(f"    {async_kw}def {m.name}{m.args}:  (line {m.line})")
                if m.docstring:
                    lines.append(f"      {m.docstring.splitlines()[0]}")
        for fn in mod.functions:
            async_kw = "async " if fn.is_async else ""
            lines.append(f"  {async_kw}def {fn.name}{fn.args}:  (line {fn.line})")
            if fn.docstring:
                lines.append(f"    {fn.docstring.splitlines()[0]}")
        for c in mod.constants:
            lines.append(f"  {c}")
        lines.append("")
        if len(lines) >= max_lines:
            lines.append(f"... (truncated at {max_lines} lines; use FileReader for details)")
            break
    return "\n".join(lines)


__all__ = [
    "FunctionSummary",
    "ClassSummary",
    "ModuleSummary",
    "ProjectContext",
    "load_project_context",
    "render_for_prompt",
    "clear_cache",
]
