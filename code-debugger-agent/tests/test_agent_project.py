"""Tests for the AST-based project context loader."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from agent_project import (
    ClassSummary,
    FunctionSummary,
    ModuleSummary,
    ProjectContext,
    clear_cache,
    load_project_context,
    render_for_prompt,
)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_cache()
    yield
    clear_cache()


# ---------------------------------------------------------------------------
# Basic parsing
# ---------------------------------------------------------------------------
class TestLoadProjectContext:
    def test_empty_directory_returns_empty_context(self, tmp_path: Path):
        ctx = load_project_context(str(tmp_path))
        assert ctx.root == str(tmp_path.resolve())
        assert ctx.modules == ()
        assert ctx.mtime == 0.0

    def test_parses_simple_module(self, tmp_path: Path):
        (tmp_path / "hello.py").write_text(
            "def greet(name):\n"
            "    '''Say hi.'''\n"
            "    return f'hello {name}'\n",
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        assert len(ctx.modules) == 1
        mod = ctx.modules[0]
        assert mod.path == "hello.py"
        assert len(mod.functions) == 1
        fn = mod.functions[0]
        assert fn.name == "greet"
        assert fn.args == "(name)"
        assert fn.docstring == "Say hi."
        assert fn.line == 1
        assert fn.is_async is False

    def test_parses_class_with_methods(self, tmp_path: Path):
        (tmp_path / "models.py").write_text(
            "class User:\n"
            "    '''A user record.'''\n"
            "    def __init__(self, name: str):\n"
            "        self.name = name\n"
            "    async def save(self):\n"
            "        '''Persist.'''\n"
            "        pass\n",
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        mod = ctx.modules[0]
        assert len(mod.classes) == 1
        cls = mod.classes[0]
        assert cls.name == "User"
        assert cls.docstring == "A user record."
        assert len(cls.methods) == 2
        ctor = cls.methods[0]
        assert ctor.name == "__init__"
        assert ctor.args == "(self, name: str)"
        assert ctor.is_method is True
        save = cls.methods[1]
        assert save.is_async is True
        assert save.docstring == "Persist."

    def test_parses_class_with_bases(self, tmp_path: Path):
        (tmp_path / "sub.py").write_text(
            "class Base:\n    pass\n"
            "class Child(Base):\n    pass\n",
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        child = [c for c in ctx.modules[0].classes if c.name == "Child"][0]
        assert child.bases == ("Base",)

    def test_parses_module_docstring(self, tmp_path: Path):
        (tmp_path / "mod.py").write_text(
            "'''Module docstring.'''\n"
            "x = 1\n",
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        assert ctx.modules[0].docstring == "Module docstring."

    def test_parses_top_level_constants(self, tmp_path: Path):
        (tmp_path / "config.py").write_text(
            "MAX_SIZE = 1024\n"
            "NAME = 'agent'\n"
            "x = some_func()\n",  # not a constant — skip
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        constants = ctx.modules[0].constants
        assert "MAX_SIZE = 1024" in constants
        assert "NAME = 'agent'" in constants
        # Non-constant assignment is excluded.
        assert not any(c.startswith("x =") for c in constants)

    def test_parses_decorators(self, tmp_path: Path):
        (tmp_path / "api.py").write_text(
            "class API:\n"
            "    @staticmethod\n"
            "    def helper():\n"
            "        pass\n"
            "    @property\n"
            "    def name(self):\n"
            "        return 'x'\n",
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        methods = ctx.modules[0].classes[0].methods
        helper = next(m for m in methods if m.name == "helper")
        name = next(m for m in methods if m.name == "name")
        assert "staticmethod" in helper.decorators
        assert "property" in name.decorators

    def test_skips_syntax_errors(self, tmp_path: Path):
        (tmp_path / "good.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "bad.py").write_text("def broken(:\n", encoding="utf-8")
        ctx = load_project_context(str(tmp_path))
        paths = {m.path for m in ctx.modules}
        assert "good.py" in paths
        assert "bad.py" not in paths

    def test_skips_non_python_files(self, tmp_path: Path):
        (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "readme.md").write_text("# hi", encoding="utf-8")
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        ctx = load_project_context(str(tmp_path))
        assert {m.path for m in ctx.modules} == {"code.py"}

    def test_skips_hidden_and_cache_directories(self, tmp_path: Path):
        (tmp_path / "good.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / ".hidden").mkdir()
        (tmp_path / ".hidden" / "skip.py").write_text("y = 2\n", encoding="utf-8")
        (tmp_path / "__pycache__").mkdir()
        (tmp_path / "__pycache__" / "skip.py").write_text("z = 3\n", encoding="utf-8")
        (tmp_path / "venv").mkdir()
        (tmp_path / "venv" / "skip.py").write_text("w = 4\n", encoding="utf-8")
        ctx = load_project_context(str(tmp_path))
        assert {m.path for m in ctx.modules} == {"good.py"}

    def test_recurses_into_subdirectories(self, tmp_path: Path):
        sub = tmp_path / "pkg"
        sub.mkdir()
        (sub / "mod.py").write_text("x = 1\n", encoding="utf-8")
        ctx = load_project_context(str(tmp_path))
        # Path comparison: Windows uses backslashes, POSIX uses slashes.
        assert {Path(m.path).parts for m in ctx.modules} == {("pkg", "mod.py")}


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
class TestCaching:
    def test_second_call_returns_cached(self, tmp_path: Path):
        (tmp_path / "x.py").write_text("x = 1\n", encoding="utf-8")
        c1 = load_project_context(str(tmp_path))
        c2 = load_project_context(str(tmp_path))
        # Same object — the cache returned the first one.
        assert c1 is c2

    def test_cache_invalidates_on_file_change(self, tmp_path: Path):
        path = tmp_path / "x.py"
        path.write_text("x = 1\n", encoding="utf-8")
        c1 = load_project_context(str(tmp_path))
        # Bump mtime well past the previous one.
        future = time.time() + 10
        import os
        os.utime(path, (future, future))
        c2 = load_project_context(str(tmp_path))
        assert c1 is not c2

    def test_force_reparses(self, tmp_path: Path):
        (tmp_path / "x.py").write_text("x = 1\n", encoding="utf-8")
        c1 = load_project_context(str(tmp_path))
        c2 = load_project_context(str(tmp_path), force=True)
        # Same content, but force bypasses the cache — different object.
        assert c1 is not c2
        assert c1.modules == c2.modules

    def test_different_roots_have_separate_cache_entries(self, tmp_path: Path):
        a = tmp_path / "a"
        b = tmp_path / "b"
        a.mkdir()
        b.mkdir()
        (a / "x.py").write_text("x = 1\n", encoding="utf-8")
        (b / "y.py").write_text("y = 2\n", encoding="utf-8")
        ca = load_project_context(str(a))
        cb = load_project_context(str(b))
        assert ca is not cb
        assert {m.path for m in ca.modules} == {"x.py"}
        assert {m.path for m in cb.modules} == {"y.py"}


# ---------------------------------------------------------------------------
# Sandbox integration
# ---------------------------------------------------------------------------
class TestSandboxIntegration:
    def test_sandbox_skips_escaping_paths(self, tmp_path: Path):
        from agent_tools import PathSandbox
        # Sandbox rooted at a subdirectory; a file in a sibling
        # directory is outside the allowlist.
        sandbox_root = tmp_path / "allowed"
        sandbox_root.mkdir()
        (sandbox_root / "in.py").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "out.py").write_text("y = 2\n", encoding="utf-8")

        sandbox = PathSandbox(root=str(sandbox_root))
        ctx = load_project_context(str(tmp_path), sandbox=sandbox)
        # The walker discovers both files, but the sandbox filter
        # rejects paths that escape the sandbox root.
        assert {Path(m.path).parts for m in ctx.modules} == {("allowed", "in.py")}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
class TestRenderForPrompt:
    def test_renders_module_path(self, tmp_path: Path):
        (tmp_path / "hello.py").write_text(
            "'''Greet the world.'''\n"
            "def greet():\n"
            "    pass\n",
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        out = render_for_prompt(ctx)
        assert "Project:" in out
        assert "Modules: 1" in out
        assert "== hello.py ==" in out
        assert "Greet the world." in out
        assert "def greet():" in out

    def test_renders_class_with_methods(self, tmp_path: Path):
        (tmp_path / "m.py").write_text(
            "class Srv:\n"
            "    '''A service.'''\n"
            "    def start(self):\n"
            "        '''Begin.'''\n"
            "        pass\n",
            encoding="utf-8",
        )
        ctx = load_project_context(str(tmp_path))
        out = render_for_prompt(ctx)
        assert "class Srv:" in out
        assert "A service." in out
        assert "def start(self):" in out
        assert "Begin." in out

    def test_truncation_caps_output(self, tmp_path: Path):
        # Create enough modules to exceed a tiny cap.
        for i in range(20):
            (tmp_path / f"m{i}.py").write_text(f"x = {i}\n", encoding="utf-8")
        ctx = load_project_context(str(tmp_path))
        out = render_for_prompt(ctx, max_lines=10)
        # We always emit the truncation marker.
        assert "(truncated" in out
        # And we don't render every module.
        assert "== m0.py ==" in out
        assert "== m19.py ==" not in out


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class TestErrors:
    def test_missing_root_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_project_context(str(tmp_path / "does-not-exist"))
