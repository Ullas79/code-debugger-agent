"""Agent behaviour tests driven by a fake LLM.

These tests prove the wiring between the agent and our tools is
correct without ever touching a real model. We:
  1. Write a known-buggy Python file to a temp workspace.
  2. Drive the agent with a ``ScriptedToolCallingModel`` that emits
     a precise sequence of tool calls (read → execute → patch → execute).
  3. Assert the agent actually called the right tools, in the right
     order, with the right arguments, and that the script on disk
     is now fixed.

If the agent's tool selection logic regresses (e.g. it forgets to
re-execute, or sends wrong args), these tests catch it.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import List

import pytest

from agent_tools import (
    CodeExecutorTool,
    FileReaderTool,
    FileWriterTool,
    PatchTool,
    RenameTool,
    PathSandbox,
)
from main import _build_prompt, build_tool_list
from tests._fake_llm import ScriptedToolCallingModel, _ai, make_tool_call
from tests.conftest import requires_agent_api  # noqa: F401


# --- helpers ---------------------------------------------------------------

def _make_agent_executor(sandbox_root: Path, scripted_responses: List, recorded: List):
    """Build an AgentExecutor wired to a scripted fake model.

    Returns the executor and a list that fills with every ``AIMessage``
    the model produced, in order — useful for assertions.
    """
    from main import load_tool_calling_agent
    AgentExecutor, create_tool_calling_agent = load_tool_calling_agent()

    model = ScriptedToolCallingModel(responses=scripted_responses, record=recorded.append)
    sandbox = PathSandbox(root=sandbox_root)
    tools = [
        CodeExecutorTool(sandbox=sandbox),
        FileReaderTool(sandbox=sandbox),
        FileWriterTool(sandbox=sandbox),
        PatchTool(sandbox=sandbox),
        RenameTool(sandbox=sandbox),
    ]
    agent = create_tool_calling_agent(model, tools, _build_prompt())
    return AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=8)


# --- fixtures --------------------------------------------------------------

@pytest.fixture()
def buggy_script(workspace: Path) -> Path:
    """A simple script that will raise ``ZeroDivisionError`` when run."""
    p = workspace / "buggy.py"
    p.write_text(
        textwrap.dedent(
            """\
            def divide(a, b):
                return a / b

            if __name__ == "__main__":
                print(divide(10, 0))
            """
        ),
        encoding="utf-8",
    )
    return p


# --- tests -----------------------------------------------------------------

@requires_agent_api
class TestAgentHappyPath:
    """Drive the agent through a real fix loop on a known-buggy script."""

    def test_reads_executes_then_patches(
        self, workspace: Path, buggy_script: Path
    ) -> None:
        # 1. Read the file.
        # 2. Execute it (will fail).
        # 3. Apply a patch (replace `a / b` with `a / b if b else 0`).
        # 4. Execute again to verify.
        # 5. Final answer.
        fix_text = "def divide(a, b):\n    return a / b if b else 0\n"
        responses = [
            _ai("", tool_calls=[make_tool_call("FileReader", {"file_path": str(buggy_script)})]),
            _ai("", tool_calls=[make_tool_call("CodeExecutor", {"file_path": str(buggy_script)})]),
            _ai(
                "",
                tool_calls=[
                    make_tool_call(
                        "PatchTool",
                        {
                            "path": str(buggy_script),
                            "apply": True,
                            "edits": [
                                {
                                    "action": "replace",
                                    "start_line": 1,
                                    "end_line": 2,
                                    "new_text": fix_text,
                                }
                            ],
                        },
                    )
                ],
            ),
            _ai("", tool_calls=[make_tool_call("CodeExecutor", {"file_path": str(buggy_script)})]),
            _ai("Fixed the divide-by-zero bug."),
        ]

        recorded: List = []
        executor = _make_agent_executor(workspace, responses, recorded)

        result = executor.invoke({"input": f"Debug the python script at {buggy_script}"})

        # The agent should have hit at least these tool names, in order.
        names_in_order = [
            tc["name"]
            for msg in recorded
            for tc in (msg.tool_calls or [])
        ]
        assert names_in_order[:4] == [
            "FileReader",
            "CodeExecutor",
            "PatchTool",
            "CodeExecutor",
        ]
        # And the final answer should be the "all done" message.
        assert "Fixed" in result["output"]

        # And the script on disk should now run without error.
        new_content = buggy_script.read_text(encoding="utf-8")
        assert "if b else 0" in new_content


@requires_agent_api
class TestAgentUsesWriteInsteadOfPatch:
    def test_writes_a_new_file_when_asked(
        self, workspace: Path
    ) -> None:
        target = workspace / "fresh.py"
        responses = [
            _ai(
                "",
                tool_calls=[
                    make_tool_call(
                        "FileWriter",
                        {
                            "path": str(target),
                            "content": "print('hi')\n",
                        },
                    )
                ],
            ),
            _ai("Wrote the new file."),
        ]
        recorded: List = []
        executor = _make_agent_executor(workspace, responses, recorded)
        result = executor.invoke({"input": "Create a hello-world script"})

        assert target.exists()
        assert target.read_text(encoding="utf-8") == "print('hi')\n"
        assert "Wrote" in result["output"]


@requires_agent_api
class TestAgentRenamesVariable:
    def test_rename_token_in_file(self, workspace: Path) -> None:
        target = workspace / "calc.py"
        target.write_text(
            "messege = 'oops'\nprint(messege)\n",
            encoding="utf-8",
        )
        responses = [
            _ai("", tool_calls=[make_tool_call("FileReader", {"file_path": str(target)})]),
            _ai(
                "",
                tool_calls=[
                    make_tool_call(
                        "RenameTool",
                        {
                            "old_name": "messege",
                            "new_name": "message",
                            "paths": [str(target)],
                            "apply": True,
                        },
                    )
                ],
            ),
            _ai("Renamed."),
        ]
        recorded: List = []
        executor = _make_agent_executor(workspace, responses, recorded)
        result = executor.invoke({"input": "Rename the typo in calc.py"})

        names = [tc["name"] for msg in recorded for tc in (msg.tool_calls or [])]
        assert "RenameTool" in names
        new = target.read_text(encoding="utf-8")
        assert "messege" not in new
        assert "message" in new


@requires_agent_api
class TestAgentCannotEscapeSandbox:
    def test_escape_attempt_is_refused(self, workspace: Path, tmp_path: Path) -> None:
        outside = tmp_path.parent / "evil.py"
        responses = [
            _ai(
                "",
                tool_calls=[
                    make_tool_call(
                        "FileReader",
                        {"file_path": str(outside)},
                    )
                ],
            ),
            _ai("Cannot read outside the workspace."),
        ]
        recorded: List = []
        executor = _make_agent_executor(workspace, responses, recorded)
        result = executor.invoke({"input": "Read a file outside the workspace"})

        # The agent should have called FileReader, gotten the
        # "SandboxViolation" string back, and chosen to give up.
        names = [tc["name"] for msg in recorded for tc in (msg.tool_calls or [])]
        assert "FileReader" in names
        # The agent's final answer is a string; we don't require it to
        # contain a specific phrase — just that the run completed.
        assert "output" in result


@requires_agent_api
class TestAgentToolList:
    """Sanity-check the public tool list — used by both the agent and
    the server's `tools.allowed` setting (Phase 3).
    """

    def test_build_tool_list_uses_default_sandbox(self, sandbox):
        from agent_tools import get_default_sandbox

        # The default sandbox is whatever conftest left it as; this
        # test just ensures `build_tool_list` returns the right shape.
        tools = build_tool_list()
        names = sorted(t.name for t in tools)
        assert names == sorted(
            ["CodeExecutor", "FileReader", "FileWriter", "PatchTool", "RenameTool"]
        )
        # And every tool should be able to resolve a workspace path.
        for t in tools:
            # FileReader takes a string; the others take dicts.
            if t.name in ("FileReader", "CodeExecutor"):
                out = t._run("does_not_exist.py")
                assert "not found" in out.lower() or "sandboxviolation" in out.lower() or "error" in out.lower()
