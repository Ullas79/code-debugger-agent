# manual_test.py
"""
Manual test script for the code-debugger-agent project.

Purpose:
- Validate that `create_debugging_agent` from `main.py` and the `server` endpoint can be used
  without making any external API calls.
- This script uses fake modules to avoid network/LLM access while verifying logic flow.

How to run:
> cd code-debugger-agent
> python manual_test.py

What it tests:
1. Loading of `main.py` and `server.py` using safe fake modules for `langchain` and `pydantic`.
2. Creation of a debugging agent (FakeAgentExecutor) in `create_debugging_agent`.
3. Agent invocation behavior and server endpoint behavior (no external calls).
4. FileReader tool (reads file contents safely).

Notes:
- This script injects safe, local fake modules into `sys.modules` prior to importing project files,
  which prevents real LangChain or pydantic dependencies from being used.
- The script creates a temporary Python file with a known bug ("messege" typo) and tests that
  the fake agent "fixes" it by string replacement.
"""

import asyncio
import importlib.util
import logging
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("manual_test")

# ---------------------------------------------------------------------
# Fake objects for "langchain" style imports and pydantic.SecretStr
# ---------------------------------------------------------------------


class FakeChatOpenAI:
    """A safe, no-network replacement for the real ChatOpenAI."""

    def __init__(
        self,
        model: str = None,
        api_key: Any = None,
        base_url: str = None,
        temperature: float = 0,
    ):
        LOGGER.info(
            f"[FakeChatOpenAI] Created with model={model}, base_url={base_url}, temperature={temperature}"
        )
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature

    def __repr__(self):
        return f"<FakeChatOpenAI model={self.model}>"


class FakePromptTemplate:
    """Fake PromptTemplate.from_template that returns the template string directly."""

    @staticmethod
    def from_template(template: str) -> str:
        return template


class FakeCompiledStateGraph:
    """Fake CompiledStateGraph that simulates the new langchain agent API."""

    def __init__(self, model, tools, system_prompt=None):
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt

    def invoke(self, arguments):
        """
        Simulate invoking the new agent graph.
        - Expects {'messages': [HumanMessage, ...]}
        - Returns {'messages': [AIMessage with corrected code]}
        """
        from typing import List, Dict, Any

        messages = arguments.get("messages", [])
        input_text = ""
        for msg in messages:
            if hasattr(msg, 'content'):
                input_text = msg.content
                break

        LOGGER.info(f"[FakeCompiledStateGraph] Called invoke with input: {input_text[:100]}")

        # Parse file path from input
        prefix = "Debug the python script at "
        file_path = None
        if prefix in input_text:
            file_path = input_text.split(prefix, 1)[1].strip()
        else:
            parts = input_text.split()
            for pt in parts:
                if pt.endswith(".py"):
                    file_path = pt
                    break

        if not file_path:
            from langchain_core.messages import AIMessage
            return {"messages": [AIMessage(content="No file path provided in the input")]}

        file_path = os.path.abspath(file_path)

        if not os.path.exists(file_path):
            from langchain_core.messages import AIMessage
            return {"messages": [AIMessage(content=f"File not found: {file_path}")]}

        with open(file_path, "r", encoding="utf-8") as fh:
            src = fh.read()

        corrected = src.replace("messege", "message")

        if corrected == src:
            from langchain_core.messages import AIMessage
            return {"messages": [AIMessage(content="No changes required")]}
        else:
            from langchain_core.messages import AIMessage
            return {"messages": [AIMessage(content=corrected)]}


class FakeCreateAgent:
    """Fake create_agent function that returns a FakeCompiledStateGraph."""

    def __call__(self, model, tools, system_prompt=None, **kwargs):
        return FakeCompiledStateGraph(model, tools, system_prompt)


# ---------------------------------------------------------------------
# Helpers to inject fake modules and import project files safely
# ---------------------------------------------------------------------


def inject_fake_langchain_and_pydantic():
    """
    Inject minimal fake modules for:
    - langchain_openai      (ChatOpenAI)
    - langchain.tools       (BaseTool)
    - langchain.agents      (AgentExecutor, create_react_agent)
    - langchain_core.prompts (PromptTemplate)
    - pydantic.SecretStr
    This prevents the real packages from being imported and avoids external calls.
    """
    # Fake pydantic if not already present
    if "pydantic" not in sys.modules:
        pyd_mod = types.ModuleType("pydantic")

        class SecretStr:
            def __init__(self, data):
                self._data = data

            def get_secret_value(self):
                return self._data

            def __repr__(self):
                return "SecretStr(***)"

        class BaseModel:
            """Minimal pydantic BaseModel replacement for tests.

            Supports:
            - simple instantiation via kwargs (assigns them as attributes)
            - a basic .dict() to expose attributes as a dict
            This is sufficient to define typed subclasses like `DebugRequest(BaseModel)`.
            """

            def __init__(self, **data):
                for k, v in data.items():
                    setattr(self, k, v)

            def dict(self):
                return self.__dict__.copy()

            def __repr__(self):
                return f"BaseModel({self.__dict__})"

        pyd_mod.SecretStr = SecretStr
        pyd_mod.BaseModel = BaseModel
        sys.modules["pydantic"] = pyd_mod
        LOGGER.info("Injected fake 'pydantic' module")

    # Ensure "langchain" package exists in sys.modules so we can set submodules
    if "langchain" not in sys.modules:
        lang_mod = types.ModuleType("langchain")
        sys.modules["langchain"] = lang_mod

    # langchain.tools
    if "langchain.tools" not in sys.modules:
        tools_mod = types.ModuleType("langchain.tools")

        class BaseTool(object):
            """A minimal BaseTool used only for structural compatibility with agent_tools.py"""

            def _run(self, *args, **kwargs):
                raise NotImplementedError()

            async def _arun(self, *args, **kwargs):
                return self._run(*args, **kwargs)

        tools_mod.BaseTool = BaseTool
        sys.modules["langchain.tools"] = tools_mod
        sys.modules["langchain"].tools = tools_mod
        LOGGER.info("Injected fake 'langchain.tools' module")

    # langchain.agents - new API uses create_agent
    if "langchain.agents" not in sys.modules:
        agents_mod = types.ModuleType("langchain.agents")
        # Provide the new create_agent function
        agents_mod.create_agent = FakeCreateAgent()
        sys.modules["langchain.agents"] = agents_mod
        sys.modules["langchain"].agents = agents_mod
        LOGGER.info(
            "Injected fake 'langchain.agents' module with create_agent"
        )

    # langchain_openai
    if "langchain_openai" not in sys.modules:
        openai_mod = types.ModuleType("langchain_openai")
        openai_mod.ChatOpenAI = FakeChatOpenAI
        sys.modules["langchain_openai"] = openai_mod
        LOGGER.info("Injected fake 'langchain_openai' module")

    # langchain_core.prompts
    if "langchain_core" not in sys.modules:
        core_mod = types.ModuleType("langchain_core")
        sys.modules["langchain_core"] = core_mod
    if "langchain_core.prompts" not in sys.modules:
        prompts_mod = types.ModuleType("langchain_core.prompts")
        prompts_mod.PromptTemplate = FakePromptTemplate
        sys.modules["langchain_core.prompts"] = prompts_mod
        sys.modules["langchain_core"].prompts = prompts_mod
        LOGGER.info("Injected fake 'langchain_core.prompts' module with PromptTemplate")

    # langchain_core.messages - needed for HumanMessage, AIMessage
    if "langchain_core.messages" not in sys.modules:
        messages_mod = types.ModuleType("langchain_core.messages")

        class BaseMessage:
            def __init__(self, content):
                self.content = content

        class HumanMessage(BaseMessage):
            def __init__(self, content):
                super().__init__(content)

        class AIMessage(BaseMessage):
            def __init__(self, content):
                super().__init__(content)

        messages_mod.BaseMessage = BaseMessage
        messages_mod.HumanMessage = HumanMessage
        messages_mod.AIMessage = AIMessage
        sys.modules["langchain_core.messages"] = messages_mod
        sys.modules["langchain_core"].messages = messages_mod
        LOGGER.info("Injected fake 'langchain_core.messages' module with HumanMessage, AIMessage")

    # fastapi (minimal fake injection to avoid importing real FastAPI/Pydantic dependencies)
    if "fastapi" not in sys.modules:
        fastapi_mod = types.ModuleType("fastapi")

        class FastAPI:
            """Minimal fake FastAPI that supports .get and .post decorators used in server.py."""

            def __init__(self, *args, **kwargs):
                # store route info for inspection, but there's no runtime server needed
                self._routes = []

            def get(self, path):
                def decorator(func):
                    # record the GET route and return the original function unchanged
                    self._routes.append(("GET", path, func))
                    return func

                return decorator

            def post(self, path):
                def decorator(func):
                    # record the POST route and return the original function unchanged
                    self._routes.append(("POST", path, func))
                    return func

                return decorator

        fastapi_mod.FastAPI = FastAPI
        sys.modules["fastapi"] = fastapi_mod
        LOGGER.info("Injected fake 'fastapi' module with FastAPI")


def import_module_from_path(module_name: str, file_path: Path):
    """
    Import a module from a specific file path using importlib.util,
    ensuring that module_name is used for subsequent imports.
    If the module is already in sys.modules, it will be reloaded from disk.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Module file not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    module = importlib.util.module_from_spec(spec)
    # Overwrite existing module if present
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    LOGGER.info(f"Imported module {module_name} from {file_path}")
    return module


# ---------------------------------------------------------------------
# Testing functions
# ---------------------------------------------------------------------


def run_manual_tests():
    repo_dir = Path(__file__).resolve().parent
    main_file = repo_dir / "main.py"
    server_file = repo_dir / "server.py"
    buggy_script_file = repo_dir / "buggy_script.py"

    LOGGER.info("Injecting fake modules to avoid external dependencies.")
    inject_fake_langchain_and_pydantic()

    # Step 1: import agent_tools to make sure tools are available and safe to import
    try:
        agent_tools = import_module_from_path(
            "agent_tools", repo_dir / "agent_tools.py"
        )
    except Exception as e:
        LOGGER.error("Failed to import agent_tools: %s", e)
        return 1

    # Step 2: Import main (it will use our fakes since they are injected in sys.modules)
    try:
        main = import_module_from_path("main", main_file)
    except Exception as e:
        LOGGER.error("Failed to import main: %s", e)
        return 1

    # Step 3: Import server (server imports create_debugging_agent from main; because we loaded main,
    # server will refer to our patched main).
    try:
        server = import_module_from_path("server", server_file)
    except Exception as e:
        LOGGER.error("Failed to import server: %s", e)
        return 1

    print("\n--- Running Tests ---\n")

    # Test A: Creating the debugging agent
    try:
        # create_debugging_agent returns a CompiledStateGraph (FakeCompiledStateGraph with our injection)
        fake_agent_executor = main.create_debugging_agent(str(buggy_script_file))
        if isinstance(fake_agent_executor, FakeCompiledStateGraph):
            print("PASS: create_debugging_agent returned a FakeCompiledStateGraph instance")
        else:
            print(
                "FAIL: create_debugging_agent did not return a FakeCompiledStateGraph (got: %r)"
                % type(fake_agent_executor)
            )
    except Exception as e:
        print("ERROR: create_debugging_agent raised an exception:", e)
        return 1

    # Test B: AgentExecutor.invoke on a small temp file with a known bug ("messege")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tmp:
        tmp.write("def greet():\n")
        tmp.write('    messege = "Hello, manual test!"\n')
        tmp.write("    print(messege)\n\n")
        tmp.write("greet()\n")
        tmp_file_path = tmp.name

    try:
        # Invoke using the FakeCompiledStateGraph (new API expects messages)
        from langchain_core.messages import HumanMessage
        invoke_input = {"messages": [HumanMessage(content=f"Debug the python script at {tmp_file_path}")]}
        invoke_result = fake_agent_executor.invoke(invoke_input)
        print(f"Agent invoke returned: {invoke_result!r}")

        if isinstance(invoke_result, dict) and "messages" in invoke_result:
            messages = invoke_result["messages"]
            if messages and hasattr(messages[-1], 'content'):
                output_text = messages[-1].content
                if "message" in output_text and "messege" not in output_text:
                    print("PASS: FakeCompiledStateGraph 'fixed' the typo as expected.")
                elif output_text == "No changes required":
                    print("INFO: FakeCompiledStateGraph reported no changes required.")
                else:
                    print("WARN: Unexpected agent output:", output_text)
            else:
                print("FAIL: Agent invoke returned unexpected messages format:", messages)
        else:
            print("FAIL: Agent invoke returned unexpected shape:", invoke_result)
    except Exception as e:
        print("ERROR: Invoking agent raised an exception:", e)
        os.unlink(tmp_file_path)
        return 1

    # Test C: Confirm server endpoint returns the same 'corrected code' value
    try:
        # The server endpoint expects a request object with attribute file_path
        class SimpleReq:
            def __init__(self, file_path):
                self.file_path = file_path

        # Ensure server's create_debugging_agent uses our main.create_debugging_agent (it should if imported after)
        # If server has a different reference to create_debugging_agent we patch it in the server module
        if (
            getattr(server, "create_debugging_agent", None)
            is not main.create_debugging_agent
        ):
            server.create_debugging_agent = main.create_debugging_agent

        req = SimpleReq(tmp_file_path)

        # Call the async endpoint function:
        server_result = asyncio.run(server.debug_code_endpoint(req))
        print("Server endpoint returned:", server_result)

        # Extract expected output from invoke_result (new format)
        expected_output = None
        if isinstance(invoke_result, dict) and "messages" in invoke_result:
            messages = invoke_result["messages"]
            if messages and hasattr(messages[-1], 'content'):
                expected_output = messages[-1].content

        actual_output = server_result.get("corrected_code", None)

        if expected_output == actual_output:
            print("PASS: server returned the expected output.")
        else:
            print(
                "FAIL: server output mismatch. expected=%r, actual=%r"
                % (expected_output, actual_output)
            )
    except Exception as e:
        print("ERROR: Calling server.debug_code_endpoint failed:", e)
        os.unlink(tmp_file_path)
        return 1

    # Test D: Check FileReaderTool directly
    try:
        # Create instance from imported agent_tools module
        FileReaderTool = agent_tools.FileReaderTool
        fr = FileReaderTool()
        fr_output = fr._run(tmp_file_path)
        if "messege" in fr_output:
            print(
                "PASS: FileReaderTool successfully read the file (contains 'messege')."
            )
        else:
            print("WARN: FileReaderTool read file but content not as expected.")
    except Exception as e:
        print("ERROR: FileReaderTool read failed:", e)
        os.unlink(tmp_file_path)
        return 1

    # Test E: Check FileWriterTool directly
    try:
        # Prepare a repo-local file that FileWriterTool can modify (the tool disallows writing outside repo)
        repo_local_path = repo_dir / "manual_test_write.py"
        # Write buggy (old) content to the repo-local test file
        with open(repo_local_path, "w", encoding="utf-8") as tf:
            tf.write("def greet():\n")
            tf.write('    messege = "Hello, manual test!"\n')
            tf.write("    print(messege)\n\n")
            tf.write("greet()\n")

        # Create instance of FileWriterTool
        FileWriterTool = agent_tools.FileWriterTool
        fw = FileWriterTool()

        corrected_content = (
            "def greet():\n"
            '    message = "Hello, manual test!"\n'
            "    print(message)\n\n"
            "greet()\n"
        )

        payload = {
            "path": repo_local_path.name,
            "content": corrected_content,
            "backup": True,
            "diff": True,
            "force": False,
        }

        # Run the FileWriterTool (it supports dict inputs)
        fw_output = fw._run(payload)
        print(f"FileWriterTool returned: {fw_output!r}")

        # Basic validation: wrote file, diff present and typo removed
        if (
            "Wrote file" in fw_output
            and "DIFF:" in fw_output
            and ("-    messege" in fw_output and "+    message" in fw_output)
        ):
            print("PASS: FileWriterTool performed write and produced expected diff.")
        else:
            print("WARN: FileWriterTool output unexpected:", fw_output)

    except Exception as e:
        print("ERROR: FileWriterTool failed:", e)
        # Attempt to remove both the temporary file used earlier and this repo-local file if present
        try:
            os.unlink(tmp_file_path)
        except Exception:
            pass
        try:
            if "repo_local_path" in locals() and repo_local_path.exists():
                repo_local_path.unlink()
        except Exception:
            pass
        return 1

    # Test F: Check PatchTool preview (no apply)
    try:
        repo_patch_path = repo_dir / "manual_test_patch_preview.py"
        with open(repo_patch_path, "w", encoding="utf-8") as pf:
            pf.write("def greet():\n")
            pf.write('    messege = "Hello, manual test patch preview!"\n')
            pf.write("    print(messege)\n\n")
            pf.write("greet()\n")

        PatchTool = agent_tools.PatchTool
        pt = PatchTool()

        patch_preview_payload = {
            "path": repo_patch_path.name,
            "edits": [
                {
                    "action": "replace",
                    "start_line": 2,
                    "end_line": 3,
                    "new_text": '    message = "Hello, manual test patch preview!"\n    print(message)\n',
                }
            ],
            "apply": False,
            "backup": True,
            "diff": True,
        }

        pt_preview_output = pt._run(patch_preview_payload)
        print(f"PatchTool preview returned: {pt_preview_output!r}")

        if (
            "PREVIEW:" in pt_preview_output
            and "-    messege" in pt_preview_output
            and "+    message" in pt_preview_output
        ):
            print("PASS: PatchTool PREVIEW diff shows expected changes.")
        else:
            print("WARN: PatchTool preview unexpected:", pt_preview_output)

    except Exception as e:
        print("ERROR: PatchTool preview failed:", e)
        # Attempt cleanup of generated files
        try:
            os.unlink(tmp_file_path)
        except Exception:
            pass
        try:
            if "repo_local_path" in locals() and repo_local_path.exists():
                repo_local_path.unlink()
        except Exception:
            pass
        try:
            if "repo_patch_path" in locals() and repo_patch_path.exists():
                repo_patch_path.unlink()
        except Exception:
            pass
        return 1

    # Test G: Check PatchTool apply (apply=True)
    try:
        # Reuse same patch payload but set apply to True
        patch_apply_payload = dict(patch_preview_payload)
        patch_apply_payload["apply"] = True

        pt_apply_output = pt._run(patch_apply_payload)
        print(f"PatchTool apply returned: {pt_apply_output!r}")

        if (
            "APPLIED:" in pt_apply_output
            and repo_patch_path.name in pt_apply_output
            and "+    message" in pt_apply_output
        ):
            print("PASS: PatchTool applied changes and reported success.")
        else:
            print("WARN: PatchTool apply unexpected:", pt_apply_output)

        # Verify on-disk content changed accordingly
        with open(repo_patch_path, "r", encoding="utf-8") as rf:
            new_src = rf.read()
        if "messege" not in new_src and "message" in new_src:
            print("PASS: Patch file content updated successfully.")
        else:
            print("WARN: On-disk content not updated as expected:", new_src)

    except Exception as e:
        print("ERROR: PatchTool apply failed:", e)
        # Attempt cleanup
        try:
            os.unlink(tmp_file_path)
        except Exception:
            pass
        try:
            if "repo_local_path" in locals() and repo_local_path.exists():
                repo_local_path.unlink()
        except Exception:
            pass
        try:
            if "repo_patch_path" in locals() and repo_patch_path.exists():
                repo_patch_path.unlink()
        except Exception:
            pass
        return 1

    # Test H: PatchTool insert + delete operations combined
    try:
        repo_patch_insdel_path = repo_dir / "manual_test_patch_insdel.py"
        # Write content with the messege typo again
        with open(repo_patch_insdel_path, "w", encoding="utf-8") as pf:
            pf.write("def greet():\n")
            pf.write('    messege = "Hello, manual test patch insdel!"\n')
            pf.write("    print(messege)\n\n")
            pf.write("greet()\n")

        pt_insdel = PatchTool()

        # Use delete + insert: delete the messege line, then insert the new message line
        insdel_payload = {
            "path": repo_patch_insdel_path.name,
            "edits": [
                {"action": "delete", "start_line": 2, "end_line": 2, "new_text": ""},
                {
                    "action": "insert",
                    "line": 2,
                    "position": "before",
                    "new_text": '    message = "Inserted message via PatchTool!"\n',
                },
            ],
            "apply": True,
            "backup": True,
            "diff": True,
        }

        pt_insdel_output = pt_insdel._run(insdel_payload)
        print(f"PatchTool insert+delete returned: {pt_insdel_output!r}")

        if (
            "APPLIED:" in pt_insdel_output
            and "-    messege" in pt_insdel_output
            and "+    message" in pt_insdel_output
        ):
            print("PASS: PatchTool insert+delete apply produced expected diff.")
        else:
            print("WARN: PatchTool insert+delete unexpected output:", pt_insdel_output)

        # Verify file content now contains the inserted 'message' text and no 'messege'
        with open(repo_patch_insdel_path, "r", encoding="utf-8") as rf:
            verify_src = rf.read()
        if (
            "messege" not in verify_src
            and "Inserted message via PatchTool!" in verify_src
        ):
            print("PASS: Insert+Delete applied correctly on-disk.")
        else:
            print(
                "WARN: Insert+Delete did not update on-disk content as expected:",
                verify_src,
            )

    except Exception as e:
        print("ERROR: PatchTool insert+delete failed:", e)
        # Cleanup attempts
        try:
            os.unlink(tmp_file_path)
        except Exception:
            pass
        try:
            if "repo_local_path" in locals() and repo_local_path.exists():
                repo_local_path.unlink()
        except Exception:
            pass
        try:
            if "repo_patch_path" in locals() and repo_patch_path.exists():
                repo_patch_path.unlink()
        except Exception:
            pass
        try:
            if "repo_patch_insdel_path" in locals() and repo_patch_insdel_path.exists():
                repo_patch_insdel_path.unlink()
        except Exception:
            pass
        return 1

    # Clean up the temporary files
    try:
        os.unlink(tmp_file_path)
    except Exception:
        pass

    try:
        # Remove the repo-local file and its backup (if created)
        for check_name in (
            "repo_local_path",
            "repo_patch_path",
            "repo_patch_insdel_path",
            "repo_rename_path",
        ):
            if check_name in locals():
                try:
                    candidate = locals()[check_name]
                    if isinstance(candidate, Path) and candidate.exists():
                        candidate.unlink()
                except Exception:
                    pass
                try:
                    # remove .bak and .bak.<timestamp> backups if present
                    backup_candidate = candidate.with_name(candidate.name + ".bak")
                    if backup_candidate.exists():
                        backup_candidate.unlink()
                except Exception:
                    pass
                try:
                    for backup_more in candidate.parent.glob(candidate.name + ".bak.*"):
                        try:
                            backup_more.unlink()
                        except Exception:
                            pass
                except Exception:
                    pass
        print("Temporary files removed.")
    except Exception:
        pass

    # Test I: RenameTool preview and apply
    try:
        repo_rename_path = repo_dir / "manual_test_rename.py"
        with open(repo_rename_path, "w", encoding="utf-8") as rf:
            rf.write("def echo():\n")
            rf.write("    myecho = 'hello'\n")
            rf.write("    print(myecho)\n\n")
            rf.write("echo()\n")

        RenameTool = agent_tools.RenameTool
        rt = RenameTool()

        preview_payload = {
            "paths": [repo_rename_path.name],
            "old_name": "myecho",
            "new_name": "the_echo",
            "apply": False,
            "diff": True,
            "backup": True,
        }

        rt_preview = rt._run(preview_payload)
        print("RenameTool preview output:\n", rt_preview)
        if (
            "PREVIEW:" in rt_preview
            and "myecho" in rt_preview
            and "the_echo" in rt_preview
        ):
            print("PASS: RenameTool preview shows the rename proposal.")
        else:
            print("WARN: RenameTool preview unexpected:\n", rt_preview)

        apply_payload = dict(preview_payload)
        apply_payload["apply"] = True
        rt_apply = rt._run(apply_payload)
        print("RenameTool apply output:\n", rt_apply)
        if "APPLIED:" in rt_apply and repo_rename_path.name in rt_apply:
            print("PASS: RenameTool applied changes and reported success.")
        else:
            print("WARN: RenameTool apply unexpected:\n", rt_apply)

        # Verify change on-disk
        with open(repo_rename_path, "r", encoding="utf-8") as rf:
            renamed_src = rf.read()
        if "myecho" not in renamed_src and "the_echo" in renamed_src:
            print("PASS: RenameTool changed file on-disk as expected.")
        else:
            print("FAIL: RenameTool did not change file on disk: ", renamed_src)
    except Exception as e:
        print("ERROR: RenameTool tests failed:", e)
        try:
            if "repo_rename_path" in locals() and repo_rename_path.exists():
                repo_rename_path.unlink()
        except Exception:
            pass
        return 1

    print("\n--- Manual Tests Completed ---\n")
    return 0


if __name__ == "__main__":
    code = run_manual_tests()
    if code == 0:
        LOGGER.info("All checks completed.")
    else:
        LOGGER.warning("One or more tests failed.")
    # Exit with code so it can be used in CI
    sys.exit(code)
