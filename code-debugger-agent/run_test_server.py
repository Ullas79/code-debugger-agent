# run_test_server.py
"""
Test runner for the FastAPI server using TestClient and a fake agent.

This script:
- Monkeypatches the server's `create_debugging_agent` symbol with a fake implementation
  that reads the provided file and returns a "corrected" version.
- Uses FastAPI's TestClient to exercise the "/" health endpoint and the "/debug" endpoint.
- Creates a temporary Python file with a simple known bug (`messege` -> `message`)
  so the fake agent can operate on a real file path.
- Prints clear PASS/FAIL output and returns a non-zero exit code on failure.

Usage:
    python run_test_server.py
"""

import os
import sys
import tempfile
import traceback

# Inject a minimal fake 'main' module into sys.modules before importing `server`.
# The real `server` imports `main` at module import time; `main` may require
# optional external libraries (like langchain) that aren't present in this
# test environment. Creating a tiny stub prevents import-time failures while
# allowing the server module to import successfully.
import types
from typing import Any, Dict


def _fake_create_debugging_agent(file_path: str):
    """
    Minimal stand-in that mimics the synchronous AgentExecutor.invoke behavior
    expected by the server. It reads the target file and returns a simple
    correction (replace 'messege' with 'message') so tests can run offline.
    """

    class _FakeAgent:
        def __init__(self, path: str):
            self._path = path

        def invoke(self, payload: Dict[str, Any]) -> Dict[str, str]:
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    original = f.read()
            except Exception as exc:
                return {"output": f"# ERROR: could not read {self._path}: {exc}\n"}
            corrected = original.replace("messege", "message")
            return {"output": corrected}

    return _FakeAgent(file_path)


fake_main = types.ModuleType("main")
fake_main.create_debugging_agent = _fake_create_debugging_agent
# Ensure our fake module is discoverable by normal imports
sys.modules["main"] = fake_main

# Now import server (it will import the stubbed `main` instead of the real one)
import server  # type: ignore
from fastapi.testclient import TestClient


class FakeAgentExecutor:
    """
    A simple fake AgentExecutor that, when invoked, will read the provided file path
    from the closure and produce a corrected code string.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path

    def invoke(self, payload: Dict[str, Any]) -> Dict[str, str]:
        """
        Synchronous interface matching what the server expects to run via a thread.

        It attempts a trivial "fix" for the test case:
        - Replace occurrences of 'messege' with 'message'
        - If the file cannot be read, returns a helpful error string.
        """
        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                original = f.read()
        except Exception as exc:
            return {"output": f"# ERROR: could not read {self.file_path}: {exc}\n"}

        corrected = original.replace("messege", "message")
        # Return as the agent would: {'output': '<corrected source>'}
        return {"output": corrected}


def fake_create_debugging_agent(file_path: str):
    """
    Replacement for the real create_debugging_agent used in the server. Returns
    a FakeAgentExecutor bound to the given file_path.
    """
    return FakeAgentExecutor(file_path)


def run_tests() -> int:
    """
    Execute a small suite of sanity checks against the FastAPI app.
    Returns 0 on success, non-zero on failure.
    """
    failures = 0

    # Patch the server-level create_debugging_agent function to use the fake.
    # server.create_debugging_agent was imported into server module at import-time,
    # so overriding it here will affect the endpoint logic.
    server.create_debugging_agent = fake_create_debugging_agent  # type: ignore

    client = TestClient(server.app)

    # Test 1: Healthcheck (GET /)
    try:
        resp = client.get("/")
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        body = resp.json()
        assert "status" in body, f"Health response missing 'status' key: {body}"
        print("PASS: GET / (healthcheck) returned 200 and a status payload.")
    except Exception:
        failures += 1
        print("FAIL: GET / (healthcheck)")
        traceback.print_exc()

    # Test 2: POST /debug with a temporary file containing a known bug
    temp = None
    try:
        buggy_content = """def greet():
    messege = "Hello, test!"
    print(messege)

greet()
"""
        temp = tempfile.NamedTemporaryFile(
            "w", delete=False, suffix=".py", encoding="utf-8"
        )
        temp.write(buggy_content)
        temp.flush()
        temp.close()
        temp_path = temp.name

        # Sanity check that file exists
        assert os.path.exists(temp_path), "Temporary file was not written."

        # Request payload: server expects {"file_path": "<path>"}
        resp = client.post("/debug", json={"file_path": temp_path})
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"

        body = resp.json()
        assert "corrected_code" in body, f"Response missing 'corrected_code': {body}"

        corrected = body["corrected_code"]

        # Our fake agent should have replaced 'messege' with 'message'
        if "messege" in corrected:
            raise AssertionError(
                "Bug keyword 'messege' still present in corrected code."
            )
        if 'message = "Hello, test!"' not in corrected:
            raise AssertionError(
                "Expected corrected assignment not found in corrected code."
            )

        print(
            "PASS: POST /debug returned corrected code and replaced the buggy identifier."
        )
    except Exception:
        failures += 1
        print("FAIL: POST /debug")
        traceback.print_exc()
    finally:
        if temp is not None:
            try:
                os.unlink(temp.name)
            except Exception:
                pass

    # Summary
    if failures == 0:
        print("\nALL TESTS PASSED ✅")
        return 0
    else:
        print(f"\n{failures} test(s) failed ❌")
        return 2


if __name__ == "__main__":
    exit_code = run_tests()
    sys.exit(exit_code)
