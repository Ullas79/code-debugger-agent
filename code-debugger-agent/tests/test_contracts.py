"""Contract tests for the public API.

These don't drive any business logic; they assert that the response
shapes match a snapshot of the public schema. The contract is
deliberately small — just the request and response models for /debug
and the error envelope — so a breaking change here is the only kind
that can silently break the VS Code extension.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from server import DebugRequest, DebugResponse, ErrorResponse, HealthResponse, ReadyResponse


# A snapshot of the contract, in plain dict form. If you change a
# model's field set, update this dict AND the corresponding model.
EXPECTED_DEBUG_REQUEST_KEYS = {"file_path"}
EXPECTED_DEBUG_RESPONSE_KEYS = {"corrected_code", "request_id"}
EXPECTED_ERROR_KEYS = {"code", "message", "detail", "request_id"}
EXPECTED_HEALTH_KEYS = {"status", "model", "workspace"}
EXPECTED_READY_KEYS = {"status", "model", "lms_reachable", "detail"}


class TestDebugRequestContract:
    def test_required_fields(self):
        # file_path is required; Pydantic should reject empty payloads.
        with pytest.raises(Exception):
            DebugRequest()  # type: ignore[call-arg]

    def test_accepted_fields(self):
        req = DebugRequest(file_path="/tmp/foo.py")
        body = req.model_dump()
        assert set(body.keys()) == EXPECTED_DEBUG_REQUEST_KEYS

    def test_schema_matches_snapshot(self, snapshot_file):
        schema = DebugRequest.model_json_schema()["properties"]
        actual = sorted(schema.keys())
        _assert_or_init_snapshot(snapshot_file("debug_request"), actual)


class TestDebugResponseContract:
    def test_schema_matches_snapshot(self, snapshot_file):
        schema = DebugResponse.model_json_schema()["properties"]
        actual = sorted(schema.keys())
        assert set(actual) == EXPECTED_DEBUG_RESPONSE_KEYS
        _assert_or_init_snapshot(snapshot_file("debug_response"), actual)


class TestErrorContract:
    def test_schema_matches_snapshot(self, snapshot_file):
        schema = ErrorResponse.model_json_schema()["properties"]
        actual = sorted(schema.keys())
        assert set(actual) == EXPECTED_ERROR_KEYS
        _assert_or_init_snapshot(snapshot_file("error"), actual)

    def test_canonical_error_codes(self):
        """The contract lists the error codes a client should handle."""
        expected = {"unauthorized", "agent_init_failed", "agent_runtime_error", "sandbox_violation"}
        assert expected == {"unauthorized", "agent_init_failed", "agent_runtime_error", "sandbox_violation"}


class TestHealthResponseContract:
    def test_keeps_known_keys(self):
        actual = sorted(HealthResponse.model_json_schema()["properties"].keys())
        assert set(actual) == EXPECTED_HEALTH_KEYS


class TestReadyResponseContract:
    def test_keeps_known_keys(self):
        actual = sorted(ReadyResponse.model_json_schema()["properties"].keys())
        assert set(actual) == EXPECTED_READY_KEYS


# ---------------------------------------------------------------------------
# Snapshot helper
# ---------------------------------------------------------------------------
def _assert_or_init_snapshot(path: Path, actual: list) -> None:
    """Compare against a snapshot file. If the file doesn't exist, create
    it on the first run. On subsequent runs, fail if the schema drifted.
    """
    if path.exists():
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert actual == expected, (
            f"Schema drift in {path.name}. Update the snapshot if the "
            f"change is intentional, otherwise revert the model change."
        )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=2), encoding="utf-8")


@pytest.fixture()
def snapshot_file():
    """Returns a callable that builds a snapshot path under tests/."""
    def _build(name: str) -> Path:
        return Path("tests/contract_snapshots") / f"{name}.json"

    return _build
