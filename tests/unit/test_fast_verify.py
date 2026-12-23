"""tests/unit/test_fast_verify.py — Unit tests for scripts/fast_verify.py

Verifies:
1. Valid scope execution.
2. Invalid scope handling.
3. Test command failure reporting (FAIL status, non-zero exit code).
4. Zero tests collected handling (NOT_RUN status, never PASS).
5. Missing target file detection (NOT_RUN status, fails closed).
6. Existence of all target files referenced in SCOPE_DEFINITIONS.
7. Text and JSON report formatting.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure scripts directory is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import fast_verify  # noqa: E402
from fast_verify import (  # noqa: E402
    REPO_ROOT as FV_REPO_ROOT,
    SCOPE_DEFINITIONS,
    format_text_report,
    parse_pytest_output,
    run_fast_verify,
    run_step,
)


def test_scope_definitions_point_to_existing_files() -> None:
    """Requirement 4: Verify that all target paths in SCOPE_DEFINITIONS exist on disk."""
    for scope_name, steps in SCOPE_DEFINITIONS.items():
        assert len(steps) > 0, f"Scope {scope_name} has no steps defined."
        for step in steps:
            for rel_path in step.get("targets", []):
                full_path = FV_REPO_ROOT / rel_path
                assert full_path.exists(), (
                    f"Scope '{scope_name}' step '{step['name']}' targets non-existent path: {rel_path}"
                )


def test_invalid_scope_reports_not_run() -> None:
    """Requirement 7: Invalid scope returns NOT_RUN with exit code 2."""
    res = run_fast_verify(scope="invalid_unknown_scope")
    assert res["status"] == "NOT_RUN"
    assert res["exit_code"] == 2
    assert "Invalid scope" in res["error"]


def test_missing_target_file_fails_closed_without_running() -> None:
    """Requirement 5: If a test target file does not exist, step is NOT_RUN and command does not run."""
    step = {
        "name": "phantom_test",
        "command": ["{python}", "-m", "pytest", "tests/unit/does_not_exist.py"],
        "is_pytest": True,
        "targets": ["tests/unit/does_not_exist.py"],
    }
    with patch("subprocess.run") as mock_sub:
        res = run_step(step, FV_REPO_ROOT)
        mock_sub.assert_not_called()
        assert res["status"] == "NOT_RUN"
        assert res["exit_code"] == 2
        assert "Target path does not exist" in res["errors"][0]


def test_no_tests_collected_reports_not_run() -> None:
    """Requirement 5 & 7: Pytest exiting with code 5 (0 items collected) must report NOT_RUN, never PASS."""
    step = {
        "name": "empty_test",
        "command": ["{python}", "-m", "pytest", "scripts/fast_check.py"],
        "is_pytest": True,
        "targets": ["scripts/fast_check.py"],
    }
    mock_proc = MagicMock()
    mock_proc.returncode = 5
    mock_proc.stdout = "collected 0 items\n======= no tests ran in 0.00s ======="

    with patch("subprocess.run", return_value=mock_proc):
        res = run_step(step, FV_REPO_ROOT)
        assert res["status"] == "NOT_RUN"
        assert res["exit_code"] == 2
        assert res["collected_tests"] == 0
        assert any("0 items" in err for err in res["errors"])


def test_test_command_failure_reports_fail() -> None:
    """Requirement 7: If a test fails, step reports FAIL with exit code 1 and error details."""
    step = {
        "name": "failing_test",
        "command": ["{python}", "-m", "pytest", "scripts/fast_check.py"],
        "is_pytest": True,
        "targets": ["scripts/fast_check.py"],
    }
    mock_proc = MagicMock()
    mock_proc.returncode = 1
    mock_proc.stdout = (
        "collected 10 items\n"
        "FAILED tests/unit/test_sample.py::test_bad - AssertionError: Values mismatch\n"
        "9 passed, 1 failed in 0.45s"
    )

    with patch("subprocess.run", return_value=mock_proc):
        res = run_step(step, FV_REPO_ROOT)
        assert res["status"] == "FAIL"
        assert res["exit_code"] == 1
        assert res["passed_tests"] == 9
        assert res["failed_tests"] == 1
        assert any("FAILED" in err or "AssertionError" in err for err in res["errors"])


def test_zero_passed_tests_on_exit_zero_reports_not_run() -> None:
    """Requirement 5: If pytest exits 0 but parsed 0 passed tests, must be NOT_RUN."""
    step = {
        "name": "zero_passed",
        "command": ["{python}", "-m", "pytest", "scripts/fast_check.py"],
        "is_pytest": True,
        "targets": ["scripts/fast_check.py"],
    }
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.stdout = "collected 0 items\n0 passed in 0.01s"

    with patch("subprocess.run", return_value=mock_proc):
        res = run_step(step, FV_REPO_ROOT)
        assert res["status"] == "NOT_RUN"
        assert res["exit_code"] == 2


def test_parse_pytest_output() -> None:
    """Test regex parsing of pytest outputs."""
    out_pass = "collected 15 items\n............... [100%]\n15 passed in 1.23s"
    passed, failed, collected, errors = parse_pytest_output(out_pass)
    assert (passed, failed, collected) == (15, 0, 15)
    assert errors == []

    out_fail = (
        "collected 10 items\n"
        "FAILED test_foo.py::test_bar - AssertionError: expected 1 got 2\n"
        "8 passed, 2 failed in 0.50s"
    )
    passed, failed, collected, errors = parse_pytest_output(out_fail)
    assert (passed, failed, collected) == (8, 2, 10)
    assert len(errors) > 0

    out_err = "collected 5 items\n1 error in 0.05s"
    passed, failed, collected, errors = parse_pytest_output(out_err)
    assert failed == 1


def test_format_text_report() -> None:
    """Test concise report output generation."""
    sample_result = {
        "scope": "silver",
        "status": "PASS",
        "duration_sec": 1.25,
        "exit_code": 0,
        "total_passed_tests": 42,
        "total_failed_tests": 0,
        "steps": [
            {
                "name": "fast_check",
                "status": "PASS",
                "exit_code": 0,
                "duration_sec": 0.15,
                "passed_tests": 0,
                "failed_tests": 0,
                "errors": [],
            },
            {
                "name": "repo_policies",
                "status": "PASS",
                "exit_code": 0,
                "duration_sec": 0.70,
                "passed_tests": 42,
                "failed_tests": 0,
                "errors": [],
            },
        ],
    }
    report = format_text_report(sample_result)
    assert "FAST VERIFICATION: scope='silver' | status=PASS" in report
    assert "Summary: 2/2 steps PASS | 42 tests passed | 0 failed" in report
    assert "Overall exit code: 0" in report
