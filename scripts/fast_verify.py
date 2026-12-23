#!/usr/bin/env python3
"""scripts/fast_verify.py — Module-Aware Fast Verification CLI

Executes fast, deterministic checks for specific code areas before agent handoff.
Enforces:
1. Static guardrails via scripts/fast_check.py (<0.2s).
2. Architectural repo policy tests via tests/policy/test_repo_policies.py (<0.8s).
3. Data contract checks (DATA_LOCK.json manifests, contract tests) where applicable.
4. Scope-targeted unit tests mapped only to verified, existing test paths.
5. Strict distinction between PASS, FAIL, and NOT_RUN (no false passes on 0 tests).

Exit codes:
  0: PASS — All checks passed with >0 verified tests collected and executed.
  1: FAIL — One or more checks failed.
  2: NOT_RUN / INVALID — Command syntax error, missing test target, or 0 tests collected.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Scope mappings to verified, real filesystem paths
SCOPE_DEFINITIONS: dict[str, list[dict[str, Any]]] = {
    "silver": [
        {
            "name": "fast_check",
            "command": ["{python}", "scripts/fast_check.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/fast_check.py"],
        },
        {
            "name": "repo_policies",
            "command": ["{python}", "-m", "pytest", "tests/policy/test_repo_policies.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/policy/test_repo_policies.py"],
        },
        {
            "name": "data_lock",
            "command": ["{python}", "scripts/check_data_lock_manifests.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/check_data_lock_manifests.py"],
        },
        {
            "name": "silver_contracts_and_core",
            "command": [
                "{python}",
                "-m",
                "pytest",
                "tests/unit/silver/test_contracts.py",
                "tests/unit/silver/test_split_map.py",
                "tests/unit/silver/test_validation.py",
                "-q",
            ],
            "is_pytest": True,
            "targets": [
                "tests/unit/silver/test_contracts.py",
                "tests/unit/silver/test_split_map.py",
                "tests/unit/silver/test_validation.py",
            ],
        },
    ],
    "gold": [
        {
            "name": "fast_check",
            "command": ["{python}", "scripts/fast_check.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/fast_check.py"],
        },
        {
            "name": "repo_policies",
            "command": ["{python}", "-m", "pytest", "tests/policy/test_repo_policies.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/policy/test_repo_policies.py"],
        },
        {
            "name": "data_lock",
            "command": ["{python}", "scripts/check_data_lock_manifests.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/check_data_lock_manifests.py"],
        },
        {
            "name": "gold_matrix_and_contracts",
            "command": [
                "{python}",
                "-m",
                "pytest",
                "tests/unit/gold/test_g1_4_matrix_and_perimeter.py",
                "tests/unit/gold/test_pit_scanner_and_sameday.py",
                "-q",
            ],
            "is_pytest": True,
            "targets": [
                "tests/unit/gold/test_g1_4_matrix_and_perimeter.py",
                "tests/unit/gold/test_pit_scanner_and_sameday.py",
            ],
        },
    ],
    "training": [
        {
            "name": "fast_check",
            "command": ["{python}", "scripts/fast_check.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/fast_check.py"],
        },
        {
            "name": "repo_policies",
            "command": ["{python}", "-m", "pytest", "tests/policy/test_repo_policies.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/policy/test_repo_policies.py"],
        },
        {
            "name": "train_perimeter_and_challenger",
            "command": [
                "{python}",
                "-m",
                "pytest",
                "tests/unit/test_train_perimeter.py",
                "tests/unit/test_challenger_training.py",
                "tests/unit/test_calibration.py",
                "-q",
            ],
            "is_pytest": True,
            "targets": [
                "tests/unit/test_train_perimeter.py",
                "tests/unit/test_challenger_training.py",
                "tests/unit/test_calibration.py",
            ],
        },
    ],
    "api": [
        {
            "name": "fast_check",
            "command": ["{python}", "scripts/fast_check.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/fast_check.py"],
        },
        {
            "name": "repo_policies",
            "command": ["{python}", "-m", "pytest", "tests/policy/test_repo_policies.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/policy/test_repo_policies.py"],
        },
        {
            "name": "api_serving_and_schemas",
            "command": [
                "{python}",
                "-m",
                "pytest",
                "tests/unit/api/test_config.py",
                "tests/unit/api/test_schemas.py",
                "tests/unit/api/test_calibrated_serving.py",
                "tests/unit/api/test_web_ui_wave0_correctness.py",
                "tests/unit/api/test_web_ui_wave1a_credit_history.py",
                "tests/unit/api/test_web_ui_wave1b_reason_codes.py",
                "tests/unit/api/test_web_ui_wave1c_queue_and_drilldown.py",
                "tests/unit/api/test_web_ui_wave2a_cutoff_and_el.py",
                "tests/unit/api/test_web_ui_wave2b_override.py",
                "tests/unit/api/test_di02_decision_package_pure.py",
                "tests/unit/api/test_di02_decision_package.py",
                "-q",
            ],
            "is_pytest": True,
            "targets": [
                "tests/unit/api/test_config.py",
                "tests/unit/api/test_schemas.py",
                "tests/unit/api/test_calibrated_serving.py",
                "tests/unit/api/test_web_ui_wave0_correctness.py",
                "tests/unit/api/test_web_ui_wave1a_credit_history.py",
                "tests/unit/api/test_web_ui_wave1b_reason_codes.py",
                "tests/unit/api/test_web_ui_wave1c_queue_and_drilldown.py",
                "tests/unit/api/test_web_ui_wave2a_cutoff_and_el.py",
                "tests/unit/api/test_web_ui_wave2b_override.py",
                "tests/unit/api/test_di02_decision_package_pure.py",
                "tests/unit/api/test_di02_decision_package.py",
            ],
        },
    ],
    "all-fast": [
        {
            "name": "fast_check",
            "command": ["{python}", "scripts/fast_check.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/fast_check.py"],
        },
        {
            "name": "repo_policies",
            "command": ["{python}", "-m", "pytest", "tests/policy/test_repo_policies.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/policy/test_repo_policies.py"],
        },
        {
            "name": "data_lock",
            "command": ["{python}", "scripts/check_data_lock_manifests.py", "--json"],
            "is_pytest": False,
            "targets": ["scripts/check_data_lock_manifests.py"],
        },
        {
            "name": "silver_contracts",
            "command": ["{python}", "-m", "pytest", "tests/unit/silver/test_contracts.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/unit/silver/test_contracts.py"],
        },
        {
            "name": "gold_matrix_contract",
            "command": ["{python}", "-m", "pytest", "tests/unit/gold/test_g1_4_matrix_and_perimeter.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/unit/gold/test_g1_4_matrix_and_perimeter.py"],
        },
        {
            "name": "train_perimeter",
            "command": ["{python}", "-m", "pytest", "tests/unit/test_train_perimeter.py", "-q"],
            "is_pytest": True,
            "targets": ["tests/unit/test_train_perimeter.py"],
        },
        {
            "name": "api_core",
            "command": [
                "{python}",
                "-m",
                "pytest",
                "tests/unit/api/test_config.py",
                "tests/unit/api/test_schemas.py",
                "-q",
            ],
            "is_pytest": True,
            "targets": ["tests/unit/api/test_config.py", "tests/unit/api/test_schemas.py"],
        },
    ],
}


def parse_pytest_output(output: str) -> tuple[int, int, int, list[str]]:
    """Parse pytest stdout/stderr.

    Returns:
        (passed, failed, collected, error_lines)
    """
    passed = 0
    failed = 0
    errors: list[str] = []

    m_pass = re.search(r"(\d+)\s+passed", output)
    if m_pass:
        passed = int(m_pass.group(1))

    m_fail = re.search(r"(\d+)\s+failed", output)
    if m_fail:
        failed = int(m_fail.group(1))

    m_err = re.search(r"(\d+)\s+error", output)
    if m_err:
        failed += int(m_err.group(1))

    m_col = re.search(r"collected\s+(\d+)\s+items?", output)
    if m_col:
        collected = int(m_col.group(1))
    else:
        collected = passed + failed

    # Extract short error lines
    for line in output.splitlines():
        line_s = line.strip()
        if line_s.startswith("FAILED ") or line_s.startswith("ERROR ") or "AssertionError" in line_s:
            errors.append(line_s)
        elif line_s.startswith("E   "):
            errors.append(line_s)

    return passed, failed, collected, errors[:5]


def run_step(step: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Execute a single verification step with strict failure and not-run tracking."""
    name = step["name"]
    raw_cmd = step["command"]
    is_pytest = step.get("is_pytest", False)
    targets = step.get("targets", [])

    # 1. Verify that all target files exist on disk
    for rel_path in targets:
        full_path = repo_root / rel_path
        if not full_path.exists():
            return {
                "name": name,
                "command": " ".join(raw_cmd),
                "exit_code": 2,
                "status": "NOT_RUN",
                "duration_sec": 0.0,
                "passed_tests": 0,
                "failed_tests": 0,
                "collected_tests": 0,
                "errors": [f"Target path does not exist on disk: {rel_path}"],
            }

    # 2. Resolve interpreter token
    cmd = [sys.executable if tok == "{python}" else tok for tok in raw_cmd]
    cmd_str = " ".join(cmd)

    t0 = perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        duration = round(perf_counter() - t0, 3)
        output = proc.stdout or ""
        exit_code = proc.returncode
    except OSError as exc:
        duration = round(perf_counter() - t0, 3)
        return {
            "name": name,
            "command": cmd_str,
            "exit_code": 2,
            "status": "NOT_RUN",
            "duration_sec": duration,
            "passed_tests": 0,
            "failed_tests": 0,
            "collected_tests": 0,
            "errors": [f"Failed to execute command: {exc}"],
        }

    # 3. Process results based on check type
    passed_tests = 0
    failed_tests = 0
    collected_tests = 0
    errors: list[str] = []

    if is_pytest:
        passed_tests, failed_tests, collected_tests, errors = parse_pytest_output(output)
        if exit_code == 5 or collected_tests == 0:
            status = "NOT_RUN"
            errors.append("Pytest collected 0 items: target test was not executed.")
            exit_code = 2
        elif exit_code == 0:
            if passed_tests == 0:
                status = "NOT_RUN"
                errors.append("Pytest completed with exit 0 but 0 tests were marked passed.")
                exit_code = 2
            else:
                status = "PASS"
        else:
            status = "FAIL"
            if not errors:
                errors.append(f"Pytest exited with non-zero code {exit_code}.")
    else:
        # Non-pytest script (fast_check.py, check_data_lock_manifests.py)
        if exit_code == 0:
            status = "PASS"
        elif exit_code == 2:
            status = "NOT_RUN"
            errors.append(f"Script reported NOT_RUN: {output.strip()[:200]}")
        else:
            status = "FAIL"
            errors.append(f"Script failed with exit code {exit_code}: {output.strip()[:200]}")

    return {
        "name": name,
        "command": cmd_str,
        "exit_code": exit_code,
        "status": status,
        "duration_sec": duration,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "collected_tests": collected_tests,
        "errors": errors,
    }


def run_fast_verify(
    scope: str,
    repo_root: Path | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Run verification steps for the specified scope."""
    root = repo_root or REPO_ROOT
    if scope not in SCOPE_DEFINITIONS:
        return {
            "scope": scope,
            "status": "NOT_RUN",
            "exit_code": 2,
            "duration_sec": 0.0,
            "total_passed_tests": 0,
            "total_failed_tests": 0,
            "steps": [],
            "error": f"Invalid scope '{scope}'. Allowed scopes: {sorted(SCOPE_DEFINITIONS.keys())}",
        }

    steps_spec = SCOPE_DEFINITIONS[scope]
    executed_steps: list[dict[str, Any]] = []
    t_start = perf_counter()

    for step in steps_spec:
        res = run_step(step, root)
        executed_steps.append(res)
        if fail_fast and res["status"] in ("FAIL", "NOT_RUN"):
            break

    total_duration = round(perf_counter() - t_start, 3)
    total_passed = sum(s["passed_tests"] for s in executed_steps)
    total_failed = sum(s["failed_tests"] for s in executed_steps)

    has_fail = any(s["status"] == "FAIL" for s in executed_steps)
    has_not_run = any(s["status"] == "NOT_RUN" for s in executed_steps)

    if has_fail:
        overall_status = "FAIL"
        overall_exit = 1
    elif has_not_run:
        overall_status = "NOT_RUN"
        overall_exit = 2
    else:
        overall_status = "PASS"
        overall_exit = 0

    return {
        "scope": scope,
        "status": overall_status,
        "exit_code": overall_exit,
        "duration_sec": total_duration,
        "total_passed_tests": total_passed,
        "total_failed_tests": total_failed,
        "steps": executed_steps,
    }


def format_text_report(res: dict[str, Any]) -> str:
    """Format short summary report."""
    scope = res.get("scope", "unknown")
    status = res.get("status", "UNKNOWN")
    duration = res.get("duration_sec", 0.0)
    exit_code = res.get("exit_code", -1)
    steps = res.get("steps", [])

    lines = [
        "=" * 70,
        f"FAST VERIFICATION: scope='{scope}' | status={status} | duration={duration:.2f}s",
        "=" * 70,
    ]

    for s in steps:
        st = s["status"]
        name = s["name"]
        code = s["exit_code"]
        dur = s["duration_sec"]
        passed = s["passed_tests"]
        failed = s["failed_tests"]

        test_info = f", {passed} passed" if passed > 0 else ""
        if failed > 0:
            test_info += f", {failed} failed"

        lines.append(f"[{st:<7}] {name}: exit={code}{test_info} ({dur:.2f}s)")
        if s.get("errors"):
            for err in s["errors"]:
                lines.append(f"         ! {err}")

    lines.append("-" * 70)
    total_p = res.get("total_passed_tests", 0)
    total_f = res.get("total_failed_tests", 0)
    n_steps = len(steps)
    n_pass = sum(1 for s in steps if s["status"] == "PASS")
    lines.append(f"Summary: {n_pass}/{n_steps} steps PASS | {total_p} tests passed | {total_f} failed")
    lines.append(f"Overall exit code: {exit_code}")
    lines.append("=" * 70)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Module-Aware Fast Verification CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--scope",
        required=True,
        choices=list(SCOPE_DEFINITIONS.keys()),
        help="Target scope to verify: silver, gold, training, api, or all-fast.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON summary instead of text report.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Halt immediately upon first failed or unexecuted step.",
    )

    args = parser.parse_args()
    result = run_fast_verify(scope=args.scope, fail_fast=args.fail_fast)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_text_report(result))

    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
