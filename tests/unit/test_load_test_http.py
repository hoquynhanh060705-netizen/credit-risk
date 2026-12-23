"""Wave 3 Slice 3A: pure helpers of benchmarks/load_test_http.py (no server, no network, fresh-clone safe)."""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("load_test_http", REPO_ROOT / "benchmarks" / "load_test_http.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def test_summary_percentiles_match_linear_interpolation() -> None:
    s = L.summarize_latencies([float(x) for x in range(1, 101)], error_count=2, duration_sec=4.0)
    assert (s["total_requests"], s["error_count"], s["error_rate_pct"], s["rps"]) == (100, 2, 2.0, 25.0)
    assert (s["p50_ms"], s["p95_ms"], s["p99_ms"], s["max_ms"]) == (50.5, 95.05, 99.01, 100.0)


def test_summary_of_a_single_and_of_no_request() -> None:
    one = L.summarize_latencies([7.0], 0, 0.5)
    assert one["p50_ms"] == one["p99_ms"] == one["max_ms"] == 7.0
    empty = L.summarize_latencies([], 0, 0.0)
    assert (empty["total_requests"], empty["error_rate_pct"], empty["p95_ms"], empty["rps"]) == (0, 0.0, None, 0.0)


@pytest.mark.parametrize("n", [1, 7, 20, 100, 101])
def test_plan_has_exact_weights_and_length(n: int) -> None:
    plan = L.build_workload_plan(n, list(range(1000, 1000 + n)), [1, 2, 3], seed=3)
    assert len(plan) == n
    counts = Counter(ep for ep, _, _ in plan)
    for name, w in L.ENDPOINT_WEIGHTS:
        assert abs(counts[name] - n * w / 100) < 1, (name, counts)


def test_cold_plan_never_repeats_a_case_and_is_deterministic() -> None:
    ids = list(range(5000, 5100))
    plan = L.build_workload_plan(100, ids, [9], seed=1)
    assert len({cid for _, cid, _ in plan}) == 100
    assert plan == L.build_workload_plan(100, ids, [9], seed=1)
    assert plan != L.build_workload_plan(100, ids, [9], seed=2)
    assert L.build_workload_plan(0, ids, [9]) == []
    with pytest.raises(ValueError):
        L.build_workload_plan(5, [], [1])


def test_workload_is_read_only() -> None:
    cases = {42347: {"case_id": 42347, "credit_amount": 100000.0, "primary_income": 30000.0, "annuity": 5000.0}}
    specs = [L.request_spec(name, 42347, 3, cases) for name, _ in L.ENDPOINT_WEIGHTS]
    assert [m for m, _, _ in specs] == ["GET", "GET", "GET", "POST"]
    assert specs[3][1] == "/api/v1/simulate/dsr"
    assert all("decision" not in path and "approval" not in path and "login" not in path for _, path, _ in specs)


def test_dsr_payload_is_a_valid_request_or_none() -> None:
    p = L.dsr_payload({"case_id": 1, "credit_amount": 24000.0, "primary_income": 10000.0, "annuity": None})
    assert p == {"case_id": 1, "requested_credit_amount": 24000.0, "term_months": 24, "annual_interest_rate": 0.18,
                 "verified_monthly_income": 10000.0, "existing_monthly_debt": 0.0, "requested_annuity": None}
    assert L.dsr_payload({"case_id": 1, "credit_amount": 24000.0, "primary_income": 10000.0, "annuity": 900.0})["requested_annuity"] == 900.0
    for bad in ({"credit_amount": None, "primary_income": 1.0}, {"credit_amount": 1.0, "primary_income": 0.0}, {"credit_amount": -5.0, "primary_income": 1.0}):
        assert L.dsr_payload({"case_id": 1, **bad}) is None


def test_dsr_payload_passes_the_api_schema() -> None:
    schemas = pytest.importorskip("credit_risk.api.schemas")
    p = L.dsr_payload({"case_id": 42347, "credit_amount": 100000.0, "primary_income": 35000.0, "annuity": 5200.0})
    assert schemas.DSRSimulationRequest.model_validate(p).requested_annuity == 5200.0
