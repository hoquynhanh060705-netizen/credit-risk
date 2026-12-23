"""Non-gating API latency benchmark (R07): prints a Markdown P50/P95/P99/Max table, always exits 0.

Run: .\\.venv\\Scripts\\python.exe benchmarks/benchmark_api_latency.py
"""

import tempfile
import time
from pathlib import Path

import numpy as np

from credit_risk.api.config import APIConfig
from credit_risk.api.schemas import DSRSimulationRequest
from credit_risk.api.service import DecisionSupportService

WARMUP = 5
ITERATIONS = 30
CASE_ID = 42347


def _measure(fn) -> list[float]:
    for _ in range(WARMUP):
        fn()
    samples = []
    for _ in range(ITERATIONS):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # Isolated audit DB so the benchmark never touches real analyst decisions.
        svc = DecisionSupportService(APIConfig(audit_db_path=Path(tmp) / "bench_audit.db"))  # loads DualModelEngine
        repo = svc.case_repo
        df_row = repo.get_gold_feature_row(CASE_ID)
        request = DSRSimulationRequest(
            case_id=CASE_ID,
            requested_credit_amount=100000.0,
            term_months=24,
            annual_interest_rate=0.18,
            verified_monthly_income=35000.0,
            existing_monthly_debt=0.0,
        )
        operations = {
            "list_dual_cases (page 1, 20)": lambda: repo.list_dual_cases(page=1, page_size=20),
            "get_dual_applicant_detail": lambda: repo.get_dual_applicant_detail(CASE_ID, df_row=df_row),
            "simulate_dsr": lambda: svc.simulate_dsr(request),
            "get_portfolio_insights": lambda: svc.get_portfolio_insights(),
        }
        results = {name: _measure(fn) for name, fn in operations.items()}
        # Release DuckDB/SQLite file handles before the temp dir is removed (Windows).
        repo.con.close()

    print(f"\nWarm-up: {WARMUP} | Measured iterations: {ITERATIONS} (informational only, non-gating)\n")
    print("| Operation | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |")
    print("|---|---:|---:|---:|---:|")
    for name, s in results.items():
        p50, p95, p99 = np.percentile(s, [50, 95, 99])
        print(f"| {name} | {p50:.2f} | {p95:.2f} | {p99:.2f} | {max(s):.2f} |")


if __name__ == "__main__":
    main()
