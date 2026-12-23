"""HTTP concurrent load test (Wave 3 Slice 3A): real TCP requests against an already running FastAPI/Uvicorn server.

Run:
    $env:PYTHONPATH="src"; .\\.venv\\Scripts\\python.exe benchmarks/load_test_http.py --base-url http://127.0.0.1:8000

Read-only workload (never posts a decision or an approval): 35% queue page, 35% case detail (DualCaseDetailResponse),
15% PIT credit history, 15% What-If DSR (POST /api/v1/simulate/dsr). The cold phase never repeats a case_id, so it is
not served from the 256-entry server caches; the warm phase replays a small pre-warmed set. RSS is sampled on the
server process tree found listening on the port (never on this client).
Gate: error_count == 0 (exit 1 otherwise). Latencies are informational and non-gating, like benchmark_api_latency.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = REPO_ROOT / "reports" / "benchmarks" / "http_load_test_report.json"
ENDPOINT_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("cases_list", 35), ("case_detail", 35), ("credit_history", 15), ("simulate_dsr", 15),
)
WARM_SET_SIZE = 10
CASE_PAGE_SIZE = 100
P95_REFERENCE_MS = 500.0  # non-gating reference at the highest concurrency


# ----------------------------------------------------------------------------------------------------- pure helpers
def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    k = (len(sorted_vals) - 1) * q
    f = math.floor(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarize_latencies(latencies_ms: list[float], error_count: int, duration_sec: float) -> dict:
    """Latency/throughput summary of one run; every request (failed or not) has one latency."""
    n = len(latencies_ms)
    if n == 0:
        return {"total_requests": 0, "error_count": error_count, "error_rate_pct": 0.0, "duration_sec": round(duration_sec, 3),
                "rps": 0.0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    s = sorted(latencies_ms)
    return {
        "total_requests": n,
        "error_count": error_count,
        "error_rate_pct": round(100.0 * error_count / n, 3),
        "duration_sec": round(duration_sec, 3),
        "rps": round(n / duration_sec, 2) if duration_sec > 0 else None,
        "p50_ms": round(_percentile(s, 0.50), 2),
        "p95_ms": round(_percentile(s, 0.95), 2),
        "p99_ms": round(_percentile(s, 0.99), 2),
        "max_ms": round(s[-1], 2),
    }


def build_workload_plan(n_requests: int, case_ids: list[int], pages: list[int], seed: int = 0) -> list[tuple[str, int, int]]:
    """(endpoint, case_id, queue page) per request: exact 35/35/15/15 counts (largest remainder), seeded shuffle.

    Request i uses case_ids[i % len] and pages[i % len], so a cold plan given n distinct ids never repeats a case.
    """
    if n_requests <= 0:
        return []
    if not case_ids or not pages:
        raise ValueError("case_ids and pages must be non-empty")
    total_w = sum(w for _, w in ENDPOINT_WEIGHTS)
    raw = [(name, n_requests * w / total_w) for name, w in ENDPOINT_WEIGHTS]
    counts = {name: math.floor(x) for name, x in raw}
    for name, x in sorted(raw, key=lambda t: t[1] - math.floor(t[1]), reverse=True)[: n_requests - sum(counts.values())]:
        counts[name] += 1
    endpoints = [name for name, _ in ENDPOINT_WEIGHTS for _ in range(counts[name])]
    random.Random(seed).shuffle(endpoints)
    return [(ep, case_ids[i % len(case_ids)], pages[i % len(pages)]) for i, ep in enumerate(endpoints)]


def dsr_payload(case: dict) -> dict | None:
    """Valid DSRSimulationRequest from the case's own queue row; None when amount or income is missing / not positive."""
    amount, income, annuity = case.get("credit_amount"), case.get("primary_income"), case.get("annuity")
    if not amount or amount <= 0 or not income or income <= 0:
        return None
    return {
        "case_id": int(case["case_id"]),
        "requested_credit_amount": float(amount),
        "term_months": 24,
        "annual_interest_rate": 0.18,
        "verified_monthly_income": float(income),
        "existing_monthly_debt": 0.0,
        "requested_annuity": float(annuity) if annuity and annuity > 0 else None,
    }


def request_spec(endpoint: str, case_id: int, page: int, cases: dict[int, dict]) -> tuple[str, str, dict | None]:
    """(method, path, json body) of one planned request; read-only endpoints only."""
    if endpoint == "cases_list":
        return "GET", f"/api/v1/cases?page={page}&page_size=20&sort_by=maker_priority", None
    if endpoint == "case_detail":
        return "GET", f"/api/v1/cases/{case_id}", None
    if endpoint == "credit_history":
        return "GET", f"/api/v1/cases/{case_id}/credit-history", None
    if endpoint == "simulate_dsr":
        return "POST", "/api/v1/simulate/dsr", dsr_payload(cases[case_id])
    raise ValueError(f"unknown endpoint {endpoint!r}")


# ----------------------------------------------------------------------------------------------------- server RSS
def find_server_pid(port: int) -> int | None:
    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port and conn.pid:
                return conn.pid
    except psutil.AccessDenied:
        return None
    return None


def server_tree_memory_mb(pid: int) -> tuple[float, float | None]:
    """(RSS, private bytes) of the server process plus its children (uvicorn --reload runs the app in a child process).

    On Windows RSS is the working set, which the OS trims, so private bytes (commit) is reported next to it;
    `private` only exists on Windows and is None elsewhere.
    """
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0.0, None
    rss, private = 0, 0
    for p in procs:
        try:
            mi = p.memory_info()
        except psutil.Error:
            continue
        rss += mi.rss
        private = None if private is None or not hasattr(mi, "private") else private + mi.private
    return rss / 2**20, (private / 2**20 if private is not None else None)


class RssSampler:
    def __init__(self, pid: int | None, interval: float = 0.1):
        self.pid, self.interval, self.peak_mb, self.peak_private_mb, self._task = pid, interval, 0.0, None, None

    async def _run(self) -> None:
        while True:
            rss, private = server_tree_memory_mb(self.pid)
            self.peak_mb = max(self.peak_mb, rss)
            if private is not None:
                self.peak_private_mb = max(self.peak_private_mb or 0.0, private)
            await asyncio.sleep(self.interval)

    def __enter__(self):
        if self.pid is not None:
            self._task = asyncio.get_running_loop().create_task(self._run())
        return self

    def __exit__(self, *exc):
        if self._task is not None:
            self._task.cancel()


# ----------------------------------------------------------------------------------------------------- HTTP runner
async def run_plan(client: httpx.AsyncClient, plan: list[tuple[str, int, int]], concurrency: int,
                   cases: dict[int, dict]) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results: list[tuple[str, float, bool, int | None]] = []

    async def one(item: tuple[str, int, int]) -> None:
        method, path, body = request_spec(*item, cases)
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.request(method, path, json=body)
                ok, code = resp.status_code == 200, resp.status_code
            except httpx.HTTPError:
                ok, code = False, None
            results.append((item[0], (time.perf_counter() - t0) * 1000.0, ok, code))

    t_start = time.perf_counter()
    await asyncio.gather(*(one(item) for item in plan))
    duration = time.perf_counter() - t_start

    summary = summarize_latencies([r[1] for r in results], sum(not r[2] for r in results), duration)
    per_endpoint = {}
    for name, _ in ENDPOINT_WEIGHTS:
        rows = [r for r in results if r[0] == name]
        per_endpoint[name] = summarize_latencies([r[1] for r in rows], sum(not r[2] for r in rows), duration)
    failed_codes = sorted({str(r[3]) for r in results if not r[2]})
    return {"concurrency": concurrency, **summary, "failed_status_codes": failed_codes, "per_endpoint": per_endpoint}


async def sample_cases(client: httpx.AsyncClient, needed: int, seed: int) -> tuple[dict[int, dict], int]:
    """Distinct VALIDATION cases with a valid What-If payload, drawn from random queue pages; returns (cases, max_page)."""
    first = (await client.get("/api/v1/cases", params={"page": 1, "page_size": CASE_PAGE_SIZE})).raise_for_status().json()
    max_page = max(1, first["total"] // CASE_PAGE_SIZE)
    rng = random.Random(seed)
    cases: dict[int, dict] = {}
    for page in rng.sample(range(2, max_page + 1), k=min(max_page - 1, 64)):
        if len(cases) >= needed:
            break
        res = (await client.get("/api/v1/cases", params={"page": page, "page_size": CASE_PAGE_SIZE})).raise_for_status()
        cases.update({c["case_id"]: c for c in res.json()["cases"] if dsr_payload(c) is not None})
    if len(cases) < needed:
        raise RuntimeError(f"only {len(cases)} usable cases found, {needed} needed")
    return cases, max_page


async def main_async(args: argparse.Namespace) -> int:
    levels = [int(x) for x in args.levels.split(",")]
    n = args.requests_per_level
    port = urlparse(args.base_url).port or 80
    pid = args.server_pid or find_server_pid(port)
    timeout = httpx.Timeout(args.timeout)
    limits = httpx.Limits(max_connections=max(levels), max_keepalive_connections=max(levels))

    async with httpx.AsyncClient(base_url=args.base_url, timeout=timeout, limits=limits) as client:
        cases, max_page = await sample_cases(client, n * len(levels) + WARM_SET_SIZE, args.seed)
        ids = list(cases)
        random.Random(args.seed).shuffle(ids)
        warm_ids, cold_pool = ids[:WARM_SET_SIZE], ids[WARM_SET_SIZE:]

        # auth_required: an anonymous credit-history read is 401 only when the server enforces sessions (read-only probe)
        async with httpx.AsyncClient(base_url=args.base_url, timeout=timeout) as anon:
            auth_required = (await anon.get(f"/api/v1/cases/{warm_ids[0]}/credit-history")).status_code == 401
        login = await client.post("/api/v1/auth/login", json={"username": args.username, "password": args.password})
        if login.status_code != 200 or "cr_session" not in client.cookies:
            print(f"login failed for {args.username}: HTTP {login.status_code}", file=sys.stderr)
            return 2

        rss_baseline, private_baseline = server_tree_memory_mb(pid) if pid else (None, None)
        cold, warm = [], []
        with RssSampler(pid) as sampler:
            rng = random.Random(args.seed + 1)
            for i, c in enumerate(levels):
                fresh = cold_pool[i * n:(i + 1) * n]
                plan = build_workload_plan(n, fresh, rng.sample(range(1, max_page + 1), k=n), seed=args.seed + c)
                cold.append(await run_plan(client, plan, c, cases))
            warm_plan_pages = [1, 2]
            prewarm = [(ep, cid, 1) for cid in warm_ids for ep, _ in ENDPOINT_WEIGHTS]
            await run_plan(client, prewarm, max(levels), cases)  # not measured
            for c in levels:
                warm.append(await run_plan(client, build_workload_plan(n, warm_ids, warm_plan_pages, seed=args.seed + c), c, cases))

    errors = sum(r["error_count"] for r in cold + warm)
    top = max(levels)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_url": args.base_url,
        "auth_required": auth_required,
        "authenticated_user": args.username,
        "server_pid": pid,
        "server_rss_baseline_mb": round(rss_baseline, 1) if rss_baseline is not None else None,
        "server_peak_rss_mb": round(sampler.peak_mb, 1) if pid else None,
        "server_private_baseline_mb": round(private_baseline, 1) if private_baseline is not None else None,
        "server_peak_private_mb": round(sampler.peak_private_mb, 1) if sampler.peak_private_mb is not None else None,
        "levels": levels,
        "requests_per_level": n,
        "workload_weights_pct": dict(ENDPOINT_WEIGHTS),
        "distinct_cold_case_ids": len({cid for cid in cold_pool[: n * len(levels)]}),
        "warm_set_size": WARM_SET_SIZE,
        "phases": {"cold": cold, "warm": warm},
        "gate": {"error_count_total": errors, "functional_pass": errors == 0},
        "non_gating": {
            "p95_reference_ms": P95_REFERENCE_MS,
            f"cold_p95_ms_c{top}": cold[-1]["p95_ms"],
            f"warm_p95_ms_c{top}": warm[-1]["p95_ms"],
            "note": "1 uvicorn worker, sync endpoints on the default AnyIO threadpool, TreeSHAP under the GIL; informational only.",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"auth_required={auth_required} server_pid={pid} peak_rss_mb={report['server_peak_rss_mb']} "
          f"peak_private_mb={report['server_peak_private_mb']} -> {out}")
    print("| phase | c | req | err | RPS | p50 ms | p95 ms | p99 ms | max ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for phase, rows in (("cold", cold), ("warm", warm)):
        for r in rows:
            print(f"| {phase} | {r['concurrency']} | {r['total_requests']} | {r['error_count']} | {r['rps']} | "
                  f"{r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | {r['max_ms']} |")
    return 0 if errors == 0 else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--levels", default="1,10,25,50")
    p.add_argument("--requests-per-level", type=int, default=100)
    p.add_argument("--username", default="maker_01")
    p.add_argument("--password", default=os.environ.get("CREDIT_RISK_DEMO_PASSWORD", "demo@2026"))
    p.add_argument("--server-pid", type=int, default=None, help="default: the process listening on the base-url port")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--out", default=str(DEFAULT_REPORT))
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
