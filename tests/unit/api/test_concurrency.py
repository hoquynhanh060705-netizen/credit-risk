"""Thread-safety regression (live UI audit 2026-12-02): FastAPI runs sync endpoints on a thread pool, and the shared DuckDB
connection used to interleave concurrent queries (404 / 500 / 503, and 200 OK with cases=0 total=0).

Every round clears all caches, then fires the same reads from 16 threads at once (each case detail twice, as React StrictMode
does) and compares every result with a sequential reference: 0 exceptions and 0 empty / missing answers are allowed.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.service import DecisionSupportService

ROUNDS, THREADS = 6, 16


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> DecisionSupportService:
    return DecisionSupportService(APIConfig(audit_db_path=tmp_path_factory.mktemp("conc") / "audit.db"))


def _clear_caches(svc: DecisionSupportService) -> None:
    svc.case_repo.invalidate_cache()
    with svc._case_eval_lock:
        svc._case_eval_cache.clear()


def _fingerprint(svc: DecisionSupportService, ids: list[int]) -> dict:
    insights = svc.case_repo.get_portfolio_insights()
    return {
        "div": svc.case_repo.list_dual_cases(page=1, page_size=6, status="PENDING", divergence_only=True),
        "page": svc.case_repo.list_dual_cases(page=3, page_size=20),
        "queue": svc.case_repo.count_dual_queue("maker_01"),
        "insights": (insights.total_portfolio_exposure_billion, len(insights.calendar_heatmap), insights.avg_dsr),
        "detail": {cid: svc.get_dual_case_detail(cid).dual_score.challenger.pd for cid in ids},
    }


def test_concurrent_reads_match_sequential_reference(service: DecisionSupportService) -> None:
    ids = [c.case_id for c in service.case_repo.list_dual_cases(page=50, page_size=8)[1]]
    assert len(ids) == 8
    _clear_caches(service)
    ref = _fingerprint(service, ids)
    assert ref["div"][0] > 0 and len(ref["div"][1]) == 6 and ref["queue"]["total_cases"] > 0  # the reference itself is not empty

    repo = service.case_repo
    for _ in range(ROUNDS):
        _clear_caches(service)
        jobs = {
            "div": lambda: repo.list_dual_cases(page=1, page_size=6, status="PENDING", divergence_only=True),
            "page": lambda: repo.list_dual_cases(page=3, page_size=20),
            "queue": lambda: repo.count_dual_queue("maker_01"),
            "insights": lambda: repo.get_portfolio_insights(),
        }
        with ThreadPoolExecutor(THREADS) as ex:
            futs = [(k, ex.submit(f)) for k, f in jobs.items() for _ in range(2)]
            futs += [(cid, ex.submit(service.get_dual_case_detail, cid)) for cid in ids for _ in range(2)]
            for key, fut in futs:
                got = fut.result()  # any exception fails the test
                if key == "insights":
                    assert (got.total_portfolio_exposure_billion, len(got.calendar_heatmap), got.avg_dsr) == ref["insights"]
                elif isinstance(key, int):
                    assert got is not None and got.dual_score.challenger.pd == ref["detail"][key], key
                elif key in ("div", "page"):
                    assert got[0] == ref[key][0] and [c.case_id for c in got[1]] == [c.case_id for c in ref[key][1]], key
                else:
                    assert got == ref[key], key


def test_concurrent_http_requests_never_fail(tmp_path) -> None:
    """The same race through the real FastAPI app: concurrent case-detail and list requests on a cold cache."""
    client = TestClient(create_app(APIConfig(audit_db_path=tmp_path / "audit.db")))
    ids = [c["case_id"] for c in client.get("/api/v1/cases", params={"page": 40, "page_size": 6}).json()["cases"]]
    urls = [f"/api/v1/cases/{cid}" for cid in ids for _ in range(2)]
    urls += ["/api/v1/cases?status=PENDING&divergence_only=true&page=1&page_size=6"] * 4 + ["/api/v1/analytics/portfolio-insights"] * 2
    with ThreadPoolExecutor(THREADS) as ex:
        responses = list(ex.map(client.get, urls))
    assert [r.status_code for r in responses] == [200] * len(urls)
    div = [r.json() for r, u in zip(responses, urls) if "divergence_only" in u]
    assert all(d["total"] > 0 and len(d["cases"]) == 6 for d in div)
