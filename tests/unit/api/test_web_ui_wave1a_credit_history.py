"""Wave 1A (SPEC-WEB-UI-WAVE1-PA-A-V2): per-case PIT credit history endpoint, CSR store and reference rule signals.

Synthetic tests always run (tiny index in tmp_path). Real-index tests need data/processed/serving/ built by
scripts/build_validation_credit_history_index.py and are skipped with a reason when it is absent (fresh clone).
"""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit_risk.api import credit_history as CH
from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.service import DecisionSupportService

REAL = APIConfig()
HAS_REAL_INDEX = REAL.credit_history_path.exists() and REAL.credit_history_cases_path.exists()
needs_index = pytest.mark.skipif(not HAS_REAL_INDEX, reason="credit history index not built (scripts/build_validation_credit_history_index.py)")

NORMAL_OVERDUE, EMPTY, HEAVY = 42347, 42497, 961696  # 9 records with a current overdue / 0 records / 162 records
PAST_ONLY = 42349  # active NO, historical YES
NOT_VALIDATION = 999_999_999


def _rec(source: str, num: int, status: str, days: int | None, **kw) -> dict:
    base = dict(case_id=kw.pop("case_id", 1), priority_rank=1, priority_bucket=4, source=source, num_group1=num, status=status, days_before_t0=days,
                d2_min_months_ago=None, d2_months=0, credit_amount=1000.0, annuity=100.0, outstanding_debt=None, current_overdue_amount=None,
                current_dpd=None, historical_max_dpd=None, historical_max_overdue=None, historical_max_dpd_6m=None, is_currently_overdue=None,
                d1_merged_rows=1, has_d2_obs=False, start_date=dt.date(2019, 1, 1), end_date=None, repayment_date=None)
    base.update(kw)
    return base


# ---------------------------------------------------------------------------------------------------------------- rule signals (pure)
def test_signals_keep_current_and_historical_overdue_apart() -> None:
    recs = [_rec("BUREAU_ACTIVE", 0, "ACTIVE", 400, is_currently_overdue=False, historical_max_dpd=30.0),
            _rec("BUREAU_CLOSED", 1, "CLOSED", 900, is_currently_overdue=False, historical_max_dpd=60.0)]
    s = CH.summarize(recs)
    assert s["active_overdue_status"] == "NO" and s["has_historical_overdue"] == "YES"


def test_signals_preserve_mnar() -> None:
    empty = CH.summarize([])
    assert empty["active_overdue_status"] == "UNKNOWN" and empty["has_historical_overdue"] == "UNKNOWN" and empty["total_records"] == 0
    unobserved = [_rec("BUREAU_ACTIVE", 0, "ACTIVE", 50, is_currently_overdue=None), _rec("BUREAU_ACTIVE", 1, "ACTIVE", 60, is_currently_overdue=False)]
    assert CH.summarize(unobserved)["active_overdue_status"] == "UNKNOWN"  # one active contract has no current observation
    closed_only = [_rec("BUREAU_CLOSED", 0, "CLOSED", 500, is_currently_overdue=False, historical_max_dpd=0.0)]
    assert CH.summarize(closed_only)["active_overdue_status"] == "NO"  # history exists, nothing is active


def test_velocity_is_split_between_internal_and_bureau_and_undated_contracts_are_not_counted() -> None:
    recs = [_rec("INTERNAL_APPL", i, "DECLINED", 10 + i) for i in range(3)] + [_rec("BUREAU_ACTIVE", 0, "ACTIVE", 20), _rec("BUREAU_ACTIVE", 1, "ACTIVE", None)]
    s = CH.summarize(recs)
    assert (s["recent_internal_velocity_90d"], s["recent_bureau_velocity_90d"]) == (3, 1)
    assert s["high_recent_internal_velocity"] and not s["high_recent_bureau_velocity"]
    assert s["recent_internal_rejections_90d"] == 3 and s["recent_internal_rejection_burst"] and s["unknown_start_count"] == 1


# ---------------------------------------------------------------------------------------------------------------- synthetic CSR index
@pytest.fixture()
def tiny_index(tmp_path: Path) -> APIConfig:
    recs = pd.DataFrame([_rec("BUREAU_ACTIVE", 0, "ACTIVE", 30, case_id=10, is_currently_overdue=True, priority_bucket=0),
                         _rec("INTERNAL_APPL", 0, "DECLINED", 40, case_id=10, priority_rank=2, priority_bucket=2),
                         _rec("BUREAU_CLOSED", 3, "CLOSED", 700, case_id=30)])
    recs.to_parquet(tmp_path / "rec.parquet", index=False)
    pd.DataFrame({"case_id": [10, 20, 30], "date_decision": ["2020-01-05", "2020-02-01", "2020-03-01"]}).to_parquet(tmp_path / "cases.parquet", index=False)
    return APIConfig(audit_db_path=tmp_path / "audit.db", credit_history_path=tmp_path / "rec.parquet", credit_history_cases_path=tmp_path / "cases.parquet")


def test_csr_store_serves_records_empty_cases_and_unknown_cases(tiny_index: APIConfig) -> None:
    store = CH.get_store(tiny_index.credit_history_path, tiny_index.credit_history_cases_path)
    t0, recs = store.lookup(10)
    assert t0 == "2020-01-05" and [r["source"] for r in recs] == ["BUREAU_ACTIVE", "INTERNAL_APPL"]
    assert store.lookup(20) == ("2020-02-01", [])  # in the scaffold without records: empty range, not a 404
    assert store.lookup(15) is None and store.lookup(99) is None
    assert CH.get_store(tiny_index.credit_history_path, tiny_index.credit_history_cases_path) is store  # process-level cache


def test_missing_index_is_a_clean_fallback(tmp_path: Path) -> None:
    cfg = APIConfig(audit_db_path=tmp_path / "a.db", credit_history_path=tmp_path / "missing.parquet", credit_history_cases_path=tmp_path / "missing_cases.parquet")
    res = TestClient(create_app(cfg)).get(f"/api/v1/cases/{NORMAL_OVERDUE}/credit-history")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is False and body["records"] == [] and body["active_overdue_status"] == "UNKNOWN"


def test_endpoint_requires_a_session_when_auth_is_required(tiny_index: APIConfig) -> None:
    tiny_index.auth_required = True
    client = TestClient(create_app(tiny_index))
    res = client.get("/api/v1/cases/10/credit-history")
    assert res.status_code == 401 and res.json()["detail"] == "AUTH_REQUIRED"
    assert client.post("/api/v1/auth/login", json={"username": "maker_01", "password": "demo@2026"}).status_code == 200
    ok = client.get("/api/v1/cases/10/credit-history")
    assert ok.status_code == 200 and ok.json()["total_records"] == 2


# ---------------------------------------------------------------------------------------------------------------- real VALIDATION index
@pytest.fixture(scope="module")
def client(tmp_path_factory) -> TestClient:
    return TestClient(create_app(APIConfig(audit_db_path=tmp_path_factory.mktemp("w1a") / "audit.db")))


@needs_index
def test_normal_case_lists_current_overdue_first(client: TestClient) -> None:
    body = client.get(f"/api/v1/cases/{NORMAL_OVERDUE}/credit-history").json()
    assert body["available"] and body["date_decision"] == "2020-01-04"
    assert body["total_records"] == body["returned_records"] == len(body["records"]) == 9 and not body["truncated"]
    assert body["internal_count"] + body["bureau_active_slots"] + body["bureau_closed_slots"] == 9
    assert body["active_overdue_status"] == "YES" and body["records"][0]["is_currently_overdue"] is True
    assert "không cộng vào PD" in body["rule_signal_disclaimer_vi"] and "ngày cập nhật dữ liệu" in body["snapshot_timing_note_vi"]


@needs_index
def test_empty_validation_case_is_200_unknown_and_outside_validation_is_404(client: TestClient) -> None:
    res = client.get(f"/api/v1/cases/{EMPTY}/credit-history")
    assert res.status_code == 200
    body = res.json()
    assert body["total_records"] == 0 and body["records"] == [] and body["active_overdue_status"] == "UNKNOWN" and body["has_historical_overdue"] == "UNKNOWN"
    assert client.get(f"/api/v1/cases/{NOT_VALIDATION}/credit-history").status_code == 404


@needs_index
def test_heavy_case_returns_every_record_in_underwriting_priority(client: TestClient) -> None:
    body = client.get(f"/api/v1/cases/{HEAVY}/credit-history").json()
    recs = body["records"]
    assert body["total_records"] > 30 and len(recs) == body["total_records"] and not body["truncated"]
    assert [r["priority_rank"] for r in recs] == list(range(1, len(recs) + 1))
    buckets = [r["priority_bucket"] for r in recs]
    assert buckets == sorted(buckets) and buckets[0] == 0
    first_not_overdue = next(i for i, r in enumerate(recs) if r["is_currently_overdue"] is not True)
    assert all(r["is_currently_overdue"] is not True for r in recs[first_not_overdue:])  # no current overdue hidden behind older records


@needs_index
def test_current_and_historical_overdue_are_separate_on_real_data(client: TestClient) -> None:
    body = client.get(f"/api/v1/cases/{PAST_ONLY}/credit-history").json()
    assert body["active_overdue_status"] == "NO" and body["has_historical_overdue"] == "YES"
    assert all(r["is_currently_overdue"] is not True for r in body["records"])


@needs_index
def test_every_dated_record_is_strictly_before_t0(client: TestClient) -> None:
    store = CH.get_store(REAL.credit_history_path, REAL.credit_history_cases_path)
    for cid in store.case_ids[::997]:  # ~230 cases spread over the scaffold
        t0, recs = store.lookup(int(cid))
        t0d = dt.date.fromisoformat(t0)
        for r in recs:
            assert r["days_before_t0"] is None or r["days_before_t0"] > 0
            assert r["start_date"] is None or r["start_date"] < t0d
            assert r["source"] != "BUREAU_CLOSED" or r["repayment_date"] is None or r["repayment_date"] < t0d
            assert r["source"] == "BUREAU_ACTIVE" or r["is_currently_overdue"] is not True or r["status"] == "APPROVED_ACTIVE"


@needs_index
def test_concurrent_reads_match_sequential_reads(tmp_path: Path) -> None:
    svc = DecisionSupportService(APIConfig(audit_db_path=tmp_path / "audit.db"))
    ids = [NORMAL_OVERDUE, EMPTY, HEAVY, PAST_ONLY] * 16
    expected = {cid: svc.get_case_credit_history(cid).model_dump() for cid in set(ids)}
    with ThreadPoolExecutor(max_workers=16) as pool:
        got = list(pool.map(lambda cid: (cid, svc.get_case_credit_history(cid).model_dump()), ids))
    assert all(body == expected[cid] for cid, body in got)
