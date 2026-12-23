"""AC-UI-04 (SPEC-UI-E08-E10-WORKFLOW-V1.2): ALREADY_FINALIZED lock (U1-R2), multi-status queue (U2), daily quota with
norm_id (U3) and local-day window (U5), staff roster / workload endpoints (U4), and the 401 > 403 > 409 > 429 order."""

import sqlite3
import threading
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from credit_risk.api import repository as R
from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.repository import AuditRepository, DailyQuotaExceededError

_TOKENS = APIConfig().checker_secrets


def _client(tmp_path, **cfg) -> tuple[TestClient, AuditRepository]:
    db = tmp_path / "staff.db"
    return TestClient(create_app(APIConfig(audit_db_path=db, **cfg))), AuditRepository(db)


def _case_ids(client: TestClient, n: int) -> list[int]:
    ids = [c["case_id"] for c in client.get("/api/v1/cases", params={"page_size": n}).json()["cases"]]
    if len(ids) < n:
        pytest.skip("not enough VALIDATION cases in the dual store")
    return ids


def _propose(client: TestClient, case_id: int, maker: str = "maker_01", action: str = "APPROVE", legacy: bool = False):
    url = f"/api/cases/{case_id}/decision" if legacy else f"/api/v1/cases/{case_id}/decision"
    return client.post(url, json={"action": action, "reason_code": "LOW_DTI", "analyst_id": maker, "notes": "maker proposal"})


def _sign(client: TestClient, decision_id: int, checker: str = "checker_a", verdict: str = "CONFIRM", token: str | None = ...):
    token = _TOKENS[checker] if token is ... else token
    headers = {"X-Checker-Token": token} if token is not None else {}
    return client.post(f"/api/v1/decisions/{decision_id}/approval", json={"checker_id": checker, "verdict": verdict}, headers=headers)


def _raw_approval(repo: AuditRepository, case_id: int, checker: str, maker: str = "maker_x") -> None:
    did = repo.save_decision(case_id=case_id, action="APPROVE", reason_code="X1", analyst_id=maker, notes="seed proposal").decision_id
    repo.save_approval(did, checker, "CONFIRM", None)


# ---------------------------------------------------------------------------------------------------------------------
def test_confirmed_final_action_is_locked_but_reject_and_escalate_stay_open(tmp_path) -> None:
    client, _ = _client(tmp_path)
    a, b, c = _case_ids(client, 3)
    # CONFIRMed APPROVE -> no new proposal on that case
    assert _sign(client, _propose(client, a).json()["decision_id"]).status_code == 200
    res = _propose(client, a, action="REJECT")
    assert (res.status_code, res.json()["detail"]) == (409, "ALREADY_FINALIZED")
    # checker REJECT -> the maker may propose again
    assert _sign(client, _propose(client, b).json()["decision_id"], verdict="REJECT").status_code == 200
    assert _propose(client, b).status_code == 200
    # ESCALATE + CONFIRM is not final: the higher level proposes APPROVE (200), once that is CONFIRMed the case is final
    assert _sign(client, _propose(client, c, action="ESCALATE").json()["decision_id"]).status_code == 200
    final = _propose(client, c, maker="maker_02", action="APPROVE")
    assert final.status_code == 200
    assert _sign(client, final.json()["decision_id"], checker="checker_b").status_code == 200
    res = _propose(client, c, action="OVERRIDE")
    assert (res.status_code, res.json()["detail"]) == (409, "ALREADY_FINALIZED")


def test_multi_status_filter_counts_undecided_and_rejected_cases(tmp_path) -> None:
    client, _ = _client(tmp_path)
    a, b, c = _case_ids(client, 3)
    assert _sign(client, _propose(client, a).json()["decision_id"], verdict="REJECT").status_code == 200  # REJECTED_BY_CHECKER
    _propose(client, b)  # PENDING_APPROVAL
    assert _sign(client, _propose(client, c).json()["decision_id"]).status_code == 200  # APPROVE

    def total(*statuses: str, **extra) -> int:
        return client.get("/api/v1/cases", params={"status": list(statuses), **extra}).json()["total"]

    n_all = client.get("/api/v1/cases").json()["total"]
    assert total("PENDING") == n_all - 3  # backward compatible single value
    assert total("REJECTED_BY_CHECKER") == 1
    assert total("PENDING", "REJECTED_BY_CHECKER") == n_all - 2
    assert total("REJECTED_BY_CHECKER", "PENDING_APPROVAL") == 2
    assert total("PENDING", "REJECTED_BY_CHECKER", search=str(a)) == 1 and total("PENDING", "REJECTED_BY_CHECKER", search=str(b)) == 0
    p1 = client.get("/api/v1/cases", params={"status": ["PENDING", "REJECTED_BY_CHECKER"], "page_size": 5, "page": 1}).json()
    p2 = client.get("/api/v1/cases", params={"status": ["PENDING", "REJECTED_BY_CHECKER"], "page_size": 5, "page": 2}).json()
    ids = [x["case_id"] for x in p1["cases"] + p2["cases"]]
    assert len(ids) == len(set(ids)) == 10 and b not in ids and c not in ids
    assert {x["decision_status"] for x in p1["cases"] + p2["cases"]} <= {"PENDING", "REJECTED_BY_CHECKER"}


def test_norm_id_blocks_quota_bypass_with_padding_and_full_width(tmp_path) -> None:
    client, _ = _client(tmp_path, maker_daily_case_limit=2)
    a, b, c = _case_ids(client, 3)
    assert _propose(client, a, maker="maker_01").status_code == 200
    assert _propose(client, b, maker="maker_01 ").status_code == 200
    res = _propose(client, c, maker="ＭＡＫＥＲ_01")
    assert (res.status_code, res.json()["detail"]) == (429, "DAILY_QUOTA_EXCEEDED")
    w = client.get("/api/v1/staff/workload", params={"role": "maker", "staff_id": " Maker_01"}).json()
    assert (w["today_count"], w["daily_limit"], w["remaining"], w["quota_exceeded"]) == (2, 2, 0, True)


def _race(n: int, fn) -> list[str]:
    barrier, out = threading.Barrier(n), []

    def worker(i: int) -> None:
        barrier.wait()
        try:
            fn(i)
            out.append("ok")
        except DailyQuotaExceededError:
            out.append("quota")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(out)


def test_quota_is_atomic_under_concurrency_for_makers_and_checkers(tmp_path) -> None:
    repo, limit, n = AuditRepository(tmp_path / "race.db"), 5, 8
    window = R.quota_window_utc("Asia/Ho_Chi_Minh")
    for i in range(limit - 1):  # maker at limit - 1, on distinct cases so PROPOSAL_PENDING (409) can never pre-empt 429
        repo.save_decision(case_id=1_000 + i, action="APPROVE", reason_code="X1", analyst_id="maker_01", notes="seed proposal")
    out = _race(n, lambda i: repo.save_decision(case_id=2_000 + i, action="APPROVE", reason_code="X1", analyst_id="maker_01",
                                                notes="racing proposal", reject_if_pending=True, reject_if_finalized=True,
                                                daily_limit=limit, window_utc=window))
    assert out == ["ok"] + ["quota"] * (n - 1)
    assert repo.count_staff_cases("maker", "maker_01", window) == limit

    for i in range(limit - 1):  # checker at limit - 1
        _raw_approval(repo, 3_000 + i, "checker_a")
    targets = [repo.save_decision(case_id=4_000 + i, action="APPROVE", reason_code="X1", analyst_id="maker_x", notes="to sign").decision_id
               for i in range(n)]
    out = _race(n, lambda i: repo.save_approval(targets[i], "checker_a", "CONFIRM", None, daily_limit=limit, window_utc=window))
    assert out == ["ok"] + ["quota"] * (n - 1)
    assert repo.count_staff_cases("checker", "CHECKER_A", window) == limit


def test_legacy_decision_endpoint_enforces_quota_and_finalized_lock(tmp_path) -> None:
    client, _ = _client(tmp_path, maker_daily_case_limit=2)
    ids = [c["case_id"] for c in client.get("/api/cases", params={"page_size": 3}).json()["cases"]]
    if len(ids) < 3:
        pytest.skip("not enough legacy cases")
    first = _propose(client, ids[0], legacy=True)
    assert first.status_code == 200
    assert _sign(client, first.json()["decision_id"]).status_code == 200
    assert _propose(client, ids[0], maker="maker_02", legacy=True).json()["detail"] == "ALREADY_FINALIZED"
    assert _propose(client, ids[1], legacy=True).status_code == 200
    res = _propose(client, ids[2], legacy=True)
    assert (res.status_code, res.json()["detail"]) == (429, "DAILY_QUOTA_EXCEEDED")


def test_error_priority_is_401_then_403_then_409_then_429(tmp_path) -> None:
    client, repo = _client(tmp_path, checker_daily_case_limit=1, maker_daily_case_limit=1)
    a, b, c, d = _case_ids(client, 4)
    first = _propose(client, a).json()["decision_id"]  # maker_01 now at its limit (1)
    assert _sign(client, first).status_code == 200  # checker_a now at its limit (1)
    own = repo.save_decision(case_id=b, action="APPROVE", reason_code="X1", analyst_id="checker_a", notes="self proposal").decision_id
    fresh = repo.save_decision(case_id=c, action="APPROVE", reason_code="X1", analyst_id="maker_x", notes="fresh proposal").decision_id
    assert _sign(client, fresh, token="wrong").json()["detail"] == "INVALID_CHECKER_CREDENTIALS"  # 401 beats 429
    assert _sign(client, own).json()["detail"] == "MAKER_CHECKER_VIOLATION"  # 403 beats 429
    assert _sign(client, first).json()["detail"] == "ALREADY_APPROVED"  # 409 beats 429
    res = _sign(client, fresh)
    assert (res.status_code, res.json()["detail"]) == (429, "DAILY_QUOTA_EXCEEDED")
    # maker side: 409 PROPOSAL_PENDING / ALREADY_FINALIZED beat 429
    assert _propose(client, c).json()["detail"] == "PROPOSAL_PENDING"
    assert _propose(client, a).json()["detail"] == "ALREADY_FINALIZED"
    assert _propose(client, d).json()["detail"] == "DAILY_QUOTA_EXCEEDED"


def test_quota_day_follows_vietnam_local_midnight(monkeypatch) -> None:
    late_evening_utc = datetime(2026, 12, 1, 18, 30, tzinfo=timezone.utc)  # 01:30 on 2 Dec in Hanoi
    assert R.quota_window_utc("Asia/Ho_Chi_Minh", late_evening_utc) == ("2026-12-01T17:00:00+00:00", "2026-12-02T17:00:00+00:00")
    assert R.quota_window_utc("Asia/Ho_Chi_Minh", datetime(2026, 12, 1, 16, 59, tzinfo=timezone.utc))[0] == "2026-11-30T17:00:00+00:00"

    # created_at with microseconds still sorts inside [start, end)
    start, end = R.quota_window_utc("UTC", datetime(2026, 12, 1, 12, tzinfo=timezone.utc))
    assert start <= "2026-12-01T00:00:00.000001+00:00" < end <= "2026-12-02T00:00:00.5+00:00"

    def missing(name: str):
        raise R.ZoneInfoNotFoundError(name)

    monkeypatch.setattr(R, "ZoneInfo", missing)  # clean Windows without tzdata
    assert R.quota_window_utc("Asia/Ho_Chi_Minh", late_evening_utc)[0] == "2026-12-01T17:00:00+00:00"
    with pytest.raises(R.ZoneInfoNotFoundError):
        R.quota_window_utc("Europe/Nowhere", late_evening_utc)


def test_roster_never_returns_tokens_and_workload_is_legacy_safe(tmp_path) -> None:
    db = tmp_path / "legacy.db"
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db) as conn:  # legacy schema: no decision_approvals table
        conn.execute("""CREATE TABLE analyst_decisions (decision_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER NOT NULL,
                        action TEXT NOT NULL, reason_code TEXT NOT NULL, analyst_id TEXT NOT NULL, notes TEXT NOT NULL,
                        override_score REAL, created_at TEXT NOT NULL)""")
        conn.executemany("INSERT INTO analyst_decisions (case_id, action, reason_code, analyst_id, notes, created_at) VALUES (?, 'APPROVE', 'X1', ?, 'n', ?)",
                         [(1, "maker_01", now), (2, "MAKER_01", now), (3, "maker_02", now), (4, "maker_01", "2001-01-01T00:00:00+00:00")])
    client = TestClient(create_app(APIConfig(audit_db_path=db)))
    roster = client.get("/api/v1/staff/roster")
    assert roster.status_code == 200
    assert roster.json() == {"makers": ["maker_01", "maker_02", "analyst_01"], "checkers": ["checker_a", "checker_b", "senior_checker_02"]}
    assert not any(secret in roster.text for secret in _TOKENS.values())
    w = client.get("/api/v1/staff/workload", params={"role": "checker", "staff_id": "checker_a"})
    assert w.status_code == 200 and w.json()["today_count"] == 0 and w.json()["timezone"] == "Asia/Ho_Chi_Minh"
    m = client.get("/api/v1/staff/workload", params={"role": "maker", "staff_id": "maker_01"}).json()
    assert (m["today_count"], m["remaining"], m["utilization_pct"], m["quota_exceeded"]) == (2, 18, 10.0, False)
    assert client.get("/api/v1/staff/workload", params={"role": "admin", "staff_id": "x1"}).status_code == 422
    with sqlite3.connect(db) as conn:  # the read path must not have created the approvals table
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'decision_approvals'").fetchone() is None
