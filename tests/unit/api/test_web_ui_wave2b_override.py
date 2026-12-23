"""Wave 2B (SPEC-WEB-UI-WAVE2-PA-A V3 §2): override governance summary (risk_manager), read-only over the SQLite audit log."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.config import APIConfig
from credit_risk.api.main import create_app
from credit_risk.api.repository import AuditRepository, classify_override_direction
from credit_risk.api.service import DecisionSupportService

PASSWORD = "demo@2026"
URL = "/api/v1/analytics/override-summary"


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> DecisionSupportService:
    return DecisionSupportService(APIConfig(audit_db_path=tmp_path_factory.mktemp("wave2b") / "audit.db"))


@pytest.fixture(scope="module")
def cases(service) -> dict[str, int]:
    """One real VALIDATION case per V5 recommendation zone."""
    cur = service.case_repo._cursor()

    def first(where: str) -> int:
        return int(cur.execute(f"SELECT MIN(case_id) FROM tbl_dual_validation WHERE {where}").fetchone()[0])

    return {"approve": first("challenger_pd < 0.03"), "review": first("challenger_pd >= 0.03 AND challenger_pd < 0.15"),
            "decline": first("challenger_pd >= 0.15")}


def summary_on(service: DecisionSupportService, db: Path):
    service.case_repo.audit_repo = AuditRepository(db)
    return service.get_override_summary()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------- B2 classification
@pytest.mark.parametrize("action, pd, score, expected", [
    # low side: approving / overriding a decline, or overriding a review case down into the approval zone
    ("APPROVE", 0.20, None, "LOW_SIDE_OVERRIDE"),
    ("OVERRIDE", 0.20, 0.35, "LOW_SIDE_OVERRIDE"),  # override_score above challenger_pd is still an approval of a decline
    ("OVERRIDE", 0.20, None, "LOW_SIDE_OVERRIDE"),
    ("OVERRIDE", 0.083124, 0.0299, "LOW_SIDE_OVERRIDE"),
    # high side: rejecting an approval, or overriding an approval up into the decline zone
    ("REJECT", 0.01, None, "HIGH_SIDE_OVERRIDE"),
    ("OVERRIDE", 0.01, 0.15, "HIGH_SIDE_OVERRIDE"),
    # neutral: OVERRIDE that crosses no listed boundary
    ("OVERRIDE", 0.083124, 0.0831, "EXPLICIT_OVERRIDE_NEUTRAL"),  # 0.01% input rounding of the same PD
    ("OVERRIDE", 0.083124, None, "EXPLICIT_OVERRIDE_NEUTRAL"),
    ("OVERRIDE", 0.083124, 0.03, "EXPLICIT_OVERRIDE_NEUTRAL"),
    ("OVERRIDE", 0.01, 0.1499, "EXPLICIT_OVERRIDE_NEUTRAL"),
    ("OVERRIDE", 0.01, None, "EXPLICIT_OVERRIDE_NEUTRAL"),
    # aligned / manual review
    ("APPROVE", 0.01, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("APPROVE", 0.10, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("REJECT", 0.20, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("REJECT", 0.10, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("ESCALATE", 0.20, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("ESCALATE", 0.01, None, "ALIGNED_OR_MANUAL_REVIEW"),
    # boundaries are those of _classify_risk_and_recommendation
    ("REJECT", 0.03, None, "ALIGNED_OR_MANUAL_REVIEW"),
    ("APPROVE", 0.15, None, "LOW_SIDE_OVERRIDE"),
    ("APPROVE", 0.20, 0.01, "LOW_SIDE_OVERRIDE"),
    # no model score
    ("OVERRIDE", None, 0.01, "UNSCORED"),
    ("REJECT", None, None, "UNSCORED"),
])
def test_classification(action, pd, score, expected) -> None:
    assert classify_override_direction(action, pd, score) == expected


# ---------------------------------------------------------------------------------------------------------------- C3 latest vs historical
def test_returned_then_resubmitted_override_counts_once_latest_and_once_rejected_historically(service, cases, tmp_path) -> None:
    db = tmp_path / "audit.db"
    repo = AuditRepository(db)
    d1 = repo.save_decision(cases["decline"], "OVERRIDE", "SENIOR_POLICY_EXCEPTION", "maker_01", "ngoai le lan 1", 0.12)
    repo.save_approval(d1.decision_id, "checker_a", "REJECT", "tra lai")
    d2 = repo.save_decision(cases["decline"], "OVERRIDE", "SENIOR_POLICY_EXCEPTION", "Maker_01", "gui lai ngoai le", 0.12)
    d3 = repo.save_decision(cases["approve"], "APPROVE", "LOW_DSR_STABLE_INCOME", "maker_02", "dong y khuyen nghi")
    repo.save_approval(d3.decision_id, "checker_a", "CONFIRM", None)
    repo.save_decision(-1, "OVERRIDE", "SENIOR_POLICY_EXCEPTION", "maker_01", "ho so khong co diem", 0.01)
    d5 = repo.save_decision(cases["review"], "REJECT", "EXCESSIVE_OVERDUE_CIC", "maker_02", "tu choi vung xam")

    s = summary_on(service, db)
    # portfolio view: latest per scored case -> decline (OVERRIDE, pending), approve (aligned), review (aligned); -1 unscored
    assert (s.latest_scored_cases, s.latest_unscored_cases, s.latest_override_cases) == (3, 1, 1)
    assert s.latest_override_rate_pct == pytest.approx(33.33)
    assert (s.latest_low_side, s.latest_high_side, s.latest_neutral) == (1, 0, 0)
    assert (s.latest_override_pending_approval, s.latest_override_confirmed, s.latest_override_rejected_by_checker) == (1, 0, 0)
    # historical view: every row
    assert (s.all_historical_decisions, s.unscored_decisions, s.historical_override_decisions, s.checker_rejected_overrides) == (5, 1, 2, 1)
    assert [(r.reason_code, r.count, r.share_pct) for r in s.reason_breakdown] == [("SENIOR_POLICY_EXCEPTION", 2, 100.0)]
    makers = {m.analyst_id.casefold(): m for m in s.makers}
    assert set(makers) == {"maker_01", "maker_02"}  # Maker_01 and maker_01 are one Maker (normalize_id, Wave 1C)
    m1, m2 = makers["maker_01"], makers["maker_02"]
    assert (m1.total_decisions, m1.scored_decisions, m1.override_decisions, m1.override_rate_pct, m1.returned_by_checker) == (3, 2, 2, 100.0, 1)
    assert (m2.total_decisions, m2.scored_decisions, m2.override_decisions, m2.override_rate_pct, m2.returned_by_checker) == (2, 2, 0, 0.0, 0)
    # recent overrides: newest first, scored only, with 4-eyes status
    assert [r.decision_id for r in s.recent_overrides] == [d2.decision_id, d1.decision_id]
    new, old = s.recent_overrides
    assert (new.decision_status.value, new.checker_id, new.direction) == ("PENDING_APPROVAL", None, "LOW_SIDE_OVERRIDE")
    assert (old.decision_status.value, old.checker_id) == ("REJECTED_BY_CHECKER", "checker_a")
    assert new.model_recommendation.value == "RECOMMEND_DECLINE" and new.challenger_pd >= 0.15 and new.override_score == 0.12
    assert d5.decision_id not in {r.decision_id for r in s.recent_overrides}
    assert "không phải số liệu vận hành thực tế" in s.demo_audit_disclaimer_vi


def test_recent_overrides_are_capped_at_25(service, cases, tmp_path) -> None:
    db = tmp_path / "audit.db"
    repo = AuditRepository(db)
    for i in range(30):
        d = repo.save_decision(cases["decline"], "APPROVE", "SENIOR_POLICY_EXCEPTION", "maker_01", f"duyet ngoai le {i}")
        repo.save_approval(d.decision_id, "checker_a", "REJECT", None)
    s = summary_on(service, db)
    assert len(s.recent_overrides) == 25 and s.historical_override_decisions == s.checker_rejected_overrides == 30
    assert (s.latest_override_cases, s.latest_override_rejected_by_checker) == (1, 1)


# ---------------------------------------------------------------------------------------------------------------- read-only on empty / legacy DBs
def _no_writes(service, db: Path):
    before = sha(db)
    s = summary_on(service, db)
    assert sha(db) == before
    # a read-only reader of a WAL-mode DB may leave the -shm index and an EMPTY -wal: nothing was written
    wal = db.with_name(db.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    assert not db.with_name(db.name + "-journal").exists()
    return s


def test_empty_db_returns_zeros_without_writing(service, tmp_path) -> None:
    db = tmp_path / "audit.db"
    AuditRepository(db)  # fresh schema, 0 rows
    s = _no_writes(service, db)
    assert (s.all_historical_decisions, s.latest_scored_cases, s.latest_override_rate_pct) == (0, 0, 0.0)
    assert s.makers == s.recent_overrides == s.reason_breakdown == []
    with sqlite3.connect(db) as conn:  # append-only triggers untouched
        triggers = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
    assert triggers == {"no_update_analyst_decisions", "no_delete_analyst_decisions",
                        "no_update_decision_approvals", "no_delete_decision_approvals"}


def test_db_without_any_table_returns_zeros_without_writing(service, tmp_path) -> None:
    db = tmp_path / "audit.db"
    sqlite3.connect(db).close()  # valid SQLite file, no tables
    assert _no_writes(service, db).all_historical_decisions == 0


def test_legacy_db_without_approvals_table(service, cases, tmp_path) -> None:
    db = tmp_path / "audit.db"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE analyst_decisions (decision_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER NOT NULL,
            action TEXT NOT NULL, reason_code TEXT NOT NULL, analyst_id TEXT NOT NULL, notes TEXT NOT NULL,
            override_score REAL, created_at TEXT NOT NULL)""")
        conn.execute("INSERT INTO analyst_decisions VALUES (NULL, ?, 'REJECT', 'EXCESSIVE_OVERDUE_CIC', 'maker_01', 'legacy', NULL, '2026-01-01')",
                     (cases["approve"],))
    s = _no_writes(service, db)
    assert (s.all_historical_decisions, s.latest_high_side, s.latest_override_pending_approval) == (1, 1, 1)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'decision_approvals'").fetchone()[0] == 0


def test_triggers_still_block_update_after_summary(service, cases, tmp_path) -> None:
    db = tmp_path / "audit.db"
    AuditRepository(db).save_decision(cases["decline"], "APPROVE", "SENIOR_POLICY_EXCEPTION", "maker_01", "duyet ngoai le")
    summary_on(service, db)
    with sqlite3.connect(db) as conn, pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE analyst_decisions SET action = 'REJECT'")


# ---------------------------------------------------------------------------------------------------------------- RBAC
def test_endpoint_is_risk_manager_only_when_auth_is_required(tmp_path) -> None:
    app = create_app(APIConfig(audit_db_path=tmp_path / "audit.db", auth_required=True))
    res = TestClient(app).get(URL)
    assert (res.status_code, res.json()["detail"]) == (401, "AUTH_REQUIRED")
    for user, code in (("maker_01", 403), ("checker_a", 403), ("risk_manager", 200)):
        c = TestClient(app)
        assert c.post("/api/v1/auth/login", json={"username": user, "password": PASSWORD}).status_code == 200
        res = c.get(URL)
        assert res.status_code == code, user
        if code == 403:
            assert res.json()["detail"] == "ROLE_FORBIDDEN"
        else:
            assert res.json()["all_historical_decisions"] == 0
    assert TestClient(create_app(APIConfig(audit_db_path=tmp_path / "legacy.db"))).get(URL).status_code == 200  # legacy mode
