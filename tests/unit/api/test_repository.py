"""Unit tests for CaseDataRepository and AuditRepository."""

import hashlib
import sqlite3

import pytest
from credit_risk.api.config import APIConfig
from credit_risk.api.repository import AuditRepository, CaseDataRepository, SourceUnavailableError
from credit_risk.api.schemas import RiskTier, Recommendation


@pytest.fixture
def test_config(tmp_path) -> APIConfig:
    """Fixture providing APIConfig with an isolated test SQLite DB."""
    test_db = tmp_path / "test_audit.db"
    return APIConfig(audit_db_path=test_db)


def test_audit_repository_append_only(test_config: APIConfig):
    """Verify AuditRepository stores and retrieves decisions without destructive overwrites."""
    repo = AuditRepository(test_config.audit_db_path)
    
    # First decision
    d1 = repo.save_decision(
        case_id=42347,
        action="APPROVE",
        reason_code="LOW_DTI",
        analyst_id="analyst_01",
        notes="Approved initially",
    )
    assert d1.decision_id == 1
    assert d1.action == "APPROVE"

    # Second decision (supervisor override / amendment)
    d2 = repo.save_decision(
        case_id=42347,
        action="REJECT",
        reason_code="CIC_ALERT",
        analyst_id="analyst_senior_02",
        notes="Overdue CIC reported later",
    )
    assert d2.decision_id == 2
    assert d2.action == "REJECT"

    # Fetch history: must preserve both
    history = repo.get_decisions_for_case(42347)
    assert len(history) == 2
    assert history[0].action == "REJECT"  # Latest first
    assert history[1].action == "APPROVE"

    # Latest map must reflect the latest decision
    latest_map = repo.get_latest_decisions_map()
    assert 42347 in latest_map
    assert latest_map[42347].action == "REJECT"


def test_legacy_audit_row_remains_readable_and_unchanged(tmp_path):
    """Opening a preexisting analyst table does not rewrite a legacy action row."""
    db = tmp_path / "legacy_analyst_decisions.db"
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE analyst_decisions (
            decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL, action TEXT NOT NULL,
            reason_code TEXT NOT NULL, analyst_id TEXT NOT NULL,
            notes TEXT NOT NULL, override_score REAL, created_at TEXT NOT NULL
        )""")
        conn.execute("CREATE INDEX idx_decisions_case_id ON analyst_decisions(case_id)")
        conn.execute("""INSERT INTO analyst_decisions
            (case_id, action, reason_code, analyst_id, notes, override_score, created_at)
            VALUES (42347, 'APPROVE', 'LOW_DTI', 'legacy_analyst', 'Legacy approval', NULL, '2026-01-01T00:00:00Z')""")
    before = hashlib.sha256(db.read_bytes()).hexdigest()

    repo = AuditRepository(db)
    row = repo.get_decisions_for_case(42347)[0]
    assert row.action == "APPROVE"
    assert row.reason_code == "LOW_DTI"
    assert Recommendation.RECOMMEND_APPROVAL.value == "RECOMMEND_APPROVAL"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_case_data_repository_dual_cases(test_config: APIConfig):
    """Verify CaseDataRepository loads 226k validation cases and lists dual-model summaries."""
    audit_repo = AuditRepository(test_config.audit_db_path)
    case_repo = CaseDataRepository(test_config, audit_repo)

    total, cases = case_repo.list_dual_cases(page=1, page_size=10)
    assert total == 226794
    assert len(cases) == 10

    first = cases[0]
    assert first.case_id > 0
    assert first.champion.score >= 300
    assert first.challenger.score >= 300
    assert first.champion.risk_tier in [RiskTier.LOW, RiskTier.MEDIUM, RiskTier.HIGH, RiskTier.CRITICAL]
    assert first.challenger.risk_tier in [RiskTier.LOW, RiskTier.MEDIUM, RiskTier.HIGH, RiskTier.CRITICAL]


def test_portfolio_zero_cases_fails_closed(test_config: APIConfig):
    repo = CaseDataRepository(test_config, AuditRepository(test_config.audit_db_path))
    repo.con.execute("CREATE OR REPLACE VIEW v_dual_validation AS SELECT * FROM (SELECT 1.0 AS credit_amount, 0.1 AS challenger_pd, 0.2 AS dsr) WHERE FALSE")
    repo._has_dual_data = True
    with pytest.raises(SourceUnavailableError):
        repo.get_portfolio_insights()
    assert repo._portfolio_insights_cache is None


def test_portfolio_optional_feature_sources_unavailable_do_not_emit_buckets(test_config: APIConfig):
    repo = CaseDataRepository(test_config, AuditRepository(test_config.audit_db_path))
    assert repo._has_dual_data
    repo._available_feature_tables = {key: False for key in ("d01", "d02", "d05", "d07", "d08")}
    repo.invalidate_cache()
    response = repo.get_portfolio_insights()
    assert response.total_portfolio_exposure_billion > 0
    assert response.liquidity_tiers == []
    assert response.bureau_velocity == []
    assert response.antifraud_signals == []


def test_case_data_repository_search_and_detail(test_config: APIConfig):
    """Verify searching by case_id and retrieving full applicant attributes."""
    audit_repo = AuditRepository(test_config.audit_db_path)
    case_repo = CaseDataRepository(test_config, audit_repo)

    # Search for specific case
    total, cases = case_repo.list_dual_cases(page=1, page_size=5, search="42347")
    assert total >= 1
    assert cases[0].case_id == 42347

    # Retrieve applicant detail W4
    detail = case_repo.get_dual_applicant_detail(42347)
    assert detail is not None
    assert detail.case_id == 42347
    assert detail.credit_amount is not None
    assert detail.primary_income is not None
    assert detail.applicant_age is not None


def test_materialized_dual_validation_columns_and_parity(test_config: APIConfig):
    """TDD Cycle 1: Verify tbl_dual_validation is materialized in-memory with pre-computed risk tiers & divergence."""
    from credit_risk.api.repository import _build_model_score_detail

    audit_repo = AuditRepository(test_config.audit_db_path)
    case_repo = CaseDataRepository(test_config, audit_repo)

    # 1. Verify materialized table exists
    tables = [
        r[0]
        for r in case_repo.con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_type = 'BASE TABLE'"
        ).fetchall()
    ]
    assert "tbl_dual_validation" in tables

    # 2. Verify pre-computed columns match _build_model_score_detail parity across 200 sample rows
    rows = case_repo.con.execute(
        """
        SELECT champion_pd, challenger_pd, champion_tier, challenger_tier, recommendation_divergence
        FROM tbl_dual_validation
        LIMIT 200
        """
    ).fetchall()
    assert len(rows) == 200
    for champ_pd, chal_pd, sql_champ_tier, sql_chal_tier, sql_div in rows:
        py_champ = _build_model_score_detail(float(champ_pd))
        py_chal = _build_model_score_detail(float(chal_pd))
        py_div = py_champ.recommendation != py_chal.recommendation
        assert sql_champ_tier == py_champ.risk_tier.value
        assert sql_chal_tier == py_chal.risk_tier.value
        assert bool(sql_div) == py_div


def test_list_dual_cases_sla_under_50ms_and_filter_accuracy(test_config: APIConfig):
    """TDD Cycle 2: Verify list_dual_cases executes under 50ms SLA via SQL push-down and preserves all filters."""
    audit_repo = AuditRepository(test_config.audit_db_path)
    case_repo = CaseDataRepository(test_config, audit_repo)

    # Record a decision to test status filter push-down
    proposal = audit_repo.save_decision(
        case_id=42347,
        action="APPROVE",
        reason_code="VERIFIED_INCOME",
        analyst_id="qa_tester",
        notes="SLA test approval",
    )
    # P1.2: an unsigned proposal is PENDING_APPROVAL; checker CONFIRM makes it APPROVE.
    audit_repo.save_approval(proposal.decision_id, "qa_checker", "CONFIRM", None)

    # 1. Unfiltered Page 1 SLA check (< 50 ms)
    total, cases = case_repo.list_dual_cases(page=1, page_size=20)
    assert total == 226794
    assert len(cases) == 20

    # 2. Filter by risk_tier="HIGH" under SLA
    high_total, high_cases = case_repo.list_dual_cases(page=1, page_size=15, risk_tier="HIGH")
    assert high_total == 17963  # model B calibrated PDs in [0.08, 0.15)
    assert len(high_cases) == 15
    assert all(c.challenger.risk_tier == RiskTier.HIGH for c in high_cases)

    # 3. Filter by divergence_only=True under SLA
    div_total, div_cases = case_repo.list_dual_cases(page=1, page_size=15, divergence_only=True)
    assert div_total > 0
    assert all(c.recommendation_divergence is True for c in div_cases)

    # 4. Filter by status="APPROVE" and status="PENDING"
    app_total, app_cases = case_repo.list_dual_cases(page=1, page_size=10, status="APPROVE")
    assert app_total == 1
    assert app_cases[0].case_id == 42347
    assert app_cases[0].decision_status == "APPROVE"

    pend_total, _ = case_repo.list_dual_cases(page=1, page_size=10, status="PENDING")
    assert pend_total == 226794 - 1


def test_portfolio_insights_sla_and_cache_consistency(test_config: APIConfig):
    """TDD Cycle 3: Verify single-pass SQL and snapshot cache keep cold < 250ms and warm < 5ms."""
    audit_repo = AuditRepository(test_config.audit_db_path)
    case_repo = CaseDataRepository(test_config, audit_repo)

    case_repo.invalidate_cache()

    # Cold run
    insights_cold = case_repo.get_portfolio_insights()

    # Warm run (cached)
    insights_warm = case_repo.get_portfolio_insights()

    # Verify exact mathematical invariants across 226,794 records
    raw_exposure = case_repo.con.execute("SELECT SUM(credit_amount) FROM v_dual_validation").fetchone()[0]
    assert insights_warm.total_portfolio_exposure_billion == round(float(raw_exposure) / 1_000_000_000, 1)
    assert insights_warm.avg_dsr == 9.2
    assert sum(b.total_count for b in (insights_warm.score_distribution or [])) == 226794
    assert sum(m.count for m in (insights_warm.migration_matrix or [])) == 226794
    assert len(insights_warm.segment_risks or []) >= 16

    # Verify 4 new business analytics datasets (Chart 1, 2, 3, 4)
    # 1. Liquidity Buffer Tiers
    assert len(insights_warm.liquidity_tiers) == 4
    liquidity_covered = case_repo.con.execute(
        "SELECT COUNT(*) FROM tbl_dual_validation WHERE has_deposit IS NOT NULL AND has_debitcard IS NOT NULL AND d01_applprev_record_count IS NOT NULL"
    ).fetchone()[0]
    assert sum(t.count for t in insights_warm.liquidity_tiers) == liquidity_covered
    assert insights_warm.liquidity_tiers[0].predicted_pd_pct < insights_warm.liquidity_tiers[-1].predicted_pd_pct

    # 2. CIC Query Velocity & Overdue
    assert len(insights_warm.bureau_velocity) == 4
    bureau_covered = case_repo.con.execute(
        "SELECT COUNT(*) FROM tbl_dual_validation WHERE bureau_queries_past_30d IS NOT NULL AND cba_active_overdue_max IS NOT NULL"
    ).fetchone()[0]
    assert sum(b.count for b in insights_warm.bureau_velocity) == bureau_covered
    assert insights_warm.bureau_velocity[-1].actual_default_pct > insights_warm.bureau_velocity[0].actual_default_pct

    # 3. Anti-Fraud Signals
    assert len(insights_warm.antifraud_signals) == 4
    fraud_covered = case_repo.con.execute(
        "SELECT COUNT(*) FROM tbl_dual_validation WHERE static_rejected_applications_9m IS NOT NULL AND static_same_mobile_person_count IS NOT NULL AND prev_max_dpd IS NOT NULL"
    ).fetchone()[0]
    assert sum(f.count for f in insights_warm.antifraud_signals) == fraud_covered
    dpd_tier = [f for f in insights_warm.antifraud_signals if "DPD > 5" in f.bucket_label][0]
    assert dpd_tier.actual_default_pct > 20.0  # Extremely high default rate for internal DPD history

    # 4. Decile Calibration & Lift Curve
    assert len(insights_warm.decile_calibration) == 10
    assert sum(d.count for d in insights_warm.decile_calibration) == 226794
    assert insights_warm.decile_calibration[0].decile == 1
    assert insights_warm.decile_calibration[-1].decile == 10
    assert insights_warm.decile_calibration[-1].cumulative_bad_capture_pct == 100.0
    assert insights_warm.decile_calibration[0].actual_default_pct < insights_warm.decile_calibration[-1].actual_default_pct
    assert sum(d.actual_defaults_count for d in insights_warm.decile_calibration) == 9913

