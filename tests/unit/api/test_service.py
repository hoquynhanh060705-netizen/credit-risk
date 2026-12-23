"""Unit tests for Decision Support Service, DualModelEngine, TreeSHAPExplainer, and DSRSimulator."""

import pytest
from credit_risk.api.config import APIConfig
from credit_risk.api.repository import AuditRepository, CaseDataRepository, SourceUnavailableError
from credit_risk.api.schemas import DSRSimulationRequest, RiskTier, Recommendation
from credit_risk.api.service import DecisionSupportService, DSRSimulator


@pytest.fixture
def service(tmp_path) -> DecisionSupportService:
    """Fixture providing initialized DecisionSupportService with test DB."""
    test_db = tmp_path / "test_service_audit.db"
    config = APIConfig(audit_db_path=test_db)
    return DecisionSupportService(config)


def test_dual_model_engine_initialization(service: DecisionSupportService):
    """Verify both Champion A and Challenger V4 boosters are loaded."""
    assert service.dual_engine.champion_booster is not None
    assert service.dual_engine.challenger_booster is not None
    assert len(service.dual_engine.champion_predictors) == 108
    assert len(service.dual_engine.challenger_predictors) == 130


def test_benchmark_overview(service: DecisionSupportService):
    """Verify benchmark metrics load correctly from audited report, including KS, Brier, Top Features, and Monthly Cohorts."""
    overview = service.get_benchmark_overview()
    assert overview.champion_roc_auc > 0.75
    assert overview.challenger_roc_auc > 0.77
    assert overview.auc_delta == 0.013783  # model B vs Champion A (exact, was > 0.015 for V5)
    assert overview.verdict == "NOT_AUTHORIZED"
    assert overview.score_psi < 0.10  # STABLE
    
    # Audited discriminatory & calibration metrics
    assert overview.champion_ks > 0.35
    assert overview.challenger_ks > overview.champion_ks
    assert overview.champion_brier > 0.03
    assert overview.challenger_brier < overview.champion_brier  # Lower Brier is better
    assert overview.challenger_pr_auc > overview.champion_pr_auc

    # Top features (Global Feature Gain & Tree Splits)
    assert len(overview.top_features) >= 12
    assert overview.top_features[0].feature_name == "applicant_age"
    assert overview.top_features[0].gain > 20000.0
    assert overview.top_features[0].display_name_vi != ""

    # Monthly Cohorts (2020-01 to 2020-04)
    assert len(overview.monthly_cohorts) == 4
    assert overview.monthly_cohorts[0].month == "2020-01"
    assert overview.monthly_cohorts[0].auc_challenger > overview.monthly_cohorts[0].auc_champion
    assert overview.monthly_cohorts[0].default_rate_pct > 0.0


def test_dual_cases_listing(service: DecisionSupportService):
    """Verify dual cases queue returns populated dual scores."""
    res = service.get_dual_cases(page=1, page_size=5)
    assert res.total == 226794
    assert len(res.cases) == 5

    first = res.cases[0]
    assert first.champion.score >= 300
    assert first.challenger.score >= 300
    assert first.champion.pd >= 0.0
    assert first.challenger.pd >= 0.0


def test_missing_gold_feature_row_fails_closed(service: DecisionSupportService, monkeypatch):
    """Existing case must not receive fabricated scores or SHAP when its feature row is absent."""
    monkeypatch.setattr(service.case_repo, "get_gold_feature_row", lambda case_id: None)
    with pytest.raises(SourceUnavailableError):
        service.get_dual_case_detail(42347)


def test_dual_case_detail_and_shap(service: DecisionSupportService):
    """Verify case detail returns applicant info, dual score, and TreeSHAP factors."""
    detail = service.get_dual_case_detail(42347)
    assert detail is not None
    assert detail.applicant.case_id == 42347

    # Dual score
    assert detail.dual_score.champion.score >= 300
    assert detail.dual_score.challenger.score >= 300

    # TreeSHAP factors
    shap = detail.shap_explanation
    assert shap.case_id == 42347
    assert len(shap.all_factors) > 0
    assert len(shap.top_risk_increasing) > 0 or len(shap.top_risk_decreasing) > 0

    top_factor = (shap.top_risk_increasing + shap.top_risk_decreasing)[0]
    assert top_factor.display_name_vi != ""
    assert top_factor.direction in ["RISK_INCREASING", "RISK_DECREASING"]


def test_dsr_simulator_calculation(service: DecisionSupportService):
    """Verify What-If DSR calculation and dynamic score recalculation."""
    req = DSRSimulationRequest(
        case_id=42347,
        requested_credit_amount=100000.0,
        term_months=24,
        annual_interest_rate=0.18,
        verified_monthly_income=30000.0,
        existing_monthly_debt=0.0,
    )
    sim_res = service.simulate_dsr(req)
    assert sim_res.case_id == 42347
    assert sim_res.simulated_annuity > 0
    assert sim_res.simulated_dsr > 0
    assert sim_res.dsr_status in ["SAFE", "CAUTION", "CRITICAL"]
    assert sim_res.simulated_score >= 300
    assert len(sim_res.summary_vi) > 10


def test_challenger_online_offline_parity(service: DecisionSupportService):
    """Verify Challenger V4 online single-case inference matches offline validation score within 1e-4."""
    total, cases = service.case_repo.list_dual_cases(page=1, page_size=20)
    assert total > 0
    assert len(cases) > 0
    for case in cases[:10]:
        df_row = service.case_repo.get_gold_feature_row(case.case_id)
        assert df_row is not None
        online_pd = service.dual_engine.predict_challenger(df_row)
        assert abs(online_pd - case.challenger.pd) < 0.0001, (
            f"Case {case.case_id} online PD ({online_pd}) diverges from offline ({case.challenger.pd})"
        )


def test_dual_case_detail_champion_parity(service: DecisionSupportService):
    """Verify Champion A score in case detail matches offline validation score exactly."""
    total, cases = service.case_repo.list_dual_cases(page=1, page_size=5)
    assert len(cases) > 0
    for case in cases:
        detail = service.get_dual_case_detail(case.case_id)
        assert detail is not None
        assert detail.dual_score.champion.pd == case.champion.pd
        assert detail.dual_score.champion.score == case.champion.score
