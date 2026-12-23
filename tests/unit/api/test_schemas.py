"""Unit tests for Pydantic API v1 Schemas."""

import pytest
from pydantic import ValidationError
from credit_risk.api.schemas import (
    ModelScoreDetail,
    DualModelScore,
    DualCaseSummary,
    DualCaseListResponse,
    DSRSimulationRequest,
    DSRSimulationResponse,
    TreeSHAPFactor,
    DualTreeSHAPResponse,
    BenchmarkOverviewResponse,
    RiskTier,
    Recommendation,
)


def test_dual_model_score_schema():
    """Verify validation and structure of DualModelScore."""
    score_data = {
        "champion": {
            "pd": 0.0912,
            "score": 566,
            "risk_tier": RiskTier.HIGH,
            "recommendation": Recommendation.REVIEW_REQUIRED,
        },
        "challenger": {
            "pd": 0.0876,
            "score": 569,
            "risk_tier": RiskTier.HIGH,
            "recommendation": Recommendation.REVIEW_REQUIRED,
        },
        "score_delta": 3,
        "pd_delta": -0.0036,
        "recommendation_divergence": False,
    }
    dual_score = DualModelScore(**score_data)
    assert dual_score.champion.score == 566
    assert dual_score.challenger.score == 569
    assert dual_score.recommendation_divergence is False


def test_dsr_simulation_request_validation():
    """Verify input constraints on What-If DSR simulation request."""
    # Valid request
    valid_req = DSRSimulationRequest(
        case_id=42347,
        requested_credit_amount=120000.0,
        term_months=24,
        annual_interest_rate=0.18,
        verified_monthly_income=35000.0,
        existing_monthly_debt=0.0,
    )
    assert valid_req.term_months == 24
    assert valid_req.annual_interest_rate == 0.18

    # Invalid credit amount (must be > 0)
    with pytest.raises(ValidationError):
        DSRSimulationRequest(
            case_id=42347,
            requested_credit_amount=-1000.0,
            term_months=24,
            annual_interest_rate=0.18,
            verified_monthly_income=35000.0,
        )

    # Invalid term months (e.g. 0 or > 120)
    with pytest.raises(ValidationError):
        DSRSimulationRequest(
            case_id=42347,
            requested_credit_amount=100000.0,
            term_months=0,
            annual_interest_rate=0.18,
            verified_monthly_income=35000.0,
        )


def test_dsr_simulation_response_schema():
    """Verify DSR simulation output schema."""
    resp_data = {
        "case_id": 42347,
        "simulated_annuity": 5998.42,
        "simulated_dsr": 17.14,
        "dsr_status": "SAFE",
        "illustrative_safe_threshold": 40.0,
        "illustrative_caution_threshold": 60.0,
        "original_pd": 0.0876,
        "simulated_pd": 0.0412,
        "original_score": 569,
        "simulated_score": 628,
        "score_delta": 59,
        "original_tier": RiskTier.HIGH,
        "simulated_tier": RiskTier.LOW,
        "simulated_recommendation": Recommendation.RECOMMEND_APPROVAL,
        "summary_vi": "Hạn mức giảm từ 180.000 xuống 120.000 giúp DSR an toàn.",
    }
    resp = DSRSimulationResponse(**resp_data)
    assert resp.simulated_score == 628
    assert resp.dsr_status == "SAFE"


def test_benchmark_overview_response_schema():
    """Verify audited benchmark metrics response."""
    bench = BenchmarkOverviewResponse(
        champion_roc_auc=0.759159,
        challenger_roc_auc=0.783285,
        auc_delta=0.024126,
        champion_gini=0.518318,
        challenger_gini=0.566570,
        gini_delta=0.048252,
        score_psi=0.0299,
        psi_status="STABLE",
        verdict="PROMOTE_CHALLENGER",
        validation_sample_size=226794,
    )
    assert bench.verdict == "PROMOTE_CHALLENGER"
    assert bench.challenger_roc_auc > bench.champion_roc_auc
