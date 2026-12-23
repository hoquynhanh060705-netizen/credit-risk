"""Wave 0 (PA-A) regressions: What-If keeps PD when nothing is changed, Gold-exact What-If features, EL = PD x EAD x LGD."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from credit_risk.api.config import APIConfig
from credit_risk.api.schemas import DSRSimulationRequest, PortfolioInsightsResponse
from credit_risk.api.service import DecisionSupportService, _apply_what_if_features

ZERO_EDIT_CASES = (42358, 42347, 42349, 42437, 42496)  # real VALIDATION rows with amount, annuity and income


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> DecisionSupportService:
    return DecisionSupportService(APIConfig(audit_db_path=tmp_path_factory.mktemp("wave0") / "audit.db"))


@pytest.mark.parametrize("case_id", ZERO_EDIT_CASES)
def test_what_if_with_the_cases_own_values_keeps_pd_and_score(service: DecisionSupportService, case_id: int) -> None:
    row = service.case_repo.get_gold_feature_row(case_id).iloc[0]
    req = DSRSimulationRequest(
        case_id=case_id, requested_credit_amount=float(row["requested_credit_amount"]), term_months=24,
        verified_monthly_income=float(row["main_monthly_income"]), requested_annuity=float(row["requested_annuity"]),
        existing_monthly_debt=0.0,
    )
    res = service.simulate_dsr(req)
    assert abs(res.simulated_pd - res.original_pd) <= 1e-4
    assert res.score_delta == 0
    assert res.simulated_annuity == pytest.approx(float(row["requested_annuity"]), abs=0.01)
    assert not any(code in res.summary_vi for code in ("SAFE", "CAUTION", "CRITICAL", "MEDIUM", "HIGH"))


def test_what_if_features_follow_the_gold_formulas() -> None:
    row = pd.DataFrame([{"bureau_total_debt": float("nan"), "debitcard_avg_balance_180d_max": 6000.0, "ratio_avg_balance_to_annuity": 9.9}])
    sim = _apply_what_if_features(row, p=48000.0, annuity=3000.0, income=20000.0).iloc[0]
    assert sim["requested_credit_amount"] == 48000.0 and sim["requested_annuity"] == 3000.0 and sim["main_monthly_income"] == 20000.0
    assert sim["debt_service_ratio"] == 0.15  # annuity / income, rounded to 4 like Gold, no other debt
    assert sim["credit_to_income_ratio"] == 2.4
    assert sim["ratio_annuity_to_monthly_income"] == pytest.approx(0.15)
    assert sim["ratio_total_debt_to_annual_income"] == pytest.approx(48000.0 / 240000.0)  # COALESCE(NaN debt, 0)
    assert sim["ratio_avg_balance_to_annuity"] == pytest.approx(2.0)  # 6000 / 3000


def test_what_if_ratios_round_half_up_like_gold() -> None:
    # 6109 / 20000 = 0.30545: Gold (DuckDB ROUND) stores 0.3055, Python round() would give 0.3054
    sim = _apply_what_if_features(pd.DataFrame([{}]), p=6109.0, annuity=6109.0, income=20000.0).iloc[0]
    assert (sim["debt_service_ratio"], sim["credit_to_income_ratio"]) == (0.3055, 0.3055)


def test_what_if_leaves_the_balance_ratio_when_the_balance_is_unknown() -> None:
    row = pd.DataFrame([{"bureau_total_debt": 12000.0, "debitcard_avg_balance_180d_max": float("nan"), "ratio_avg_balance_to_annuity": float("nan")}])
    sim = _apply_what_if_features(row, p=24000.0, annuity=2000.0, income=10000.0).iloc[0]
    assert math.isnan(sim["ratio_avg_balance_to_annuity"])
    assert sim["ratio_total_debt_to_annual_income"] == pytest.approx(36000.0 / 120000.0)


def test_displayed_dsr_includes_other_debt_but_the_model_feature_does_not(service: DecisionSupportService) -> None:
    row = service.case_repo.get_gold_feature_row(42358).iloc[0]
    base = dict(case_id=42358, requested_credit_amount=float(row["requested_credit_amount"]), term_months=24,
                verified_monthly_income=float(row["main_monthly_income"]), requested_annuity=float(row["requested_annuity"]))
    plain = service.simulate_dsr(DSRSimulationRequest(**base))
    with_debt = service.simulate_dsr(DSRSimulationRequest(**base, existing_monthly_debt=1000.0))
    assert with_debt.simulated_dsr > plain.simulated_dsr
    assert with_debt.simulated_pd == plain.simulated_pd


def test_request_without_requested_annuity_still_uses_the_amortization_formula() -> None:
    req = DSRSimulationRequest(case_id=1, requested_credit_amount=24000.0, term_months=12, annual_interest_rate=0.12, verified_monthly_income=10000.0)
    assert req.requested_annuity is None


def test_expected_loss_scales_with_the_assumed_lgd(tmp_path) -> None:
    out = {}
    for lgd in (0.45, 0.90):
        svc = DecisionSupportService(APIConfig(audit_db_path=tmp_path / f"a{lgd}.db", default_lgd=lgd))
        out[lgd] = svc.get_portfolio_insights()
    assert out[0.45].assumed_lgd == 0.45 and out[0.90].assumed_lgd == 0.90
    assert out[0.90].cumulative_expected_loss_pct == pytest.approx(2 * out[0.45].cumulative_expected_loss_pct, abs=0.02)
    assert APIConfig().default_lgd == 0.45
    assert "assumed_lgd" in PortfolioInsightsResponse.model_fields
