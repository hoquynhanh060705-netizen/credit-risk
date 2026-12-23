"""Wave 1B (SPEC-WEB-UI-WAVE1-PA-A-V2 §2): 134 Vietnamese feature labels, two-layer reason codes on the full SHAP vector, 1A fix."""

from __future__ import annotations

import datetime as dt
import math
import re

import pytest

from credit_risk.api import credit_history as CH
from credit_risk.api.config import APIConfig
from credit_risk.api.service import (
    EXTINCT_TAX_FEATURES,
    FEATURE_METADATA_W4,
    REASON_CODE_LABEL_VI,
    SENSITIVE_DEMOGRAPHIC_FEATURES,
    DecisionSupportService,
    build_reason_codes,
    reason_code_of,
)
from credit_risk.models.v5_sr11_7_clean import DROPPED_TAX5

EXCLUDED = SENSITIVE_DEMOGRAPHIC_FEATURES | EXTINCT_TAX_FEATURES


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> DecisionSupportService:
    return DecisionSupportService(APIConfig(audit_db_path=tmp_path_factory.mktemp("wave1b") / "audit.db"))


def _excluded_labels() -> set[str]:
    return {FEATURE_METADATA_W4[f]["vi"] for f in EXCLUDED}


# ---------------------------------------------------------------------------------------------------------------- metadata
def test_every_serving_predictor_has_a_real_vietnamese_label(service: DecisionSupportService) -> None:
    predictors = service.dual_engine.challenger_predictors
    assert len(predictors) == 130
    for p in predictors:
        meta = FEATURE_METADATA_W4.get(p)
        assert meta is not None, p
        vi = meta["vi"]
        assert "_" not in vi and vi != p.replace("_", " ").title(), (p, vi)  # no raw column name, no Title-Case fallback
        assert any(ord(ch) > 127 for ch in vi), (p, vi)  # Vietnamese diacritics, not an English label
        assert not re.search(r"\b(Max|Min|Mean|Avg|Sum|Count|Cba|Cbb|Ratio|Pmt)\b", vi), (p, vi)  # no English aggregation words left
        assert meta["group"] != "GENERAL" and meta["desc"] and not meta["desc"].startswith("Đặc trưng định lượng hồ sơ:"), p


def test_income_descriptions_say_declared_monthly_income() -> None:
    assert FEATURE_METADATA_W4["main_monthly_income"]["desc"] == "Thu nhập khai báo hàng tháng (chưa xác minh)."
    ratio = FEATURE_METADATA_W4["credit_to_income_ratio"]["desc"]
    assert "thu nhập khai báo hàng tháng" in ratio and "năm" not in ratio  # feature_wave2.py:143 divides by monthly income


def test_exclusion_lists_are_exact() -> None:
    assert SENSITIVE_DEMOGRAPHIC_FEATURES == {"gender", "applicant_age", "marital_status", "num_dependents", "education_level",
                                              "income_source_type", "person_applicant_children_max", "person_education_nunique"}
    assert EXTINCT_TAX_FEATURES == set(DROPPED_TAX5)
    assert not any("CIC" in c for c in REASON_CODE_LABEL_VI) and not any("CIC" in v for v in REASON_CODE_LABEL_VI.values())


# ---------------------------------------------------------------------------------------------------------------- Layer 1 (synthetic)
def test_excluded_features_never_become_reason_codes_and_share_is_exact() -> None:
    shap = {"gender": 2.0, "tax_record_count": 1.0, "debt_service_ratio": 0.6, "requested_annuity": 0.4, "cba_active_overdue_max": -0.5,
            "applicant_age": -3.0}
    raw = {f: 1.0 for f in shap}
    out = build_reason_codes(shap, raw)
    assert out["excluded_risk_share_pct"] == 75.0  # (2 + 1) / (2 + 1 + 0.6 + 0.4); negative SHAP never counts
    codes = out["reason_codes_risk"] + out["reason_codes_protective"]
    assert [c.code for c in out["reason_codes_risk"]] == ["DSR_AND_DEBT_BURDEN"]  # summed: 0.6 + 0.4
    assert out["reason_codes_risk"][0].shap_sum == 1.0 and out["reason_codes_risk"][0].feature_count == 2
    assert [c.code for c in out["reason_codes_protective"]] == ["OVERDUE_BUREAU"]  # applicant_age -3.0 is dropped, not protective
    assert not {n for c in codes for n in c.contributing_features_vi} & _excluded_labels()
    assert "75.0%" in out["reason_code_disclosure_vi"]


def test_share_is_zero_without_positive_shap() -> None:
    assert build_reason_codes({"gender": -1.0, "debt_service_ratio": -0.2}, {})["excluded_risk_share_pct"] == 0.0
    assert build_reason_codes({}, {})["excluded_risk_share_pct"] == 0.0


def test_nan_maps_by_feature_family_never_one_bucket() -> None:
    assert reason_code_of("cba_active_credit_limit_max", True) == "NO_ACTIVE_BUREAU_CONTRACT"
    assert reason_code_of("cba_closed_overdue_max", True) == "NO_CLOSED_BUREAU_CONTRACT"
    assert reason_code_of("cbb_unpaid_debt_max", True) == reason_code_of("bureau_risk_score", True) == "NO_BUREAU_RECORD"
    assert reason_code_of("d01_applprev_actualdpd_943P_max", True) == reason_code_of("static_rejected_applications_9m", True) == "NO_INTERNAL_APPL_HISTORY"
    assert reason_code_of("debitcard_turnover_30d_max", True) == reason_code_of("deposit_amount_sum", True) == "NO_DEPOSIT_OR_CARD_DATA"
    assert reason_code_of("ratio_annuity_to_monthly_income", True) == "MISSING_APPLICANT_INFO"
    assert reason_code_of("cba_active_overdue_max", False) == "OVERDUE_BUREAU"  # a real value is credit behaviour
    out = build_reason_codes({"cba_active_credit_limit_max": 0.3}, {"cba_active_credit_limit_max": float("nan")})
    assert [(c.code, c.kind) for c in out["reason_codes_risk"]] == [("NO_ACTIVE_BUREAU_CONTRACT", "NO_RECORD")]
    assert "MISSING_CREDIT_HISTORY" not in REASON_CODE_LABEL_VI


# ---------------------------------------------------------------------------------------------------------------- Layer 1 + 2 (real VALIDATION rows)
@pytest.mark.parametrize("case_id", (42358, 42347))
def test_real_case_reason_codes_use_the_full_shap_vector(service: DecisionSupportService, case_id: int) -> None:
    eng = service.dual_engine
    row_df = service.case_repo.get_gold_feature_row(case_id)
    row = row_df.iloc[0]
    contribs = eng.challenger_booster.predict(eng._row_to_matrix(row, eng.challenger_predictors, eng.challenger_vocab), pred_contrib=True)[0]
    full = {p: float(contribs[i]) for i, p in enumerate(eng.challenger_predictors)}
    assert len(full) == 130

    resp = service.shap_explainer.explain(case_id, row_df)
    expected = build_reason_codes(full, {p: row.get(p) for p in full})
    assert resp.excluded_risk_share_pct == expected["excluded_risk_share_pct"]
    assert [c.model_dump() for c in resp.reason_codes_risk] == [c.model_dump() for c in expected["reason_codes_risk"]]
    pos = sum(v for v in full.values() if v > 0)
    assert 0.0 <= resp.excluded_risk_share_pct <= 100.0
    assert math.isclose(resp.excluded_risk_share_pct, sum(v for f, v in full.items() if v > 0 and f in EXCLUDED) / pos * 100, abs_tol=0.01)

    assert 1 <= len(resp.reason_codes_risk) <= 5 and len(resp.reason_codes_protective) <= 3
    assert all(c.shap_sum > 0 for c in resp.reason_codes_risk) and all(c.shap_sum < 0 for c in resp.reason_codes_protective)
    names = {n for c in resp.reason_codes_risk + resp.reason_codes_protective for n in c.contributing_features_vi}
    assert not names & _excluded_labels()
    for f in resp.all_factors:  # Layer 2 keeps excluded features, flagged
        expected_flag = "SENSITIVE_DEMOGRAPHIC" if f.feature_name in SENSITIVE_DEMOGRAPHIC_FEATURES else (
            "EXTINCT_TAX" if f.feature_name in EXTINCT_TAX_FEATURES else "NONE")
        assert f.policy_flag == expected_flag and f.is_missing_value == (f.feature_value == "N/A")


def test_42358_top_demographic_driver_is_flagged_not_a_reason(service: DecisionSupportService) -> None:
    resp = service.shap_explainer.explain(42358, service.case_repo.get_gold_feature_row(42358))
    top = {f.feature_name: f for f in resp.all_factors[:3]}
    assert top["income_source_type"].policy_flag == "SENSITIVE_DEMOGRAPHIC"
    assert resp.excluded_risk_share_pct > 0
    assert FEATURE_METADATA_W4["income_source_type"]["vi"] not in {n for c in resp.reason_codes_risk for n in c.contributing_features_vi}


# ---------------------------------------------------------------------------------------------------------------- 1A leftover
def test_closed_slot_without_any_dpd_or_overdue_observation_is_unknown() -> None:
    rec = dict(case_id=1, priority_rank=1, priority_bucket=4, source="BUREAU_CLOSED", num_group1=0, status="CLOSED", days_before_t0=500,
               d2_min_months_ago=None, d2_months=0, credit_amount=1000.0, annuity=100.0, outstanding_debt=None, current_overdue_amount=None,
               current_dpd=None, historical_max_dpd=None, historical_max_overdue=None, historical_max_dpd_6m=None, is_currently_overdue=False,
               d1_merged_rows=1, has_d2_obs=False, start_date=dt.date(2019, 1, 1), end_date=None, repayment_date=None)
    assert CH.summarize([rec])["has_historical_overdue"] == "UNKNOWN"
    assert CH.summarize([{**rec, "historical_max_dpd": 0.0}])["has_historical_overdue"] == "NO"
