"""Unit & Training-Serving Parity tests for Shared Mixed-Mode ODT (`on_demand.py`).

Verifies:
- Exact 0.0 bit-for-bit parity between `compute_whatif_odts_batch` and `compute_whatif_odts_single`.
- `income < 1000 -> NULL` masking policy on all 5 income-denominated ODTs.
- Proportional loan scaling preserves `implied_repay_multiple` bit-for-bit.
- 3-tier Serving separation: `existing_monthly_debt` updates ONLY `displayed_total_dsr` (0 model skew),
  and `inference_helper_columns` not in `model_feature_order` are dropped before `predict()`.
- Negative `ap_outdebt_sum_t0d` / `cba_act_instl_sum_t0d` clamped safely to >= 0.0.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from credit_risk.features.on_demand import (
    BUSINESS_DISPLAY_FIELDS,
    INFERENCE_HELPER_COLUMNS,
    ODT_EXTENDED_6,
    SERVING_KEYS,
    WHATIF_DEPENDENCY_GRAPH,
    apply_whatif_scenario_batch,
    compute_amortized_annuity,
    compute_odt_formula_hash,
    compute_whatif_odts_batch,
    compute_whatif_odts_single,
    gold_round4_array,
    gold_round4_scalar,
)


def test_gold_round4_half_away_from_zero_batch_equals_scalar() -> None:
    vals = np.array([0.12345, 0.12344, 0.12355, -0.12345, 0.0, 1.99995, np.nan, np.inf], dtype=np.float64)
    arr_out = gold_round4_array(vals)
    for i, v in enumerate(vals):
        sc_out = gold_round4_scalar(float(v))
        if math.isnan(sc_out):
            assert math.isnan(float(arr_out[i]))
        else:
            assert float(arr_out[i]) == sc_out
    assert gold_round4_scalar(0.12345) == 0.1235
    assert gold_round4_scalar(0.12355) == 0.1236
    assert gold_round4_scalar(-0.12345) == -0.1235


def test_odt_batch_vs_single_exact_zero_skew_parity() -> None:
    df = pd.DataFrame(
        {
            "case_id": [101, 102, 103, 104, 105, 106],
            "requested_credit_amount": np.array([50000.0, 120000.0, 30000.0, 40000.0, 80000.0, 25000.0], dtype=np.float32),
            "requested_annuity": np.array([4500.0, 6200.0, 2100.0, 3400.0, 5000.0, 2000.0], dtype=np.float32),
            "main_monthly_income": np.array([45000.0, 80000.0, 608.0, 0.0, 1000.0, 35000.0], dtype=np.float32),
            "static_pmtnum_254L": np.array([12.0, 24.0, 18.0, np.nan, 24.0, 12.0], dtype=np.float32),
            "ap_outdebt_sum_t0d": np.array([15000.0, np.nan, 5000.0, 1000.0, -50.0, 0.0], dtype=np.float32),
            "cba_act_instl_sum_t0d": np.array([2500.0, 0.0, np.nan, 500.0, -10.0, 1200.0], dtype=np.float32),
        }
    )

    batch_odts = compute_whatif_odts_batch(df)
    assert list(batch_odts.columns) == list(ODT_EXTENDED_6)

    for idx in range(len(df)):
        row_dict = df.iloc[idx].to_dict()
        single_inputs, _ = compute_whatif_odts_single(row_dict, model_feature_order=ODT_EXTENDED_6)
        for col in ODT_EXTENDED_6:
            b_val = float(batch_odts.iloc[idx][col])
            s_val = float(single_inputs[col])
            if math.isnan(b_val):
                assert math.isnan(s_val), f"Row {idx} col {col}: batch=NaN vs single={s_val}"
            else:
                assert b_val == s_val, f"Row {idx} col {col}: batch={b_val} != single={s_val}"

    # Verify income < 1000 (rows 2 & 3: 608 and 0) produce NULL on all 5 income-denominated ODTs
    for bad_idx in (2, 3):
        for col in (
            "debt_service_ratio",
            "credit_to_income_ratio",
            "net_income_after_req_annuity",
            "ratio_internal_total_debt_to_income_t0d",
            "total_monthly_obligations_to_income_t0d",
        ):
            assert math.isnan(float(batch_odts.iloc[bad_idx][col]))
    # Row 4 (income == 1000.0) is valid (>= 1000) and negative ap_outdebt/cba_instl clamped to 0.0
    assert float(batch_odts.iloc[4]["ratio_internal_total_debt_to_income_t0d"]) == float(np.float32(80000.0 / 12000.0))
    assert float(batch_odts.iloc[4]["total_monthly_obligations_to_income_t0d"]) == float(np.float32(5000.0 / 1000.0))


def test_serving_3_tier_separation_other_debt_never_skews_model_inputs() -> None:
    pre = {
        "case_id": 999,
        "date_decision": "2020-02-01",
        "WEEK_NUM": 55,
        "requested_credit_amount": 60000.0,
        "requested_annuity": 5000.0,
        "main_monthly_income": 50000.0,
        "static_pmtnum_254L": 12.0,
        "ap_outdebt_sum_t0d": 12000.0,
        "cba_act_instl_sum_t0d": 3000.0,
    }
    # Slim model signature omits inference helpers `ap_outdebt_sum_t0d` and `cba_act_instl_sum_t0d`
    slim_order = (
        "requested_credit_amount",
        "requested_annuity",
        "main_monthly_income",
        "debt_service_ratio",
        "total_monthly_obligations_to_income_t0d",
    )
    m_zero, d_zero = compute_whatif_odts_single(
        pre, request_parameters={"existing_monthly_debt": 0.0}, model_feature_order=slim_order
    )
    m_huge, d_huge = compute_whatif_odts_single(
        pre, request_parameters={"existing_monthly_debt": 20000.0}, model_feature_order=slim_order
    )

    # Model inputs are 100% immune to UI `existing_monthly_debt`!
    assert m_zero == m_huge
    assert tuple(m_zero.keys()) == slim_order
    for dropped in (*SERVING_KEYS, "ap_outdebt_sum_t0d", "cba_act_instl_sum_t0d", *BUSINESS_DISPLAY_FIELDS):
        assert dropped not in m_zero
    # Display fields reflect analyst's existing_monthly_debt
    assert d_zero["displayed_total_dsr"] == 10.0
    assert d_huge["displayed_total_dsr"] == 50.0
    assert d_huge["displayed_loan_dsr"] == 10.0


def test_whatif_proportional_scaling_preserves_irm_and_tracks_null_transitions() -> None:
    base = pd.DataFrame(
        {
            "requested_credit_amount": np.array([100000.0, 40000.0], dtype=np.float32),
            "requested_annuity": np.array([5000.0, 3000.0], dtype=np.float32),
            "main_monthly_income": np.array([50000.0, 900.0], dtype=np.float32),  # row 1 crosses 1000 at +50%!
            "static_pmtnum_254L": np.array([24.0, 12.0], dtype=np.float32),
            "ap_outdebt_sum_t0d": np.array([10000.0, 0.0], dtype=np.float32),
            "cba_act_instl_sum_t0d": np.array([2000.0, 0.0], dtype=np.float32),
        }
    )
    odts = compute_whatif_odts_batch(base)
    full = pd.concat([base, odts], axis=1)
    order = tuple(full.columns)

    # Loan -30% proportional: implied_repay_multiple is bit-exact invariant
    sim_loan, meta_loan = apply_whatif_scenario_batch(full, amt_mult=0.70, inc_mult=1.0, feature_order=order)
    assert np.array_equal(
        sim_loan["implied_repay_multiple"].to_numpy(),
        full["implied_repay_multiple"].to_numpy(),
    )
    assert meta_loan["total_null_transitions"] == 0
    assert float(sim_loan.iloc[0]["ratio_internal_total_debt_to_income_t0d"]) < float(full.iloc[0]["ratio_internal_total_debt_to_income_t0d"])
    assert float(sim_loan.iloc[0]["total_monthly_obligations_to_income_t0d"]) < float(full.iloc[0]["total_monthly_obligations_to_income_t0d"])

    # Income +50%: row 1 (900 -> 1350) crosses 1000 threshold -> null_to_nonnull == 1 per income ODT!
    sim_inc, meta_inc = apply_whatif_scenario_batch(full, amt_mult=1.0, inc_mult=1.5, feature_order=order)
    assert meta_inc["null_transitions"]["debt_service_ratio"]["null_to_nonnull"] == 1
    assert meta_inc["total_null_transitions"] == 5

    # Amortization sanity & hash determinism
    ann = compute_amortized_annuity(120000.0, 12, 0.0)
    assert ann == pytest.approx(10000.0)
    assert len(compute_odt_formula_hash()) == 64
    assert "existing_monthly_debt" in WHATIF_DEPENDENCY_GRAPH
    assert WHATIF_DEPENDENCY_GRAPH["existing_monthly_debt"]["recomputes_model_features"] == ()
    assert set(INFERENCE_HELPER_COLUMNS) == {"ap_outdebt_sum_t0d", "cba_act_instl_sum_t0d", "static_pmtnum_254L"}
