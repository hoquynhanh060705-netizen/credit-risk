"""Shared Mixed-Mode On-Demand Transformations (ODT) & What-If Dependency Graph (DEC-PIT-001).

Single Source of Truth shared across Training, Batch Inference, Offline What-If Evaluation,
and (future Phase 3.2) Online Serving — eliminating training-serving skew (Feature Store.pdf Ch. 7 & Ch. 11).

Architecture invariants:
- G12-clean: zero imports from `credit_risk.api`, `credit_risk.models`, or `credit_risk.experiments`.
- Strict 3-tier field separation:
    1. MODEL_INPUTS: exact ordered predictor columns passed to the booster.
    2. INFERENCE_HELPER_COLUMNS: precomputed MIT values needed by ODTs (dropped before predict() if not a model input).
    3. BUSINESS_DISPLAY_FIELDS: UI/guardrail/audit values (e.g. `existing_monthly_debt`, `displayed_total_dsr`)
       that are NEVER substituted into model features.
- Exact 0.0 parity between `compute_whatif_odts_batch` (vectorized NumPy/Pandas) and
  `compute_whatif_odts_single` (scalar low-latency Python).
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ODT_SPEC_VERSION: str = "ODT-V2.0"
INCOME_RATIO_MIN_VALID: float = 1000.0

# Locked TRAIN_FIT [p01, p99] common domain bounds for W-IN-DOMAIN (shared across all DEC-EXP-027 configs)
COMMON_DOMAIN_BOUNDS_V2: dict[str, float] = {
    "amt_p01": 6400.0,
    "amt_p99": 200000.0,
    "inc_p01": 14000.0,
    "inc_p99": 190000.0,
    "dsr_p99": 0.3141,
}

# Canonical ODT feature sets
ODT_CORE_4: tuple[str, ...] = (
    "implied_repay_multiple",
    "debt_service_ratio",
    "credit_to_income_ratio",
    "net_income_after_req_annuity",
)
ODT_EXTENDED_6: tuple[str, ...] = ODT_CORE_4 + (
    "ratio_internal_total_debt_to_income_t0d",
    "total_monthly_obligations_to_income_t0d",
)

# 3-Tier Serving Field Roles (Feature Store.pdf p. 180, p. 327-331)
SERVING_KEYS: tuple[str, ...] = ("case_id",)
PASSED_WHATIF_FEATURES: tuple[str, ...] = (
    "requested_credit_amount",
    "requested_annuity",
    "main_monthly_income",
    "static_pmtnum_254L",
)
INFERENCE_HELPER_COLUMNS: tuple[str, ...] = (
    "ap_outdebt_sum_t0d",
    "cba_act_instl_sum_t0d",
    "static_pmtnum_254L",
)
BUSINESS_DISPLAY_FIELDS: tuple[str, ...] = (
    "date_decision",
    "WEEK_NUM",
    "existing_monthly_debt",
    "displayed_total_dsr",
    "displayed_loan_dsr",
    "simulated_annuity",
)

# Complete What-If Dependency Graph across all 4 user controls + optional rate/other_debt
WHATIF_DEPENDENCY_GRAPH: dict[str, dict[str, Any]] = {
    "requested_credit_amount": {
        "role": "PASSED_FEATURE",
        "recomputes_model_features": (
            "requested_credit_amount",
            "requested_annuity",  # when amortized from (P, n, r) or proportional scaling
            "credit_to_income_ratio",
            "debt_service_ratio",  # via requested_annuity
            "net_income_after_req_annuity",  # via requested_annuity
            "implied_repay_multiple",  # invariant bit-exact under proportional scaling
            "ratio_internal_total_debt_to_income_t0d",
            "total_monthly_obligations_to_income_t0d",  # via requested_annuity
        ),
        "recomputes_display_fields": ("simulated_annuity", "displayed_loan_dsr", "displayed_total_dsr"),
        "monotone_guarantee": "PROPORTIONAL_SCALING_0_VIOLATION (sign +1)",
    },
    "main_monthly_income": {
        "role": "PASSED_FEATURE",
        "recomputes_model_features": (
            "main_monthly_income",
            "debt_service_ratio",
            "credit_to_income_ratio",
            "net_income_after_req_annuity",
            "ratio_internal_total_debt_to_income_t0d",
            "total_monthly_obligations_to_income_t0d",
        ),
        "recomputes_display_fields": ("displayed_loan_dsr", "displayed_total_dsr"),
        "monotone_guarantee": "INCOME_INCREASE_0_VIOLATION (sign -1; audited for income < 1000 NULL transitions)",
    },
    "requested_annuity": {
        "role": "PASSED_FEATURE_OR_ODT",
        "recomputes_model_features": (
            "requested_annuity",
            "debt_service_ratio",
            "net_income_after_req_annuity",
            "implied_repay_multiple",
            "total_monthly_obligations_to_income_t0d",
        ),
        "recomputes_display_fields": ("simulated_annuity", "displayed_loan_dsr", "displayed_total_dsr"),
        "monotone_guarantee": "DIRECT_ANNUITY_DECREASE_FIXED_TERM_RATE (sign +1; implied_repay_multiple has sign 0)",
    },
    "static_pmtnum_254L": {
        "role": "PASSED_FEATURE_TERM",
        "recomputes_model_features": (
            "static_pmtnum_254L",
            "requested_annuity",  # via amortization when annuity not explicitly fixed
            "implied_repay_multiple",
            "debt_service_ratio",
            "net_income_after_req_annuity",
            "total_monthly_obligations_to_income_t0d",
        ),
        "recomputes_display_fields": ("simulated_annuity", "displayed_loan_dsr", "displayed_total_dsr"),
        "monotone_guarantee": "NON_MONOTONE_BY_DESIGN (sign 0 on pmtnum & implied_repay_multiple due to COL vs REL product risk)",
    },
    "annual_interest_rate": {
        "role": "REQUEST_PARAMETER_ONLY",
        "recomputes_model_features": (
            "requested_annuity",
            "implied_repay_multiple",
            "debt_service_ratio",
            "net_income_after_req_annuity",
            "total_monthly_obligations_to_income_t0d",
        ),
        "recomputes_display_fields": ("simulated_annuity", "displayed_loan_dsr", "displayed_total_dsr"),
        "monotone_guarantee": "NON_MONOTONE_WHEN_RATE_VARIES (rate is not a direct model input in E27-D)",
    },
    "existing_monthly_debt": {
        "role": "BUSINESS_DISPLAY_ONLY",
        "recomputes_model_features": (),  # CRITICAL: NEVER substituted into total_monthly_obligations_to_income_t0d!
        "recomputes_display_fields": ("displayed_total_dsr",),
        "monotone_guarantee": "ZERO_MODEL_EFFECT (prevents training-serving skew vs Bureau A cba_act_instl_sum_t0d)",
    },
}


def gold_round4_scalar(x: float) -> float:
    """Half-away-from-zero rounding to 4 decimals matching DuckDB `ROUND(x, 4)`."""
    if not math.isfinite(x):
        return float("nan")
    scaled = abs(x) * 10_000.0
    whole = math.floor(scaled)
    return math.copysign(whole + (1.0 if (scaled - whole) >= 0.5 else 0.0), x) / 10_000.0


def gold_round4_array(arr: np.ndarray) -> np.ndarray:
    """Vectorized half-away-from-zero rounding to 4 decimals matching `gold_round4_scalar` bit-for-bit."""
    a = np.asarray(arr, dtype=np.float64)
    out = np.full_like(a, np.nan, dtype=np.float64)
    fin = np.isfinite(a)
    if fin.any():
        vals = a[fin]
        scaled = np.abs(vals) * 10_000.0
        whole = np.floor(scaled)
        out[fin] = np.copysign(whole + (scaled - whole >= 0.5), vals) / 10_000.0
    return out


def compute_amortized_annuity(principal: float, term_months: int, annual_interest_rate: float) -> float:
    """Standard monthly level-payment amortization formula matching `api/service.py`."""
    p = float(principal)
    n = int(term_months)
    if n <= 0:
        raise ValueError(f"term_months must be > 0, got {term_months}")
    if not math.isfinite(p) or p < 0.0:
        raise ValueError(f"principal must be finite and >= 0, got {principal}")
    r_month = float(annual_interest_rate) / 12.0
    if r_month > 0.0:
        factor = (1.0 + r_month) ** n
        return p * (r_month * factor) / (factor - 1.0)
    return p / float(n)


def _to_finite_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return f if math.isfinite(f) else float("nan")


def _to_f64_series(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    return np.where(np.isfinite(arr), arr, np.nan)


def _is_valid_income_scalar(inc: float, income_min_valid: float) -> bool:
    if not math.isfinite(inc):
        return False
    return (inc >= income_min_valid) if income_min_valid > 0.0 else (inc > 0.0)


def compute_whatif_odts_batch(
    df: pd.DataFrame,
    *,
    feature_subset: Sequence[str] | None = None,
    income_min_valid: float = INCOME_RATIO_MIN_VALID,
    proportional_scaling: bool = False,
    preserve_implied_repay_from: np.ndarray | None = None,
) -> pd.DataFrame:
    """Vectorized Mixed-Mode ODT evaluator returning exact `float32` columns for Training & Batch Inference."""
    targets = tuple(ODT_EXTENDED_6 if feature_subset is None else [f for f in ODT_EXTENDED_6 if f in set(feature_subset)])
    p = _to_f64_series(df, "requested_credit_amount")
    a = _to_f64_series(df, "requested_annuity")
    inc = _to_f64_series(df, "main_monthly_income")
    n = _to_f64_series(df, "static_pmtnum_254L")

    valid_inc = np.isfinite(inc) & ((inc >= income_min_valid) if income_min_valid > 0.0 else (inc > 0.0))
    safe_inc = np.where(valid_inc, inc, np.nan)

    out: dict[str, np.ndarray] = {}

    if "implied_repay_multiple" in targets:
        if proportional_scaling and preserve_implied_repay_from is not None:
            out["implied_repay_multiple"] = np.asarray(preserve_implied_repay_from, dtype=np.float32)
        else:
            valid_irm = np.isfinite(a) & np.isfinite(n) & (n > 0.0) & np.isfinite(p) & (p > 0.0)
            safe_p = np.where(valid_irm, p, np.nan)
            irm = np.where(valid_irm, (a * n) / safe_p, np.nan)
            out["implied_repay_multiple"] = irm.astype(np.float32)

    if "debt_service_ratio" in targets:
        valid_dsr = valid_inc & np.isfinite(a)
        dsr = np.where(valid_dsr, gold_round4_array(a / safe_inc), np.nan)
        out["debt_service_ratio"] = dsr.astype(np.float32)

    if "credit_to_income_ratio" in targets:
        valid_cti = valid_inc & np.isfinite(p)
        cti = np.where(valid_cti, gold_round4_array(p / safe_inc), np.nan)
        out["credit_to_income_ratio"] = cti.astype(np.float32)

    if "net_income_after_req_annuity" in targets:
        valid_net = valid_inc & np.isfinite(a)
        net_inc = np.where(valid_net, inc - a, np.nan)
        out["net_income_after_req_annuity"] = net_inc.astype(np.float32)

    if "ratio_internal_total_debt_to_income_t0d" in targets:
        ap_debt = _to_f64_series(df, "ap_outdebt_sum_t0d")
        nonneg_ap_debt = np.where(np.isfinite(ap_debt) & (ap_debt > 0.0), ap_debt, 0.0)
        valid_int = valid_inc & np.isfinite(p)
        rat_int = np.where(valid_int, (nonneg_ap_debt + p) / (12.0 * safe_inc), np.nan)
        out["ratio_internal_total_debt_to_income_t0d"] = rat_int.astype(np.float32)

    if "total_monthly_obligations_to_income_t0d" in targets:
        cba_instl = _to_f64_series(df, "cba_act_instl_sum_t0d")
        nonneg_cba_instl = np.where(np.isfinite(cba_instl) & (cba_instl > 0.0), cba_instl, 0.0)
        valid_tot = valid_inc & np.isfinite(a)
        rat_tot = np.where(valid_tot, (a + nonneg_cba_instl) / safe_inc, np.nan)
        out["total_monthly_obligations_to_income_t0d"] = rat_tot.astype(np.float32)

    return pd.DataFrame(out, index=df.index)


def compute_whatif_odts_single(
    precomputed_row: Mapping[str, Any],
    *,
    passed_features: Mapping[str, Any] | None = None,
    request_parameters: Mapping[str, Any] | None = None,
    model_feature_order: Sequence[str] | None = None,
    income_min_valid: float = INCOME_RATIO_MIN_VALID,
    proportional_scaling: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scalar Mixed-Mode ODT evaluator matching `compute_whatif_odts_batch` bit-for-bit (0.0 diff).

    Implements the 6-step Feature Store serving flow (Feature Store.pdf p. 329-330):
      1. Read precomputed MIT features & inference helpers.
      2. Merge passed_features (P, A, I, n) and optional amortization from request_parameters.
      3. Compute all 6 ODTs identically to batch mode.
      4. Compute Business Display Fields separately (existing_monthly_debt NEVER enters model inputs).
      5. Drop serving keys & inference helper columns not in `model_feature_order`.
      6. Return `(model_inputs_dict, display_fields_dict)`.
    """
    merged: dict[str, Any] = dict(precomputed_row)
    passed = dict(passed_features or {})
    req = dict(request_parameters or {})

    orig_irm = merged.get("implied_repay_multiple")

    for k in PASSED_WHATIF_FEATURES:
        if k in passed and passed[k] is not None:
            merged[k] = float(np.float32(float(passed[k])))

    p = _to_finite_float(merged.get("requested_credit_amount"))
    inc = _to_finite_float(merged.get("main_monthly_income"))
    n = _to_finite_float(merged.get("static_pmtnum_254L"))

    # Optional amortization if request provides (term_months, annual_interest_rate) and no explicit annuity override
    if "requested_annuity" not in passed and "annual_interest_rate" in req and "term_months" in req:
        n = float(int(req["term_months"]))
        merged["static_pmtnum_254L"] = float(np.float32(n))
        a = compute_amortized_annuity(p, int(req["term_months"]), float(req["annual_interest_rate"]))
        merged["requested_annuity"] = float(np.float32(a))
        a = float(np.float32(a))
    else:
        a = _to_finite_float(merged.get("requested_annuity"))

    # Use float32-quantized inputs matching batch frame storage
    p_f = float(np.float32(p)) if math.isfinite(p) else float("nan")
    a_f = float(np.float32(a)) if math.isfinite(a) else float("nan")
    inc_f = float(np.float32(inc)) if math.isfinite(inc) else float("nan")
    n_f = float(np.float32(n)) if math.isfinite(n) else float("nan")

    valid_inc = _is_valid_income_scalar(inc_f, income_min_valid)

    # 1. implied_repay_multiple
    if proportional_scaling and orig_irm is not None and math.isfinite(_to_finite_float(orig_irm)):
        irm_val = float(np.float32(float(orig_irm)))
    elif math.isfinite(a_f) and math.isfinite(n_f) and n_f > 0.0 and math.isfinite(p_f) and p_f > 0.0:
        irm_val = float(np.float32((float(a_f) * float(n_f)) / float(p_f)))
    else:
        irm_val = float("nan")

    # 2. debt_service_ratio
    dsr_val = float(np.float32(gold_round4_scalar(float(a_f) / float(inc_f)))) if (valid_inc and math.isfinite(a_f)) else float("nan")

    # 3. credit_to_income_ratio
    cti_val = float(np.float32(gold_round4_scalar(float(p_f) / float(inc_f)))) if (valid_inc and math.isfinite(p_f)) else float("nan")

    # 4. net_income_after_req_annuity
    net_val = float(np.float32(float(inc_f) - float(a_f))) if (valid_inc and math.isfinite(a_f)) else float("nan")

    # 5. ratio_internal_total_debt_to_income_t0d
    ap_debt = _to_finite_float(merged.get("ap_outdebt_sum_t0d"))
    nonneg_ap = float(np.float32(ap_debt)) if (math.isfinite(ap_debt) and ap_debt > 0.0) else 0.0
    int_debt_val = (
        float(np.float32((float(nonneg_ap) + float(p_f)) / (12.0 * float(inc_f))))
        if (valid_inc and math.isfinite(p_f))
        else float("nan")
    )

    # 6. total_monthly_obligations_to_income_t0d (strictly Bureau A precomputed, NEVER UI other_debt)
    cba_instl = _to_finite_float(merged.get("cba_act_instl_sum_t0d"))
    nonneg_cba = float(np.float32(cba_instl)) if (math.isfinite(cba_instl) and cba_instl > 0.0) else 0.0
    tot_obl_val = (
        float(np.float32((float(a_f) + float(nonneg_cba)) / float(inc_f)))
        if (valid_inc and math.isfinite(a_f))
        else float("nan")
    )

    odt_values = {
        "implied_repay_multiple": irm_val,
        "debt_service_ratio": dsr_val,
        "credit_to_income_ratio": cti_val,
        "net_income_after_req_annuity": net_val,
        "ratio_internal_total_debt_to_income_t0d": int_debt_val,
        "total_monthly_obligations_to_income_t0d": tot_obl_val,
    }
    merged.update(odt_values)

    # Business Display Fields (explicitly separated from model vector)
    other_debt = _to_finite_float(req.get("existing_monthly_debt", 0.0))
    other_debt = other_debt if (math.isfinite(other_debt) and other_debt >= 0.0) else 0.0
    disp_loan_dsr = round((float(a_f) / float(inc_f)) * 100.0, 2) if (math.isfinite(inc_f) and inc_f > 0.0 and math.isfinite(a_f)) else None
    disp_total_dsr = (
        round(((float(a_f) + other_debt) / float(inc_f)) * 100.0, 2)
        if (math.isfinite(inc_f) and inc_f > 0.0 and math.isfinite(a_f))
        else None
    )
    display_fields = {
        "date_decision": precomputed_row.get("date_decision"),
        "WEEK_NUM": precomputed_row.get("WEEK_NUM"),
        "existing_monthly_debt": other_debt,
        "simulated_annuity": round(float(a_f), 2) if math.isfinite(a_f) else None,
        "displayed_loan_dsr": disp_loan_dsr,
        "displayed_total_dsr": disp_total_dsr,
    }

    # Step 5: Drop serving keys, display fields, and inference helpers not belonging to model_feature_order
    if model_feature_order is not None:
        model_inputs = {col: merged.get(col, float("nan")) for col in model_feature_order}
    else:
        drop_set = set(SERVING_KEYS) | set(BUSINESS_DISPLAY_FIELDS)
        model_inputs = {k: v for k, v in merged.items() if k not in drop_set}
    return model_inputs, display_fields


def apply_whatif_scenario_batch(
    base_df: pd.DataFrame,
    *,
    amt_mult: float,
    inc_mult: float,
    feature_order: Sequence[str],
    helpers_df: pd.DataFrame | None = None,
    income_min_valid: float = INCOME_RATIO_MIN_VALID,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply proportional loan/income What-If perturbation using the single shared ODT engine."""
    work = base_df.copy()
    if helpers_df is not None:
        for hcol in INFERENCE_HELPER_COLUMNS:
            if hcol not in work.columns and hcol in helpers_df.columns:
                work[hcol] = helpers_df[hcol].to_numpy()

    orig_amt = _to_f64_series(work, "requested_credit_amount")
    orig_ann = _to_f64_series(work, "requested_annuity")
    orig_inc = _to_f64_series(work, "main_monthly_income")
    orig_irm = work["implied_repay_multiple"].to_numpy(dtype=np.float32) if "implied_repay_multiple" in work.columns else None

    work["requested_credit_amount"] = (orig_amt * float(amt_mult)).astype(np.float32)
    work["requested_annuity"] = (orig_ann * float(amt_mult)).astype(np.float32)
    work["main_monthly_income"] = (orig_inc * float(inc_mult)).astype(np.float32)

    active_odts = [c for c in ODT_EXTENDED_6 if c in feature_order]
    recomputed = compute_whatif_odts_batch(
        work,
        feature_subset=active_odts,
        income_min_valid=income_min_valid,
        proportional_scaling=True,
        preserve_implied_repay_from=orig_irm,
    )

    null_transitions: dict[str, dict[str, int]] = {}
    for col in active_odts:
        old_arr = _to_f64_series(base_df, col)
        new_arr = recomputed[col].to_numpy(dtype=np.float64, na_value=np.nan)
        old_na = np.isnan(old_arr)
        new_na = np.isnan(new_arr)
        null_transitions[col] = {
            "null_to_nonnull": int(np.sum(old_na & (~new_na))),
            "nonnull_to_null": int(np.sum((~old_na) & new_na)),
        }
        work[col] = recomputed[col]

    # Step 5: return strictly `feature_order` (drop any inference helper columns not in model signature)
    sim_out = work[list(feature_order)].copy()
    meta = {
        "amt_mult": float(amt_mult),
        "inc_mult": float(inc_mult),
        "income_min_valid": float(income_min_valid),
        "active_odts": active_odts,
        "null_transitions": null_transitions,
        "total_null_transitions": int(
            sum(v["null_to_nonnull"] + v["nonnull_to_null"] for v in null_transitions.values())
        ),
    }
    return sim_out, meta


def compute_common_domain_masks(
    orig_amt: np.ndarray,
    orig_ann: np.ndarray,
    orig_inc: np.ndarray,
    orig_dsr: np.ndarray,
    *,
    amt_mult: float,
    inc_mult: float,
    bounds: Mapping[str, float] = COMMON_DOMAIN_BOUNDS_V2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute common `W-FULL` and `W-IN-DOMAIN` boolean masks identically for every DEC-EXP-027 model."""
    w_full = (
        np.isfinite(orig_amt) & (orig_amt > 0.0)
        & np.isfinite(orig_ann) & (orig_ann > 0.0)
        & np.isfinite(orig_inc) & (orig_inc > 0.0)
    )
    new_amt = orig_amt * amt_mult
    new_ann = orig_ann * amt_mult
    new_inc = orig_inc * inc_mult
    safe_inc = np.where(new_inc > 0.0, new_inc, np.nan)
    new_dsr = np.where(new_inc > 0.0, gold_round4_array(new_ann / safe_inc), np.nan)

    w_in_domain = (
        w_full
        & (orig_amt >= bounds["amt_p01"]) & (orig_amt <= bounds["amt_p99"])
        & (new_amt >= bounds["amt_p01"]) & (new_amt <= bounds["amt_p99"])
        & (orig_inc >= bounds["inc_p01"]) & (orig_inc <= bounds["inc_p99"])
        & (new_inc >= bounds["inc_p01"]) & (new_inc <= bounds["inc_p99"])
        & np.isfinite(orig_dsr) & (orig_dsr <= bounds["dsr_p99"])
        & np.isfinite(new_dsr) & (new_dsr <= bounds["dsr_p99"])
    )
    return w_full, w_in_domain


def compute_odt_formula_hash() -> str:
    """Deterministic SHA-256 locking ODT version, thresholds, 6 ODT names, and What-If dependency graph."""
    payload = {
        "version": ODT_SPEC_VERSION,
        "income_min_valid": INCOME_RATIO_MIN_VALID,
        "odt_core_4": list(ODT_CORE_4),
        "odt_extended_6": list(ODT_EXTENDED_6),
        "serving_keys": list(SERVING_KEYS),
        "inference_helpers": list(INFERENCE_HELPER_COLUMNS),
        "display_fields": list(BUSINESS_DISPLAY_FIELDS),
        "dependency_graph": {
            k: {
                "role": v["role"],
                "recomputes_model_features": list(v["recomputes_model_features"]),
                "recomputes_display_fields": list(v["recomputes_display_fields"]),
            }
            for k, v in sorted(WHATIF_DEPENDENCY_GRAPH.items())
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
