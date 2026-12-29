"""P2.4: Batch Decision Support Adapter & Pure Non-TEST Monitoring.

Placed strictly outside `src/credit_risk/api/` (`MINOR-4`) so serving
(`WEB_PROTO_B_PLATT`, `DI-02`) stays untouched. Uses `booster.predict(..., pred_contrib=True)`
(`MINOR-2`), never writes `risk_band` to Prediction Store (`MINOR-3`), and NEVER calls
`monitoring/performance.{backtest,release,build_reference,evaluate}` or `monitoring/drift.monitor`
(`MAJOR-1`: prevents touching the 26 `test_week_*` TEST cohorts in the shared monitoring store).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from credit_risk.api.policy_guardrails import APPROVAL_PD_MAX, DECLINE_PD_MIN
from credit_risk.features.cache import SPLIT_TO_STEM
from credit_risk.features.registry import get_feature_profile
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    assert_no_test_perimeter,
    sql_quote,
    validate_allowed_splits,
)
from credit_risk.features.views import create_profile_feature_view
from credit_risk.mlops.bundle import ModelBundle
from credit_risk.mlops.metrics import compute_credit_risk_metrics
from credit_risk.models.batch_inference import verify_prediction_manifest
from credit_risk.models.calibration import compute_ece
from credit_risk.monitoring import drift_metrics

DEFAULT_DRIFT_CONFIG: dict[str, Any] = {
    "quantile_bins": 10,
    "psi_warning": 0.10,
    "psi_critical": 0.25,
    "epsilon": 1e-6,
    "exclude_missingness_above": 0.995,
    "sparse_missingness_only_at": 0.95,
    "near_constant_share": 0.99,
    "rare_category_min_share": 0.005,
    "minimum_observed": 50,
}


def classify_pd_simulation_tier(calibrated_pd: float) -> str:
    """Simulation-only risk band reusing `policy_guardrails.py` constants (`MINOR-3`)."""
    pd_val = float(calibrated_pd)
    if pd_val < APPROVAL_PD_MAX:
        return "SIMULATION_ONLY_LOW_RISK"
    if pd_val >= DECLINE_PD_MIN:
        return "SIMULATION_ONLY_HIGH_RISK"
    return "SIMULATION_ONLY_MEDIUM_RISK"


def _json_safe_scalar(val: Any) -> Any:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return fval if np.isfinite(fval) else None
    return str(val)


def _prepare_categorical_matrix(bundle: ModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    x = df[bundle.feature_order].copy()
    for col, categories in bundle.vocabulary.items():
        x[col] = x[col].astype(object).astype(pd.CategoricalDtype(categories=categories))
    return x


def build_batch_decision_support_cases(
    con: duckdb.DuckDBPyConnection,
    *,
    bundle: ModelBundle,
    pred_dir: Path,
    cohort_dir: Path,
    split_map_path: Path,
    split_name: str = "VALIDATION",
    profile_name: str = "comp_106",
    case_ids: Sequence[int] | None = None,
    sample_limit: int = 20,
    top_k: int = 5,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
) -> dict[str, Any]:
    """Generate simulation-only decision explanations using native LightGBM `pred_contrib=True`."""
    validate_allowed_splits([split_name])
    pred_dir = Path(pred_dir)
    manifest = verify_prediction_manifest(
        pred_dir,
        expected_bundle_sha256=bundle.manifest_sha256,
        required_splits=[split_name],
    )
    stem = SPLIT_TO_STEM[split_name]
    pred_pq = pred_dir / f"predictions_{stem}.parquet"

    if case_ids:
        id_list = ", ".join(str(int(cid)) for cid in case_ids)
        where_clause = f"WHERE case_id IN ({id_list})"
        limit_clause = ""
    else:
        where_clause = ""
        limit_clause = f"LIMIT {int(sample_limit)}"

    pred_df = con.execute(
        f"SELECT case_id, raw_pd, calibrated_pd FROM read_parquet({sql_quote(pred_pq)}) "
        f"{where_clause} ORDER BY case_id ASC {limit_clause}"
    ).df()
    if len(pred_df) == 0:
        raise ValueError(f"No scored rows found in {pred_pq} for requested filter")

    selected_ids = ", ".join(str(int(cid)) for cid in pred_df["case_id"].tolist())
    v_feat = create_profile_feature_view(
        con,
        profile_name=profile_name,
        cohort_dir=cohort_dir,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=require_split_map_sha256,
        allowed_splits=[split_name],
        view_name=f"_p2_4_ds_feat_{stem}",
        data_lock_path=data_lock_path,
        repo_root=repo_root,
    )
    feat_df = con.execute(f"SELECT * FROM {v_feat} WHERE case_id IN ({selected_ids}) ORDER BY case_id ASC").df()
    if list(feat_df["case_id"]) != list(pred_df["case_id"]):
        raise RuntimeError("Feature view case_id mismatch with Prediction Store selection")

    x_mat = _prepare_categorical_matrix(bundle, feat_df)
    contribs = bundle.booster.predict(x_mat, pred_contrib=True)
    feat_names = bundle.feature_order

    cases_out: list[dict[str, Any]] = []
    for i, row in pred_df.iterrows():
        shap_vals = contribs[i, :-1]
        base_log_odds = float(contribs[i, -1])
        top_idx = np.argsort(-np.abs(shap_vals))[:top_k]
        top_factors = [
            {
                "feature": feat_names[j],
                "value": _json_safe_scalar(feat_df.iloc[i][feat_names[j]]),
                "shap_log_odds": round(float(shap_vals[j]), 6),
                "direction": "RISK_INCREASING" if shap_vals[j] > 0 else "RISK_DECREASING",
            }
            for j in top_idx
        ]
        cases_out.append(
            {
                "case_id": int(row["case_id"]),
                "raw_pd": float(row["raw_pd"]),
                "calibrated_pd": float(row["calibrated_pd"]),
                "simulation_tier": classify_pd_simulation_tier(float(row["calibrated_pd"])),
                "base_log_odds": round(base_log_odds, 6),
                "top_factors": top_factors,
            }
        )

    return {
        "schema_version": "P2.4-decision-adapter-v1",
        "scope": "SIMULATION_ONLY",
        "automated_approval": False,
        "serving_bound": False,
        "tier_policy_source": "credit_risk.api.policy_guardrails",
        "thresholds": {"approval_pd_max": APPROVAL_PD_MAX, "decline_pd_min": DECLINE_PD_MIN},
        "shap_method": "lightgbm_pred_contrib_native",
        "test_rows": 0,
        "split_name": split_name,
        "cohort_release_id": manifest.get("cohort_release_id"),
        "bundle_manifest_sha256": bundle.manifest_sha256,
        "n_cases": len(cases_out),
        "cases": cases_out,
    }


def _safe_fit_drift_spec(values: np.ndarray, *, kind: str, source_group: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit `drift_metrics.fit` cleanly, handling degenerate numeric constants without crashing."""
    try:
        spec = drift_metrics.fit(values, kind, cfg)
    except ValueError:
        missing = pd.isna(values)
        rate = float(missing.mean()) if len(values) else 1.0
        spec = {
            "kind": kind,
            "missing_rate": rate,
            "observed_count": int((~missing).sum()),
            "strategy": "MISSINGNESS_ONLY",
            "reason": "Collapsed constant numeric domain fallback",
            "labels": ["observed", "missing"],
        }
        spec["counts"] = drift_metrics.counts(values, spec)
    spec["source"] = source_group
    if spec.get("strategy") == "NUMERIC":
        obs = np.asarray(values, dtype=float)
        obs = obs[~np.isnan(obs)]
        spec["median_observed"] = float(np.median(obs)) if len(obs) else None
    return spec


def _compute_data_quality_summary(ref_df: pd.DataFrame, cur_df: pd.DataFrame, feature_names: Sequence[str]) -> dict[str, Any]:
    nonfinite_cols: dict[str, int] = {}
    max_missing_delta = 0.0
    worst_missing_col = ""
    for col in feature_names:
        cur_vals = cur_df[col]
        if pd.api.types.is_numeric_dtype(cur_vals) and not pd.api.types.is_bool_dtype(cur_vals):
            arr = cur_vals.to_numpy(dtype=np.float64, na_value=np.nan)
            nf = int(np.isinf(arr).sum())
            if nf > 0:
                nonfinite_cols[col] = nf
        delta = abs(float(cur_vals.isna().mean()) - float(ref_df[col].isna().mean()))
        if delta > max_missing_delta:
            max_missing_delta = delta
            worst_missing_col = col
    return {
        "ref_rows": int(len(ref_df)),
        "cur_rows": int(len(cur_df)),
        "n_features": len(feature_names),
        "cur_nonfinite_columns": nonfinite_cols,
        "max_abs_missing_rate_delta": round(max_missing_delta, 6),
        "worst_missing_delta_feature": worst_missing_col,
    }


def _evaluate_split_performance(
    con: duckdb.DuckDBPyConnection,
    *,
    pred_parquet: Path,
    y_parquet: Path,
    split_name: str,
) -> dict[str, Any]:
    df = con.execute(
        f"""
        SELECT p.case_id, CAST(y.target AS INTEGER) AS y_true, p.raw_pd, p.calibrated_pd
        FROM read_parquet({sql_quote(pred_parquet)}) p
        JOIN read_parquet({sql_quote(y_parquet)}) y ON p.case_id = y.case_id
        ORDER BY p.case_id ASC
        """
    ).df()
    if len(df) == 0:
        raise RuntimeError(f"{split_name}: zero joined prediction/label rows")
    n_pred = int(pq.ParquetFile(pred_parquet).metadata.num_rows)
    if len(df) != n_pred:
        raise RuntimeError(f"{split_name}: label join mismatch ({len(df)} != {n_pred})")
    y_true = df["y_true"].to_numpy(dtype=np.int32)
    cal_pd = df["calibrated_pd"].to_numpy(dtype=np.float64)
    raw_pd = df["raw_pd"].to_numpy(dtype=np.float64)
    metrics_cal = compute_credit_risk_metrics(y_true, cal_pd)
    metrics_cal["ece10"] = compute_ece(y_true, cal_pd, n_bins=10)
    metrics_raw = compute_credit_risk_metrics(y_true, raw_pd)
    metrics_raw["ece10"] = compute_ece(y_true, raw_pd, n_bins=10)
    return {
        "rows": int(len(df)),
        "default_rate": round(float(np.mean(y_true)), 6),
        "raw": metrics_raw,
        "calibrated": metrics_cal,
    }


def run_pure_p2_monitoring(
    con: duckdb.DuckDBPyConnection,
    *,
    pred_dir: Path,
    cohort_dir: Path,
    split_map_path: Path,
    y_reference_parquet: Path,
    y_eval_parquet: Path,
    reference_split: str = "TRAIN_STOP",
    eval_split: str = "VALIDATION",
    profile_name: str = "comp_106",
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
    drift_config: dict[str, Any] | None = None,
    out_report_path: Path | None = None,
) -> dict[str, Any]:
    """Run non-TEST DQ, pure feature/score PSI, and pure performance/ECE monitoring for P2.4."""
    validate_allowed_splits([reference_split, eval_split])
    pred_dir = Path(pred_dir)
    manifest = verify_prediction_manifest(
        pred_dir,
        required_splits=[reference_split, eval_split],
    )
    cfg = dict(drift_config or DEFAULT_DRIFT_CONFIG)
    profile = get_feature_profile(profile_name)

    ref_stem = SPLIT_TO_STEM[reference_split]
    eval_stem = SPLIT_TO_STEM[eval_split]

    v_ref = create_profile_feature_view(
        con,
        profile_name=profile_name,
        cohort_dir=cohort_dir,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=require_split_map_sha256,
        allowed_splits=[reference_split],
        view_name=f"_p2_4_mon_{ref_stem}",
        data_lock_path=data_lock_path,
        repo_root=repo_root,
    )
    v_cur = create_profile_feature_view(
        con,
        profile_name=profile_name,
        cohort_dir=cohort_dir,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=require_split_map_sha256,
        allowed_splits=[eval_split],
        view_name=f"_p2_4_mon_{eval_stem}",
        data_lock_path=data_lock_path,
        repo_root=repo_root,
    )
    ref_df = con.execute(f"SELECT * FROM {v_ref} ORDER BY case_id ASC").df()
    cur_df = con.execute(f"SELECT * FROM {v_cur} ORDER BY case_id ASC").df()

    dq_summary = _compute_data_quality_summary(ref_df, cur_df, profile.column_names)

    # Pure feature PSI using drift_metrics
    feature_drift: list[dict[str, Any]] = []
    severity_counts = {"OK": 0, "WARNING": 0, "CRITICAL": 0, "NOT_MONITORED": 0}
    for col in profile.columns:
        kind = "categorical" if col.dtype == "category" else "numeric"
        ref_vals = ref_df[col.name].astype(object).to_numpy()
        cur_vals = cur_df[col.name].astype(object).to_numpy()
        spec = _safe_fit_drift_spec(ref_vals, kind=kind, source_group=col.group, cfg=cfg)
        f_res = drift_metrics.feature_result(col.name, spec, cur_vals, cfg)
        if f_res["status"] == "NOT_MONITORED":
            severity_counts["NOT_MONITORED"] += 1
        else:
            severity_counts[f_res["severity"]] += 1
        feature_drift.append(
            {
                "feature": f_res["feature"],
                "group": f_res["feature_group"],
                "strategy": f_res["strategy"],
                "status": f_res["status"],
                "psi": f_res["value"],
                "severity": f_res["severity"],
            }
        )

    # Pure score PSI on calibrated_pd
    ref_scores = pq.read_table(pred_dir / f"predictions_{ref_stem}.parquet", columns=["calibrated_pd"])["calibrated_pd"].to_numpy()
    cur_scores = pq.read_table(pred_dir / f"predictions_{eval_stem}.parquet", columns=["calibrated_pd"])["calibrated_pd"].to_numpy()
    score_spec = _safe_fit_drift_spec(ref_scores, kind="numeric", source_group="score", cfg=cfg)
    score_res = drift_metrics.feature_result("calibrated_pd", score_spec, cur_scores, cfg)

    perf_ref = _evaluate_split_performance(
        con,
        pred_parquet=pred_dir / f"predictions_{ref_stem}.parquet",
        y_parquet=y_reference_parquet,
        split_name=reference_split,
    )
    perf_cur = _evaluate_split_performance(
        con,
        pred_parquet=pred_dir / f"predictions_{eval_stem}.parquet",
        y_parquet=y_eval_parquet,
        split_name=eval_split,
    )

    monitored_vals = [f["psi"] for f in feature_drift if f["psi"] is not None]
    report = {
        "schema_version": "P2.4-monitoring-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_rows": 0,
        "scope": "NON_TEST_OFFLINE_BACKTEST",
        "allowed_splits": [reference_split, eval_split],
        "label_lag_policy": "CONTROLLED_HISTORICAL_RELEASE_NO_ASSUMED_DELAY",
        "pit_caveat": "comp_106 excludes UNRESOLVED18; static historical snapshot caveats remain per R-P0-02",
        "prediction_manifest_bundle_sha256": manifest.get("bundle_manifest_sha256"),
        "cohort_release_id": manifest.get("cohort_release_id"),
        "data_quality": dq_summary,
        "feature_drift_summary": {
            "severity_counts": severity_counts,
            "mean_psi": round(float(np.mean(monitored_vals)), 6) if monitored_vals else 0.0,
            "max_psi": round(float(np.max(monitored_vals)), 6) if monitored_vals else 0.0,
            "top_10_drift": sorted(
                [f for f in feature_drift if f["psi"] is not None],
                key=lambda x: x["psi"],
                reverse=True,
            )[:10],
        },
        "score_drift": {
            "status": score_res["status"],
            "psi": score_res["value"],
            "severity": score_res["severity"],
            "reference_stats": drift_metrics.statistics(ref_scores),
            "current_stats": drift_metrics.statistics(cur_scores),
        },
        "performance": {
            ref_stem: perf_ref,
            eval_stem: perf_cur,
        },
    }
    if out_report_path is not None:
        out_report_path = Path(out_report_path)
        assert_no_test_perimeter(out_report_path)
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        out_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
