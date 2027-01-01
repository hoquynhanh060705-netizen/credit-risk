"""DEC-EXP-027 Stage 4 Local Verifier: Independent Parity, 6-Hash Lock, TreeSHAP, What-If, AC-10 & USS Gate.

Verifies Kaggle outputs downloaded to Windows 16 GB local disk without refitting or TEST access:
  - AC-01: `test_rows == 0`, `0` `.pkl` files, 100% SHA-256 manifest verification.
  - AC-05: Verifies all 6 mandatory lineage hashes inside each `ModelBundle.preprocessing`.
  - AC-06: Cross-platform prediction parity (`max_abs_raw_diff <= 1e-12`, `max_abs_cal_diff <= 1e-12`).
  - AC-07: Independently verifies `0.000%` What-If violation & `0` adverse action flips on `W-FULL` & `W-IN-DOMAIN`.
  - AC-08: TreeSHAP additivity error `< 1e-11`, single-case latency `< 10 ms/case`, Peak USS `< 2.50 GB`.
  - AC-10: Verifies `p1_empl_tenure_t0d` `PSI(TRAIN_FIT -> VALIDATION)` against `0.25` threshold.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from credit_risk.features.on_demand import (  # noqa: E402
    apply_whatif_scenario_batch,
    compute_common_domain_masks,
    compute_odt_formula_hash,
)
from credit_risk.features.pit_policy import compute_pit_policy_v2_hash  # noqa: E402
from credit_risk.features.pit_v2_contract import (  # noqa: E402
    AC10_MONITORED_FEATURES,
    AC10_PSI_THRESHOLD,
    DATE_SENSITIVE_B0_COLUMNS,
    DEC_ID_EXP027,
    T0_SUFFIX,
    get_e27_model_specs,
)
from credit_risk.features.registry import get_feature_profile_v2  # noqa: E402
from credit_risk.mlops.bundle import load_model_bundle  # noqa: E402

AUTHORIZED_CONFIGS = ("E27-A", "E27-B0", "E27-B", "E27-C", "E27-D", "E27-D-RES")
PARITY_TOL = 1e-12
SHAP_ADDITIVITY_TOL = 1e-11
USS_SERVING_CAP_GB = 2.50
GB = 1024 ** 3


def _compute_psi_numeric_mnar(base: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    b_fin = base[np.isfinite(base)]
    c_fin = cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(b_fin, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b_cnt = np.append(np.histogram(b_fin, bins=edges)[0].astype(np.float64), float(np.sum(~np.isfinite(base))))
    c_cnt = np.append(np.histogram(c_fin, bins=edges)[0].astype(np.float64), float(np.sum(~np.isfinite(cur))))
    p = np.maximum(b_cnt / max(1.0, b_cnt.sum()), 1e-4)
    p = p / p.sum()
    q = np.maximum(c_cnt / max(1.0, c_cnt.sum()), 1e-4)
    q = q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_kaggle_outputs(
    kaggle_out_dir: Path,
    dataset_dir: Path,
    report_out_path: Path | None = None,
    *,
    seed: int = 42,
    shap_sample_n: int = 500,
) -> dict[str, Any]:
    t0 = time.monotonic()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss / GB
    peak_uss = proc.memory_full_info().uss / GB

    def _track() -> None:
        nonlocal peak_rss, peak_uss
        peak_rss = max(peak_rss, proc.memory_info().rss / GB)
        peak_uss = max(peak_uss, proc.memory_full_info().uss / GB)

    # AC-01: zero pickle & 100% SHA-256 verification
    pkl_files = [str(p) for p in kaggle_out_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".pkl", ".pickle")]
    if pkl_files:
        raise RuntimeError(f"Forbidden pickle files found: {pkl_files}")

    manifest = json.loads((kaggle_out_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        raise PermissionError(f"SAFE-01 violation: artifact_manifest test_rows={manifest.get('test_rows')}")
    for rel, meta in manifest["files"].items():
        fp = kaggle_out_dir / rel
        if not fp.is_file() or sha256_file(fp) != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on Kaggle output file: {rel}")

    ds_manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    ds_hashes = ds_manifest["hashes"]
    vocab = json.loads((dataset_dir / "categorical_vocabulary_exp027.json").read_text(encoding="utf-8"))
    x_val_u = pd.read_parquet(dataset_dir / "X_validation_exp027.parquet")
    y_val_df = pd.read_parquet(dataset_dir / "y_validation_exp027.parquet")
    if not np.array_equal(x_val_u["case_id"].to_numpy(dtype=np.int64), y_val_df["case_id"].to_numpy(dtype=np.int64)):
        raise ValueError("VALIDATION case_id alignment mismatch")
    _track()

    orig_amt = pd.to_numeric(x_val_u["requested_credit_amount"], errors="coerce").to_numpy(dtype=np.float64)
    orig_ann = pd.to_numeric(x_val_u["requested_annuity"], errors="coerce").to_numpy(dtype=np.float64)
    orig_inc = pd.to_numeric(x_val_u["main_monthly_income"], errors="coerce").to_numpy(dtype=np.float64)
    orig_dsr = pd.to_numeric(x_val_u["debt_service_ratio"], errors="coerce").to_numpy(dtype=np.float64)

    specs = get_e27_model_specs()
    t0_set = frozenset(DATE_SENSITIVE_B0_COLUMNS)
    expected_pit_hash = compute_pit_policy_v2_hash()
    expected_odt_hash = compute_odt_formula_hash()

    rng = np.random.default_rng(20270101)
    sample_idx = np.sort(rng.choice(len(x_val_u), size=min(shap_sample_n, len(x_val_u)), replace=False))

    model_checks: dict[str, Any] = {}
    all_passed = True

    for cfg_id in AUTHORIZED_CONFIGS:
        spec = specs[cfg_id]
        profile = get_feature_profile_v2(spec["profile_name"])
        features = tuple(spec["features"])
        use_t0 = bool(spec["use_t0_variant"])
        m_dir = kaggle_out_dir / "models" / cfg_id
        bundle = load_model_bundle(m_dir / "bundle")

        # AC-05 + R3: 6-hash lock + offset-distinguishing profile_signature_sha256 & date_offset_days verification
        pp = bundle.preprocessing
        hash_ok = (
            pp.get("profile_name") == profile.profile_name
            and pp.get("profile_columns_sha256") == profile.columns_sha256
            and pp.get("profile_signature_sha256") == profile.profile_signature_sha256
            and pp.get("date_offset_days") == int(spec["date_offset_days"])
            and pp.get("pit_policy_v2_hash") == expected_pit_hash
            and pp.get("odt_formula_hash") == expected_odt_hash
            and pp.get("feature_stats_sha256") == ds_hashes["feature_stats_sha256"]
            and pp.get("monotone_constraints_sha256") == profile.monotone_constraints_sha256
            and pp.get("vocab_sha256") == ds_hashes["vocab_sha256"]
            and pp.get("source_lock_sha256") == ds_hashes["source_lock_sha256"]
        )

        # Build canonical model frame
        data: dict[str, Any] = {}
        for col in features:
            src_col = f"{col}{T0_SUFFIX}" if (use_t0 and col in t0_set) else col
            s = x_val_u[src_col]
            if col in bundle.vocabulary:
                data[col] = s.astype(object).astype(pd.CategoricalDtype(categories=list(bundle.vocabulary[col]), ordered=False))
            else:
                data[col] = s
        x_val = pd.DataFrame(data, index=x_val_u.index)

        # AC-06: Cross-platform parity
        t_score = time.perf_counter()
        raw_loc = bundle.predict_raw(x_val)
        cal_loc = bundle.predict_pd(x_val)
        score_sec = time.perf_counter() - t_score
        _track()

        k_preds = pd.read_parquet(m_dir / f"predictions_validation_seed{seed}.parquet")
        max_raw_diff = float(np.max(np.abs(raw_loc - k_preds["raw_pd"].to_numpy(dtype=np.float64))))
        max_cal_diff = float(np.max(np.abs(cal_loc - k_preds["calibrated_pd"].to_numpy(dtype=np.float64))))
        parity_ok = max_raw_diff <= PARITY_TOL and max_cal_diff <= PARITY_TOL

        # AC-08: TreeSHAP additivity & latency
        x_sub = x_val.iloc[sample_idx].copy()
        for col, cats in bundle.vocabulary.items():
            x_sub[col] = x_sub[col].astype(object).astype(pd.CategoricalDtype(categories=cats))
        t_shap = time.perf_counter()
        contribs = bundle.booster.predict(x_sub, pred_contrib=True)
        shap_ms_per_case = ((time.perf_counter() - t_shap) * 1000.0) / max(1, len(x_sub))
        raw_logits = bundle.booster.predict(x_sub, raw_score=True)
        shap_add_err = float(np.max(np.abs(contribs.sum(axis=1) - raw_logits)))
        shap_ok = shap_add_err <= SHAP_ADDITIVITY_TOL and shap_ms_per_case < 10.0

        # AC-07: Independent What-If monotonicity verification (all 6 models have monotone constraints)
        worst_viol = 0.0
        total_adv = 0
        total_null_tr = 0
        base_act = np.where(cal_loc < 0.03, 0, np.where(cal_loc < 0.15, 1, 2))
        for sc_name, am, im in (
            ("loan_minus_10pct", 0.9, 1.0),
            ("loan_minus_30pct", 0.7, 1.0),
            ("income_plus_10pct", 1.0, 1.1),
            ("income_plus_50pct", 1.0, 1.5),
        ):
            sim_df, cf_meta = apply_whatif_scenario_batch(
                x_val, amt_mult=am, inc_mult=im, feature_order=features, income_min_valid=float(spec["income_min_valid"])
            )
            cf_cal = bundle.predict_pd(sim_df)
            cf_act = np.where(cf_cal < 0.03, 0, np.where(cf_cal < 0.15, 1, 2))
            w_full, w_in_dom = compute_common_domain_masks(orig_amt, orig_ann, orig_inc, orig_dsr, amt_mult=am, inc_mult=im)
            delta = cf_cal - cal_loc
            for mask in (w_full, w_in_dom):
                v_rate = float(np.sum(mask & (delta > 1e-12)) / max(1, int(np.sum(mask))))
                worst_viol = max(worst_viol, v_rate)
                total_adv += int(np.sum(mask & (cf_act > base_act)))
            total_null_tr += int(cf_meta["total_null_transitions"])
        mono_ok = (worst_viol == 0.0) and (total_adv == 0)

        passed_m = hash_ok and parity_ok and shap_ok and mono_ok
        all_passed = all_passed and passed_m
        model_checks[cfg_id] = {
            "passed": passed_m,
            "hash_lock_ok": hash_ok,
            "parity_ok": parity_ok,
            "max_abs_raw_diff": max_raw_diff,
            "max_abs_cal_diff": max_cal_diff,
            "batch_score_sec": round(score_sec, 3),
            "shap_ok": shap_ok,
            "shap_additivity_err": shap_add_err,
            "shap_ms_per_case": round(shap_ms_per_case, 4),
            "mono_ok": mono_ok,
            "worst_whatif_viol_rate": worst_viol,
            "total_adverse_flips": total_adv,
            "total_null_transitions": total_null_tr,
        }
        del x_val, x_sub
        gc.collect()
        _track()

    uss_ok = peak_uss < USS_SERVING_CAP_GB
    all_passed = all_passed and uss_ok

    ablation_metrics = json.loads((kaggle_out_dir / "ablation_metrics.json").read_text(encoding="utf-8"))
    # AC-10: Independently recompute PSI(TRAIN_FIT -> VALIDATION) locally on monitored features (1-col projection)
    x_fit_mon = pd.read_parquet(dataset_dir / "X_train_fit_exp027.parquet", columns=list(AC10_MONITORED_FEATURES))
    local_ac10_audit: dict[str, Any] = {}
    for mcol in AC10_MONITORED_FEATURES:
        psi_val = _compute_psi_numeric_mnar(
            pd.to_numeric(x_fit_mon[mcol], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(x_val_u[mcol], errors="coerce").to_numpy(dtype=np.float64),
        )
        local_ac10_audit[mcol] = {
            "psi_train_fit_to_val": round(psi_val, 6),
            "threshold": AC10_PSI_THRESHOLD,
            "status": "DRIFT_EXCEEDED_REQUIRES_DROP_BEFORE_SERVING" if psi_val > AC10_PSI_THRESHOLD else "PASS",
        }
    del x_fit_mon
    gc.collect()
    _track()

    # R1: AC-10 is a mandatory local drift gate wired into `all_passed` (D-ARCH-04)
    ac10_gate_ok = all(v["status"] == "PASS" for v in local_ac10_audit.values())
    all_passed = all_passed and ac10_gate_ok

    report = {
        "dec_id": DEC_ID_EXP027,
        "test_rows": 0,
        "all_passed": all_passed,
        "uss_gate_ok": uss_ok,
        "ac10_gate_ok": ac10_gate_ok,
        "peak_rss_gb": round(peak_rss, 3),
        "peak_uss_gb": round(peak_uss, 3),
        "runtime_sec": round(time.monotonic() - t0, 2),
        "ac10_monitored_features": list(AC10_MONITORED_FEATURES),
        "ac10_psi_threshold": AC10_PSI_THRESHOLD,
        "ac10_drift_audit_local": local_ac10_audit,
        "ac10_drift_audit_kaggle": ablation_metrics.get("ac10_drift_audit"),
        "models": model_checks,
    }
    if report_out_path is not None:
        report_out_path.parent.mkdir(parents=True, exist_ok=True)
        report_out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="DEC-EXP-027 Local Independent Kaggle Output Verifier")
    parser.add_argument("--kaggle-out-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "data" / "kaggle_packages" / "dec_exp_027_pit_v2")
    parser.add_argument("--report-out", type=Path, default=REPO_ROOT / "reports" / "experiments" / "dec027_pit_v2" / "local_verification_report.json")
    args = parser.parse_args()
    rep = verify_kaggle_outputs(args.kaggle_out_dir, args.dataset_dir, args.report_out)
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
