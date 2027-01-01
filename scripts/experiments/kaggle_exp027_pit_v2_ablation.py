"""DEC-EXP-027: Automated Kaggle CPU Runner for PIT Policy V2 Extended Feature Recovery Ablation.

Executes exactly the 6 authorized LightGBM configs (seed 42, locked DEC-EXP-023 protocol):
  - E27-A     (49 features, offset=0d,  6/6 mono): APP-Reconstructed-Strict
  - E27-B0    (68 features, offset=0d,  6/6 mono): APP-ProviderBacked-T0 (staleness control)
  - E27-B     (68 features, offset=+14d, 6/6 mono): APP-ProviderBacked-Clean
  - E27-C     (75 features, offset=+14d, 6/6 mono): APP-ProviderBacked + Pure-Active-D2 (< M0)
  - E27-D     (199 features = 193 MIT + 6 ODT, offset=+14d, 8/8 mono): APP-Extended-V2
  - E27-D-RES (253 features = 199 + 54 Research-Only, offset=+14d, 8/8 mono): RES-Extended-V2

Governance: `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `test_rows: 0`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

DEC_ID = "DEC-EXP-027"
EXPERIMENT_LABEL = "POST-LOCKBOX EXPLORATORY"
AUTHORIZED_CONFIGS = ("E27-A", "E27-B0", "E27-B", "E27-C", "E27-D", "E27-D-RES")
PROB_MIN, PROB_MAX, LOGIT_CLIP = 1e-6, 1.0 - 1e-6, 1e-7
GB = 1024 ** 3

# Exact locked DEC-EXP-023 / DEC-EXP-026 LightGBM hyperparameters (seed 42)
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.04,
    "num_leaves": 45,
    "min_child_samples": 200,
    "random_state": 42,
    "n_jobs": 2,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "class_weight": None,
    "colsample_bytree": 0.8825,
    "subsample": 0.7816,
    "subsample_freq": 1,
    "reg_alpha": 5.08904,
    "reg_lambda": 0.81113,
}
LGBM_PATIENCE = 30
WHATIF_SCENARIOS: tuple[tuple[str, float, float], ...] = (
    ("unchanged", 1.00, 1.00),
    ("loan_minus_10pct", 0.90, 1.00),
    ("loan_minus_30pct", 0.70, 1.00),
    ("income_plus_10pct", 1.00, 1.10),
    ("income_plus_50pct", 1.00, 1.50),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_repo_package(dataset_dir: Path, work_dir: Path) -> str:
    zip_path = dataset_dir / "credit_risk_src.zip"
    if zip_path.is_file():
        extract_dir = work_dir / "_repo_src"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        if str(extract_dir) not in sys.path:
            sys.path.insert(0, str(extract_dir))
        return f"zip:{zip_path.name}"
    local_src = Path(__file__).resolve().parents[2] / "src"
    if local_src.is_dir():
        if str(local_src) not in sys.path:
            sys.path.insert(0, str(local_src))
        return f"local:{local_src}"
    raise FileNotFoundError("Neither credit_risk_src.zip nor local src/ found.")


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(pc / (1.0 - pc))


def safe_sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def fit_platt_strict(raw_stop: np.ndarray, y_stop: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    z = safe_logit(raw_stop).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000).fit(z, y_stop)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if not (math.isfinite(a) and math.isfinite(b) and a > 0.0):
        raise ValueError(f"Platt calibration failed monotonic guard: A={a}, B={b} (requires finite A > 0)")
    cal_stop = np.clip(safe_sigmoid(a * z.ravel() + b), PROB_MIN, PROB_MAX)
    return {"method": "platt", "A": a, "B": b}, cal_stop


def apply_platt(cal: Mapping[str, Any], raw: np.ndarray) -> np.ndarray:
    return np.clip(safe_sigmoid(float(cal["A"]) * safe_logit(raw) + float(cal["B"])), PROB_MIN, PROB_MAX)


def compute_ece10(y: np.ndarray, p: np.ndarray) -> float:
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 11)))
    ece = 0.0
    for i in range(len(edges) - 1):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == len(edges) - 2 else p < edges[i + 1])
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def compute_ks(y: np.ndarray, p: np.ndarray) -> float:
    return float(stats.ks_2samp(p[y == 1], p[y == 0]).statistic)


def compute_psi_numeric_mnar(base: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def delong_paired(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict[str, float]:
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return {"auc_1": float("nan"), "auc_2": float("nan"), "auc_diff": 0.0, "z_score": 0.0, "p_value": 1.0}
    preds = np.vstack([s1, s2])
    tx = np.vstack([stats.rankdata(preds[i, pos], method="average") for i in range(2)])
    ty = np.vstack([stats.rankdata(preds[i, neg], method="average") for i in range(2)])
    tz = np.vstack([stats.rankdata(preds[i], method="average") for i in range(2)])
    aucs = (tz[:, pos].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)
    v01 = (tz[:, pos] - tx) / n
    v10 = 1.0 - (tz[:, neg] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = float(aucs[0] - aucs[1])
    var = max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 1e-18)
    z = diff / math.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"auc_1": round(float(aucs[0]), 6), "auc_2": round(float(aucs[1]), 6), "auc_diff": round(diff, 6), "z_score": round(z, 4), "p_value": p}


def holm_bonferroni(pvals: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        out[k] = {"p_raw": p, "p_adj": adj, "reject_alpha_0_05": bool(adj < alpha)}
    return out


def select_e27_model_frame(
    union_df: pd.DataFrame,
    spec: Mapping[str, Any],
    vocab: Mapping[str, Sequence[str]],
    *,
    t0_suffix: str,
    t0_cols_set: frozenset[str],
) -> pd.DataFrame:
    features: tuple[str, ...] = tuple(spec["features"])
    use_t0 = bool(spec["use_t0_variant"])
    data: dict[str, Any] = {}
    for col in features:
        src_col = f"{col}{t0_suffix}" if (use_t0 and col in t0_cols_set) else col
        s = union_df[src_col]
        if col in vocab:
            data[col] = s.astype(object).astype(pd.CategoricalDtype(categories=list(vocab[col]), ordered=False))
        else:
            data[col] = s
    return pd.DataFrame(data, index=union_df.index)


def main() -> int:
    parser = argparse.ArgumentParser(description="DEC-EXP-027 Kaggle CPU Ablation Runner")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--m5-ref-preds", type=Path, default=None, help="Optional frozen M5 VALIDATION parquet for DeLong E27-D vs M5")
    args = parser.parse_args()

    t_start = time.monotonic()
    dataset_dir = args.dataset_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_repo_package(dataset_dir, out_dir)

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
        MATCHED_COVERAGE_APPROVED_COUNT,
        PREREGISTERED_E27_DELONG_PAIRS,
        T0_SUFFIX,
        get_e27_model_specs,
        get_e27_monotone_constraints,
    )
    from credit_risk.features.registry import get_feature_profile_v2  # noqa: E402
    from credit_risk.mlops.bundle import save_model_bundle  # noqa: E402

    # 1. Verify dataset_manifest SHA-256 & test_rows == 0
    ds_manifest = json.loads((dataset_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if ds_manifest.get("test_rows") != 0:
        raise PermissionError(f"SAFE-01 violation: test_rows={ds_manifest.get('test_rows')}")
    for fname, meta in ds_manifest["files"].items():
        fp = dataset_dir / fname
        if not fp.is_file() or sha256_file(fp) != meta["sha256"]:
            raise ValueError(f"Dataset file integrity check failed: {fname}")

    vocab = json.loads((dataset_dir / "categorical_vocabulary_exp027.json").read_text(encoding="utf-8"))
    x_fit_u = pd.read_parquet(dataset_dir / "X_train_fit_exp027.parquet")
    y_fit_df = pd.read_parquet(dataset_dir / "y_train_fit_exp027.parquet")
    x_stop_u = pd.read_parquet(dataset_dir / "X_train_stop_exp027.parquet")
    y_stop_df = pd.read_parquet(dataset_dir / "y_train_stop_exp027.parquet")
    x_val_u = pd.read_parquet(dataset_dir / "X_validation_exp027.parquet")
    y_val_df = pd.read_parquet(dataset_dir / "y_validation_exp027.parquet")

    y_fit = y_fit_df["target"].to_numpy(dtype=np.int32)
    y_stop = y_stop_df["target"].to_numpy(dtype=np.int32)
    y_val = y_val_df["target"].to_numpy(dtype=np.int32)
    val_ids = y_val_df["case_id"].to_numpy(dtype=np.int64)
    stop_ids = y_stop_df["case_id"].to_numpy(dtype=np.int64)

    # AC-10 Drift Audit on monitored features (TRAIN_FIT -> VALIDATION)
    ac10_audit: dict[str, Any] = {}
    for mcol in AC10_MONITORED_FEATURES:
        psi_val = compute_psi_numeric_mnar(
            pd.to_numeric(x_fit_u[mcol], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(x_val_u[mcol], errors="coerce").to_numpy(dtype=np.float64),
        )
        exceeded = bool(psi_val > AC10_PSI_THRESHOLD)
        ac10_audit[mcol] = {
            "psi_train_fit_to_val": round(psi_val, 6),
            "threshold": AC10_PSI_THRESHOLD,
            "status": "DRIFT_EXCEEDED_REQUIRES_DROP_BEFORE_SERVING" if exceeded else "PASS",
        }

    orig_amt = pd.to_numeric(x_val_u["requested_credit_amount"], errors="coerce").to_numpy(dtype=np.float64)
    orig_ann = pd.to_numeric(x_val_u["requested_annuity"], errors="coerce").to_numpy(dtype=np.float64)
    orig_inc = pd.to_numeric(x_val_u["main_monthly_income"], errors="coerce").to_numpy(dtype=np.float64)
    orig_dsr = pd.to_numeric(x_val_u["debt_service_ratio"], errors="coerce").to_numpy(dtype=np.float64)

    specs = get_e27_model_specs()
    t0_set = frozenset(DATE_SENSITIVE_B0_COLUMNS)
    ds_hashes = ds_manifest["hashes"]
    pit_v2_hash = compute_pit_policy_v2_hash()
    odt_hash = compute_odt_formula_hash()

    models_metrics: dict[str, Any] = {}
    whatif_all: dict[str, Any] = {}
    val_preds_map: dict[str, np.ndarray] = {}

    for cfg_id in AUTHORIZED_CONFIGS:
        t_m = time.perf_counter()
        spec = specs[cfg_id]
        profile = get_feature_profile_v2(spec["profile_name"])
        features = tuple(spec["features"])
        sub_vocab = {c: vocab[c] for c in features if c in vocab}
        mono = get_e27_monotone_constraints(features)

        x_fit = select_e27_model_frame(x_fit_u, spec, sub_vocab, t0_suffix=T0_SUFFIX, t0_cols_set=t0_set)
        x_stop = select_e27_model_frame(x_stop_u, spec, sub_vocab, t0_suffix=T0_SUFFIX, t0_cols_set=t0_set)
        x_val = select_e27_model_frame(x_val_u, spec, sub_vocab, t0_suffix=T0_SUFFIX, t0_cols_set=t0_set)

        params = dict(LGBM_PARAMS)
        params["monotone_constraints"] = mono
        clf = lgb.LGBMClassifier(**params)
        clf.fit(
            x_fit,
            y_fit,
            eval_set=[(x_stop, y_stop)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(LGBM_PATIENCE, verbose=False)],
        )
        booster = clf.booster_
        raw_stop = booster.predict(x_stop).astype(np.float64)
        raw_val = booster.predict(x_val).astype(np.float64)
        cal_dict, cal_stop = fit_platt_strict(raw_stop, y_stop)
        cal_val = apply_platt(cal_dict, raw_val)
        val_preds_map[cfg_id] = cal_val

        # Save ModelBundle (0 .pkl) with tight 6-hash coupling in preprocessing.json
        m_dir = out_dir / "models" / cfg_id
        m_dir.mkdir(parents=True, exist_ok=True)
        preprocessing = {
            "profile_name": profile.profile_name,
            "profile_version": profile.version,
            "profile_columns_sha256": profile.columns_sha256,
            "profile_signature_sha256": profile.profile_signature_sha256,
            "pit_policy_v2_hash": pit_v2_hash,
            "odt_formula_hash": odt_hash,
            "feature_stats_sha256": ds_hashes["feature_stats_sha256"],
            "monotone_constraints_sha256": profile.monotone_constraints_sha256,
            "vocab_sha256": ds_hashes["vocab_sha256"],
            "source_lock_sha256": ds_hashes["source_lock_sha256"],
            "date_offset_days": int(spec["date_offset_days"]),
            "income_min_valid": float(spec["income_min_valid"]),
        }
        metadata = {
            "dec_id": DEC_ID,
            "config_id": cfg_id,
            "track": spec["track"],
            "experiment_label": EXPERIMENT_LABEL,
            "pit_certification": "NONE",
            "promotion": "NONE",
            "test_rows": 0,
            "best_iteration": int(clf.best_iteration_ or params["n_estimators"]),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_model_bundle(
            m_dir / "bundle",
            booster,
            feature_order=list(features),
            vocabulary=sub_vocab,
            preprocessing=preprocessing,
            calibrator=cal_dict,
            metadata=metadata,
        )
        pq.write_table(
            pa.Table.from_pydict({"case_id": stop_ids, "raw_pd": raw_stop, "calibrated_pd": cal_stop}),
            m_dir / "predictions_train_stop_seed42.parquet",
            compression="zstd",
        )
        pq.write_table(
            pa.Table.from_pydict({"case_id": val_ids, "raw_pd": raw_val, "calibrated_pd": cal_val}),
            m_dir / "predictions_validation_seed42.parquet",
            compression="zstd",
        )

        # What-If Evaluation using SINGLE shared ODT engine (W-FULL & W-IN-DOMAIN)
        base_act = np.where(cal_val < 0.03, 0, np.where(cal_val < 0.15, 1, 2))
        sc_results: dict[str, Any] = {}
        worst_viol = 0.0
        total_adv = 0
        for sc_name, am, im in WHATIF_SCENARIOS:
            sim_df, cf_meta = apply_whatif_scenario_batch(
                x_val, amt_mult=am, inc_mult=im, feature_order=features, income_min_valid=float(spec["income_min_valid"])
            )
            cf_cal = apply_platt(cal_dict, booster.predict(sim_df).astype(np.float64))
            cf_act = np.where(cf_cal < 0.03, 0, np.where(cf_cal < 0.15, 1, 2))
            w_full, w_in_dom = compute_common_domain_masks(orig_amt, orig_ann, orig_inc, orig_dsr, amt_mult=am, inc_mult=im)
            delta = cf_cal - cal_val
            dom_out: dict[str, Any] = {}
            for dname, mask in (("W_FULL", w_full), ("W_IN_DOMAIN", w_in_dom)):
                if sc_name == "unchanged":
                    v_mask = mask & (np.abs(delta) > 1e-12)
                    adv = int(np.sum(mask & (cf_act != base_act)))
                else:
                    v_mask = mask & (delta > 1e-12)
                    adv = int(np.sum(mask & (cf_act > base_act)))
                    worst_viol = max(worst_viol, float(np.sum(v_mask) / max(1, int(np.sum(mask)))))
                    total_adv += adv
                dom_out[dname] = {
                    "n": int(np.sum(mask)),
                    "violation_count": int(np.sum(v_mask)),
                    "violation_rate": round(float(np.sum(v_mask) / max(1, int(np.sum(mask)))), 8),
                    "max_violation": round(float(np.max(delta[v_mask])) if np.any(v_mask) else 0.0, 8),
                    "adverse_action_flips": adv,
                }
            sc_results[sc_name] = {**dom_out, "null_transitions": cf_meta["total_null_transitions"]}
        whatif_all[cfg_id] = sc_results

        # Decision & calibration metrics
        act = base_act
        k_app, bad_app = int(np.sum(act == 0)), int(y_val[act == 0].sum())
        k_rev, bad_rev = int(np.sum(act == 1)), int(y_val[act == 1].sum())
        k_dec, bad_dec = int(np.sum(act == 2)), int(y_val[act == 2].sum())
        order = np.argsort(cal_val, kind="mergesort")
        m_cnt = min(MATCHED_COVERAGE_APPROVED_COUNT, len(y_val))
        m_bad = int(y_val[order[:m_cnt]].sum())

        models_metrics[cfg_id] = {
            "profile_name": profile.profile_name,
            "track": spec["track"],
            "n_features": len(features),
            "date_offset_days": int(spec["date_offset_days"]),
            "best_iteration": metadata["best_iteration"],
            "platt": cal_dict,
            "val_roc_auc": round(float(roc_auc_score(y_val, cal_val)), 6),
            "val_ap_pr_auc": round(float(average_precision_score(y_val, cal_val)), 6),
            "val_ks": round(compute_ks(y_val, cal_val), 6),
            "val_ece10": round(compute_ece10(y_val, cal_val), 6),
            "val_brier": round(float(brier_score_loss(y_val, cal_val)), 6),
            "val_logloss": round(float(log_loss(y_val, cal_val)), 6),
            "score_psi_stop_to_val": round(compute_psi_numeric_mnar(cal_stop, cal_val), 6),
            "fixed_cutoff": {
                "approve_n": k_app, "approve_share": round(k_app / len(y_val), 6),
                "approve_bad_rate": round(bad_app / max(1, k_app), 6), "approve_wilson95": wilson_ci(bad_app, k_app),
                "review_n": k_rev, "review_bad_rate": round(bad_rev / max(1, k_rev), 6),
                "decline_n": k_dec, "decline_bad_rate": round(bad_dec / max(1, k_dec), 6),
            },
            "matched_coverage_134828": {
                "n": m_cnt, "bad_rate": round(m_bad / m_cnt, 6), "wilson95": wilson_ci(m_bad, m_cnt),
                "cutoff_pd": round(float(cal_val[order[m_cnt - 1]]), 6),
            },
            "whatif_summary": {
                "worst_violation_rate": round(worst_viol, 8),
                "total_adverse_action_flips": int(total_adv),
            },
            "runtime_sec": round(time.perf_counter() - t_m, 2),
        }
        print(
            f"[{cfg_id}] n={len(features)} | AUC={models_metrics[cfg_id]['val_roc_auc']:.6f} | "
            f"ECE={models_metrics[cfg_id]['val_ece10']:.6f} | MatchBR={models_metrics[cfg_id]['matched_coverage_134828']['bad_rate']:.6f} | "
            f"WhatIfViol={worst_viol:.6f} ({total_adv} flips) | {models_metrics[cfg_id]['runtime_sec']}s",
            flush=True,
        )
        del x_fit, x_stop, x_val, clf
        gc.collect()

    # Optional frozen M5 / M0 reference predictions for Paired DeLong
    if args.m5_ref_preds and args.m5_ref_preds.is_file():
        ref_m5 = pd.read_parquet(args.m5_ref_preds).sort_values("case_id", kind="stable")
        if np.array_equal(ref_m5["case_id"].to_numpy(dtype=np.int64), val_ids):
            val_preds_map["M5"] = ref_m5["calibrated_pd"].to_numpy(dtype=np.float64)
    m0_ref = dataset_dir / "ref_m0_predictions_validation.parquet"
    if m0_ref.is_file():
        ref_m0 = pd.read_parquet(m0_ref).sort_values("case_id", kind="stable")
        if np.array_equal(ref_m0["case_id"].to_numpy(dtype=np.int64), val_ids):
            val_preds_map["M0"] = ref_m0["calibrated_pd"].to_numpy(dtype=np.float64)

    delong_raw: dict[str, Any] = {}
    pvals: dict[str, float] = {}
    for pname, m1, m2 in PREREGISTERED_E27_DELONG_PAIRS:
        if m1 in val_preds_map and m2 in val_preds_map:
            res = delong_paired(y_val, val_preds_map[m1], val_preds_map[m2])
            delong_raw[pname] = res
            pvals[pname] = res["p_value"]
        else:
            # R2-A: preserve pre-registered m=6 FWER family by assigning conservative p=1.0 for missing reference
            delong_raw[pname] = {"status": "MISSING_REF_CONSERVATIVE_P1", "models": [m1, m2], "p_value": 1.0}
            pvals[pname] = 1.0
    if "M0" in val_preds_map:
        res_m0 = delong_paired(y_val, val_preds_map["E27-D"], val_preds_map["M0"])
        delong_raw["E27_D_vs_M0_ref"] = res_m0
    holm = holm_bonferroni(pvals, alpha=0.05) if pvals else {}

    ablation_report = {
        "dec_id": DEC_ID,
        "experiment_label": EXPERIMENT_LABEL,
        "pit_certification": "NONE",
        "promotion": "NONE",
        "test_rows": 0,
        "environment": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "total_runtime_sec": round(time.monotonic() - t_start, 2),
        },
        "models": models_metrics,
        "delong_paired": delong_raw,
        "holm_bonferroni": holm,
        "ac10_drift_audit": ac10_audit,
    }
    (out_dir / "ablation_metrics.json").write_text(json.dumps(ablation_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "whatif_wfull_windomain.json").write_text(json.dumps(whatif_all, indent=2) + "\n", encoding="utf-8")

    # Build artifact_manifest.json with SHA-256 of every file (0 .pkl allowed)
    files_meta: dict[str, dict[str, Any]] = {}
    for fp in sorted(out_dir.rglob("*")):
        if not fp.is_file() or fp.name == "artifact_manifest.json" or "_repo_src" in fp.parts:
            continue
        if fp.suffix.lower() in (".pkl", ".pickle"):
            raise RuntimeError(f"Forbidden pickle file generated: {fp}")
        rel = fp.relative_to(out_dir).as_posix()
        files_meta[rel] = {"sha256": sha256_file(fp), "bytes": fp.stat().st_size}
    manifest = {
        "schema_version": "DEC-EXP-027-outputs-v1",
        "dec_id": DEC_ID,
        "test_rows": 0,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files_meta,
    }
    (out_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PASS] DEC-EXP-027 Kaggle Runner completed in {time.monotonic() - t_start:.1f}s ({len(files_meta)} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
