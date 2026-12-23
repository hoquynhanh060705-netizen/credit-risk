"""Final Exploratory Model Suite on Gold PIT1 Completion (DEC-EXP-023).

Executes Method 2 over TRAIN_FIT / TRAIN_STOP / VALIDATION (TEST never read, MLflow untouched):
  - LightGBM + Platt: Clean38, Comp106 (primary), Comp124
  - Logistic Regression (MLE + Fisher/sandwich SE): Comp106
  - TabM-mini + PLE (seed 42): Comp106
  - HeterogeneousEnsemble (logit_stack on LightGBM_106 + TabM_106): Comp106

Supports `--smoke-test` (10,000 rows/split, fast check into `.tmp/pit1_comp_smoke`).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from credit_risk.evaluation import fundamentals_diagnostics as FD  # noqa: E402
from credit_risk.evaluation import parameter_uncertainty as PU  # noqa: E402
from credit_risk.gold import feature_contract as fc  # noqa: E402
from credit_risk.gold.contracts import SUBSPLIT_TO_STEM, validate_allowed_gold_splits  # noqa: E402
from credit_risk.gold.pit1_completion import read_matrix_features  # noqa: E402
from credit_risk.gold.storage import compute_file_sha256  # noqa: E402
from credit_risk.mlops.stability import compute_psi  # noqa: E402
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models.calibration import (  # noqa: E402
    ProbabilityCalibrator,
    compute_brier_score,
    compute_ece,
    compute_log_loss,
)
from credit_risk.models.ensemble import HeterogeneousEnsemble, holm_bonferroni_correction  # noqa: E402
from credit_risk.models.tabm import TabMModel, TabMPreprocessor, predict_proba_tabm, tabm_bce_loss  # noqa: E402
from credit_risk.models.v5_pit_remediation import weekly_gini  # noqa: E402

DEC_ID = "DEC-EXP-023"
LABEL = "POST-LOCKBOX EXPLORATORY"
DEFAULT_MATRIX_DIR = REPO_ROOT / "data" / "processed" / "gold_pit1_completion" / "matrix"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "pit1_completion_suite"
DEFAULT_REPORT_DIR = REPO_ROOT / "reports" / "experiments" / "pit1_completion_suite"
SMOKE_DIR = REPO_ROOT / ".tmp" / "pit1_comp_smoke"
SPLITS = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION")
GB = 1024 ** 3
USS_CAP_GB = 3.40
SMOKE_ROWS = 10_000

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


def uss_gb() -> float:
    return psutil.Process().memory_full_info().uss / GB


def check_ram(stage: str, cap_gb: float = USS_CAP_GB) -> float:
    cur = uss_gb()
    if cur >= cap_gb:
        raise MemoryError(f"RAM cap exceeded at {stage}: {cur:.3f} GB >= {cap_gb:.2f} GB")
    return cur


def define_feature_sets(manifest_columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Define Clean38 <= Comp106 <= Comp124 strictly from the verified 124 completion columns."""
    cols124 = tuple(manifest_columns)
    if len(cols124) != 124 or len(set(cols124)) != 124:
        raise ValueError(f"Expected 124 unique completion columns, got {len(cols124)}")
    cols106 = tuple(c for c in cols124 if c not in fc.UNRESOLVED18)
    if len(cols106) != 106:
        raise ValueError(f"Expected 106 columns after dropping UNRESOLVED18, got {len(cols106)}")

    by_name = {c.name: c for c in fc.CONTRACT}
    clean38_list: list[str] = []
    for name in cols106:
        c = by_name[name]
        if c.group == "d01_applprev" and (
            name in ("has_d01_applprev_records", "d01_applprev_record_count")
            or "_annuity_853A_" in name
            or "_credamount_590A_" in name
        ):
            clean38_list.append(name)
        elif name == fc.RECON:
            clean38_list.append(name)
        elif c.group in ("d03_profile", "d06_person"):
            clean38_list.append(name)
        elif c.group == "d07_static_app" and c.status is fc.PITStatus.AVAILABLE_BY_SEMANTICS:
            clean38_list.append(name)
    cols38 = tuple(clean38_list)
    if len(cols38) != 38:
        raise ValueError(f"Expected 38 Clean38 columns, got {len(cols38)}: {cols38}")
    return {"Clean38": cols38, "Comp106": cols106, "Comp124": cols124}


def verify_matrix_manifest(matrix_dir: Path) -> tuple[dict[str, Any], dict[str, list[str]]]:
    manifest = json.loads((matrix_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        raise ValueError(f"SAFE-01 violation: test_rows={manifest.get('test_rows')}")
    for fname, meta in manifest["files"].items():
        fpath = matrix_dir / fname
        if not fpath.is_file() or compute_file_sha256(fpath) != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch or missing file: {fname}")
    vocab = json.loads((matrix_dir / manifest["categorical_vocabulary_file"]).read_text(encoding="utf-8"))
    return manifest, vocab


def load_labels(matrix_dir: Path, subsplit: str, smoke: bool) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    (subsplit,) = validate_allowed_gold_splits([subsplit])
    stem = SUBSPLIT_TO_STEM[subsplit]
    path = matrix_dir / f"y_{stem}_pit1_completion.parquet"
    df = next(pq.ParquetFile(path).iter_batches(batch_size=SMOKE_ROWS)).to_pandas() if smoke else pd.read_parquet(path)
    return df["case_id"].to_numpy(dtype=np.int64), df["target"].to_numpy(dtype=np.int32), pd.to_datetime(df["date_decision"])


def load_features_df(
    matrix_dir: Path,
    subsplit: str,
    columns: tuple[str, ...],
    vocab: dict[str, list[str]],
    expected_ids: np.ndarray,
    smoke: bool,
) -> pd.DataFrame:
    if smoke:
        stem = SUBSPLIT_TO_STEM[subsplit]
        path = matrix_dir / f"X_{stem}_pit1_completion.parquet"
        df = next(pq.ParquetFile(path).iter_batches(batch_size=SMOKE_ROWS, columns=["case_id", *columns])).to_pandas()
    else:
        df = read_matrix_features(matrix_dir, subsplit, columns).to_pandas()
    if not np.array_equal(df["case_id"].to_numpy(dtype=np.int64), expected_ids):
        raise ValueError(f"{subsplit}: case_id alignment mismatch")
    df = df.drop(columns=["case_id"])
    for col, cats in vocab.items():
        if col in df.columns:
            df[col] = df[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
    return df


def save_preds(path: Path, case_ids: np.ndarray, y: np.ndarray, raw_pd: np.ndarray, cal_pd: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "case_id": case_ids,
        "y_true": y.astype(np.int32),
        "raw_pd": np.asarray(raw_pd, dtype=np.float64),
        "calibrated_pd": np.asarray(cal_pd, dtype=np.float64),
    }).to_parquet(path, index=False)


def run_lgbm_model(
    name: str,
    cols: tuple[str, ...],
    matrix_dir: Path,
    vocab: dict[str, list[str]],
    labels: dict[str, tuple[np.ndarray, np.ndarray, pd.Series]],
    out_dir: Path,
    smoke: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    x_fit = load_features_df(matrix_dir, "TRAIN_FIT", cols, vocab, labels["TRAIN_FIT"][0], smoke)
    x_stop = load_features_df(matrix_dir, "TRAIN_STOP", cols, vocab, labels["TRAIN_STOP"][0], smoke)
    y_fit, y_stop = labels["TRAIN_FIT"][1], labels["TRAIN_STOP"][1]

    params = dict(LGBM_PARAMS)
    if smoke:
        params["n_estimators"] = 30
    model = lgb.LGBMClassifier(**params)
    model.fit(
        x_fit, y_fit,
        eval_set=[(x_stop, y_stop)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(LGBM_PATIENCE, verbose=False)],
    )
    del x_fit
    gc.collect()

    raw_stop = model.predict_proba(x_stop)[:, 1]
    del x_stop
    gc.collect()

    x_val = load_features_df(matrix_dir, "VALIDATION", cols, vocab, labels["VALIDATION"][0], smoke)
    raw_val = model.predict_proba(x_val)[:, 1]
    del x_val
    gc.collect()

    cal = ProbabilityCalibrator("platt").fit(raw_stop, y_stop)
    cal_stop = cal.predict_proba(raw_stop)
    cal_val = cal.predict_proba(raw_val)

    mdir = out_dir / name
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "model.txt").write_text(model.booster_.model_to_string(), encoding="utf-8")
    (mdir / "feature_list.json").write_text(json.dumps(list(cols), indent=2), encoding="utf-8")
    (mdir / "calibrator.json").write_text(json.dumps(cal.params, indent=2), encoding="utf-8")
    save_preds(mdir / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], y_stop, raw_stop, cal_stop)
    save_preds(mdir / "predictions_validation.parquet", labels["VALIDATION"][0], labels["VALIDATION"][1], raw_val, cal_val)

    peak = check_ram(name)
    return {
        "name": name,
        "family": "LightGBM",
        "n_features": len(cols),
        "best_iteration": int(model.best_iteration_ or params["n_estimators"]),
        "seconds": round(time.monotonic() - t0, 2),
        "peak_uss_gb": round(peak, 3),
    }


def run_lr_model(
    cols: tuple[str, ...],
    matrix_dir: Path,
    vocab: dict[str, list[str]],
    labels: dict[str, tuple[np.ndarray, np.ndarray, pd.Series]],
    out_dir: Path,
    smoke: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    x_fit_df = load_features_df(matrix_dir, "TRAIN_FIT", cols, vocab, labels["TRAIN_FIT"][0], smoke)
    X_fit, spec = PU.fit_design(x_fit_df)
    del x_fit_df
    gc.collect()
    check_ram("lr_fit_design")

    mle = PU.logistic_mle(X_fit, labels["TRAIN_FIT"][1])
    del X_fit
    gc.collect()
    theta = mle["theta_scoring"]

    def _score_split(sp: str) -> np.ndarray:
        df = load_features_df(matrix_dir, sp, cols, vocab, labels[sp][0], smoke)
        X = PU.transform(df, spec)
        del df
        gc.collect()
        preds = np.concatenate([expit(X[i:i + PU.CHUNK].astype(np.float64) @ theta) for i in range(0, len(X), PU.CHUNK)])
        del X
        gc.collect()
        return preds

    raw_stop = _score_split("TRAIN_STOP")
    raw_val = _score_split("VALIDATION")
    y_stop = labels["TRAIN_STOP"][1]
    try:
        cal = ProbabilityCalibrator("platt").fit(raw_stop, y_stop)
        cal_stop = cal.predict_proba(raw_stop)
        cal_val = cal.predict_proba(raw_val)
        cal_params = cal.params
    except ValueError:
        if not smoke:
            raise
        cal_stop, cal_val = raw_stop, raw_val
        cal_params = {"method": "identity_smoke_fallback"}

    mdir = out_dir / "lr_106"
    mdir.mkdir(parents=True, exist_ok=True)
    design_meta = {
        "n_raw_features": len(cols),
        "n_design_cols": len(spec["columns"]),
        "dropped": spec["dropped"],
        "mle_status": mle["status"],
        "converged": bool(mle["converged"]),
        "iterations": int(mle["iterations"]),
        "grad_norm_per_row": float(mle.get("grad_norm_per_row", 0.0)),
        "condition_number": mle.get("condition_number"),
        "reasons": mle.get("reasons", []),
        "certificate": mle.get("certificate"),
    }
    (mdir / "lr_summary.json").write_text(json.dumps(design_meta, indent=2), encoding="utf-8")
    (mdir / "calibrator.json").write_text(json.dumps(cal_params, indent=2), encoding="utf-8")
    save_preds(mdir / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], y_stop, raw_stop, cal_stop)
    save_preds(mdir / "predictions_validation.parquet", labels["VALIDATION"][0], labels["VALIDATION"][1], raw_val, cal_val)

    peak = check_ram("lr_106")
    return {
        "name": "lr_106",
        "family": "LogisticRegression",
        "n_features": len(cols),
        "n_design_cols": len(spec["columns"]),
        "mle_status": mle["status"],
        "converged": bool(mle["converged"]),
        "seconds": round(time.monotonic() - t0, 2),
        "peak_uss_gb": round(peak, 3),
    }


def run_tabm_model(
    cols: tuple[str, ...],
    matrix_dir: Path,
    vocab: dict[str, list[str]],
    labels: dict[str, tuple[np.ndarray, np.ndarray, pd.Series]],
    out_dir: Path,
    smoke: bool,
    max_epochs: int = 12,
    patience: int = 3,
    batch_size: int = 2048,
) -> dict[str, Any]:
    t0 = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)

    sub_vocab = {c: v for c, v in vocab.items() if c in cols}
    x_fit_df = load_features_df(matrix_dir, "TRAIN_FIT", cols, sub_vocab, labels["TRAIN_FIT"][0], smoke)
    pre = TabMPreprocessor(sub_vocab).fit(x_fit_df)
    x_num_fit, x_aux_fit = pre.transform(x_fit_df)
    del x_fit_df
    gc.collect()

    x_stop_df = load_features_df(matrix_dir, "TRAIN_STOP", cols, sub_vocab, labels["TRAIN_STOP"][0], smoke)
    x_num_stop, x_aux_stop = pre.transform(x_stop_df)
    del x_stop_df
    gc.collect()

    y_fit = labels["TRAIN_FIT"][1].astype(np.float32)
    y_stop = labels["TRAIN_STOP"][1]
    model = TabMModel(
        pre.bin_edges, pre.n_aux, k=16, d_emb=4, d_hidden=256, n_blocks=3,
        dropout=0.0 if smoke else 0.15, numeric_embedding="ple",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    epochs = 2 if smoke else max_epochs
    best_auc, best_epoch, no_imp = -1.0, 0, 0
    best_state, best_stop_pd = None, None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(y_fit))
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            xb = torch.from_numpy(x_num_fit[idx])
            ab = torch.from_numpy(x_aux_fit[idx])
            yb = torch.from_numpy(y_fit[idx])
            opt.zero_grad(set_to_none=True)
            loss = tabm_bce_loss(model(xb, ab), yb)
            loss.backward()
            opt.step()
        s_stop = predict_proba_tabm(model, x_num_stop, x_aux_stop, batch_size=4096, device="cpu")
        auc = float(roc_auc_score(y_stop, s_stop))
        print(f"  [tabm_106] epoch {epoch}/{epochs} stop_auc={auc:.6f} uss={uss_gb():.2f}GB", flush=True)
        if auc > best_auc + 1e-6:
            best_auc, best_epoch, no_imp = auc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_stop_pd = s_stop
        else:
            no_imp += 1
            if no_imp >= patience:
                break
        check_ram(f"tabm_epoch_{epoch}")

    del x_num_fit, x_aux_fit, x_num_stop, x_aux_stop, y_fit
    gc.collect()

    model.load_state_dict(best_state)
    x_val_df = load_features_df(matrix_dir, "VALIDATION", cols, sub_vocab, labels["VALIDATION"][0], smoke)
    x_num_val, x_aux_val = pre.transform(x_val_df)
    del x_val_df
    gc.collect()
    raw_val = predict_proba_tabm(model, x_num_val, x_aux_val, batch_size=4096, device="cpu")
    del x_num_val, x_aux_val
    gc.collect()

    cal = ProbabilityCalibrator("platt").fit(best_stop_pd, y_stop)
    cal_stop = cal.predict_proba(best_stop_pd)
    cal_val = cal.predict_proba(raw_val)

    mdir = out_dir / "tabm_106"
    mdir.mkdir(parents=True, exist_ok=True)
    pre.save(mdir)
    torch.save(best_state, mdir / "tabm_seed42.pt")
    (mdir / "calibrator.json").write_text(json.dumps(cal.params, indent=2), encoding="utf-8")
    save_preds(mdir / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], y_stop, best_stop_pd, cal_stop)
    save_preds(mdir / "predictions_validation.parquet", labels["VALIDATION"][0], labels["VALIDATION"][1], raw_val, cal_val)

    peak = check_ram("tabm_106")
    return {
        "name": "tabm_106",
        "family": "TabM-mini-PLE",
        "n_features": len(cols),
        "best_epoch": best_epoch,
        "best_stop_auc": round(best_auc, 6),
        "seconds": round(time.monotonic() - t0, 2),
        "peak_uss_gb": round(peak, 3),
    }


def evaluate_suite(
    model_names: Sequence[str],
    labels: dict[str, tuple[np.ndarray, np.ndarray, pd.Series]],
    out_dir: Path,
    report_dir: Path,
    run_meta: dict[str, Any],
) -> dict[str, Any]:
    y_stop = labels["TRAIN_STOP"][1]
    y_val = labels["VALIDATION"][1]
    val_dates = labels["VALIDATION"][2]

    preds: dict[str, dict[str, pd.DataFrame]] = {}
    for name in model_names:
        preds[name] = {
            "stop": pd.read_parquet(out_dir / name / "predictions_train_stop.parquet"),
            "val": pd.read_parquet(out_dir / name / "predictions_validation.parquet"),
        }

    # Blend LGBM_106 + TabM_106 on TRAIN_STOP using HeterogeneousEnsemble("logit_stack")
    ens = HeterogeneousEnsemble("logit_stack").fit(
        preds["lgbm_106"]["stop"]["raw_pd"].to_numpy(),
        preds["tabm_106"]["stop"]["raw_pd"].to_numpy(),
        y_stop,
    )
    blend_stop = ens.predict_proba(preds["lgbm_106"]["stop"]["raw_pd"].to_numpy(), preds["tabm_106"]["stop"]["raw_pd"].to_numpy())
    blend_val = ens.predict_proba(preds["lgbm_106"]["val"]["raw_pd"].to_numpy(), preds["tabm_106"]["val"]["raw_pd"].to_numpy())
    bdir = out_dir / "blend_106"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "ensemble_params.json").write_text(json.dumps(ens.params, indent=2), encoding="utf-8")
    save_preds(bdir / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], y_stop, blend_stop, blend_stop)
    save_preds(bdir / "predictions_validation.parquet", labels["VALIDATION"][0], y_val, blend_val, blend_val)
    preds["blend_106"] = {
        "stop": pd.read_parquet(bdir / "predictions_train_stop.parquet"),
        "val": pd.read_parquet(bdir / "predictions_validation.parquet"),
    }

    all_names = [*model_names, "blend_106"]
    metrics_rows: list[dict[str, Any]] = []
    cal_details: dict[str, Any] = {}
    raw_val_map: dict[str, np.ndarray] = {}
    cal_val_map: dict[str, np.ndarray] = {}

    for name in all_names:
        raw_v = preds[name]["val"]["raw_pd"].to_numpy(dtype=np.float64)
        cal_v = preds[name]["val"]["calibrated_pd"].to_numpy(dtype=np.float64)
        cal_s = preds[name]["stop"]["calibrated_pd"].to_numpy(dtype=np.float64)
        raw_val_map[name] = raw_v
        cal_val_map[name] = cal_v

        slope_lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500).fit(
            FD.platt_logit(cal_v).reshape(-1, 1), y_val
        )
        slope_info = {"slope": float(slope_lr.coef_[0, 0]), "intercept": float(slope_lr.intercept_[0])}
        approve_mask = cal_v < 0.03
        bad_rate_approved = float(y_val[approve_mask].mean()) if approve_mask.any() else None
        approved_share = float(approve_mask.mean())
        psi_val = float(compute_psi(cal_s, cal_v)[0])

        metrics_rows.append({
            "model": name,
            "val_roc_auc": float(roc_auc_score(y_val, raw_v)),
            "val_pr_auc": float(average_precision_score(y_val, raw_v)),
            "val_log_loss": float(compute_log_loss(y_val, cal_v)),
            "val_brier": float(compute_brier_score(y_val, cal_v)),
            "val_ece10": float(compute_ece(y_val, cal_v, 10)),
            "val_mean_pd": float(cal_v.mean()),
            "val_default_rate": float(y_val.mean()),
            "cal_slope": float(slope_info["slope"]),
            "cal_intercept": float(slope_info["intercept"]),
            "psi_stop_to_val": float(psi_val),
            "approved_share_lt_3pct": approved_share,
            "bad_rate_approved_lt_3pct": bad_rate_approved,
            "stop_roc_auc": float(roc_auc_score(y_stop, preds[name]["stop"]["raw_pd"].to_numpy())),
        })
        cal_details[name] = {
            "tiers": FD.tier_table(y_val, cal_v),
            "deciles": FD.reliability_table(y_val, cal_v, 10),
        }

    # DeLong + Holm comparisons
    pairs = {
        "lgbm_106_vs_lgbm_38": ("lgbm_106", "lgbm_38"),
        "lgbm_124_vs_lgbm_106": ("lgbm_124", "lgbm_106"),
        "lgbm_106_vs_lr_106": ("lgbm_106", "lr_106"),
        "tabm_106_vs_lgbm_106": ("tabm_106", "lgbm_106"),
        "blend_106_vs_lgbm_106": ("blend_106", "lgbm_106"),
    }
    delong_raw = {k: benchmark.delong_paired_test(y_val, raw_val_map[a], raw_val_map[b]) for k, (a, b) in pairs.items()}
    holm = holm_bonferroni_correction({k: v["p_value"] for k, v in delong_raw.items()})
    delong_out = {
        k: {**delong_raw[k], "p_adj": holm[k]["p_adj"], "reject_h0": holm[k]["reject"]}
        for k in pairs
    }

    # Weekly Gini stability on VALIDATION
    weekly_block = weekly_gini(y_val, cal_val_map, val_dates)

    # Monthly cohort summary on VALIDATION for primary models
    months = val_dates.dt.strftime("%Y-%m").to_numpy()
    monthly_summary = []
    for m in sorted(np.unique(months)):
        mask = months == m
        row: dict[str, Any] = {"month": str(m), "n": int(mask.sum()), "default_rate": float(y_val[mask].mean())}
        for name in ("lr_106", "lgbm_106", "tabm_106", "blend_106"):
            row[f"{name}_auc"] = float(roc_auc_score(y_val[mask], raw_val_map[name][mask]))
            row[f"{name}_mean_pd"] = float(cal_val_map[name][mask].mean())
        monthly_summary.append(row)

    summary = {
        "dec_id": DEC_ID,
        "label": LABEL,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_meta": run_meta,
        "blend_params": ens.params,
        "metrics": metrics_rows,
        "delong_holm": delong_out,
        "weekly_stability": weekly_block,
        "monthly_validation": monthly_summary,
        "calibration_details": cal_details,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# Gold PIT1 Completion — Final Exploratory Suite ({DEC_ID})",
        "",
        f"**Label:** `{LABEL}` | `test_rows = 0` | `pit_certification = NONE`",
        "",
        "## 1. VALIDATION Metrics (N = {:,}, Default Rate = {:.4%})".format(len(y_val), float(y_val.mean())),
        "",
        "| Model | ROC-AUC | PR-AUC | LogLoss | Brier | ECE10 | Cal Slope | Cal Int | PSI | BadRate(<3%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics_rows:
        br = f"{r['bad_rate_approved_lt_3pct']:.4%}" if r["bad_rate_approved_lt_3pct"] is not None else "—"
        lines.append(
            f"| `{r['model']}` | {r['val_roc_auc']:.6f} | {r['val_pr_auc']:.6f} | {r['val_log_loss']:.6f} | "
            f"{r['val_brier']:.6f} | {r['val_ece10']:.6f} | {r['cal_slope']:.4f} | {r['cal_intercept']:+.4f} | "
            f"{r['psi_stop_to_val']:.4f} | {br} |"
        )
    lines += [
        "",
        "## 2. Paired DeLong + Holm-Bonferroni (VALIDATION, Raw Scores)",
        "",
        "| Comparison | ΔAUC | z | p_raw | p_holm | Significant (0.05) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k, v in delong_out.items():
        lines.append(f"| `{k}` | {v['auc_diff']:+.6f} | {v['z_score']:+.2f} | {v['p_value']:.3e} | {v['p_adj']:.3e} | {v['reject_h0']} |")
    (report_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--matrix-dir", type=Path, default=DEFAULT_MATRIX_DIR)
    p.add_argument("--tabm-epochs", type=int, default=12)
    args = p.parse_args()

    out_dir = SMOKE_DIR / "models" if args.smoke_test else DEFAULT_OUT_DIR
    report_dir = SMOKE_DIR / "report" if args.smoke_test else DEFAULT_REPORT_DIR

    manifest, vocab = verify_matrix_manifest(args.matrix_dir)
    feature_sets = define_feature_sets(manifest["columns"])
    labels = {sp: load_labels(args.matrix_dir, sp, args.smoke_test) for sp in SPLITS}

    runs: list[dict[str, Any]] = []
    for name, fset in (("lgbm_38", "Clean38"), ("lgbm_106", "Comp106"), ("lgbm_124", "Comp124")):
        print(f"[RUN] {name} ({len(feature_sets[fset])} cols)...", flush=True)
        runs.append(run_lgbm_model(name, feature_sets[fset], args.matrix_dir, vocab, labels, out_dir, args.smoke_test))
    print("[RUN] lr_106 (106 cols)...", flush=True)
    runs.append(run_lr_model(feature_sets["Comp106"], args.matrix_dir, vocab, labels, out_dir, args.smoke_test))
    print("[RUN] tabm_106 (106 cols)...", flush=True)
    runs.append(run_tabm_model(feature_sets["Comp106"], args.matrix_dir, vocab, labels, out_dir, args.smoke_test, max_epochs=args.tabm_epochs))

    summary = evaluate_suite(
        ["lgbm_38", "lgbm_106", "lgbm_124", "lr_106", "tabm_106"],
        labels, out_dir, report_dir,
        {"smoke": args.smoke_test, "runs": runs, "feature_counts": {k: len(v) for k, v in feature_sets.items()}},
    )
    print(f"[DONE] Report written to {report_dir / 'report.md'}", flush=True)
    for r in summary["metrics"]:
        print(f"  {r['model']:10s} | VAL AUC={r['val_roc_auc']:.6f} | LogLoss={r['val_log_loss']:.6f} | ECE={r['val_ece10']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
