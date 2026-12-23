"""Hyperparameter Optimization Engine for Challenger LightGBM.

Uses Scikit-Learn ParameterSampler and SciPy distributions to perform
targeted search over regularization, tree depth, and subsampling.
Optimizes ROC-AUC strictly on `train_stop` (241,856 cases) to prevent
any data leakage into the unseen `validation` split.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.stats import loguniform, uniform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler

from credit_risk.models.dataset import DatasetMatrices

DEFAULT_TUNING_OUTPUT_DIR = Path("reports/tuning")


def run_hyperparameter_tuning(
    dataset: DatasetMatrices,
    n_trials: int = 15,
    seed: int = 42,
    output_dir: Path | str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute hyperparameter search over LightGBM configurations on train_stop.

    Args:
        dataset: DatasetMatrices containing X_fit, y_fit, X_stop, y_stop.
        n_trials: Number of parameter combinations to sample (default: 15).
        seed: Random seed for reproducibility.
        output_dir: Directory to save tuning results JSON.

    Returns:
        tuple of (best_params_dict, all_trials_list)
    """
    out_dir = Path(output_dir) if output_dir else DEFAULT_TUNING_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    param_distributions = {
        "colsample_bytree": uniform(0.65, 0.30),  # 0.65 to 0.95
        "subsample": uniform(0.70, 0.25),          # 0.70 to 0.95
        "num_leaves": [31, 45, 63, 80],
        "min_child_samples": [100, 200, 300, 500],
        "reg_alpha": loguniform(1e-3, 10.0),       # L1 regularization
        "reg_lambda": loguniform(1e-3, 10.0),      # L2 regularization
        "learning_rate": [0.03, 0.04, 0.05],
    }

    sampler = list(
        ParameterSampler(param_distributions, n_iter=n_trials, random_state=seed)
    )

    trials_results: list[dict[str, Any]] = []
    best_auc: float = -1.0
    best_params: dict[str, Any] = {}

    print(f"\n=======================================================")
    print(f" Starting Hyperparameter Tuning ({n_trials} trials)")
    print(f" Objective: Maximize ROC-AUC on train_stop (241,856 rows)")
    print(f" Fitting on train_fit (828,906 rows) with early stopping")
    print(f"=======================================================")

    t_start = time.time()

    for trial_idx, raw_params in enumerate(sampler, start=1):
        t0 = time.time()

        # Convert numpy types to standard python types for LightGBM & JSON serialization
        trial_params = {
            "n_estimators": 400,
            "learning_rate": float(raw_params["learning_rate"]),
            "num_leaves": int(raw_params["num_leaves"]),
            "min_child_samples": int(raw_params["min_child_samples"]),
            "colsample_bytree": float(round(raw_params["colsample_bytree"], 4)),
            "subsample": float(round(raw_params["subsample"], 4)),
            "subsample_freq": 1,
            "reg_alpha": float(round(raw_params["reg_alpha"], 5)),
            "reg_lambda": float(round(raw_params["reg_lambda"], 5)),
            "random_state": 42,
            "n_jobs": 2,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            "class_weight": None,
        }

        clf = lgb.LGBMClassifier(**trial_params)
        callbacks = [
            lgb.early_stopping(stopping_rounds=30, verbose=False),
            lgb.log_evaluation(period=0),
        ]

        clf.fit(
            dataset.X_fit,
            dataset.y_fit,
            eval_set=[(dataset.X_stop, dataset.y_stop)],
            eval_names=["train_stop"],
            eval_metric="binary_logloss",
            callbacks=callbacks,
        )

        best_iter = clf.best_iteration_ or trial_params["n_estimators"]

        # Evaluate on train_stop
        y_stop_pred = clf.predict_proba(dataset.X_stop)[:, 1]
        stop_auc = float(roc_auc_score(dataset.y_stop, y_stop_pred))
        t1 = time.time()

        is_new_best = stop_auc > best_auc
        if is_new_best:
            best_auc = stop_auc
            best_params = dict(trial_params)
            best_params["best_iteration"] = best_iter

        trial_record = {
            "trial": trial_idx,
            "stop_auc": round(stop_auc, 6),
            "best_iteration": best_iter,
            "duration_seconds": round(t1 - t0, 2),
            "is_best": is_new_best,
            "params": trial_params,
        }
        trials_results.append(trial_record)

        star = " ★ NEW BEST" if is_new_best else ""
        print(
            f"Trial {trial_idx:2d}/{n_trials}: stop_auc={stop_auc:.6f}, "
            f"trees={best_iter:3d}, time={t1-t0:4.1f}s{star}"
        )

    t_total = time.time() - t_start

    print(f"\n=======================================================")
    print(f" Tuning Completed in {t_total:.1f}s!")
    print(f" Best stop_auc: {best_auc:.6f}")
    print(f" Best params: {json.dumps(best_params, indent=2)}")
    print(f"=======================================================\n")

    # Save summary JSON
    summary_payload = {
        "n_trials": n_trials,
        "total_duration_seconds": round(t_total, 2),
        "best_stop_auc": round(best_auc, 6),
        "best_params": best_params,
        "all_trials": trials_results,
    }
    summary_path = out_dir / "hyperparameter_tuning_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return best_params, trials_results
