"""Challenger LightGBM Training Engine.

Trains Challenger LightGBM on 44 Gold features with dual protocol support
(Protocol A: Clean 3-way Split; Protocol B: Sample-Parity Control N=1,070,762).
Logs parameters, domain metrics, artifacts to MLflow (SQLite), and exports
model artifacts to models/challenger_v2/.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Restrict threading to prevent thrashing
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.metrics import compute_credit_risk_metrics
from credit_risk.mlops.tracker import CreditRiskTracker, _get_current_git_commit
from credit_risk.models.dataset import DatasetMatrices, prepare_dataset_matrices

DEFAULT_ARTIFACT_DIR = Path("models/challenger_v2")

CHAMPION_ALIGNED_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 200,
    "random_state": 42,
    "n_jobs": 2,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "class_weight": None,
}


@dataclass
class TrainingResult:
    """Structured container for training outcomes."""

    protocol: str
    best_iteration: int
    validation_metrics: dict[str, float]
    model_path: Path
    predictions_path: Path
    run_id: str


def train_challenger(
    protocol: str = "clean_3way",
    dataset: DatasetMatrices | None = None,
    output_dir: Path | str | None = None,
    params: dict[str, Any] | None = None,
    fixed_n_estimators: int | None = None,
) -> TrainingResult:
    """Execute training for Challenger LightGBM model.

    Args:
        protocol: 'clean_3way' (Protocol A) or 'sample_parity' (Protocol B).
        dataset: Pre-assembled DatasetMatrices or None to load default Gold release.
        output_dir: Directory to save model artifacts.
        params: LightGBM hyperparameters or None to use default baseline.
        fixed_n_estimators: Number of trees for Protocol B (fixed iteration without stop set).

    Returns:
        TrainingResult with metrics, paths, and run ID.
    """
    if protocol not in ("clean_3way", "sample_parity"):
        raise ValueError(f"Invalid protocol '{protocol}'. Choose 'clean_3way' or 'sample_parity'.")

    out_dir = Path(output_dir) if output_dir else DEFAULT_ARTIFACT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset is None:
        dataset = prepare_dataset_matrices()

    cfg_params = dict(CHAMPION_ALIGNED_PARAMS)
    if params:
        cfg_params.update({k: v for k, v in params.items() if k not in ("best_iteration", "trial", "stop_auc", "is_best")})

    tracker = CreditRiskTracker()

    print(f"\n=======================================================")
    print(f" Starting Challenger Training: Protocol [{protocol.upper()}]")
    print(f"=======================================================")

    with tracker.start_run(
        run_name=f"challenger_{protocol}",
        gold_release_id=getattr(dataset, "release_id", "GREL_20261112_foundation_w4"),
        split_name="validation",
        tags={
            "model_family": "lightgbm",
            "model_tier": "challenger",
            "protocol": protocol,
            "n_features": str(len(dataset.feature_names)),
        },
    ) as run:
        run_id = run.info.run_id

        if protocol == "clean_3way":
            # Protocol A: Fit on train_fit (828k), early stopping on train_stop (241k)
            print(f"Fitting on train_fit ({len(dataset.X_fit)} rows)...")
            clf = lgb.LGBMClassifier(**cfg_params)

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
            best_iteration = clf.best_iteration_ or cfg_params["n_estimators"]
            print(f"Early stopping reached best iteration: {best_iteration}")

        else:
            # Protocol B: Fit on combined TRAIN (1,070,762 rows) with fixed iterations
            n_trees = fixed_n_estimators or 234
            print(f"Fitting on combined TRAIN ({len(dataset.X_train_combined)} rows) with fixed {n_trees} trees...")

            parity_params = dict(cfg_params)
            parity_params["n_estimators"] = n_trees

            clf = lgb.LGBMClassifier(**parity_params)
            clf.fit(dataset.X_train_combined, dataset.y_train_combined)
            best_iteration = n_trees

        # Generate predictions on VALIDATION (226,794 cases)
        print(f"Scoring VALIDATION split ({len(dataset.X_val)} rows)...")
        y_val_prob = clf.predict_proba(dataset.X_val)[:, 1]

        # Calculate domain metrics
        domain_metrics = compute_credit_risk_metrics(dataset.y_val, y_val_prob)
        pr_auc = float(average_precision_score(dataset.y_val, y_val_prob))
        domain_metrics["pr_auc"] = round(pr_auc, 6)
        domain_metrics["best_iteration"] = best_iteration
        domain_metrics["positive_rate"] = round(float(dataset.y_val.mean()), 6)

        # Log parameters & metrics to MLflow
        tracker.log_params(cfg_params)
        tracker.log_credit_metrics(dataset.y_val, y_val_prob, prefix="val_")
        tracker.log_metrics({
            "val_pr_auc": domain_metrics["pr_auc"],
            "best_iteration": float(best_iteration),
        })

        # Save artifacts locally
        model_txt_path = out_dir / f"model_{protocol}.txt"
        clf.booster_.save_model(str(model_txt_path))

        # Main canonical model.txt pointer (EXCLUSIVELY for clean_3way production model)
        if protocol == "clean_3way":
            main_model_txt = out_dir / "model.txt"
            clf.booster_.save_model(str(main_model_txt))

        joblib_path = out_dir / f"model_{protocol}.pkl"
        joblib.dump(clf, joblib_path)

        # Save feature list
        feature_list_path = out_dir / "feature_list.json"
        with open(feature_list_path, "w", encoding="utf-8") as f:
            json.dump(dataset.feature_names, f, indent=2)

        # Save training config
        training_config_path = out_dir / f"training_config_{protocol}.json"
        config_payload = {
            "protocol": protocol,
            "seed": cfg_params.get("random_state", 42),
            "lightgbm": cfg_params,
            "best_iteration": best_iteration,
            "early_stopping": "train_stop patience=30" if protocol == "clean_3way" else "fixed_iterations",
            "git_commit": _get_current_git_commit(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(training_config_path, "w", encoding="utf-8") as f:
            json.dump(config_payload, f, indent=2)

        # Save metrics
        metrics_path = out_dir / f"metrics_{protocol}.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(domain_metrics, f, indent=2)

        # Export predictions DataFrame
        preds_df = pd.DataFrame({
            "model": f"challenger_{protocol}",
            "case_id": dataset.case_ids_val.values,
            "date_decision": dataset.dates_val.values,
            "y_true": dataset.y_val,
            "y_score": y_val_prob,
            "y_pred": (y_val_prob >= 0.05).astype(int),
        })
        preds_parquet_path = out_dir / f"predictions_validation_{protocol}.parquet"
        preds_df.to_parquet(preds_parquet_path, index=False)

        # Log model into MLflow & Register in Model Registry (Fail-closed)
        target_alias = "Challenger" if protocol == "clean_3way" else "Challenger_Parity"
        tracker.log_model(
            model=clf,
            name="model",
        )
        mv = tracker.register_model_version(
            run_id=run_id,
            model_name="CreditRiskDefaultModel",
            alias=target_alias,
            description=f"Challenger LightGBM model ({protocol}) with {len(dataset.feature_names)} Gold features.",
            tags={"protocol": protocol, "features": f"{len(dataset.feature_names)}_gold"},
        )
        print(f"Successfully registered model version {mv.version} under alias '{target_alias}'.")

        print(f"\n--- Validation Metrics [{protocol.upper()}] ---")
        for k, v in domain_metrics.items():
            print(f"  {k}: {v}")
        print(f"---------------------------------------------")

    return TrainingResult(
        protocol=protocol,
        best_iteration=best_iteration,
        validation_metrics=domain_metrics,
        model_path=model_txt_path,
        predictions_path=preds_parquet_path,
        run_id=run_id,
    )


def run_dual_protocol_training(
    dataset: DatasetMatrices | None = None,
    output_dir: Path | str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, TrainingResult]:
    """Execute both Protocol A and Protocol B sequentially.

    Step 1: Protocol A (Clean 3-way) finds optimal best_iteration without validation leakage.
    Step 2: Protocol B (Sample Parity) uses best_iteration on 1,070,762 rows for exact Champion sample parity.
    """
    if dataset is None:
        dataset = prepare_dataset_matrices()

    # Step 1: Protocol A
    res_a = train_challenger(
        protocol="clean_3way",
        dataset=dataset,
        output_dir=output_dir,
        params=params,
    )

    # Step 2: Protocol B using best_iteration from Protocol A
    res_b = train_challenger(
        protocol="sample_parity",
        dataset=dataset,
        output_dir=output_dir,
        params=params,
        fixed_n_estimators=res_a.best_iteration,
    )

    return {"clean_3way": res_a, "sample_parity": res_b}
