"""Challenger V5 training on the verified, label-separated V5 model matrices (G1.5).

Differences from `train_challenger.py` (kept untouched for V4 reproducibility):
- inputs are SHA-256-verified matrices from `DATA_LOCK.json["gold_rev1"]` (fail-closed),
- all 9 categorical columns are re-typed from the frozen vocabulary (Parquet turns an empty category list such as
  `housing_type: []` into a null/object column),
- MLflow registration uses isolated candidate aliases and never touches `Challenger` / `Challenger_Parity`,
- the tracker can be injected (tests use an isolated SQLite DB).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "2"

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from credit_risk.mlops.metrics import compute_credit_risk_metrics
from credit_risk.models.dataset import CATEGORICAL_COLUMNS_W4, DatasetMatrices, get_feature_metadata

if TYPE_CHECKING:  # the tracker (and mlflow) is imported lazily inside the functions that need it
    from credit_risk.mlops.tracker import CreditRiskTracker

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG_PATH = REPO_ROOT / "models" / "challenger_v2" / "training_config_clean_3way.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models" / "challenger_v5"
MODEL_NAME = "CreditRiskDefaultModel"
ALIASES = {"clean_3way": "Challenger_V5_candidate", "sample_parity": "Challenger_V5_Parity_candidate"}
SPLITS = ("train_fit", "train_stop", "validation")
VOCAB_FILE = "categorical_vocabulary_v2.json"
MANIFEST_FILE = "matrix_manifest.json"


@dataclass
class V5TrainingResult:
    protocol: str
    best_iteration: int
    early_stopping_triggered: bool
    validation_metrics: dict[str, float]
    model_path: Path
    predictions_path: Path
    run_id: str


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_v5_matrices(matrix_dir: Path, data_lock_path: Path) -> DatasetMatrices:
    """Load the V5 matrices only if the lock, matrix manifest and every file SHA-256 agree (else ValueError)."""
    matrix_dir, data_lock_path = Path(matrix_dir), Path(data_lock_path)
    lock = json.loads(data_lock_path.read_text(encoding="utf-8")).get("gold_rev1")
    if not lock:
        raise ValueError(f"{data_lock_path} has no gold_rev1 key")
    manifest = json.loads((matrix_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest.get("gold_release_id") != lock["release_id"]:
        raise ValueError(f"matrix gold_release_id {manifest.get('gold_release_id')!r} != lock {lock['release_id']!r}")
    if manifest.get("gold_manifest_sha256") != lock["manifest_sha256"]:
        raise ValueError("matrix gold_manifest_sha256 does not match DATA_LOCK.json gold_rev1.manifest_sha256")

    expected = {name: meta["sha256"] for name, meta in manifest["files"].items()}
    expected[manifest["categorical_vocabulary_file"]] = manifest["categorical_vocabulary_file_sha256"]
    for split in SPLITS:
        for prefix in ("X", "y"):
            if f"{prefix}_{split}_v2.parquet" not in expected:
                raise ValueError(f"matrix manifest lacks {prefix}_{split}_v2.parquet")
    for name, sha in expected.items():
        path = matrix_dir / name
        if not path.is_file() or _sha256(path) != sha:
            raise ValueError(f"SHA-256 mismatch or missing file for '{name}' (matrix tampered?)")

    vocab: dict[str, list[str]] = json.loads((matrix_dir / manifest["categorical_vocabulary_file"]).read_text(encoding="utf-8"))
    meta = get_feature_metadata(wave=4)
    if sorted(vocab) != sorted(CATEGORICAL_COLUMNS_W4) or len(meta.all_feature_columns) != 134:
        raise ValueError("vocabulary must cover exactly the 9 Wave 4 categorical columns")

    loaded: dict[str, tuple[pd.DataFrame, np.ndarray, pd.Series, pd.Series]] = {}
    for split in SPLITS:
        x = pd.read_parquet(matrix_dir / f"X_{split}_v2.parquet")
        y = pd.read_parquet(matrix_dir / f"y_{split}_v2.parquet")
        if not np.array_equal(x["case_id"].to_numpy(), y["case_id"].to_numpy()):
            raise ValueError(f"{split}: case_id of X and y are not 1:1 in identical order")
        if len(x) != manifest["rows"][split]:
            raise ValueError(f"{split}: {len(x)} rows != manifest {manifest['rows'][split]}")
        case_ids = x["case_id"]
        x = x.drop(columns=["case_id"])
        if list(x.columns) != meta.all_feature_columns:
            raise ValueError(f"{split}: expected exactly the 134 Wave 4 predictors")
        for col in meta.categorical_columns:  # restores e.g. housing_type: [] (Parquet gives null/object)
            x[col] = x[col].astype(object).astype(pd.CategoricalDtype(categories=vocab[col], ordered=False))
        assert all(isinstance(x[c].dtype, pd.CategoricalDtype) for c in meta.categorical_columns)
        loaded[split] = (x, y["target"].to_numpy(dtype=np.int32), case_ids, y["date_decision"])

    (xf, yf, idf, df), (xs, ys, ids, ds), (xv, yv, idv, dv) = (loaded[s] for s in SPLITS)
    return DatasetMatrices(
        X_fit=xf, y_fit=yf, case_ids_fit=idf, dates_fit=df,
        X_stop=xs, y_stop=ys, case_ids_stop=ids, dates_stop=ds,
        X_val=xv, y_val=yv, case_ids_val=idv, dates_val=dv,
        X_train_combined=pd.concat([xf, xs], axis=0, ignore_index=True),
        y_train_combined=np.concatenate([yf, ys]),
        case_ids_train_combined=pd.concat([idf, ids], axis=0, ignore_index=True),
        category_vocabularies=vocab,
        feature_names=list(xf.columns),
        release_id=lock["release_id"],
    )


def _load_params(params: dict[str, Any] | None, base_config_path: Path) -> dict[str, Any]:
    cfg = dict(json.loads(Path(base_config_path).read_text(encoding="utf-8"))["lightgbm"])  # verbatim V4 budget
    if params:
        cfg.update({k: v for k, v in params.items() if k not in ("best_iteration", "trial", "stop_auc", "is_best")})
    return cfg


def _train_one(
    protocol: str,
    ds: DatasetMatrices,
    cfg: dict[str, Any],
    out_dir: Path,
    tracker: CreditRiskTracker,
    fixed_n_estimators: int | None,
) -> V5TrainingResult:
    from credit_risk.mlops.tracker import _get_current_git_commit

    with tracker.start_run(
        run_name=f"challenger_v5_{protocol}",
        gold_release_id=ds.release_id,
        split_name="validation",
        tags={"model_family": "lightgbm", "model_tier": "challenger_v5_candidate", "protocol": protocol,
              "n_features": str(len(ds.feature_names))},
    ) as run:
        if protocol == "clean_3way":
            clf = lgb.LGBMClassifier(**cfg)
            clf.fit(
                ds.X_fit, ds.y_fit,
                eval_set=[(ds.X_stop, ds.y_stop)], eval_names=["train_stop"], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False), lgb.log_evaluation(period=0)],
            )
            best_iteration = int(clf.best_iteration_ or cfg["n_estimators"])
        else:
            best_iteration = int(fixed_n_estimators or cfg["n_estimators"])
            clf = lgb.LGBMClassifier(**{**cfg, "n_estimators": best_iteration})
            clf.fit(ds.X_train_combined, ds.y_train_combined)
        triggered = (protocol == "clean_3way") and (best_iteration < cfg["n_estimators"])  # B never early-stops

        y_prob = clf.predict_proba(ds.X_val)[:, 1]
        metrics = compute_credit_risk_metrics(ds.y_val, y_prob)
        metrics["pr_auc"] = round(float(average_precision_score(ds.y_val, y_prob)), 6)
        metrics["best_iteration"] = best_iteration
        metrics["early_stopping_triggered"] = triggered
        metrics["positive_rate"] = round(float(ds.y_val.mean()), 6)

        tracker.log_params(cfg)
        tracker.log_credit_metrics(ds.y_val, y_prob, prefix="val_")
        tracker.log_metrics({"val_pr_auc": metrics["pr_auc"], "best_iteration": float(best_iteration)})

        out_dir.mkdir(parents=True, exist_ok=True)
        model_txt = out_dir / f"model_{protocol}.txt"
        # Write via Python (UTF-8 safe): LightGBM's native save_model fails on non-ASCII paths such as "ĐA2".
        model_str = clf.booster_.model_to_string()
        model_txt.write_text(model_str, encoding="utf-8")
        if protocol == "clean_3way":
            (out_dir / "model.txt").write_text(model_str, encoding="utf-8")
        joblib.dump(clf, out_dir / f"model_{protocol}.pkl")
        (out_dir / "feature_list.json").write_text(json.dumps(ds.feature_names, indent=2), encoding="utf-8")
        (out_dir / f"training_config_{protocol}.json").write_text(json.dumps({
            "protocol": protocol, "seed": cfg.get("random_state", 42), "lightgbm": cfg,
            "best_iteration": best_iteration, "early_stopping_triggered": triggered,
            "early_stopping": "train_stop patience=30" if protocol == "clean_3way" else "fixed_iterations",
            "gold_release_id": ds.release_id, "git_commit": _get_current_git_commit(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }, indent=2), encoding="utf-8")
        (out_dir / f"metrics_{protocol}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        preds_path = out_dir / f"predictions_validation_{protocol}.parquet"
        pd.DataFrame({
            "model": f"challenger_v5_{protocol}", "case_id": ds.case_ids_val.values,
            "date_decision": ds.dates_val.values, "y_true": ds.y_val, "y_score": y_prob,
            "y_pred": (y_prob >= 0.05).astype(int),
        }).to_parquet(preds_path, index=False)

        tracker.log_model(model=clf, name="model")
        alias = ALIASES[protocol]  # never 'Challenger' / 'Challenger_Parity'
        tracker.register_model_version(
            run_id=run.info.run_id, model_name=MODEL_NAME, alias=alias,
            description=f"Challenger V5 candidate ({protocol}), {len(ds.feature_names)} Gold rev1 features.",
            tags={"protocol": protocol, "features": f"{len(ds.feature_names)}_gold_rev1"},
        )
        return V5TrainingResult(protocol, best_iteration, triggered, metrics, model_txt, preds_path, run.info.run_id)


def train_challenger_v5(
    matrix_dir: Path,
    data_lock_path: Path,
    output_dir: Path | str | None = None,
    params: dict[str, Any] | None = None,
    tracker: CreditRiskTracker | None = None,
    base_config_path: Path | str = BASE_CONFIG_PATH,
) -> dict[str, V5TrainingResult]:
    """Protocol A (clean 3-way, early stop on train_stop) then Protocol B (combined TRAIN, fixed = best_iteration_A)."""
    ds = load_verified_v5_matrices(matrix_dir, data_lock_path)
    cfg = _load_params(params, Path(base_config_path))
    out_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    if tracker is None:
        from credit_risk.mlops.tracker import CreditRiskTracker

        tracker = CreditRiskTracker()
    res_a = _train_one("clean_3way", ds, cfg, out_dir, tracker, None)
    res_b = _train_one("sample_parity", ds, cfg, out_dir, tracker, res_a.best_iteration)
    return {"clean_3way": res_a, "sample_parity": res_b}
