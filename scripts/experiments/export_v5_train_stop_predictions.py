"""Export V5 Clean predictions on TRAIN_STOP split to support E05 ensemble blending.

Loads model_clean_3way.txt, recovers categorical dtypes via categorical_vocabulary_v2.json,
predicts on X_stop, and saves predictions_train_stop_clean_3way.parquet.
Strictly verifies SHA-256 against DATA_LOCK.json (zero TEST access).
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from credit_risk.models.train_v5 import load_verified_v5_matrices

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
DATA_LOCK = REPO_ROOT / "DATA_LOCK.json"
V5_DIR = REPO_ROOT / "models" / "challenger_v5"
MODEL_PATH = V5_DIR / "model_clean_3way.txt"
VOCAB_PATH = V5_DIR / "categorical_vocabulary_v2.json"
OUT_PATH = V5_DIR / "predictions_train_stop_clean_3way.parquet"


def main() -> None:
    print(f"Loading verified matrices from {DATA_DIR} ...")
    matrices = load_verified_v5_matrices(DATA_DIR, DATA_LOCK)
    x_stop = matrices.X_stop
    y_stop = matrices.y_stop
    case_ids_stop = matrices.case_ids_stop
    dates_stop = matrices.dates_stop

    print(f"Restoring categorical columns from {VOCAB_PATH} ...")
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    for col, categories in vocab.items():
        if col in x_stop.columns:
            x_stop[col] = pd.Categorical(x_stop[col], categories=categories)

    print(f"Loading model booster from {MODEL_PATH} ...")
    model_str = MODEL_PATH.read_text(encoding="utf-8")
    booster = lgb.Booster(model_str=model_str)

    print(f"Scoring TRAIN_STOP ({len(x_stop):,} rows) ...")
    y_score = booster.predict(x_stop)

    df_out = pd.DataFrame({
        "model": "v5_clean_3way",
        "case_id": case_ids_stop.values if hasattr(case_ids_stop, "values") else case_ids_stop,
        "date_decision": dates_stop.values if hasattr(dates_stop, "values") else dates_stop,
        "y_true": y_stop.astype(int).values if hasattr(y_stop, "values") else y_stop.astype(int),
        "y_score": y_score.astype(np.float64),
        "y_pred": (y_score >= 0.5).astype(int),
    })

    df_out.to_parquet(OUT_PATH, index=False)
    print(f"Saved {len(df_out):,} predictions to {OUT_PATH}")
    print(f"File size: {OUT_PATH.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
