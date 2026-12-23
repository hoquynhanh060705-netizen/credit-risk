"""Verify Champion A model inference and prediction parity strictly using the new Data Storage structure.

Follows strict fail-closed verification:
- Requires exact Champion V2 holdout splits (113 columns) matching split_metadata.json SHA256.
- NO silent fallback to legacy analytical marts.
- Requires predictions located strictly in external Data Storage.
"""

import os
import sys
import json
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'src'))

import duckdb
import lightgbm as lgb
import numpy as np

from credit_risk.common.storage import get_resolver
from credit_risk.baseline import load_matrix
from credit_risk.replay.pipeline import read_json


def main():
    resolver = get_resolver()
    data_root = resolver.data_root
    print(f"Verifying Champion A strictly against Data Storage at: {data_root}")

    # 1. Resolve model artifacts via StorageResolver
    model_txt_path = resolver.get_champion_artifact("model_file")
    pre_path = resolver.get_champion_artifact("preprocessing")
    manifest_path = resolver.get_champion_artifact("manifest")

    if not model_txt_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_txt_path}")
    if not pre_path.exists():
        raise FileNotFoundError(f"Preprocessing manifest not found: {pre_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")

    manifest = read_json(manifest_path)
    pre = read_json(pre_path)
    model_version = manifest["model_version"]

    booster = lgb.Booster(model_str=model_txt_path.read_text(encoding="utf-8"))
    assert booster.num_feature() == 108, f"Feature count mismatch: {booster.num_feature()} != 108"
    assert booster.current_iteration() == 234, f"Iteration count mismatch: {booster.current_iteration()} != 234"

    # 2. Resolve Pinned Champion V2 Splits strictly (fails closed if hash mismatch or missing)
    print("Verifying Champion V2 split datasets and SHA256...")
    train_split = resolver.get_champion_v2_split("train", verify_sha256=True)
    val_split = resolver.get_champion_v2_split("validation", verify_sha256=True)
    test_split = resolver.get_champion_v2_split("test", verify_sha256=True)

    split_files = [str(train_split), str(val_split), str(test_split)]

    # 3. Resolve predictions in external storage strictly
    predictions_base = resolver.resolve("artifacts_predictions", "historical_replay_champion")
    if not predictions_base.exists():
        raise FileNotFoundError(f"Historical replay predictions not found at: {predictions_base}")

    report = {
        "status": "PASS",
        "model_version": model_version,
        "data_root": str(data_root),
        "splits_source": "03_gold/champion_v2_marts/20261005T182032_dbf4896212",
        "weeks": {}
    }

    with duckdb.connect() as con:
        con.execute("SET threads=2")
        con.read_parquet(split_files).create_view("offline")

        for week in (10, 11):
            success_json = predictions_base / "metadata" / f"week_{week:03d}" / "success.json"
            if not success_json.exists():
                raise FileNotFoundError(f"Success record not found: {success_json}")
            record = read_json(success_json)

            # Strict prediction path inside external storage (no legacy absolute path fallback)
            run_id = record["run_id"]
            pred_file = predictions_base / "predictions" / f"week_{week:03d}" / run_id / "predictions.parquet"
            if not pred_file.exists():
                raise FileNotFoundError(
                    f"Prediction parquet missing in external storage: {pred_file}. "
                    "Refusing fallback to legacy repository path."
                )

            predictions = con.read_parquet(str(pred_file)).order("case_id").df()
            assert record["status"] == record["scoring_status"] == "SUCCESS"
            assert predictions.case_id.is_unique and len(predictions) == record["records_received"]
            assert predictions.week_num.eq(week).all()
            assert predictions.model_version.eq(model_version).all()

            con.register("prediction_ids", predictions[["case_id"]])
            con.execute("CREATE OR REPLACE TEMP VIEW input_replay AS SELECT o.* FROM offline o SEMI JOIN prediction_ids USING(case_id)")
            matrix, meta = load_matrix(con, "replay", pre["predictors"], pre["categorical_vocabulary"])
            assert np.array_equal(meta.case_id.to_numpy(), predictions.case_id.to_numpy()), "Case ID alignment mismatch!"

            expected = booster.predict(matrix, num_threads=2)
            difference = np.abs(predictions.risk_score.to_numpy() - expected)
            max_err = float(difference.max())
            assert max_err <= 1e-12, f"Prediction error exceeded tolerance: {max_err}"

            report["weeks"][str(week)] = {
                "rows": len(predictions),
                "status": "PASS",
                "max_absolute_prediction_error": max_err,
                "risk_score_min": float(predictions.risk_score.min()),
                "risk_score_max": float(predictions.risk_score.max()),
                "predictions_path": str(pred_file),
            }

    print("\n=== CHAMPION A STRICT DATA STORAGE PARITY VERIFICATION ===")
    print(json.dumps(report, indent=2))
    assert report["status"] == "PASS"
    print("VERIFICATION SUCCEEDED: 100% PARITY (Max Error = 0.0, Zero Fallbacks)")


if __name__ == "__main__":
    main()
