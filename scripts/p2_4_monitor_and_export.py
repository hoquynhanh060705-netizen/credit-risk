"""P2.4 Runner: Export simulation-only decision explanations & pure non-TEST monitoring report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import duckdb

from credit_risk.features.sources import PINNED_AUTHORIZED_COHORT_COUNTS, PINNED_SPLIT_MAP_SHA256
from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker
from credit_risk.models.batch_decision_adapter import (
    build_batch_decision_support_cases,
    run_pure_p2_monitoring,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "credit-risk-data"
RELEASE = "SREL_20261110_train_v2"
SPLIT_MAP = DATA / "02_silver/home_credit_2024/releases" / RELEASE / "diagnostics/pinned_case_split_map.parquet"
DATA_LOCK = ROOT / "DATA_LOCK.json"
COHORT_DIR = DATA / "02_features/cohort_tabular/FREL_20261229_p1_3"
CACHE_DIR = DATA / "03_training_datasets/comp_106_5753c8474b17"
DEFAULT_P2_MLFLOW_DIR = ROOT / "05_artifacts/mlflow_p2"
DEFAULT_PRED_DIR = DATA / "04_predictions/PRED_20261229_lgbm106_comp106"
OUT_DS_REPORT = ROOT / "reports/benchmarks/phase2/p2_4_decision_adapter_sample.json"
OUT_MON_REPORT = ROOT / "reports/benchmarks/phase2/p2_4_monitoring.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow-dir", type=Path, default=DEFAULT_P2_MLFLOW_DIR)
    parser.add_argument("--pred-dir", type=Path, default=DEFAULT_PRED_DIR)
    args = parser.parse_args()

    cfg = MLflowConfig(
        repo_root=ROOT,
        sqlite_db_path=args.mlflow_dir / "mlflow.db",
        artifact_root=args.mlflow_dir / "artifacts",
        default_experiment_name="credit_risk_fti_p2",
    )
    tracker = CreditRiskTracker(cfg)
    bundle = tracker.load_registered_bundle("CreditRiskPIT1Comp106", alias="Candidate")

    spill_dir = ROOT / ".tmp/_p2_4_spill"
    if spill_dir.exists():
        shutil.rmtree(spill_dir, ignore_errors=True)
    spill_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(
        config={
            "memory_limit": "1500MB",
            "threads": 2,
            "temp_directory": str(spill_dir),
            "max_temp_directory_size": "20GB",
        }
    )
    try:
        ds_sample = build_batch_decision_support_cases(
            con,
            bundle=bundle,
            pred_dir=args.pred_dir,
            cohort_dir=COHORT_DIR,
            split_map_path=SPLIT_MAP,
            split_name="VALIDATION",
            profile_name="comp_106",
            sample_limit=20,
            top_k=5,
            data_lock_path=DATA_LOCK,
            repo_root=ROOT,
            expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
        )
        mon_report = run_pure_p2_monitoring(
            con,
            pred_dir=args.pred_dir,
            cohort_dir=COHORT_DIR,
            split_map_path=SPLIT_MAP,
            y_reference_parquet=CACHE_DIR / "y_train_stop.parquet",
            y_eval_parquet=CACHE_DIR / "y_validation.parquet",
            reference_split="TRAIN_STOP",
            eval_split="VALIDATION",
            profile_name="comp_106",
            data_lock_path=DATA_LOCK,
            repo_root=ROOT,
            expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
            out_report_path=None,
        )
    finally:
        con.close()
        shutil.rmtree(spill_dir, ignore_errors=True)

    OUT_DS_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_DS_REPORT.write_text(json.dumps(ds_sample, indent=2) + "\n", encoding="utf-8")
    OUT_MON_REPORT.write_text(json.dumps(mon_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"P2.4 complete: adapter cases={ds_sample['n_cases']}, "
        f"val_roc_auc={mon_report['performance']['validation']['calibrated']['roc_auc']}, "
        f"score_psi={mon_report['score_drift']['psi']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
