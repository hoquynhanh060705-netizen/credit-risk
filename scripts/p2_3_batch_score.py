"""P2.3 Runner: Batch score `TRAIN_STOP` & `VALIDATION` from Virtual View `comp_106` and verify 0.0 parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import threading

import duckdb
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq

from credit_risk.features.sources import PINNED_AUTHORIZED_COHORT_COUNTS, PINNED_SPLIT_MAP_SHA256
from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker
from credit_risk.models.batch_inference import score_cohort_profile_to_prediction_store

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "credit-risk-data"
RELEASE = "SREL_20261110_train_v2"
SPLIT_MAP = DATA / "02_silver/home_credit_2024/releases" / RELEASE / "diagnostics/pinned_case_split_map.parquet"
DATA_LOCK = ROOT / "DATA_LOCK.json"
COHORT_DIR = DATA / "02_features/cohort_tabular/FREL_20261229_p1_3"
SOURCE_MODEL_DIR = ROOT / "models/pit1_completion_suite/lgbm_106"
DEFAULT_P2_MLFLOW_DIR = ROOT / "05_artifacts/mlflow_p2"
DEFAULT_PRED_DIR = DATA / "04_predictions/PRED_20261229_lgbm106_comp106"
OUT_REPORT = ROOT / "reports/benchmarks/phase2/p2_3_batch_inference.json"


class _MemoryProbe:
    def __init__(self) -> None:
        self.proc = psutil.Process()
        self.peak_rss = 0
        self.peak_uss = 0
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            info = self.proc.memory_full_info()
            self.peak_rss = max(self.peak_rss, info.rss)
            self.peak_uss = max(self.peak_uss, info.uss)
            if self.stop_ev.wait(0.1):
                return

    def stop(self) -> dict[str, float]:
        self.stop_ev.set()
        self.thread.join()
        return {
            "peak_rss_gb": round(self.peak_rss / 1024**3, 3),
            "peak_uss_gb": round(self.peak_uss / 1024**3, 3),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow-dir", type=Path, default=DEFAULT_P2_MLFLOW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PRED_DIR)
    parser.add_argument("--allow-replace", action="store_true")
    args = parser.parse_args()

    cfg = MLflowConfig(
        repo_root=ROOT,
        sqlite_db_path=args.mlflow_dir / "mlflow.db",
        artifact_root=args.mlflow_dir / "artifacts",
        default_experiment_name="credit_risk_fti_p2",
    )
    tracker = CreditRiskTracker(cfg)
    bundle = tracker.load_registered_bundle("CreditRiskPIT1Comp106", alias="Candidate")

    spill_dir = ROOT / ".tmp/_p2_3_spill"
    if spill_dir.exists():
        shutil.rmtree(spill_dir, ignore_errors=True)
    spill_dir.mkdir(parents=True, exist_ok=True)
    probe = _MemoryProbe()
    con = duckdb.connect(
        config={
            "memory_limit": "1500MB",
            "threads": 2,
            "temp_directory": str(spill_dir),
            "max_temp_directory_size": "20GB",
        }
    )
    parity: dict[str, Any] = {}

    def _verify_staging_parity(staging_dir: Path) -> None:
        for stem in ("train_stop", "validation"):
            pred_df = pq.read_table(staging_dir / f"predictions_{stem}.parquet").to_pandas().sort_values("case_id").reset_index(drop=True)
            ref_df = pq.read_table(SOURCE_MODEL_DIR / f"predictions_{stem}.parquet").to_pandas().sort_values("case_id").reset_index(drop=True)
            assert np.array_equal(pred_df["case_id"].to_numpy(), ref_df["case_id"].to_numpy())
            max_raw = float(np.max(np.abs(pred_df["raw_pd"].to_numpy() - ref_df["raw_pd"].to_numpy(dtype=np.float64))))
            max_cal = float(np.max(np.abs(pred_df["calibrated_pd"].to_numpy() - ref_df["calibrated_pd"].to_numpy(dtype=np.float64))))
            if max_raw > 1e-12 or max_cal > 1e-12:
                raise RuntimeError(f"P2.3 parity failed on {stem}: raw={max_raw:.3e}, cal={max_cal:.3e}")
            parity[stem] = {"rows": int(len(pred_df)), "max_abs_raw_diff": max_raw, "max_abs_cal_diff": max_cal, "passed": True}

    try:
        res = score_cohort_profile_to_prediction_store(
            con,
            bundle=bundle,
            cohort_dir=COHORT_DIR,
            split_map_path=SPLIT_MAP,
            output_dir=args.output_dir,
            profile_name="comp_106",
            splits=("TRAIN_STOP", "VALIDATION"),
            data_lock_path=DATA_LOCK,
            repo_root=ROOT,
            expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
            expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
            allow_replace=args.allow_replace,
            pre_publish_verify_fn=_verify_staging_parity,
        )
    finally:
        con.close()
        shutil.rmtree(spill_dir, ignore_errors=True)
    resources = probe.stop()

    report = {
        "prediction_dir": res["prediction_dir"],
        "manifest": res["manifest"],
        "parity": parity,
        "resources": resources,
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"P2.3 complete: {res['prediction_dir']} (peak USS {resources['peak_uss_gb']} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
