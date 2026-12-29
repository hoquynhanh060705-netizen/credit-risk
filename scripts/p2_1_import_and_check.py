"""P2.1 Runner: Package `lgbm_106` into SHA-256 ModelBundle & verify EREL compatibility."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import duckdb

from credit_risk.features.sources import PINNED_AUTHORIZED_COHORT_COUNTS, PINNED_SPLIT_MAP_SHA256
from credit_risk.models.fti_training import (
    package_existing_lgbm_bundle,
    verify_research_extract_compatibility,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "credit-risk-data"
RELEASE = "SREL_20261110_train_v2"
SPLIT_MAP = DATA / "02_silver/home_credit_2024/releases" / RELEASE / "diagnostics/pinned_case_split_map.parquet"
DATA_LOCK = ROOT / "DATA_LOCK.json"

COHORT_DIR = DATA / "02_features/cohort_tabular/FREL_20261229_p1_3"
CACHE_DIR = DATA / "03_training_datasets/comp_106_5753c8474b17"
EXTRACT_DIR = DATA / "02_features/representation_extracts/EREL_20261229_p1_4"
SOURCE_MODEL_DIR = ROOT / "models/pit1_completion_suite/lgbm_106"
DEFAULT_BUNDLE_DIR = ROOT / "models/bundles/lgbm_106_comp106_v1"
OUT_REPORT = ROOT / "reports/benchmarks/phase2/p2_1_import_and_extract_check.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--allow-replace", action="store_true")
    args = parser.parse_args()

    pkg_res = package_existing_lgbm_bundle(
        source_model_dir=SOURCE_MODEL_DIR,
        cohort_dir=COHORT_DIR,
        cache_dir=CACHE_DIR,
        split_map_path=SPLIT_MAP,
        bundle_out_dir=args.bundle_dir,
        data_lock_path=DATA_LOCK,
        repo_root=ROOT,
        expected_split_map_sha256=PINNED_SPLIT_MAP_SHA256,
        expected_cohort_counts=PINNED_AUTHORIZED_COHORT_COUNTS,
        allow_replace=args.allow_replace,
    )

    spill_dir = ROOT / ".tmp/_p2_1_spill"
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
        extract_res = verify_research_extract_compatibility(
            con,
            extract_dir=EXTRACT_DIR,
            cohort_dir=COHORT_DIR,
            split_map_path=SPLIT_MAP,
            data_lock_path=DATA_LOCK,
            repo_root=ROOT,
        )
    finally:
        con.close()
        shutil.rmtree(spill_dir, ignore_errors=True)

    summary = {
        "package": {
            "bundle_dir": pkg_res["bundle_dir"],
            "manifest_sha256": pkg_res["manifest_sha256"],
            "preprocessing": pkg_res["preprocessing"],
            "metadata": pkg_res["metadata"],
            "parity": pkg_res["parity"],
        },
        "research_extract_compatibility": extract_res,
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"P2.1 complete: bundle={pkg_res['bundle_dir']}, report={OUT_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
