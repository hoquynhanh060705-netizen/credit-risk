"""P2.3: Batch Inference Pipeline & Lineage-Locked Prediction Store.

Reads authorized non-TEST Virtual Feature Views (`views.py`), scores with a
SHA-256 verified `ModelBundle`, and writes `predictions_<split>.parquet` +
`prediction_manifest.json` without `risk_band` threshold invention (`MINOR-3`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.features.cache import SPLIT_TO_STEM
from credit_risk.features.manifest import atomic_publish_directory, compute_file_sha256
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    assert_no_test_perimeter,
    validate_allowed_splits,
)
from credit_risk.features.views import create_profile_feature_view
from credit_risk.mlops.bundle import ModelBundle, load_model_bundle

PREDICTION_SCHEMA = pa.schema(
    [
        ("case_id", pa.int64()),
        ("raw_pd", pa.float64()),
        ("calibrated_pd", pa.float64()),
        ("bundle_manifest_sha256", pa.string()),
        ("cohort_release_id", pa.string()),
        ("split_name", pa.string()),
        ("scored_at_utc", pa.string()),
    ]
)


def verify_prediction_manifest(
    pred_dir: Path,
    *,
    expected_bundle_sha256: str | None = None,
    expected_cohort_release_id: str | None = None,
    required_splits: Sequence[str] = (),
) -> dict[str, Any]:
    """Fail-closed verification of a P2.3 Prediction Store release."""
    pred_dir = Path(pred_dir)
    assert_no_test_perimeter(pred_dir)
    manifest_path = pred_dir / "prediction_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"prediction_manifest.json not found in {pred_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_rows", -1) != 0:
        raise ValueError(f"SAFE-01 Violation: prediction manifest test_rows={manifest.get('test_rows')}")
    if expected_bundle_sha256 is not None and manifest.get("bundle_manifest_sha256") != expected_bundle_sha256:
        raise ValueError(
            f"Prediction bundle SHA mismatch: expected {expected_bundle_sha256}, got {manifest.get('bundle_manifest_sha256')}"
        )
    if (
        expected_cohort_release_id is not None
        and manifest.get("cohort_release_id") != expected_cohort_release_id
    ):
        raise ValueError(
            f"Prediction cohort release mismatch: expected {expected_cohort_release_id}, got {manifest.get('cohort_release_id')}"
        )

    files_meta = manifest.get("files", {})
    for sp in required_splits:
        validate_allowed_splits([sp])
        fname = f"predictions_{SPLIT_TO_STEM[sp]}.parquet"
        if fname not in files_meta:
            raise FileNotFoundError(f"Missing required split '{sp}' ({fname}) in prediction_manifest.json")

    for fname, meta in files_meta.items():
        fp = pred_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing prediction parquet listed in manifest: {fp}")
        actual_sha = compute_file_sha256(fp)
        if actual_sha != meta.get("sha256"):
            raise ValueError(f"SHA-256 mismatch on '{fp}': expected {meta.get('sha256')}, got {actual_sha}")
    return manifest


def score_cohort_profile_to_prediction_store(
    con: duckdb.DuckDBPyConnection,
    *,
    bundle_dir: Path | None = None,
    bundle: ModelBundle | None = None,
    cohort_dir: Path,
    split_map_path: Path,
    output_dir: Path,
    profile_name: str = "comp_106",
    splits: Sequence[str] = ("TRAIN_STOP", "VALIDATION"),
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
    allow_replace: bool = False,
    pre_publish_verify_fn: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Run batch inference via Virtual Feature View + `ModelBundle` into an atomic Prediction Store."""
    validate_allowed_splits(list(splits))
    output_dir = Path(output_dir)
    assert_no_test_perimeter(output_dir)
    if output_dir.exists() and not allow_replace and any(output_dir.iterdir()):
        raise FileExistsError(f"Prediction Store directory already exists: {output_dir}")

    loaded_bundle = bundle if bundle is not None else load_model_bundle(Path(bundle_dir))  # fail-closed SHA check
    cohort_dir = Path(cohort_dir)
    cohort_manifest = json.loads((cohort_dir / "cohort_manifest.json").read_text(encoding="utf-8"))
    cohort_release_id = str(cohort_manifest.get("release_id", cohort_dir.name))
    expected_lock_sha = cohort_manifest.get("hashes", {}).get("source_lock_sha256")
    if loaded_bundle.preprocessing.get("profile_name") not in (None, profile_name):
        raise ValueError(
            f"Bundle profile '{loaded_bundle.preprocessing.get('profile_name')}' != '{profile_name}'"
        )

    staging_dir = output_dir.parent / f"_staging_{output_dir.name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    scored_at = datetime.now(timezone.utc).isoformat()
    files_meta: dict[str, dict[str, Any]] = {}
    split_stats: dict[str, dict[str, Any]] = {}

    try:
        for sp in splits:
            t0 = time.perf_counter()
            stem = SPLIT_TO_STEM[sp]
            view_name = create_profile_feature_view(
                con,
                profile_name=profile_name,
                cohort_dir=cohort_dir,
                split_map_path=split_map_path,
                expected_split_map_sha256=expected_split_map_sha256,
                expected_cohort_counts=expected_cohort_counts,
                require_split_map_sha256=require_split_map_sha256,
                allowed_splits=[sp],
                view_name=f"_p2_3_view_{stem}",
                data_lock_path=data_lock_path,
                repo_root=repo_root,
            )
            df = con.execute(f"SELECT * FROM {view_name} ORDER BY case_id ASC").df()
            if len(df) == 0 or df["case_id"].duplicated().any():
                raise RuntimeError(f"{sp}: scored view empty or has duplicate case_id ({len(df)} rows)")

            raw_pd = loaded_bundle.predict_raw(df).astype(np.float64)
            cal_pd = loaded_bundle.predict_pd(df).astype(np.float64)
            if not (np.isfinite(raw_pd).all() and np.isfinite(cal_pd).all()):
                raise RuntimeError(f"{sp}: non-finite predictions generated")

            out_df = pd.DataFrame(
                {
                    "case_id": df["case_id"].to_numpy(dtype=np.int64),
                    "raw_pd": raw_pd,
                    "calibrated_pd": cal_pd,
                    "bundle_manifest_sha256": loaded_bundle.manifest_sha256,
                    "cohort_release_id": cohort_release_id,
                    "split_name": sp,
                    "scored_at_utc": scored_at,
                }
            )
            out_file = staging_dir / f"predictions_{stem}.parquet"
            tbl = pa.Table.from_pandas(out_df, schema=PREDICTION_SCHEMA, preserve_index=False)
            pq.write_table(tbl, out_file, compression="zstd")

            files_meta[out_file.name] = {
                "sha256": compute_file_sha256(out_file),
                "rows": int(len(out_df)),
                "size_bytes": out_file.stat().st_size,
                "split_name": sp,
            }
            split_stats[stem] = {
                "split_name": sp,
                "rows": int(len(out_df)),
                "mean_raw_pd": float(np.mean(raw_pd)),
                "mean_calibrated_pd": float(np.mean(cal_pd)),
                "runtime_sec": round(time.perf_counter() - t0, 3),
            }

        payload_digest = hashlib.sha256(
            json.dumps({k: v["sha256"] for k, v in sorted(files_meta.items())}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        manifest = {
            "schema_version": "P2.3-predictions-v1",
            "created_at_utc": scored_at,
            "test_rows": 0,
            "profile_name": profile_name,
            "cohort_release_id": cohort_release_id,
            "source_lock_sha256": expected_lock_sha,
            "split_map_sha256": expected_split_map_sha256,
            "bundle_manifest_sha256": loaded_bundle.manifest_sha256,
            "payload_digest_sha256": payload_digest,
            "splits": split_stats,
            "files": files_meta,
        }
        (staging_dir / "prediction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify_prediction_manifest(
            staging_dir,
            expected_bundle_sha256=loaded_bundle.manifest_sha256,
            expected_cohort_release_id=cohort_release_id,
            required_splits=splits,
        )
        if pre_publish_verify_fn is not None:
            pre_publish_verify_fn(staging_dir)
        published = atomic_publish_directory(staging_dir, output_dir, allow_replace=allow_replace)
        verified = verify_prediction_manifest(
            published,
            expected_bundle_sha256=loaded_bundle.manifest_sha256,
            expected_cohort_release_id=cohort_release_id,
            required_splits=splits,
        )
        return {
            "prediction_dir": str(published),
            "manifest": verified,
        }
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
