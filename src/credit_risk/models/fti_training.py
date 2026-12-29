"""P2.1: Import-Existing Packaging (`lgbm_106` -> `ModelBundle`) & EREL Compatibility Check.

Reuses verified P1 artifacts (`FREL_20261229_p1_3`, `comp_106` cache, `EREL_20261229_p1_4`)
without re-training models, touching `TEST`, or weakening `G12`/`G16`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from credit_risk.features.builders import compute_pit_policy_hash, compute_tabular_formula_hash
from credit_risk.features.cache import SPLIT_TO_STEM, verify_cached_matrix
from credit_risk.features.depth2_e08 import E08_8_FEATURES, E08_K_MAX, compute_e08_formula_hash
from credit_risk.features.manifest import (
    atomic_publish_directory,
    compute_file_sha256,
    verify_cohort_manifest,
    verify_extract_integrity_and_ordering,
    verify_extract_manifest,
)
from credit_risk.features.sequence_extract import APPLPREV_EVENT_COLUMNS, compute_applprev_formula_hash
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    sql_quote,
)
from credit_risk.features.transforms import RaggedSequenceView, cap_sequences
from credit_risk.features.views import create_profile_feature_view
from credit_risk.mlops.bundle import ModelBundle, load_model_bundle, save_model_bundle
from credit_risk.models.calibration import ProbabilityCalibrator

DEFAULT_IMPORT_SPLITS: tuple[str, ...] = ("TRAIN_STOP", "VALIDATION")


def _load_source_lgbm_components(source_model_dir: Path) -> tuple[lgb.Booster, list[str], dict[str, Any]]:
    model_path = source_model_dir / "model.txt"
    feats_path = source_model_dir / "feature_list.json"
    cal_path = source_model_dir / "calibrator.json"
    for p in (model_path, feats_path, cal_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required source model artifact missing: {p}")

    feature_order: list[str] = json.loads(feats_path.read_text(encoding="utf-8"))
    calibrator_dict: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8"))
    ProbabilityCalibrator.from_dict(calibrator_dict)  # fail-closed validation
    booster = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
    if booster.feature_name() != feature_order:
        raise ValueError("Booster feature_name() disagrees with feature_list.json")
    return booster, feature_order, calibrator_dict


def _verify_split_prediction_parity(
    bundle: ModelBundle,
    *,
    x_parquet_path: Path,
    ref_pred_parquet_path: Path,
    split_name: str,
    parity_tol: float,
) -> dict[str, Any]:
    x_df = pq.read_table(x_parquet_path).to_pandas()
    ref_df = pq.read_table(ref_pred_parquet_path).to_pandas()

    raw_pred = bundle.predict_raw(x_df)
    cal_pred = bundle.predict_pd(x_df)

    cur = (
        pd.DataFrame(
            {
                "case_id": x_df["case_id"].to_numpy(dtype=np.int64),
                "raw_pd": raw_pred.astype(np.float64),
                "calibrated_pd": cal_pred.astype(np.float64),
            }
        )
        .sort_values("case_id", kind="stable")
        .reset_index(drop=True)
    )
    ref = ref_df.sort_values("case_id", kind="stable").reset_index(drop=True)
    if len(cur) != len(ref) or not np.array_equal(cur["case_id"].to_numpy(), ref["case_id"].to_numpy()):
        raise ValueError(f"{split_name}: case_id alignment mismatch ({len(cur)} vs {len(ref)})")

    max_raw = float(np.max(np.abs(cur["raw_pd"].to_numpy() - ref["raw_pd"].to_numpy(dtype=np.float64))))
    max_cal = float(np.max(np.abs(cur["calibrated_pd"].to_numpy() - ref["calibrated_pd"].to_numpy(dtype=np.float64))))
    passed = max_raw <= parity_tol and max_cal <= parity_tol
    if not passed:
        raise RuntimeError(
            f"{split_name}: prediction parity exceeded {parity_tol}: raw={max_raw:.3e}, cal={max_cal:.3e}"
        )
    return {
        "split": split_name,
        "rows": int(len(cur)),
        "max_abs_raw_diff": max_raw,
        "max_abs_cal_diff": max_cal,
        "passed": passed,
    }


def package_existing_lgbm_bundle(
    *,
    source_model_dir: Path,
    cohort_dir: Path,
    cache_dir: Path,
    split_map_path: Path,
    bundle_out_dir: Path,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
    verify_splits: Sequence[str] = DEFAULT_IMPORT_SPLITS,
    parity_tol: float = 1e-12,
    allow_replace: bool = False,
) -> dict[str, Any]:
    """Package existing `lgbm_106` artifacts as a SHA-256 `ModelBundle` bound to P1 `comp_106` lineage."""
    source_model_dir = Path(source_model_dir)
    cohort_dir = Path(cohort_dir)
    cache_dir = Path(cache_dir)
    bundle_out_dir = Path(bundle_out_dir)

    if bundle_out_dir.exists() and not allow_replace and any(bundle_out_dir.iterdir()):
        raise FileExistsError(f"Bundle directory already exists: {bundle_out_dir}")

    # 1. Fail-closed verification of cohort & cached comp_106 matrices against live DATA_LOCK
    cohort_manifest = verify_cohort_manifest(
        cohort_dir,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_pit_policy_hash=compute_pit_policy_hash(),
        expected_tabular_formula_hash=compute_tabular_formula_hash(),
    )
    cache_manifest = verify_cached_matrix(
        cache_dir,
        profile_name="comp_106",
        cohort_dir=cohort_dir,
        split_map_path=split_map_path,
        data_lock_path=data_lock_path,
        repo_root=repo_root,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=require_split_map_sha256,
    )
    if cache_manifest.get("test_rows", -1) != 0:
        raise ValueError("SAFE-01 Violation: comp_106 cache manifest test_rows != 0")

    # 2. Load booster, feature order, calibrator, and vocabulary
    booster, feature_order, calibrator_dict = _load_source_lgbm_components(source_model_dir)
    if cache_manifest.get("columns") != feature_order:
        raise ValueError("feature_list.json does not match comp_106 cache columns")

    vocab_path = cache_dir / cache_manifest.get("categorical_vocabulary_file", "categorical_vocabulary.json")
    vocabulary: dict[str, list[str]] = json.loads(vocab_path.read_text(encoding="utf-8"))

    # Verify categorical lists align in booster's feature order
    cat_cols_in_order = [col for col in feature_order if col in vocabulary]
    if len(cat_cols_in_order) != len(booster.pandas_categorical or []):
        raise ValueError("Booster pandas_categorical count disagrees with comp_106 vocabulary")
    for col, booster_cats in zip(cat_cols_in_order, booster.pandas_categorical):
        if list(booster_cats) != vocabulary[col]:
            raise ValueError(f"Vocabulary mismatch for categorical column '{col}'")

    preprocessing = {
        "profile_name": "comp_106",
        "cohort_release_id": cohort_manifest.get("release_id"),
        "cache_key": cache_manifest.get("cache_key"),
        "cache_dir": str(cache_dir.name),
        "categorical_vocabulary_sha256": cache_manifest["hashes"]["categorical_vocabulary_sha256"],
        "pit_policy_hash": cache_manifest["hashes"]["pit_policy_hash"],
        "source_lock_sha256": cache_manifest["hashes"]["source_lock_sha256"],
    }
    metadata = {
        "training_mode": "import_existing",
        "source_model_name": source_model_dir.name,
        "dec_id": "DEC-EXP-023",
        "profile_name": "comp_106",
        "cohort_release_id": cohort_manifest.get("release_id"),
        "promotion": "NONE",
        "serving_bound": False,
        "test_rows": 0,
        "source_model_txt_sha256": compute_file_sha256(source_model_dir / "model.txt"),
        "packaged_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    # 3. Stage bundle, reload via load_model_bundle, and verify prediction parity BEFORE atomic publish
    staging_dir = bundle_out_dir.parent / f"_staging_{bundle_out_dir.name}"
    if staging_dir.exists():
        import shutil

        shutil.rmtree(staging_dir)

    bundle_manifest = save_model_bundle(
        staging_dir,
        booster,
        feature_order=feature_order,
        vocabulary=vocabulary,
        preprocessing=preprocessing,
        calibrator=calibrator_dict,
        metadata=metadata,
    )
    loaded_bundle = load_model_bundle(staging_dir)

    parity: dict[str, Any] = {}
    for split_name in verify_splits:
        stem = SPLIT_TO_STEM[split_name]
        x_pq = cache_dir / f"x_{stem}.parquet"
        ref_pq = source_model_dir / f"predictions_{stem}.parquet"
        parity[stem] = _verify_split_prediction_parity(
            loaded_bundle,
            x_parquet_path=x_pq,
            ref_pred_parquet_path=ref_pq,
            split_name=split_name,
            parity_tol=parity_tol,
        )

    published_dir = atomic_publish_directory(staging_dir, bundle_out_dir, allow_replace=allow_replace)
    return {
        "bundle_dir": str(published_dir),
        "manifest_sha256": load_model_bundle(published_dir).manifest_sha256,
        "bundle_manifest": bundle_manifest,
        "preprocessing": preprocessing,
        "metadata": metadata,
        "parity": parity,
    }


def verify_research_extract_compatibility(
    con: duckdb.DuckDBPyConnection,
    *,
    extract_dir: Path,
    cohort_dir: Path,
    split_map_path: Path,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
) -> dict[str, Any]:
    """Verify `EREL_20261229_p1_4` readiness for Research consumers reusing P1.4 functions (no retrain)."""
    extract_dir = Path(extract_dir)
    lock_p = Path(data_lock_path)
    if not lock_p.is_absolute() and repo_root is not None:
        lock_p = (Path(repo_root) / lock_p).resolve()
    lock_sha = compute_file_sha256(lock_p) if lock_p.is_file() else None

    manifest = verify_extract_manifest(
        extract_dir,
        expected_source_lock_sha256=lock_sha,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_pit_policy_hash=compute_pit_policy_hash(),
        expected_e08_formula_hash=compute_e08_formula_hash(),
        expected_applprev_formula_hash=compute_applprev_formula_hash(),
        required_files=("cba_contract_t0.parquet", "e08_static.parquet", "applprev_t0.parquet"),
        require_diagnostics=True,
    )
    expected_cases = sum(expected_cohort_counts.values()) if expected_cohort_counts is not None else None
    integrity = verify_extract_integrity_and_ordering(
        con,
        extract_dir,
        expected_static_rows=expected_cases,
        fail_on_error=True,
    )

    # Verify e08_8 Virtual View assembly
    v_e08 = create_profile_feature_view(
        con,
        profile_name="e08_8",
        cohort_dir=cohort_dir,
        extract_dir=extract_dir,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=require_split_map_sha256,
        data_lock_path=data_lock_path,
        repo_root=repo_root,
    )
    view_rows = int(con.execute(f"SELECT COUNT(*) FROM {v_e08}").fetchone()[0])
    view_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {v_e08}").fetchall()]
    if view_cols != ["case_id", *E08_8_FEATURES]:
        raise ValueError(f"e08_8 view column mismatch: {view_cols}")

    # Verify keyed join on (case_id, rn) for cba_contract_t0 (never assumes global sort!)
    cba_path = extract_dir / "cba_contract_t0.parquet"
    static_path = extract_dir / "e08_static.parquet"
    join_stats = con.execute(
        f"""
        WITH per_case AS (
            SELECT case_id, COUNT(*) AS cba_rows, MAX(rn) AS max_rn
            FROM read_parquet({sql_quote(cba_path)})
            GROUP BY case_id
        )
        SELECT COUNT(*) FILTER (WHERE s.total_nodes > {E08_K_MAX}) AS capped_cases,
               COUNT(*) FILTER (WHERE COALESCE(c.cba_rows, 0) <> LEAST(s.total_nodes, {E08_K_MAX})) AS mismatches
        FROM read_parquet({sql_quote(static_path)}) s
        LEFT JOIN per_case c ON s.case_id = c.case_id
        """
    ).fetchone()
    if int(join_stats[1]) != 0:
        raise RuntimeError(f"cba_contract_t0 keyed join mismatch: {int(join_stats[1])}")

    # Verify applprev_t0 schema & P1.4C cap_sequences compatibility on small sample slice (read-only)
    prev_path = extract_dir / "applprev_t0.parquet"
    prev_cols = tuple(pq.read_schema(prev_path).names)
    if prev_cols != APPLPREV_EVENT_COLUMNS:
        raise ValueError(f"applprev_t0 schema mismatch: {prev_cols}")

    sample_prev = con.execute(
        f"SELECT case_id, cdays, t0days FROM read_parquet({sql_quote(prev_path)}) LIMIT 500"
    ).df()
    if len(sample_prev) > 0:
        grouped = sample_prev.groupby("case_id", sort=False).size().to_numpy(dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(grouped)]).astype(np.int64)
        dummy_x = np.zeros((len(sample_prev), 16), dtype=np.float32)
        dummy_raw = np.zeros((len(sample_prev), 5), dtype=np.float32)
        rview = RaggedSequenceView(
            case_id=np.arange(len(grouped), dtype=np.int64),
            offsets=offs,
            x=dummy_x,
            cdays=sample_prev["cdays"].to_numpy(dtype=np.int32),
            t0days=np.zeros(len(grouped), dtype=np.int32),
            raw=dummy_raw,
        )
        capped_view, _ = cap_sequences(rview, k=E08_K_MAX)
        assert (capped_view.n_ev <= E08_K_MAX).all()

    return {
        "passed": True,
        "release_id": manifest.get("release_id"),
        "e08_8_rows": view_rows,
        "e08_8_cols": len(view_cols),
        "capped_cases": int(join_stats[0]),
        "applprev_rows": int(manifest["files"]["applprev_t0.parquet"]["rows"]),
        "integrity_passed": bool(integrity["passed"]),
    }
