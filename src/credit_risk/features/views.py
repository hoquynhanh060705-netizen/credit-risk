"""P1.3C: Virtual Feature Views assembling Registry Profiles from Cohort Feature Tables + Split Map."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import duckdb

from credit_risk.features.builders import compute_pit_policy_hash, compute_tabular_formula_hash
from credit_risk.features.depth2_e08 import compute_e08_formula_hash, compute_p2_formula_hash
from credit_risk.features.manifest import compute_file_sha256, verify_cohort_manifest, verify_extract_manifest
from credit_risk.features.registry import FeatureProfileSpec, get_feature_profile
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    load_authorized_split_map,
    sql_quote,
)

GROUP_TO_COHORT_FILE: dict[str, str] = {
    "d01_applprev": "d01_applprev.parquet",
    "d02_bureau_summary": "d02_bureau_summary.parquet",
    "d03_profile": "d03_profile.parquet",
    "d04_bureau_b": "d04_bureau_b.parquet",
    "d05_bureau_a": "d05_bureau_a.parquet",
    "d06_person": "d06_person.parquet",
    "d07_static_app": "d07_static_app.parquet",
    "d08_cashflow_liquidity": "d08_cashflow_liquidity.parquet",
    "d09_financial_ratios": "d09_financial_ratios.parquet",
    "d05_bureau_depth2": "p2_depth2.parquet",
    "d04_bureau_depth2": "p2_depth2.parquet",
}


def _sql_cast_for_profile_dtype(expr: str, dtype: str) -> str:
    if dtype == "bool":
        return f"CAST({expr} AS BOOLEAN)"
    if dtype == "category":
        return f"CAST({expr} AS VARCHAR)"
    if dtype == "float32":
        return f"CAST({expr} AS FLOAT)"
    return f"CAST({expr} AS {dtype})"


def _resolve_lock_hash(
    data_lock_path: Path | str | None,
    expected_source_lock_sha256: str | None,
    repo_root: Path | None,
) -> str | None:
    if expected_source_lock_sha256 is not None:
        return expected_source_lock_sha256
    if data_lock_path is None:
        return None
    p = Path(data_lock_path)
    if not p.is_absolute():
        root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
        p = (root / p).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"DATA_LOCK file not found for lineage verification: {p}")
    return compute_file_sha256(p)


def create_profile_feature_view(
    con: duckdb.DuckDBPyConnection,
    *,
    profile_name: str,
    cohort_dir: str | Path,
    split_map_path: str | Path,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
    allowed_splits: Sequence[str] | None = None,
    view_name: str | None = None,
    verify_cohort: bool = True,
    extract_dir: str | Path | None = None,
    data_lock_path: Path | str | None = "DATA_LOCK.json",
    expected_source_lock_sha256: str | None = None,
    repo_root: Path | None = None,
    verify_lineage_hashes: bool = True,
) -> str:
    """Create a label-free DuckDB TEMP VIEW projecting `case_id` and exact Registry columns/dtypes."""
    profile: FeatureProfileSpec = get_feature_profile(profile_name)
    resolved_lock = _resolve_lock_hash(data_lock_path, expected_source_lock_sha256, repo_root) if verify_cohort else None

    if profile_name == "e08_8":
        if extract_dir is None:
            raise ValueError(
                "Profile 'e08_8' requires `extract_dir` pointing to a verified P1.4 extract release "
                "(containing `e08_static.parquet` and `extract_manifest.json`)."
            )
        e_dir = Path(extract_dir)
        if verify_cohort:
            verify_extract_manifest(
                e_dir,
                expected_source_lock_sha256=resolved_lock,
                expected_split_map_sha256=expected_split_map_sha256,
                expected_pit_policy_hash=compute_pit_policy_hash() if verify_lineage_hashes else None,
                expected_e08_formula_hash=compute_e08_formula_hash() if verify_lineage_hashes else None,
                required_files=("e08_static.parquet",),
            )
        e08_path = e_dir / "e08_static.parquet"
        if not e08_path.is_file():
            raise FileNotFoundError(f"Required extract file '{e08_path}' missing for profile 'e08_8'.")
        sm_view = load_authorized_split_map(
            con,
            split_map_path,
            allowed_splits=allowed_splits,
            view_name=f"_vfv_sm_{profile_name}",
            expected_sha256=expected_split_map_sha256,
            expected_cohort_counts=expected_cohort_counts,
            require_sha256=require_split_map_sha256,
        )
        select_cols = ["CAST(sm.case_id AS BIGINT) AS case_id"] + [
            f'{_sql_cast_for_profile_dtype(f"e08.{col.name}", col.dtype)} AS "{col.name}"'
            for col in profile.columns
        ]
        target_view = view_name or f"v_profile_{profile_name}"
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
            f"SELECT {', '.join(select_cols)} FROM {sm_view} sm "
            f"LEFT JOIN read_parquet({sql_quote(e08_path)}) e08 ON sm.case_id = e08.case_id"
        )
        return target_view

    c_dir = Path(cohort_dir)
    if verify_cohort:
        verify_cohort_manifest(
            c_dir,
            expected_source_lock_sha256=resolved_lock,
            expected_split_map_sha256=expected_split_map_sha256,
            expected_pit_policy_hash=compute_pit_policy_hash() if verify_lineage_hashes else None,
            expected_tabular_formula_hash=compute_tabular_formula_hash() if verify_lineage_hashes else None,
            expected_p2_formula_hash=compute_p2_formula_hash()
            if verify_lineage_hashes and profile_name == "p2_28"
            else None,
        )

    sm_view = load_authorized_split_map(
        con,
        split_map_path,
        allowed_splits=allowed_splits,
        view_name=f"_vfv_sm_{profile_name}",
        expected_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_sha256=require_split_map_sha256,
    )

    # Determine minimal unique cohort files required by this profile
    needed_files: list[tuple[str, str]] = []
    seen_files: set[str] = set()
    file_alias: dict[str, str] = {}
    for col in profile.columns:
        if col.group not in GROUP_TO_COHORT_FILE:
            raise KeyError(f"No cohort file mapping for feature group '{col.group}'.")
        fname = GROUP_TO_COHORT_FILE[col.group]
        if fname not in seen_files:
            seen_files.add(fname)
            alias = f"g{len(needed_files)}"
            file_alias[fname] = alias
            fpath = c_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Required cohort file '{fpath}' missing for profile '{profile_name}'.")
            needed_files.append((alias, fname))

    joins: list[str] = []
    for alias, fname in needed_files:
        joins.append(f"LEFT JOIN read_parquet({sql_quote(c_dir / fname)}) {alias} ON sm.case_id = {alias}.case_id")

    select_cols = ["CAST(sm.case_id AS BIGINT) AS case_id"]
    for col in profile.columns:
        alias = file_alias[GROUP_TO_COHORT_FILE[col.group]]
        cast_expr = _sql_cast_for_profile_dtype(f'{alias}."{col.name}"', col.dtype)
        select_cols.append(f'{cast_expr} AS "{col.name}"')

    target_view = view_name or f"v_profile_{profile_name}"
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
        f"SELECT {', '.join(select_cols)} FROM {sm_view} sm {' '.join(joins)}"
    )
    return target_view
