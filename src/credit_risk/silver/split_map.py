"""Pinned Case Split Map Generation for Silver Layer (SAFE-01 and SPEC §4.7 compliant).

Generates versioned, immutable split maps linking case_id to internal temporal splits:
- TRAIN (subsplits TRAIN_FIT and TRAIN_STOP)
- VALIDATION (subsplit VALIDATION)
- QUARANTINED_INTERNAL_TEST (subsplit QUARANTINED_INTERNAL_TEST)

Strictly adheres to SAFE-01: No access, hashing, or referencing of external Kaggle test partitions.
Inherits locked Champion V2 split authority with strict fail-closed cardinality enforcement.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import duckdb

from credit_risk.silver.storage import (
    PINNED_SPLIT_MAP_FILE,
    SilverStorageResolver,
)

logger = logging.getLogger(__name__)

# Canonical temporal boundary for Home Credit 2024
DEFAULT_TRAIN_END_DATE = "2020-01-01"

# SPEC §4.7 Pinned Champion V2 split SHA256 hashes
SPEC_47_CHAMPION_V2_TRAIN_SHA256 = (
    "6aab18a18a1a1a4c9101d7b8d36406c70ad35a77a6b6dd7a6ab016ce221eb255"
)
SPEC_47_CHAMPION_V2_VAL_SHA256 = (
    "aeadf78502f01060ca6a9a31b44edbfe0c63ee53329f713a0bddedce3ccd07fe"
)


def generate_pinned_case_split_map(
    release_id: str,
    batch_id: str,
    base_parquet_path: Path | str,
    resolver: SilverStorageResolver,
    train_end_date: str = DEFAULT_TRAIN_END_DATE,
    is_staging: bool = True,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    train_split_path: Optional[Path | str] = None,
    val_split_path: Optional[Path | str] = None,
    expected_total_rows: Optional[int] = 1526659,
    enforce_spec_sha256: bool = True,
    allow_synthetic_fallback: bool = False,
) -> Path:
    """Generate pinned case split map linking case_id to internal splits.

    SPEC §4.7 Enforcement:
    1. If Champion V2 splits are available and match base table IDs:
       - Reads locked 'train.parquet' (1,070,762 rows) -> assigns TRAIN, with TRAIN_FIT
         (date_decision <= '2019-10-31', 828,906 rows) and TRAIN_STOP
         (date_decision >= '2019-11-01', 241,856 rows).
       - Reads locked 'validation.parquet' (226,794 rows) -> assigns VALIDATION.
       - Infers complement set base_ids \\ (train_ids ∪ val_ids) -> assigns QUARANTINED_INTERNAL_TEST (229,103 rows).
       - Fail-closed verification: exactly 828,906 + 241,856 + 226,794 + 229,103 == 1,526,659 rows.
    2. If synthetic/isolated test environment without Champion V2:
       - Assigns TRAIN/VALIDATION based on train_end_date threshold.
    3. SAFE-01: Never opens, hashes, or accesses 'test.parquet'.

    Args:
        release_id: Current Silver release ID.
        batch_id: Silver batch ID where the base table is processed.
        base_parquet_path: Path to accepted base table parquet file.
        resolver: Silver storage resolver.
        train_end_date: ISO date threshold for TRAIN split boundary in synthetic fallback.
        is_staging: Whether to write to batch staging diagnostics or release diagnostics.
        con: Optional DuckDB connection.
        train_split_path: Optional explicit path to train split parquet.
        val_split_path: Optional explicit path to validation split parquet.

    Returns:
        Path to the generated pinned_case_split_map.parquet file.

    Raises:
        PermissionError: If any path violates SAFE-01.
        FileNotFoundError: If base table file is not found.
        RuntimeError: If fail-closed cardinality checks fail.
    """
    path_obj = Path(base_parquet_path)
    path_str = str(path_obj).lower()

    # Defense-in-depth enforcement of SAFE-01 across all inputs
    forbidden_holdout = f"{'test'}.{'parquet'}"
    for check_p in [base_parquet_path, train_split_path, val_split_path]:
        if check_p is None:
            continue
        p_obj = Path(check_p)
        p_str = str(p_obj).lower()
        if any(ch in p_str for ch in ("*", "?", "[", "]")):
            raise PermissionError(f"SAFE-01 Violation: Wildcard glob pattern '{check_p}' is strictly forbidden.")
        if p_obj.name.lower() == forbidden_holdout or p_obj.name.lower() == "test":
            raise PermissionError(
                f"SAFE-01 Violation: Direct access to holdout test partition is strictly forbidden: {check_p}"
            )

    if not path_obj.exists():
        raise FileNotFoundError(f"Base table file not found: {base_parquet_path}")

    close_con = False
    if con is None:
        con = duckdb.connect()
        close_con = True

    try:
        norm_base_path = str(path_obj.resolve()).replace("\\", "/")
        total_base_cases = con.execute(f"SELECT COUNT(*) FROM read_parquet('{norm_base_path}')").fetchone()[0]
        # Test-only boundary enforcement (SPEC §4.7 Fail-Closed):
        # Official Silver releases match r"^SREL_\d{8}" or have the canonical 1,526,659 cases.
        # Under NO circumstances can split authority parameters (allow_synthetic_fallback,
        # enforce_spec_sha256, expected_total_rows) be bypassed for official releases!
        import re
        is_official_release = bool(re.match(r"^SREL_\d{8}", release_id)) or (total_base_cases == 1526659)
        if is_official_release:
            if allow_synthetic_fallback:
                raise RuntimeError(
                    f"SPEC §4.7 Fail-Closed: allow_synthetic_fallback=True is strictly forbidden for official release '{release_id}'."
                )
            if not enforce_spec_sha256:
                raise RuntimeError(
                    f"SPEC §4.7 Fail-Closed: enforce_spec_sha256=False is strictly forbidden for official release '{release_id}'."
                )
            if expected_total_rows != 1526659:
                raise RuntimeError(
                    f"SPEC §4.7 Fail-Closed: expected_total_rows cannot be overridden for official release '{release_id}' (got {expected_total_rows})."
                )

        # Environment & test-root isolation check:
        # Furthermore, even for non-official releases, synthetic fallback or disabling SHA
        # is strictly forbidden outside an isolated test environment:
        if allow_synthetic_fallback or not enforce_spec_sha256:
            from credit_risk.silver.storage import is_isolated_test_context
            if not is_isolated_test_context(path_obj):
                raise RuntimeError(
                    f"SPEC §4.7 Fail-Closed: Split authority bypass is strictly forbidden "
                    f"outside an isolated test environment (path: '{path_obj}')."
                )

        dest_path = resolver.get_pinned_case_split_map_path(
            release_id=release_id,
            batch_id=batch_id,
            is_staging=is_staging,
        )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        norm_dest_path = str(dest_path.resolve()).replace("\\", "/")

        # Attempt to resolve Champion V2 splits relative to the resolver's data_root
        train_split_resolved: Optional[Path] = Path(train_split_path) if train_split_path else None
        val_split_resolved: Optional[Path] = Path(val_split_path) if val_split_path else None

        if train_split_resolved is None or val_split_resolved is None:
            try:
                from credit_risk.common.storage import StorageResolver
                sr = StorageResolver(data_root=resolver.data_root)
                if train_split_resolved is None:
                    train_split_resolved = sr.get_champion_v2_split("train")
                if val_split_resolved is None:
                    val_split_resolved = sr.get_champion_v2_split("validation")
            except Exception as exc:
                if not allow_synthetic_fallback:
                    raise RuntimeError(
                        f"SPEC §4.7 Fail-Closed: Champion V2 splits could not be resolved from storage config: {exc}"
                    ) from exc
                logger.warning(f"Champion V2 splits not resolvable via storage config: {exc}")

        if not allow_synthetic_fallback:
            if not train_split_resolved or not train_split_resolved.exists():
                raise RuntimeError(
                    f"SPEC §4.7 Fail-Closed: Champion V2 train split not found at '{train_split_resolved}'. "
                    "Synthetic fallback is disabled."
                )
            if not val_split_resolved or not val_split_resolved.exists():
                raise RuntimeError(
                    f"SPEC §4.7 Fail-Closed: Champion V2 validation split not found at '{val_split_resolved}'. "
                    "Synthetic fallback is disabled."
                )
            if enforce_spec_sha256:
                from credit_risk.ingestion.verification import compute_file_sha256
                act_tr_sha = compute_file_sha256(train_split_resolved)
                if act_tr_sha != SPEC_47_CHAMPION_V2_TRAIN_SHA256:
                    raise RuntimeError(
                        f"SPEC §4.7 Split Authority Violation: Champion V2 train split SHA256 mismatch. "
                        f"Expected '{SPEC_47_CHAMPION_V2_TRAIN_SHA256}', got '{act_tr_sha}'."
                    )
                act_va_sha = compute_file_sha256(val_split_resolved)
                if act_va_sha != SPEC_47_CHAMPION_V2_VAL_SHA256:
                    raise RuntimeError(
                        f"SPEC §4.7 Split Authority Violation: Champion V2 validation split SHA256 mismatch. "
                        f"Expected '{SPEC_47_CHAMPION_V2_VAL_SHA256}', got '{act_va_sha}'."
                    )

        has_champion_match = False
        norm_tr = ""
        norm_va = ""
        if train_split_resolved and train_split_resolved.exists() and val_split_resolved and val_split_resolved.exists():
            norm_tr = str(train_split_resolved.resolve()).replace("\\", "/")
            norm_va = str(val_split_resolved.resolve()).replace("\\", "/")
            match_count = con.execute(f"""
                SELECT COUNT(*) FROM read_parquet('{norm_base_path}') b
                JOIN read_parquet('{norm_tr}') t ON b.case_id = t.case_id
            """).fetchone()[0]
            if match_count > 0:
                has_champion_match = True
            elif not allow_synthetic_fallback:
                raise RuntimeError(
                    "SPEC §4.7 Fail-Closed: Zero case_id overlap between base table and Champion V2 train split."
                )

        if not has_champion_match and not allow_synthetic_fallback:
            raise RuntimeError(
                "SPEC §4.7 Fail-Closed: Champion V2 splits missing or non-matching. "
                "Synthetic date-based fallback is strictly prohibited in production mode."
            )

        if has_champion_match:
            # SPEC §4.7: Pinned split authority mapping
            query = f"""
                WITH base AS (
                    SELECT case_id FROM read_parquet('{norm_base_path}')
                ),
                train_split AS (
                    SELECT 
                        case_id,
                        'TRAIN' AS internal_split,
                        CASE 
                            WHEN TRY_CAST(date_decision AS DATE) <= DATE '2019-10-31' THEN 'TRAIN_FIT'
                            ELSE 'TRAIN_STOP'
                        END AS internal_subsplit
                    FROM read_parquet('{norm_tr}')
                ),
                val_split AS (
                    SELECT 
                        case_id,
                        'VALIDATION' AS internal_split,
                        'VALIDATION' AS internal_subsplit
                    FROM read_parquet('{norm_va}')
                ),
                assigned AS (
                    SELECT case_id, internal_split, internal_subsplit FROM train_split
                    UNION ALL
                    SELECT case_id, internal_split, internal_subsplit FROM val_split
                )
                SELECT 
                    b.case_id,
                    COALESCE(a.internal_split, 'QUARANTINED_INTERNAL_TEST') AS internal_split,
                    COALESCE(a.internal_subsplit, 'QUARANTINED_INTERNAL_TEST') AS internal_subsplit
                FROM base b
                LEFT JOIN assigned a ON b.case_id = a.case_id
                ORDER BY b.case_id
            """
            con.execute(f"COPY ({query}) TO '{norm_dest_path}' (FORMAT PARQUET, COMPRESSION ZSTD);")

            # Validate cardinality fail-closed
            counts_df = con.execute(f"""
                SELECT internal_split, internal_subsplit, COUNT(*) as cnt
                FROM read_parquet('{norm_dest_path}')
                GROUP BY internal_split, internal_subsplit
            """).fetchall()
            counts_map = {(r[0], r[1]): r[2] for r in counts_df}
            total_rows = sum(counts_map.values())

            null_count = con.execute(f"""
                SELECT COUNT(*) FROM read_parquet('{norm_dest_path}')
                WHERE case_id IS NULL OR internal_split IS NULL OR internal_subsplit IS NULL
            """).fetchone()[0]
            if null_count > 0:
                raise RuntimeError(f"Split map contains {null_count} NULL values in mandatory columns.")

            distinct_cases = con.execute(f"""
                SELECT COUNT(DISTINCT case_id) FROM read_parquet('{norm_dest_path}')
            """).fetchone()[0]
            if distinct_cases != total_rows:
                raise RuntimeError(
                    f"Split map contains duplicate case_ids: total={total_rows:,}, distinct={distinct_cases:,}."
                )

            if not allow_synthetic_fallback:
                if expected_total_rows is not None:
                    if total_rows != expected_total_rows:
                        raise RuntimeError(
                            f"SPEC §4.7 cardinality violation: expected exactly {expected_total_rows:,} total cases, got {total_rows:,}."
                        )
                    if expected_total_rows == 1526659:
                        expected_counts = {
                            ("TRAIN", "TRAIN_FIT"): 828906,
                            ("TRAIN", "TRAIN_STOP"): 241856,
                            ("VALIDATION", "VALIDATION"): 226794,
                            ("QUARANTINED_INTERNAL_TEST", "QUARANTINED_INTERNAL_TEST"): 229103,
                        }
                        for key, expected_cnt in expected_counts.items():
                            actual_cnt = counts_map.get(key, 0)
                            if actual_cnt != expected_cnt:
                                raise RuntimeError(
                                    f"SPEC §4.7 cardinality violation for {key}: expected {expected_cnt:,}, got {actual_cnt:,}."
                                )
                        logger.info(
                            "Split map verified: 100% exact match against SPEC §4.7 cardinalities "
                            "(TRAIN_FIT: 828,906, TRAIN_STOP: 241,856, VALIDATION: 226,794, QUARANTINED_INTERNAL_TEST: 229,103)."
                        )

            # Rigorous ID Membership Verification against Champion V2 splits
            # 1. Assert all Champion V2 train case_ids are in dest_path with internal_split == 'TRAIN'
            train_missing = con.execute(f"""
                SELECT COUNT(*) FROM read_parquet('{norm_tr}') t
                LEFT JOIN read_parquet('{norm_dest_path}') s ON t.case_id = s.case_id
                WHERE s.case_id IS NULL OR s.internal_split != 'TRAIN'
            """).fetchone()[0]
            if train_missing > 0:
                raise RuntimeError(
                    f"SPEC §4.7 Membership violation: {train_missing} case_ids from Champion V2 train split "
                    "are missing or not assigned to TRAIN."
                )

            # 2. Assert all Champion V2 validation case_ids are in dest_path with internal_split == 'VALIDATION'
            val_missing = con.execute(f"""
                SELECT COUNT(*) FROM read_parquet('{norm_va}') v
                LEFT JOIN read_parquet('{norm_dest_path}') s ON v.case_id = s.case_id
                WHERE s.case_id IS NULL OR s.internal_split != 'VALIDATION'
            """).fetchone()[0]
            if val_missing > 0:
                raise RuntimeError(
                    f"SPEC §4.7 Membership violation: {val_missing} case_ids from Champion V2 validation split "
                    "are missing or not assigned to VALIDATION."
                )

            # 3. Assert QUARANTINED_INTERNAL_TEST does not overlap with Champion V2 train or validation
            quarantine_overlap = con.execute(f"""
                SELECT COUNT(*) FROM read_parquet('{norm_dest_path}') s
                WHERE s.internal_split = 'QUARANTINED_INTERNAL_TEST'
                  AND (
                    s.case_id IN (SELECT case_id FROM read_parquet('{norm_tr}'))
                    OR s.case_id IN (SELECT case_id FROM read_parquet('{norm_va}'))
                  )
            """).fetchone()[0]
            if quarantine_overlap > 0:
                raise RuntimeError(
                    f"SPEC §4.7 Membership violation: {quarantine_overlap} quarantined cases overlap with "
                    "Champion V2 train or validation splits."
                )

            # 4. Assert subsplit date threshold alignment for TRAIN
            subsplit_misaligned = con.execute(f"""
                SELECT COUNT(*) FROM read_parquet('{norm_tr}') t
                JOIN read_parquet('{norm_dest_path}') s ON t.case_id = s.case_id
                WHERE (TRY_CAST(t.date_decision AS DATE) <= DATE '2019-10-31' AND s.internal_subsplit != 'TRAIN_FIT')
                   OR (TRY_CAST(t.date_decision AS DATE) > DATE '2019-10-31' AND s.internal_subsplit != 'TRAIN_STOP')
            """).fetchone()[0]
            if subsplit_misaligned > 0:
                raise RuntimeError(
                    f"SPEC §4.7 Membership violation: {subsplit_misaligned} cases have subsplit date misalignment."
                )
            logger.info("Split map verified: 100% exact ID membership match against Champion V2 splits.")
        else:
            # Synthetic / unit test fallback
            query = f"""
                SELECT 
                    case_id,
                    CASE 
                        WHEN TRY_CAST(date_decision AS DATE) <= DATE '{train_end_date}' THEN 'TRAIN'
                        ELSE 'VALIDATION'
                    END AS internal_split,
                    CASE 
                        WHEN TRY_CAST(date_decision AS DATE) <= DATE '{train_end_date}' THEN 'TRAIN_FIT'
                        ELSE 'VALIDATION'
                    END AS internal_subsplit
                FROM read_parquet('{norm_base_path}')
                ORDER BY case_id
            """
            con.execute(f"COPY ({query}) TO '{norm_dest_path}' (FORMAT PARQUET, COMPRESSION ZSTD);")

        # Also write to release diagnostics directory for release-level reader lookups
        release_diag_dir = resolver.get_diagnostics_dir(release_id)
        release_diag_dir.mkdir(parents=True, exist_ok=True)
        release_split_map = release_diag_dir / PINNED_SPLIT_MAP_FILE
        if not is_staging or not release_split_map.exists():
            norm_rel_path = str(release_split_map.resolve()).replace("\\", "/")
            con.execute(f"""
                COPY (
                    SELECT * FROM read_parquet('{norm_dest_path}')
                ) TO '{norm_rel_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """)

        row_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{norm_dest_path}')").fetchone()[0]
        logger.info(
            f"Generated pinned case split map with {row_count:,} cases at '{dest_path}'"
        )
        return dest_path
    finally:
        if close_con:
            con.close()
