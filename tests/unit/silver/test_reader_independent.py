"""Independent QA Verification Test Suite for Silver Read API (Milestone 4).

Covers:
- Physical Parquet Byte Immutability (SHA-256 verified before and after safe_null queries)
- Zero-Quarantine Edge Case (100% clean table handling under quarantined_records mode)
- Empty DQ Flags & Non-Existent Flags Robustness
- Pinned Split Map Filtering & Semi-Join Verification
- DuckDB SQL View Registration Idempotency and SQL Operability
- SAFE-01 Defense Enforcement (Attempted holdout partition access raises PermissionError)
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.contracts import (
    DQFlag,
    DQStatus,
    ReadMode,
    ValueMode,
    get_table_contract,
)
from credit_risk.silver.lifecycle import SilverLifecycleManager
from credit_risk.silver.reader import (
    SilverReader,
    read_silver_table,
    register_silver_views,
)
from credit_risk.silver.routing import SilverTableRouter
from credit_risk.silver.storage import SilverStorageResolver


def _calc_sha256(file_path: Path) -> str:
    """Calculate SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _create_synthetic_static_0_parquet(file_path: Path, rows: list[dict]) -> Path:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("annuity_780A", pa.float64()),
            ("maininc_215A", pa.float64()),
        ]),
    )
    pq.write_table(table, file_path)
    return file_path


@pytest.fixture
def populated_m4_release(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Sets up a committed release with static_0 table containing clean, warning (NaN/Inf), and quarantined rows."""
    release_id = "SREL_M4_QA_001"
    batch_id = "SBATCH_M4_W1_001"
    lcm = SilverLifecycleManager(silver_resolver)

    lcm.create_release(release_id=release_id, source_split="train")
    lcm.create_batch(release_id=release_id, batch_id=batch_id, wave_name="WAVE_1", tables=["static_0"])
    lcm.start_batch(release_id=release_id, batch_id=batch_id)

    src_file = silver_base_dir / "bronze" / "train_static_0_m4.parquet"
    _create_synthetic_static_0_parquet(
        src_file,
        [
            {"case_id": 1001, "annuity_780A": 500.0, "maininc_215A": 1000.0},
            {"case_id": 1002, "annuity_780A": float("nan"), "maininc_215A": 1200.0},
            {"case_id": 1003, "annuity_780A": float("inf"), "maininc_215A": 1500.0},
            {"case_id": 1004, "annuity_780A": float("-inf"), "maininc_215A": 1800.0},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    router.process_table(
        table_name="static_0",
        source_parquet_paths=[src_file],
        release_id=release_id,
        batch_id=batch_id,
        is_staging=True,
    )

    lcm.verify_batch(
        release_id=release_id,
        batch_id=batch_id,
        gate_results={"S_GATE_01": True, "S_GATE_06": True, "S_GATE_07": True},
    )
    lcm.commit_batch(release_id=release_id, batch_id=batch_id)
    lcm.set_active_release(release_id=release_id, source_split="train")

    return release_id, batch_id


# -----------------------------------------------------------------------------
# 1. Physical Parquet Byte Immutability Audit (SHA-256 Invariant)
# -----------------------------------------------------------------------------

def test_safe_null_preserves_physical_parquet_bytes(
    silver_resolver: SilverStorageResolver,
    populated_m4_release: tuple[str, str],
):
    """Verify that safe_null queries NEVER mutate underlying physical Parquet bytes on disk."""
    release_id, batch_id = populated_m4_release
    table_dir = silver_resolver.get_table_dir(release_id, "static_0", batch_id, is_staging=False)
    parquet_files = list(table_dir.glob("*.parquet"))
    assert len(parquet_files) > 0

    # Record SHA-256 before any query
    hashes_before = {p.name: _calc_sha256(p) for p in parquet_files}

    # Execute intensive safe_null queries
    con = duckdb.connect()
    rel = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        value_mode="safe_null",
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
        con=con,
    )

    # Fetch all results, compute statistics
    df = rel.df()
    agg = con.execute("SELECT COUNT(*), AVG(annuity_780A) FROM rel").fetchall()
    assert len(df) == 4
    con.close()

    # Re-calculate SHA-256 after queries
    hashes_after = {p.name: _calc_sha256(p) for p in parquet_files}

    assert hashes_before == hashes_after, (
        "CRITICAL FLAW: Physical Parquet files were modified on disk during read operation!"
    )


# -----------------------------------------------------------------------------
# 2. Edge Case: Table with Zero Quarantined Records
# -----------------------------------------------------------------------------

def test_read_mode_quarantined_on_clean_table(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Table with 100% accepted records returns 0-row relation conforming to schema when queried with quarantined_records."""
    release_id = "SREL_CLEAN_001"
    batch_id = "SBATCH_CLEAN_001"
    lcm = SilverLifecycleManager(silver_resolver)

    lcm.create_release(release_id=release_id, source_split="train")
    lcm.create_batch(release_id=release_id, batch_id=batch_id, wave_name="WAVE_1", tables=["base"])
    lcm.start_batch(release_id=release_id, batch_id=batch_id)

    src_file = silver_base_dir / "bronze" / "train_base_clean.parquet"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [
            {"case_id": 2001, "date_decision": "2020-01-01", "MONTH": 1, "WEEK_NUM": 1, "target": 0},
            {"case_id": 2002, "date_decision": "2020-01-02", "MONTH": 1, "WEEK_NUM": 1, "target": 1},
        ],
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("date_decision", pa.string()),
            ("MONTH", pa.int64()),
            ("WEEK_NUM", pa.int64()),
            ("target", pa.int64()),
        ]),
    )
    pq.write_table(table, src_file)

    router = SilverTableRouter(silver_resolver)
    router.process_table(
        table_name="base",
        source_parquet_paths=[src_file],
        release_id=release_id,
        batch_id=batch_id,
        is_staging=True,
    )

    lcm.verify_batch(
        release_id=release_id,
        batch_id=batch_id,
        gate_results={"S_GATE_01": True, "S_GATE_06": True, "S_GATE_07": True},
    )
    lcm.commit_batch(release_id=release_id, batch_id=batch_id)

    # Query quarantined partition
    rel = read_silver_table(
        table_name="base",
        read_mode="quarantined_records",
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )

    df = rel.df()
    assert len(df) == 0
    # Schema must include contract columns + system metadata
    expected_cols = {
        "case_id", "date_decision", "MONTH", "WEEK_NUM", "target",
        "_silver_source_shard", "_silver_file_row_number",
        "_silver_dq_status", "_silver_dq_flags", "_silver_nonfinite_count",
    }
    assert expected_cols.issubset(set(df.columns))


# -----------------------------------------------------------------------------
# 3. Edge Case: Empty and Irrelevant exclude_dq_flags
# -----------------------------------------------------------------------------

def test_exclude_dq_flags_empty_and_no_match(
    silver_resolver: SilverStorageResolver,
    populated_m4_release: tuple[str, str],
):
    """exclude_dq_flags=[] and exclude_dq_flags=['NON_EXISTENT'] retain 100% of rows."""
    release_id, batch_id = populated_m4_release

    # 1. Empty list
    rel_empty = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        exclude_dq_flags=[],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    assert len(rel_empty.df()) == 4

    # 2. None
    rel_none = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        exclude_dq_flags=None,
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    assert len(rel_none.df()) == 4

    # 3. Non-existent flag
    rel_nonexist = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        exclude_dq_flags=["FLAG_THAT_DOES_NOT_EXIST"],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    assert len(rel_nonexist.df()) == 4


# -----------------------------------------------------------------------------
# 4. Internal Split Filtering & Semi-Join Verification
# -----------------------------------------------------------------------------

def test_allowed_internal_splits_semi_join(
    silver_resolver: SilverStorageResolver,
    populated_m4_release: tuple[str, str],
):
    """allowed_internal_splits correctly performs semi-join on pinned_case_split_map."""
    release_id, batch_id = populated_m4_release

    # Create pinned split map in release diagnostics dir
    diag_dir = silver_resolver.get_diagnostics_dir(release_id)
    diag_dir.mkdir(parents=True, exist_ok=True)
    split_map_file = diag_dir / "pinned_case_split_map.parquet"

    split_table = pa.Table.from_pylist(
        [
            {"case_id": 1001, "internal_split": "TRAIN", "internal_subsplit": "TRAIN_MAIN"},
            {"case_id": 1002, "internal_split": "TRAIN", "internal_subsplit": "TRAIN_MAIN"},
            {"case_id": 1003, "internal_split": "VALIDATION", "internal_subsplit": "VAL_1"},
            {"case_id": 1004, "internal_split": "TEST_INTERNAL", "internal_subsplit": "TEST_1"},
        ],
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("internal_split", pa.string()),
            ("internal_subsplit", pa.string()),
        ]),
    )
    pq.write_table(split_table, split_map_file)

    # Query only 'TRAIN' split
    rel_train = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        allowed_internal_splits=["TRAIN"],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df_train = rel_train.df()
    assert len(df_train) == 2
    assert set(df_train["case_id"]) == {1001, 1002}

    # Query only 'VALIDATION' split
    rel_val = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        allowed_internal_splits=["VALIDATION"],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df_val = rel_val.df()
    assert len(df_val) == 1
    assert set(df_val["case_id"]) == {1003}


# -----------------------------------------------------------------------------
# 5. View Registration Idempotency and SQL Operability
# -----------------------------------------------------------------------------

def test_register_silver_views_idempotency(
    silver_resolver: SilverStorageResolver,
    populated_m4_release: tuple[str, str],
):
    """register_silver_views is strictly idempotent and views can be queried multiple times."""
    release_id, batch_id = populated_m4_release
    con = duckdb.connect()

    # First registration
    v1 = register_silver_views(
        con=con,
        release_id=release_id,
        tables=["static_0"],
        require_full_release=False,
        resolver=silver_resolver,
    )
    assert "silver_clean_static_0" in v1
    assert "silver_static_0" in v1

    # Second registration on same connection must not raise ViewAlreadyExistsError
    v2 = register_silver_views(
        con=con,
        release_id=release_id,
        tables=["static_0"],
        require_full_release=False,
        resolver=silver_resolver,
    )
    assert v1 == v2

    # Perform SQL JOIN and Aggregation on registered views
    query_res = con.execute("""
        SELECT 
            COUNT(*) AS total_rows,
            COUNT(annuity_780A) AS non_null_annuities
        FROM silver_clean_static_0
    """).fetchone()

    assert query_res[0] == 4  # total accepted rows
    # 1 row (1001) has 500.0; rows with NaN, +Inf, -Inf are all projected to SQL NULL
    # So non-null annuities must be exactly 1!
    assert query_res[1] == 1
    con.close()


# -----------------------------------------------------------------------------
# 6. SAFE-01 Defense Enforcement
# -----------------------------------------------------------------------------

def test_safe_01_violation_raises_permission_error(
    silver_resolver: SilverStorageResolver,
    populated_m4_release: tuple[str, str],
):
    """Simulating a holdout 'test.parquet' partition in storage triggers SAFE-01 PermissionError."""
    release_id, batch_id = populated_m4_release
    table_dir = silver_resolver.get_table_dir(release_id, "static_0", batch_id, is_staging=False)
    
    # Create an unauthorized holdout partition file
    holdout_file = table_dir / "test.parquet"
    holdout_file.touch()

    try:
        with pytest.raises(PermissionError, match="SAFE-01 Violation"):
            read_silver_table(
                table_name="static_0",
                read_mode="accepted_records",
                release_id=release_id,
                batch_id=batch_id,
                require_full_release=False,
                resolver=silver_resolver,
            )
    finally:
        if holdout_file.exists():
            holdout_file.unlink()
