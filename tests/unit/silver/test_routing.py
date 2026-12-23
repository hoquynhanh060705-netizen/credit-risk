"""Unit tests for Silver Routing, Disjoint Quarantine, and Anomaly Ledgers (Milestone 3)."""

from pathlib import Path
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.contracts import (
    DQFlag,
    DQStatus,
    TableContract,
    get_table_contract,
)
from credit_risk.silver.routing import (
    BitExactVerificationError,
    RoutingInvariantViolationError,
    SilverTableRouter,
)
from credit_risk.silver.storage import SilverStorageResolver


def create_synthetic_base_parquet(file_path: Path, rows: list[dict]) -> Path:
    """Helper to write synthetic base table Parquet file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("date_decision", pa.string()),
            ("MONTH", pa.int64()),
            ("WEEK_NUM", pa.int64()),
            ("target", pa.int64()),
        ]),
    )
    pq.write_table(table, file_path)
    return file_path


def create_synthetic_static_0_parquet(file_path: Path, rows: list[dict]) -> Path:
    """Helper to write synthetic static_0 table Parquet file."""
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


def create_synthetic_applprev_1_parquet(file_path: Path, rows: list[dict]) -> Path:
    """Helper to write synthetic applprev_1 Depth 1 table Parquet file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("num_group1", pa.int64()),
            ("annuity_853A", pa.float64()),
            ("actualdpd_943P", pa.float64()),
        ]),
    )
    pq.write_table(table, file_path)
    return file_path


def create_synthetic_applprev_2_parquet(file_path: Path, rows: list[dict]) -> Path:
    """Helper to write synthetic applprev_2 Depth 2 table Parquet file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("num_group1", pa.int64()),
            ("num_group2", pa.int64()),
            ("conts_type_509L", pa.string()),
        ]),
    )
    pq.write_table(table, file_path)
    return file_path


def test_process_base_table_clean(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Processes clean base table: 100% accepted, 0 quarantined, bit-exact verified."""
    source_file = silver_base_dir / "bronze" / "train_base.parquet"
    create_synthetic_base_parquet(
        source_file,
        [
            {"case_id": 1001, "date_decision": "2019-01-15", "MONTH": 1, "WEEK_NUM": 2, "target": 0},
            {"case_id": 1002, "date_decision": "2019-01-16", "MONTH": 1, "WEEK_NUM": 2, "target": 1},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="base",
        source_parquet_paths=[source_file],
        release_id="SREL_TEST_001",
        batch_id="SBATCH_W1_001",
    )

    assert result.total_source_rows == 2
    assert result.accepted_rows == 2
    assert result.quarantined_rows == 0
    assert result.is_conserved is True
    assert result.gate_07_passed is True
    assert result.gate_07_mismatches == 0

    # Key index base_case_ids.parquet and base_keys.parquet must be generated (Finding R-M3-03)
    diag_dir = silver_resolver.get_diagnostics_dir("SREL_TEST_001", "SBATCH_W1_001", is_staging=True) / "key_index"
    assert (diag_dir / "base_case_ids.parquet").exists()
    assert (diag_dir / "base_keys.parquet").exists()


def test_process_table_with_quarantine_and_multi_flag(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Verifies that NULL mandatory keys are quarantined and multi-flags are preserved on quarantined rows."""
    source_file = silver_base_dir / "bronze" / "train_applprev_1_0.parquet"
    create_synthetic_applprev_1_parquet(
        source_file,
        [
            # Clean row
            {"case_id": 2001, "num_group1": 1, "annuity_853A": 500.0, "actualdpd_943P": 0.0},
            # Warning row (NaN float) -> accepted with WARNING
            {"case_id": 2002, "num_group1": 1, "annuity_853A": float("nan"), "actualdpd_943P": 0.0},
            # Quarantined row (NULL case_id) AND NaN float -> status QUARANTINED with both flags!
            {"case_id": None, "num_group1": 1, "annuity_853A": float("nan"), "actualdpd_943P": 0.0},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="applprev_1",
        source_parquet_paths=[source_file],
        release_id="SREL_TEST_001",
        batch_id="SBATCH_W1_001",
    )

    assert result.total_source_rows == 3
    assert result.accepted_rows == 2  # 1 valid + 1 warning
    assert result.quarantined_rows == 1  # 1 null case_id
    assert result.is_conserved is True
    assert result.gate_07_passed is True

    # Check ledger content
    ledger_path = silver_resolver.get_anomaly_ledger_path("SREL_TEST_001", "applprev_1", "SBATCH_W1_001", is_staging=True)
    assert ledger_path.exists()
    con = duckdb.connect()
    ledger_df = con.execute(f"SELECT * FROM read_parquet('{ledger_path.as_posix()}')").df()
    assert len(ledger_df) == 2  # 1 warning row + 1 quarantined row

    quarantined_row = ledger_df[ledger_df["_silver_dq_status"] == "QUARANTINED"].iloc[0]
    flags = list(quarantined_row["_silver_dq_flags"])
    assert DQFlag.QUARANTINE_NULL_MANDATORY_KEY in flags
    assert DQFlag.WARN_NONFINITE_FLOAT in flags  # Multi-flag evaluated even when quarantined!
    con.close()


def test_process_child_table_orphan_base_case_quarantine(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Verifies that child table rows with case_id not in base table are quarantined."""
    con = duckdb.connect()
    # Create base case_ids table
    con.execute("CREATE TABLE _base_ids AS SELECT 3001::BIGINT AS case_id")

    source_file = silver_base_dir / "bronze" / "train_static_0_0.parquet"
    create_synthetic_static_0_parquet(
        source_file,
        [
            # Belongs to base
            {"case_id": 3001, "annuity_780A": 100.0, "maininc_215A": 200.0},
            # Orphan case_id 9999 -> must be quarantined!
            {"case_id": 9999, "annuity_780A": 150.0, "maininc_215A": 250.0},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="static_0",
        source_parquet_paths=[source_file],
        release_id="SREL_TEST_001",
        batch_id="SBATCH_W1_001",
        con=con,
        base_case_ids_table="_base_ids",
    )

    assert result.total_source_rows == 2
    assert result.accepted_rows == 1
    assert result.quarantined_rows == 1
    assert result.is_conserved is True
    assert result.gate_07_passed is True
    con.close()


def test_process_depth2_table_orphan_parent_group_warning(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Depth 2 table orphan parent group is marked WARN_ORPHAN_PARENT_GROUP but accepted per hierarchy_contract."""
    con = duckdb.connect()
    con.execute("CREATE TABLE _d1_keys AS SELECT 4001::BIGINT AS case_id, 0::BIGINT AS num_group1")

    source_file = silver_base_dir / "bronze" / "train_applprev_2_0.parquet"
    create_synthetic_applprev_2_parquet(
        source_file,
        [
            # Parent group exists
            {"case_id": 4001, "num_group1": 0, "num_group2": 0, "conts_type_509L": "PRIMARY"},
            # Orphan parent group (num_group1 = 999 not in _d1_keys)
            {"case_id": 4001, "num_group1": 999, "num_group2": 0, "conts_type_509L": "SECONDARY"},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="applprev_2",
        source_parquet_paths=[source_file],
        release_id="SREL_TEST_001",
        batch_id="SBATCH_W3_001",
        con=con,
        parent_keys_table="_d1_keys",
    )

    assert result.total_source_rows == 2
    assert result.accepted_rows == 2  # Both accepted (orphan parent group is WARNING, not QUARANTINE!)
    assert result.quarantined_rows == 0
    assert result.warnings_count == 1
    assert result.gate_07_passed is True
    con.close()


def test_process_table_exact_duplicate_and_collision(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Classifies duplicate candidate keys into exact duplicates vs key collisions."""
    source_file = silver_base_dir / "bronze" / "train_applprev_1_0.parquet"
    create_synthetic_applprev_1_parquet(
        source_file,
        [
            # Clean unique
            {"case_id": 5001, "num_group1": 0, "annuity_853A": 100.0, "actualdpd_943P": 200.0},
            # Exact duplicate pair (case_id 5002)
            {"case_id": 5002, "num_group1": 0, "annuity_853A": 300.0, "actualdpd_943P": 400.0},
            {"case_id": 5002, "num_group1": 0, "annuity_853A": 300.0, "actualdpd_943P": 400.0},
            # Key collision pair (case_id 5003, differing annuities)
            {"case_id": 5003, "num_group1": 0, "annuity_853A": 500.0, "actualdpd_943P": 600.0},
            {"case_id": 5003, "num_group1": 0, "annuity_853A": 550.0, "actualdpd_943P": 600.0},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="applprev_1",
        source_parquet_paths=[source_file],
        release_id="SREL_TEST_001",
        batch_id="SBATCH_W1_001",
    )

    assert result.total_source_rows == 5
    assert result.accepted_rows == 5
    assert result.quarantined_rows == 0
    assert result.gate_07_passed is True

    ledger_path = silver_resolver.get_anomaly_ledger_path("SREL_TEST_001", "applprev_1", "SBATCH_W1_001", is_staging=True)
    con = duckdb.connect()
    df = con.execute(f"SELECT case_id, _silver_dq_flags FROM read_parquet('{ledger_path.as_posix()}')").df()

    exact_dup_cases = df[df["case_id"] == 5002]["_silver_dq_flags"].tolist()
    collision_cases = df[df["case_id"] == 5003]["_silver_dq_flags"].tolist()

    assert all(DQFlag.WARN_EXACT_DUPLICATE_ROW in flags for flags in exact_dup_cases)
    assert all(DQFlag.WARN_KEY_COLLISION_DIFF_VALUES in flags for flags in collision_cases)
    con.close()


def test_process_table_mixed_exact_dup_and_collision_group(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Finding R-M3-01: In mixed candidate group (r1 = r2 != r3), r1 & r2 get BOTH flags while r3 gets ONLY collision."""
    source_file = silver_base_dir / "bronze" / "train_applprev_1_mixed.parquet"
    create_synthetic_applprev_1_parquet(
        source_file,
        [
            # Clean unique row
            {"case_id": 6000, "num_group1": 0, "annuity_853A": 50.0, "actualdpd_943P": 100.0},
            # r1 and r2: exact duplicate of each other (case_id 6001, annuity 100, actualdpd 200)
            {"case_id": 6001, "num_group1": 0, "annuity_853A": 100.0, "actualdpd_943P": 200.0},
            {"case_id": 6001, "num_group1": 0, "annuity_853A": 100.0, "actualdpd_943P": 200.0},
            # r3: collides with r1 & r2 on candidate key (case_id 6001), but different payload (annuity 150)
            {"case_id": 6001, "num_group1": 0, "annuity_853A": 150.0, "actualdpd_943P": 200.0},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="applprev_1",
        source_parquet_paths=[source_file],
        release_id="SREL_MIXED_001",
        batch_id="SBATCH_W1_001",
    )

    assert result.total_source_rows == 4
    assert result.accepted_rows == 4
    assert result.quarantined_rows == 0
    assert result.gate_07_passed is True

    ledger_path = silver_resolver.get_anomaly_ledger_path("SREL_MIXED_001", "applprev_1", "SBATCH_W1_001", is_staging=True)
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{ledger_path.as_posix()}')").df()

    # Verify silver_release_id and silver_batch_id are present (Finding R-M3-05)
    assert "silver_release_id" in df.columns
    assert "silver_batch_id" in df.columns
    assert (df["silver_release_id"] == "SREL_MIXED_001").all()
    assert (df["silver_batch_id"] == "SBATCH_W1_001").all()

    # Rows with case_id 6001
    group_df = df[df["case_id"] == 6001]
    assert len(group_df) == 3

    # Exact duplicate rows (r1, r2): annuity = 100.0 (need to check against source / file row number)
    # Let's inspect the flags for each row
    flags_list = [set(f) for f in group_df["_silver_dq_flags"]]
    
    # 2 rows must have BOTH flags (exact dup + collision)
    both_flags = [f for f in flags_list if DQFlag.WARN_EXACT_DUPLICATE_ROW in f and DQFlag.WARN_KEY_COLLISION_DIFF_VALUES in f]
    assert len(both_flags) == 2, f"Expected 2 rows with both flags, got {len(both_flags)}: {flags_list}"

    # 1 row must have ONLY collision flag (not exact duplicate)
    collision_only = [f for f in flags_list if DQFlag.WARN_KEY_COLLISION_DIFF_VALUES in f and DQFlag.WARN_EXACT_DUPLICATE_ROW not in f]
    assert len(collision_only) == 1, f"Expected 1 row with only collision flag, got {len(collision_only)}: {flags_list}"

    con.close()


def test_preflight_schema_mismatch_fails_early(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verify pre-flight S_GATE_02 check detects corrupted shard schema before routing begins."""
    from credit_risk.silver.contracts import ContractGateViolationError
    bad_shard = silver_base_dir / "bronze" / "corrupted_applprev_1.parquet"
    bad_shard.parent.mkdir(parents=True, exist_ok=True)
    # Write parquet with wrong type: num_group1 as string instead of int64
    bad_table = pa.Table.from_pylist(
        [{"case_id": 9001, "num_group1": "not_an_int", "annuity_853A": 100.0, "actualdpd_943P": 0.0}],
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("num_group1", pa.string()),
            ("annuity_853A", pa.float64()),
            ("actualdpd_943P", pa.float64()),
        ]),
    )
    pq.write_table(bad_table, bad_shard)

    router = SilverTableRouter(silver_resolver)
    with pytest.raises(ContractGateViolationError) as exc_info:
        router.process_table(
            table_name="applprev_1",
            source_parquet_paths=[bad_shard],
            release_id="SREL_PREFLIGHT_FAIL",
            batch_id="SBATCH_PREFLIGHT",
        )
    assert "Pre-flight schema violation" in str(exc_info.value)

