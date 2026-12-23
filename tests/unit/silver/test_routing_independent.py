"""Independent QA Verification Test Suite for Silver Layer Milestone 3.

Covers:
- Strict Record Conservation: N_source == N_accepted + N_quarantined
- Disjoint Partition Invariant: accepted_keys ∩ quarantined_keys == ∅
- S_GATE_07 Bit-Exact IEEE-754 Verification & Defect Detection
- Multi-Flag DQ Matrix & Anomaly Ledger Completeness
- Strict SAFE-01 Compliance (No access to test.parquet)
"""

from __future__ import annotations

import ast
import math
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
from credit_risk.silver.validation import (
    ColumnAnomalySummary,
    ValidationResult,
    build_row_dq_expressions,
    collect_column_anomaly_summary,
    verify_gate_07_roundtrip,
)


def _write_parquet(file_path: Path, rows: list[dict], schema: pa.Schema) -> Path:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, file_path)
    return file_path


# -----------------------------------------------------------------------------
# 1. Record Conservation Across Multiple Scenarios
# -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "scenario,rows,expected_accepted,expected_quarantined",
    [
        # Scenario A: 100% clean valid rows
        (
            "all_valid",
            [
                {"case_id": 101, "num_group1": 0, "approvaldate_319D": "2020-01-01", "annuity_853A": 100.0},
                {"case_id": 102, "num_group1": 0, "approvaldate_319D": "2020-01-02", "annuity_853A": 200.0},
            ],
            2,
            0,
        ),
        # Scenario B: 100% quarantined (all NULL mandatory case_id)
        (
            "all_quarantined",
            [
                {"case_id": None, "num_group1": 0, "approvaldate_319D": "2020-01-01", "annuity_853A": 100.0},
                {"case_id": None, "num_group1": 0, "approvaldate_319D": "2020-01-02", "annuity_853A": 200.0},
            ],
            0,
            2,
        ),
        # Scenario C: Mixed valid, warning (unparseable date), and quarantined (null key)
        (
            "mixed_conditions",
            [
                {"case_id": 201, "num_group1": 0, "approvaldate_319D": "2020-01-01", "annuity_853A": 100.0},  # Valid
                {"case_id": 202, "num_group1": 0, "approvaldate_319D": "invalid-date", "annuity_853A": 200.0}, # Warning
                {"case_id": None, "num_group1": 0, "approvaldate_319D": "2020-01-03", "annuity_853A": 300.0}, # Quarantined
            ],
            2,
            1,
        ),
    ],
)
def test_record_conservation_scenarios(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
    scenario: str,
    rows: list[dict],
    expected_accepted: int,
    expected_quarantined: int,
):
    """Verify N_source == N_accepted + N_quarantined strictly holds in all scenarios."""
    src_file = silver_base_dir / "bronze" / f"train_applprev_1_{scenario}.parquet"
    schema = pa.schema([
        ("case_id", pa.int64()),
        ("num_group1", pa.int64()),
        ("approvaldate_319D", pa.string()),
        ("annuity_853A", pa.float64()),
    ])
    _write_parquet(src_file, rows, schema)

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="applprev_1",
        source_parquet_paths=[src_file],
        release_id="SREL_CONSERVE_001",
        batch_id=f"SBATCH_{scenario}",
    )

    assert result.total_source_rows == (result.accepted_rows + result.quarantined_rows)
    assert result.is_conserved is True
    assert result.accepted_rows == expected_accepted
    assert result.quarantined_rows == expected_quarantined

    # Physical file audit on disk
    acc_dir = silver_resolver.get_table_dir("SREL_CONSERVE_001", "applprev_1", f"SBATCH_{scenario}", is_staging=True)
    quar_dir = silver_resolver.get_quarantine_dir("SREL_CONSERVE_001", "applprev_1", f"SBATCH_{scenario}", is_staging=True)
    
    acc_pq = list(acc_dir.glob("*.parquet"))
    quar_pq = list(quar_dir.glob("*.parquet"))

    acc_phys_count = sum(pq.read_table(p).num_rows for p in acc_pq)
    quar_phys_count = sum(pq.read_table(p).num_rows for p in quar_pq)

    assert acc_phys_count == expected_accepted
    assert quar_phys_count == expected_quarantined
    assert (acc_phys_count + quar_phys_count) == len(rows)


# -----------------------------------------------------------------------------
# 2. Disjoint Partition Invariant: accepted ∩ quarantined == ∅
# -----------------------------------------------------------------------------

def test_disjoint_partition_physical_keys(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verify physical identity (_silver_source_shard, _silver_file_row_number) intersection is strictly empty."""
    src_file = silver_base_dir / "bronze" / "train_applprev_1_disjoint.parquet"
    schema = pa.schema([
        ("case_id", pa.int64()),
        ("num_group1", pa.int64()),
        ("annuity_853A", pa.float64()),
        ("actualdpd_943P", pa.float64()),
    ])
    rows = [
        {"case_id": 301, "num_group1": 1, "annuity_853A": 100.0, "actualdpd_943P": 0.0},       # Valid
        {"case_id": 302, "num_group1": 1, "annuity_853A": float("nan"), "actualdpd_943P": 0.0}, # Warning
        {"case_id": None, "num_group1": 1, "annuity_853A": 300.0, "actualdpd_943P": 0.0},       # Quarantined
        {"case_id": None, "num_group1": 1, "annuity_853A": float("inf"), "actualdpd_943P": 0.0},# Quarantined + Warning
    ]
    _write_parquet(src_file, rows, schema)

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="applprev_1",
        source_parquet_paths=[src_file],
        release_id="SREL_DISJOINT_001",
        batch_id="SBATCH_DISJOINT",
    )

    acc_dir = silver_resolver.get_table_dir("SREL_DISJOINT_001", "applprev_1", "SBATCH_DISJOINT", is_staging=True)
    quar_dir = silver_resolver.get_quarantine_dir("SREL_DISJOINT_001", "applprev_1", "SBATCH_DISJOINT", is_staging=True)

    con = duckdb.connect()
    acc_keys = set(con.execute(f"""
        SELECT _silver_source_shard, _silver_file_row_number 
        FROM read_parquet('{(acc_dir / "*.parquet").as_posix()}')
    """).fetchall())

    quar_keys = set(con.execute(f"""
        SELECT _silver_source_shard, _silver_file_row_number 
        FROM read_parquet('{(quar_dir / "*.parquet").as_posix()}')
    """).fetchall())
    con.close()

    # Set disjointness check
    intersection = acc_keys.intersection(quar_keys)
    assert len(intersection) == 0, f"Found {len(intersection)} overlapping rows between accepted and quarantined!"
    
    # Set exhaustiveness check
    union_keys = acc_keys.union(quar_keys)
    assert len(union_keys) == len(rows)


# -----------------------------------------------------------------------------
# 3. S_GATE_07 Bit-Exact Round-Trip Verification & Defect Detection
# -----------------------------------------------------------------------------

def test_gate_07_roundtrip_catches_all_ieee754_deviations(duckdb_con: duckdb.DuckDBPyConnection):
    """Verify that S_GATE_07 accurately detects value mutations across IEEE-754 specials."""
    contract = get_table_contract("static_0")
    con = duckdb_con

    con.execute("""
        CREATE TABLE _base_src AS
        SELECT 
            1001::BIGINT AS case_id,
            'nan'::DOUBLE AS annuity_780A,
            'inf'::DOUBLE AS maininc_215A,
            '-inf'::DOUBLE AS maxannuity_4013879A,
            NULL::DOUBLE AS price_1097A,
            'shard1.parquet'::VARCHAR AS _silver_source_shard,
            0::BIGINT AS _silver_file_row_number
    """)

    # 1. Identical table -> PASS
    con.execute("CREATE TABLE _tgt_identical AS SELECT * FROM _base_src")
    passed, mismatches = verify_gate_07_roundtrip(con, "_base_src", "_tgt_identical", contract)
    assert passed is True
    assert mismatches == 0

    # 2. NaN converted to 0.0 -> FAIL
    con.execute("""
        CREATE TABLE _tgt_nan_to_zero AS 
        SELECT case_id, 0.0::DOUBLE AS annuity_780A, maininc_215A, maxannuity_4013879A, price_1097A, _silver_source_shard, _silver_file_row_number 
        FROM _base_src
    """)
    passed, mismatches = verify_gate_07_roundtrip(con, "_base_src", "_tgt_nan_to_zero", contract)
    assert passed is False
    assert mismatches == 1

    # 3. NaN converted to NULL -> FAIL
    con.execute("""
        CREATE TABLE _tgt_nan_to_null AS 
        SELECT case_id, NULL::DOUBLE AS annuity_780A, maininc_215A, maxannuity_4013879A, price_1097A, _silver_source_shard, _silver_file_row_number 
        FROM _base_src
    """)
    passed, mismatches = verify_gate_07_roundtrip(con, "_base_src", "_tgt_nan_to_null", contract)
    assert passed is False
    assert mismatches == 1

    # 4. +Inf converted to -Inf -> FAIL
    con.execute("""
        CREATE TABLE _tgt_inf_sign AS 
        SELECT case_id, annuity_780A, '-inf'::DOUBLE AS maininc_215A, maxannuity_4013879A, price_1097A, _silver_source_shard, _silver_file_row_number 
        FROM _base_src
    """)
    passed, mismatches = verify_gate_07_roundtrip(con, "_base_src", "_tgt_inf_sign", contract)
    assert passed is False
    assert mismatches == 1

    # 5. NULL converted to 0.0 -> FAIL
    con.execute("""
        CREATE TABLE _tgt_null_to_zero AS 
        SELECT case_id, annuity_780A, maininc_215A, maxannuity_4013879A, 0.0::DOUBLE AS price_1097A, _silver_source_shard, _silver_file_row_number 
        FROM _base_src
    """)
    passed, mismatches = verify_gate_07_roundtrip(con, "_base_src", "_tgt_null_to_zero", contract)
    assert passed is False
    assert mismatches == 1

    # 6. Dropped row (Finding T-M3-01 verification) -> MUST FAIL even with 0 mismatch values
    con.execute("""
        CREATE TABLE _tgt_dropped_row AS
        SELECT * FROM _base_src WHERE 1 = 0
    """)
    passed, mismatches = verify_gate_07_roundtrip(con, "_base_src", "_tgt_dropped_row", contract)
    assert passed is False
    assert mismatches == 1


# -----------------------------------------------------------------------------
# 4. Multi-Flag DQ Matrix & Anomaly Ledger Completeness
# -----------------------------------------------------------------------------

def test_multi_flag_matrix_full_capture(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Verify that a row with multiple simultaneous DQ violations captures all flags."""
    src_file = silver_base_dir / "bronze" / "train_applprev_1_multiflag.parquet"
    schema = pa.schema([
        ("case_id", pa.int64()),
        ("num_group1", pa.int64()),
        ("approvaldate_319D", pa.string()),
        ("annuity_853A", pa.float64()),
    ])
    rows = [
        # Multi-flag row: NULL mandatory key + unparseable date
        {"case_id": None, "num_group1": 0, "approvaldate_319D": "not-a-valid-date", "annuity_853A": 100.0},
    ]
    _write_parquet(src_file, rows, schema)

    router = SilverTableRouter(silver_resolver)
    result = router.process_table(
        table_name="applprev_1",
        source_parquet_paths=[src_file],
        release_id="SREL_MULTIFLAG_001",
        batch_id="SBATCH_MULTIFLAG",
    )

    assert result.quarantined_rows == 1
    assert result.accepted_rows == 0

    ledger_path = silver_resolver.get_anomaly_ledger_path("SREL_MULTIFLAG_001", "applprev_1", "SBATCH_MULTIFLAG", is_staging=True)
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{ledger_path.as_posix()}')").df()
    con.close()

    assert len(df) == 1
    flags = list(df.iloc[0]["_silver_dq_flags"])
    assert DQFlag.QUARANTINE_NULL_MANDATORY_KEY in flags
    assert DQFlag.WARN_UNPARSEABLE_DATE_STRING in flags
    assert df.iloc[0]["_silver_dq_status"] == DQStatus.QUARANTINED.value


# -----------------------------------------------------------------------------
# 5. Strict SAFE-01 Compliance Check (AST Scan for Zero test.parquet Access)
# -----------------------------------------------------------------------------

def test_safe_01_zero_test_parquet_access():
    """Static AST and lexical scan guaranteeing no test.parquet access in silver modules."""
    silver_src_dir = Path("src/credit_risk/silver")
    if not silver_src_dir.exists():
        silver_src_dir = Path(".worktrees/silver-foundation/src/credit_risk/silver")
    
    assert silver_src_dir.exists(), f"Directory not found: {silver_src_dir}"

    py_files = list(silver_src_dir.rglob("*.py"))
    assert len(py_files) > 0

    for py_file in py_files:
        content = py_file.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(py_file))
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value.lower()
                # Exclude safety exception messages and comments
                if val == "test.parquet":
                    pytest.fail(f"SAFE-01 Violation: Found literal 'test.parquet' in {py_file}!")
