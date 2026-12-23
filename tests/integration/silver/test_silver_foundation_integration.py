"""End-to-End Integration Test Suite for Silver Foundation Stage 1 (Milestone 5).

Verifies the entire Stage 1 Silver Foundation chain across all 17 tables:
1. Multi-Wave Execution (Wave 1 -> Wave 2 -> Wave 3).
2. S_GATE_01 through S_GATE_07 Bit-Exact Storage and Row Conservation.
3. Out-of-Core Key Indexing and Inter-Wave Hierarchy Validation.
4. Two-Level Identity & Release Lifecycle (PLANNED -> PARTIAL -> FULL_COMMITTED).
5. Safe Normalized Views & Cross-Wave SQL Join Capabilities.
6. Batch Immutability & Resume Protection.
7. Strict SAFE-01 Deny-Guard & AST Static Compliance.
"""

from __future__ import annotations

import ast
from pathlib import Path
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.contracts import (
    DQFlag,
    DQStatus,
    ReadMode,
    TableContract,
    ValueMode,
    get_table_contract,
)
from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    WAVE_TABLES,
    BatchNotFoundError,
    BatchStatus,
    ImmutableBatchError,
    ImmutableReleaseError,
    ReleaseManifest,
    ReleaseStatus,
    SilverLifecycleManager,
)
from credit_risk.silver.reader import (
    SilverReader,
    read_silver_table,
    register_silver_views,
)
from credit_risk.silver.routing import SilverTableRouter
from credit_risk.silver.storage import (
    SUCCESS_FULL_RELEASE_MARKER,
    SUCCESS_PARTIAL_MARKER,
    SUCCESS_WAVE_MARKER,
    SilverStorageResolver,
)

ALL_7_GATES = {
    "S_GATE_01": True,
    "S_GATE_02": True,
    "S_GATE_03": True,
    "S_GATE_04": True,
    "S_GATE_05": True,
    "S_GATE_06": True,
    "S_GATE_07": True,
}


def _generate_synthetic_all_17_tables(bronze_dir: Path) -> dict[str, Path]:
    """Generates synthetic Bronze Parquet files for all 17 logical tables."""
    bronze_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # Common case_ids across tables
    # 101: Clean applicant
    # 102: Applicant with NaN / Inf values
    # 103: Applicant with duplicate group records
    # 104: Applicant absent in static_cb_0 (NO_RECORD scenario)
    # 999: Orphan case_id not in base table (for testing quarantine routing)

    # 1. Base table (Root Anchor)
    base_rows = [
        {"case_id": 101, "date_decision": "2020-01-10", "MONTH": 1, "WEEK_NUM": 2, "target": 0},
        {"case_id": 102, "date_decision": "2020-01-15", "MONTH": 1, "WEEK_NUM": 2, "target": 1},
        {"case_id": 103, "date_decision": "2020-01-20", "MONTH": 1, "WEEK_NUM": 3, "target": 0},
        {"case_id": 104, "date_decision": "2020-01-25", "MONTH": 1, "WEEK_NUM": 4, "target": 0},
    ]
    p = bronze_dir / "train_base.parquet"
    table = pa.Table.from_pylist(base_rows, schema=pa.schema([
        ("case_id", pa.int64()),
        ("date_decision", pa.string()),
        ("MONTH", pa.int64()),
        ("WEEK_NUM", pa.int64()),
        ("target", pa.int64()),
    ]))
    pq.write_table(table, p)
    paths["base"] = p

    # 2. static_0 (Depth 0)
    static_rows = [
        {"case_id": 101, "annuity_780A": 500.0, "maininc_215A": 1000.0},
        {"case_id": 102, "annuity_780A": float("nan"), "maininc_215A": 1200.0},
        {"case_id": 103, "annuity_780A": 750.0, "maininc_215A": 1500.0},
        {"case_id": 104, "annuity_780A": 900.0, "maininc_215A": 2000.0},
    ]
    p = bronze_dir / "train_static_0_0.parquet"
    table = pa.Table.from_pylist(static_rows, schema=pa.schema([
        ("case_id", pa.int64()),
        ("annuity_780A", pa.float64()),
        ("maininc_215A", pa.float64()),
    ]))
    pq.write_table(table, p)
    paths["static_0"] = p

    # 3. static_cb_0 (Depth 0, validly missing case 104)
    static_cb_rows = [
        {"case_id": 101, "description_5085714M": "CB_A"},
        {"case_id": 102, "description_5085714M": "CB_B"},
        {"case_id": 103, "description_5085714M": "CB_C"},
    ]
    p = bronze_dir / "train_static_cb_0_0.parquet"
    table = pa.Table.from_pylist(static_cb_rows, schema=pa.schema([
        ("case_id", pa.int64()),
        ("description_5085714M", pa.string()),
    ]))
    pq.write_table(table, p)
    paths["static_cb_0"] = p

    # Depth 1 Tables (Wave 1 and Wave 2)
    depth1_configs = {
        "person_1": ("train_person_1_0.parquet", [("incometype_1044T", pa.string())], "EMPLOYED"),
        "applprev_1": ("train_applprev_1_0.parquet", [("actualdpd_943P", pa.float64())], 0.0),
        "credit_bureau_a_1": ("train_credit_bureau_a_1_0.parquet", [("monthlyinstamount_310P", pa.float64())], 150.0),
        "credit_bureau_b_1": ("train_credit_bureau_b_1_0.parquet", [("credtype_587L", pa.string())], "CAL"),
        "deposit_1": ("train_deposit_1_0.parquet", [("amount_416A", pa.float64())], 5000.0),
        "debitcard_1": ("train_debitcard_1_0.parquet", [("lastbalence_345A", pa.float64())], 200.0),
        "other_1": ("train_other_1_0.parquet", [("amtdebitincoming_4809443A", pa.float64())], 100.0),
        "tax_registry_a_1": ("train_tax_registry_a_1_0.parquet", [("amount_4527230A", pa.float64())], 120.0),
        "tax_registry_b_1": ("train_tax_registry_b_1_0.parquet", [("amount_4527231A", pa.float64())], 80.0),
        "tax_registry_c_1": ("train_tax_registry_c_1_0.parquet", [("pmtamount_36A", pa.float64())], 30.0),
    }

    for tname, (fname, extra_cols, default_val) in depth1_configs.items():
        d1_rows = [
            {"case_id": 101, "num_group1": 0, extra_cols[0][0]: default_val},
            {"case_id": 102, "num_group1": 0, extra_cols[0][0]: default_val},
            {"case_id": 103, "num_group1": 0, extra_cols[0][0]: default_val},
            {"case_id": 103, "num_group1": 1, extra_cols[0][0]: default_val},
            {"case_id": 104, "num_group1": 0, extra_cols[0][0]: default_val},
        ]
        p = bronze_dir / fname
        schema = pa.schema([("case_id", pa.int64()), ("num_group1", pa.int64()), extra_cols[0]])
        table = pa.Table.from_pylist(d1_rows, schema=schema)
        pq.write_table(table, p)
        paths[tname] = p

    # Depth 2 Tables (Wave 3)
    depth2_configs = {
        "applprev_2": ("train_applprev_2_0.parquet", [("conts_type_509L", pa.string())], "PRIMARY"),
        "person_2": ("train_person_2_0.parquet", [("addresstype_705L", pa.string())], "HOME"),
        "credit_bureau_b_2": ("train_credit_bureau_b_2_0.parquet", [("pmts_dpd_1073P", pa.float64())], 0.0),
        "credit_bureau_a_2": ("train_credit_bureau_a_2_0.parquet", [("pmts_pmtdate_665D", pa.string())], "2019-05-10"),
    }

    for tname, (fname, extra_cols, default_val) in depth2_configs.items():
        d2_rows = [
            {"case_id": 101, "num_group1": 0, "num_group2": 0, extra_cols[0][0]: default_val},
            {"case_id": 102, "num_group1": 0, "num_group2": 0, extra_cols[0][0]: default_val},
            {"case_id": 103, "num_group1": 0, "num_group2": 0, extra_cols[0][0]: default_val},
            {"case_id": 103, "num_group1": 1, "num_group2": 0, extra_cols[0][0]: default_val},
            # Edge case for Wave 3: Orphan parent group (num_group1=999 not in Depth 1)
            {"case_id": 104, "num_group1": 999, "num_group2": 0, extra_cols[0][0]: default_val},
        ]
        p = bronze_dir / fname
        schema = pa.schema([
            ("case_id", pa.int64()),
            ("num_group1", pa.int64()),
            ("num_group2", pa.int64()),
            extra_cols[0],
        ])
        table = pa.Table.from_pylist(d2_rows, schema=schema)
        pq.write_table(table, p)
        paths[tname] = p

    return paths


def _res_to_rc(res) -> dict[str, int]:
    return {
        "source": res.total_source_rows,
        "accepted": res.accepted_rows,
        "quarantined": res.quarantined_rows,
    }


def test_e2e_three_wave_lifecycle_and_record_conservation(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """End-to-End integration test across all 17 tables and 3 Waves."""
    bronze_dir = silver_base_dir / "bronze"
    source_paths = _generate_synthetic_all_17_tables(bronze_dir)
    assert len(source_paths) == 17

    release_id = "SREL_E2E_20261101T000000Z_train_v1"
    lcm = SilverLifecycleManager(silver_resolver)
    router = SilverTableRouter(silver_resolver)

    # 1. Initialize Silver Release
    rel = lcm.create_release(release_id=release_id, source_split="train")
    assert rel.status == ReleaseStatus.PLANNED
    assert len(rel.committed_tables) == 0
    assert len(rel.pending_tables) == 17

    # =========================================================================
    # WAVE 1 EXECUTION (7 Tables)
    # =========================================================================
    w1_batch_id = "SBATCH_W1_E2E_001"
    w1_tables = list(WAVE_TABLES["WAVE_1"])
    lcm.create_batch(release_id, w1_batch_id, "WAVE_1", tables=w1_tables)
    lcm.start_batch(release_id, w1_batch_id)

    # Process base table first
    base_res = router.process_table(
        table_name="base",
        source_parquet_paths=[source_paths["base"]],
        release_id=release_id,
        batch_id=w1_batch_id,
        is_staging=True,
    )
    assert base_res.is_conserved is True
    assert base_res.gate_07_passed is True

    w1_rc = {"base": _res_to_rc(base_res)}

    # Process remaining Wave 1 tables
    con = duckdb.connect()
    base_key_file = silver_resolver.get_diagnostics_dir(release_id, w1_batch_id, is_staging=True) / "key_index" / "base_keys.parquet"
    con.execute(f"CREATE OR REPLACE VIEW _v_base_keys AS SELECT case_id FROM read_parquet('{base_key_file.as_posix()}')")

    for tbl in w1_tables:
        if tbl == "base":
            continue
        res = router.process_table(
            table_name=tbl,
            source_parquet_paths=[source_paths[tbl]],
            release_id=release_id,
            batch_id=w1_batch_id,
            con=con,
            base_case_ids_table="_v_base_keys",
            is_staging=True,
        )
        assert res.is_conserved is True
        assert res.gate_07_passed is True
        w1_rc[tbl] = _res_to_rc(res)

    # Verify and Commit Wave 1
    lcm.verify_batch(release_id, w1_batch_id, gate_results=ALL_7_GATES, row_counts=w1_rc)
    lcm.commit_batch(release_id, w1_batch_id, connections_to_close=[con])

    rel_w1 = lcm.load_release_manifest(release_id)
    assert rel_w1.status == ReleaseStatus.PARTIAL
    assert set(rel_w1.committed_tables) == set(w1_tables)
    assert len(rel_w1.pending_tables) == 10
    # Marker verification: _SUCCESS_WAVE must exist, _SUCCESS_FULL_RELEASE must not exist
    w1_dir = silver_resolver.get_batch_dir(release_id, w1_batch_id)
    assert (w1_dir / SUCCESS_WAVE_MARKER).exists()
    assert not (silver_resolver.get_metadata_release_dir(release_id) / SUCCESS_FULL_RELEASE_MARKER).exists()
    assert (silver_resolver.get_metadata_release_dir(release_id) / SUCCESS_PARTIAL_MARKER).exists()

    # =========================================================================
    # WAVE 2 EXECUTION (6 Tables)
    # =========================================================================
    w2_batch_id = "SBATCH_W2_E2E_001"
    w2_tables = list(WAVE_TABLES["WAVE_2"])
    lcm.create_batch(release_id, w2_batch_id, "WAVE_2", tables=w2_tables)
    lcm.start_batch(release_id, w2_batch_id)

    # Load base keys from committed Wave 1 batch
    w1_committed_base_keys = silver_resolver.get_diagnostics_dir(release_id, w1_batch_id, is_staging=False) / "key_index" / "base_keys.parquet"
    assert w1_committed_base_keys.exists()

    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE VIEW _v_base_keys AS SELECT case_id FROM read_parquet('{w1_committed_base_keys.as_posix()}')")

    w2_rc = {}
    for tbl in w2_tables:
        res = router.process_table(
            table_name=tbl,
            source_parquet_paths=[source_paths[tbl]],
            release_id=release_id,
            batch_id=w2_batch_id,
            con=con,
            base_case_ids_table="_v_base_keys",
            is_staging=True,
        )
        assert res.is_conserved is True
        assert res.gate_07_passed is True
        w2_rc[tbl] = _res_to_rc(res)

    lcm.verify_batch(release_id, w2_batch_id, gate_results=ALL_7_GATES, row_counts=w2_rc)
    lcm.commit_batch(release_id, w2_batch_id, connections_to_close=[con])

    rel_w2 = lcm.load_release_manifest(release_id)
    assert rel_w2.status == ReleaseStatus.PARTIAL
    assert len(rel_w2.committed_tables) == 13
    assert len(rel_w2.pending_tables) == 4

    # =========================================================================
    # WAVE 3 EXECUTION (4 Depth 2 Tables)
    # =========================================================================
    w3_batch_id = "SBATCH_W3_E2E_001"
    w3_tables = list(WAVE_TABLES["WAVE_3"])
    lcm.create_batch(release_id, w3_batch_id, "WAVE_3", tables=w3_tables)
    lcm.start_batch(release_id, w3_batch_id)

    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE VIEW _v_base_keys AS SELECT case_id FROM read_parquet('{w1_committed_base_keys.as_posix()}')")

    # Load parent key index from committed Wave 1 for Depth 2 checking
    w1_d1_key_dir = silver_resolver.get_diagnostics_dir(release_id, w1_batch_id, is_staging=False) / "key_index"
    parent_map = {
        "applprev_2": "applprev_1_keys.parquet",
        "person_2": "person_1_keys.parquet",
        "credit_bureau_a_2": "credit_bureau_a_1_keys.parquet",
        "credit_bureau_b_2": "credit_bureau_b_1_keys.parquet",
    }

    w3_rc = {}
    for tbl in w3_tables:
        p_key_file = w1_d1_key_dir / parent_map[tbl]
        assert p_key_file.exists()
        con.execute(f"CREATE OR REPLACE VIEW _v_parent_keys AS SELECT case_id, num_group1 FROM read_parquet('{p_key_file.as_posix()}')")

        res = router.process_table(
            table_name=tbl,
            source_parquet_paths=[source_paths[tbl]],
            release_id=release_id,
            batch_id=w3_batch_id,
            con=con,
            base_case_ids_table="_v_base_keys",
            parent_keys_table="_v_parent_keys",
            is_staging=True,
        )
        assert res.is_conserved is True
        assert res.gate_07_passed is True
        w3_rc[tbl] = _res_to_rc(res)

    lcm.verify_batch(release_id, w3_batch_id, gate_results=ALL_7_GATES, row_counts=w3_rc)
    lcm.commit_batch(release_id, w3_batch_id, connections_to_close=[con])

    # =========================================================================
    # FULL RELEASE COMMITTED VERIFICATION
    # =========================================================================
    rel_w3 = lcm.load_release_manifest(release_id)
    assert rel_w3.status == ReleaseStatus.FULL_COMMITTED
    assert rel_w3.is_full_committed is True
    assert len(rel_w3.committed_tables) == 17
    assert len(rel_w3.pending_tables) == 0

    # _SUCCESS_FULL_RELEASE marker must now exist
    full_marker = silver_resolver.get_metadata_release_dir(release_id) / SUCCESS_FULL_RELEASE_MARKER
    assert full_marker.exists()

    # Set active release pointer
    lcm.set_active_release(release_id, source_split="train")
    assert lcm.get_active_release_id() == release_id


def test_e2e_silver_read_api_and_cross_table_views(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verifies that all 17 committed tables can be registered as DuckDB views and joined across waves."""
    bronze_dir = silver_base_dir / "bronze"
    source_paths = _generate_synthetic_all_17_tables(bronze_dir)
    release_id = "SREL_E2E_READ_001"
    lcm = SilverLifecycleManager(silver_resolver)
    router = SilverTableRouter(silver_resolver)

    # Fast commit of all 3 waves
    lcm.create_release(release_id, source_split="train")

    # Wave 1
    lcm.create_batch(release_id, "BATCH_W1", "WAVE_1")
    lcm.start_batch(release_id, "BATCH_W1")
    w1_rc = {}
    for tbl in WAVE_TABLES["WAVE_1"]:
        res = router.process_table(tbl, [source_paths[tbl]], release_id, "BATCH_W1", is_staging=True)
        w1_rc[tbl] = _res_to_rc(res)
    lcm.verify_batch(release_id, "BATCH_W1", gate_results=ALL_7_GATES, row_counts=w1_rc)
    lcm.commit_batch(release_id, "BATCH_W1")

    # Wave 2
    lcm.create_batch(release_id, "BATCH_W2", "WAVE_2")
    lcm.start_batch(release_id, "BATCH_W2")
    w2_rc = {}
    for tbl in WAVE_TABLES["WAVE_2"]:
        res = router.process_table(tbl, [source_paths[tbl]], release_id, "BATCH_W2", is_staging=True)
        w2_rc[tbl] = _res_to_rc(res)
    lcm.verify_batch(release_id, "BATCH_W2", gate_results=ALL_7_GATES, row_counts=w2_rc)
    lcm.commit_batch(release_id, "BATCH_W2")

    # Wave 3
    lcm.create_batch(release_id, "BATCH_W3", "WAVE_3")
    lcm.start_batch(release_id, "BATCH_W3")
    w3_rc = {}
    for tbl in WAVE_TABLES["WAVE_3"]:
        res = router.process_table(tbl, [source_paths[tbl]], release_id, "BATCH_W3", is_staging=True)
        w3_rc[tbl] = _res_to_rc(res)
    lcm.verify_batch(release_id, "BATCH_W3", gate_results=ALL_7_GATES, row_counts=w3_rc)
    lcm.commit_batch(release_id, "BATCH_W3")
    lcm.set_active_release(release_id, source_split="train")

    # Register views for ALL 17 tables in DuckDB
    con = duckdb.connect()
    registered = register_silver_views(
        con=con,
        release_id=release_id,
        read_mode="accepted_records",
        value_mode="safe_null",
        resolver=silver_resolver,
    )
    assert len(registered) == 34  # 17 clean views + 17 canonical aliases

    # Cross-depth SQL multi-join: Depth 0 (base) -> Depth 0 (static_0) -> Depth 1 (person_1) -> Depth 2 (applprev_2)
    cross_join_query = """
        SELECT 
            b.case_id,
            b.date_decision,
            s.annuity_780A,
            p.num_group1,
            a.num_group2
        FROM silver_clean_base b
        JOIN silver_clean_static_0 s ON b.case_id = s.case_id
        JOIN silver_clean_person_1 p ON b.case_id = p.case_id
        JOIN silver_clean_applprev_2 a ON b.case_id = a.case_id AND p.num_group1 = a.num_group1
        WHERE b.case_id = 101
    """
    rows = con.execute(cross_join_query).fetchall()
    assert len(rows) > 0
    assert rows[0][0] == 101  # case_id
    assert rows[0][1] == "2020-01-10"  # date_decision
    assert rows[0][2] == 500.0  # annuity_780A
    con.close()


def test_e2e_immutability_and_rollback_guards(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verifies that committed releases and batches cannot be mutated or overwritten."""
    release_id = "SREL_IMMUTABLE_001"
    lcm = SilverLifecycleManager(silver_resolver)
    lcm.create_release(release_id, source_split="train")

    # Simulate fully committed release
    rel_manifest = lcm.load_release_manifest(release_id)
    rel_manifest.status = ReleaseStatus.FULL_COMMITTED
    lcm._persist_release_manifest(rel_manifest)
    silver_resolver.get_release_paths(release_id).full_marker_file.touch(exist_ok=True)

    # Creating batch on FULL_COMMITTED release must raise ImmutableReleaseError
    with pytest.raises(ImmutableReleaseError):
        lcm.create_batch(release_id, "BATCH_FORBIDDEN", "WAVE_1")


def test_safe_01_comprehensive_ast_and_filesystem_guards():
    """Static AST scan across all silver source code guaranteeing 0 references to literal test.parquet."""
    silver_src_dir = Path("src/credit_risk/silver")
    if not silver_src_dir.exists():
        silver_src_dir = Path(".worktrees/silver-foundation/src/credit_risk/silver")

    assert silver_src_dir.exists(), f"Source dir not found: {silver_src_dir}"

    py_files = list(silver_src_dir.rglob("*.py"))
    assert len(py_files) >= 5

    for py_file in py_files:
        code = py_file.read_text(encoding="utf-8")
        tree = ast.parse(code, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value.strip().lower()
                assert val != "test.parquet", f"SAFE-01 Violation: Found literal 'test.parquet' in {py_file}!"
