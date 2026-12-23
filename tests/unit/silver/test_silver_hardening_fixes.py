"""Adversarial tests for Silver layer hardening fixes:
1. lifecycle.py: out-of-core >100k row identity duplicate/NULL/partial-column checks.
2. validation.py: S_GATE_07 missing source column detection.
3. reader.py: fail-closed FULL_COMMITTED + marker + table_to_batch_map enforcement.
"""

from __future__ import annotations

from pathlib import Path
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.contracts import get_table_contract
from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    IncompleteSilverReleaseError,
    SilverLifecycleManager,
    WAVE_TABLES,
)
from credit_risk.silver.reader import read_silver_table
from credit_risk.silver.storage import SilverStorageResolver, TableNotCommittedError
from credit_risk.silver.validation import verify_gate_07_roundtrip


def _build_full_release_with_custom_base(
    lcm: SilverLifecycleManager,
    release_id: str,
    base_table: pa.Table,
) -> None:
    """Helper to build a 17-table release with a custom accepted 'base' parquet."""
    lcm.create_release(release_id=release_id, source_split="train")
    gate_results = {f"S_GATE_0{i}": True for i in range(1, 8)}

    for idx, wave in enumerate(("WAVE_1", "WAVE_2", "WAVE_3"), start=1):
        bid = f"SBATCH_ADV_W{idx}"
        tables = list(WAVE_TABLES[wave])
        lcm.create_batch(release_id=release_id, batch_id=bid, wave_name=wave, tables=tables)
        lcm.start_batch(release_id=release_id, batch_id=bid)

        row_counts: dict[str, dict[str, int]] = {}
        for tbl in tables:
            tbl_dir = lcm.resolver.get_table_dir(release_id, tbl, batch_id=bid, is_staging=True)
            tbl_dir.mkdir(parents=True, exist_ok=True)
            if tbl == "base":
                pq.write_table(base_table, tbl_dir / "data.parquet")
                n = base_table.num_rows
                row_counts[tbl] = {"source": n, "accepted": n, "quarantined": 0}
            else:
                t = pa.Table.from_pydict(
                    {
                        "case_id": [1, 2],
                        "_silver_source_shard": [f"{tbl}_0.parquet", f"{tbl}_0.parquet"],
                        "_silver_file_row_number": [0, 1],
                    },
                    schema=pa.schema([
                        ("case_id", pa.int64()),
                        ("_silver_source_shard", pa.string()),
                        ("_silver_file_row_number", pa.int64()),
                    ]),
                )
                pq.write_table(t, tbl_dir / "data.parquet")
                row_counts[tbl] = {"source": 2, "accepted": 2, "quarantined": 0}

        lcm.verify_batch(release_id=release_id, batch_id=bid, gate_results=gate_results, row_counts=row_counts)
        lcm.commit_batch(release_id=release_id, batch_id=bid)


def test_lifecycle_catches_duplicate_identity_above_100k_rows(silver_resolver: SilverStorageResolver) -> None:
    """Bug 1a: Duplicate source-row identity in accepted file > 100,000 rows MUST fail."""
    lcm = SilverLifecycleManager(silver_resolver)
    rel_id = "SREL_ADV_DUP_105K"
    n_rows = 105_000
    row_nums = list(range(n_rows))
    row_nums[-1] = 42  # Inject duplicate at row 104,999

    base_t = pa.Table.from_pydict(
        {
            "case_id": list(range(n_rows)),
            "target": [0] * n_rows,
            "_silver_source_shard": ["base_0.parquet"] * n_rows,
            "_silver_file_row_number": row_nums,
        },
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("target", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
        ]),
    )
    with pytest.raises(IncompleteSilverReleaseError, match="accepted duplicate row identity"):
        _build_full_release_with_custom_base(lcm, rel_id, base_t)


def test_lifecycle_catches_null_lineage_identity_in_accepted(silver_resolver: SilverStorageResolver) -> None:
    """Bug 1b: NULL _silver_source_shard or _silver_file_row_number in accepted file MUST fail."""
    lcm = SilverLifecycleManager(silver_resolver)
    rel_id = "SREL_ADV_NULL_IDENT"
    base_t = pa.Table.from_pydict(
        {
            "case_id": [1, 2],
            "target": [0, 1],
            "_silver_source_shard": ["base_0.parquet", None],
            "_silver_file_row_number": [0, 1],
        },
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("target", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
        ]),
    )
    with pytest.raises(IncompleteSilverReleaseError, match="contains NULL row identity"):
        _build_full_release_with_custom_base(lcm, rel_id, base_t)


def test_lifecycle_catches_partial_lineage_columns_in_accepted(silver_resolver: SilverStorageResolver) -> None:
    """Bug 1c: Having _silver_source_shard without _silver_file_row_number MUST fail."""
    lcm = SilverLifecycleManager(silver_resolver)
    rel_id = "SREL_ADV_PARTIAL_IDENT"
    base_t = pa.Table.from_pydict(
        {
            "case_id": [1, 2],
            "target": [0, 1],
            "_silver_source_shard": ["base_0.parquet", "base_0.parquet"],
        },
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("target", pa.int64()),
            ("_silver_source_shard", pa.string()),
        ]),
    )
    with pytest.raises(IncompleteSilverReleaseError, match="incomplete source-row identity columns"):
        _build_full_release_with_custom_base(lcm, rel_id, base_t)


def test_s_gate_07_rejects_dropped_source_column() -> None:
    """Bug 2: S_GATE_07 MUST fail if a source column is dropped in Silver output."""
    con = duckdb.connect()
    try:
        con.execute("""
            CREATE TABLE _src AS
            SELECT 1001::BIGINT AS case_id,
                   's0.parquet' AS _silver_source_shard,
                   0::BIGINT AS _silver_file_row_number,
                   10.5::DOUBLE AS col_keep,
                   99.9::DOUBLE AS col_dropped
        """)
        con.execute("""
            CREATE TABLE _tgt AS
            SELECT 1001::BIGINT AS case_id,
                   's0.parquet' AS _silver_source_shard,
                   0::BIGINT AS _silver_file_row_number,
                   10.5::DOUBLE AS col_keep
        """)
        contract = get_table_contract("static_0")
        passed, mismatches = verify_gate_07_roundtrip(con, "_src", "_tgt", contract)
        assert passed is False
        assert mismatches == 1
    finally:
        con.close()


def test_reader_blocks_partial_release_by_default(silver_resolver: SilverStorageResolver, silver_base_dir: Path) -> None:
    """Bug 3a: read_silver_table MUST block PARTIAL releases by default (require_full_release=True)."""
    lcm = SilverLifecycleManager(silver_resolver)
    rel_id = "SREL_ADV_PARTIAL"
    bid = "SBATCH_ADV_W1"
    lcm.create_release(release_id=rel_id, source_split="train")
    lcm.create_batch(release_id=rel_id, batch_id=bid, wave_name="WAVE_1", tables=["base"])
    lcm.start_batch(release_id=rel_id, batch_id=bid)

    tbl_dir = silver_resolver.get_table_dir(rel_id, "base", batch_id=bid, is_staging=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pydict(
        {"case_id": [1], "target": [0], "_silver_source_shard": ["b.parquet"], "_silver_file_row_number": [0]},
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("target", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
        ]),
    )
    pq.write_table(t, tbl_dir / "data.parquet")
    gate_results = {f"S_GATE_0{i}": True for i in range(1, 8)}
    lcm.verify_batch(release_id=rel_id, batch_id=bid, gate_results=gate_results, row_counts={"base": {"source": 1, "accepted": 1, "quarantined": 0}})
    lcm.commit_batch(release_id=rel_id, batch_id=bid)

    with pytest.raises(IncompleteSilverReleaseError):
        read_silver_table("base", release_id=rel_id, resolver=silver_resolver)

    # Explicit opt-out works
    rel = read_silver_table("base", release_id=rel_id, require_full_release=False, resolver=silver_resolver)
    assert len(rel.df()) == 1


def test_reader_blocks_missing_full_marker_and_mismatched_batch_id(silver_resolver: SilverStorageResolver) -> None:
    """Bug 3b & 3c: read_silver_table MUST verify _SUCCESS_FULL_RELEASE marker and table_to_batch_map."""
    lcm = SilverLifecycleManager(silver_resolver)
    rel_id = "SREL_ADV_FULL_OK"
    base_t = pa.Table.from_pydict(
        {"case_id": [1, 2], "target": [0, 1], "_silver_source_shard": ["b.parquet", "b.parquet"], "_silver_file_row_number": [0, 1]},
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("target", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
        ]),
    )
    _build_full_release_with_custom_base(lcm, rel_id, base_t)

    # Works when full marker exists and batch_id matches or omitted
    rel = read_silver_table("base", release_id=rel_id, resolver=silver_resolver)
    assert len(rel.df()) == 2

    # Mismatched batch_id MUST be rejected even on FULL_COMMITTED release
    with pytest.raises(TableNotCommittedError, match="does not match committed batch"):
        read_silver_table("base", release_id=rel_id, batch_id="SBATCH_FAKE_999", resolver=silver_resolver)

    # Missing _SUCCESS_FULL_RELEASE marker MUST be rejected
    marker_file = silver_resolver.get_release_paths(rel_id).full_marker_file
    marker_file.unlink()
    with pytest.raises(IncompleteSilverReleaseError, match="_SUCCESS_FULL_RELEASE.*is missing|missing required full-release marker"):
        read_silver_table("base", release_id=rel_id, resolver=silver_resolver)


def test_gate_06_rejects_accepted_file_missing_both_identity_columns_when_quarantine_empty(
    silver_resolver: SilverStorageResolver,
) -> None:
    """Bug 4: Accepted file with num_rows > 0 missing BOTH identity columns MUST fail even when quarantine is empty."""
    lcm = SilverLifecycleManager(silver_resolver)
    base_no_id = pa.Table.from_pydict(
        {"case_id": [1, 2], "target": [0, 1]},
        schema=pa.schema([("case_id", pa.int64()), ("target", pa.int64())]),
    )
    with pytest.raises(IncompleteSilverReleaseError, match="missing required source-row identity columns"):
        _build_full_release_with_custom_base(lcm, "SREL_ADV_NO_BOTH_IDS", base_no_id)


def test_reader_blocks_missing_or_truncated_static_cb_0_payload(
    silver_resolver: SilverStorageResolver,
) -> None:
    """Bug 5: read_silver_table MUST fail closed when static_cb_0 committed payload is missing or row-mismatched."""
    lcm = SilverLifecycleManager(silver_resolver)
    rel_id = "SREL_ADV_STATIC_CB_MISSING"
    base_t = pa.Table.from_pydict(
        {"case_id": [1, 2], "target": [0, 1], "_silver_source_shard": ["b.parquet", "b.parquet"], "_silver_file_row_number": [0, 1]},
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("target", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
        ]),
    )
    _build_full_release_with_custom_base(lcm, rel_id, base_t)

    # Verify static_cb_0 is readable initially (2 rows from helper)
    rel = read_silver_table("static_cb_0", release_id=rel_id, resolver=silver_resolver)
    assert len(rel.df()) == 2

    # Case A: Corrupt/truncate static_cb_0 payload to 1 row while manifest expects 2
    w1_bid = lcm.get_table_batch_id(rel_id, "static_cb_0")
    cb_dir = silver_resolver.get_table_dir(rel_id, "static_cb_0", batch_id=w1_bid, is_staging=False)
    cb_file = cb_dir / "data.parquet"
    pq.write_table(
        pa.Table.from_pydict(
            {"case_id": [1], "_silver_source_shard": ["s.parquet"], "_silver_file_row_number": [0]},
            schema=pa.schema([("case_id", pa.int64()), ("_silver_source_shard", pa.string()), ("_silver_file_row_number", pa.int64())]),
        ),
        cb_file,
    )
    with pytest.raises(IncompleteSilverReleaseError, match="Physical row count mismatch"):
        read_silver_table("static_cb_0", release_id=rel_id, resolver=silver_resolver)

    # Case B: Delete static_cb_0 payload completely -> MUST NOT silently return empty table
    cb_file.unlink()
    with pytest.raises(FileNotFoundError, match="Missing committed payload"):
        read_silver_table("static_cb_0", release_id=rel_id, resolver=silver_resolver)
