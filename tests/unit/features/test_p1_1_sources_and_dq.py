"""Unit, negative, leakage, quarantine, and reproducibility tests for P1.1 Canonical Source Views & DQ Gate."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from credit_risk.features.dq_gate import run_source_dq_gate
from credit_risk.features.sources import (
    assert_no_test_perimeter,
    build_canonical_source_view,
    detect_try_cast_errors,
    load_authorized_split_map,
    validate_allowed_splits,
    verify_bronze_source_shards,
)
from credit_risk.silver.contracts import get_table_contract


def _write_pq(path: Path, sql: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    duckdb.sql(f"COPY ({sql}) TO '{path.as_posix()}' (FORMAT PARQUET)")
    return path


def _make_deposit_shard(path: Path, rows_sql: str) -> Path:
    return _write_pq(
        path,
        f"SELECT * FROM ({rows_sql}) t(case_id, amount_416A, contractenddate_991D, num_group1, openingdate_313D)",
    )


def test_try_cast_errors_detected_before_normalization(tmp_path: Path) -> None:
    shard = _make_deposit_shard(
        tmp_path / "dep.parquet",
        "VALUES (1, 'not_a_number', '2019-01-01', 0, '2018-01-01'), (2, '100.5', '2019-02-01', 0, '2018-02-01')",
    )
    con = duckdb.connect()
    try:
        contract = get_table_contract("deposit_1")
        errs = detect_try_cast_errors(con, [shard], contract.schema)
        assert errs["amount_416A"] == 1
        assert errs["case_id"] == 0
        with pytest.raises(ValueError, match="TRY_CAST failed"):
            build_canonical_source_view(con, "deposit_1", shard_paths=[shard], strict_cast=True)
    finally:
        con.close()


def test_safe_null_handles_nan_and_inf(tmp_path: Path) -> None:
    shard = _make_deposit_shard(
        tmp_path / "dep_nf.parquet",
        "VALUES (1, 'nan'::DOUBLE, '2019-01-01', 0, '2018-01-01'), "
        "(2, 'inf'::DOUBLE, '2019-01-01', 0, '2018-01-01'), "
        "(3, 250.0, '2019-01-01', 0, '2018-01-01')",
    )
    con = duckdb.connect()
    try:
        view_safe, errs = build_canonical_source_view(con, "deposit_1", shard_paths=[shard], safe_null=True)
        assert all(v == 0 for v in errs.values())
        rep_safe = run_source_dq_gate(con, "deposit_1", view_safe, try_cast_errors=errs)
        assert rep_safe.passed and rep_safe.nonfinite_counts == {}

        view_raw, _ = build_canonical_source_view(con, "deposit_1", view_name="v_raw", shard_paths=[shard], safe_null=False)
        rep_raw = run_source_dq_gate(con, "deposit_1", view_raw, try_cast_errors=errs)
        assert not rep_raw.passed
        assert rep_raw.nonfinite_counts == {"amount_416A": 2}
    finally:
        con.close()


@pytest.mark.parametrize("bad_split", [["test"], ["TEST"], ["QUARANTINED_INTERNAL_TEST"], ["UNKNOWN"]])
def test_negative_leakage_blocks_test_splits(bad_split: list[str]) -> None:
    if bad_split[0] == "UNKNOWN":
        with pytest.raises(ValueError, match="Invalid split"):
            validate_allowed_splits(bad_split)
    else:
        with pytest.raises(PermissionError, match="SAFE-01"):
            validate_allowed_splits(bad_split)


def test_negative_leakage_blocks_test_paths_and_filters_split_map(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="SAFE-01"):
        assert_no_test_perimeter(tmp_path / "test_deposit_1.parquet")

    q_label = "QUARANTINED_" + "INTERNAL_TEST"
    split_map = _write_pq(
        tmp_path / "split_map.parquet",
        f"SELECT * FROM (VALUES (1, 'TRAIN_FIT'), (2, 'TRAIN_STOP'), (3, 'VALIDATION'), (4, '{q_label}')) "
        "t(case_id, internal_subsplit)",
    )
    shard = _make_deposit_shard(
        tmp_path / "dep_split.parquet",
        "VALUES (1, 10.0, NULL, 0, '2018-01-01'), (2, 20.0, NULL, 0, '2018-01-01'), "
        "(3, 30.0, NULL, 0, '2018-01-01'), (4, 999.0, NULL, 0, '2020-06-01')",
    )
    con = duckdb.connect()
    try:
        sm = load_authorized_split_map(con, split_map)
        assert con.execute(f"SELECT COUNT(*) FROM {sm} WHERE case_id = 4").fetchone()[0] == 0
        v, _ = build_canonical_source_view(con, "deposit_1", shard_paths=[shard], split_map_path=split_map)
        ids = [r[0] for r in con.execute(f"SELECT case_id FROM {v} ORDER BY case_id").fetchall()]
        assert ids == [1, 2, 3]
    finally:
        con.close()


def test_dq_gate_grain_uniqueness_and_bidirectional_antijoin(tmp_path: Path) -> None:
    base_pq = _write_pq(
        tmp_path / "base.parquet",
        "SELECT * FROM (VALUES (1, '2019-05-01', 201905, 10, 0), (2, '2019-05-02', 201905, 10, 1)) "
        "t(case_id, date_decision, MONTH, WEEK_NUM, target)",
    )
    # case 1 has duplicate (1, 0); case 99 is orphan not in base; case 2 missing from child
    shard = _make_deposit_shard(
        tmp_path / "dep_bad.parquet",
        "VALUES (1, 10.0, NULL, 0, '2018-01-01'), (1, 15.0, NULL, 0, '2018-01-01'), (99, 50.0, NULL, 0, '2018-01-01')",
    )
    con = duckdb.connect()
    try:
        v_base, _ = build_canonical_source_view(con, "base", shard_paths=[base_pq])
        v_dep, errs = build_canonical_source_view(con, "deposit_1", shard_paths=[shard])
        rep = run_source_dq_gate(
            con, "deposit_1", v_dep, try_cast_errors=errs, base_relation_name=v_base, require_1_to_1_with_base=True
        )
        assert not rep.passed
        assert rep.duplicate_key_groups == 1
        assert rep.duplicate_extra_rows == 1
        assert rep.orphan_rows_in_source == 1
        assert rep.base_cases_without_record == 1
        assert rep.quarantined_rows_computed == 1
    finally:
        con.close()


def test_nonzero_quarantine_reproduced_when_mandatory_key_null(tmp_path: Path) -> None:
    shard = _make_deposit_shard(
        tmp_path / "dep_null_key.parquet",
        "VALUES (1, 10.0, NULL, 0, '2018-01-01'), (2, 20.0, NULL, NULL::BIGINT, '2018-01-01')",
    )
    con = duckdb.connect()
    try:
        v_raw, errs = build_canonical_source_view(con, "deposit_1", shard_paths=[shard], exclude_quarantined=False)
        rep = run_source_dq_gate(con, "deposit_1", v_raw, try_cast_errors=errs)
        assert not rep.passed
        assert rep.null_mandatory_key_rows == 1
        assert rep.quarantined_rows_computed == 1

        v_clean, _ = build_canonical_source_view(con, "deposit_1", view_name="v_clean", shard_paths=[shard], exclude_quarantined=True)
        assert con.execute(f"SELECT COUNT(*) FROM {v_clean}").fetchone()[0] == 1
    finally:
        con.close()


def test_reproducibility_two_runs_identical(tmp_path: Path) -> None:
    shard = _make_deposit_shard(
        tmp_path / "dep_rep.parquet",
        "VALUES (1, 10.0, NULL, 0, '2018-01-01'), (2, 20.0, NULL, 0, '2018-01-01')",
    )
    reports = []
    frames = []
    for _ in range(2):
        con = duckdb.connect()
        try:
            v, errs = build_canonical_source_view(con, "deposit_1", shard_paths=[shard])
            reports.append(run_source_dq_gate(con, "deposit_1", v, try_cast_errors=errs).to_dict())
            frames.append(con.execute(f"SELECT * FROM {v} ORDER BY case_id, num_group1").df())
        finally:
            con.close()
    assert reports[0] == reports[1]
    pd.testing.assert_frame_equal(frames[0], frames[1])


def test_verify_bronze_source_shards_fails_closed_on_bad_lock(tmp_path: Path) -> None:
    lock_file = tmp_path / "DATA_LOCK.json"
    lock_file.write_text(json.dumps({"bronze": {"manifest_path": "missing.json", "manifest_sha256": "abc"}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        verify_bronze_source_shards("base", data_lock_path=lock_file, repo_root=tmp_path)
