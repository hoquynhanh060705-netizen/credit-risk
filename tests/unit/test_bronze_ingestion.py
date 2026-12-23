"""Unit tests for Bronze Ingestion discovery and validation."""
from __future__ import annotations

import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.ingestion.discovery import (
    SourceFileInfo,
    TABLE_CATALOG,
    discover_landing_sources,
    parse_source_filename,
)
from credit_risk.ingestion.validation import (
    compute_file_sha256,
    compute_schema_fingerprint,
    validate_parquet_file,
)


def create_parquet_fixture(path: Path, data: dict[str, list], schema=None) -> Path:
    table = pa.Table.from_pydict(data, schema=schema)
    pq.write_table(table, path)
    return path


def test_discovery_parses_all_table_types():
    assert parse_source_filename("train_base.parquet") == SourceFileInfo(
        filename="train_base.parquet",
        source_path=Path("train_base.parquet"),
        split="train",
        table_name="base",
        depth=0,
        partition=0,
        is_zip=False,
        inner_filename="train_base.parquet",
        destination_filename="train_base.parquet",
    )
    assert parse_source_filename("test_base.parquet") == SourceFileInfo(
        filename="test_base.parquet",
        source_path=Path("test_base.parquet"),
        split="test",
        table_name="base",
        depth=0,
        partition=0,
        is_zip=False,
        inner_filename="test_base.parquet",
        destination_filename="test_base.parquet",
    )
    assert parse_source_filename("train_static_0_1.parquet.zip") == SourceFileInfo(
        filename="train_static_0_1.parquet.zip",
        source_path=Path("train_static_0_1.parquet.zip"),
        split="train",
        table_name="static_0",
        depth=0,
        partition=1,
        is_zip=True,
        inner_filename="train_static_0_1.parquet",
        destination_filename="train_static_0_1.parquet",
    )
    assert parse_source_filename("train_credit_bureau_a_1_3.parquet") == SourceFileInfo(
        filename="train_credit_bureau_a_1_3.parquet",
        source_path=Path("train_credit_bureau_a_1_3.parquet"),
        split="train",
        table_name="credit_bureau_a_1",
        depth=1,
        partition=3,
        is_zip=False,
        inner_filename="train_credit_bureau_a_1_3.parquet",
        destination_filename="train_credit_bureau_a_1_3.parquet",
    )
    assert parse_source_filename("train_credit_bureau_a_2_10.parquet") == SourceFileInfo(
        filename="train_credit_bureau_a_2_10.parquet",
        source_path=Path("train_credit_bureau_a_2_10.parquet"),
        split="train",
        table_name="credit_bureau_a_2",
        depth=2,
        partition=10,
        is_zip=False,
        inner_filename="train_credit_bureau_a_2_10.parquet",
        destination_filename="train_credit_bureau_a_2_10.parquet",
    )
    assert parse_source_filename("invalid_file.csv") is None
    assert parse_source_filename("train_unknown_table_1.parquet") is None


def test_discover_landing_sources_filter_and_sort(tmp_path: Path):
    (tmp_path / "train_base.parquet").write_bytes(b"dummy")
    (tmp_path / "train_static_0_0.parquet").write_bytes(b"dummy")
    (tmp_path / "train_static_0_1.parquet.zip").write_bytes(b"dummy")
    (tmp_path / "test_base.parquet").write_bytes(b"dummy")
    (tmp_path / "random.txt").write_bytes(b"dummy")

    all_sources = discover_landing_sources(tmp_path)
    assert len(all_sources) == 4
    # Deterministic sorting
    assert [s.filename for s in all_sources] == [
        "test_base.parquet",
        "train_base.parquet",
        "train_static_0_0.parquet",
        "train_static_0_1.parquet.zip",
    ]

    filtered = discover_landing_sources(tmp_path, table_filter="base")
    assert len(filtered) == 2
    assert {s.filename for s in filtered} == {"train_base.parquet", "test_base.parquet"}


def test_validate_parquet_file_valid_and_schema_fingerprint(tmp_path: Path):
    path = tmp_path / "train_base.parquet"
    data = {
        "case_id": [1, 2, 3],
        "date_decision": ["2019-01-01", "2019-01-02", "2019-01-03"],
        "target": [0, 1, 0],
    }
    create_parquet_fixture(path, data)
    info = parse_source_filename("train_base.parquet")

    res = validate_parquet_file(path, expected_info=info)
    assert res.is_valid
    assert res.num_rows == 3
    assert res.num_columns == 3
    assert len(res.schema_fingerprint) == 64
    assert res.error is None


def test_validate_parquet_file_empty_and_corrupt(tmp_path: Path):
    empty = tmp_path / "empty.parquet"
    empty.write_bytes(b"")
    res_empty = validate_parquet_file(empty)
    assert not res_empty.is_valid
    assert "empty" in res_empty.error.lower()

    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"NOT_A_PARQUET_FILE_HEADER_AND_FOOTER")
    res_corrupt = validate_parquet_file(corrupt)
    assert not res_corrupt.is_valid
    assert "parquet footer" in res_corrupt.error.lower()


def test_validate_parquet_file_depth_missing_key(tmp_path: Path):
    path = tmp_path / "train_applprev_1_0.parquet"
    # Missing 'num_group1' required for depth 1
    data = {"case_id": [1, 2], "val": [10.0, 20.0]}
    create_parquet_fixture(path, data)
    info = parse_source_filename("train_applprev_1_0.parquet")

    res = validate_parquet_file(path, expected_info=info)
    assert not res.is_valid
    assert "num_group1" in res.error


def test_validate_parquet_file_train_base_missing_target(tmp_path: Path):
    path = tmp_path / "train_base.parquet"
    # Missing 'target' in train_base
    data = {"case_id": [1, 2], "date_decision": ["2019-01-01", "2019-01-02"]}
    create_parquet_fixture(path, data)
    info = parse_source_filename("train_base.parquet")

    res = validate_parquet_file(path, expected_info=info)
    assert not res.is_valid
    assert "target" in res.error
