"""Test-first reproduction tests for H04, H05, M01, M02, M03, M04, M05."""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.common.storage import StorageResolver
from credit_risk.ingestion.discovery import (
    EXPECTED_TRAIN_PARTITIONS_V1,
    check_source_inventory_completeness,
    discover_landing_sources,
    parse_source_filename,
)
from credit_risk.ingestion.pipeline import BronzeIngestionPipeline
from credit_risk.ingestion.validation import (
    compute_file_sha256,
    validate_parquet_file,
)
from credit_risk.ingestion.verification import CommitState, verify_bronze_commit


@pytest.fixture
def isolated_storage(tmp_path: Path):
    root = tmp_path / "mock_storage"
    landing = root / "00_landing/home_credit_2024"
    bronze = root / "01_bronze/home_credit_2024"
    metadata = root / "06_metadata/manifests"
    runtime_temp = root / "07_runtime/temp"

    for d in (landing, bronze, metadata, runtime_temp):
        d.mkdir(parents=True, exist_ok=True)

    config_path = tmp_path / "storage.yaml"
    config_content = f"""storage:
  version: '1.1'
  env_var: CREDIT_RISK_DATA_ROOT
  default_relative_root: {root.as_posix()}
layers:
  landing: 00_landing/home_credit_2024
  bronze: 01_bronze/home_credit_2024
  metadata_manifests: 06_metadata/manifests
  runtime_temp: 07_runtime/temp
champion:
  run_id: mock_champion
"""
    config_path.write_text(config_content, encoding="utf-8")
    resolver = StorageResolver(config_path=config_path, data_root=root)
    return resolver, landing, bronze, metadata, runtime_temp


def create_parquet(path: Path, rows: int = 5) -> Path:
    data = {
        "case_id": list(range(rows)),
        "date_decision": [f"2019-01-0{i+1}" for i in range(rows)],
        "target": [0] * rows,
    }
    table = pa.Table.from_pydict(data)
    pq.write_table(table, path)
    return path


def create_corrupt_data_page_parquet(path: Path) -> Path:
    """Create a parquet file with valid footer but corrupt data page."""
    # Write a valid parquet first
    create_parquet(path, rows=100)
    raw = bytearray(path.read_bytes())
    # Parquet footer is at the end: last 4 bytes are PAR1, 4 bytes before that is footer length.
    # Data pages are located near the beginning (e.g. byte 20 to 100).
    # Flip bytes in the data page without touching the footer
    for i in range(20, 60):
        raw[i] = (raw[i] + 1) % 256
    path.write_bytes(bytes(raw))
    return path


# --- H04: Payload Integrity ---

def test_h04_rejects_valid_footer_corrupt_data_page(isolated_storage):
    """H04: Parquet with valid footer but corrupt data page must be rejected during ingestion."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_corrupt_data_page_parquet(f)

    # Ingestion must fail
    res = pipeline.ingest_batch(batch_id="BATCH_CORRUPT_PAGE", table_filter=["train_base.parquet"])
    assert res.status == "FAILED"
    assert res.failed_count == 1
    assert not (bronze / "train_base.parquet").exists()
    assert not (metadata / "bronze_ingestion/BATCH_CORRUPT_PAGE/_SUCCESS").exists()


# --- H05: Source Inventory Completeness ---

def test_h05_expected_inventory_32_train_partitions_17_tables():
    """H05: Catalog and expected inventory must define all 32 TRAIN partitions across 17 tables."""
    assert len(EXPECTED_TRAIN_PARTITIONS_V1) == 17
    total_train = sum(len(partitions) for partitions in EXPECTED_TRAIN_PARTITIONS_V1.values())
    assert total_train == 32


def test_h05_check_inventory_completeness(tmp_path: Path):
    """H05: Completeness checker must detect missing tables and partitions."""
    # Only 1 file present
    sources = [parse_source_filename("train_base.parquet")]
    report = check_source_inventory_completeness(sources, split="train")
    assert report["is_complete"] is False
    assert report["discovered_count"] == 1
    assert report["expected_count"] == 32
    assert len(report["missing_tables"]) == 16  # 17 - 1


def test_h05_discover_sources_in_nested_container_zip(tmp_path: Path):
    """H05: Discovery must inspect container ZIPs and locate inner parquet partitions."""
    container_zip = tmp_path / "home-credit-credit-risk-model-stability.zip"
    with zipfile.ZipFile(container_zip, "w") as zf:
        # Put 2 parquets inside
        buf1 = io.BytesIO()
        pq.write_table(pa.Table.from_pydict({"case_id": [1], "num_group1": [0]}), buf1)
        zf.writestr("parquet_files/train/train_applprev_1_0.parquet", buf1.getvalue())

        buf2 = io.BytesIO()
        pq.write_table(pa.Table.from_pydict({"case_id": [1], "target": [0], "date_decision": ["2019-01-01"]}), buf2)
        zf.writestr("parquet_files/train/train_base.parquet", buf2.getvalue())

    discovered = discover_landing_sources(tmp_path)
    assert len(discovered) == 2
    filenames = {d.destination_filename for d in discovered}
    assert filenames == {"train_applprev_1_0.parquet", "train_base.parquet"}


# --- M01: Container SHA256 vs Payload SHA256 ---

def test_m01_separate_container_and_payload_sha256(isolated_storage):
    """M01: Record both container_sha256 (for ZIP) and payload_sha256 (for Parquet)."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    zip_file = landing / "train_base.parquet.zip"
    raw_tmp = landing / "raw_base.parquet"
    create_parquet(raw_tmp, rows=3)
    raw_sha = compute_file_sha256(raw_tmp)

    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.write(raw_tmp, arcname="train_base.parquet")
    raw_tmp.unlink()

    container_sha = compute_file_sha256(zip_file)
    assert container_sha != raw_sha

    res = pipeline.ingest_batch(batch_id="BATCH_CONTAINER_SHA", table_filter=["train_base.parquet.zip"])
    assert res.status == "SUCCESS"
    rec = res.files["train_base.parquet.zip"]
    assert rec["sha256"] == raw_sha
    assert rec["container_sha256"] == container_sha


# --- M02: No Double Counting ---

def test_m02_no_double_counting_parquet_and_zip(tmp_path: Path):
    """M02: If both train_base.parquet and train_base.parquet.zip exist, do not double count."""
    (tmp_path / "train_base.parquet").write_bytes(b"dummy")
    (tmp_path / "train_base.parquet.zip").write_bytes(b"dummy")

    discovered = discover_landing_sources(tmp_path)
    # Must only discover ONE logical train_base.parquet
    assert len(discovered) == 1
    assert discovered[0].destination_filename == "train_base.parquet"


# --- M03: Schema Validation with Types ---

def test_m03_schema_type_mismatch(tmp_path: Path):
    """M03: Validation detects column type mismatch against expected schema."""
    p = tmp_path / "test.parquet"
    # Column 'case_id' is string instead of int64
    create_parquet(p, rows=2)
    expected_contract = [("case_id", "string"), ("date_decision", "string"), ("target", "int64")]
    # File actually has case_id as int64
    res = validate_parquet_file(p, expected_schema=expected_contract)
    assert res.is_valid is False
    assert "type mismatch" in res.error.lower()


# --- M04: ZIP dry-run without real staging ---

def test_m04_zip_dry_run_independent_of_staging(isolated_storage):
    """M04: ZIP dry run must not write any files to staging or bronze."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    zip_file = landing / "train_base.parquet.zip"
    raw_tmp = landing / "raw_base.parquet"
    create_parquet(raw_tmp, rows=3)
    with zipfile.ZipFile(zip_file, "w") as zf:
        zf.write(raw_tmp, arcname="train_base.parquet")
    raw_tmp.unlink()

    # Dry run
    res = pipeline.ingest_batch(batch_id="BATCH_DRY", dry_run=True, table_filter=["train_base.parquet.zip"])
    assert res.status == "DRY_RUN"
    assert not (bronze / "train_base.parquet").exists()
    # Staging must NOT have files left
    assert not (temp / "BATCH_DRY").exists()


def test_h04_destination_corruption_after_copy_detected(isolated_storage, monkeypatch):
    """H04: If destination file is corrupted after copy/extraction, fail and do not commit SUCCESS."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, rows=3)

    import credit_risk.ingestion.pipeline as p_mod
    real_rename = p_mod.os.rename

    def corrupting_rename(src, dst):
        res = real_rename(src, dst)
        if "train_base.parquet" in str(dst):
            Path(dst).write_bytes(b"CORRUPTED_AFTER_MOVE")
        return res

    monkeypatch.setattr(p_mod.os, "rename", corrupting_rename)

    res = pipeline.ingest_batch(batch_id="BATCH_DEST_CORRUPT", table_filter=["train_base.parquet"])
    assert res.status == "FAILED"
    assert "Destination corruption" in res.files["train_base.parquet"]["error"]
    assert not (metadata / "bronze_ingestion/BATCH_DEST_CORRUPT/_SUCCESS").exists()

