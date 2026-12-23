"""Unit tests for Bronze Commit Verification (H01)."""
from __future__ import annotations

import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.ingestion.verification import (
    CommitState,
    CommitVerificationResult,
    verify_bronze_commit,
)
from credit_risk.ingestion.validation import compute_file_sha256, validate_parquet_file


def create_parquet_file(path: Path, rows: int = 5) -> Path:
    data = {
        "case_id": list(range(rows)),
        "date_decision": [f"2019-01-0{i+1}" for i in range(rows)],
        "target": [0] * rows,
    }
    table = pa.Table.from_pydict(data)
    pq.write_table(table, path)
    return path


def setup_committed_batch(
    metadata_dir: Path,
    bronze_dir: Path,
    batch_id: str = "BATCH_TEST",
    corrupt_manifest: bool = False,
    missing_marker: bool = False,
    corrupt_marker_hash: bool = False,
    delete_bronze_file: bool = False,
    corrupt_bronze_file: bool = False,
) -> tuple[Path, Path]:
    batch_dir = metadata_dir / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    bronze_dir.mkdir(parents=True, exist_ok=True)

    dest_file = bronze_dir / "train_base.parquet"
    create_parquet_file(dest_file)
    file_sha = compute_file_sha256(dest_file)
    file_size = dest_file.stat().st_size

    manifest_data = {
        "batch_id": batch_id,
        "status": "SUCCESS",
        "source_dataset": "home_credit_2024",
        "ingestion_timestamp_utc": "2026-10-30T00:00:00Z",
        "manifest_version": "1.0",
        "dry_run": False,
        "total_files": 1,
        "ingested_count": 1,
        "skipped_count": 0,
        "failed_count": 0,
        "total_bytes": file_size,
        "total_rows": 5,
        "files": {
            "train_base.parquet": {
                "filename": "train_base.parquet",
                "source_path": "00_landing/train_base.parquet",
                "bronze_path": "01_bronze/train_base.parquet",
                "source_table": "base",
                "split": "train",
                "depth": 0,
                "partition": 0,
                "sha256": file_sha,
                "size_bytes": file_size,
                "row_count": 5,
                "column_count": 3,
                "schema_fingerprint": validate_parquet_file(dest_file).schema_fingerprint,
                "schema": [["case_id", "int64"], ["date_decision", "string"], ["target", "int64"]],
                "status": "INGESTED",
                "error": None,
            }
        },
    }

    manifest_path = batch_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    manifest_sha = compute_file_sha256(manifest_path)

    if not missing_marker:
        marker_path = batch_dir / "_SUCCESS"
        marker_data = {
            "batch_id": batch_id,
            "status": "SUCCESS",
            "manifest_sha256": "wrong_hash" if corrupt_marker_hash else manifest_sha,
            "completed_at_utc": "2026-10-30T00:00:01Z",
            "files_verified": 1,
        }
        with open(marker_path, "w", encoding="utf-8") as f:
            json.dump(marker_data, f, indent=2)

    if corrupt_manifest:
        with open(manifest_path, "a", encoding="utf-8") as f:
            f.write("tampered")

    if delete_bronze_file:
        dest_file.unlink()

    if corrupt_bronze_file:
        dest_file.write_bytes(b"CORRUPTED_BYTES")

    return batch_dir, bronze_dir


def test_verify_valid_committed_batch(tmp_path: Path):
    meta = tmp_path / "metadata"
    bronze = tmp_path / "bronze"
    batch_dir, _ = setup_committed_batch(meta, bronze, "BATCH_VALID")

    result = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert result.state == CommitState.COMMITTED
    assert result.is_valid_committed is True
    assert result.error is None


def test_verify_missing_marker_is_uncommitted(tmp_path: Path):
    meta = tmp_path / "metadata"
    bronze = tmp_path / "bronze"
    batch_dir, _ = setup_committed_batch(meta, bronze, "BATCH_NO_MARKER", missing_marker=True)

    result = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert result.state == CommitState.UNCOMMITTED
    assert result.is_valid_committed is False


def test_verify_corrupted_manifest_hash_is_corrupted(tmp_path: Path):
    meta = tmp_path / "metadata"
    bronze = tmp_path / "bronze"
    batch_dir, _ = setup_committed_batch(meta, bronze, "BATCH_BAD_HASH", corrupt_marker_hash=True)

    result = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert result.state == CommitState.CORRUPTED
    assert result.is_valid_committed is False
    assert "manifest_sha256 mismatch" in result.error.lower()


def test_verify_deleted_bronze_file_is_corrupted(tmp_path: Path):
    meta = tmp_path / "metadata"
    bronze = tmp_path / "bronze"
    batch_dir, _ = setup_committed_batch(meta, bronze, "BATCH_MISSING_FILE", delete_bronze_file=True)

    result = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert result.state == CommitState.CORRUPTED
    assert result.is_valid_committed is False
    assert "missing" in result.error.lower()


def test_verify_corrupted_bronze_payload_is_corrupted(tmp_path: Path):
    meta = tmp_path / "metadata"
    bronze = tmp_path / "bronze"
    batch_dir, _ = setup_committed_batch(meta, bronze, "BATCH_CORRUPT_PAYLOAD", corrupt_bronze_file=True)

    result = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert result.state == CommitState.CORRUPTED
    assert result.is_valid_committed is False
    assert "checksum mismatch" in result.error.lower() or "corrupt" in result.error.lower()
