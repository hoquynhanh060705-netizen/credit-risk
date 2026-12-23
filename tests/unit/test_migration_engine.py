"""Unit tests for the Idempotent Safe Migration Engine (Finding F08)."""

import os
import json
import pytest
from pathlib import Path
from credit_risk.common.migration import MigrationEngine, compute_sha256


def test_migration_skip_identical(tmp_path):
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_file = src_dir / "sample.parquet"
    src_file.write_bytes(b"content-v1")
    src_hash = compute_sha256(src_file)

    dst_file = dst_dir / "sample.parquet"
    dst_file.write_bytes(b"content-v1")

    mapping = {
        "sample.parquet": {
            "source_abs": str(src_file),
            "dest_abs": str(dst_file),
            "sha256": src_hash,
            "size": len(b"content-v1"),
        }
    }

    engine = MigrationEngine(mapping=mapping, data_root=dst_dir)
    preflight = engine.preflight_check()
    assert len(preflight["skipped_identical"]) == 1
    assert len(preflight["pending_copy"]) == 0
    assert len(preflight["collision_mismatch"]) == 0

    result = engine.execute()
    assert result["copied_count"] == 0
    assert result["skipped_identical_count"] == 1
    assert result["status"] == "SUCCESS"


def test_migration_collision_mismatch_aborts(tmp_path):
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_file = src_dir / "sample.parquet"
    src_file.write_bytes(b"content-v1")
    src_hash = compute_sha256(src_file)

    # Destination exists but has DIFFERENT content
    dst_file = dst_dir / "sample.parquet"
    dst_file.write_bytes(b"DIFFERENT-CORRUPT-CONTENT")

    mapping = {
        "sample.parquet": {
            "source_abs": str(src_file),
            "dest_abs": str(dst_file),
            "sha256": src_hash,
            "size": len(b"content-v1"),
        }
    }

    engine = MigrationEngine(mapping=mapping, data_root=dst_dir)
    with pytest.raises(FileExistsError, match="destination collisions detected"):
        engine.execute()

    # Destination must NOT have been overwritten
    assert dst_file.read_bytes() == b"DIFFERENT-CORRUPT-CONTENT"


def test_migration_copy_and_verify_success(tmp_path):
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_file = src_dir / "new_file.parquet"
    src_file.write_bytes(b"binary-data-for-new-file")
    src_hash = compute_sha256(src_file)

    dst_file = dst_dir / "01_bronze" / "home_credit_2024" / "new_file.parquet"

    mapping = {
        "new_file.parquet": {
            "source_abs": str(src_file),
            "dest_abs": str(dst_file),
            "sha256": src_hash,
            "size": len(b"binary-data-for-new-file"),
        }
    }

    engine = MigrationEngine(mapping=mapping, data_root=dst_dir)
    result = engine.execute()

    assert result["copied_count"] == 1
    assert result["status"] == "SUCCESS"
    assert dst_file.exists()
    assert compute_sha256(dst_file) == src_hash

    # Marker must be published
    marker = Path(result["success_marker"])
    assert marker.exists()
    assert json.loads(marker.read_text(encoding="utf-8"))["status"] == "SUCCESS"


def test_migration_missing_source_fails_preflight(tmp_path):
    dst_dir = tmp_path / "dst"
    dst_dir.mkdir()

    missing_src = tmp_path / "non_existent.parquet"
    dst_file = dst_dir / "sample.parquet"

    mapping = {
        "sample.parquet": {
            "source_abs": str(missing_src),
            "dest_abs": str(dst_file),
            "sha256": "0" * 64,
            "size": 10,
        }
    }

    engine = MigrationEngine(mapping=mapping, data_root=dst_dir)
    with pytest.raises(FileNotFoundError, match="source files missing"):
        engine.execute()
