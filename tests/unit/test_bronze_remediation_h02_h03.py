"""Test-first reproduction tests for H02 (Immutable Commit & No Overwrite) and H03 (Retry Preserves Full Lineage)."""
from __future__ import annotations

import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.common.storage import StorageResolver
from credit_risk.ingestion.pipeline import (
    BronzeIngestionPipeline,
    ChecksumCollisionError,
    IngestionError,
)
from credit_risk.ingestion.validation import compute_file_sha256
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


def create_parquet(path: Path, rows: int = 3, target_val: int = 0) -> Path:
    data = {
        "case_id": list(range(rows)),
        "date_decision": [f"2019-01-0{i+1}" for i in range(rows)],
        "target": [target_val] * rows,
    }
    table = pa.Table.from_pydict(data)
    pq.write_table(table, path)
    return path


# --- H02 Tests ---

def test_h02_cannot_overwrite_committed_batch(isolated_storage):
    """H02: Rerunning an already committed batch must be rejected without mutating manifest or data."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, rows=3, target_val=0)

    # 1. First run commits successfully
    res1 = pipeline.ingest_batch(batch_id="BATCH_IMMUTABLE", table_filter=["train_base.parquet"])
    assert res1.status == "SUCCESS"
    v1 = verify_bronze_commit("BATCH_IMMUTABLE", bronze_dir=bronze, metadata_dir=metadata / "bronze_ingestion")
    assert v1.state == CommitState.COMMITTED

    manifest_path = metadata / "bronze_ingestion/BATCH_IMMUTABLE/manifest.json"
    manifest_sha_before = compute_file_sha256(manifest_path)

    # 2. Change source in landing
    create_parquet(f, rows=10, target_val=1)

    # 3. Rerun with same batch_id must be rejected as immutable
    with pytest.raises((IngestionError, ValueError), match="[Ii]mmutable|committed"):
        pipeline.ingest_batch(batch_id="BATCH_IMMUTABLE", table_filter=["train_base.parquet"])

    # Verify manifest was NOT touched
    manifest_sha_after = compute_file_sha256(manifest_path)
    assert manifest_sha_before == manifest_sha_after


def test_h02_force_true_cannot_overwrite_differing_checksum(isolated_storage):
    """H02: force=True must NOT overwrite a pre-existing canonical Bronze file if checksum differs."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    # Canonical file in Bronze
    dest = bronze / "train_base.parquet"
    create_parquet(dest, rows=3, target_val=0)
    canonical_sha = compute_file_sha256(dest)

    # Landing has a different file with same name
    src = landing / "train_base.parquet"
    create_parquet(src, rows=10, target_val=1)
    new_sha = compute_file_sha256(src)
    assert canonical_sha != new_sha

    # Attempt ingestion with force=True
    res = pipeline.ingest_batch(batch_id="BATCH_FORCE_COLLISION", table_filter=["train_base.parquet"], force=True)
    # Must FAIL and MUST NOT overwrite dest
    assert res.status == "FAILED"
    assert compute_file_sha256(dest) == canonical_sha


# --- H03 Tests ---

def test_h03_retry_preserves_full_lineage_and_prior_files(isolated_storage):
    """H03: In a multi-file batch where 1 file fails, retry preserves successful files in manifest."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    # File 1: Valid train_base.parquet
    f1 = landing / "train_base.parquet"
    create_parquet(f1, rows=3, target_val=0)

    # File 2: Bad train_static_0_0.parquet (depth 0, missing case_id)
    f2 = landing / "train_static_0_0.parquet"
    bad_table = pa.Table.from_pydict({"bad_col": [1, 2]})
    pq.write_table(bad_table, f2)

    # Run initial batch -> PARTIAL failure
    res1 = pipeline.ingest_batch(batch_id="BATCH_PARTIAL", table_filter=["train_base.parquet", "train_static_0_0.parquet"])
    assert res1.status in ("PARTIAL", "FAILED")
    assert res1.ingested_count == 1
    assert res1.failed_count == 1
    assert "train_base.parquet" in res1.files
    assert res1.files["train_base.parquet"]["status"] == "INGESTED"

    # Now fix the bad file
    good_table = pa.Table.from_pydict({"case_id": [0, 1, 2], "val": [10.0, 20.0, 30.0]})
    pq.write_table(good_table, f2)

    # Retry the batch
    res2 = pipeline.retry_batch(batch_id="BATCH_PARTIAL")
    assert res2.status == "SUCCESS"
    assert res2.total_files == 2
    assert res2.ingested_count in (1, 2)  # train_base was already ingested (skipped or preserved)
    assert res2.failed_count == 0

    # CRITICAL: Both files MUST be in the final manifest!
    assert "train_base.parquet" in res2.files
    assert "train_static_0_0.parquet" in res2.files
    assert res2.files["train_base.parquet"]["status"] in ("INGESTED", "SKIPPED_IDENTICAL")
    assert res2.files["train_static_0_0.parquet"]["status"] in ("INGESTED", "SKIPPED_IDENTICAL")

    # Verify both physical files exist in bronze
    assert (bronze / "train_base.parquet").exists()
    assert (bronze / "train_static_0_0.parquet").exists()

    # Commit verification must pass
    v = verify_bronze_commit("BATCH_PARTIAL", bronze_dir=bronze, metadata_dir=metadata / "bronze_ingestion")
    assert v.state == CommitState.COMMITTED
