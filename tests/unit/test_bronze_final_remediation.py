"""Unit tests reproducing and verifying the 4 final Bronze remediation findings.

1. Atomic publication (concurrency and zero canonical overwrite)
2. Duplicate collision (conflicting sources within ZIP or across sources)
3. Manifest integrity (metadata and source contract verification)
4. Explicit batch provenance (exact declared source matching)
"""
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
    ChecksumCollisionError,
    IngestionError,
    discover_landing_sources,
)
from credit_risk.ingestion.pipeline import BronzeIngestionPipeline
from credit_risk.ingestion.validation import compute_file_sha256
from credit_risk.ingestion.verification import CommitState, verify_bronze_commit


@pytest.fixture
def isolated_storage(tmp_path: Path):
    root = tmp_path / "mock_storage"
    landing = root / "00_landing"
    bronze = root / "01_bronze"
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
  landing: 00_landing
  bronze: 01_bronze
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


# --- 1. Atomic Publication Tests ---

def test_finding_1_atomic_publication_race(isolated_storage, monkeypatch):
    """Atomic publication must prevent race conditions and never overwrite canonical destination."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, rows=3, target_val=0)
    canonical = bronze / "train_base.parquet"

    other_data = {"case_id": [999], "date_decision": ["2020-01-01"], "target": [1]}
    other_file = landing / "other.parquet"
    create_parquet(other_file, rows=1, target_val=1)
    other_bytes = other_file.read_bytes()

    import credit_risk.ingestion.pipeline as p_mod

    original_rename = p_mod.os.rename
    race_simulated = []

    def racing_rename(src, dst):
        if Path(dst).name == canonical.name and not canonical.exists():
            # Another concurrent writer wins the race right before rename
            canonical.write_bytes(other_bytes)
            race_simulated.append(True)
        return original_rename(src, dst)

    monkeypatch.setattr(p_mod.os, "rename", racing_rename)

    try:
        res = pipeline.ingest_batch(batch_id="BATCH_RACE", table_filter=["train_base.parquet"])
    except (IngestionError, FileExistsError):
        res = None

    assert race_simulated, "Racing writer simulation must trigger"
    assert canonical.read_bytes() == other_bytes, "Canonical destination bytes of winning writer must NOT be overwritten"
    assert res is None or res.status in ("FAILED", "PARTIAL")
    assert not (metadata / "bronze_ingestion/BATCH_RACE/_SUCCESS").exists()


# --- 2. Duplicate Collision Tests ---

def test_finding_2_duplicate_collision_in_zip(isolated_storage):
    """When two members inside a container ZIP map to the same logical table with differing hashes, reject batch."""
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    container_zip = landing / "container.zip"
    buf1 = io.BytesIO()
    buf2 = io.BytesIO()
    pq.write_table(pa.Table.from_pydict({"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]}), buf1)
    pq.write_table(pa.Table.from_pydict({"case_id": [2], "date_decision": ["2019-01-02"], "target": [1]}), buf2)

    with zipfile.ZipFile(container_zip, "w") as zf:
        zf.writestr("folder1/train_base.parquet", buf1.getvalue())
        zf.writestr("folder2/train_base.parquet", buf2.getvalue())

    with pytest.raises(ChecksumCollisionError):
        discover_landing_sources(landing)

    with pytest.raises(IngestionError):
        pipeline.ingest_batch(batch_id="BATCH_ZIP_COLLISION", table_filter="base")


# --- 3. Manifest Integrity and Semantic Verification (F01) ---

def test_f01_manifest_semantic_verification(isolated_storage):
    """F01: Verifier must reject manifest when source_table, split, depth, partition,

    or declared schema violate independent catalog/schema contracts, even if manifest SHA256
    matches _SUCCESS marker.
    """
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, rows=5, target_val=0)

    res = pipeline.ingest_batch(batch_id="BATCH_SEMANTICS", table_filter=["train_base.parquet"])
    assert res.status == "SUCCESS"
    batch_dir = metadata / "bronze_ingestion/BATCH_SEMANTICS"
    manifest_path = batch_dir / "manifest.json"
    marker_path = batch_dir / "_SUCCESS"

    def reseal_manifest(data: dict) -> None:
        manifest_path.write_text(json.dumps(data), encoding="utf-8")
        marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
        marker_data["manifest_sha256"] = compute_file_sha256(manifest_path)
        marker_path.write_text(json.dumps(marker_data), encoding="utf-8")

    # Case A: Incorrect source_table ('applprev_1' instead of 'base')
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    orig_table = data["files"]["train_base.parquet"]["source_table"]
    data["files"]["train_base.parquet"]["source_table"] = "applprev_1"
    reseal_manifest(data)
    v_table = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert v_table.state == CommitState.CORRUPTED, "Must reject semantic source_table mismatch"
    assert "source_table" in v_table.error.lower() or "semantic" in v_table.error.lower()

    # Case B: Incorrect split ('test' instead of 'train')
    data["files"]["train_base.parquet"]["source_table"] = orig_table
    data["files"]["train_base.parquet"]["split"] = "test"
    reseal_manifest(data)
    v_split = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert v_split.state == CommitState.CORRUPTED, "Must reject semantic split mismatch"

    # Case C: Incorrect depth (2 instead of 0)
    data["files"]["train_base.parquet"]["split"] = "train"
    data["files"]["train_base.parquet"]["depth"] = 2
    reseal_manifest(data)
    v_depth = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert v_depth.state == CommitState.CORRUPTED, "Must reject semantic depth mismatch"

    # Case D: Declared schema type violation (case_id string instead of integer)
    data["files"]["train_base.parquet"]["depth"] = 0
    data["files"]["train_base.parquet"]["schema"] = [
        ["case_id", "string"],
        ["date_decision", "string"],
        ["target", "int64"],
    ]
    reseal_manifest(data)
    v_schema = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert v_schema.state == CommitState.CORRUPTED, "Must reject declared schema type violation"

    # Case E: Declared schema missing required date_decision for base
    data["files"]["train_base.parquet"]["schema"] = [
        ["case_id", "int64"],
        ["target", "int64"],
    ]
    reseal_manifest(data)
    v_req = verify_bronze_commit(batch_dir, bronze_dir=bronze)
    assert v_req.state == CommitState.CORRUPTED, "Must reject declared schema missing required contract column"


# --- 4. Explicit Batch ZIP Mapping (F02) ---

def test_f02_explicit_batch_zip_mapping(isolated_storage):
    """F02: Explicit batch declaring canonical destination must accept .parquet.zip source

    mapping after payload verification, and reject invalid or missing sources.
    """
    resolver, landing, bronze, metadata, temp = isolated_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    # Landing ONLY has train_base.parquet.zip
    raw_tmp = landing / "raw_base.parquet"
    create_parquet(raw_tmp, rows=3)
    zip_path = landing / "train_base.parquet.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(raw_tmp, arcname="train_base.parquet")
    raw_tmp.unlink()

    # User explicitly requests canonical destination 'train_base.parquet'
    # Frozen contract: MUST accept valid .parquet.zip mapping
    res = pipeline.ingest_batch(batch_id="BATCH_ZIP_MAPPING", table_filter=["train_base.parquet"])
    assert res.status == "SUCCESS"
    assert (bronze / "train_base.parquet").exists()
    assert (metadata / "bronze_ingestion/BATCH_ZIP_MAPPING/_SUCCESS").exists()

    # Verify commit state is COMMITTED
    v = verify_bronze_commit(metadata / "bronze_ingestion/BATCH_ZIP_MAPPING", bronze_dir=bronze)
    assert v.state == CommitState.COMMITTED

    # Reject non-existent destination
    with pytest.raises(IngestionError, match="[Nn]o valid source|missing|[Nn]ot found"):
        pipeline.ingest_batch(batch_id="BATCH_INVALID_MAPPING", table_filter=["non_existent_table.parquet"])
