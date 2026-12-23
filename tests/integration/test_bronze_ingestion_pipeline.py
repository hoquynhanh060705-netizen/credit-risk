"""Integration tests for Bronze Ingestion Pipeline covering all 10 contract scenarios."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.common.storage import StorageResolver, get_resolver
from credit_risk.ingestion.cli import main as cli_main
from credit_risk.ingestion.pipeline import BronzeIngestionPipeline
from credit_risk.ingestion.validation import compute_file_sha256


@pytest.fixture
def mock_storage(tmp_path: Path):
    """Sets up an isolated external storage layout in tmp_path."""
    root = tmp_path / "mock_credit_risk_data"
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


def create_parquet(path: Path, data: dict[str, list]) -> Path:
    table = pa.Table.from_pydict(data)
    pq.write_table(table, path)
    return path


def create_zipped_parquet(zip_path: Path, member_name: str, data: dict[str, list]) -> Path:
    raw_tmp = zip_path.with_suffix(".tmp_raw")
    create_parquet(raw_tmp, data)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(raw_tmp, arcname=member_name)
    raw_tmp.unlink()
    return zip_path


def test_1_normal_ingestion(mock_storage):
    """Scenario 1: Normal ingestion of both .parquet and .parquet.zip preserves exact bytes."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    # File 1: Direct .parquet (train_base)
    base_file = landing / "train_base.parquet"
    create_parquet(
        base_file,
        {
            "case_id": [101, 102],
            "date_decision": ["2019-01-01", "2019-01-02"],
            "target": [0, 1],
        },
    )
    base_sha256 = compute_file_sha256(base_file)

    # File 2: Zipped .parquet.zip (train_static_0_0)
    zip_file = landing / "train_static_0_0.parquet.zip"
    create_zipped_parquet(
        zip_file,
        "train_static_0_0.parquet",
        {"case_id": [101, 102], "static_val": [10.5, 20.5]},
    )

    result = pipeline.ingest_batch(batch_id="BATCH_001", table_filter=["train_base.parquet", "train_static_0_0.parquet.zip"])
    assert result.status == "SUCCESS"
    assert result.total_files == 2
    assert result.ingested_count == 2
    assert result.skipped_count == 0
    assert result.failed_count == 0
    assert (metadata / "bronze_ingestion/BATCH_001/manifest.json").exists()
    assert (metadata / "bronze_ingestion/BATCH_001/_SUCCESS").exists()

    # Destination files must exist in bronze
    dest_base = bronze / "train_base.parquet"
    dest_static = bronze / "train_static_0_0.parquet"
    assert dest_base.exists()
    assert dest_static.exists()
    assert compute_file_sha256(dest_base) == base_sha256


def test_2_idempotent_rerun(mock_storage):
    """Scenario 2: Rerun skips copying identical files, returns SKIPPED_IDENTICAL."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})

    res1 = pipeline.ingest_batch(batch_id="BATCH_RUN_1", table_filter=["train_base.parquet"])
    assert res1.status == "SUCCESS"
    assert res1.ingested_count == 1
    assert res1.skipped_count == 0

    # Second run with different batch_id
    res2 = pipeline.ingest_batch(batch_id="BATCH_RUN_2", table_filter=["train_base.parquet"])
    assert res2.status == "SUCCESS"
    assert res2.ingested_count == 0
    assert res2.skipped_count == 1
    assert res2.files["train_base.parquet"]["status"] == "SKIPPED_IDENTICAL"
    assert (metadata / "bronze_ingestion/BATCH_RUN_2/_SUCCESS").exists()


def test_3_invalid_corrupt_parquet(mock_storage):
    """Scenario 3: Corrupt Parquet file rejected, not copied, status FAILED."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    corrupt = landing / "train_applprev_1_0.parquet"
    corrupt.write_bytes(b"CORRUPT_NOT_PARQUET_HEADER_DATA")

    res = pipeline.ingest_batch(batch_id="BATCH_CORRUPT", table_filter=["train_applprev_1_0.parquet"])
    assert res.status == "FAILED"
    assert res.failed_count == 1
    assert not (bronze / "train_applprev_1_0.parquet").exists()
    assert not (metadata / "bronze_ingestion/BATCH_CORRUPT/_SUCCESS").exists()
    assert (metadata / "bronze_ingestion/BATCH_CORRUPT/manifest.json").exists()


def test_4_schema_mismatch(mock_storage):
    """Scenario 4: Schema missing required depth keys is rejected."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    # depth 1 requires 'case_id' and 'num_group1'
    bad_schema = landing / "train_applprev_1_0.parquet"
    create_parquet(bad_schema, {"case_id": [1, 2], "val": [10, 20]})

    res = pipeline.ingest_batch(batch_id="BATCH_BAD_SCHEMA", table_filter=["train_applprev_1_0.parquet"])
    assert res.status == "FAILED"
    assert res.failed_count == 1
    assert "num_group1" in res.files["train_applprev_1_0.parquet"]["error"]
    assert not (bronze / "train_applprev_1_0.parquet").exists()
    assert not (metadata / "bronze_ingestion/BATCH_BAD_SCHEMA/_SUCCESS").exists()


def test_5_duplicate_and_checksum_collision(mock_storage):
    """Scenario 5: Pre-existing bronze file with different checksum rejected with collision error."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    # Create canonical file in bronze
    dest = bronze / "train_base.parquet"
    create_parquet(dest, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})
    dest_sha256 = compute_file_sha256(dest)

    # Landing receives a DIFFERENT file with same name
    src = landing / "train_base.parquet"
    create_parquet(src, {"case_id": [999], "date_decision": ["2020-01-01"], "target": [1]})
    src_sha256 = compute_file_sha256(src)
    assert dest_sha256 != src_sha256

    res = pipeline.ingest_batch(batch_id="BATCH_COLLISION", table_filter=["train_base.parquet"])
    assert res.status == "FAILED"
    assert res.failed_count == 1
    assert "Collision" in res.files["train_base.parquet"]["error"]

    # Canonical file in bronze must NOT be overwritten
    assert compute_file_sha256(dest) == dest_sha256


def test_6_failure_before_commit_no_success_marker(mock_storage, monkeypatch):
    """Scenario 6: Interrupted copy cleans up temp staging and does not publish _SUCCESS."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})

    import credit_risk.ingestion.pipeline as p_mod

    real_rename = p_mod.os.rename

    def fail_rename(src, dst):
        if "train_base.parquet" in str(dst):
            raise OSError("Simulated disk error during atomic rename")
        return real_rename(src, dst)

    monkeypatch.setattr(p_mod.os, "rename", fail_rename)

    res = pipeline.ingest_batch(batch_id="BATCH_INTERRUPTED", table_filter=["train_base.parquet"])
    assert res.status == "FAILED"
    assert not (bronze / "train_base.parquet").exists()
    assert not (metadata / "bronze_ingestion/BATCH_INTERRUPTED/_SUCCESS").exists()
    # Staging must be cleaned up
    assert not (temp / "BATCH_INTERRUPTED").exists()


def test_7_retry_after_failure(mock_storage):
    """Scenario 7: Failed batch can be retried and succeeds once the source is fixed."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    bad_file = landing / "train_base.parquet"
    bad_file.write_bytes(b"TEMPORARY_BAD_BYTES")

    res1 = pipeline.ingest_batch(batch_id="BATCH_RETRYABLE", table_filter=["train_base.parquet"])
    assert res1.status == "FAILED"

    # Fix the file
    create_parquet(bad_file, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})

    # Retry the same batch_id
    res2 = pipeline.retry_batch(batch_id="BATCH_RETRYABLE")
    assert res2.status == "SUCCESS"
    assert res2.ingested_count == 1
    assert (metadata / "bronze_ingestion/BATCH_RETRYABLE/_SUCCESS").exists()


def test_8_external_storage_only_no_legacy_access(mock_storage, monkeypatch):
    """Scenario 8: Enforce legacy deny guard; no read or write to project 'data/' allowed."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})

    from credit_risk.common.storage import PROJECT_ROOT

    real_open = Path.open

    def deny_legacy_data(self, *args, **kwargs):
        resolved = self.resolve()
        legacy_data = (PROJECT_ROOT / "data").resolve()
        if resolved.is_relative_to(legacy_data):
            raise AssertionError(f"Forbidden access to legacy data: {resolved}")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_legacy_data)

    res = pipeline.ingest_batch(batch_id="BATCH_EXTERNAL_ONLY", table_filter=["train_base.parquet"])
    assert res.status == "SUCCESS"
    assert (bronze / "train_base.parquet").exists()


def test_9_source_bytes_unchanged(mock_storage):
    """Scenario 9: Source file SHA256 before and after ingestion is identical."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    f = landing / "train_base.parquet"
    create_parquet(f, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})
    before_sha256 = compute_file_sha256(f)
    before_mtime = f.stat().st_mtime_ns

    res = pipeline.ingest_batch(batch_id="BATCH_CHECK_SOURCE", table_filter=["train_base.parquet"])
    assert res.status == "SUCCESS"

    after_sha256 = compute_file_sha256(f)
    after_mtime = f.stat().st_mtime_ns
    assert before_sha256 == after_sha256
    assert before_mtime == after_mtime


def test_10_pinned_champion_artifacts_unchanged(mock_storage):
    """Scenario 10: Ingestion does not mutate pinned Champion A artifacts."""
    resolver, landing, bronze, metadata, temp = mock_storage
    pipeline = BronzeIngestionPipeline(resolver=resolver)

    real_resolver = get_resolver()
    champ_manifest = real_resolver.get_champion_artifact("manifest")
    champ_model = real_resolver.get_champion_artifact("model_file")
    before_manifest_hash = compute_file_sha256(champ_manifest)
    before_model_hash = compute_file_sha256(champ_model)

    f = landing / "train_base.parquet"
    create_parquet(f, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})

    res = pipeline.ingest_batch(batch_id="BATCH_CHAMPION_GUARD", table_filter=["train_base.parquet"])
    assert res.status == "SUCCESS"

    after_manifest_hash = compute_file_sha256(champ_manifest)
    after_model_hash = compute_file_sha256(champ_model)
    assert before_manifest_hash == after_manifest_hash
    assert before_model_hash == after_model_hash


def test_11_cli_dry_run_and_inspection(mock_storage, capsys):
    """Scenario 11: CLI --dry-run, --benchmark, and --inspect operate correctly."""
    resolver, landing, bronze, metadata, temp = mock_storage
    f = landing / "train_base.parquet"
    create_parquet(f, {"case_id": [1], "date_decision": ["2019-01-01"], "target": [0]})

    # 1. Dry run via CLI
    code = cli_main([
        "--landing-dir", str(landing),
        "--bronze-dir", str(bronze),
        "--metadata-dir", str(metadata / "bronze_ingestion"),
        "--batch-id", "CLI_BATCH_01",
        "--table", "train_base.parquet",
        "--dry-run",
        "--benchmark",
    ])
    assert code == 0
    out, _ = capsys.readouterr()
    res = json.loads(out)
    assert res["status"] == "DRY_RUN"
    assert "benchmark" in res
    assert not (bronze / "train_base.parquet").exists()

    # 2. Ingest via CLI
    code = cli_main([
        "--landing-dir", str(landing),
        "--bronze-dir", str(bronze),
        "--metadata-dir", str(metadata / "bronze_ingestion"),
        "--batch-id", "CLI_BATCH_01",
        "--table", "train_base.parquet",
        "--benchmark",
    ])
    assert code == 0
    out, _ = capsys.readouterr()
    res = json.loads(out)
    assert res["status"] == "SUCCESS"
    assert (bronze / "train_base.parquet").exists()

    # 3. Inspect via CLI
    code = cli_main([
        "--metadata-dir", str(metadata / "bronze_ingestion"),
        "--inspect", "CLI_BATCH_01",
    ])
    assert code == 0
    out, _ = capsys.readouterr()
    inspect_data = json.loads(out)
    assert inspect_data["batch_id"] == "CLI_BATCH_01"
    assert inspect_data["has_success_marker"] is True
