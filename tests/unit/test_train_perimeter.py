"""G1.1: Bronze ingestion must fail closed when any TEST / unapproved source is discovered."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.common.storage import StorageResolver
from credit_risk.ingestion.discovery import IngestionError
from credit_risk.ingestion.pipeline import ALL_TRAIN_DESTINATIONS, BronzeIngestionPipeline


@pytest.fixture
def env(tmp_path: Path):
    root = tmp_path / "mock_storage"
    landing = root / "00_landing/home_credit_2024"
    bronze = root / "01_bronze/home_credit_2024"
    for d in (landing, bronze, root / "06_metadata/manifests", root / "07_runtime/temp"):
        d.mkdir(parents=True, exist_ok=True)
    config = tmp_path / "storage.yaml"
    config.write_text(
        f"""storage:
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
""",
        encoding="utf-8",
    )
    return BronzeIngestionPipeline(resolver=StorageResolver(config_path=config, data_root=root)), landing, bronze


def _parquet(path: Path) -> None:
    pq.write_table(
        pa.Table.from_pydict({"case_id": [0, 1], "date_decision": ["2019-01-01", "2019-01-02"], "target": [0, 1]}),
        path,
    )


def _assert_blocked(pipeline, bronze: Path, **kwargs) -> None:
    with pytest.raises(IngestionError, match="CRITICAL"):
        pipeline.ingest_batch(batch_id="BATCH_PERIMETER", **kwargs)
    assert not list(bronze.glob("*.parquet"))  # nothing reached Bronze


def test_perimeter_constant_has_only_train_files() -> None:
    assert ALL_TRAIN_DESTINATIONS and all(f.startswith("train_") for f in ALL_TRAIN_DESTINATIONS)


def test_full_dataset_scope_with_test_base_is_blocked(env) -> None:
    pipeline, landing, bronze = env
    _parquet(landing / "train_base.parquet")
    _parquet(landing / "test_base.parquet")
    _assert_blocked(pipeline, bronze, table_filter=None)


def test_single_table_scope_with_test_base_is_blocked(env) -> None:
    pipeline, landing, bronze = env
    _parquet(landing / "train_base.parquet")
    _parquet(landing / "test_base.parquet")
    _assert_blocked(pipeline, bronze, table_filter="base")  # "base" matches both train_ and test_ files


def test_explicit_batch_scope_naming_test_file_is_blocked(env) -> None:
    pipeline, landing, bronze = env
    _parquet(landing / "test_base.parquet")
    _assert_blocked(pipeline, bronze, table_filter="test_base.parquet")


def test_explicit_batch_scope_mixing_train_and_test_is_blocked(env) -> None:
    pipeline, landing, bronze = env
    _parquet(landing / "train_base.parquet")
    _parquet(landing / "test_base.parquet")
    _assert_blocked(pipeline, bronze, table_filter=["train_base.parquet", "test_base.parquet"])


def test_unknown_scope_test_file_is_rejected(env) -> None:
    pipeline, landing, bronze = env
    _parquet(landing / "test_unknown.parquet")  # not a catalogued table: must still never be ingested
    with pytest.raises(IngestionError):
        pipeline.ingest_batch(batch_id="BATCH_PERIMETER", table_filter="test_unknown.parquet")
    assert not list(bronze.glob("*.parquet"))


def test_train_only_landing_runs_normally(env) -> None:
    pipeline, landing, bronze = env
    _parquet(landing / "train_base.parquet")
    res = pipeline.ingest_batch(batch_id="BATCH_TRAIN_OK", table_filter=["train_base.parquet"])
    assert res.status == "SUCCESS"
    assert (bronze / "train_base.parquet").exists()


def test_train_specific_filter_ignores_test_sibling_and_preserves_bronze_purity(env) -> None:
    """R11 Verification: Specifying an explicit train file when test sibling exists ingests ONLY train, 0 test bytes in bronze."""
    pipeline, landing, bronze = env
    _parquet(landing / "train_base.parquet")
    _parquet(landing / "test_base.parquet")
    res = pipeline.ingest_batch(batch_id="BATCH_TRAIN_ONLY_ISOLATED", table_filter="train_base.parquet")
    assert res.status == "SUCCESS"
    bronze_files = [f.name for f in bronze.glob("*.parquet")]
    assert bronze_files == ["train_base.parquet"]
    assert "test_base.parquet" not in bronze_files

