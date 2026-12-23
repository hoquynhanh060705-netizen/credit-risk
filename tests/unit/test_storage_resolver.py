"""Unit tests for Centralized Data Storage Path Resolver and Migration Mapping Contract."""

import os
import json
from pathlib import Path
import pytest
from credit_risk.common.storage import (
    StorageResolver,
    get_data_root,
    get_layer_path,
    get_champion_artifact,
    get_champion_v2_split,
    get_feature_table,
    resolve_path,
    get_legacy_compatibility_path,
    load_storage_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_storage_config_loads_correctly():
    config = load_storage_config()
    assert "storage" in config
    assert "layers" in config
    assert "champion" in config
    assert "champion" in config and "v2_splits" in config["champion"]
    assert config["storage"]["env_var"] == "CREDIT_RISK_DATA_ROOT"


def test_data_root_resolution():
    resolver = StorageResolver()
    data_root = resolver.data_root
    assert data_root.name == "credit-risk-data"
    assert data_root.exists()


def test_get_layer_paths():
    resolver = StorageResolver()
    layers = ["landing", "bronze", "silver", "gold_features", "gold_marts", "artifacts_models"]
    for layer in layers:
        p = resolver.get_layer(layer)
        assert isinstance(p, Path)
        assert p.exists()


def test_get_champion_artifacts():
    resolver = StorageResolver()
    model_file = resolver.get_champion_artifact("model_file")
    manifest = resolver.get_champion_artifact("manifest")
    assert model_file.name == "model.txt"
    assert model_file.exists()
    assert manifest.name == "manifest.json"
    assert manifest.exists()


def test_champion_v2_splits_resolve_and_verify_sha():
    resolver = StorageResolver()
    train_split = resolver.get_champion_v2_split("train", verify_sha256=True)
    val_split = resolver.get_champion_v2_split("validation", verify_sha256=True)
    test_split = resolver.get_champion_v2_split("test", verify_sha256=True)

    assert train_split.exists()
    assert val_split.exists()
    assert test_split.exists()

    # Fail closed on invalid split
    with pytest.raises(ValueError):
        resolver.get_champion_v2_split("unknown_split")


def test_legacy_compatibility_mapping_coverage():
    """Verify 100% resolution coverage across all 2,090 files in migration mapping."""
    resolver = StorageResolver()
    mapping_file = PROJECT_ROOT / "scratch" / "migration_plan_mapping.json"
    if not mapping_file.exists():
        pytest.skip("Migration plan mapping file not found in scratch")

    with open(mapping_file, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    resolved_count = 0
    for rel_path in mapping:
        dest_path = resolver.get_legacy_compatibility_path(rel_path, allow_legacy_fallback=False)
        assert dest_path.exists(), f"Mapped path does not exist on disk: {dest_path}"
        resolved_count += 1

    assert resolved_count == len(mapping)


def test_legacy_compatibility_fails_closed_on_unmapped():
    resolver = StorageResolver()
    with pytest.raises(FileNotFoundError):
        resolver.get_legacy_compatibility_path("non_existent/fake/file.parquet", allow_legacy_fallback=False)


def test_environment_variable_override(tmp_path, monkeypatch):
    custom_dir = tmp_path / "custom_data_dir"
    custom_dir.mkdir()
    monkeypatch.setenv("CREDIT_RISK_DATA_ROOT", str(custom_dir))

    custom_resolver = StorageResolver()
    assert custom_resolver.data_root == custom_dir
