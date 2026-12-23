"""Unit tests for API Configuration and Artifact Mapping."""

from pathlib import Path
import pytest
from credit_risk.api.config import APIConfig


def test_api_config_paths_initialized():
    """Verify that APIConfig initializes both Champion and Challenger paths."""
    config = APIConfig()
    
    # Root dir validation
    assert config.root_dir.exists(), "Project root directory must exist."

    # Champion A artifacts
    assert config.champion_model_path.exists(), f"Champion model must exist at {config.champion_model_path}"
    assert config.champion_feature_list_path.exists(), f"Champion feature list must exist at {config.champion_feature_list_path}"

    # Challenger V4 artifacts (Gold Wave 4, 134 features)
    assert config.challenger_model_path.exists(), f"Challenger model must exist at {config.challenger_model_path}"
    assert config.challenger_feature_list_path.exists(), f"Challenger feature list must exist at {config.challenger_feature_list_path}"

    # Prediction parquet stores (Validation OOT)
    assert config.champion_predictions_path.exists(), f"Champion predictions must exist at {config.champion_predictions_path}"
    assert config.challenger_predictions_path.exists(), f"Challenger predictions must exist at {config.challenger_predictions_path}"

    # Benchmark report & Candidate audit manifest
    assert config.benchmark_report_json_path.exists() or config.benchmark_report_md_path.exists(), "Benchmark report must exist."
    assert config.candidate_manifest_path.exists(), f"Candidate manifest must exist at {config.candidate_manifest_path}"


def test_api_config_audit_dir(tmp_path):
    """Verify audit directory creation."""
    test_db = tmp_path / "subdir" / "test_audit.db"
    config = APIConfig(audit_db_path=test_db)
    config.ensure_audit_dir()
    assert test_db.parent.exists()
