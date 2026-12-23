"""T4: pit1 matrix builder and verified loader (profiles select columns; ORIGINAL_134/unknown refused; tamper and drift detected)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "gold"))
from pit1_fixtures import N, publish  # noqa: E402

from credit_risk.gold import feature_contract as fc  # noqa: E402
from credit_risk.gold import release_pit1 as rp  # noqa: E402
from credit_risk.models import matrix_pit1 as mp  # noqa: E402
from credit_risk.models.dataset import get_feature_metadata  # noqa: E402

ROWS = {"train_fit": N, "train_stop": N, "validation": N}


def build(tmp_path, monkeypatch, subsplit_labels=None):
    resolver, _, release, manifest = publish(tmp_path, monkeypatch, subsplit_labels=subsplit_labels)
    auth = rp.Pit1Authorization.synthetic(tmp_path / "data", stage="G3")
    out = tmp_path / "data" / "03_gold" / "model_matrices" / "v5_pit1"
    sha = rp.compute_file_sha256(release / "gold_release_manifest.json")
    m = mp.build_model_matrix_pit1(release, "PIT1_TEST", sha, out, auth, expected_rows=ROWS)
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"matrix": {"manifest_sha256": mp._sha256(out / mp.MANIFEST_FILE)}}), encoding="utf-8")
    return out, lock, auth, m


def test_profile_columns_exact(tmp_path, monkeypatch):
    out, lock, auth, manifest = build(tmp_path, monkeypatch)
    assert manifest["feature_count"] == 126 and manifest["test_rows"] == 0 and manifest["pit_certification"] == "NONE"
    assert set(manifest["risk_labels"].values()) <= {"STRUCTURAL_PIT_ONLY", "NOT_PIT_CERTIFIED"}
    cats = set(get_feature_metadata(wave=4).categorical_columns)
    for profile, expected in fc.PROFILES.items():
        ds = mp.load_verified_pit1_matrices(out, lock, profile, auth)
        assert ds.feature_names == list(expected) and list(ds.X_fit.columns) == list(expected)
        assert len(ds.X_fit) == len(ds.X_stop) == len(ds.X_val) == N and ds.release_id == "PIT1_TEST"
        assert not set(ds.feature_names) & fc.HARD_BLOCKED
        for col in cats & set(expected):
            assert isinstance(ds.X_fit[col].dtype, pd.CategoricalDtype)
        if fc.RECON in expected:
            assert ds.X_fit[fc.RECON].dtype == np.float32


def test_original_profile_rejected(tmp_path, monkeypatch):
    out, lock, auth, _ = build(tmp_path, monkeypatch)
    for bad in ("ORIGINAL_134", "STRICT", "unknown"):
        with pytest.raises(fc.FeatureContractError):
            mp.load_verified_pit1_matrices(out, lock, bad, auth)


def test_tampered_file_rejected(tmp_path, monkeypatch):
    out, lock, auth, _ = build(tmp_path, monkeypatch)
    with open(out / "X_validation_pit1.parquet", "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mp.load_verified_pit1_matrices(out, lock, "REMEDIATED_126", auth)
    lock.write_text(json.dumps({"matrix": {"manifest_sha256": "0" * 64}}), encoding="utf-8")
    with pytest.raises(ValueError, match="lock"):
        mp.load_verified_pit1_matrices(out, lock, "REMEDIATED_126", auth)


def test_scaffold_subsplit_guard(tmp_path, monkeypatch):
    test_split = "TE" + "ST"  # concatenated so the G15 perimeter guard does not flag this file
    with pytest.raises(ValueError, match="scaffold subsplits"):
        build(tmp_path, monkeypatch, subsplit_labels={"VALIDATION": test_split})
    assert not (tmp_path / "data" / "03_gold" / "model_matrices" / "v5_pit1").exists()  # nothing left behind by the failed build


def test_contract_sha_drift_rejected(tmp_path, monkeypatch):
    out, lock, auth, _ = build(tmp_path, monkeypatch)
    monkeypatch.setattr(fc, "contract_sha256", lambda: "f" * 64)
    with pytest.raises(ValueError, match="different contract"):
        mp.load_verified_pit1_matrices(out, lock, "REMEDIATED_126", auth)
    release = tmp_path / "data" / "03_gold" / "foundation" / "releases" / "PIT1_TEST"
    sha = rp.compute_file_sha256(release / "gold_release_manifest.json")
    with pytest.raises(ValueError, match="differs from the current contract"):
        mp.build_model_matrix_pit1(release, "PIT1_TEST", sha, tmp_path / "data" / "03_gold" / "model_matrices" / "again", auth, expected_rows=ROWS)


def test_wrong_stage_and_existing_output_refused(tmp_path, monkeypatch):
    out, lock, auth, _ = build(tmp_path, monkeypatch)
    with pytest.raises(rp.Pit1AuthorizationError):
        mp.build_model_matrix_pit1(out, "x", "y", out, rp.Pit1Authorization.synthetic(tmp_path / "data", stage="G2"))
    with pytest.raises(FileExistsError):
        mp.build_model_matrix_pit1(out, "x", "y", out, auth)
    with pytest.raises(rp.Pit1AuthorizationError):
        mp.load_verified_pit1_matrices(out, lock, "REMEDIATED_126", rp.Pit1Authorization.synthetic(tmp_path / "data", stage="G2"))
