"""No-pickle Model Bundle: round trip, parity and fail-closed verification (P0.2)."""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from credit_risk.mlops.bundle import load_model_bundle, save_model_bundle
from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker

FEATURES = ["income", "channel"]
VOCAB = {"channel": ["app", "branch", "web"]}
PLATT = {"method": "platt", "A": 0.9, "B": 0.05}


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"income": rng.normal(size=n), "channel": rng.choice(VOCAB["channel"], size=n)})
    df["channel"] = df["channel"].astype(pd.CategoricalDtype(categories=VOCAB["channel"]))
    return df


@pytest.fixture
def trained() -> tuple[lgb.Booster, pd.DataFrame, np.ndarray]:
    train = _frame(400, 0)
    y = ((train["income"] + (train["channel"] == "web")) > 0.3).astype(int)
    booster = lgb.train({"objective": "binary", "verbosity": -1, "min_data_in_leaf": 5, "num_leaves": 7},
                        lgb.Dataset(train, label=y), num_boost_round=10)
    x = _frame(50, 1)
    return booster, x, booster.predict(x)


def _save(booster: lgb.Booster, directory: Path, **over) -> dict:
    kwargs = dict(feature_order=FEATURES, vocabulary=VOCAB, preprocessing={}, calibrator=PLATT,
                  metadata={"model_id": "unit"})
    kwargs.update(over)
    return save_model_bundle(directory, booster, **kwargs)


def test_round_trip_parity_in_non_ascii_directory(tmp_path: Path, trained) -> None:
    booster, x, expected = trained
    directory = tmp_path / "ĐA2" / "bundle"
    _save(booster, directory)
    bundle = load_model_bundle(directory)
    # raw strings and shuffled columns: the bundle restores order and vocabulary itself
    shuffled = x.astype({"channel": object})[["channel", "income"]]
    assert np.array_equal(bundle.predict_raw(shuffled), expected)
    z = np.log(expected / (1 - expected))
    assert np.allclose(bundle.predict_pd(shuffled), 1 / (1 + np.exp(-(PLATT["A"] * z + PLATT["B"]))), rtol=0, atol=1e-12)
    assert bundle.metadata == {"model_id": "unit"}
    assert not [p for p in directory.iterdir() if p.suffix in {".pkl", ".joblib"}]


@pytest.mark.parametrize("name", ["model.txt", "feature_order.json", "categorical_vocabulary.json",
                                  "preprocessing.json", "calibrator.json", "metadata.json"])
def test_tampered_or_missing_file_is_refused(tmp_path: Path, trained, name: str) -> None:
    _save(trained[0], tmp_path / "b")
    target = tmp_path / "b" / name
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model_bundle(tmp_path / "b")
    target.unlink()
    with pytest.raises(FileNotFoundError):
        load_model_bundle(tmp_path / "b")


def test_manifest_that_drops_a_file_is_refused(tmp_path: Path, trained) -> None:
    _save(trained[0], tmp_path / "b")
    path = tmp_path / "b" / "bundle_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["files"]["calibrator.json"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="file list"):
        load_model_bundle(tmp_path / "b")


@pytest.mark.parametrize("name, value, match", [
    ("feature_order.json", ["channel", "income"], "feature_order"),
    ("categorical_vocabulary.json", {}, "vocabulary"),
    ("categorical_vocabulary.json", {"not_a_feature": ["a"]}, "vocabulary"),
])
def test_rehashed_but_inconsistent_bundle_is_refused(tmp_path: Path, trained, name: str, value, match: str) -> None:
    _save(trained[0], tmp_path / "b")
    data = json.dumps(value).encode("utf-8")
    (tmp_path / "b" / name).write_bytes(data)
    path = tmp_path / "b" / "bundle_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_model_bundle(tmp_path / "b")


@pytest.mark.parametrize("over, match", [
    ({"feature_order": ["channel", "income"]}, "feature_order"),
    ({"vocabulary": {}}, "vocabulary"),
    ({"calibrator": {"method": "nope"}}, "Invalid method"),
])
def test_inconsistent_inputs_are_refused_at_save(tmp_path: Path, trained, over: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _save(trained[0], tmp_path / "b", **over)
    assert not (tmp_path / "b" / "bundle_manifest.json").exists()


def test_existing_bundle_is_never_overwritten(tmp_path: Path, trained) -> None:
    _save(trained[0], tmp_path / "b")
    with pytest.raises(FileExistsError):
        _save(trained[0], tmp_path / "b")


def test_tracker_round_trip(tmp_path: Path, trained) -> None:
    booster, x, expected = trained
    tracker = CreditRiskTracker(MLflowConfig(sqlite_db_path=tmp_path / "m.db", artifact_root=tmp_path / "a",
                                             default_experiment_name="bundle_test"))
    _save(booster, tmp_path / "b")
    with tracker.start_run("bundle", gold_release_id="UNIT") as run:
        tracker.log_model_bundle(tmp_path / "b")
    loaded = tracker.load_model_bundle(run.info.run_id)
    assert np.array_equal(loaded.predict_raw(x), expected)
