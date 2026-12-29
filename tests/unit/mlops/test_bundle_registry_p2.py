"""Unit tests for P2.2 MLflow 3.18 pickle-free ModelBundle registration & retrieval."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from credit_risk.mlops.bundle import save_model_bundle
from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker


def _train_tiny_booster() -> tuple[lgb.Booster, pd.DataFrame, dict[str, list[str]]]:
    rng = np.random.default_rng(42)
    cats = ["A", "B", "C"]
    n = 120
    df = pd.DataFrame(
        {
            "num_1": rng.normal(size=n),
            "num_2": rng.uniform(0.0, 10.0, size=n),
            "cat_1": pd.Series(rng.choice(cats, size=n)).astype(pd.CategoricalDtype(categories=cats)),
        }
    )
    y = ((df["num_1"] + (df["cat_1"] == "C").astype(float)) > 0.3).astype(int).to_numpy()
    ds = lgb.Dataset(df, label=y, categorical_feature=["cat_1"])
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 5, "verbosity": -1},
        ds,
        num_boost_round=5,
    )
    return booster, df, {"cat_1": cats}


def test_p2_2_register_and_load_bundle_mlflow318_no_pickle(tmp_path: Path) -> None:
    booster, df, vocab = _train_tiny_booster()
    bundle_dir = tmp_path / "bundle_v1"
    save_model_bundle(
        bundle_dir,
        booster,
        feature_order=["num_1", "num_2", "cat_1"],
        vocabulary=vocab,
        preprocessing={"profile_name": "comp_106", "cohort_release_id": "FREL_test"},
        calibrator={"method": "platt", "A": 1.05, "B": -0.2},
        metadata={"training_mode": "import_existing", "promotion": "NONE"},
    )

    mlflow_dir = tmp_path / "mlflow_p2"
    cfg = MLflowConfig(
        sqlite_db_path=mlflow_dir / "mlflow.db",
        artifact_root=mlflow_dir / "artifacts",
        default_experiment_name="credit_risk_fti_p2_test",
    )
    tracker = CreditRiskTracker(cfg)

    with tracker.start_run("import_tiny", gold_release_id="FREL_test", split_name="TRAIN_FIT") as run:
        tracker.log_model_bundle(bundle_dir, artifact_path="model_bundle")
        mv = tracker.register_model_bundle(
            run_id=run.info.run_id,
            model_name="CreditRiskTestBundleModel",
            alias="Candidate",
            artifact_path="model_bundle",
            tags={"promotion": "NONE"},
        )
        assert int(mv.version) >= 1

    reloaded = tracker.load_registered_bundle("CreditRiskTestBundleModel", alias="Candidate")
    assert reloaded.calibrator is not None
    assert reloaded.calibrator.params["A"] == pytest.approx(1.05)

    # Prediction parity must be exact and zero `.pkl` files may exist in MLflow store
    from credit_risk.mlops.bundle import load_model_bundle

    orig = load_model_bundle(bundle_dir)
    np.testing.assert_array_equal(reloaded.predict_raw(df), orig.predict_raw(df))
    np.testing.assert_array_equal(reloaded.predict_pd(df), orig.predict_pd(df))
    assert list(mlflow_dir.rglob("*.pkl")) == []
    assert list(mlflow_dir.rglob("*.pickle")) == []


def test_p2_2_script_refuses_historical_mlflow_store(tmp_path: Path) -> None:
    from scripts.p2_2_register_bundle import ROOT, register_p2_bundle_in_store

    booster, _, vocab = _train_tiny_booster()
    bundle_dir = tmp_path / "bundle_v1"
    save_model_bundle(
        bundle_dir,
        booster,
        feature_order=["num_1", "num_2", "cat_1"],
        vocabulary=vocab,
        preprocessing={},
        calibrator={"method": "platt", "A": 1.0, "B": 0.0},
        metadata={},
    )
    for bad_dir in (
        ROOT / "05_artifacts/mlflow",
        ROOT / "05_artifacts/mlflow/p2",
        ROOT,
    ):
        with pytest.raises(RuntimeError, match="Refusing"):
            register_p2_bundle_in_store(bundle_dir=bundle_dir, mlflow_dir=bad_dir)
