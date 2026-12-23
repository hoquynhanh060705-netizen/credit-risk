"""Unit tests for Credit Risk MLflow Tracker and Model Registry."""

from pathlib import Path
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker, ModelComparisonResult


@pytest.fixture
def isolated_tracker(tmp_path: Path) -> CreditRiskTracker:
    """Provide a CreditRiskTracker using an isolated temporary SQLite DB."""
    cfg = MLflowConfig(
        repo_root=tmp_path,
        sqlite_db_path=tmp_path / "test_mlflow.db",
        artifact_root=tmp_path / "artifacts",
        default_experiment_name="test_credit_risk_exp",
    )
    return CreditRiskTracker(config=cfg)


def test_config_initialization(tmp_path: Path) -> None:
    """Verify MLflowConfig correctly forms posix URIs and directories."""
    cfg = MLflowConfig(
        repo_root=tmp_path,
        sqlite_db_path=tmp_path / "custom" / "mlflow.db",
        artifact_root=tmp_path / "custom" / "artifacts",
    )
    assert "sqlite:///" in cfg.tracking_uri
    assert cfg.tracking_uri.endswith("custom/mlflow.db")
    cfg.ensure_directories()
    assert (tmp_path / "custom").exists()
    assert (tmp_path / "custom" / "artifacts").exists()


def test_start_run_success_and_lineage_tags(isolated_tracker: CreditRiskTracker) -> None:
    """Active run must record mandatory data lineage tags and finish successfully."""
    with isolated_tracker.start_run(
        run_name="audit_run_01",
        gold_release_id="GOLD_REL_20261111_TEST",
        split_name="TRAIN_FIT",
        tags={"custom_reviewer": "codex_evaluator"},
    ) as run:
        run_id = run.info.run_id
        isolated_tracker.log_params({"learning_rate": 0.05, "max_depth": 5})

    run_data = isolated_tracker.client.get_run(run_id)
    assert run_data.info.status == "FINISHED"
    tags = run_data.data.tags
    assert tags["gold_release_id"] == "GOLD_REL_20261111_TEST"
    assert tags["split_name"] == "TRAIN_FIT"
    assert "git_commit" in tags
    assert "timestamp_utc" in tags
    assert tags["custom_reviewer"] == "codex_evaluator"
    assert run_data.data.params["learning_rate"] == "0.05"


def test_start_run_fail_closed_on_exception(isolated_tracker: CreditRiskTracker) -> None:
    """Uncaught error inside run block must set run status to FAILED."""
    saved_run_id = None
    with pytest.raises(RuntimeError, match="Simulated pipeline failure"):
        with isolated_tracker.start_run(
            run_name="failing_run",
            gold_release_id="GOLD_FAIL_TEST",
            split_name="VALIDATION",
        ) as run:
            saved_run_id = run.info.run_id
            raise RuntimeError("Simulated pipeline failure")

    assert saved_run_id is not None
    run_data = isolated_tracker.client.get_run(saved_run_id)
    assert run_data.info.status == "FAILED"


def test_log_credit_metrics(isolated_tracker: CreditRiskTracker) -> None:
    """Domain credit risk metrics must be logged with the designated prefix."""
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.8, 0.9]

    with isolated_tracker.start_run(
        run_name="metrics_run",
        gold_release_id="GOLD_TEST_METRICS",
    ) as run:
        metrics = isolated_tracker.log_credit_metrics(y_true, y_prob, prefix="val")
        run_id = run.info.run_id

    assert metrics["roc_auc"] == 1.0
    assert metrics["gini"] == 1.0
    run_data = isolated_tracker.client.get_run(run_id)
    logged_metrics = run_data.data.metrics
    assert logged_metrics["val_roc_auc"] == 1.0
    assert logged_metrics["val_gini"] == 1.0
    assert "val_brier_score" in logged_metrics
    assert "val_ks_statistic" in logged_metrics


def test_multi_model_registry_and_aliases(isolated_tracker: CreditRiskTracker) -> None:
    """Test registering multiple versions and aliases across independent model names."""
    X, y = make_classification(n_samples=60, n_features=5, random_state=42)

    # 1. Train & register Model 1 v1 as Champion
    clf1 = LogisticRegression(C=0.1).fit(X, y)
    with isolated_tracker.start_run(run_name="lgb_v1", gold_release_id="G1") as r1:
        isolated_tracker.log_model(clf1, name="model")
        run_id_1 = r1.info.run_id

    mv1 = isolated_tracker.register_model_version(
        run_id=run_id_1,
        model_name="pd_lightgbm_standard",
        alias="Champion",
        description="Initial Champion Baseline",
    )
    assert mv1.version == 1

    # 2. Train & register Model 1 v2 as Challenger
    clf2 = LogisticRegression(C=1.0).fit(X, y)
    with isolated_tracker.start_run(run_name="lgb_v2", gold_release_id="G1") as r2:
        isolated_tracker.log_model(clf2, name="model")
        run_id_2 = r2.info.run_id

    mv2 = isolated_tracker.register_model_version(
        run_id=run_id_2,
        model_name="pd_lightgbm_standard",
        alias="Challenger",
        description="Candidate Challenger",
    )
    assert mv2.version == 2

    # Verify alias resolution
    champ_meta = isolated_tracker.get_model_version_by_alias(
        "pd_lightgbm_standard", "Champion"
    )
    chall_meta = isolated_tracker.get_model_version_by_alias(
        "pd_lightgbm_standard", "Challenger"
    )
    assert int(champ_meta.version) == 1
    assert int(chall_meta.version) == 2

    # 3. Register separate model name into independent namespace
    clf_base = LogisticRegression().fit(X, y)
    with isolated_tracker.start_run(run_name="scorecard_v1", gold_release_id="G1") as r3:
        isolated_tracker.log_model(clf_base, name="model")
        run_id_3 = r3.info.run_id

    mv_base = isolated_tracker.register_model_version(
        run_id=run_id_3,
        model_name="pd_scorecard_baseline",
        alias="Champion",
    )
    assert mv_base.version == 1
    assert mv_base.name == "pd_scorecard_baseline"


def test_champion_vs_challenger_comparison(isolated_tracker: CreditRiskTracker) -> None:
    """Test automated Champion vs Challenger evaluation and decision logic."""
    X, y = make_classification(
        n_samples=200, n_features=6, n_informative=4, random_state=42
    )
    X_train, y_train = X[:120], y[:120]
    X_eval, y_eval = X[120:], y[120:]

    # Weak Champion
    champ = LogisticRegression(C=0.0001, max_iter=20).fit(X_train, y_train)
    with isolated_tracker.start_run(run_name="train_champ", gold_release_id="G1") as r1:
        isolated_tracker.log_model(champ, name="model")
        r_champ_id = r1.info.run_id

    isolated_tracker.register_model_version(
        run_id=r_champ_id,
        model_name="comp_model",
        alias="Champion",
    )

    # Strong Challenger
    chall = LogisticRegression(C=10.0, max_iter=500).fit(X_train, y_train)
    with isolated_tracker.start_run(run_name="train_chall", gold_release_id="G1") as r2:
        isolated_tracker.log_model(chall, name="model")
        r_chall_id = r2.info.run_id

    isolated_tracker.register_model_version(
        run_id=r_chall_id,
        model_name="comp_model",
        alias="Challenger",
    )

    # Compare models
    res: ModelComparisonResult = isolated_tracker.compare_models(
        champion_uri="models:/comp_model@Champion",
        challenger_uri="models:/comp_model@Challenger",
        X_eval=X_eval,
        y_eval=y_eval,
        min_auc_gain=0.005,
    )

    assert res.verdict == "PROMOTE_CHALLENGER"
    assert res.deltas["roc_auc"] > 0
    assert "### Model Comparison Verdict" in res.summary()

    # Invert comparison: Challenger is weaker than Champion
    rev_res = isolated_tracker.compare_models(
        champion_uri="models:/comp_model@Challenger",
        challenger_uri="models:/comp_model@Champion",
        X_eval=X_eval,
        y_eval=y_eval,
    )
    assert rev_res.verdict == "RETAIN_CHAMPION"

    # Compare identical model to itself: Inconclusive
    same_res = isolated_tracker.compare_models(
        champion_uri="models:/comp_model@Champion",
        challenger_uri="models:/comp_model@Champion",
        X_eval=X_eval,
        y_eval=y_eval,
        min_auc_gain=0.01,
    )
    assert same_res.verdict == "INCONCLUSIVE"
