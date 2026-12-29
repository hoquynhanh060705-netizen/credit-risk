"""Pytest must never write to the project MLflow DB / artifact store (P0.1)."""

from pathlib import Path

import mlflow
import pytest

from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.tracker import CreditRiskTracker

REPO = Path(__file__).resolve().parents[3]
MAIN_STORE = REPO / "05_artifacts" / "mlflow"


def test_default_config_points_outside_the_project_under_pytest() -> None:
    cfg = MLflowConfig()
    assert not cfg.sqlite_db_path.is_relative_to(REPO)
    assert not cfg.artifact_root.is_relative_to(REPO)


def test_direct_mlflow_use_is_redirected_too() -> None:
    assert REPO.name not in mlflow.get_tracking_uri()


@pytest.mark.parametrize("kwargs", [
    {"sqlite_db_path": MAIN_STORE / "mlflow.db"},
    {"artifact_root": MAIN_STORE / "artifacts"},
    {"sqlite_db_path": REPO / "mlflow.db"},
    {"artifact_root": REPO / "mlruns"},
])
def test_explicit_main_store_is_refused_under_pytest(kwargs: dict) -> None:
    with pytest.raises(RuntimeError, match="project MLflow store"):
        MLflowConfig(**kwargs)


def test_fail_closed_without_the_redirect_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CREDIT_RISK_MLFLOW_DIR", raising=False)
    with pytest.raises(RuntimeError, match="project MLflow store"):
        CreditRiskTracker()
