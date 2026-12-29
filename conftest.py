import os
import tempfile
from pathlib import Path
import pytest
from credit_risk.silver import storage


def pytest_configure(config: pytest.Config) -> None:
    """Ensure pytest basetemp defaults to a clean OS temporary directory if not explicitly provided."""
    # MLflow isolation: one throwaway store per session, inherited by subprocesses.
    mlflow_dir = Path(tempfile.mkdtemp(prefix="cr_pytest_mlflow_"))
    os.environ["CREDIT_RISK_MLFLOW_DIR"] = str(mlflow_dir)
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(mlflow_dir / 'mlflow.db').as_posix()}"
    if not config.option.basetemp:
        default_base = Path(tempfile.gettempdir()) / "st2_pytest_temp"
        default_base.mkdir(parents=True, exist_ok=True)
        config.option.basetemp = str(default_base)


@pytest.fixture(autouse=True)
def _bind_test_harness_isolated_root(request):
    """Automatically binds tmp_path or silver_base_dir to storage._TEST_HARNESS_ISOLATED_ROOT for each test."""
    if "tmp_path" in request.fixturenames:
        tp = request.getfixturevalue("tmp_path")
        storage._TEST_HARNESS_ISOLATED_ROOT = tp.resolve()
        try:
            yield
        finally:
            storage._TEST_HARNESS_ISOLATED_ROOT = None
    elif "silver_base_dir" in request.fixturenames:
        sbd = request.getfixturevalue("silver_base_dir")
        storage._TEST_HARNESS_ISOLATED_ROOT = sbd.parent.resolve()
        try:
            yield
        finally:
            storage._TEST_HARNESS_ISOLATED_ROOT = None
    else:
        yield
