"""MLflow configuration for Credit Risk Lean MLOps.

Offline-first SQLite tracking and local artifact storage configuration.
Zero external cloud or background daemon dependency.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _resolve_repo_root() -> Path:
    """Resolve the git repository root directory."""
    # Look upward from current file until pyproject.toml or .git is found
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return Path.cwd().resolve()


def _refuse_project_store_under_pytest(*paths: Path) -> None:
    """Fail closed: a test run must never open the project's own MLflow store."""
    if "pytest" not in sys.modules and "PYTEST_CURRENT_TEST" not in os.environ:
        return
    root = _resolve_repo_root()
    protected = (root / "05_artifacts" / "mlflow", root / "mlflow.db", root / "mlruns")
    for path in paths:
        if any(path.is_relative_to(p) for p in protected):
            raise RuntimeError(f"Refusing to use the project MLflow store under pytest: {path}")


@dataclass
class MLflowConfig:
    """Configuration for local offline-first MLflow tracking and registry."""

    repo_root: Path = field(default_factory=_resolve_repo_root)
    sqlite_db_path: Path | None = None
    artifact_root: Path | None = None
    default_experiment_name: str = "credit_risk_gold_models"

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).resolve()
        # CREDIT_RISK_MLFLOW_DIR moves the default store (set by conftest.py for every pytest session).
        override = os.environ.get("CREDIT_RISK_MLFLOW_DIR")
        store = Path(override).resolve() if override else self.repo_root / "05_artifacts" / "mlflow"
        if self.sqlite_db_path is None:
            self.sqlite_db_path = store / "mlflow.db"
        else:
            self.sqlite_db_path = Path(self.sqlite_db_path).resolve()

        if self.artifact_root is None:
            self.artifact_root = store / "artifacts"
        else:
            self.artifact_root = Path(self.artifact_root).resolve()

        _refuse_project_store_under_pytest(self.sqlite_db_path, self.artifact_root)

    @property
    def tracking_uri(self) -> str:
        """Return the formatted SQLite tracking URI for MLflow."""
        # Using posix path format ensures compatibility on Windows and POSIX
        posix_path = self.sqlite_db_path.as_posix()
        return f"sqlite:///{posix_path}"

    @property
    def artifact_uri(self) -> str:
        """Return the formatted file URI for artifact root."""
        return self.artifact_root.as_uri()

    def ensure_directories(self) -> None:
        """Create parent directories for the SQLite DB and artifact store."""
        if self.sqlite_db_path is not None:
            self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.artifact_root is not None:
            self.artifact_root.mkdir(parents=True, exist_ok=True)

    def setup_environment(self) -> None:
        """Set environment flags for clean and silent MLflow execution."""
        self.ensure_directories()
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        os.environ["MLFLOW_TRACKING_URI"] = self.tracking_uri
