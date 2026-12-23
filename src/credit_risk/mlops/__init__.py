"""Lean MLOps module for Credit Risk.

Provides local SQLite MLflow tracking, Credit Risk domain evaluation metrics,
Model Registry versioning, and Champion vs Challenger decision support.
"""

from credit_risk.mlops.config import MLflowConfig
from credit_risk.mlops.metrics import compute_credit_risk_metrics
from credit_risk.mlops.stability import (
    DomainStabilityMonitor,
    FeatureDistributionSpec,
    FeatureStabilityResult,
    StabilityReport,
    StabilityThresholds,
    compute_psi,
    fit_distribution_spec,
)


def __getattr__(name: str):
    """Lazy tracker exports: importing metrics/stability must not import mlflow (e.g. on Kaggle)."""
    if name in ("CreditRiskTracker", "ModelComparisonResult"):
        from credit_risk.mlops import tracker

        return getattr(tracker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MLflowConfig",
    "CreditRiskTracker",
    "ModelComparisonResult",
    "compute_credit_risk_metrics",
    "StabilityThresholds",
    "FeatureDistributionSpec",
    "FeatureStabilityResult",
    "StabilityReport",
    "DomainStabilityMonitor",
    "compute_psi",
    "fit_distribution_spec",
]
