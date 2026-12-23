"""Unit tests for credit risk evaluation metrics."""

import numpy as np
import pytest

from credit_risk.mlops.metrics import compute_credit_risk_metrics


def test_metrics_perfect_discrimination() -> None:
    """Perfect ranking should yield AUC=1.0, Gini=1.0, KS=1.0."""
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.05, 0.10, 0.15, 0.80, 0.85, 0.90]

    metrics = compute_credit_risk_metrics(y_true, y_prob)

    assert metrics["roc_auc"] == 1.0
    assert metrics["gini"] == 1.0
    assert metrics["ks_statistic"] == 1.0
    assert metrics["brier_score"] < 0.05
    assert metrics["log_loss"] < 0.25


def test_metrics_random_guess() -> None:
    """Equal predictions should yield AUC=0.5, Gini=0.0, KS=0.0."""
    y_true = [0, 0, 1, 1]
    y_prob = [0.5, 0.5, 0.5, 0.5]

    metrics = compute_credit_risk_metrics(y_true, y_prob)

    assert metrics["roc_auc"] == 0.5
    assert metrics["gini"] == 0.0
    assert metrics["ks_statistic"] == 0.0
    assert metrics["brier_score"] == 0.25


def test_metrics_inverted_prediction() -> None:
    """Worst ranking should yield AUC=0.0, Gini=-1.0."""
    y_true = [0, 0, 1, 1]
    y_prob = [0.9, 0.8, 0.2, 0.1]

    metrics = compute_credit_risk_metrics(y_true, y_prob)

    assert metrics["roc_auc"] == 0.0
    assert metrics["gini"] == -1.0


def test_metrics_known_numerical_values() -> None:
    """Verify exact formula alignment on synthetic cohort."""
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.8, 0.4, 0.7])

    metrics = compute_credit_risk_metrics(y_true, y_prob)

    # AUC for pairs: (0.1 < 0.8: win), (0.1 < 0.7: win), (0.4 < 0.8: win), (0.4 < 0.7: win) => 4/4 = 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["gini"] == 1.0
    # Expected brier: ((0.1-0)^2 + (0.8-1)^2 + (0.4-0)^2 + (0.7-1)^2) / 4 = (0.01 + 0.04 + 0.16 + 0.09) / 4 = 0.075
    assert metrics["brier_score"] == 0.075


@pytest.mark.parametrize(
    "y_true, y_prob, err_match",
    [
        ([], [], "Inputs cannot be empty"),
        ([0, 1], [0.5], "Length mismatch"),
        ([0, 1], [np.nan, 0.5], "must not contain NaN"),
        ([np.inf, 1], [0.5, 0.5], "must not contain infinite"),
        ([0, 0, 0], [0.1, 0.2, 0.3], "both positive.*and negative"),
        ([1, 1, 1], [0.1, 0.2, 0.3], "both positive.*and negative"),
        ([0, 2], [0.1, 0.5], "only binary"),
        ([0, 1], [-0.1, 0.5], "probabilities in \\[0.0, 1.0\\]"),
        ([0, 1], [0.5, 1.1], "probabilities in \\[0.0, 1.0\\]"),
    ],
)
def test_metrics_validation_errors(y_true: list, y_prob: list, err_match: str) -> None:
    """All invalid inputs must raise clear descriptive ValueErrors."""
    with pytest.raises(ValueError, match=err_match):
        compute_credit_risk_metrics(y_true, y_prob)
