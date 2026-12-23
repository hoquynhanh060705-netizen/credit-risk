"""Credit risk evaluation metrics module.

Implements core domain metrics:
- ROC-AUC: Receiver Operating Characteristic Area Under Curve
- Gini coefficient: 2 * ROC-AUC - 1
- Brier Score: Calibration mean squared error
- KS statistic: Kolmogorov-Smirnov discrimination power
- Log Loss: Binary cross-entropy
"""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_credit_risk_metrics(
    y_true: Any,
    y_prob: Any,
    decimals: int = 6,
) -> dict[str, float]:
    """Compute standard credit risk discrimination and calibration metrics.

    Args:
        y_true: True binary target array (0 = non-default, 1 = default).
        y_prob: Predicted default probability scores in range [0, 1].
        decimals: Decimal places to round results (default 6).

    Returns:
        dict containing 'roc_auc', 'gini', 'brier_score', 'ks_statistic', 'log_loss'.

    Raises:
        ValueError: If inputs are invalid, mismatched in length, empty, contain
            non-binary targets, or targets contain only a single class.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).ravel()

    if len(y_true_arr) == 0:
        raise ValueError("Inputs cannot be empty.")
    if len(y_true_arr) != len(y_prob_arr):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true_arr)}) vs y_prob ({len(y_prob_arr)})."
        )
    if np.isnan(y_true_arr).any() or np.isnan(y_prob_arr).any():
        raise ValueError("Inputs must not contain NaN values.")
    if np.isinf(y_true_arr).any() or np.isinf(y_prob_arr).any():
        raise ValueError("Inputs must not contain infinite values.")

    unique_targets = np.unique(y_true_arr)
    if not np.all(np.isin(unique_targets, [0.0, 1.0])):
        raise ValueError(f"y_true must contain only binary {0, 1} values, got {unique_targets}.")
    if len(unique_targets) < 2:
        raise ValueError("y_true must contain both positive (1) and negative (0) classes.")

    if (y_prob_arr < 0.0).any() or (y_prob_arr > 1.0).any():
        raise ValueError("y_prob values must be probabilities in [0.0, 1.0].")

    # 1. ROC-AUC
    auc = float(roc_auc_score(y_true_arr, y_prob_arr))

    # 2. Gini = 2 * AUC - 1
    gini = float(2.0 * auc - 1.0)

    # 3. Brier Score (mean squared calibration error, lower is better)
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    # 4. KS Statistic (maximum separation between default and non-default distributions)
    pos_probs = y_prob_arr[y_true_arr == 1.0]
    neg_probs = y_prob_arr[y_true_arr == 0.0]
    ks_res = ks_2samp(pos_probs, neg_probs)
    ks_stat = float(ks_res.statistic)

    # 5. Log loss (cross-entropy)
    loss = float(log_loss(y_true_arr, y_prob_arr))

    return {
        "roc_auc": round(auc, decimals),
        "gini": round(gini, decimals),
        "brier_score": round(brier, decimals),
        "ks_statistic": round(ks_stat, decimals),
        "log_loss": round(loss, decimals),
    }
