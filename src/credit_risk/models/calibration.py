"""Probability Calibration Module for Credit Risk Default Models (Experiment E02).

Implements post-hoc probability calibration techniques for GBDT models:
1. Platt Scaling: Logistic calibration on log-odds (unregularized, A > 0 enforced).
2. Intercept-only Shift: Parimonious shift b with fixed A = 1.0 (CCI 2026).
3. Isotonic Regression: Non-parametric piecewise monotonic mapping (PAVA).

All calibrators enforce output probability clipping in [1e-6, 1 - 1e-6] to
strictly prevent log(0) cross-entropy explosions. Parameters are fully
serializable to JSON (git-trackable without .pkl binaries).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

PROB_MIN = 1e-6
PROB_MAX = 1.0 - 1e-6
LOGIT_INPUT_CLIP = 1e-7


def _safe_logit(p: np.ndarray) -> np.ndarray:
    """Compute numerically stable logit z = ln(p / (1 - p))."""
    p_clipped = np.clip(p, LOGIT_INPUT_CLIP, 1.0 - LOGIT_INPUT_CLIP)
    return np.log(p_clipped / (1.0 - p_clipped))


def _safe_sigmoid(z: np.ndarray) -> np.ndarray:
    """Compute numerically stable sigmoid sigma(z) = 1 / (1 + exp(-z))."""
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z)),
    )


@dataclass
class CalibrationMetrics:
    """Container for probability calibration evaluation metrics."""

    brier_score: float
    log_loss: float
    roc_auc: float
    expected_calibration_error: float
    mean_predicted_pd: float
    empirical_default_rate: float
    overall_gap_pct: float


class ProbabilityCalibrator:
    """Post-hoc probability calibrator with full JSON parameter serialization."""

    def __init__(self, method: Literal["platt", "shift", "isotonic"]) -> None:
        if method not in ("platt", "shift", "isotonic"):
            raise ValueError(f"Unsupported calibration method '{method}'. Choose 'platt', 'shift', or 'isotonic'.")
        self.method = method
        self.params: dict[str, Any] = {}
        self.is_fitted: bool = False
        self._iso_model: IsotonicRegression | None = None

    def fit(self, y_score: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        """Fit calibration mapping on validation/holdout scores and binary labels.

        Args:
            y_score: Raw model predicted default probabilities in [0, 1].
            y_true: True binary target array {0, 1}.

        Returns:
            Self (fitted calibrator).
        """
        score_arr = np.asarray(y_score, dtype=np.float64).ravel()
        true_arr = np.asarray(y_true, dtype=np.int32).ravel()

        if len(score_arr) != len(true_arr):
            raise ValueError(f"Length mismatch: y_score ({len(score_arr)}) vs y_true ({len(true_arr)}).")
        if len(score_arr) == 0:
            raise ValueError("Input arrays cannot be empty.")
        if len(np.unique(true_arr)) < 2:
            raise ValueError("y_true must contain both positive (1) and negative (0) classes.")

        z_score = _safe_logit(score_arr)

        if self.method == "platt":
            # Fit unregularized LogisticRegression on logits: P(Y=1 | z) = sigma(A * z + B)
            # Use C=1e9 to avoid FutureWarning on penalty=None
            lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
            lr.fit(z_score.reshape(-1, 1), true_arr)
            a_val = float(lr.coef_[0][0])
            b_val = float(lr.intercept_[0])
            if a_val <= 0.0:
                raise ValueError(f"Fitted Platt coefficient A={a_val:.6f} is not positive; violates monotonicity.")
            self.params = {"method": "platt", "A": a_val, "B": b_val}

        elif self.method == "shift":
            # Fix A = 1.0, optimize scalar intercept shift b minimizing Binary Cross-Entropy
            def nll_objective(b: float) -> float:
                p_hat = _safe_sigmoid(z_score + b)
                p_hat = np.clip(p_hat, PROB_MIN, PROB_MAX)
                return -float(np.mean(true_arr * np.log(p_hat) + (1 - true_arr) * np.log(1.0 - p_hat)))

            res = minimize_scalar(nll_objective, bounds=(-5.0, 5.0), method="bounded")
            b_val = float(res.x)
            self.params = {"method": "shift", "b": b_val}

        elif self.method == "isotonic":
            # PAVA non-parametric monotonic regression
            iso = IsotonicRegression(out_of_bounds="clip", y_min=PROB_MIN, y_max=PROB_MAX)
            iso.fit(score_arr, true_arr)
            self.params = {
                "method": "isotonic",
                "X_min": float(iso.X_min_),
                "X_max": float(iso.X_max_),
                "x_thresholds": [float(x) for x in iso.X_thresholds_],
                "y_thresholds": [float(y) for y in iso.y_thresholds_],
            }

        self.is_fitted = True
        return self

    def predict_proba(self, y_score: np.ndarray) -> np.ndarray:
        """Transform raw predicted scores into calibrated probabilities.

        Args:
            y_score: Array of raw predicted default probabilities in [0, 1].

        Returns:
            Calibrated probabilities strictly clipped to [1e-6, 1 - 1e-6].
        """
        if not self.is_fitted:
            raise RuntimeError("ProbabilityCalibrator must be fitted before predict_proba.")

        score_arr = np.asarray(y_score, dtype=np.float64).ravel()

        if self.method == "platt":
            z_score = _safe_logit(score_arr)
            p_cal = _safe_sigmoid(self.params["A"] * z_score + self.params["B"])
        elif self.method == "shift":
            z_score = _safe_logit(score_arr)
            p_cal = _safe_sigmoid(z_score + self.params["b"])
        elif self.method == "isotonic":
            # Pure numpy piecewise constant interpolation
            x_min = float(self.params["X_min"])
            x_max = float(self.params["X_max"])
            x_thresh = np.asarray(self.params["x_thresholds"], dtype=np.float64)
            y_thresh = np.asarray(self.params["y_thresholds"], dtype=np.float64)
            clipped_s = np.clip(score_arr, x_min, x_max)
            p_cal = np.interp(clipped_s, x_thresh, y_thresh)
        else:
            raise ValueError(f"Unknown method {self.method}")

        return np.clip(p_cal, PROB_MIN, PROB_MAX)

    def to_dict(self) -> dict[str, Any]:
        """Export parameters as plain serializable dictionary."""
        if not self.is_fitted:
            raise RuntimeError("Cannot export parameters of an unfitted calibrator.")
        return dict(self.params)

    def to_json(self, path: Path | str) -> None:
        """Save calibrator parameters to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    def save_json(self, path: Path | str) -> None:
        """Save parameters as pure JSON (no pickle)."""
        self.to_json(path)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbabilityCalibrator:
        """Instantiate a fitted calibrator from parameter dictionary."""
        if "calibrators" in data:  # E02 artifact: all fitted calibrators + the recommended one
            data = data["calibrators"][data.get("recommended_calibrator", "platt")]
        method = data.get("method")
        if method not in ("platt", "shift", "isotonic"):
            raise ValueError(f"Invalid method '{method}' in parameter dictionary.")
        inst = cls(method=method)
        inst.params = dict(data)
        inst.is_fitted = True
        return inst

    @classmethod
    def from_json(cls, path: Path | str) -> ProbabilityCalibrator:
        """Load a fitted calibrator from a JSON file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Calibrator parameter file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def load_json(cls, path: Path | str) -> ProbabilityCalibrator:
        """Alias of `from_json`."""
        return cls.from_json(path)


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score on probabilities clipped to [1e-6, 1-1e-6]."""
    return float(brier_score_loss(np.asarray(y_true, dtype=np.int32).ravel(), np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), PROB_MIN, PROB_MAX)))


def compute_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Log-loss on probabilities clipped to [1e-6, 1-1e-6] (never log 0)."""
    return float(log_loss(np.asarray(y_true, dtype=np.int32).ravel(), np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), PROB_MIN, PROB_MAX), labels=[0, 1]))


def compute_expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10, strategy: str = "quantile"
) -> float:
    """Compute Expected Calibration Error (ECE) across probability bins."""
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.asarray(y_prob, dtype=np.float64).ravel()
    n = len(y_t)
    if n == 0:
        return 0.0

    if strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.quantile(y_p, quantiles)
        bin_edges = np.unique(bin_edges)  # handle duplicates
    else:
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    for i in range(len(bin_edges) - 1):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (y_p >= low) & (y_p <= high) if i == len(bin_edges) - 2 else (y_p >= low) & (y_p < high)
        bin_size = int(np.sum(mask))
        if bin_size > 0:
            bin_acc = float(np.mean(y_t[mask]))
            bin_conf = float(np.mean(y_p[mask]))
            ece += (bin_size / n) * abs(bin_acc - bin_conf)

    return float(round(ece, 6))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error over `n_bins` quantile bins."""
    return compute_expected_calibration_error(y_true, y_prob, n_bins=n_bins)


def evaluate_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> CalibrationMetrics:
    """Calculate comprehensive discrimination and calibration metrics."""
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), PROB_MIN, PROB_MAX)

    brier = float(brier_score_loss(y_t, y_p))
    logloss = float(log_loss(y_t, y_p))
    auc = float(roc_auc_score(y_t, y_p))
    ece = compute_expected_calibration_error(y_t, y_p, n_bins=n_bins)
    mean_pd = float(np.mean(y_p))
    empirical_rate = float(np.mean(y_t))
    gap_pct = float(((mean_pd - empirical_rate) / empirical_rate) * 100.0) if empirical_rate > 0 else 0.0

    return CalibrationMetrics(
        brier_score=round(brier, 6),
        log_loss=round(logloss, 6),
        roc_auc=round(auc, 6),
        expected_calibration_error=round(ece, 6),
        mean_predicted_pd=round(mean_pd, 6),
        empirical_default_rate=round(empirical_rate, 6),
        overall_gap_pct=round(gap_pct, 2),
    )


def compute_monthly_calibration_summary(
    y_true: np.ndarray,
    predictions_dict: dict[str, np.ndarray],
    dates: pd.Series | np.ndarray,
) -> list[dict[str, Any]]:
    """Compute monthly breakdown of actual default rates vs mean predicted PD across models."""
    dt_series = pd.Series(pd.to_datetime(dates))
    df_meta = pd.DataFrame({
        "month": dt_series.dt.strftime("%Y-%m").values,
        "y_true": np.asarray(y_true, dtype=np.int32).ravel(),
    })
    for name, probs in predictions_dict.items():
        df_meta[f"prob_{name}"] = np.clip(np.asarray(probs, dtype=np.float64).ravel(), PROB_MIN, PROB_MAX)

    monthly_summary: list[dict[str, Any]] = []
    for month_val, group in df_meta.groupby("month", sort=True):
        actual_rate = float(group["y_true"].mean())
        entry: dict[str, Any] = {
            "month": str(month_val),
            "rows": int(len(group)),
            "defaults": int(group["y_true"].sum()),
            "actual_default_rate": round(actual_rate, 6),
            "models": {},
        }
        for name in predictions_dict:
            m_pd = float(group[f"prob_{name}"].mean())
            m_brier = float(brier_score_loss(group["y_true"], group[f"prob_{name}"]))
            gap_pct = float(((m_pd - actual_rate) / actual_rate) * 100.0) if actual_rate > 0 else 0.0
            entry["models"][name] = {
                "mean_pd": round(m_pd, 6),
                "gap_pct": round(gap_pct, 2),
                "brier": round(m_brier, 6),
            }
        monthly_summary.append(entry)

    return monthly_summary
