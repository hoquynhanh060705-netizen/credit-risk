"""Unit tests for Probability Calibration Module (Experiment E02)."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.models.calibration import (
    PROB_MAX,
    PROB_MIN,
    ProbabilityCalibrator,
    compute_brier_score,
    compute_ece,
    compute_expected_calibration_error,
    compute_log_loss,
    compute_monthly_calibration_summary,
    evaluate_calibration_metrics,
)


@pytest.fixture
def synthetic_scores_and_labels():
    np.random.seed(42)
    n = 10000
    # Simulate uncalibrated scores
    raw_scores = np.random.beta(0.5, 10.0, size=n)
    true_probs = np.clip(raw_scores * 1.3 + 0.01, 0.0, 1.0)
    y_true = (np.random.rand(n) < true_probs).astype(int)

    # Split into stop (fit) and val (test)
    scores_fit, scores_val = raw_scores[:5000], raw_scores[5000:]
    y_fit, y_val = y_true[:5000], y_true[5000:]
    return scores_fit, y_fit, scores_val, y_val


def test_platt_scaling_fit_and_monotonicity(synthetic_scores_and_labels):
    scores_fit, y_fit, scores_val, y_val = synthetic_scores_and_labels
    calibrator = ProbabilityCalibrator(method="platt")
    calibrator.fit(scores_fit, y_fit)

    assert calibrator.is_fitted
    assert calibrator.params["method"] == "platt"
    assert calibrator.params["A"] > 0.0

    p_cal = calibrator.predict_proba(scores_val)
    assert len(p_cal) == len(scores_val)
    assert np.all(p_cal >= PROB_MIN)
    assert np.all(p_cal <= PROB_MAX)

    # Strict monotonicity check on validation set
    auc_raw = roc_auc_score(y_val, scores_val)
    auc_cal = roc_auc_score(y_val, p_cal)
    assert abs(auc_cal - auc_raw) < 1e-5


def test_shift_scaling_fit_and_monotonicity(synthetic_scores_and_labels):
    scores_fit, y_fit, scores_val, y_val = synthetic_scores_and_labels
    calibrator = ProbabilityCalibrator(method="shift")
    calibrator.fit(scores_fit, y_fit)

    assert calibrator.is_fitted
    assert calibrator.params["method"] == "shift"
    assert "b" in calibrator.params

    p_cal = calibrator.predict_proba(scores_val)
    auc_raw = roc_auc_score(y_val, scores_val)
    auc_cal = roc_auc_score(y_val, p_cal)
    assert abs(auc_cal - auc_raw) < 1e-5


def test_isotonic_regression_fit_and_bounds(synthetic_scores_and_labels):
    scores_fit, y_fit, scores_val, y_val = synthetic_scores_and_labels
    calibrator = ProbabilityCalibrator(method="isotonic")
    calibrator.fit(scores_fit, y_fit)

    assert calibrator.is_fitted
    assert calibrator.params["method"] == "isotonic"
    assert len(calibrator.params["x_thresholds"]) > 0

    p_cal = calibrator.predict_proba(scores_val)
    assert np.all(p_cal >= PROB_MIN)
    assert np.all(p_cal <= PROB_MAX)

    auc_raw = roc_auc_score(y_val, scores_val)
    auc_cal = roc_auc_score(y_val, p_cal)
    # Isotonic allows small step-tie degradation on out-of-sample data (tested on 5k sample)
    assert abs(auc_cal - auc_raw) < 0.005


def test_json_serialization_roundtrip(synthetic_scores_and_labels):
    scores_fit, y_fit, scores_val, y_val = synthetic_scores_and_labels
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for method in ("platt", "shift", "isotonic"):
            cal = ProbabilityCalibrator(method=method)
            cal.fit(scores_fit, y_fit)
            p1 = cal.predict_proba(scores_val)

            json_path = tmp_path / f"cal_{method}.json"
            cal.to_json(json_path)

            # Reload from JSON
            cal_reloaded = ProbabilityCalibrator.from_json(json_path)
            p2 = cal_reloaded.predict_proba(scores_val)

            np.testing.assert_array_equal(p1, p2)  # 100% identical after JSON round-trip

            cal.save_json(tmp_path / f"cal2_{method}.json")  # contract names save_json / load_json
            np.testing.assert_array_equal(ProbabilityCalibrator.load_json(tmp_path / f"cal2_{method}.json").predict_proba(scores_val), p1)
            assert "pickle" not in (tmp_path / f"cal_{method}.json").read_text(encoding="utf-8").lower()


def test_monthly_calibration_summary():
    dates = pd.to_datetime(["2020-01-15", "2020-01-20", "2020-02-10", "2020-02-15"])
    y_true = np.array([0, 1, 0, 0])
    preds = {
        "raw": np.array([0.02, 0.04, 0.01, 0.03]),
        "cal": np.array([0.03, 0.06, 0.02, 0.04]),
    }
    summary = compute_monthly_calibration_summary(y_true, preds, dates)
    assert len(summary) == 2
    assert summary[0]["month"] == "2020-01"
    assert summary[0]["rows"] == 2
    assert summary[0]["defaults"] == 1
    assert "raw" in summary[0]["models"]
    assert "cal" in summary[0]["models"]


@pytest.mark.parametrize("method", ["platt", "shift"])
def test_platt_and_shift_are_strictly_increasing(synthetic_scores_and_labels, method):
    scores_fit, y_fit, _, _ = synthetic_scores_and_labels
    cal = ProbabilityCalibrator(method=method).fit(scores_fit, y_fit)
    grid = np.linspace(0.001, 0.9, 500)  # inside the numerically distinguishable range
    out = cal.predict_proba(grid)
    assert np.all(np.diff(out) > 0)


def test_isotonic_never_outputs_exact_zero_or_one_and_clamps_extremes():
    rng = np.random.default_rng(0)
    s = np.sort(rng.random(2000))
    y = (s > 0.7).astype(int)  # low scores are all negatives -> raw isotonic = exactly 0
    cal = ProbabilityCalibrator(method="isotonic").fit(s, y)
    out = cal.predict_proba(np.array([0.0, 0.01, 0.5, 0.99, 1.0, 5.0, -3.0]))
    assert out.min() >= PROB_MIN and out.max() <= PROB_MAX and not np.any(out == 0.0) and not np.any(out == 1.0)
    for method in ("platt", "shift"):  # also clamps degenerate raw scores 0 and 1 (log 0 guard)
        c = ProbabilityCalibrator(method=method).fit(s, (rng.random(2000) < s).astype(int))
        extreme = c.predict_proba(np.array([0.0, 1.0]))
        assert np.all((extreme >= PROB_MIN) & (extreme <= PROB_MAX)) and np.all(np.isfinite(extreme))


def test_metric_helpers_match_references():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.0])  # exact 0 on a positive must not explode
    assert np.isfinite(compute_log_loss(y, p)) and compute_log_loss(y, p) < 20
    assert compute_brier_score(y, p) == pytest.approx(np.mean((np.clip(p, PROB_MIN, PROB_MAX) - y) ** 2))
    assert 0.0 <= compute_ece(y, p, n_bins=3) <= 1.0
    assert compute_ece(y, p, n_bins=3) == compute_expected_calibration_error(y, p, n_bins=3)


def test_shift_matches_closed_form_mean_matching(synthetic_scores_and_labels):
    from credit_risk.models.calibration import _safe_logit

    scores_fit, y_fit, _, _ = synthetic_scores_and_labels
    cal = ProbabilityCalibrator(method="shift").fit(scores_fit, y_fit)
    # at the NLL optimum the mean calibrated probability equals the empirical rate
    assert cal.predict_proba(scores_fit).mean() == pytest.approx(y_fit.mean(), abs=1e-4)
    assert cal.params["b"] > 0  # synthetic scores under-predict

