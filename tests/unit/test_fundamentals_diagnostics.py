"""TASK 03B, AC-2: the 8-record example of the addendum plus edge cases. Synthetic data only; no model is fitted."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from credit_risk.api import policy_guardrails
from credit_risk.api.repository import _classify_risk_and_recommendation
from credit_risk.evaluation import fundamentals_diagnostics as F
from credit_risk.mlops.metrics import compute_credit_risk_metrics
from credit_risk.mlops.stability import compute_psi
from credit_risk.models.calibration import compute_brier_score, compute_ece, compute_log_loss

P = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.70, 0.90])
Y = np.array([0, 0, 1, 0, 0, 1, 0, 1], dtype=np.int32)


def test_confusion_and_rates_at_half() -> None:
    r = F.confusion_rates(Y, P, 0.5)
    assert (r["TP"], r["FP"], r["FN"], r["TN"], r["n"]) == (2, 1, 1, 4, 8)
    assert r["accuracy"] == 0.75 and r["specificity"] == 0.8
    assert r["precision"] == pytest.approx(2 / 3, abs=1e-9) and r["recall"] == pytest.approx(2 / 3, abs=1e-9)
    assert r["f1"] == pytest.approx(2 / 3, abs=1e-9)


def test_zero_denominators_are_null() -> None:
    r = F.confusion_rates(Y, P, 1.1)  # nothing predicted positive
    assert r["precision"] is None and r["f1"] is None and r["recall"] == 0.0


def test_discrimination_and_loss_metrics() -> None:
    m = compute_credit_risk_metrics(Y, P, decimals=12)
    assert m["roc_auc"] == pytest.approx(11 / 15, abs=1e-9)
    assert m["gini"] == pytest.approx(7 / 15, abs=1e-9)
    assert m["ks_statistic"] == pytest.approx(7 / 15, abs=1e-9)
    assert average_precision_score(Y, P) == pytest.approx(13 / 18, abs=1e-9)
    assert compute_log_loss(Y, P) == pytest.approx(0.5567189042, abs=1e-9)
    assert compute_brier_score(Y, P) == 0.1953125


def test_ece_helper_equals_project_ece() -> None:
    assert F.ece_from_bins(Y, P, 2) == pytest.approx(0.11875, abs=1e-12)
    assert compute_ece(Y, P, 2) == pytest.approx(0.11875, abs=1e-12)
    rng = np.random.default_rng(1)
    p = np.round(rng.random(5000), 2)  # many ties
    y = (rng.random(5000) < p).astype(np.int32)
    assert round(F.ece_from_bins(y, p, 10), 6) == compute_ece(y, p, 10)


def test_murphy_decomposition_two_bins() -> None:
    m = F.murphy_decomposition(Y, P, 2)
    assert m["reliability"] == pytest.approx(0.015078125, abs=1e-12)
    assert m["resolution"] == pytest.approx(0.015625, abs=1e-12)
    assert m["uncertainty"] == pytest.approx(0.234375, abs=1e-12)
    assert m["residual"] == pytest.approx(-0.038515625, abs=1e-12)


def test_oracle_and_constant_references() -> None:
    b = F.reference_baselines(Y, train_stop_rate=0.25)
    assert b["oracle_brier"] == pytest.approx(0.234375, abs=1e-12)
    assert b["oracle_log_loss"] == pytest.approx(0.6615632382, abs=1e-9)
    assert b["random_ap"] == 0.375 and b["always_zero_accuracy"] == 0.625
    assert b["train_stop_constant_brier"] == pytest.approx(np.mean((0.25 - Y) ** 2), abs=1e-12)
    assert b["train_stop_constant_log_loss"] == pytest.approx(compute_log_loss(Y, np.full(8, 0.25)), abs=1e-12)


def test_tiers_borrowed_cuts_and_policy_agreement() -> None:
    rows = F.tier_table(Y, P, (0.15, 0.35, 0.65))
    assert sum(r["n"] for r in rows) == 8
    assert sum(r["n"] * r["default_rate"] for r in rows if r["n"]) == pytest.approx(3.0, abs=1e-12)
    assert F.POLICY_THRESHOLDS[0] == policy_guardrails.APPROVAL_PD_MAX and F.POLICY_THRESHOLDS[2] == policy_guardrails.DECLINE_PD_MIN
    for pd_ in (0.0, 0.0299, 0.03, 0.0799, 0.08, 0.1499, 0.15, 0.9):
        expected = _classify_risk_and_recommendation(pd_)[0].value
        got = [r["tier"] for r in F.tier_table(np.array([0]), np.array([pd_])) if r["n"]]
        assert got == [expected], pd_


def test_fisher_matches_finite_difference_hessian() -> None:
    z = F.platt_logit(P)

    def nll(a: float, b: float) -> float:
        eta = a * z + b
        return float(-np.sum(Y * eta - np.logaddexp(0, eta)))

    h = 1e-4
    daa = (nll(1 + h, 0) - 2 * nll(1, 0) + nll(1 - h, 0)) / h**2
    dbb = (nll(1, h) - 2 * nll(1, 0) + nll(1, -h)) / h**2
    dab = (nll(1 + h, h) - nll(1 + h, -h) - nll(1 - h, h) + nll(1 - h, -h)) / (4 * h**2)
    out = F.platt_fisher(z, 1.0, 0.0)
    np.testing.assert_allclose(np.array(out["information"]), np.array([[daa, dab], [dab, dbb]]), rtol=1e-5)
    assert out["valid"] and out["inversion_residual_max"] <= 1e-10 and out["se_type"] == "curvature_at_stored_params"
    assert all(b["low"] < b["pd"] < b["high"] for b in out["pd_bands"]) and len(out["pd_bands"]) == 6


def test_degenerate_information_gives_no_standard_error() -> None:
    out = F.platt_fisher(np.full(4, -2.0), 1.0, 0.0)
    assert out["valid"] is False and "se_A" not in out and "pd_bands" not in out


def test_gradient_on_eight_records_is_not_stationary() -> None:
    g = F.platt_gradient(F.platt_logit(P), Y, 1.0, 0.0)
    assert g["grad_over_n"][1] * 8 == pytest.approx(-0.25, abs=1e-9)
    assert g["fd_check"]["pass"] and g["repeat_bitwise_identical"] and g["finite"]
    assert g["diagnostic_status"] == "STATIONARITY_REFERENCE_NOT_MET" and g["stationarity_reference_met"] is False


def test_constructed_zero_gradient_is_stationary() -> None:
    g = F.platt_gradient(np.array([1.0, 1.0, -1.0, -1.0]), np.array([1, 0, 1, 0]), 0.0, 0.0)
    assert g["grad_over_n"] == [0.0, 0.0]
    assert g["diagnostic_status"] == "STATIONARITY_REFERENCE_MET"


def test_reference_reproduction_sign_and_tolerance() -> None:
    g = F.platt_gradient(F.platt_logit(P), Y, 1.0, 0.0)
    ref, norm = g["grad_over_n"], g["grad_l2_over_n"]
    same = F.reproduce_reference(g, ref, norm)
    assert same["pass"] and same["sign_convention"] == 1
    flipped = F.reproduce_reference(g, [-v for v in ref], norm)
    assert flipped["pass"] and flipped["sign_convention"] == -1
    assert not F.reproduce_reference(g, [ref[0], -ref[1]], norm)["pass"]  # one common sign only
    assert not F.reproduce_reference(g, [ref[0] + 1e-8, ref[1]], norm)["pass"]


def test_psi_example() -> None:
    assert compute_psi([50, 30, 20], [40, 30, 30])[0] == pytest.approx(0.0628608, abs=1e-6)


def test_wilson_for_three_of_eight() -> None:
    z = F.Z_WILSON
    centre = (3 / 8 + z * z / 16) / (1 + z * z / 8)
    half = z * np.sqrt((3 / 8) * (5 / 8) / 8 + z * z / (4 * 64)) / (1 + z * z / 8)
    low, high = F.wilson_interval(3, 8)
    assert low == pytest.approx(centre - half, abs=1e-12) and high == pytest.approx(centre + half, abs=1e-12)
    assert low == pytest.approx(0.1368, abs=1e-4) and high == pytest.approx(0.6943, abs=1e-4)


def test_bootstrap_is_reproducible_and_covers_the_estimate() -> None:
    rng = np.random.default_rng(3)
    p = rng.beta(1, 9, 4000)
    y = (rng.random(4000) < p).astype(np.int32)
    months = np.where(np.arange(4000) < 3000, "2020-01", "2020-02")
    a = F.bootstrap_ci(y, {"raw": p, "calibrated": p}, months, n_boot=60, seed=11)
    b = F.bootstrap_ci(y, {"raw": p, "calibrated": p}, months, n_boot=60, seed=11)
    assert a == b and a["degenerate"] == 0
    assert all(r["ci_low"] <= r["estimate"] <= r["ci_high"] for r in a["ci"] if r["metric"] != "ece_10")  # ECE is biased upwards
    raw = {r["metric"]: (r["ci_low"], r["ci_high"]) for r in a["ci"] if r["score_type"] == "raw"}
    cal = {r["metric"]: (r["ci_low"], r["ci_high"]) for r in a["ci"] if r["score_type"] == "calibrated"}
    assert raw == cal  # paired: identical scores give identical intervals
    assert all(r["flag"] == "LOW_N" for r in a["ci"] if r["metric"].startswith("calibration_gap_2020"))
