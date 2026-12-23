"""Unit tests for MultiFamilyEnsemble (E03, AC-E03-02/07/08). tempfile instead of tmp_path (Windows/Unicode safety)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import expit

from credit_risk.models.calibration import PROB_MAX, PROB_MIN, _safe_logit
from credit_risk.models.ensemble import MultiFamilyEnsemble, _nll_grad, fit_logit_betas


def _data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n)
    y = (rng.random(n) < expit(1.2 * latent - 2.5)).astype(int)
    noisy = lambda s: expit(latent + rng.normal(scale=s, size=n) - 2.5)  # noqa: E731  (three weaker views of the same signal)
    return y, {"lgb": noisy(0.6), "cb": noisy(0.9), "tabm": noisy(0.7)}


@pytest.mark.parametrize("method", ["logit_stack", "prob_blend"])
def test_initialization_and_monotonicity_m2_m3(method):
    y, s = _data()
    for names in (["lgb", "cb"], ["lgb", "cb", "tabm"]):
        ens = MultiFamilyEnsemble(method).fit({k: s[k] for k in names}, y)
        weights = ens.params["betas" if method == "logit_stack" else "weights"]
        assert list(weights) == names and all(v >= 0.0 for v in weights.values()) and sum(weights.values()) > 0.0
    with pytest.raises(ValueError):
        MultiFamilyEnsemble("bogus")


def test_analytic_gradient_matches_numeric():
    y, s = _data(n=500)
    z = np.column_stack([_safe_logit(s["lgb"]), _safe_logit(s["cb"])])
    x0 = np.array([-1.0, 0.7, 0.3])
    assert check_grad(lambda a: _nll_grad(a, z, y)[0], lambda a: _nll_grad(a, z, y)[1], x0) < 1e-6


def test_non_negative_constraint_actively_binds():
    y, s = _data()
    s["inv"] = np.where(y == 1, 0.02, 0.98)  # inversely related to risk: the unconstrained beta would be strongly negative
    ens = MultiFamilyEnsemble("logit_stack").fit(s, y)
    assert ens.params["betas"]["inv"] == 0.0
    assert ens.params["betas"]["lgb"] > 0.0


def test_output_probability_clipping():
    y, s = _data()
    for method in ("logit_stack", "prob_blend"):
        ens = MultiFamilyEnsemble(method).fit({"lgb": s["lgb"], "cb": s["cb"]}, y)
        out = ens.predict_proba({"lgb": np.array([0.0, 1.0, 0.5]), "cb": np.array([1.0, 0.0, 0.5])})
        assert np.isfinite(out).all() and out.min() >= PROB_MIN and out.max() <= PROB_MAX


def test_key_ordering_invariance_and_validation():
    y, s = _data()
    ens = MultiFamilyEnsemble("logit_stack").fit({"lgb": s["lgb"], "cb": s["cb"], "tabm": s["tabm"]}, y)
    a = ens.predict_proba({"lgb": s["lgb"], "cb": s["cb"], "tabm": s["tabm"]})
    b = ens.predict_proba({"tabm": s["tabm"], "lgb": s["lgb"], "cb": s["cb"]})
    assert np.array_equal(a, b)
    with pytest.raises(KeyError):
        ens.predict_proba({"lgb": s["lgb"], "cb": s["cb"]})  # missing key
    with pytest.raises(KeyError):
        ens.predict_proba({"lgb": s["lgb"], "cb": s["cb"], "tabm": s["tabm"], "extra": s["lgb"]})  # extra key
    with pytest.raises(RuntimeError):
        MultiFamilyEnsemble().predict_proba({"lgb": s["lgb"]})


def test_handles_perfect_collinearity():
    y, s = _data()
    ens = MultiFamilyEnsemble("logit_stack").fit({"a": s["lgb"], "b": s["lgb"]}, y)
    p = ens.predict_proba({"a": s["lgb"], "b": s["lgb"]})
    betas = np.array(list(ens.params["betas"].values()))
    assert np.isfinite(p).all() and np.isfinite(betas).all() and betas.sum() > 0.0
    # identical columns: only the sum of the betas is identified, so the output equals a single-model stack
    b0, beta = fit_logit_betas(_safe_logit(s["lgb"])[:, None], y.astype(float))
    assert np.allclose(p, expit(b0 + beta[0] * _safe_logit(s["lgb"])), atol=1e-4)


def test_prob_blend_convex_weights():
    y, s = _data()
    ens = MultiFamilyEnsemble("prob_blend").fit(s, y)
    w = np.array(list(ens.params["weights"].values()))
    assert w.sum() == pytest.approx(1.0, abs=1e-12) and (w >= 0.0).all()
    assert ens.calibrator is not None and ens.calibrator.params["A"] > 0.0


@pytest.mark.parametrize("method", ["logit_stack", "prob_blend"])
def test_json_roundtrip_utf8_parity(method):
    y, s = _data()
    ens = MultiFamilyEnsemble(method).fit(s, y)
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "ensemble.json"
        ens.to_json(path)
        assert path.read_bytes().decode("utf-8") and not list(Path(root).glob("*.pkl"))
        back = MultiFamilyEnsemble.from_json(path)
    assert back.model_names == ens.model_names
    assert np.allclose(back.predict_proba(s), ens.predict_proba(s), rtol=0.0, atol=1e-12)


def test_rejects_invalid_y_and_dimensions():
    y, s = _data()
    two = {"a": s["lgb"], "b": s["cb"]}
    for bad in (np.array([]), np.zeros(len(y), dtype=int), np.full(len(y), 2), y[:-1], np.where(y == 1, 0.5, 0.0)):
        with pytest.raises(ValueError):
            MultiFamilyEnsemble().fit(two, bad)
    with pytest.raises(ValueError):
        MultiFamilyEnsemble().fit({"a": s["lgb"]}, y)  # M < 2
    with pytest.raises(ValueError):
        MultiFamilyEnsemble().fit({"a": s["lgb"], "b": s["cb"][:-1]}, y)  # row mismatch
    with pytest.raises(ValueError):
        MultiFamilyEnsemble().fit({"a": s["lgb"], "b": np.where(s["cb"] > 0, np.nan, 0)}, y)  # NaN
