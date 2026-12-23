"""SPEC-E05-ENSEMBLE-V1 Rev 2: heterogeneous ensemble (4 methods), Holm-Bonferroni, exact sign test, diagnostics."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.models.calibration import PROB_MAX, PROB_MIN
from credit_risk.models.ensemble import (
    METHODS,
    W_GRID,
    HeterogeneousEnsemble,
    compute_diversity_diagnostics,
    exact_binomial_sign_test,
    holm_bonferroni_correction,
)


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two correlated, informative, miscalibrated predictors of a ~6% default rate."""
    rng = np.random.default_rng(0)
    n = 8_000
    latent = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(latent * 1.2 - 3.0)))).astype(np.int32)
    p1 = 1 / (1 + np.exp(-(0.8 * latent + 0.6 * rng.normal(size=n) - 2.2)))  # GBDT-like, over-predicts
    p2 = 1 / (1 + np.exp(-(0.7 * latent + 0.7 * rng.normal(size=n) - 2.4)))  # DL-like
    return p1, p2, y


@pytest.mark.parametrize("method", METHODS)
def test_all_four_ensemble_methods_fit_and_monotonicity(data, method) -> None:
    p1, p2, y = data
    ens = HeterogeneousEnsemble(method).fit(p1, p2, y)
    pred = ens.predict_proba(p1, p2)
    assert pred.shape == p1.shape and np.isfinite(pred).all()
    assert roc_auc_score(y, pred) > max(roc_auc_score(y, p1), roc_auc_score(y, p2)) - 1e-3  # blending does not lose rank power
    if method == "logit_stack":
        assert ens.params["beta_gbdt"] > 0 and ens.params["beta_dl"] > 0 and ens.calibrator is None
    else:
        assert ens.calibrator.params["A"] > 0
    if method == "prob_blend":
        assert 0.0 <= ens.params["w"] <= 1.0
    if method == "equal_logit":
        assert ens.params["w"] == 0.5
    # monotone in each input (all weights >= 0): raising either model's score never lowers the output
    base = ens.predict_proba(np.array([0.05]), np.array([0.05]))[0]
    assert ens.predict_proba(np.array([0.08]), np.array([0.05]))[0] >= base
    assert ens.predict_proba(np.array([0.05]), np.array([0.08]))[0] >= base


@pytest.mark.parametrize("method", METHODS)
def test_ensemble_probability_clipping_and_extreme_inputs(data, method) -> None:
    p1, p2, y = data
    ens = HeterogeneousEnsemble(method).fit(p1, p2, y)
    extreme = np.array([0.0, 1e-12, 0.5, 1.0 - 1e-12, 1.0])
    out = ens.predict_proba(extreme, extreme[::-1])
    assert np.isfinite(out).all() and out.min() >= PROB_MIN and out.max() <= PROB_MAX
    with pytest.raises(ValueError, match="finite"):
        ens.predict_proba(np.array([np.nan]), np.array([0.1]))


@pytest.mark.parametrize("method", METHODS)
def test_ensemble_json_round_trip_utf8_exact_parity(data, method) -> None:
    p1, p2, y = data
    ens = HeterogeneousEnsemble(method).fit(p1, p2, y)
    # Use tempfile.TemporaryDirectory instead of pytest's tmp_path to avoid Windows WinError 5 on shared basetemp
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "Đồ án" / "ensemble_params.json"  # non-ASCII directory: UTF-8 I/O must hold on Windows
        ens.to_json(path)
        assert b"pickle" not in path.read_bytes()
        loaded = HeterogeneousEnsemble.from_json(path)
        assert np.array_equal(ens.predict_proba(p1, p2), loaded.predict_proba(p1, p2))  # bit-exact
        assert loaded.to_dict() == ens.to_dict()


def test_inductive_ecdf_rank_is_strictly_inductive_and_uses_grid_search(data) -> None:
    p1, p2, y = data
    ens = HeterogeneousEnsemble("ecdf_rank").fit(p1, p2, y)
    assert len(ens.params["ecdf_knots"]["gbdt"]) == 1001 and len(ens.params["ecdf_knots"]["dl"]) == 1001
    assert ens.params["w_rank"] in set(W_GRID.tolist())  # deterministic 101-point grid, not a scalar optimiser
    best = max(
        roc_auc_score(y, (1 - w) * np.interp(p1, ens.params["ecdf_knots"]["gbdt"], np.linspace(0, 1, 1001))
                      + w * np.interp(p2, ens.params["ecdf_knots"]["dl"], np.linspace(0, 1, 1001)))
        for w in W_GRID
    )
    assert ens.params["train_auc_grid_max"] == pytest.approx(best, abs=1e-12)
    # inductive: a row's score does not depend on which other rows are scored with it
    batch = ens.predict_proba(p1[:500], p2[:500])
    single = np.array([ens.predict_proba(p1[i : i + 1], p2[i : i + 1])[0] for i in range(0, 500, 50)])
    assert np.array_equal(batch[::50], single)
    # refitting is deterministic
    again = HeterogeneousEnsemble("ecdf_rank").fit(p1, p2, y)
    assert again.params["w_rank"] == ens.params["w_rank"]


def test_holm_bonferroni_and_exact_binomial_sign_test() -> None:
    res = holm_bonferroni_correction({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5})
    assert [res[k]["p_adj"] for k in "abcd"] == pytest.approx([0.004, 0.06, 0.08, 0.5])  # monotone step-down
    assert [res[k]["reject"] for k in "abcd"] == [True, False, False, False]
    assert list(res) == ["a", "b", "c", "d"]
    assert holm_bonferroni_correction({"x": 0.9})["x"]["p_adj"] == 0.9

    sign = exact_binomial_sign_test(np.arange(13) + 1.0, np.arange(13) * 1.0)  # 13/13 wins
    assert (sign["wins"], sign["losses"], sign["ties"]) == (13, 0, 0)
    assert sign["p_value"] == pytest.approx(2 * 0.5**13)  # 2.44e-4
    tied = exact_binomial_sign_test(np.array([1.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0]))
    assert (tied["wins"], tied["ties"]) == (1, 2) and tied["p_value"] == pytest.approx(1.0)
    assert exact_binomial_sign_test(np.ones(3), np.ones(3))["p_value"] == 1.0

    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.1).astype(int)
    p = np.clip(0.1 + 0.05 * rng.normal(size=5000), 0.01, 0.99)
    diag = compute_diversity_diagnostics(y, p, np.clip(p + 0.02 * rng.normal(size=5000), 0.01, 0.99))
    assert {"residual_pearson", "score_spearman", "score_pearson", "logodds_pearson", "condition_number"} <= set(diag)
    assert diag["condition_number"] >= 1.0 and 0.5 < diag["score_pearson"] <= 1.0


def test_rejects_non_positive_stacking_weights_or_mismatched_lengths(data) -> None:
    p1, p2, y = data
    with pytest.raises(ValueError, match="positive"):
        HeterogeneousEnsemble("logit_stack").fit(p1, 1.0 - p2, y)  # anti-informative DL -> beta_2 < 0
    with pytest.raises(ValueError, match="Length mismatch"):
        HeterogeneousEnsemble("equal_logit").fit(p1[:-1], p2, y)
    with pytest.raises(ValueError, match="Length mismatch"):
        HeterogeneousEnsemble("equal_logit").fit(p1, p2, y[:-1])
    with pytest.raises(ValueError, match="both classes"):
        HeterogeneousEnsemble("prob_blend").fit(p1, p2, np.zeros_like(y))
    with pytest.raises(ValueError, match="Unsupported"):
        HeterogeneousEnsemble("bogus")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        HeterogeneousEnsemble("equal_logit").predict_proba(p1, p2)


def test_strict_supremum_tolerance_rejects_1e7_at_0_1() -> None:
    """Regression test for R22 AC-E05-01: rtol=0.0 ensures 1e-7 delta at p=0.1 fails max|delta| <= 1e-12."""
    v5_stop = np.array([0.1, 0.2, 0.05], dtype=np.float64)
    rescored_bad = v5_stop + np.array([1e-7, 0.0, 0.0], dtype=np.float64)
    delta_bad = float(np.max(np.abs(rescored_bad - v5_stop)))
    assert delta_bad > 1e-12
    assert not np.allclose(v5_stop, rescored_bad, rtol=0.0, atol=1e-12)

    rescored_ok = v5_stop + np.array([5e-13, 0.0, 0.0], dtype=np.float64)
    delta_ok = float(np.max(np.abs(rescored_ok - v5_stop)))
    assert np.isfinite(delta_ok) and delta_ok <= 1e-12
    assert np.allclose(v5_stop, rescored_ok, rtol=0.0, atol=1e-12)
