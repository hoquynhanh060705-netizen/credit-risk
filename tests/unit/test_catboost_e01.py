"""Unit tests for E01 CatBoost helpers (AC-E01-02/03/04/08). tempfile is used instead of tmp_path (Windows/Unicode safety)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.models.catboost_e01 import (
    MISSING_TOKEN,
    compute_time_decay_weights,
    kish_effective_sample_size,
    load_catboost_relative,
    make_pool,
    prepare_catboost_frame,
    save_catboost_relative,
    train_catboost_variant,
)

VOCAB = {"gender": ["F", "M"], "housing_type": []}


def test_categorical_mapping_empty_vocab_unseen_and_nan():
    df = pd.DataFrame({
        "gender": pd.Categorical(["F", None, "X", "M"], categories=["F", "M", "X"]),  # 'X' is not in the TRAIN_FIT vocabulary
        "housing_type": pd.Series([None, None, None, None], dtype=object),
        "num": [1.0, np.nan, 3.0, 4.0],
    })
    out = prepare_catboost_frame(df, VOCAB)
    assert out["gender"].tolist() == ["v:F", MISSING_TOKEN, MISSING_TOKEN, "v:M"]
    assert out["housing_type"].tolist() == [MISSING_TOKEN] * 4
    assert out["num"].dtype == np.float32 and np.isnan(out["num"].iloc[1])
    assert make_pool(out, VOCAB).get_cat_feature_indices() == [0, 1]  # no NaN in cat features: Pool builds


def test_infinite_numeric_is_rejected():
    with pytest.raises(ValueError, match="Inf"):
        prepare_catboost_frame(pd.DataFrame({"num": [1.0, np.inf]}), {})


def test_time_decay_weights_math_and_n_eff():
    dates = pd.Series(pd.date_range("2019-01-01", "2019-10-31", freq="D"))
    uniform = compute_time_decay_weights(dates, None)
    assert np.all(uniform == 1.0) and kish_effective_sample_size(uniform) == pytest.approx(len(dates))
    n_eff = []
    for half_life in (6.0, 3.0):
        w = compute_time_decay_weights(dates, half_life)
        assert abs(w.mean() - 1.0) < 1e-12
        assert np.all(np.diff(w) > 0)  # dates ascend => newer rows strictly heavier
        # un-normalised ratio of the oldest to the newest row is 2^(-age/half_life)
        age_m = (dates.max() - dates.min()).days / 30.0
        assert w[0] / w[-1] == pytest.approx(2.0 ** (-age_m / half_life))
        n_eff.append(kish_effective_sample_size(w))
    assert n_eff[1] < n_eff[0] < len(dates)  # stronger decay => fewer effective samples


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    g = rng.choice(["F", "M"], n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * x + (g == "M") - 2)))).astype(int)
    return pd.DataFrame({"x": x, "gender": g}), y


def test_smoke_training_reduces_loss_and_cbm_roundtrip():
    vocab = {"gender": ["F", "M"]}
    xa, ya = _toy(seed=1)
    xb, yb = _toy(seed=2)
    pa, pb = (make_pool(prepare_catboost_frame(x, vocab), vocab, y) for x, y in ((xa, ya), (xb, yb)))
    model = train_catboost_variant(pa, pb, seed=42, iterations=30, thread_count=2)
    loss = model.get_evals_result()["validation"]["Logloss"]
    assert loss[-1] < loss[0]
    pred = model.predict_proba(pb)[:, 1]
    with tempfile.TemporaryDirectory() as root:
        save_catboost_relative(model, Path(root), "m.cbm")
        assert (Path(root) / "m.cbm").is_file()
        reloaded = load_catboost_relative(Path(root), "m.cbm")
        assert np.allclose(reloaded.predict_proba(pb)[:, 1], pred, rtol=0.0, atol=1e-12)
        with pytest.raises(ValueError):
            save_catboost_relative(model, Path(root), "đ.cbm")  # non-ASCII relative path is refused
        with pytest.raises(ValueError):
            save_catboost_relative(model, Path(root), Path(root) / "m.cbm")  # absolute path is refused
