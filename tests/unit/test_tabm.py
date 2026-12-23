"""E04 TabM-mini: preprocessor leakage/round-trip, PLE numerics, paper loss, probability bounds, smoke training."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from credit_risk.models.calibration import PROB_MAX, PROB_MIN
from credit_risk.models.tabm import (
    PiecewiseLinearEmbedding,
    TabMModel,
    TabMPreprocessor,
    predict_proba_tabm,
    tabm_bce_loss,
)

VOCAB = {"color": ["blue", "red"], "housing_type": []}


def _frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(8, 1, n).astype(np.float32)
    amount[rng.random(n) < 0.2] = np.nan
    return pd.DataFrame({
        "amount": amount,
        "constant": np.full(n, 7.0, dtype=np.float32),
        "all_nan": np.full(n, np.nan, dtype=np.float32),
        "flag": rng.random(n) < 0.3,
        "color": pd.Categorical(rng.choice(["blue", "red", None], n), categories=VOCAB["color"]),
        "housing_type": pd.Series([None] * n, dtype=object),  # how Parquet returns an empty-category column
    })


def test_preprocessor_fits_only_on_given_frame_and_handles_edge_columns() -> None:
    fit = _frame(500)
    other = _frame(500, seed=1)
    other["amount"] *= 1000  # very different distribution must not leak into fitted stats
    pre = TabMPreprocessor(VOCAB).fit(fit)

    assert pre.num_cols == ["amount", "constant", "all_nan", "flag"]
    assert pre.missing_cols == ["amount", "all_nan"]
    assert pre.medians[0] == pytest.approx(np.nanmedian(fit["amount"]))
    assert pre.bin_edges.shape == (4, 17) and np.isfinite(pre.bin_edges).all()
    assert np.all(np.diff(pre.bin_edges, axis=1) >= 0)
    assert pre.medians[2] == 0.0 and np.all(pre.bin_edges[1] == 7.0)

    x_num, x_aux = pre.transform(other)
    assert x_num.dtype == x_aux.dtype == np.float32 and np.isfinite(x_num).all()
    assert x_aux.shape == (500, 2 + 3 + 1)  # 2 missing flags + color(2+1) + housing_type(0+1)
    assert np.all(x_aux[:, 2:].sum(axis=1) == 2)  # exactly one slot per categorical
    assert np.all(x_aux[:, -1] == 1)  # housing_type: [] -> always the missing/unseen slot
    unseen = other.assign(color=pd.Series(["green"] * 500, dtype=object))
    assert np.all(pre.transform(unseen)[1][:, 4] == 1)  # unseen colour -> extra slot


def test_preprocessor_save_load_round_trip() -> None:
    # tempfile (not pytest's tmp_path): independent of pytest's temp cleanup, which Windows can lock (WinError 5)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        df = _frame(300)
        pre = TabMPreprocessor(VOCAB).fit(df)
        pre.save(tmp_path)
        back = TabMPreprocessor.load(tmp_path)
        assert back.num_cols == pre.num_cols and back.missing_cols == pre.missing_cols and back.vocab == pre.vocab
        np.testing.assert_array_equal(back.bin_edges, pre.bin_edges)
        np.testing.assert_array_equal(back.medians, pre.medians)
        for a, b in zip(pre.transform(df), back.transform(df)):
            np.testing.assert_array_equal(a, b)


def test_ple_is_finite_for_zero_width_bins_and_extreme_values() -> None:
    edges = np.array([np.linspace(0, 1, 17), np.full(17, 5.0)], dtype=np.float32)  # second column: all widths 0
    ple = PiecewiseLinearEmbedding(edges, d_emb=4)
    x = torch.tensor([[-1e9, -1e9], [0.5, 5.0], [1e9, 1e9]], dtype=torch.float32)
    out = ple(x)
    assert out.shape == (3, 2 * 4) and torch.isfinite(out).all()
    raw = torch.clamp((x.unsqueeze(-1) - ple.lower) / ple.width, 0, 1)
    assert raw.min() >= 0 and raw.max() <= 1
    assert torch.all(raw[0] == 0) and torch.all(raw[2] == 1)


def _model(k: int = 4) -> TabMModel:
    torch.manual_seed(0)
    edges = np.tile(np.linspace(0, 1, 17, dtype=np.float32), (3, 1))
    return TabMModel(edges, n_aux=5, k=k, d_hidden=32)


def test_model_shape_and_loss_follows_paper() -> None:
    model = _model(k=4)
    logits = model(torch.rand(8, 3), torch.rand(8, 5))
    assert logits.shape == (8, 4)

    y = torch.tensor([0, 1, 0, 1], dtype=torch.float32)
    z = torch.tensor([[-3.0, 2.0], [4.0, -1.0], [0.5, -2.0], [1.0, 3.0]])  # heads disagree
    expected = (F.binary_cross_entropy_with_logits(z[:, 0], y) + F.binary_cross_entropy_with_logits(z[:, 1], y)) / 2
    assert torch.isclose(tabm_bce_loss(z, y), expected)
    assert not torch.isclose(tabm_bce_loss(z, y), F.binary_cross_entropy_with_logits(z.mean(dim=1), y))


def test_probabilities_strictly_clipped() -> None:
    model = _model()
    with torch.no_grad():
        model.head_bias.fill_(1e4)  # saturate sigmoid -> 1.0
    p_hi = predict_proba_tabm(model, np.random.rand(10, 3).astype(np.float32), np.zeros((10, 5), np.float32), batch_size=4)
    with torch.no_grad():
        model.head_bias.fill_(-1e4)
    p_lo = predict_proba_tabm(model, np.random.rand(10, 3).astype(np.float32), np.zeros((10, 5), np.float32))
    assert np.all(p_hi == PROB_MAX) and np.all(p_lo == PROB_MIN)
    assert np.isfinite(p_hi).all() and np.isfinite(p_lo).all()


def test_smoke_training_reduces_loss_on_cpu() -> None:
    torch.manual_seed(0)
    df = _frame(2000)
    y = torch.tensor(((df["amount"].fillna(0) > 3000) | df["flag"]).to_numpy(), dtype=torch.float32)
    pre = TabMPreprocessor(VOCAB).fit(df)
    x_num, x_aux = (torch.from_numpy(a) for a in pre.transform(df))
    model = TabMModel(pre.bin_edges, pre.n_aux, k=4, d_hidden=32, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = tabm_bce_loss(model(x_num, x_aux), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all() and losses[-1] < 0.7 * losses[0]


def test_adapter_is_rademacher_for_k_gt_1_and_absent_for_k_1() -> None:
    model = _model(k=8)
    assert model.adapter is not None and model.adapter.shape[0] == 8
    assert set(torch.unique(model.adapter.detach()).tolist()) == {-1.0, 1.0}  # only +-1 at init

    single = _model(k=1)
    assert single.adapter is None  # plain MLP: input goes straight into the backbone
    assert not any("adapter" in name for name, _ in single.named_parameters())
    logits = single(torch.rand(6, 3), torch.rand(6, 5))
    assert logits.shape == (6, 1) and torch.isfinite(logits).all()
    p = predict_proba_tabm(single, np.random.rand(5, 3).astype(np.float32), np.zeros((5, 5), np.float32))
    assert p.shape == (5,) and np.all((p >= PROB_MIN) & (p <= PROB_MAX))


def test_ple_is_finite_at_8e8_and_stays_fp32() -> None:
    edges = np.tile(np.linspace(0, 1e9, 17, dtype=np.float32), (2, 1))
    ple = PiecewiseLinearEmbedding(edges, d_emb=4)
    x = torch.tensor([[8.0e8, 8.0e8], [-8.0e8, 0.0]], dtype=torch.float32)
    out = ple(x)
    assert torch.isfinite(out).all() and out.dtype == torch.float32
    assert torch.isfinite(ple(x.double())).all() and ple(x.double()).dtype == torch.float32  # input cast to fp32 first
    with torch.autocast("cpu", dtype=torch.bfloat16):  # an autocast region around the model must not break PLE
        assert torch.isfinite(ple(x)).all()
    model = TabMModel(edges, n_aux=3, k=4, d_hidden=16)
    assert torch.isfinite(model(x, torch.zeros(2, 3))).all()


def test_non_ple_ablation_variant_is_finite_on_extreme_inputs() -> None:
    edges = np.tile(np.linspace(0, 1e9, 17, dtype=np.float32), (2, 1))
    for k in (1, 4):
        model = TabMModel(edges, n_aux=3, k=k, d_hidden=16, numeric_embedding="none")
        out = model(torch.tensor([[8.0e8, -8.0e8], [0.0, 5e8]]), torch.zeros(2, 3))
        assert out.shape == (2, k) and torch.isfinite(out).all()
    with pytest.raises(ValueError):
        TabMModel(edges, n_aux=3, numeric_embedding="bogus")

