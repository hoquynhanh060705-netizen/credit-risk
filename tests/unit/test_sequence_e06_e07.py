"""Deterministic unit tests for E06/E07 (SPEC-E06-E07-SEQUENCE-V2.1, AC-E0607-08). tempfile instead of tmp_path (Windows/Unicode safety)."""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import torch

from credit_risk.models import sequence_e06_e07 as S

T0 = "2020-01-10"
CAST_VARCHAR = ["creationdate_885D", "approvaldate_319D", "dateactivated_425D", "dtlastpmt_581D", "dtlastpmtallstes_3545839D", "status_219L"]
CAST_DOUBLE = ["credamount_590A", "annuity_853A", "mainoccupationinc_437A", "tenor_203L", "currdebt_94A", "actualdpd_943P"]


def _events(rows: list[dict]) -> tuple[duckdb.DuckDBPyConnection, pd.DataFrame]:
    """In-memory `applprev_t` (explicit column types, so all-NULL columns behave like the silver table) + the matching cases."""
    base = {"num_group1": 0, "creationdate_885D": "2019-12-01", "approvaldate_319D": "2019-12-01", "dateactivated_425D": "2019-12-02", "dtlastpmt_581D": None,
            "dtlastpmtallstes_3545839D": None, "status_219L": "K", "credamount_590A": 1000.0, "annuity_853A": 100.0, "mainoccupationinc_437A": 5000.0,
            "tenor_203L": 12.0, "currdebt_94A": 500.0, "actualdpd_943P": 3.0}
    df = pd.DataFrame([{**base, **r} for r in rows])
    con = duckdb.connect()
    con.register("raw_df", df)
    sel = ["CAST(case_id AS BIGINT) AS case_id", "CAST(num_group1 AS BIGINT) AS num_group1"]
    sel += [f"CAST({c} AS VARCHAR) AS {c}" for c in CAST_VARCHAR] + [f"CAST({c} AS DOUBLE) AS {c}" for c in CAST_DOUBLE]
    con.execute(f"CREATE VIEW applprev_t AS SELECT {', '.join(sel)} FROM raw_df")
    cases = pd.DataFrame({"case_id": sorted(df["case_id"].unique()), "date_decision": T0})
    return con, cases


def _row(**kw) -> dict:
    return {"case_id": 1, **kw}


def test_sub_event_pit_censorship_null_and_closure_unverified():
    con, cases = _events([
        _row(num_group1=0),  # 'K', both payment dates NULL -> closure unverified
        _row(num_group1=1, dtlastpmt_581D="2019-12-20"),  # 'K' with a verified pre-T0 payment date -> closed
        _row(num_group1=2, dtlastpmtallstes_3545839D="2020-02-01"),  # 'K' paid after T0 -> active, debt masked
        _row(num_group1=3, creationdate_885D="2020-01-10"),  # created on T0: must not be an event at all
    ])
    ev = S.query_pit_events(con, "applprev_t", cases)
    assert len(ev) == 3 and (ev["cdays"] < ev["t0days"]).all()
    a, b, c = (ev.iloc[i] for i in range(3))
    assert (a.status_closed_pit, a.status_closure_unverified, a.status_active_pit, a.has_valid_debt_obs) == (0.0, 1.0, 0.0, 0.0)
    assert np.isnan(a.currdebt_pit) and np.isnan(a.actualdpd_pit)
    assert (b.status_closed_pit, b.status_closure_unverified, b.has_valid_debt_obs, b.currdebt_pit) == (1.0, 0.0, 1.0, 500.0)
    assert (c.status_closed_pit, c.status_closure_unverified, c.status_active_pit, c.has_valid_debt_obs) == (0.0, 0.0, 1.0, 0.0)
    stores, _, violations = S.extract_pit_applprev_sequences(con, "applprev_t", {"train_fit": cases})
    assert violations == 0
    x = stores["train_fit"].x
    assert x[0, 6] == 0.0 and x[0, 7] == 0.0 and x[0, 13] == 1.0  # masked debt/DPD, unverified flag in the tensor
    assert x[2, 6] == 0.0 and x[2, 7] == 0.0  # paid after T0: also masked


def test_status_active_pit_requires_activation_before_t0():
    con, cases = _events([
        _row(num_group1=0, status_219L="A", dateactivated_425D="2020-01-10"),  # activated on T0
        _row(num_group1=1, status_219L="A", dateactivated_425D=None),  # never activated
        _row(num_group1=2, status_219L="A", dateactivated_425D="2019-12-02"),  # genuinely active
    ])
    ev = S.query_pit_events(con, "applprev_t", cases)
    assert ev["is_activated_pit"].tolist() == [0.0, 0.0, 1.0]
    assert ev["status_active_pit"].tolist() == [0.0, 0.0, 1.0]


def _synthetic_store(n_cases: int, seed: int, p_zero: float = 0.2, with_cap: bool = False) -> tuple[S.RaggedSequences, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 8, n_cases)
    n[rng.random(n_cases) < p_zero] = 0
    if with_cap:
        n[1], n[2] = S.CAP, 0
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    e = int(off[-1])
    x = rng.normal(size=(e, S.D)).astype(np.float32)
    x[:, 8:] = (rng.random((e, 8)) < 0.3).astype(np.float32)
    cdays = np.concatenate([np.sort(rng.integers(18000, 18500, k)) for k in n]).astype(np.int32) if e else np.zeros(0, np.int32)
    raw = np.abs(rng.normal(size=(e, 5))).astype(np.float32)
    st = S.RaggedSequences(np.arange(n_cases) + 1000, off, x, cdays, np.full(n_cases, 18600, np.int32), raw)
    y = (rng.random(n_cases) < 0.2).astype(np.int32)
    return st, y


def _tiny_cfg(**kw) -> S.SeqConfig:
    return S.SeqConfig(epochs=1, n_folds=2, batch_size=64, coles_batch_size=128, infer_batch_size=256, **kw)


def test_mnar_zero_event_applicants_get_nan_features():
    st, y = _synthetic_store(600, 0, with_cap=True)
    st2, _ = _synthetic_store(200, 1)
    stores = {"train_fit": st, "train_stop": st2}
    meta = {"features": {"log_inter_event_days": {"mean": 0.0, "std": 1.0}}}
    e06 = S.run_e06_oof_pipeline(stores, y, _tiny_cfg())["frames"]
    e07 = S.run_e07_coles_pipeline(stores, meta, _tiny_cfg())["frames"]
    for name, store in stores.items():
        zero = store.n_ev == 0
        assert zero.any()
        assert e06[name].loc[zero, S.E06_COLS].isna().all().all() and e07[name].loc[zero, S.E07_COLS].isna().all().all()
        assert e06[name].loc[~zero, S.E06_COLS].notna().all().all()  # n_ev >= 1 gets real values
        assert e07[name].loc[store.n_ev == 1, S.E07_COLS[8]].isna().all()  # split cosine needs n_ev >= 2
        s16 = S.extract_static16_features(store)
        assert (s16.loc[zero, "seq_capped"] == 0.0).all() and (s16.loc[zero, "seq_n_events"] == 0).all()
    s16 = S.extract_static16_features(st)
    assert s16.loc[1, "seq_capped"] == 1.0 and s16.loc[1, "seq_n_events"] == S.CAP and s16.loc[2, "seq_capped"] == 0.0


def test_gru_last_step_extraction_with_packed_sequence():
    torch.manual_seed(0)
    model = S.SupervisedSequenceGRU().eval()
    lengths = torch.tensor([1, 5, 3, 2, 4, 5])
    x = torch.randn(6, 5, S.D)
    padded = x.clone()
    for i, ln in enumerate(lengths.tolist()):
        padded[i, ln:] = 123.0  # garbage in the padding must not matter
    with torch.no_grad():
        batched, steps = model(padded, lengths), model.step_scores(padded, lengths)
        for i, ln in enumerate(lengths.tolist()):
            alone = model.step_scores(x[i:i + 1, :ln], torch.tensor([ln]))  # un-padded reference run
            assert torch.allclose(batched[i], alone[0, ln - 1], atol=1e-5)
            assert torch.allclose(steps[i, :ln], alone[0], atol=1e-5)
        # equal-length batch takes the unpacked fast path and must agree with the packed result
        eq = x[1:2].repeat(3, 1, 1)
        single = model(x[1:2], torch.tensor([5]))
        assert torch.allclose(model(eq, torch.full((3,), 5)), single.expand(3), atol=1e-5)
    assert sum(p.numel() for p in model.parameters()) < 30_000


def test_e06_inner_validation_split_zero_oof_leakage():
    st, y = _synthetic_store(1000, 3, p_zero=0.0)
    y[:200] = 1  # make sure every fold sees both classes
    folds = S.make_fold_splits(y, 5, 42)
    assert len(folds) == 5
    for fs in folds:
        tr, va, ho = fs["inner_train"], fs["inner_val"], fs["heldout"]
        assert not (set(tr) & set(va)) and not (set(tr) & set(ho)) and not (set(va) & set(ho))
        assert len(ho) == 200 and len(tr) == 640 and len(va) == 160  # 1/5 held out; the other 4/5 split 80/20
        assert abs(y[va].mean() - y[tr].mean()) < 0.03  # stratified
    assert sorted(np.concatenate([f["heldout"] for f in folds]).tolist()) == list(range(1000))  # every case is OOF exactly once
    # the pipeline hands the trainer only inner_train / inner_val; the held-out indices never reach it
    seen = []

    def spy(store, labels, inner_train, inner_val, cfg, seed):
        seen.append((set(inner_train.tolist()), set(inner_val.tolist())))
        return S.SupervisedSequenceGRU(), {"best_epoch": 1}

    S.run_e06_oof_pipeline({"train_fit": st, "train_stop": st}, y, S.SeqConfig(n_folds=5, infer_batch_size=256), trainer=spy)
    for (tr, va), fs in zip(seen, S.make_fold_splits(y, 5, 42)):
        assert not ((tr | va) & set(fs["heldout"].tolist()))
    params = set(inspect.signature(S.train_fold_model).parameters)
    assert not {"held", "heldout", "x_stop", "y_stop", "stop"} & params
    assert set(inspect.signature(S.run_e06_oof_pipeline).parameters) >= {"y_fit"} or "y_fit" in inspect.signature(S.run_e06_oof_pipeline).parameters


def test_coles_positive_pair_subsequence_always_distinct():
    gen = torch.Generator().manual_seed(0)
    two = torch.full((500,), 2)
    m1, m2, a, b = S.make_coles_views(two, 0.6, gen)
    assert m1.tolist() == [[False, True]] * 500 and m2.tolist() == [[True, False]] * 500 and (a != b).all()  # {e1} vs {e0}
    lengths = torch.randint(3, 21, (5000,))
    for _ in range(3):
        m1, m2, a, b = S.make_coles_views(lengths, 0.6, gen)
        rows = torch.arange(len(lengths))
        assert (a != b).all() and m1[rows, b].all() and (~m1[rows, a]).all() and m2[rows, a].all() and (~m2[rows, b]).all()
        assert (m1 != m2).any(dim=1).all()  # the two views never coincide
        valid = torch.arange(m1.shape[1])[None, :] < lengths[:, None]
        assert not (m1 & ~valid).any() and not (m2 & ~valid).any()
    assert "y" not in inspect.signature(S.run_e07_coles_pipeline).parameters  # E07 is label-free by construction


def test_coles_inter_event_recomputation_after_subsampling():
    x = torch.randn(1, 3, S.D)
    cdays = torch.tensor([[0.0, 30.0, 60.0]])
    ident = {"mean": 0.0, "std": 1.0}
    xs, ln = S.select_subsequence(x, cdays, torch.tensor([[True, False, True]]), ident)  # keep the events of day 0 and day 60
    assert ln.tolist() == [2] and xs[0, 0, 1].item() == 0.0 and xs[0, 1, 1].item() == pytest.approx(float(np.log1p(60.0)))
    assert torch.equal(xs[0, 1, [0] + list(range(2, S.D))], x[0, 2, [0] + list(range(2, S.D))])  # the other features are untouched
    full, _ = S.select_subsequence(x, cdays, torch.tensor([[True, True, True]]), {"mean": 1.0, "std": 2.0})
    assert full[0, 0, 1].item() == 0.0 and full[0, 1, 1].item() == pytest.approx((float(np.log1p(30.0)) - 1.0) / 2.0)
    shorter, ln = S.select_subsequence(x.repeat(2, 1, 1), cdays.repeat(2, 1), torch.tensor([[True, False, False], [False, True, True]]), ident)
    assert ln.tolist() == [1, 2] and shorter[0, 1].abs().sum().item() == 0.0  # padding stays zero
    assert shorter[1, 0, 1].item() == 0.0 and shorter[1, 1, 1].item() == pytest.approx(float(np.log1p(30.0)))


def test_static16_bijection_and_meta_roundtrip():
    con, cases = _events([
        _row(case_id=1, num_group1=0, creationdate_885D="2019-10-01", status_219L="D", credamount_590A=2000.0, dateactivated_425D=None, currdebt_94A=None, actualdpd_943P=None),
        _row(case_id=1, num_group1=1, creationdate_885D="2019-12-01", status_219L="A", credamount_590A=3000.0, currdebt_94A=700.0, actualdpd_943P=9.0),
        _row(case_id=2, num_group1=0, creationdate_885D="2019-11-01", status_219L="T"),
        _row(case_id=3, num_group1=0, creationdate_885D="2020-01-10"),  # not PIT-valid: case 3 has no events
    ])
    cases = pd.DataFrame({"case_id": [3, 1, 2], "date_decision": T0})  # deliberately not sorted by case_id
    stores, meta, _ = S.extract_pit_applprev_sequences(con, "applprev_t", {"train_fit": cases})
    st = stores["train_fit"]
    assert st.case_id.tolist() == [3, 1, 2] and st.n_ev.tolist() == [0, 2, 1]
    s16 = S.extract_static16_features(st)
    assert list(s16.columns) == ["case_id"] + S.STATIC16_COLS and len(S.STATIC16_COLS) == 16
    assert s16["case_id"].tolist() == cases["case_id"].tolist() and s16["case_id"].is_unique  # 1:1 with the requested keys
    r = s16.set_index("case_id")
    assert r.loc[1, "seq_n_events"] == 2 and r.loc[1, "seq_decline_rate"] == 0.5 and r.loc[1, "seq_last_is_declined"] == 0.0
    assert r.loc[1, "seq_last_credamount"] == 3000.0 and r.loc[1, "seq_active_pit_rate"] == 0.5
    assert r.loc[1, "seq_first_days_before_t0"] == 101 and r.loc[1, "seq_last_days_before_t0"] == 40 and r.loc[1, "seq_mean_inter_event_days"] == 61
    assert r.loc[1, "seq_sum_currdebt_pit"] == 700.0 and r.loc[1, "seq_max_actualdpd_pit"] == 9.0 and r.loc[2, "seq_tender_rate"] == 1.0
    assert r.loc[3, "seq_n_events"] == 0 and r.loc[3, "seq_decline_rate"] != r.loc[3, "seq_decline_rate"]  # NaN
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "sequence_preprocessor_meta.json"
        S.save_meta(meta, path)
        assert path.read_bytes().decode("utf-8")
        assert S.load_meta(path) == meta  # bit-exact float round-trip
