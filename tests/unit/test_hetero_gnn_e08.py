"""AC-E08-01/03/04: the 9 deterministic tests of the E08 heterogeneous GNN (SPEC-E08-HETERO-GNN-V2.1) on tiny in-memory DuckDB / NumPy fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import torch

from credit_risk.models import hetero_gnn_e08 as E
from credit_risk.models import sequence_e06_e07 as S

T0 = "2020-03-20"  # m0 = 2020 * 12 + 3
D1_DATES = ["dateofcredstart_739D", "dateofcredend_289D", "dateofcredstart_181D", "dateofrealrepmt_138D", "dateofcredend_353D"]
D1_NUMS = ["credlmt_935A", "totalamount_996A", "totaloutstanddebtvalue_39A", "debtoutstand_525A", "totaldebtoverduevalue_178A", "debtoverdue_47A",
           "monthlyinstlamount_332A", "instlamount_768A", "credlmt_230A", "totalamount_6A", "totaloutstanddebtvalue_668A", "totaldebtoverduevalue_718A",
           "monthlyinstlamount_674A", "instlamount_852A"]
D2_NUMS = ["pmts_dpd_1073P", "pmts_overdue_1140A", "pmts_dpd_303P", "pmts_overdue_1152A", "pmts_month_158T", "pmts_year_1139T", "pmts_month_706T", "pmts_year_507T"]


def make_db(d1: list[dict], d2: list[dict] | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("CREATE TABLE cba1 (" + ", ".join(["case_id BIGINT", "num_group1 BIGINT"] + [f"{c} VARCHAR" for c in D1_DATES] + [f"{c} DOUBLE" for c in D1_NUMS]) + ")")
    con.execute("CREATE TABLE cba2 (" + ", ".join(["case_id BIGINT", "num_group1 BIGINT", "num_group2 BIGINT"] + [f"{c} DOUBLE" for c in D2_NUMS]) + ")")
    for table, rows in (("cba1", d1), ("cba2", d2 or [])):
        if rows:
            df = pd.DataFrame(rows)
            con.register("_df", df)
            cols = ", ".join(f'"{c}"' for c in df.columns)
            con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _df")
            con.unregister("_df")
    return con


def d1(case: int, parent: int, **kw: object) -> dict:
    return {"case_id": case, "num_group1": parent, **kw}


def d2(case: int, parent: int, year: int, month: int, slot: str = "act", dpd: float | None = None, ovd: float | None = None) -> dict:
    y, m, p, o = ("pmts_year_1139T", "pmts_month_158T", "pmts_dpd_1073P", "pmts_overdue_1140A") if slot == "act" else ("pmts_year_507T", "pmts_month_706T", "pmts_dpd_303P", "pmts_overdue_1152A")
    return {"case_id": case, "num_group1": parent, "num_group2": 0, y: year, m: month, p: dpd, o: ovd}


def run(con: duckdb.DuckDBPyConnection, scaffold: dict[int, str], n: int = 8) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    sc = pd.DataFrame({"case_id": list(scaffold), "date_decision": list(scaffold.values())})
    nodes: list[pd.DataFrame] = []
    static, audit = E.extract_cba(con, "cba1", "cba2", sc, n_partitions=n, sink=lambda k, df: nodes.append(df))
    out = pd.concat(nodes, ignore_index=True).sort_values(["case_id", "rn"]).reset_index(drop=True) if nodes else pd.DataFrame()
    return static.set_index("case_id"), out, audit


def nodes_of(nodes: pd.DataFrame, case: int) -> pd.DataFrame:
    return nodes[nodes["case_id"] == case].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
def test_cross_slot_separation_and_pit_filtering() -> None:
    d1_rows = [d1(1, 0, dateofcredstart_739D="2019-01-01", credlmt_935A=1000.0, totaloutstanddebtvalue_39A=500.0,
                  dateofcredstart_181D="2018-01-01", dateofrealrepmt_138D="2019-06-01", totalamount_6A=2000.0),
               d1(1, 1, dateofcredstart_739D="2020-05-01")]  # active slot starts after T0 -> the whole active slot of parent 1 (D1 and D2) is dropped
    d2_rows = [d2(1, 0, 2020, 2, "act", dpd=5.0), d2(1, 0, 2020, 3, "act", dpd=99.0),  # March 2020 == T0 month: excluded
               d2(1, 0, 2019, 11, "cls", dpd=3.0), d2(1, 1, 2020, 1, "act", dpd=50.0)]
    static, nodes, audit = run(make_db(d1_rows, d2_rows), {1: T0})
    n = nodes_of(nodes, 1)
    assert len(n) == 2 and list(n["rn"]) == [1, 2]
    act, cls = n.iloc[0], n.iloc[1]
    assert (act["x10"], act["x11"], act["x12"]) == (1.0, 1.0, 1.0) and (cls["x10"], cls["x11"], cls["x12"]) == (0.0, 1.0, 1.0)
    assert act["x8"] == pytest.approx(np.log1p(5.0), abs=1e-6)  # the 99 dpd of the T0 month never reaches the node
    assert cls["x8"] == pytest.approx(np.log1p(3.0), abs=1e-6)
    assert static.loc[1, "e08_static_act_dpd_6m_max"] == 5.0 and static.loc[1, "e08_static_cls_dpd_6m_max"] == 3.0  # the 50 dpd of the dropped slot is absent
    assert static.loc[1, "total_nodes"] == 2 and static.loc[1, "e08_static_d1_d2_matched_count"] == 2.0
    assert audit["nodes_with_start_ge_t0"] == 0 and audit["nodes_d2_not_before_t0"] == 0


def test_closed_post_t0_repayment_drops_entire_closed_slot() -> None:
    closed = dict(dateofcredstart_181D="2019-01-01", totalamount_6A=900.0)
    d1_rows = [d1(1, 0, dateofrealrepmt_138D="2020-04-10", dateofcredstart_739D="2019-02-01", credlmt_935A=1000.0, **closed),  # repaid AFTER T0
               d1(2, 0, dateofrealrepmt_138D="2020-03-19", **closed),  # repaid the day before T0 -> kept
               d1(3, 0, dateofrealrepmt_138D="2020-03-20", **closed)]  # repaid ON T0 -> dropped (strict `< T0`)
    d2_rows = [d2(1, 0, 2019, 12, "cls", dpd=30.0), d2(2, 0, 2019, 12, "cls", dpd=30.0), d2(3, 0, 2019, 12, "cls", dpd=30.0)]
    static, nodes, audit = run(make_db(d1_rows, d2_rows), {1: T0, 2: T0, 3: T0})
    n1 = nodes_of(nodes, 1)
    assert list(n1["x10"]) == [1.0]  # only the active node survives; no closed node, so no has_d2_obs leak of the future repayment
    assert n1.iloc[0]["x12"] == 0.0  # the dropped closed slot's D2 months do not attach to the active node
    assert np.isnan(static.loc[1, "e08_static_cls_dpd_6m_max"]) and static.loc[1, "e08_static_d1_d2_matched_count"] == 0.0 and np.isnan(static.loc[1, "e08_static_min_months_ago"])
    assert len(nodes_of(nodes, 2)) == 1 and nodes_of(nodes, 2).iloc[0]["x10"] == 0.0 and static.loc[2, "e08_static_cls_dpd_6m_max"] == 30.0
    assert len(nodes_of(nodes, 3)) == 0 and static.loc[3, "total_nodes"] == 0
    assert audit["closed_nodes_with_post_t0_repayment"] == 0 and audit["closed_slots_post_t0_repayment_dropped"] == 2


def test_d1_duplicate_num_group1_deduplication_no_join_explosion() -> None:
    row = dict(dateofcredstart_739D="2019-01-01", credlmt_935A=1000.0)
    d1_rows = [d1(1, 0, **row), d1(1, 0, **row)]  # exact duplicate of the (case_id, num_group1) key
    d2_rows = [d2(1, 0, 2020, 1, "act", dpd=1.0), d2(1, 0, 2020, 2, "act", dpd=2.0), d2(1, 0, 2019, 12, "act", dpd=3.0)]
    static, nodes, audit = run(make_db(d1_rows, d2_rows), {1: T0})
    n = nodes_of(nodes, 1)
    assert len(n) == 1 and n.iloc[0]["x6"] == pytest.approx(np.log1p(3.0), abs=1e-6)  # 3 D2 months, not 2 x 3
    assert n.iloc[0]["x9"] == pytest.approx(np.log1p(3.0), abs=1e-6)  # all 3 months are within 6 months of T0: max dpd 3
    assert static.loc[1, "total_nodes"] == 1 and audit["d1_duplicate_rows"] == 1 and audit["d1_rows_raw"] == 2


def test_top20_contract_cap_and_static8_untruncated_conservation() -> None:
    d1_rows, d2_rows = [], []
    for p in range(25):
        start = (pd.Timestamp("2020-03-01") - pd.Timedelta(days=p)).strftime("%Y-%m-%d")  # larger p = older contract
        d1_rows.append(d1(1, p, dateofcredstart_739D=start, credlmt_935A=100.0 + p))
        # parents 20..24 have the oldest last payment (5 months ago) -> lowest priority; parent 24 carries the case-wide max dpd 77
        d2_rows.append(d2(1, p, 2020, 2, "act", dpd=2.0) if p < 20 else d2(1, p, 2019, 10, "act", dpd=77.0 if p == 24 else 4.0))
    static, nodes, audit = run(make_db(d1_rows, d2_rows), {1: T0})
    n = nodes_of(nodes, 1)
    assert len(n) == E.K_MAX and list(n["rn"]) == list(range(1, 21))
    assert sorted(np.round(np.expm1(n["x2"]).to_numpy())) == [100.0 + p for p in range(20)]  # exposures of parents 0..19 survive, 20..24 are cut
    assert static.loc[1, "e08_cba_capped"] == 1.0 and static.loc[1, "total_nodes"] == 25
    assert static.loc[1, "e08_static_d1_d2_matched_count"] == 25.0  # counted over ALL 25 nodes, not the 20 kept
    assert static.loc[1, "e08_static_act_dpd_6m_max"] == 77.0 and n["x9"].max() < np.log1p(77.0)  # the max of a truncated node still reaches the static column
    assert audit["nodes_total"] == 25


def test_8way_hash_partition_bit_exact_equivalence() -> None:
    rng = np.random.default_rng(7)
    d1_rows, d2_rows = [], []
    for case in range(1, 41):
        for p in range(int(rng.integers(0, 4))):
            d1_rows.append(d1(case, p, dateofcredstart_739D=f"2019-0{int(rng.integers(1, 9))}-10", dateofcredstart_181D=f"2018-0{int(rng.integers(1, 9))}-10",
                              dateofrealrepmt_138D=str(rng.choice(["2019-12-01", "2020-04-01", None])), credlmt_935A=float(rng.integers(100, 9000)),
                              totaloutstanddebtvalue_39A=float(rng.integers(0, 5000)), totalamount_6A=float(rng.integers(100, 9000))))
            for _ in range(int(rng.integers(0, 4))):
                slot = str(rng.choice(["act", "cls"]))
                d2_rows.append(d2(case, p, 2019 + int(rng.integers(0, 2)), int(rng.integers(1, 13)), slot, dpd=float(rng.integers(0, 60)), ovd=float(rng.integers(0, 900))))
    scaffold = {c: T0 for c in range(1, 46)}  # cases 41..45 have no rows at all
    con = make_db(d1_rows, d2_rows)
    s1, n1, a1 = run(con, scaffold, n=1)
    s8, n8, a8 = run(con, scaffold, n=8)
    pd.testing.assert_frame_equal(s1, s8, check_exact=True)
    pd.testing.assert_frame_equal(n1, n8, check_exact=True)
    assert a1 == a8 and len(n1) > 0


# ---------------------------------------------------------------------------------------------------------------------
def tiny_graph(seed: int = 0) -> tuple[E.RaggedHeteroGraph, np.ndarray]:
    """6 cases: 0,1 both child types; 2 applprev only; 3 cba only; 4,5 isolated."""
    rng = np.random.default_rng(seed)
    kp, kc = np.array([3, 1, 2, 0, 0, 0]), np.array([4, 2, 0, 1, 0, 0])
    op, oc = np.concatenate([[0], np.cumsum(kp)]), np.concatenate([[0], np.cumsum(kc)])
    g = E.RaggedHeteroGraph(case_id=np.array([100, 101, 102, 103, 104, 105]), case_x=rng.normal(size=(6, 16)).astype(np.float32), offsets_prev=op,
                            x_prev=rng.normal(size=(op[-1], 16)).astype(np.float32), obs_prev=np.ones((op[-1], 8), np.uint8),
                            offsets_cba=oc, x_cba=rng.normal(size=(oc[-1], 16)).astype(np.float32), obs_cba=np.ones((oc[-1], 10), np.uint8))
    return g, np.array([1, 0, 1, 0, 1, 0], dtype=np.float32)


def test_hetero_ego_gnn_zero_neighbor_mnar_contract() -> None:
    g, y = tiny_graph()
    idx = np.arange(6)
    # 1. the finite masked softmax / pooling never produce NaN or leak -1e9 on all-masked rows
    e, mask = torch.randn(3, 5), torch.zeros(3, 5, dtype=torch.bool)
    mask[0, :2] = True
    alpha = E.finite_masked_softmax(e, mask)
    assert torch.isfinite(alpha).all() and alpha[0].sum() == pytest.approx(1.0) and alpha[1:].abs().sum() == 0.0
    mean, mx = E.masked_mean_max(torch.randn(3, 5, 4), mask)
    assert torch.isfinite(mean).all() and torch.isfinite(mx).all() and mx[1:].abs().max() == 0.0 and mean[1:].abs().max() == 0.0
    # 2. forward / backward of the supervised loss are finite, also with K_i = 0 rows, and auxiliary heads see only K_i > 0 rows
    torch.manual_seed(0)
    model = E.HeteroEgoGNN()
    b = E.make_hetero_batch(g, idx)
    out = model(b)
    loss = E.sup_loss(out, torch.from_numpy(y), b["k_prev"], b["k_cba"])
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert out["alpha_cba"][[2, 4, 5]].abs().sum() == 0.0 and out["alpha_prev"][[3, 4, 5]].abs().sum() == 0.0
    assert all(torch.isfinite(v).all() for v in out.values())
    nobody = E.make_hetero_batch(g, np.array([4, 5]))  # a batch made only of isolated cases
    only_isolated = E.sup_loss(model(nobody), torch.tensor([1.0, 0.0]), nobody["k_prev"], nobody["k_cba"])
    assert torch.isfinite(only_isolated)
    # 3. SSL: masked-attribute loss is finite (also with nothing masked) and its gradients are finite
    ssl = E.HeteroEgoSSL()
    for frac in (0.5, 0.0):
        mp, mc = E.ssl_masks(b, frac, torch.Generator().manual_seed(1))
        _, _, rp, rc = E.ssl_forward(ssl, b, mp, mc)
        sl = E.ssl_loss(b, rp, rc, mp, mc)
        sl.backward()
        assert torch.isfinite(sl) and all(torch.isfinite(p.grad).all() for p in ssl.parameters() if p.grad is not None)
    # 4. NaN is assigned only at export time, by NumPy, with the MNAR contract
    pred = E.predict_outputs(model, g, idx)
    assert all(np.isfinite(v).all() for v in pred.values())
    df = E.sup_frame(g.case_id, g.k_prev, g.k_cba, pred, np.zeros(6))
    assert list(df.columns) == ["case_id"] + E.E08_SUP_COLS
    assert df[["e08_gnn_oof_logit", "e08_gnn_emb_0", "e08_gnn_emb_3", "e08_cba_capped"]].notna().all().all()
    assert df["e08_gnn_prev_logit"].isna().tolist() == [False, False, False, True, True, True] and df["e08_gnn_cba_logit"].isna().tolist() == [False, False, True, False, True, True]
    assert df["e08_gnn_cross_logit_diff"].isna().tolist() == [False, False, True, True, True, True] == df["e08_gnn_cross_cos_sim"].isna().tolist()
    assert df["e08_gnn_cba_att_max"].isna().tolist() == [False, False, True, True, True, True] and df["e08_gnn_prev_att_max"].isna().tolist() == [False, True, False, True, True, True]
    sdf = E.ssl_frame(g.case_id, g.k_prev, g.k_cba, E.predict_ssl(ssl, g, idx, E.GnnConfig()), np.zeros(6))
    assert sdf["e08_ssl_cba_recon_mse"].isna()[[2, 4, 5]].all() and sdf["e08_ssl_prev_recon_mse"].isna()[[3, 4, 5]].all() and sdf[[f"e08_ssl_emb_{i}" for i in range(8)]].notna().all().all()


# ---------------------------------------------------------------------------------------------------------------------
def test_oof_fold_isolation_and_fit_only_scaler(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    n = 1200
    y_fit = (rng.random(n) < 0.1).astype(np.int32)
    n_ev = np.where(rng.random(n) < 0.25, 0, rng.integers(1, 6, n))
    folds = E.build_e08_fold_splits(y_fit, n_ev, 5, 42)
    active = np.flatnonzero(n_ev >= 1)
    e06 = S.make_fold_splits(y_fit[active], 5, 42)  # exactly what E06 calls
    all_idx = np.arange(n)
    for k, f in enumerate(folds):
        for key in ("inner_train", "inner_val", "heldout"):
            assert np.array_equal(np.intersect1d(f[key], active), active[e06[k][key]])  # N1: identical to the E06 fold on the active cases
        assert not set(f["heldout"]) & (set(f["inner_train"]) | set(f["inner_val"])) and not set(f["inner_train"]) & set(f["inner_val"])
        assert np.array_equal(np.sort(np.concatenate([f["inner_train"], f["inner_val"], f["heldout"]])), all_idx)
    held = np.sort(np.concatenate([f["heldout"] for f in folds]))
    assert np.array_equal(held, all_idx)  # every TRAIN_FIT case is held out exactly once
    # scaler is fitted on TRAIN_FIT nodes only: extreme values after the first n_fit cases must not move mean / std
    case_id = np.arange(10, 16)
    ck = np.array([10, 10, 11, 12, 15, 15, 15])  # two chunks, rn restarts per case
    x = np.full((len(ck), 16), np.nan, np.float32)
    x[:, :10] = np.arange(len(ck) * 10, dtype=np.float32).reshape(-1, 10) + 1.0
    x[-3:, :10] = 1e6  # nodes of case 15 (outside TRAIN_FIT)
    x[1, 3] = np.nan
    rn = np.array([1, 2, 1, 1, 1, 2, 3])
    for k, sl in enumerate((slice(0, 4), slice(4, 7))):
        np.save(tmp_path / f"cba_{k}_case.npy", ck[sl])
        np.save(tmp_path / f"cba_{k}_rn.npy", rn[sl].astype(np.int8))
        np.save(tmp_path / f"cba_{k}_x.npy", x[sl])
    res = E.assemble_cba_graph(tmp_path, 2, case_id, n_fit=3, out_dir=tmp_path)  # cases 10, 11, 12 are TRAIN_FIT
    fit = x[:4, :10].astype(np.float64)
    assert np.allclose(res["scaler"]["mean"], np.nanmean(fit, axis=0)) and np.allclose(res["scaler"]["std"], np.nanstd(fit, axis=0))
    z, obs = np.load(tmp_path / "x_cba.npy"), np.load(tmp_path / "obs_cba.npy")
    assert np.isfinite(z[:, :10]).all() and z[1, 3] == 0.0 and obs[1, 3] == 0 and obs[0, 3] == 1 and (z[-3:, 0] > 1e3).all()
    assert np.array_equal(np.load(tmp_path / "offsets_cba.npy"), [0, 2, 3, 4, 4, 4, 7])
    frame = pd.DataFrame({"requested_credit_amount": [1e4, -5.0], "requested_annuity": [500.0, np.nan], "main_monthly_income": [3e4, np.nan], "applicant_age": [40.0, 25.0],
                          "employment_length": pd.Categorical(["MORE_FIVE", None], categories=["LESS_ONE", "MORE_FIVE", "MORE_ONE"]), "debt_service_ratio": [99.0, 0.5],
                          "credit_to_income_ratio": [999.0, 1.0], "bureau_total_queries": [3.0, np.nan]})
    tr = E.case_transform(frame)
    assert tr[0, 4] == 2.0 and np.isnan(tr[1, 4]) and tr[0, 5] == 10.0 and tr[0, 6] == 50.0 and tr[1, 0] == 0.0 and np.isnan(tr[1, 7])  # ordinal, clips, log1p(max(v, 0))
    with pytest.raises(ValueError):
        E.case_transform(frame.assign(employment_length=["MORE_FIVE", "UNSEEN"]))
    # case matrix: observation flags are taken BEFORE the NaN fill, degree features use log1p(K)/log(21)
    raw = np.array([[1.0, 2.0, np.nan, 30.0, 1.0, 0.5, 2.0, 3.0], [1.0, 2.0, 4.0, 31.0, np.nan, 0.5, 2.0, np.nan]])
    cm = E.build_case_matrix(raw, E.fit_case_scaler(raw), np.array([0, 20]), np.array([20, 0]))
    assert cm.shape == (2, 16) and cm[:, 8:14].tolist() == [[0, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 0]] and cm[0, 2] == 0.0
    assert cm[0, 14] == 0.0 and cm[0, 15] == pytest.approx(1.0) and cm[1, 14] == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------------------------------
def test_scaffold_bijection_and_quarantine_exclusion(tmp_path: Path) -> None:
    d1_rows = [d1(5, 0, dateofcredstart_739D="2019-01-01", credlmt_935A=1.0), d1(999, 0, dateofcredstart_739D="2019-01-01", credlmt_935A=2.0)]  # 999: not in the scaffold
    d2_rows = [d2(999, 0, 2020, 1, "act", dpd=1.0)]
    scaffold = {7: T0, 5: T0, 6: T0}  # deliberately not sorted
    static, nodes, audit = run(make_db(d1_rows, d2_rows), scaffold, n=3)
    assert list(static.index) == [7, 5, 6]  # 1:1 and in scaffold order
    assert set(nodes["case_id"]) == {5} and audit["nodes_total"] == 1  # the foreign case_id never reaches the output
    for c in (7, 6):  # cases without any raw row: shape columns 0.0, content NaN
        assert static.loc[c, "total_nodes"] == 0 and (static.loc[c, E.STATIC_SHAPE] == 0.0).all() and static.loc[c, E.E08_STATIC_COLS[2:]].isna().all()
    con = make_db(d1_rows, d2_rows)
    for bad in (pd.DataFrame({"case_id": [1, 1], "date_decision": [T0, T0]}), pd.DataFrame({"case_id": [1, 2], "date_decision": [T0, "not-a-date"]})):
        with pytest.raises(ValueError):
            E.extract_cba(con, "cba1", "cba2", bad, n_partitions=2)
    np.save(tmp_path / "cba_0_case.npy", np.array([12345]))
    np.save(tmp_path / "cba_0_rn.npy", np.array([1], np.int8))
    np.save(tmp_path / "cba_0_x.npy", np.zeros((1, 16), np.float32))
    with pytest.raises(ValueError):
        E.assemble_cba_graph(tmp_path, 1, np.array([1, 2]), 1, tmp_path)
    assert "QUARANTINED" not in Path(E.__file__).read_text(encoding="utf-8")  # G15: the module never names the holdout split


# ---------------------------------------------------------------------------------------------------------------------
def test_property_graph_explainability_export_schema_and_attention_sum() -> None:
    g, _ = tiny_graph(1)
    torch.manual_seed(1)
    model = E.HeteroEgoGNN()
    pg = E.export_case_property_graph(g, model, 100)  # K_prev = 3, K_cba = 4
    json.dumps(pg)  # serialisable
    assert pg["schema"] == "neo4j-property-graph/v1" and pg["case_id"] == 100
    labels = [n["labels"][0] for n in pg["nodes"]]
    assert labels.count("Case") == 1 and labels.count("PrevApplication") == 3 and labels.count("BureauContract") == 4
    ids = {n["id"] for n in pg["nodes"]}
    assert all(r["start"] in ids and r["end"] in ids for r in pg["relationships"]) and len(pg["relationships"]) == 7
    for rtype, k in (("HAS_PREV_APPLICATION", 3), ("HAS_BUREAU_CONTRACT", 4)):
        w = [r["properties"]["gat_attention_weight"] for r in pg["relationships"] if r["type"] == rtype]
        assert len(w) == k and sum(w) == pytest.approx(1.0, abs=1e-6) and min(w) >= 0.0
    assert set(pg["nodes"][0]["properties"]) >= set(E.CASE_FEATURE_NAMES) and set(pg["nodes"][-1]["properties"]) >= set(E.CBA_FEATURE_NAMES)
    assert pg["cypher_preview"][0].startswith("CREATE (c:Case")
    lone = E.export_case_property_graph(g, model, 104)  # no neighbours: a single node, no relationship
    assert len(lone["nodes"]) == 1 and lone["relationships"] == []
    with pytest.raises(KeyError):
        E.export_case_property_graph(g, model, 424242)
