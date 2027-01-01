"""Unit & end-to-end smoke tests for DEC-EXP-028 Multi-Representation Models, Temporal OOF, and Verifier.

Explicitly verifies all mandatory governance & mathematical invariants:
  1. Temporal OOF causality, 30-day embargo gap, Label-Lag disclosure, and strict per-fold inner_train preprocessing/vocab.
  2. Zero padding bleed (masking) for E28-C (GRU), E28-D (DeepSets), and E28-E (2-Hop HeteroGNN).
  3. Permutation invariance of E28-D (Attention-DeepSets) <= 1e-6.
  4. Finite forward/backward and exact attention sums (1.0 with neighbors / 0.0 isolated) on missing-history cases.
  5. Zero-pickle `.npz` (`allow_pickle=False`) weight roundtrip exact 0.0 parity.
  6. Synthetic end-to-end smoke test of Kaggle GPU runner (with `--resume` checkpoints) + Local Verifier.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from credit_risk.features.on_demand import ODT_EXTENDED_6, compute_whatif_odts_batch
from credit_risk.features.pit_v2_contract import (
    CONTRACTS_V2_BY_NAME,
    E27_D_COLUMNS,
    E27_D_CONTRACTS,
    compute_contract_v2_sha256,
)
from credit_risk.features.representation_contracts import (
    GRAPH_PAY_MONTHS_ACTIVE_COLS,
    PREREGISTERED_E28_DELONG_PAIRS,
    REP_CASE_META_COLS,
    SEQ_APPLPREV_COLS,
    SEQ_CBA2_MONTHLY_COLS,
    SET_CONTRACTS_ACTIVE_COLS,
)
from credit_risk.models.multi_rep.sequence_gru import D_PREV_IN
from credit_risk.models.multi_rep import (
    AttentionDeepSetsModel,
    DualStreamGRUModel,
    HeteroEgoGNN2Hop,
    LABEL_LAG_DISCLOSURE,
    LinearTabularPreprocessor,
    build_expanding_temporal_oof_folds,
    dual_gru_loss,
    fit_fold_vocabulary,
    hetero_2hop_loss,
    load_state_dict_npz,
    save_state_dict_npz,
)


def test_temporal_oof_embargo_label_lag_and_per_fold_vocab_isolation() -> None:
    dates = pd.date_range("2019-01-01", "2019-10-31", freq="D")
    folds = build_expanding_temporal_oof_folds(dates, embargo_days=30, inner_val_days=16)
    assert len(folds) == 3
    assert LABEL_LAG_DISCLOSURE["label_maturity_days_documented"] is None
    assert LABEL_LAG_DISCLOSURE["embargo_days_enforced"] == 30

    for f in folds:
        assert f.actual_embargo_days >= 30
        assert f.inner_train_max_date < f.inner_val_min_date
        assert f.inner_val_max_date < f.oof_min_date
        # Strictly disjoint index sets
        sets = [set(f.inner_train_idx), set(f.inner_val_idx), set(f.embargo_idx), set(f.oof_idx)]
        assert sum(len(s) for s in sets) == len(set().union(*sets))

    # Per-fold vocabulary isolation: category appearing ONLY in oof_target MUST NOT leak into inner_train vocab
    cat_vals = ["A"] * len(dates)
    for idx in folds[0].oof_idx:
        cat_vals[int(idx)] = "FUTURE_ONLY_CAT"
    df_cat = pd.DataFrame({"c1": cat_vals})
    v0 = fit_fold_vocabulary(df_cat.iloc[folds[0].inner_train_idx], ["c1"])
    assert "FUTURE_ONLY_CAT" not in v0["c1"]
    assert v0["c1"] == ["A"]


def test_masking_missing_history_permutation_invariance_and_zero_pickle_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(42)

    # --- 1. E28-C (Dual-Stream GRU): padding bleed == 0.0 & empty-history finite ---
    gru = DualStreamGRUModel(d_case=16, hidden=32, num_layers=2, dropout=0.0).eval()
    case_x = torch.randn(3, 16)
    prev_x = torch.randn(3, 5, D_PREV_IN)
    mon_x = torch.randn(3, 6, 10)
    prev_len = torch.tensor([3, 1, 0], dtype=torch.long)  # case 2 has 0 prev events
    mon_len = torch.tensor([4, 0, 0], dtype=torch.long)   # case 2 has 0 monthly events -> pure missing history!
    b1 = {"case_x": case_x, "prev_x": prev_x.clone(), "prev_len": prev_len, "mon_x": mon_x.clone(), "mon_len": mon_len}
    b2 = {"case_x": case_x, "prev_x": prev_x.clone(), "prev_len": prev_len, "mon_x": mon_x.clone(), "mon_len": mon_len}
    # Corrupt padded positions with extreme garbage -> MUST produce identical outputs!
    b2["prev_x"][0, 3:, :] = 99999.0
    b2["prev_x"][2, :, :] = -99999.0
    b2["mon_x"][1, :, :] = 88888.0
    out1, out2 = gru(b1), gru(b2)
    assert torch.isfinite(out1["logit_joint"]).all()
    assert float(torch.max(torch.abs(out1["logit_joint"] - out2["logit_joint"])).item()) == 0.0
    # Backward finite on missing-history rows
    gru.train()
    loss_g = dual_gru_loss(gru(b1), torch.tensor([0.0, 1.0, 0.0]), prev_len, mon_len)
    loss_g.backward()
    assert all(torch.isfinite(p.grad).all() for p in gru.parameters() if p.grad is not None)

    # --- 2. E28-D (Attention-DeepSets): exact permutation invariance <= 1e-6 & masking == 0.0 ---
    ds = AttentionDeepSetsModel(d_case=16, hidden=32, dropout=0.0).eval()
    set_x = torch.randn(3, 6, 21)
    set_mask = torch.tensor([
        [True, True, True, True, False, False],
        [True, True, False, False, False, False],
        [False, False, False, False, False, False],  # empty set (K=0)
    ])
    set_size = torch.tensor([4, 2, 0], dtype=torch.long)
    sb1 = {"case_x": case_x, "set_x": set_x.clone(), "set_mask": set_mask, "set_size": set_size}
    # Permute the 4 valid elements of case 0 and corrupt padded slots
    sb2 = {"case_x": case_x, "set_x": set_x.clone(), "set_mask": set_mask, "set_size": set_size}
    sb2["set_x"][0, :4, :] = set_x[0, [2, 0, 3, 1], :]
    sb2["set_x"][0, 4:, :] = 77777.0
    sb2["set_x"][2, :, :] = -77777.0
    so1, so2 = ds(sb1), ds(sb2)
    assert torch.isfinite(so1["logit_joint"]).all()
    assert float(torch.max(torch.abs(so1["logit_joint"] - so2["logit_joint"])).item()) <= 1e-6
    assert float(so1["att_w0"][2].sum().item()) == 0.0
    assert float(so1["att_w0"][0].sum().item()) == pytest.approx(1.0, abs=1e-6)

    # --- 3. E28-E (2-Hop HeteroEgoGNN): attention sums, masking & empty-graph finite ---
    gnn = HeteroEgoGNN2Hop(d_case=16, h=32, dropout=0.0).eval()
    pm = torch.tensor([[True, True, False], [False, False, False], [False, False, False]])
    cm = torch.tensor([[True, True, False], [True, False, False], [False, False, False]])
    pay_m = torch.zeros(3, 3, 4, dtype=torch.bool)
    pay_m[0, 0, :3] = True
    pay_m[0, 1, :2] = True
    gb1 = {
        "case_x": case_x,
        "prev_x": torch.randn(3, 3, D_PREV_IN),
        "prev_mask": pm,
        "k_prev": pm.sum(dim=1),
        "ct_x": torch.randn(3, 3, 21),
        "ct_mask": cm,
        "k_ct": cm.sum(dim=1),
        "pay_x": torch.randn(3, 3, 4, 5),
        "pay_mask": pay_m,
    }
    gb2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in gb1.items()}
    gb2["prev_x"][0, 2, :] = 55555.0
    gb2["ct_x"][2, :, :] = -55555.0
    gb2["pay_x"][0, 0, 3, :] = 44444.0
    go1, go2 = gnn(gb1), gnn(gb2)
    assert torch.isfinite(go1["logit_joint"]).all()
    assert float(torch.max(torch.abs(go1["logit_joint"] - go2["logit_joint"])).item()) == 0.0
    assert float(go1["alpha_prev"][0].sum().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(go1["alpha_prev"][2].sum().item()) == 0.0
    assert float(go1["alpha_ct"][2].sum().item()) == 0.0
    # Finite backward
    gnn.train()
    loss_gnn = hetero_2hop_loss(gnn(gb1), torch.tensor([0.0, 1.0, 0.0]), gb1["k_prev"], gb1["k_ct"])
    loss_gnn.backward()
    assert all(torch.isfinite(p.grad).all() for p in gnn.parameters() if p.grad is not None)

    # --- 4. Zero-pickle `.npz` weight roundtrip parity == 0.0 ---
    gnn.eval()
    ref_out = gnn(gb1)["logit_joint"].detach()
    save_state_dict_npz(gnn, tmp_path / "gnn_w.npz", tmp_path / "gnn_meta.json")
    gnn_reloaded = load_state_dict_npz(HeteroEgoGNN2Hop(d_case=16, h=32, dropout=0.0), tmp_path / "gnn_w.npz").eval()
    assert float(torch.max(torch.abs(gnn_reloaded(gb1)["logit_joint"].detach() - ref_out)).item()) == 0.0


def test_synthetic_end_to_end_e28_runner_resume_and_local_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full synthetic end-to-end smoke test: all 6 models + Temporal OOF + --resume + Local Verifier."""
    repo_root = Path(__file__).resolve().parents[3]
    runner_path = repo_root / "scripts" / "experiments" / "kaggle_exp028_multi_rep_runner.py"
    verifier_path = repo_root / "scripts" / "exp028_verify_kaggle_outputs.py"

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    runner = _load("_e28_runner_smoke", runner_path)
    verifier = _load("_e28_verifier_smoke", verifier_path)

    rng = np.random.default_rng(2028)
    e27_dir = tmp_path / "e27_ds"
    e28_dir = tmp_path / "e28_ds"
    e27_dir.mkdir(parents=True)
    e28_dir.mkdir(parents=True)

    cat_cols = sorted(c.name for c in E27_D_CONTRACTS if c.dtype == "category")

    def _make_tab_split(n: int, id_off: int, d_start: str, d_end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        cids = np.arange(id_off, id_off + n, dtype=np.int64)
        data: dict[str, Any] = {"case_id": cids}
        for col in E27_D_COLUMNS:
            if CONTRACTS_V2_BY_NAME[col].dtype == "category":
                data[col] = rng.choice(["A", "B", "C"], size=n).astype(object)
            else:
                data[col] = rng.uniform(5.0, 200.0, size=n).astype(np.float32)
        data["requested_credit_amount"] = rng.uniform(10_000.0, 90_000.0, size=n).astype(np.float32)
        data["requested_annuity"] = (data["requested_credit_amount"] * rng.uniform(0.05, 0.12, size=n)).astype(np.float32)
        data["main_monthly_income"] = rng.uniform(20_000.0, 120_000.0, size=n).astype(np.float32)
        data["static_pmtnum_254L"] = rng.choice([12.0, 24.0, 36.0], size=n).astype(np.float32)
        data["ap_outdebt_sum_t0d"] = rng.uniform(0.0, 20_000.0, size=n).astype(np.float32)
        data["cba_act_instl_sum_t0d"] = rng.uniform(0.0, 4_000.0, size=n).astype(np.float32)
        df = pd.DataFrame(data)
        odt = compute_whatif_odts_batch(df, feature_subset=ODT_EXTENDED_6)
        for oc in ODT_EXTENDED_6:
            df[oc] = odt[oc]
        dsr = df["debt_service_ratio"].to_numpy(dtype=np.float64)
        prob = 1.0 / (1.0 + np.exp(-(30.0 * (dsr - float(np.median(dsr))) - 1.5)))
        y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.int32)
        if y.sum() < 20:
            y[:20] = 1
        if (y == 0).sum() < 20:
            y[-20:] = 0
        dates = pd.date_range(d_start, d_end, periods=n)
        y_df = pd.DataFrame({"case_id": cids, "target": y, "date_decision": dates})
        return df[["case_id", *E27_D_COLUMNS]], y_df

    all_cids: list[int] = []
    all_y: dict[str, pd.DataFrame] = {}
    for stem, n, off, ds, de in (
        ("train_fit", 400, 1, "2019-01-01", "2019-10-31"),
        ("train_stop", 140, 1000, "2019-11-01", "2019-12-31"),
        ("validation", 140, 2000, "2020-01-01", "2020-03-31"),
    ):
        x_df, y_df = _make_tab_split(n, off, ds, de)
        x_df.to_parquet(e27_dir / f"X_{stem}_exp027.parquet", index=False)
        y_df.to_parquet(e27_dir / f"y_{stem}_exp027.parquet", index=False)
        all_cids.extend(y_df["case_id"].tolist())
        all_y[stem] = y_df

    # Frozen E27-D & E27-D-RES reference predictions (aligned with target signal)
    for stem in ("train_stop", "validation"):
        y_s = all_y[stem]
        p_sig = np.clip(0.05 + 0.35 * y_s["target"].to_numpy(dtype=np.float64) + rng.uniform(0.0, 0.15, size=len(y_s)), 1e-4, 0.99)
        for prefix in ("ref_e27_d", "ref_e27_d_res"):
            pd.DataFrame({"case_id": y_s["case_id"], "raw_pd": p_sig, "calibrated_pd": p_sig}).to_parquet(
                e28_dir / f"{prefix}_predictions_{stem}.parquet", index=False
            )

    # Synthetic MIT representation parquets (leave every 10th case as missing-history!)
    ap_rows, mon_rows, ct_rows, pay_rows, meta_rows = [], [], [], [], []
    for cid in all_cids:
        if cid % 10 == 0:
            meta_rows.append({"case_id": cid, "k_prev_raw": 0, "k_prev_kept": 0, "seq_prev_capped": 0.0, "k_monthly_raw": 0, "k_monthly_kept": 0, "seq_monthly_capped": 0.0, "k_contract_raw": 0, "k_contract_kept": 0, "set_contract_capped": 0.0, "k_pay_months_kept": 0})
            continue
        for ev in range(2):
            ap_rows.append({"case_id": cid, "event_idx": ev, "num_group1": ev, "cdays": 18000 + ev * 10, "t0_eff_days": 18050, "days_before_t0_eff": float(50 - ev * 10), "inter_event_days": float(10 * ev), "credamount": 25000.0, "annuity": 2500.0, "income": 40000.0, "tenor": 12.0, "currdebt_pit": 5000.0, "actualdpd_pit": 0.0, "maxdpdtol_pit": 0.0, "has_valid_debt_obs": 1.0, "is_approved_pit": 1.0, "is_activated_pit": 1.0, "status_declined": 0.0, "status_closed": 0.0, "status_active": 1.0, "status_tender": 0.0})
        for ma in (3, 2, 1):
            mon_rows.append({"case_id": cid, "m_ago": ma, "delta_m_prev": 1.0, "n_contracts_reported": 2.0, "dpd_max": float(ma), "dpd_mean": float(ma), "dpd_gt0_share": 0.5, "dpd_gt30_flag": 0.0, "overdue_sum": 100.0, "overdue_max": 100.0})
        for cu in (0, 2):
            ct_rows.append({"case_id": cid, "contract_uid": cu, "is_bureau_b": 0.0, "days_since_start_t0d": 120.0, "days_to_end_t0d": 240.0, "exposure": 50000.0, "outstanding_debt": 20000.0, "d1_overdue_debt": 0.0, "monthly_instalment": 2000.0, "utilization_ratio": 0.4, "d1_dpdmax": 0.0, "d1_num_overdue_instls": 0.0, "has_d1_obs": 1.0, "has_d2_obs": 1.0, "d2_pit_months": 3.0, "d2_min_m_ago": 1.0, "d2_max_dpd": 2.0, "d2_max_dpd_6m": 2.0, "d2_max_overdue": 50.0, "d2_dpd_gt0_share": 0.3})
            for ma in (2, 1):
                pay_rows.append({"case_id": cid, "contract_uid": cu, "m_ago": ma, "pmts_dpd": float(ma), "pmts_overdue": 50.0, "is_dpd_gt0": 1.0, "is_overdue_gt0": 1.0})
        meta_rows.append({"case_id": cid, "k_prev_raw": 2, "k_prev_kept": 2, "seq_prev_capped": 0.0, "k_monthly_raw": 3, "k_monthly_kept": 3, "seq_monthly_capped": 0.0, "k_contract_raw": 2, "k_contract_kept": 2, "set_contract_capped": 0.0, "k_pay_months_kept": 4})

    pd.DataFrame(ap_rows)[list(SEQ_APPLPREV_COLS)].to_parquet(e28_dir / "seq_applprev_pit_v2.parquet", index=False)
    pd.DataFrame(mon_rows)[list(SEQ_CBA2_MONTHLY_COLS)].to_parquet(e28_dir / "seq_cba2_active_monthly_pit_v2.parquet", index=False)
    pd.DataFrame(ct_rows)[list(SET_CONTRACTS_ACTIVE_COLS)].to_parquet(e28_dir / "set_bureau_contracts_active_pit_v2.parquet", index=False)
    pd.DataFrame(pay_rows)[list(GRAPH_PAY_MONTHS_ACTIVE_COLS)].to_parquet(e28_dir / "graph_payment_months_active_pit_v2.parquet", index=False)
    pd.DataFrame(meta_rows)[list(REP_CASE_META_COLS)].to_parquet(e28_dir / "rep_case_meta_pit_v2.parquet", index=False)

    def _write_manifest(d: Path, dec: str) -> None:
        files = {fp.name: {"sha256": hashlib.sha256(fp.read_bytes()).hexdigest(), "bytes": fp.stat().st_size} for fp in sorted(d.iterdir()) if fp.is_file()}
        (d / "dataset_manifest.json").write_text(json.dumps({"dec_id": dec, "test_rows": 0, "hashes": {"contract_v2_sha256": compute_contract_v2_sha256()}, "files": files}), encoding="utf-8")

    _write_manifest(e27_dir, "DEC-EXP-027")
    _write_manifest(e28_dir, "DEC-EXP-028")

    out_dir = tmp_path / "e28_out"
    argv = [
        "kaggle_exp028_multi_rep_runner.py",
        "--e27-dataset-dir", str(e27_dir),
        "--e28-dataset-dir", str(e28_dir),
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--fast-smoke",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert runner.main() == 0

    # M1 check: E27-D-OOF used exact 8 monotone constraints matching frozen E27-D
    e27_oof_cp = json.loads((out_dir / "models" / "E27-D-OOF" / "checkpoint_done.json").read_text(encoding="utf-8"))
    assert e27_oof_cp["monotone_nonzeros"] == 8

    # M2 checks:
    # (a) Non-resume run hashed the CURRENT resource_benchmark.json -> --resume skips cleanly (config_signature matches!)
    d_cp_before = (out_dir / "models" / "E28-D" / "checkpoint_done.json").read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    assert runner.main() == 0
    assert (out_dir / "models" / "E28-D" / "checkpoint_done.json").read_text(encoding="utf-8") == d_cp_before

    # (b) Standalone E28-D produces EXACT 0.0 diff vs sequential run on OOF fold 0 (seed set BEFORE model init!)
    d_solo_dir = tmp_path / "e28_d_solo"
    monkeypatch.setattr(sys, "argv", [
        "kaggle_exp028_multi_rep_runner.py",
        "--e27-dataset-dir", str(e27_dir),
        "--e28-dataset-dir", str(e28_dir),
        "--output-dir", str(d_solo_dir),
        "--device", "cpu",
        "--fast-smoke",
        "--models", "E28-D",
    ])
    assert runner.main() == 0
    oof_seq = pd.read_parquet(out_dir / "models" / "E28-D" / "predictions_oof.parquet")["raw_pd"].to_numpy()
    oof_solo = pd.read_parquet(d_solo_dir / "models" / "E28-D" / "predictions_oof.parquet")["raw_pd"].to_numpy()
    assert float(np.max(np.abs(oof_seq - oof_solo))) == 0.0

    # (c) Config mismatch (--embargo-days 35) MUST NOT hit old embargo=30 checkpoint
    assert runner._checkpoint_ok(out_dir / "models" / "E28-D", "different_config_signature") is False

    # (d) Truncated/corrupted checkpoint_done.json MUST NOT crash _checkpoint_ok (returns False -> rebuilds cleanly)
    corrupt_cp = d_solo_dir / "models" / "E28-D" / "checkpoint_done.json"
    corrupt_cp.write_text("{truncated", encoding="utf-8")
    assert runner._checkpoint_ok(d_solo_dir / "models" / "E28-D", "any") is False
    monkeypatch.setattr(sys, "argv", [
        "kaggle_exp028_multi_rep_runner.py",
        "--e27-dataset-dir", str(e27_dir),
        "--e28-dataset-dir", str(e28_dir),
        "--output-dir", str(d_solo_dir),
        "--device", "cpu",
        "--fast-smoke",
        "--models", "E28-D",
        "--resume",
    ])
    assert runner.main() == 0
    assert json.loads(corrupt_cp.read_text(encoding="utf-8"))["files"]

    # Verify 3-level comparison structure & m=7 Holm-Bonferroni & E28-A C-selection disclosure
    ablation = json.loads((out_dir / "ablation_metrics.json").read_text(encoding="utf-8"))
    assert set(ablation["comparisons"].keys()) == {"algorithm_level", "representation_level", "pipeline_level"}
    assert len(ablation["holm_bonferroni"]) == len(PREREGISTERED_E28_DELONG_PAIRS) == 7
    assert ablation["test_rows"] == 0
    assert ablation["label_lag_disclosure"]["embargo_days_enforced"] == 30
    assert "e28_a_c_selection_disclosure" in ablation

    # Run independent Local Verifier (zero-pickle, SHA-256, CPU parity on all 6 models, independent AUC/DeLong/Holm, USS < 2.5 GB)
    rep = verifier.verify_e28_kaggle_outputs(
        out_dir, e27_dir, e28_dir, tmp_path / "local_ver.json", neural_parity_sample_n=50, oof_psi_cap=10.0
    )
    assert rep["all_passed"] is True, json.dumps(rep, indent=2)
    assert rep["required_models_ok"] is True
    assert rep["auc_repro_ok"] is True
    assert rep["holm_m7_ok"] is True
    assert rep["uss_gate_ok"] is True
    assert rep["oof_psi_gate_ok"] is True
    assert set(rep["parity_checks"].keys()) == {"E28-A", "E28-B", "E28-C", "E28-D", "E28-E", "E28-F"}
    for mid, chk in rep["parity_checks"].items():
        assert chk["passed"] is True, f"{mid} failed parity: {chk}"

    # Verify fail-closed AC-E28-06 OOF->STOP PSI gate blocks when max PSI >= cap
    max_psi = max(rep["oof_to_stop_logit_psi_local"].values())
    if max_psi > 0.0:
        rep_strict = verifier.verify_e28_kaggle_outputs(
            out_dir, e27_dir, e28_dir, None, neural_parity_sample_n=50, oof_psi_cap=max_psi * 0.5
        )
        assert rep_strict["oof_psi_gate_ok"] is False
        assert rep_strict["all_passed"] is False

    # M3 negative test 1: Missing models (only E27-D-OOF, E28-A, E28-F) MUST FAIL verifier!
    partial_dir = tmp_path / "e28_partial"
    monkeypatch.setattr(sys, "argv", [
        "kaggle_exp028_multi_rep_runner.py",
        "--e27-dataset-dir", str(e27_dir),
        "--e28-dataset-dir", str(e28_dir),
        "--output-dir", str(partial_dir),
        "--device", "cpu",
        "--fast-smoke",
        "--models", "E27-D-OOF,E28-A,E28-F",
    ])
    assert runner.main() == 0
    rep_partial = verifier.verify_e28_kaggle_outputs(
        partial_dir, e27_dir, e28_dir, None, neural_parity_sample_n=50, oof_psi_cap=10.0
    )
    assert rep_partial["required_models_ok"] is False
    assert rep_partial["all_passed"] is False

    # M3 negative test 2: Tampered ablation_metrics.json (AUC=0.999, p_adj=0.0, even with refreshed SHA) MUST FAIL!
    tampered_ab = json.loads((out_dir / "ablation_metrics.json").read_text(encoding="utf-8"))
    tampered_ab["models"]["E28-F"]["val_roc_auc"] = 0.999
    for k in tampered_ab["holm_bonferroni"]:
        tampered_ab["holm_bonferroni"][k]["p_adj"] = 0.0
    (out_dir / "ablation_metrics.json").write_text(json.dumps(tampered_ab, indent=2) + "\n", encoding="utf-8")
    man = json.loads((out_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    man["files"]["ablation_metrics.json"]["sha256"] = hashlib.sha256((out_dir / "ablation_metrics.json").read_bytes()).hexdigest()
    (out_dir / "artifact_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    rep_tampered = verifier.verify_e28_kaggle_outputs(
        out_dir, e27_dir, e28_dir, None, neural_parity_sample_n=50, oof_psi_cap=10.0
    )
    assert rep_tampered["auc_repro_ok"] is False
    assert rep_tampered["holm_m7_ok"] is False
    assert rep_tampered["all_passed"] is False

    # M3 NaN-safety negative test: NaN AUC / missing p_value MUST FAIL verifier (never silently pass!)
    nan_ab = json.loads((out_dir / "ablation_metrics.json").read_text(encoding="utf-8"))
    nan_ab["models"]["E28-F"]["val_roc_auc"] = float("nan")
    first_pair = next(iter(nan_ab["delong_paired"]))
    nan_ab["delong_paired"][first_pair].pop("p_value", None)
    (out_dir / "ablation_metrics.json").write_text(json.dumps(nan_ab, indent=2) + "\n", encoding="utf-8")
    man["files"]["ablation_metrics.json"]["sha256"] = hashlib.sha256((out_dir / "ablation_metrics.json").read_bytes()).hexdigest()
    (out_dir / "artifact_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    rep_nan = verifier.verify_e28_kaggle_outputs(
        out_dir, e27_dir, e28_dir, None, neural_parity_sample_n=50, oof_psi_cap=10.0
    )
    assert rep_nan["auc_repro_ok"] is False
    assert rep_nan["holm_m7_ok"] is False
    assert rep_nan["all_passed"] is False


def test_e27_d_oof_params_exact_match_frozen_e27_d_booster() -> None:
    """M1 closure test: verify E27-D-OOF LightGBM params match frozen E27-D `model.txt` 1-to-1."""
    from credit_risk.features.pit_v2_contract import get_e27_monotone_constraints

    repo_root = Path(__file__).resolve().parents[3]
    runner_path = repo_root / "scripts" / "experiments" / "kaggle_exp028_multi_rep_runner.py"
    spec = importlib.util.spec_from_file_location("_e28_runner_m1", runner_path)
    assert spec and spec.loader
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    mono_vec = list(get_e27_monotone_constraints(E27_D_COLUMNS))
    params = runner.build_e27_d_oof_lgb_params(mono_vec, fast_smoke=False)
    assert params["monotone_constraints_method"] == "basic"
    assert params["monotone_constraints"] == mono_vec
    assert sum(1 for x in params["monotone_constraints"] if x != 0) == 8

    frozen_model_txt = repo_root.parent / "results" / "dec_exp_027_outputs" / "models" / "E27-D" / "bundle" / "model.txt"
    if frozen_model_txt.is_file():
        kv: dict[str, str] = {}
        in_params = False
        for raw_line in frozen_model_txt.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line == "parameters:":
                in_params = True
                continue
            if in_params and line.startswith("[") and line.endswith("]") and ":" in line:
                k, v = line[1:-1].split(":", 1)
                kv[k.strip()] = v.strip()
        assert kv["monotone_constraints_method"] == params["monotone_constraints_method"] == "basic"
        assert [int(x) for x in kv["monotone_constraints"].split(",")] == params["monotone_constraints"]
        assert float(kv["feature_fraction"]) == pytest.approx(params["colsample_bytree"])
        assert float(kv["bagging_fraction"]) == pytest.approx(params["subsample"])
        assert int(kv["bagging_freq"]) == params["subsample_freq"]
        assert int(kv["min_data_in_leaf"]) == params["min_child_samples"]
        assert float(kv["lambda_l1"]) == pytest.approx(params["reg_alpha"])
        assert float(kv["lambda_l2"]) == pytest.approx(params["reg_lambda"])
        assert int(kv["seed"]) == params["random_state"]
        assert int(kv["deterministic"]) == int(params["deterministic"])
        assert int(kv["force_col_wise"]) == int(params["force_col_wise"])
