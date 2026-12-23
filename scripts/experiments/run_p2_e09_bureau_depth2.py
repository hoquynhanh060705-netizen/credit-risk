"""P2/E09 (SPEC-P2-E09-BUREAU-DEPTH2-V3): 28 Depth-2 bureau features + the pre-registered LightGBM ladder and TabM ensemble.

    .venv\\Scripts\\python.exe scripts/experiments/run_p2_e09_bureau_depth2.py --smoke-test   # 8,000 rows/split, 20 trees, < 60 s
    .venv\\Scripts\\python.exe scripts/experiments/run_p2_e09_bureau_depth2.py                # full, < 1,500 s

Phase 1 extracts the features with DuckDB (8 passes `case_id % 8`, 1.5 GB, 2 threads) from the three locked scaffolds only (SAFE-01), writes
features_/diagnostics_{split}_p2_depth2.parquet, then closes DuckDB before the 134-column V5 matrices are loaded. Phase 2 trains
lgbm_p2_cba2 (154) / lgbm_p2_full (162) / lgbm_p2_seq (166) with the E06/E07 V5 Clean recipe (early stopping on TRAIN_STOP Log-Loss),
picks M*_p2 by TRAIN_STOP Log-Loss and fits the logit-stacking ens_p2_tabm on TRAIN_STOP. VALIDATION is a confirmatory audit only:
6 paired DeLong tests in one Holm family, 13-week stability, no-history guardrail. TEST is never read. No .pkl is written.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

import run_e03_grand_ensemble as e03  # noqa: E402  (TabM seeds)
import run_e05_ensemble as e05  # noqa: E402  (sha256, metrics)
import run_e06_e07_sequence as e67  # noqa: E402  (verify_locks, load_x, lgbm_fit, stability_analysis, RamMonitor)
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models import bureau_depth2_p2_e09 as D  # noqa: E402
from credit_risk.models.ensemble import MultiFamilyEnsemble, holm_bonferroni_correction  # noqa: E402
from credit_risk.silver.reader import read_silver_table  # noqa: E402

OUT, SMOKE_OUT, SEQ = "models/challenger_v5/depth2", ".tmp/p2_e09_smoke", "models/challenger_v5/sequence/"
SPLITS, SMOKE_ROWS, GB = e67.SPLITS, e67.SMOKE_ROWS, e67.GB
SEQ_LOCK = "docs/handoffs/cr_e06_e07_sequence_candidate.json"
E06_SEQ_COLS = ["e06_gru_oof_logit", "e06_gru_traj_delta", "e06_gru_seq_std", "seq_capped"]  # 3 GRU columns + seq_capped (plan X1)
EXPECTED_ROWS = {"train_fit": 828_906, "train_stop": 241_856, "validation": 226_794}
EXPECTED_FEATURES = {"lgbm_p2_cba2": 154, "lgbm_p2_full": 162, "lgbm_p2_seq": 166}
CANDIDATES = tuple(EXPECTED_FEATURES)
V5_VAL_AUC = e67.V5_VAL_AUC
NH_GATE = {"M*_p2": -0.015, "ens_p2_tabm": -0.005}  # pre-registered no-history AUC tolerances vs v5_clean (plan B8 / X2)
CODE_FILES = ["src/credit_risk/models/bureau_depth2_p2_e09.py", "tests/unit/test_credit_bureau_depth2.py", "scripts/experiments/run_p2_e09_bureau_depth2.py",
              "docs/plans/plan_p2_credit_bureau_depth2_and_e08.md"]
assert E06_SEQ_COLS == e67.S.E06_COLS + ["seq_capped"]


def fail(msg: str) -> None:
    raise SystemExit(f"P2/E09 FAIL-CLOSED: {msg}")


def jdump(obj: Any, path: Path) -> None:
    def conv(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(f"not JSON serialisable: {type(o)}")
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv, sort_keys=False), encoding="utf-8")


def verify_p2_locks(args: argparse.Namespace) -> dict[str, Any]:
    """AC-P2-01: the E06/E07 verification (SAFE-01, DATA_LOCK, matrix SHA sweep, pinned inputs) + the E06 artifacts this run consumes."""
    prov = e67.verify_locks(args)
    inv = e67.rj(SEQ_LOCK)["file_inventory"]
    need = [f"{SEQ}features_{s}_e06_e07.parquet" for s in SPLITS] + [f"{SEQ}predictions_validation_lgbm_e06.parquet", f"{SEQ}predictions_validation_ens_seq_tabm.parquet"]
    pins = []
    for rel in need:
        actual = e05.sha256(REPO_ROOT / rel)
        if rel not in inv or actual != inv[rel]["sha256"]:
            fail(f"{rel}: SHA-256 {actual} differs from {SEQ_LOCK}")
        pins.append({"path": rel, "sha256": actual})
    prov["sequence_pins"] = pins
    return prov


# ---------------------------------------------------------------------------------------------------------------------
# phase 1: extraction
# ---------------------------------------------------------------------------------------------------------------------
def extract_phase(ram: Any, smoke: bool, cid: dict[str, np.ndarray], dates: dict[str, np.ndarray], out_dir: Path) -> dict[str, Any]:
    sizes = {s: len(cid[s]) for s in SPLITS}
    scaffold = pd.concat([pd.DataFrame({"case_id": cid[s], "date_decision": dates[s]}) for s in SPLITS], ignore_index=True)
    if scaffold["case_id"].duplicated().any():
        fail("a case_id appears in more than one scaffold split")
    if not smoke and sizes != EXPECTED_ROWS:
        fail(f"scaffold sizes {sizes} differ from {EXPECTED_ROWS}")
    spill = REPO_ROOT / ".tmp" / f"p2_e09_spill_{os.getpid()}"
    before = ram.peak
    ram.peak = 0  # restart the sampler so the extraction phase has its own peak
    t0 = time.monotonic()
    con = D.make_connection(spill)
    try:
        for name, table in (("bureau_a_src", "credit_bureau_a_2"), ("bureau_b_src", "credit_bureau_b_2")):
            read_silver_table(table, release_id=e67.SILVER_RELEASE, con=con, value_mode="raw_exact").create_view(name)
        feats, diags = D.extract_depth2(con, "bureau_a_src", "bureau_b_src", scaffold, n_partitions=8)
        print(f"  extraction (8 passes case_id % 8) done in {time.monotonic() - t0:.1f}s", flush=True)
        audit = D.count_pit_violations(con, "bureau_a_src", "bureau_b_src", scaffold)
        probe = scaffold.iloc[sizes["train_fit"] + sizes["train_stop"]:][:SMOKE_ROWS]  # first VALIDATION cases: 1 pass vs the 8-pass result
        f1, d1 = D.extract_depth2(con, "bureau_a_src", "bureau_b_src", probe, n_partitions=1)
        ref = feats.set_index("case_id").loc[probe["case_id"].to_numpy()]
        equivalent = bool(np.array_equal(f1["case_id"].to_numpy(), probe["case_id"].to_numpy())
                          and np.allclose(f1[D.FEATURES].to_numpy(np.float64), ref[D.FEATURES].to_numpy(np.float64), rtol=1e-5, atol=1e-6, equal_nan=True)
                          and np.array_equal(d1[D.DIAG].to_numpy(), diags.set_index("case_id").loc[probe["case_id"].to_numpy()][D.DIAG].to_numpy()))
        uss_now = e67.RamMonitor._mem(e67.psutil.Process()) if e67.psutil else 0  # DuckDB lives in this process; sample before closing it
    finally:
        con.close()
        del con
        gc.collect()
        shutil.rmtree(spill, ignore_errors=True)
    extract_peak = max(ram.peak, uss_now) / GB
    ram.peak = max(before, ram.peak, uss_now)
    feat, diag, start = {}, {}, 0
    for s in SPLITS:
        sl = slice(start, start + sizes[s])
        start += sizes[s]
        feat[s], diag[s] = feats.iloc[sl].reset_index(drop=True), diags.iloc[sl].reset_index(drop=True)
        if not (np.array_equal(feat[s]["case_id"].to_numpy(), cid[s]) and np.array_equal(diag[s]["case_id"].to_numpy(), cid[s])):
            fail(f"{s}: depth2 output is not 1:1 with the scaffold")
        feat[s].to_parquet(out_dir / f"features_{s}_p2_depth2.parquet", index=False)
        diag[s].to_parquet(out_dir / f"diagnostics_{s}_p2_depth2.parquet", index=False)
    del feats, diags, scaffold
    gc.collect()
    return {"feat": feat, "diag": diag, "audit": audit, "equivalent_1_vs_8": equivalent, "extract_seconds": round(time.monotonic() - t0, 1), "extract_peak_gb": extract_peak}


def monthly_coverage(feat: dict[str, pd.DataFrame], diag: dict[str, pd.DataFrame], dates: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    df = pd.concat([pd.DataFrame({"month": [d[:7] for d in dates[s]], "cls": feat[s]["cba2_pmts_dpd_303P_parent_max_max"].notna().to_numpy(),
                                  "act": feat[s]["cba2_pmts_dpd_1073P_parent_max_max"].notna().to_numpy(), "a": (diag[s]["diag_cba2_coverage_state"] == D.COVERED_PIT).to_numpy(),
                                  "b": (diag[s]["diag_cbb2_coverage_state"] == D.COVERED_PIT).to_numpy()}) for s in SPLITS], ignore_index=True)
    g = df.groupby("month").agg(n=("cls", "size"), cls_slot_var=("cls", "mean"), act_slot_var=("act", "mean"), cba2_covered_pit=("a", "mean"), cbb2_covered_pit=("b", "mean"))
    return [{"month": m, "n": int(r["n"]), **{k: round(float(r[k]), 4) for k in ("cls_slot_var", "act_slot_var", "cba2_covered_pit", "cbb2_covered_pit")}} for m, r in g.iterrows()]


# ---------------------------------------------------------------------------------------------------------------------
# phase 2 helpers
# ---------------------------------------------------------------------------------------------------------------------
def subgroup_report(y: np.ndarray, scores: dict[str, np.ndarray], diag_val: pd.DataFrame) -> dict[str, Any]:
    sa, sb = diag_val["diag_cba2_coverage_state"].to_numpy(), diag_val["diag_cbb2_coverage_state"].to_numpy()
    no_hist = (sa < D.COVERED_PIT) & (sb < D.COVERED_PIT)  # X2: no valid < T0 record in either bureau
    groups = {"NO_HISTORY_TOTAL": no_hist, "HAS_HISTORY": ~no_hist}
    for tag, st in (("cba2", sa), ("cbb2", sb)):
        groups |= {f"{tag}_{n}": st == v for n, v in (("NO_RAW_SOURCE", 0), ("PIT_FILTERED_EMPTY", 1), ("COVERED_PIT", 2))}
    out: dict[str, Any] = {}
    for g, m in groups.items():
        yy = y[m]
        info: dict[str, Any] = {"n": int(m.sum()), "n_pos": int(yy.sum()), "evaluable": bool(0 < yy.sum() < len(yy)), "models": {}}
        if info["evaluable"]:
            info["models"] = {k: {"roc_auc": float(roc_auc_score(yy, s[m])), "pr_auc": float(average_precision_score(yy, s[m]))} for k, s in scores.items()}
        out[g] = info
    return out


def no_history_gate(sub: dict[str, Any], m_star: str) -> dict[str, Any]:
    g, res = sub["NO_HISTORY_TOTAL"], {}
    for label, model in (("M*_p2", m_star), ("ens_p2_tabm", "ens_p2_tabm")):
        if not g["evaluable"]:  # fail-closed: a group that cannot be scored cannot pass
            res[label] = {"model": model, "delta_auc": None, "threshold": NH_GATE[label], "passed": False, "note": "NOT_EVALUABLE"}
            continue
        d = g["models"][model]["roc_auc"] - g["models"]["v5_clean"]["roc_auc"]
        res[label] = {"model": model, "delta_auc": float(d), "threshold": NH_GATE[label], "passed": bool(d >= NH_GATE[label])}
    return res


def h3b(weekly: dict[str, Any], name: str) -> dict[str, Any]:
    ci = weekly["bootstrap"].get(name, {}).get("v5_clean")
    stab = weekly["block"]["models"].get(name, {}).get("stability") if weekly.get("block") else None
    if not ci or stab is None:
        return {"model": name, "status": "NOT_EVALUATED (no bootstrap)"}
    return {"model": name, "ci_95_low": ci["ci_95_low"], "ci_95_high": ci["ci_95_high"], "composite_stability": stab,
            "protocol_win (ci_95_low > 0)": bool(ci["ci_95_low"] > 0), "non_inferior (ci_95_low > -0.020 and stability >= 0.42)": bool(ci["ci_95_low"] > -0.020 and stab >= 0.42)}


# ---------------------------------------------------------------------------------------------------------------------
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--matrix-dir", type=Path, default=REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1")
    p.add_argument("--bootstrap-iters", type=int, default=None, help="default 1000 (0 with --smoke-test)")
    args = p.parse_args()
    if args.bootstrap_iters is None:
        args.bootstrap_iters = 0 if args.smoke_test else 1000
    t0 = time.monotonic()
    out_dir = REPO_ROOT / (SMOKE_OUT if args.smoke_test else OUT)
    report_dir = out_dir if args.smoke_test else REPO_ROOT / "reports" / "experiments"
    for d in (out_dir, report_dir, REPO_ROOT / ".tmp"):
        d.mkdir(parents=True, exist_ok=True)
    with e67.RamMonitor() as ram:
        return run(args, args.smoke_test, t0, out_dir, report_dir, ram)


def run(args: argparse.Namespace, smoke: bool, t0: float, out_dir: Path, report_dir: Path, ram: Any) -> int:
    prov = verify_p2_locks(args)
    mdir = args.matrix_dir
    ys = {s: e67.read_split(mdir / f"y_{s}_v2.parquet", smoke) for s in SPLITS}  # the 3 locked scaffolds: the only case_id source
    y = {s: d["target"].to_numpy().astype(np.int32) for s, d in ys.items()}
    cid = {s: d["case_id"].to_numpy() for s, d in ys.items()}
    dates = {s: d["date_decision"].astype(str).to_numpy() for s, d in ys.items()}
    vocab = json.loads((mdir / prov["vocabulary_file"]).read_text(encoding="utf-8"))
    print(f"[1/7] locks verified (SAFE-01, {len(prov['pinned_inputs'])} pins + {len(prov['sequence_pins'])} E06 pins, mode={'smoke' if smoke else 'full'}, rows {[len(v) for v in y.values()]})", flush=True)

    # ---- phase 1: DuckDB extraction, then DuckDB is closed and collected before any model matrix is loaded ----
    ex = extract_phase(ram, smoke, cid, dates, out_dir)
    feat, diag, audit = ex["feat"], ex["diag"], ex["audit"]
    coverage_by_month = monthly_coverage(feat, diag, dates)
    states = {s: {tag: {n: int((diag[s][f"diag_{tag}_coverage_state"] == v).sum()) for n, v in (("NO_RAW_SOURCE", 0), ("PIT_FILTERED_EMPTY", 1), ("COVERED_PIT", 2))} for tag in ("cba2", "cbb2")} for s in SPLITS}
    shape_ok, nan_ok = True, True
    for s in SPLITS:
        for tag, shape, cols in (("cba2", D.SHAPE_A, D.A_FEATURES[2:]), ("cbb2", D.SHAPE_B, D.B_FEATURES[2:])):
            empty = (diag[s][f"diag_{tag}_pit_rows"] == 0).to_numpy()
            shape_ok &= bool(feat[s][shape].notna().all().all() and (feat[s].loc[empty, shape] == 0.0).all().all() and (feat[s].loc[~empty, shape[0]] >= 1.0).all())
            nan_ok &= bool(feat[s].loc[empty, cols].isna().all().all())
    print(f"[2/7] depth2 features extracted in {ex['extract_seconds']}s (extraction peak {ex['extract_peak_gb']:.2f} GB), PIT audit {audit}, 1-vs-8 equivalent: {ex['equivalent_1_vs_8']}", flush=True)

    # ---- phase 2: V5 matrices + the three LightGBM models (in-place columns, n_jobs=2) ----
    x = {s: e67.load_x(s, args, vocab, cid[s]) for s in SPLITS}
    seq = {}
    for s in SPLITS:
        seq[s] = pd.read_parquet(REPO_ROOT / SEQ / f"features_{s}_e06_e07.parquet", columns=["case_id"] + E06_SEQ_COLS)
        seq[s] = seq[s].iloc[:len(cid[s])].reset_index(drop=True) if smoke else seq[s]
        if not np.array_equal(seq[s]["case_id"].to_numpy(), cid[s]):
            fail(f"{s}: E06 features are not 1:1 with the scaffold")
    variants = {"lgbm_p2_cba2": lambda: {s: feat[s][["case_id"] + D.A_FEATURES] for s in SPLITS},
                "lgbm_p2_full": lambda: {s: feat[s] for s in SPLITS},
                "lgbm_p2_seq": lambda: {s: pd.concat([feat[s], seq[s][E06_SEQ_COLS]], axis=1) for s in SPLITS}}
    models, feature_sets = {}, {}
    for name, build in variants.items():
        extra = build()
        feature_sets[name] = [c for c in extra["train_fit"].columns if c != "case_id"]
        if any(c.startswith("diag_") for c in feature_sets[name]):
            fail(f"{name}: a diagnostic column reached the predictors")
        models[name] = e67.lgbm_fit(name, x, extra, y, 2, smoke, out_dir)
        del extra
        gc.collect()
        print(f"  {name}: {models[name]['n_features']} features, {models[name]['best_iteration']} trees, {models[name]['seconds']}s", flush=True)
    if any(models[m]["n_features"] != EXPECTED_FEATURES[m] for m in CANDIDATES):
        fail(f"feature counts {[models[m]['n_features'] for m in CANDIDATES]} differ from {list(EXPECTED_FEATURES.values())}")
    del x, seq
    diag_val = diag["validation"]
    del feat, diag
    gc.collect()

    # ---- reference scores: locked V5 / E06 / E07-ensemble vectors and the TabM E04 average ----
    n_stop, n_val = len(y["train_stop"]), len(y["validation"])
    v5 = {sp: pd.read_parquet(REPO_ROOT / e67.V5 / f"predictions_{sp}_clean_3way.parquet") for sp in ("train_stop", "validation")}
    locked = {"lgbm_e06": pd.read_parquet(REPO_ROOT / SEQ / "predictions_validation_lgbm_e06.parquet"),
              "ens_seq_tabm": pd.read_parquet(REPO_ROOT / SEQ / "predictions_validation_ens_seq_tabm.parquet")}
    for sp in ("train_stop", "validation"):
        if not np.array_equal(v5[sp]["case_id"].to_numpy()[:len(y[sp])], cid[sp]):
            fail(f"v5_clean/{sp}: case_id not 1:1")
    for k, df in locked.items():
        if not (np.array_equal(df["case_id"].to_numpy()[:n_val], cid["validation"]) and np.array_equal(df["y_true"].to_numpy()[:n_val].astype(np.int32), y["validation"])):
            fail(f"{k}: locked vector is not 1:1 with VALIDATION")
    seeds = [int(s) for s in e67.rj(e03.TABM + "selected_variant.json")["runs"]]
    tabm = {sp: np.column_stack([pd.read_parquet(REPO_ROOT / e03.TABM / f"predictions_{sp}_tabm_mini_ple_seed{s}.parquet")["y_score"].to_numpy()[:len(y[sp])] for s in seeds]).mean(axis=1)
            for sp in ("train_stop", "validation")}
    sc = {"train_stop": {"v5_clean": v5["train_stop"]["y_score"].to_numpy()[:n_stop]},
          "validation": {"v5_clean": v5["validation"]["y_score"].to_numpy()[:n_val], "lgbm_e06": locked["lgbm_e06"]["y_score"].to_numpy()[:n_val],
                         "ens_seq_tabm": locked["ens_seq_tabm"]["y_score"].to_numpy()[:n_val]}}
    for m in CANDIDATES:
        for sp in ("train_stop", "validation"):
            sc[sp][m] = models[m]["scores"][sp]
    metrics = {m: {sp: e05.metrics(y[sp], sc[sp][m]) for sp in ("train_stop", "validation")} for m in ("v5_clean",) + CANDIDATES}
    metrics["lgbm_e06"] = {"validation": e05.metrics(y["validation"], sc["validation"]["lgbm_e06"])}
    metrics["ens_seq_tabm"] = {"validation": e05.metrics(y["validation"], sc["validation"]["ens_seq_tabm"])}
    metrics["tabm_3seed_avg"] = {sp: e05.metrics(y[sp], tabm[sp]) for sp in ("train_stop", "validation")}
    v5_parity = abs(metrics["v5_clean"]["validation"]["roc_auc"] - V5_VAL_AUC) < 5e-7
    if not smoke and not v5_parity:
        fail(f"v5_clean VALIDATION AUC {metrics['v5_clean']['validation']['roc_auc']} != locked {V5_VAL_AUC}")

    # ---- M*_p2 by TRAIN_STOP Log-Loss (tie within 1e-6 -> higher TRAIN_STOP ROC-AUC); ensemble weights fitted on TRAIN_STOP only ----
    ts = {m: metrics[m]["train_stop"] for m in CANDIDATES}
    ll_min = min(v["log_loss"] for v in ts.values())
    m_star = max([m for m in CANDIDATES if ts[m]["log_loss"] - ll_min <= 1e-6 + 1e-9], key=lambda m: ts[m]["roc_auc"])
    ens = MultiFamilyEnsemble("logit_stack").fit({"gbdt": sc["train_stop"][m_star], "tabm": tabm["train_stop"]}, y["train_stop"])
    for sp in ("train_stop", "validation"):
        sc[sp]["ens_p2_tabm"] = ens.predict_proba({"gbdt": sc[sp][m_star], "tabm": tabm[sp]})
    metrics["ens_p2_tabm"] = {sp: e05.metrics(y[sp], sc[sp]["ens_p2_tabm"]) for sp in ("train_stop", "validation")}
    print(f"[3/7] three models trained; M*_p2 (TRAIN_STOP Log-Loss) = {m_star}; ens_p2_tabm betas {ens.params['betas']}", flush=True)

    # ---- 6 paired DeLong tests in ONE Holm-Bonferroni family (m = 6) ----
    yv, sv, dl = y["validation"], sc["validation"], benchmark.delong_paired_test
    pairs = {"pair1_H1_cba2_vs_v5_clean": ("lgbm_p2_cba2", "v5_clean"), "pair2_H2_full_vs_cba2": ("lgbm_p2_full", "lgbm_p2_cba2"),
             "pair3_Hseq_seq_vs_full": ("lgbm_p2_seq", "lgbm_p2_full"), "pair4_mstar_vs_lgbm_e06": (m_star, "lgbm_e06"),
             "pair5_H3a_ens_p2_vs_v5_clean": ("ens_p2_tabm", "v5_clean"), "pair6_H3a_ens_p2_vs_ens_seq_tabm": ("ens_p2_tabm", "ens_seq_tabm")}
    delong = {k: dl(yv, sv[a], sv[b]) | {"model": a, "reference": b} for k, (a, b) in pairs.items()}
    holm = holm_bonferroni_correction({k: v["p_value"] for k, v in delong.items()})

    def supported(k: str) -> bool:
        return bool(delong[k]["auc_diff"] > 0 and holm[k]["p_adj"] < 0.05)
    decisions = {"H1_bureau_a_depth2_lift (pair1)": "SUPPORTED" if supported("pair1_H1_cba2_vs_v5_clean") else "NOT SUPPORTED",
                 "H2_bureau_b_incremental (pair2)": "SUPPORTED" if supported("pair2_H2_full_vs_cba2") else "NOT SUPPORTED",
                 "H_seq_synergy_with_e06_gru (pair3)": "SUPPORTED" if supported("pair3_Hseq_seq_vs_full") else "NOT SUPPORTED",
                 f"best_gbdt_{m_star}_vs_lgbm_e06 (pair4)": "SUPPORTED" if supported("pair4_mstar_vs_lgbm_e06") else "NOT SUPPORTED",
                 "H3a_ensemble_vs_v5_clean (pair5)": "SUPPORTED" if supported("pair5_H3a_ens_p2_vs_v5_clean") else "NOT SUPPORTED",
                 "H3a_record_breakthrough_vs_ens_seq_tabm_0.785230 (pair6)": "SUPPORTED" if supported("pair6_H3a_ens_p2_vs_ens_seq_tabm") else "NOT SUPPORTED"}
    print(f"[4/7] DeLong: {[(k, round(v['p_adj'], 4)) for k, v in holm.items()]}", flush=True)

    # ---- 13-week stability (H3b, reported apart from H3a) and the no-history guardrail ----
    wk_scores = {"v5_clean": sv["v5_clean"], "ens_seq_tabm": sv["ens_seq_tabm"], **{m: sv[m] for m in CANDIDATES}, "ens_p2_tabm": sv["ens_p2_tabm"]}
    wk_refs = {m: ["v5_clean"] for m in CANDIDATES} | {"ens_p2_tabm": ["v5_clean", "ens_seq_tabm"]}
    weekly = e67.stability_analysis(yv, dates["validation"], wk_scores, wk_refs, args.bootstrap_iters)
    stability = {"H3b_primary_ens_p2_tabm": h3b(weekly, "ens_p2_tabm"), "secondary_m_star": h3b(weekly, m_star)}
    sub = subgroup_report(yv, {k: sv[k] for k in ("v5_clean",) + CANDIDATES + ("ens_seq_tabm", "ens_p2_tabm")}, diag_val)
    gate = no_history_gate(sub, m_star)
    decisions["no_history_guardrail_M*_p2 (dAUC >= -0.015)"] = "SATISFIED" if gate["M*_p2"]["passed"] else "NOT SATISFIED"
    decisions["no_history_guardrail_ens_p2_tabm (dAUC >= -0.005)"] = "SATISFIED" if gate["ens_p2_tabm"]["passed"] else "NOT SATISFIED"
    print(f"[5/7] stability: {weekly['n_weeks']} mature weeks, bootstrap {args.bootstrap_iters}; no-history n={sub['NO_HISTORY_TOTAL']['n']}, gate {gate}", flush=True)

    # ---- artifacts ----
    pred_files: dict[str, str] = {}
    for m in CANDIDATES + ("ens_p2_tabm",):
        for sp in ("train_stop", "validation"):
            fn = f"predictions_{sp}_{m}.parquet"
            pd.DataFrame({"case_id": cid[sp], "date_decision": dates[sp], "y_true": y[sp], "y_score": sc[sp][m]}).to_parquet(out_dir / fn, index=False)
            pred_files[fn] = e05.sha256(out_dir / fn)
    selected = {"spec_id": D.SPEC_ID, "mode": "smoke" if smoke else "full", "m_star_p2": m_star, "selection_rule": "lowest TRAIN_STOP Log-Loss among lgbm_p2_cba2/full/seq (tie 1e-6 -> highest TRAIN_STOP ROC-AUC); VALIDATION never used",
                "ens_p2_tabm": ens.to_dict(), "decisions": decisions, "prediction_files": pred_files, "inputs": {k["path"]: k["sha256"] for k in prov["pinned_inputs"] + prov["sequence_pins"]},
                "promotion": "NONE: serving pointer unchanged pending independent acceptance", "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    jdump(selected, out_dir / "selected_p2_model.json")

    runtime, peak_gb = time.monotonic() - t0, ram.peak_gb()
    n_bad = sum(audit[k] for k in ("bureau_a_act_violations", "bureau_a_cls_violations", "bureau_b_violations"))
    totals = {s: len(y[s]) for s in SPLITS}
    ac: dict[str, bool | None] = {
        "AC-P2-01 fail-closed Slot/Month PIT < T0 (independent audit: 0 violations) + provenance locks": bool(n_bad == 0 and audit["bureau_a_act_slots_kept"] > 0 and audit["bureau_b_rows_kept"] > 0),
        "AC-P2-02 1:1 with the 3 scaffolds, no TEST / quarantined case read": bool(all(len(cid[s]) == totals[s] for s in SPLITS) and (smoke or (totals == EXPECTED_ROWS and sum(totals.values()) == 1_297_556))),
        "AC-P2-03 WHERE before GROUP BY, shape 0.0 / content NaN, 0 diagnostic columns in the predictors": bool(shape_ok and nan_ok and all(not c.startswith("diag_") for f in feature_sets.values() for c in f)),
        "AC-P2-04 8 hash passes, runtime (smoke < 60 s | full < 1,500 s), peak RAM < 3.5 GB, extraction peak < 1.8 GB": bool(runtime < (60 if smoke else 1500) and peak_gb < 3.5 and ex["extract_peak_gb"] < 1.8),
        "AC-P2-05 no .pkl, float32 parquet, 1-pass vs 8-pass equivalence (rtol 1e-5, atol 1e-6)": bool(not list(out_dir.glob("*.pkl")) and ex["equivalent_1_vs_8"]),
        "AC-P2-06 unit tests": None,  # evidenced by pytest (tests/unit/test_credit_bureau_depth2.py)
        "AC-P2-07 6 DeLong pairs in 1 Holm family, 13 weeks + 1,000 bootstrap, no-history guardrail reported" + (" (smoke: weeks/bootstrap skipped)" if smoke else ""):
            bool((v5_parity or smoke) and len(holm) == 6 and (smoke or (weekly["n_weeks"] == 13 and args.bootstrap_iters == 1000)) and "NO_HISTORY_TOTAL" in sub),
        "AC-P2-08 fast_check.py": None}  # evidenced by scripts/fast_check.py
    report = {"spec_id": D.SPEC_ID, "mode": selected["mode"], "timestamp_utc": selected["timestamp_utc"],
              "provenance": {k: v for k, v in prov.items() if k != "manifest"} | {"rows": totals},
              "extraction": {"n_partitions": 8, "duckdb": {"memory_limit": "1500MB", "threads": 2, "preserve_insertion_order": False}, "seconds": ex["extract_seconds"],
                             "peak_ram_gb": round(ex["extract_peak_gb"], 3), "pit_audit": audit, "equivalence_1_vs_8_on_probe": ex["equivalent_1_vs_8"], "coverage_states": states,
                             "feature_names": D.FEATURES, "diagnostic_names": D.DIAG},
              "coverage_by_month": coverage_by_month, "feature_sets": feature_sets,
              "models": {m: {k: v for k, v in models[m].items() if k != "scores"} for m in CANDIDATES}, "metrics": metrics, "m_star_p2": m_star, "ens_p2_tabm_params": ens.to_dict(),
              "delong": delong, "holm": holm, "decisions": decisions, "weekly_stability": weekly, "stability_H3b": stability, "no_history": {"subgroups": sub, "gate": gate},
              "artifacts_sha256": pred_files, "resources": {"runtime_seconds": round(runtime, 1), "peak_ram_gb": round(peak_gb, 3), "main_peak_gb": round(ram.main_peak_gb(), 3),
                                                            "peak_ram_scope": "sum of private memory (USS) of main + workers" if e67.psutil else "main process only"}, "acceptance": ac}
    jdump(report, report_dir / "p2_e09_bureau_depth2_audit.json")
    (report_dir / "p2_e09_bureau_depth2_audit.md").write_text(render_markdown(report), encoding="utf-8")
    if not smoke:
        write_manifest(report, out_dir)
    for k, ok in ac.items():
        print(f"  {'PASS' if ok else ('SKIP' if ok is None else 'FAIL')}  {k}")
    print(f"[6/7] decisions: {json.dumps(decisions, ensure_ascii=False)}")
    print(f"[7/7] done in {runtime:.1f}s, peak RAM {peak_gb:.2f} GB (extraction {ex['extract_peak_gb']:.2f} GB) -> {report_dir / 'p2_e09_bureau_depth2_audit.md'}")
    return 0 if all(v is not False for v in ac.values()) else 1


def write_manifest(report: dict[str, Any], out_dir: Path) -> None:
    files = CODE_FILES + ["reports/experiments/p2_e09_bureau_depth2_audit.md", "reports/experiments/p2_e09_bureau_depth2_audit.json"]
    files += sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in out_dir.iterdir() if p.is_file() and p.suffix in (".txt", ".json", ".parquet"))
    inventory = {f: {"sha256": e05.sha256(REPO_ROOT / f), "size_bytes": (REPO_ROOT / f).stat().st_size} for f in files}
    mt = report["metrics"]
    manifest = {"candidate_id": "CR_P2_E09_BUREAU_DEPTH2_CANDIDATE_20261123", "task": "TASK-P2-E09-BUREAU-DEPTH2", "spec_id": D.SPEC_ID, "round": "round1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(), "governance": {"protocol": "docs/REVIEW_RULES.md", "roles": {"coder": "claude-code"}},
                "file_inventory": inventory, "pinned_sequence_inputs": {p["path"]: p["sha256"] for p in report["provenance"]["sequence_pins"]},
                "results_summary": {"runtime_seconds_full": report["resources"]["runtime_seconds"], "peak_ram_gb": report["resources"]["peak_ram_gb"], "m_star_p2": report["m_star_p2"],
                                    "validation_roc_auc": {k: v["validation"]["roc_auc"] for k, v in mt.items()}, "decisions": report["decisions"],
                                    "holm_p_adj": {k: v["p_adj"] for k, v in report["holm"].items()}},
                "acceptance_criteria": {k.split(" ")[0]: ("PASS" if v else ("pytest / script evidence required" if v is None else "FAIL")) for k, v in report["acceptance"].items()},
                "pkl_files": 0, "review_verdict": None}
    jdump(manifest, REPO_ROOT / "docs" / "handoffs" / "cr_p2_e09_bureau_depth2_candidate.json")


def render_markdown(r: dict[str, Any]) -> str:
    f = lambda x: f"{x:.6f}"  # noqa: E731
    mt, wk, ps, ex = r["metrics"], r["weekly_stability"], r["provenance"], r["extraction"]
    L = [f"# P2/E09 — Bureau Depth-2 (28 biến) + thang LightGBM + ens_p2_tabm (`{r['spec_id']}`)", "",
         f"- Chế độ: **{r['mode']}** | `{r['timestamp_utc']}` | Gold `{ps['data_lock_release']}` | Silver `{ps['silver_release']}` | `test_rows = {ps['test_rows']}` (SAFE-01), quét SHA-256 ma trận: {ps['sha256_swept']}",
         f"- Chạy **{r['resources']['runtime_seconds']} s**, peak RAM **{r['resources']['peak_ram_gb']} GB** ({r['resources']['peak_ram_scope']}); pha trích xuất {ex['seconds']} s, peak {ex['peak_ram_gb']} GB", "",
         "## 1. Trích xuất & PIT (AC-P2-01/02/03)", "", f"Hồ sơ: {ps['rows']}. 8 lượt `case_id % 8`, DuckDB 1500MB / 2 luồng. Kiểm toán PIT độc lập (công thức khoảng cách tháng tương đối): `{json.dumps(ex['pit_audit'])}`. "
         f"Tương đương 1 lượt vs 8 lượt trên mẫu: **{ex['equivalence_1_vs_8_on_probe']}**.", "",
         "| Split | Bureau | NO_RAW_SOURCE | PIT_FILTERED_EMPTY | COVERED_PIT |", "| --- | --- | ---: | ---: | ---: |"]
    L += [f"| {s} | {t} | {v['NO_RAW_SOURCE']:,} | {v['PIT_FILTERED_EMPTY']:,} | {v['COVERED_PIT']:,} |" for s, d in ex["coverage_states"].items() for t, v in d.items()]
    L += ["", "### Độ phủ theo tháng (cả 3 split; biến slot `cls_ok` = `cba2_pmts_dpd_303P_*`, slot `act_ok` = `cba2_pmts_dpd_1073P_*`)", "",
          "| Tháng | Hồ sơ | `cls_ok` có giá trị | `act_ok` có giá trị | A COVERED_PIT | B COVERED_PIT |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    L += [f"| {c['month']} | {c['n']:,} | {c['cls_slot_var']:.4f} | {c['act_slot_var']:.4f} | {c['cba2_covered_pit']:.4f} | {c['cbb2_covered_pit']:.4f} |" for c in r["coverage_by_month"]]
    L += ["", "## 2. Mô hình LightGBM (siêu tham số V5 Clean, `n_jobs=2`)", "", "| Mô hình | #biến | #cây (`best_iteration`) | TS AUC | TS LogLoss | VAL AUC | VAL PR-AUC | VAL LogLoss | VAL Brier | VAL ECE |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n, m in mt.items():
        t, v = m.get("train_stop"), m["validation"]
        info = r["models"].get(n, {})
        L.append(f"| {n}{' ✔ (M*_p2)' if n == r['m_star_p2'] else ''} | {info.get('n_features', '—')} | {info.get('best_iteration', '—')} | {f(t['roc_auc']) if t else '—'} | {f(t['log_loss']) if t else '—'} | "
                 f"{f(v['roc_auc'])} | {f(v['pr_auc'])} | {f(v['log_loss'])} | {f(v['brier'])} | {f(v['ece'])} |")
    L += ["", f"M*_p2 = **{r['m_star_p2']}** (TRAIN_STOP Log-Loss thấp nhất). `ens_p2_tabm` = `logit_stack` β≥0 (khớp trên TRAIN_STOP): " + json.dumps(r["ens_p2_tabm_params"]["params"]), "",
          "## 3. DeLong ghép cặp + Holm–Bonferroni (1 họ, m = 6, VALIDATION)", "", "| Cặp | ΔAUC | z | p thô | p hiệu chỉnh | Bác bỏ H0 |", "| --- | ---: | ---: | ---: | ---: | :---: |"]
    L += [f"| {k} | {r['delong'][k]['auc_diff']:+.6f} | {r['delong'][k]['z_score']:+.2f} | {h['p_raw']:.3g} | {h['p_adj']:.3g} | {'có' if h['reject'] else 'không'} |" for k, h in r["holm"].items()]
    L += ["", "**Kết luận theo luật quyết định khóa trước:**", ""] + [f"- {k}: **{v}**" for k, v in r["decisions"].items()]
    L += ["", "## 4. Ổn định theo tuần — H3b (tách biệt với H3a)", "", f"{wk['n_weeks']} tuần trưởng thành. Composite = `mean(gini) + 88*min(0, slope) - 0.5*std(resid)`.", ""]
    if wk["n_weeks"]:
        L += ["| Mô hình | Mean Gini | Slope | Composite Stability |", "| --- | ---: | ---: | ---: |"]
        L += [f"| {n} | {m['mean_gini']:.4f} | {m['slope']:+.6f} | {m['stability']:.4f} |" for n, m in wk["block"]["models"].items()]
        L += ["", "| Mô hình | so với | Thắng (tuần) | Sign p | ΔStability bootstrap mean [95% CI] |", "| --- | --- | ---: | ---: | --- |"]
        for model, rs in wk["sign"].items():
            for ref, sg in rs.items():
                b = wk["bootstrap"].get(model, {}).get(ref)
                L.append(f"| {model} | {ref} | {sg['wins']}/{sg['n_weeks']} | {sg['p_value']:.3g} | " + (f"{b['mean_diff']:+.4f} [{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}]" if b else "—") + " |")
        L += ["", "```json", json.dumps(r["stability_H3b"], indent=2, ensure_ascii=False), "```"]
    else:
        L.append("(Không có tuần trưởng thành trong lát cắt smoke.)")
    L += ["", "## 5. Nhóm không lịch sử (`NO_HISTORY_TOTAL := cba2_state < 2 AND cbb2_state < 2`)", "", "| Nhóm | n | n_pos | Mô hình | ROC-AUC | PR-AUC |", "| --- | ---: | ---: | --- | ---: | ---: |"]
    for g, info in r["no_history"]["subgroups"].items():
        for mdl, v in info["models"].items():
            L.append(f"| {g} | {info['n']:,} | {info['n_pos']:,} | {mdl} | {v['roc_auc']:.6f} | {v['pr_auc']:.6f} |")
        if not info["models"]:
            L.append(f"| {g} | {info['n']:,} | {info['n_pos']:,} | (không đánh giá được) | — | — |")
    L += ["", "| Cổng | Mô hình | ΔAUC vs v5_clean | Ngưỡng | Kết quả |", "| --- | --- | ---: | ---: | :---: |"]
    L += [f"| {k} | {g['model']} | {('%+.6f' % g['delta_auc']) if g['delta_auc'] is not None else 'n/a'} | {g['threshold']} | {'PASS' if g['passed'] else 'FAIL'} |" for k, g in r["no_history"]["gate"].items()]
    L += ["", "## 6. Tiêu chí nghiệm thu", "", "| Tiêu chí | Kết quả |", "| --- | :---: |"]
    L += [f"| {k} | {'PASS' if v else ('pytest / script' if v is None else 'FAIL')} |" for k, v in r["acceptance"].items()]
    L += ["", "## 7. Khai báo hậu kiểm", "", "`TEST` và bản ghi cách ly nội bộ không được đọc (SAFE-01): chỉ 3 scaffold đã khóa. `TRAIN_STOP` dùng cho early-stopping, chọn M*_p2 và fit `ens_p2_tabm`; `VALIDATION` chỉ để kiểm toán. "
          "Chưa có bằng chứng PIT production (chỉ structural PIT). Không đề xuất thay V5 Clean trên API serving; quyết định thuộc hội đồng sau nghiệm thu độc lập.", "", "## 8. Artifacts (SHA-256 predictions)", ""]
    L += [f"- `{k}`: `{v}`" for k, v in r["artifacts_sha256"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
