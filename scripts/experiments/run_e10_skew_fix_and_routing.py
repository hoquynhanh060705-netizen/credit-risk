"""E10 (SPEC-E10-SKEW-FIX-AND-ROUTING-V1): embedding-skew fix (lgbm_e10_no_emb, 180 features), static + gated logit stack, Maker-Checker routing audit.

    .venv\\Scripts\\python.exe scripts/experiments/run_e10_skew_fix_and_routing.py --smoke-test   # 8,000 rows/split, 20 trees, no bootstrap, < 30 s
    .venv\\Scripts\\python.exe scripts/experiments/run_e10_skew_fix_and_routing.py                # full, < 600 s

Reads only SHA-256-pinned inputs (32 inherited + 13 E08, fail-closed) and never writes into the E08 folders. Fitting / selection use TRAIN_FIT and
TRAIN_STOP only. Every VALIDATION number is POST-PROBE / EXPLORATORY (plan section 0). TEST and the quarantined holdout are never read. No .pkl.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

import run_e08_hetero_gnn as e08  # noqa: E402  (verify_e08_locks = the 32 inherited pins, subgroup_report, jdump)
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models import e10_skew_fix_and_routing as E  # noqa: E402
from credit_risk.models.calibration import compute_log_loss  # noqa: E402
from credit_risk.models.ensemble import MultiFamilyEnsemble, holm_bonferroni_correction  # noqa: E402

e67, e03, e05, G = e08.e67, e08.e03, e08.e05, e08.G
SPLITS, SMOKE_ROWS, GB = e67.SPLITS, e67.SMOKE_ROWS, e67.GB
OUT, SMOKE_OUT, HG = "models/challenger_v5/e10_routing", ".tmp/e10_smoke", "models/challenger_v5/hetero_gnn/"
PLAN, PLAN_SHA256 = "docs/plans/plan_e10_skew_fix_and_routing.md", "13bd853f4c7d84304e29fdb5e9ad45be614e6189bb62083d507e9e81c8db5f48"
E08_LOCK = "docs/handoffs/cr_e08_hetero_gnn_candidate.json"
E08_NEW_PINS = {
    HG + "features_train_fit_e08_hetero_gnn.parquet": "4de29ff1fa4c03e8684ea7a0225faa4d98358c990015590ad5a90bc0fd693866",
    HG + "features_train_stop_e08_hetero_gnn.parquet": "6ae5635fb983d52e8d9c1778d93ae0719d85bbd741af9a46e97c9d3d84e0b069",
    HG + "features_validation_e08_hetero_gnn.parquet": "69cd9d3424b516699b9e47c9f80633811a11345f640d81c55d7a222037a6d99c",
    HG + "features_train_fit_e08_static.parquet": "6cae5e4f2500a5bc39c6e561a5604e43ef4c2d8e829470a531d0d12fd766134e",
    HG + "features_train_stop_e08_static.parquet": "515e1598ac991b9e2b5c552036a32c76a3554bdbd3e5911f38d31b9f6c7c1a61",
    HG + "features_validation_e08_static.parquet": "719b0cd8cbe846c6910daea64a062bccd10621f00082b9be3fc0a80e0d9d0f94",
    HG + "diagnostics_train_fit_e08_hetero_gnn.parquet": "046aa152d39ece96b65d6218760f47101352511f6e778147b801ba632cd82466",
    HG + "diagnostics_train_stop_e08_hetero_gnn.parquet": "0f36a97726ff8285028520ecc054279f06828bce1734282917f09e468d5d6d08",
    HG + "diagnostics_validation_e08_hetero_gnn.parquet": "bb829ae449478595af036bd770edd07b80497f70708eb0b78067c27f2f279fd0",
    HG + "predictions_train_stop_lgbm_p2_e08_full.parquet": "909f1c85d4ba29f5c36bb8416149e8c7016f7bbf02d28958900391870fe5e9cd",
    HG + "predictions_validation_lgbm_p2_e08_full.parquet": "a2ce48c414097b0571416503868c9ea5210f280faca6cc9fd26fe214e8593c24",
    HG + "predictions_train_stop_ens_p2_gnn_tabm.parquet": "d4b873f434b085860c8b47b3f18f2770c153d60d76ee63fce6e15f75ae2f0a8a",
    HG + "predictions_validation_ens_p2_gnn_tabm.parquet": "778111824996952300dc5a182ee676731cada2e92d3a0e993ef83e5f666cdbe7",
}
EXPECTED_ROWS = e08.EXPECTED_ROWS
PARITY = {"lgbm_p2_e08_full": 0.821916, "ens_p2_gnn_tabm": 0.822669}
N_FEATURES = 180
TAX5 = ["has_tax_records", "tax_record_count", "tax_employer_pmt_mean", "tax_employer_pmt_max", "tax_employer_distinct_count"]
EXCLUDED_TOKENS = ("applprev_2", "ap2_", "tax_registry_a", "taxh_", "ta_amt", "ta_rows")
NH_GATE = {"lgbm_e10_no_emb": ("lgbm_p2_e08_full", -0.015), "ens_e10_gated_lr": ("ens_p2_gnn_tabm", -0.005)}
CAPACITIES = (0.10, 0.20)
N_RANDOM = 20
CODE_FILES = ["src/credit_risk/models/e10_skew_fix_and_routing.py", "tests/unit/test_e10_skew_fix_and_routing.py",
              "scripts/experiments/run_e10_skew_fix_and_routing.py", PLAN]
E10_MODELS = ("lgbm_e10_no_emb", "ens_e10_static", "ens_e10_gated_lr")


def fail(msg: str) -> None:
    raise SystemExit(f"E10 FAIL-CLOSED: {msg}")


def finite(o: Any) -> Any:
    """Strict JSON: NaN / +-inf become null."""
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    if isinstance(o, (float, np.floating)) and not math.isfinite(float(o)):
        return None
    return o


def dump(obj: Any, path: Path) -> None:
    e08.jdump(finite(obj), path)


# ---------------------------------------------------------------------------------------------------------------------
# AC-E10-01: 45 pins + plan
# ---------------------------------------------------------------------------------------------------------------------
def verify_locks(args: argparse.Namespace) -> dict[str, Any]:
    prov = e08.verify_e08_locks(args)  # SAFE-01, DATA_LOCK, matrix sweep (full), 32 inherited pins, E08 plan SHA
    try:
        new = E.verify_pins(REPO_ROOT, E08_NEW_PINS)
    except RuntimeError as exc:
        fail(str(exc))
    inventory = e67.rj(E08_LOCK)["file_inventory"]
    for p in new:
        if inventory.get(p["path"], {}).get("sha256") != p["sha256"]:
            fail(f"{p['path']}: pin differs from the E08 candidate manifest")
    pins = prov["pinned_all"] + [p | {"group": "E08_LOCK"} for p in new]
    if len(pins) != 45 or len({p["path"] for p in pins}) != 45:
        fail(f"expected 45 distinct pinned inputs, got {len(pins)}")
    plan_sha = E.sha256_file(REPO_ROOT / PLAN)
    if plan_sha != PLAN_SHA256:
        fail(f"{PLAN} SHA-256 {plan_sha} differs from the reviewed spec {PLAN_SHA256}")
    prov["pinned_all"], prov["e10_plan_sha256"] = pins, plan_sha
    return prov


def read_locked(rel: str, split: str, cid: np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(REPO_ROOT / rel, columns=columns).iloc[:len(cid)].reset_index(drop=True)
    if not np.array_equal(df["case_id"].to_numpy(), cid):
        fail(f"{rel}: case_id is not 1:1 with the {split} scaffold")
    return df


# ---------------------------------------------------------------------------------------------------------------------
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--matrix-dir", type=Path, default=REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1")
    p.add_argument("--bootstrap-iters", type=int, default=None, help="default 1000 (0 with --smoke-test)")
    p.add_argument("--lgbm-jobs", type=int, default=8)
    args = p.parse_args()
    if args.bootstrap_iters is None:
        args.bootstrap_iters = 0 if args.smoke_test else 1000
    t0 = time.monotonic()
    out_dir = REPO_ROOT / (SMOKE_OUT if args.smoke_test else OUT)
    report_dir = out_dir if args.smoke_test else REPO_ROOT / "reports" / "experiments"
    for d in (out_dir, report_dir):
        d.mkdir(parents=True, exist_ok=True)
    with e67.RamMonitor() as ram:
        return run(args, args.smoke_test, t0, out_dir, report_dir, ram)


def run(args: argparse.Namespace, smoke: bool, t0: float, out_dir: Path, report_dir: Path, ram: Any) -> int:
    prov = verify_locks(args)
    mdir = args.matrix_dir
    ys = {s: e67.read_split(mdir / f"y_{s}_v2.parquet", smoke) for s in SPLITS}
    y = {s: d["target"].to_numpy().astype(np.int32) for s, d in ys.items()}
    cid = {s: d["case_id"].to_numpy() for s, d in ys.items()}
    dates = {s: d["date_decision"].astype(str).to_numpy() for s, d in ys.items()}
    sizes = {s: len(cid[s]) for s in SPLITS}
    if not smoke and sizes != EXPECTED_ROWS:
        fail(f"scaffold sizes {sizes} differ from {EXPECTED_ROWS}")
    if len(set(np.concatenate(list(cid.values())))) != sum(sizes.values()):
        fail("a case_id appears in more than one scaffold split")
    print(f"[1/6] locks verified ({len(prov['pinned_all'])}/45 pins, plan SHA ok, mode={'smoke' if smoke else 'full'}, rows {list(sizes.values())})", flush=True)

    # --- H1 label-free skew audit on the 11 fold-averaged columns ---
    hg = {s: read_locked(HG + f"features_{s}_e08_hetero_gnn.parquet", s, cid[s], ["case_id"] + E.AVERAGED_SUP_COLS) for s in SPLITS}
    audit = E.skew_audit(hg["train_fit"], hg["train_stop"], hg["validation"], E.AVERAGED_SUP_COLS)
    skewed = E.select_skewed(audit)
    if skewed != E.SKEWED_E08_COLS:
        fail(f"label-free skew audit selected {skewed}, plan fixes {E.SKEWED_E08_COLS}")
    diag = {s: read_locked(HG + f"diagnostics_{s}_e08_hetero_gnn.parquet", s, cid[s]) for s in SPLITS}
    k_prev = {s: diag[s]["e08_k_prev"].to_numpy() for s in SPLITS}
    k_cba = {s: diag[s]["e08_k_cba"].to_numpy() for s in SPLITS}
    regime = {s: E.regime_of(k_prev[s], k_cba[s]) for s in SPLITS}

    # --- H1 lgbm_e10_no_emb: 134 W4 + 28 P2 + 4 E06 + 8 E08 static + 6 clean E08 sup = 180, V5 recipe through e67.lgbm_fit ---
    extra = {}
    for s in SPLITS:
        parts = [read_locked(e08.P2D + f"features_{s}_p2_depth2.parquet", s, cid[s]),
                 read_locked(e08.SEQ + f"features_{s}_e06_e07.parquet", s, cid[s], ["case_id"] + e08.E06_SEQ_COLS),
                 read_locked(HG + f"features_{s}_e08_static.parquet", s, cid[s], ["case_id"] + G.E08_STATIC_COLS),
                 hg[s][["case_id"] + E.CLEAN_SUP_COLS]]
        extra[s] = pd.concat([parts[0]] + [d.drop(columns="case_id") for d in parts[1:]], axis=1)
    extra_cols = [c for c in extra["train_fit"].columns if c != "case_id"]
    if set(extra_cols) & set(E.SKEWED_E08_COLS) or any(t in c for c in extra_cols for t in EXCLUDED_TOKENS):
        fail("excluded columns (skewed embeddings / applprev_2 / tax_registry_a) leaked into the E10 feature space")
    vocab = json.loads((mdir / prov["vocabulary_file"]).read_text(encoding="utf-8"))
    x = {s: e67.load_x(s, args, vocab, cid[s]) for s in SPLITS}
    if not set(TAX5) <= set(x["train_fit"].columns):
        fail("the 5 R-P0-01 tax columns must stay in the feature space (B6 is excluded by the plan)")
    feature_names = list(x["train_fit"].columns) + extra_cols
    if len(feature_names) != N_FEATURES:
        fail(f"lgbm_e10_no_emb would have {len(feature_names)} features, plan fixes {N_FEATURES}")
    fit = e67.lgbm_fit("lgbm_e10_no_emb", x, extra, y, args.lgbm_jobs, smoke, out_dir)
    del x, extra
    gc.collect()
    if fit["n_features"] != N_FEATURES:
        fail(f"lgbm_e10_no_emb trained on {fit['n_features']} features")
    print(f"[2/6] lgbm_e10_no_emb: {fit['n_features']} features, {fit['best_iteration']} trees, {fit['seconds']} s", flush=True)

    # --- locked references + the two stacks (TRAIN_STOP only) ---
    sc: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in ("train_stop", "validation")}
    for sp in sc:
        for m in ("lgbm_p2_e08_full", "ens_p2_gnn_tabm"):
            d = read_locked(HG + f"predictions_{sp}_{m}.parquet", sp, cid[sp])
            if not np.array_equal(d["y_true"].to_numpy().astype(np.int32), y[sp]):
                fail(f"{m}/{sp}: y_true differs from the scaffold")
            sc[sp][m] = d["y_score"].to_numpy(np.float64)
        sc[sp]["lgbm_e10_no_emb"] = np.asarray(fit["scores"][sp], np.float64)
    seeds = [int(s) for s in e67.rj(e03.TABM + "selected_variant.json")["runs"]]
    tabm_runs = {sp: np.column_stack([read_locked(e03.TABM + f"predictions_{sp}_tabm_mini_ple_seed{s}.parquet", sp, cid[sp])["y_score"].to_numpy(np.float64) for s in seeds])
                 for sp in sc}
    tabm = {sp: r.mean(axis=1) for sp, r in tabm_runs.items()}
    tabm_std = {sp: E.safe_logit(r).std(axis=1) for sp, r in tabm_runs.items()}
    gnn = {sp: expit(hg[sp]["e08_gnn_oof_logit"].to_numpy(np.float64)) for sp in sc}
    static = MultiFamilyEnsemble("logit_stack").fit({"gbdt": sc["train_stop"]["lgbm_e10_no_emb"], "tabm": tabm["train_stop"], "gnn": gnn["train_stop"]}, y["train_stop"])
    design = {sp: E.gated_design(sc[sp]["lgbm_e10_no_emb"], tabm[sp], gnn[sp], regime[sp]) for sp in sc}
    gated = E.GatedLRStacker().fit(design["train_stop"], y["train_stop"])
    for sp in sc:
        sc[sp]["ens_e10_static"] = static.predict_proba({"gbdt": sc[sp]["lgbm_e10_no_emb"], "tabm": tabm[sp], "gnn": gnn[sp]})
        sc[sp]["ens_e10_gated_lr"] = gated.predict_proba(design[sp])
    models = ("lgbm_p2_e08_full", "ens_p2_gnn_tabm") + E10_MODELS
    metrics = {m: {sp: e05.metrics(y[sp], sc[sp][m]) for sp in sc} for m in models}
    ts_ll = {m: float(compute_log_loss(y["train_stop"], sc["train_stop"][m])) for m in models}
    parity = {m: abs(metrics[m]["validation"]["roc_auc"] - v) < 5e-7 for m, v in PARITY.items()}
    if not smoke and not all(parity.values()):
        fail(f"locked E08 vectors do not reproduce {PARITY}: {metrics['lgbm_p2_e08_full']['validation']['roc_auc']}, {metrics['ens_p2_gnn_tabm']['validation']['roc_auc']}")
    h1_selected = ts_ll["lgbm_e10_no_emb"] < ts_ll["lgbm_p2_e08_full"]
    print(f"[3/6] TRAIN_STOP LogLoss e10 {ts_ll['lgbm_e10_no_emb']:.6f} vs M*_e08 {ts_ll['lgbm_p2_e08_full']:.6f} -> H1 {'selected' if h1_selected else 'NOT selected'}; "
          f"VAL AUC {', '.join(f'{m} {metrics[m]['validation']['roc_auc']}' for m in E10_MODELS)}", flush=True)

    # --- 4 DeLong pairs, one Holm family; no-history / no-graph gates ---
    yv, sv = y["validation"], sc["validation"]
    pairs = {"pair1_H1_gbdt": ("lgbm_e10_no_emb", "lgbm_p2_e08_full"), "pair2_H1_ens": ("ens_e10_static", "ens_p2_gnn_tabm"),
             "pair3_H2_gated": ("ens_e10_gated_lr", "ens_e10_static"), "pair4_Total_E10": ("ens_e10_gated_lr", "ens_p2_gnn_tabm")}
    delong = {k: benchmark.delong_paired_test(yv, sv[a], sv[b]) | {"model": a, "reference": b} for k, (a, b) in pairs.items()}
    holm = holm_bonferroni_correction({k: v["p_value"] for k, v in delong.items()})
    d2v = read_locked(e08.P2D + "diagnostics_validation_p2_depth2.parquet", "validation", cid["validation"])
    no_hist = ((d2v["diag_cba2_coverage_state"] < 2) & (d2v["diag_cbb2_coverage_state"] < 2)).to_numpy()
    no_graph = (k_prev["validation"] == 0) & (k_cba["validation"] == 0)
    groups = {"NO_HISTORY_TOTAL": no_hist, "NO_GRAPH_NEIGHBORS": no_graph}
    sub = e08.subgroup_report(yv, {m: sv[m] for m in models}, groups)
    gates = {}
    for g, info in sub.items():
        for m, (ref, tol) in NH_GATE.items():
            d = info["models"][m]["roc_auc"] - info["models"][ref]["roc_auc"] if info["evaluable"] else None
            gates[f"{g}/{m}"] = {"model": m, "reference": ref, "delta_auc": d, "threshold": tol, "passed": bool(d is not None and d >= tol)}
    print(f"[4/6] DeLong p_adj {[(k.split('_')[0], round(v['p_adj'], 6)) for k, v in holm.items()]}", flush=True)

    # --- H3b composite stability (reporting only) + H4 slope sensitivity ---
    refs = {"lgbm_e10_no_emb": ["lgbm_p2_e08_full"], "ens_e10_static": ["ens_p2_gnn_tabm"], "ens_e10_gated_lr": ["ens_p2_gnn_tabm", "ens_e10_static"]}
    weekly = e67.stability_analysis(yv, dates["validation"], {m: sv[m] for m in models}, refs, args.bootstrap_iters)
    ws = e67.weekly_setup(dates["validation"], yv)
    mk, wk = ws["mature"], ws["week"]
    h4 = {m: E.slope_sensitivity(benchmark._weekly_gini(yv[mk], sv[m][mk], wk[mk], ws["weeks"]) if ws["weeks"] else []) for m in models}

    # --- H3a / H3b' / H3c on mature VALIDATION ---
    mm = E.mature_mask(dates["validation"], 1 if smoke else E.MATURE_MONTH_MIN_ROWS)
    if not mm.any():
        fail("mature VALIDATION mask is empty")
    h3a = {}
    half_widths = {}
    yts = y["train_stop"]
    for src, gb in (("ens_e10_gated_lr", "lgbm_e10_no_emb"), ("ens_p2_gnn_tabm", "lgbm_p2_e08_full")):
        p_ts, p_va = sc["train_stop"][src], sv[src]
        tau = float(np.quantile(p_ts, 0.90))
        dis = np.abs(E.safe_logit(sv[gb]) - E.safe_logit(tabm["validation"]))
        signals = {"grey_zone_pd": -np.abs(p_va - tau),
                   "mondrian_conformal_min_p": E.mondrian_min_p(p_ts, yts, regime["train_stop"], p_va, regime["validation"]),
                   "ensemble_disagreement": dis, "tabm_3seed_std": tabm_std["validation"]}
        ym, pm = yv[mm], p_va[mm]
        wrong = ((pm >= tau) != (ym == 1)).astype(int)
        rows, counts = [], {}
        for cap in CAPACITIES:
            for name, sig in signals.items():
                routed = E.route_top(sig[mm], cap)
                counts[(cap, name)] = int(routed.sum())
                rows.append({"router": name, "capacity": cap, **E.router_metrics(ym, pm, routed, tau), "auc_signal_to_wrong": E._auc(wrong, sig[mm])})
            rnd = [E.router_metrics(ym, pm, E.route_top(np.random.default_rng(seed).random(len(ym)), cap), tau) for seed in range(N_RANDOM)]
            counts[(cap, "random_routing")] = rnd[0]["routed"]
            agg = {k: (float(np.mean([r[k] for r in rnd if r[k] is not None])) if isinstance(rnd[0][k], float) else rnd[0][k]) for k in rnd[0]}
            rows.append({"router": "random_routing", "capacity": cap, **agg, "auc_signal_to_wrong": 0.5, "n_seeds": N_RANDOM})
            if src == "ens_e10_gated_lr":
                half_widths[f"capacity_{int(cap * 100)}pct"] = float(np.abs(pm - tau)[E.route_top(signals["grey_zone_pd"][mm], cap)].max())
        equal = all(len({counts[(c, r)] for r in list(signals) + ["random_routing"]}) == 1 for c in CAPACITIES)
        base = E.router_metrics(ym, pm, np.zeros(len(ym), bool), tau)
        h3a[src] = {"tau_reject": tau, "n_mature": int(mm.sum()), "no_routing": base, "rows": rows, "equal_capacity": equal}
    src = "ens_e10_gated_lr"
    p_ts, p_va = sc["train_stop"][src], sv[src]
    ym, pm, month = yv[mm], p_va[mm], pd.to_datetime(pd.Series(dates["validation"][mm])).dt.strftime("%Y-%m").to_numpy()
    cut = E.sla_threshold(p_ts, yts)
    h3b_prime = {"score_source": src, "target_bad_rate": E.SLA_BAD_RATE, "prior_train_stop": float(yts.mean()), "prior_validation_mature": float(ym.mean()),
                 "train_stop_global": E.sla_audit(yts, p_ts, cut), "global": E.sla_audit(ym, pm, cut),
                 "by_month": {m: E.sla_audit(ym[month == m], pm[month == m], cut) for m in sorted(set(month))}, "by_regime": {}}
    for r in E.REGIMES:
        ct, cv = regime["train_stop"] == r, regime["validation"][mm] == r
        if ct.any() and cv.any():
            cut_r = E.sla_threshold(p_ts[ct], yts[ct])
            h3b_prime["by_regime"][r] = E.sla_audit(ym[cv], pm[cv], cut_r) | {"n_regime": int(cv.sum())}
    dis_m = np.abs(E.safe_logit(sv["lgbm_e10_no_emb"]) - E.safe_logit(tabm["validation"]))[mm]
    h3c = E.epistemic_tests(ym, pm, dis_m, {g: m[mm] for g, m in groups.items()})
    print(f"[5/6] routing on {int(mm.sum())} mature VALIDATION rows; equal capacity {[v['equal_capacity'] for v in h3a.values()]}; "
          f"SLA global bad {h3b_prime['global']['bad_rate']} CI low {h3b_prime['global']['ci95_low']}; H3c deviance {h3c['lr_deviance']:.1f}", flush=True)

    # --- artifacts ---
    pred_files = {}
    for m in E10_MODELS:
        for sp in sc:
            fn = f"predictions_{sp}_{m}.parquet"
            pd.DataFrame({"case_id": cid[sp], "date_decision": dates[sp], "y_true": y[sp], "y_score": sc[sp][m]}).to_parquet(out_dir / fn, index=False)
            pred_files[fn] = E.sha256_file(out_dir / fn)
    dump({"spec_id": E.SPEC_ID, "label": "POST-PROBE / EXPLORATORY", "fitted_on": "TRAIN_STOP", **gated.params}, out_dir / "gated_lr_e10.json")
    grey = [r for r in h3a["ens_e10_gated_lr"]["rows"] if r["router"] in ("grey_zone_pd", "random_routing")]
    policy = E.build_routing_policy(src, h3a[src]["tau_reject"], half_widths, {"mature_validation_rows": h3a[src]["n_mature"], "rows": grey})
    dump(policy, out_dir / "routing_policy_e10.json")
    consumers = E.find_policy_consumers(REPO_ROOT / "src" / "credit_risk" / "api")
    decisions = {
        "H1_skew_fix (TRAIN_STOP LogLoss)": "SELECTED" if h1_selected else "NOT SELECTED",
        **{f"{k} (POST-PROBE)": ("SUPPORTED" if delong[k]["auc_diff"] > 0 and holm[k]["p_adj"] < 0.05 else "NOT SUPPORTED") for k in pairs},
        **{f"guardrail {k}": ("SATISFIED" if g["passed"] else "NOT SATISFIED") for k, g in gates.items()},
    }
    selected = {"spec_id": E.SPEC_ID, "mode": "smoke" if smoke else "full", "label": "POST-PROBE / EXPLORATORY",
                "h1_selection_rule": "lgbm_e10_no_emb replaces M*_e08 iff its unrounded TRAIN_STOP Log-Loss is lower; VALIDATION never used",
                "train_stop_log_loss": ts_ll, "h1_selected": h1_selected, "dropped_columns": E.SKEWED_E08_COLS, "n_features": fit["n_features"],
                "ens_e10_static": static.to_dict(), "ens_e10_gated_lr": "gated_lr_e10.json", "decisions": decisions, "prediction_files": pred_files,
                "inputs": {q["path"]: q["sha256"] for q in prov["pinned_all"]}, "promotion": "NONE: serving pointer unchanged (V5 Clean)",
                "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    dump(selected, out_dir / "selected_e10_model.json")

    fc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "fast_check.py"), "--json"], cwd=REPO_ROOT, capture_output=True, text=True)
    runtime = round(time.monotonic() - t0, 1)
    peak = round(ram.peak_gb(), 3)
    pkl = len(list(out_dir.rglob("*.pkl")))
    mature_dates_ok = bool(pd.to_datetime(pd.Series(dates["validation"][mm])).max() < pd.Timestamp(E.MATURE_BEFORE))
    acceptance = {
        "AC-E10-01 45/45 SHA-256 pins fail-closed, test_rows = 0, 828,906 / 241,856 / 226,794 rows, no applprev_2 / tax_a / B6":
            bool(len(prov["pinned_all"]) == 45 and prov["test_rows"] == 0 and (smoke or sizes == EXPECTED_ROWS)),
        "AC-E10-02 PSI/std audit of 11 columns selects exactly the 5 skewed ones, 180 features via e67.lgbm_fit, parity M*_e08 0.821916 / ens 0.822669 < 5e-7":
            bool(skewed == E.SKEWED_E08_COLS and fit["n_features"] == N_FEATURES and (smoke or all(parity.values()))),
        "AC-E10-03 gated LR 20 params + static stack fitted on TRAIN_STOP, 4 DeLong pairs in one Holm family, 4 no-history / no-graph gates reported":
            bool(gated.params["n_params"] == 20 and len(holm) == 4 and len(gates) == 4),
        "AC-E10-04 mature mask, 4 routers at equal 10% / 20% capacity, Clopper-Pearson SLA (violation iff ci_low > 2%), LR deviance + OOD AUROC":
            bool(mature_dates_ok and all(v["equal_capacity"] for v in h3a.values()) and "ci95_low" in h3b_prime["global"] and "lr_deviance" in h3c and len(h3c["ood"]) == 2),
        "AC-E10-05 composite stability + 1,000 bootstrap + Theil-Sen + LOWO, peak USS < 3.5 GB, runtime (smoke < 30 s | full < 600 s), 0 .pkl":
            bool((smoke or (weekly["n_weeks"] == 13 and args.bootstrap_iters == 1000 and all("theil_sen_slope" in v for v in h4.values())))
                 and peak < 3.5 and runtime < (30 if smoke else 600) and pkl == 0),
        "AC-E10-06 routing_policy_e10.json SIMULATION_ONLY / serving_api_bound false, 0 API consumers (G12), fast_check exit 0 (fast_verify: external)":
            bool(policy["status"] == "SIMULATION_ONLY" and policy["serving_api_bound"] is False and not consumers and fc.returncode == 0),
        "AC-E10-07 7/7 unit tests + candidate manifest": None,
    }
    report = {"spec_id": E.SPEC_ID, "plan_sha256": prov["e10_plan_sha256"], "mode": "smoke" if smoke else "full", "label": "POST-PROBE / EXPLORATORY",
              "timestamp_utc": selected["timestamp_utc"], "sizes": sizes, "test_rows": prov["test_rows"], "pinned_inputs": len(prov["pinned_all"]),
              "skew_audit": audit, "skewed_selected": skewed, "lgbm": {k: v for k, v in fit.items() if k != "scores"}, "train_stop_log_loss": ts_ll,
              "h1_selected": h1_selected, "metrics": metrics, "ens_e10_static": static.to_dict()["params"], "gated_lr": gated.params,
              "delong": delong, "holm": holm, "subgroups": sub, "gates": gates, "decisions": decisions,
              "weekly": weekly, "h4_slope_sensitivity": h4, "h3a": h3a, "h3b_prime": h3b_prime, "h3c": h3c, "routing_policy": policy,
              "g12_api_consumers": consumers, "fast_check_exit": fc.returncode,
              "resources": {"runtime_seconds": runtime, "peak_uss_gb": peak, "main_peak_gb": round(ram.main_peak_gb(), 3), "pkl_files": pkl},
              "acceptance": acceptance, "prediction_files": pred_files}
    name = "e10_skew_fix_and_routing_audit"
    dump(report, report_dir / f"{name}.json")
    (report_dir / f"{name}.md").write_text(render_markdown(report), encoding="utf-8")
    if not smoke:
        write_manifest(report, prov, out_dir)
    print(f"[6/6] done in {runtime} s, peak {peak} GB; AC {[('PASS' if v else ('EXTERNAL' if v is None else 'FAIL')) for v in acceptance.values()]}", flush=True)
    return 0 if all(v is not False for v in acceptance.values()) else 1


# ---------------------------------------------------------------------------------------------------------------------
def write_manifest(report: dict[str, Any], prov: dict[str, Any], out_dir: Path) -> None:
    files = CODE_FILES + ["reports/experiments/e10_skew_fix_and_routing_audit.md", "reports/experiments/e10_skew_fix_and_routing_audit.json"]
    files += sorted(p.relative_to(REPO_ROOT).as_posix() for p in out_dir.iterdir() if p.is_file() and p.suffix in (".txt", ".json", ".parquet"))
    inventory = {f: {"sha256": E.sha256_file(REPO_ROOT / f), "size_bytes": (REPO_ROOT / f).stat().st_size} for f in files}
    mt = report["metrics"]
    manifest = {
        "candidate_id": "CR_E10_SKEW_FIX_ROUTING_CANDIDATE_" + datetime.now(timezone.utc).strftime("%Y%m%d"), "task": "TASK-EXP-E10-SKEW-FIX-AND-ROUTING",
        "spec_id": E.SPEC_ID, "spec_sha256": prov["e10_plan_sha256"], "round": "round1", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": "POST-PROBE / EXPLORATORY",
        "governance": {"protocol": "docs/REVIEW_RULES.md",
                       "roles": {"coder": "claude-code", "reviewer": "codex", "orchestrator": "credit-risk-orchestrator"},
                       "actor_records": {"coder": {"actor_id": "claude-code", "role": "Coder (Data & ML Specialist)", "authored_files": CODE_FILES[:3],
                                                   "responsibilities": f"E10 module, 7 unit tests, runner; full run {report['resources']['runtime_seconds']} s, peak {report['resources']['peak_uss_gb']} GB"},
                                         "reviewer": {"actor_id": "codex", "independence_attestation": "PENDING: no independent review has been performed on this candidate.",
                                                      "prohibited_actions_verified": "PENDING"}},
                       "contribution_history": [
                           {"stage": "read_only_probe", "actor": "claude-code", "action": "Probes A-D on VALIDATION (source of the POST-PROBE label)", "verdict": "E10 proposed"},
                           {"stage": "spec_review_r1_r2", "actor": "claude (spec reviewer, manual handoff)", "action": "Round 1: R1/R2 BLOCKER, R3-R6 MAJOR; Round 2 delta",
                            "verdict": "LGTM - no blockers"},
                           {"stage": "implementation", "actor": "claude-code", "action": "Implementation, 7 unit tests, smoke + full run", "verdict": "CANDIDATE_READY (see acceptance_criteria)"},
                           {"stage": "audit_round1", "actor": "codex", "action": "Independent verification (not yet performed)", "verdict": "PENDING"}]},
        "file_inventory": inventory, "pinned_inputs": {q["path"]: {"sha256": q["sha256"], "group": q.get("group")} for q in prov["pinned_all"]},
        "results_summary": {"runtime_seconds_full": report["resources"]["runtime_seconds"], "peak_uss_gb": report["resources"]["peak_uss_gb"],
                            "h1_selected": report["h1_selected"], "train_stop_log_loss": report["train_stop_log_loss"],
                            "validation_roc_auc": {k: v["validation"]["roc_auc"] for k, v in mt.items()}, "decisions": report["decisions"],
                            "holm_p_adj": {k: v["p_adj"] for k, v in report["holm"].items()}},
        "acceptance_criteria": {k.split(" ")[0]: ("PASS" if v else ("pytest / fast_verify evidence required" if v is None else "FAIL")) for k, v in report["acceptance"].items()},
        "pkl_files": 0, "review_verdict": None}
    dump(manifest, REPO_ROOT / "docs" / "handoffs" / "cr_e10_skew_fix_and_routing_candidate.json")


def _f(v: Any, nd: int = 6) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def render_markdown(r: dict[str, Any]) -> str:
    L = [f"# E10 — Sửa lệch embedding, gated stack & định tuyến Maker-Checker (`{r['spec_id']}`)", "",
         f"- Chế độ **{r['mode']}** | `{r['timestamp_utc']}` | spec SHA-256 `{r['plan_sha256'][:16]}…` | `test_rows = {r['test_rows']}` | {r['pinned_inputs']}/45 tệp ghim khớp",
         f"- Thời gian **{r['resources']['runtime_seconds']} s**, peak USS **{r['resources']['peak_uss_gb']} GB**, `.pkl` = {r['resources']['pkl_files']}",
         "- **Nhãn bắt buộc:** mọi số liệu VALIDATION dưới đây là **POST-PROBE / EXPLORATORY** (plan §0); không phải kiểm định xác nhận tiền đăng ký.", "",
         "## 1. H1 — Kiểm toán lệch không dùng nhãn (11 cột lấy trung bình 5 fold)", "",
         "| Cột | PSI TF→TS | PSI TS→VAL | std TF/TS | Loại |", "| --- | ---: | ---: | ---: | :---: |"]
    for c, a in r["skew_audit"].items():
        L.append(f"| `{c}` | {a['psi_tf_ts']:.3f} | {a['psi_ts_val']:.3f} | {a['std_ratio_tf_ts']:.2f} | {'✔' if c in r['skewed_selected'] else ''} |")
    ll = r["train_stop_log_loss"]
    L += ["", f"Luật chọn (TRAIN_STOP LogLoss, không làm tròn): `lgbm_e10_no_emb` **{ll['lgbm_e10_no_emb']:.6f}** vs `M*_e08` **{ll['lgbm_p2_e08_full']:.6f}** → "
          f"**{'SELECTED' if r['h1_selected'] else 'NOT SELECTED'}** ({r['lgbm']['n_features']} biến, {r['lgbm']['best_iteration']} cây).", "",
          "## 2. Thang mô hình", "", "| Mô hình | TS AUC | TS LogLoss | VAL AUC | VAL PR-AUC | VAL LogLoss | VAL Brier | VAL ECE |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m, v in r["metrics"].items():
        t, w = v["train_stop"], v["validation"]
        L.append(f"| {m} | {t['roc_auc']:.6f} | {t['log_loss']:.6f} | {w['roc_auc']:.6f} | {w['pr_auc']:.6f} | {w['log_loss']:.6f} | {w['brier']:.6f} | {w['ece']:.6f} |")
    L += ["", f"`ens_e10_static` (logit_stack, β ≥ 0, TRAIN_STOP): `{json.dumps(r['ens_e10_static'])}`", "",
          f"`ens_e10_gated_lr`: {r['gated_lr']['n_params']} tham số, C = {r['gated_lr']['C']}, z-score theo TRAIN_STOP.", "",
          "## 3. DeLong + Holm–Bonferroni (1 họ, m = 4, POST-PROBE)", "", "| Cặp | ΔAUC | z | p thô | p hiệu chỉnh | Bác bỏ H0 |", "| --- | ---: | ---: | ---: | ---: | :---: |"]
    for k, d in r["delong"].items():
        h = r["holm"][k]
        L.append(f"| {k}: `{d['model']}` vs `{d['reference']}` | {d['auc_diff']:+.6f} | {d['z_score']:+.2f} | {h['p_raw']:.3g} | {h['p_adj']:.3g} | {'có' if h['reject'] else 'không'} |")
    L += ["", "| Cổng no-history / no-graph | ΔAUC | Ngưỡng | Kết quả |", "| --- | ---: | ---: | :---: |"]
    for k, g in r["gates"].items():
        L.append(f"| {k} (vs `{g['reference']}`) | {_f(g['delta_auc'])} | {g['threshold']} | {'PASS' if g['passed'] else 'FAIL'} |")
    L += ["", "## 4. Ổn định tuần — H3b (chỉ báo cáo) & H4 (độ nhạy Tuần 0)", "",
          "| Mô hình | Mean Gini | Slope OLS | Composite | Theil-Sen | Slope bỏ Tuần 0 | LOWO [min, max] |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    blk = (r["weekly"].get("block") or {}).get("models", {})
    for m, h in r["h4_slope_sensitivity"].items():
        b = blk.get(m, {})
        L.append(f"| {m} | {_f(b.get('mean_gini'), 4)} | {_f(b.get('slope'))} | {_f(b.get('stability'), 4)} | {_f(h.get('theil_sen_slope'))} | "
                 f"{_f(h.get('slope_without_week0'))} | [{_f(h.get('lowo_min'))}, {_f(h.get('lowo_max'))}] |")
    boots = r["weekly"].get("bootstrap", {})
    if boots:
        L += ["", "| Mô hình | so với | ΔStability bootstrap mean [95% CI] |", "| --- | --- | --- |"]
        for m, refs in boots.items():
            for ref, b in refs.items():
                L.append(f"| {m} | {ref} | {b['mean_diff']:+.4f} [{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}] |")
    for src, h in r["h3a"].items():
        L += ["", f"## 5. H3a — Định tuyến cùng công suất (điểm `{src}`, τ_reject = {h['tau_reject']:.4f}, {h['n_mature']:,} hồ sơ trưởng thành)", "",
              f"Không định tuyến: AUC {_f(h['no_routing']['auto_roc_auc'], 4)}, quyết định sai {h['no_routing']['wrong_decision_rate']:.4f}, "
              f"bad rate tự duyệt {_f(h['no_routing']['auto_approve_bad_rate'], 4)}. Cùng công suất: **{h['equal_capacity']}**.", "",
              "| Router | Công suất | Đã chuyển | AUC tự động | Sai QĐ | Bad tự duyệt | Bad nhóm chuyển | AUC(tín hiệu→sai) |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for x in h["rows"]:
            L.append(f"| {x['router']} | {x['capacity']:.0%} | {x['routed']:,} | {_f(x['auto_roc_auc'], 4)} | {x['wrong_decision_rate']:.4f} | {_f(x['auto_approve_bad_rate'], 4)} | "
                     f"{_f(x['routed_bad_rate'], 4)} | {_f(x['auc_signal_to_wrong'], 4)} |")
    s = r["h3b_prime"]
    L += ["", f"## 6. H3b′ — Cam kết SLA ≤ {s['target_bad_rate']:.0%} (ngưỡng cố định trên TRAIN_STOP, điểm `{s['score_source']}`)", "",
          f"Prior: TRAIN_STOP {s['prior_train_stop']:.4f} → VALIDATION trưởng thành {s['prior_validation_mature']:.4f}. Vi phạm chỉ khi cận dưới CI 95% Clopper-Pearson > 2%.", "",
          "| Phạm vi | Ngưỡng PD | n duyệt | % duyệt | Bad rate | CI 95% | Vi phạm |", "| --- | ---: | ---: | ---: | ---: | --- | :---: |"]
    scopes = [("TRAIN_STOP (khớp)", s["train_stop_global"]), ("VAL toàn cục", s["global"])] + [(f"tháng {k}", v) for k, v in s["by_month"].items()] + [(f"chế độ {k}", v) for k, v in s["by_regime"].items()]
    for k, v in scopes:
        L.append(f"| {k} | {_f(v['threshold'], 4)} | {v['n_approved']:,} | {_f(v['approved_pct'], 3)} | {_f(v['bad_rate'], 4)} | [{_f(v['ci95_low'], 4)}, {_f(v['ci95_high'], 4)}] | {'CÓ' if v['violation'] else 'không'} |")
    c = r["h3c"]
    L += ["", "## 7. H3c — Epistemic (bất đồng |l_gbdt − l_tabm|) vs aleatoric", "",
          f"LR deviance khi thêm bất đồng vào recalibration có hiệu ứng cố định decile: **{c['lr_deviance']:.1f}** (p = {c['lr_p_value']:.3g}, ngưỡng χ²₁ = 3.84). "
          f"Nửa bất đồng cao có excess Brier lớn hơn ở **{c['deciles_hi_excess_gt_lo']}/10** decile.", "",
          "| Decile | PD dự báo (cao/thấp) | Thực tế (cao/thấp) | Excess Brier ×1e4 (cao/thấp) |", "| ---: | --- | --- | --- |"]
    for t in c["decile_table"]:
        L.append(f"| {t['pd_decile']} | {t['pred_hi']:.4f} / {t['pred_lo']:.4f} | {t['obs_hi']:.4f} / {t['obs_lo']:.4f} | {t['excess_brier_hi'] * 1e4:.1f} / {t['excess_brier_lo'] * 1e4:.1f} |")
    L += ["", "| Nhóm thiếu thông tin | n | AUROC(bất đồng → nhóm) | PD dự báo TB | Bad rate thực |", "| --- | ---: | ---: | ---: | ---: |"]
    for g, o in c["ood"].items():
        L.append(f"| {g} | {o['n']:,} | {_f(o['auroc_disagreement'], 4)} | {_f(o['pred_mean'], 4)} | {_f(o['obs_rate'], 4)} |")
    pol = r["routing_policy"]
    L += ["", "## 8. Artifact định tuyến & rào chắn serving", "",
          f"`routing_policy_e10.json`: status **{pol['status']}**, `score_source` = `{pol['score_source']}`, `model_id` = `{pol['model_id']}`, "
          f"`serving_api_bound` = {str(pol['serving_api_bound']).lower()}; tham chiếu từ `credit_risk.api`: **{len(r['g12_api_consumers'])}**; `fast_check` exit {r['fast_check_exit']}.", "",
          "| Công suất | AUTO_APPROVE | MAKER_CHECKER_REVIEW | AUTO_REJECT |", "| --- | --- | --- | --- |"]
    for cap, z in pol["zones_by_capacity"].items():
        L.append(f"| {cap} | PD < {z['AUTO_APPROVE']['pd_lt']:.4f} | {z['MAKER_CHECKER_REVIEW']['pd_ge']:.4f} ≤ PD ≤ {z['MAKER_CHECKER_REVIEW']['pd_le']:.4f} | PD > {z['AUTO_REJECT']['pd_gt']:.4f} |")
    L += ["", "## 9. Kết luận theo luật khóa trước", ""] + [f"- {k}: **{v}**" for k, v in r["decisions"].items()]
    L += ["", "## 10. Tiêu chí nghiệm thu", "", "| Tiêu chí | Kết quả |", "| --- | :---: |"]
    L += [f"| {k} | {'PASS' if v else ('pytest / fast_verify (ngoài runner)' if v is None else 'FAIL')} |" for k, v in r["acceptance"].items()]
    L += ["", "## 11. Khai báo hậu kiểm", "",
          "TEST và bản ghi cách ly nội bộ không được đọc (SAFE-01). TRAIN_STOP dùng cho early stopping, chọn H1, fit hai stack, hiệu chuẩn Mondrian và ngưỡng SLA; "
          "VALIDATION chỉ để kiểm toán và mọi số liệu trên VALIDATION là POST-PROBE / EXPLORATORY. Hạn chế: logit `lgbm_e10_no_emb` trên TRAIN_STOP hơi lạc quan "
          "vì LightGBM early-stop trên chính TRAIN_STOP; ngưỡng SLA và Mondrian được hiệu chuẩn trên cùng TRAIN_STOP mà stack đã fit. "
          "Không đề xuất thay V5 Clean trên API serving; `routing_policy_e10.json` là SIMULATION_ONLY.", "", "## 12. Artifacts (SHA-256)", ""]
    L += [f"- `{k}`: `{v}`" for k, v in r["prediction_files"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
