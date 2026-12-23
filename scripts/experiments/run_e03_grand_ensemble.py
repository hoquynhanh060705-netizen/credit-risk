"""E03 (SPEC-E03-GRAND-ENSEMBLE-V1, plan R2): LightGBM V5 Clean + CatBoost E01 (+ TabM E04) ensembles.

    .venv\\Scripts\\python.exe scripts/experiments/run_e03_grand_ensemble.py --smoke-test   # 5,000 rows, 20 bootstrap iters, < 15 s
    .venv\\Scripts\\python.exe scripts/experiments/run_e03_grand_ensemble.py                # full, 1,000 bootstrap iters, < 600 s

Fit/selection use TRAIN_STOP only; VALIDATION is a confirmatory audit; TEST is never read (SAFE-01). Fail-closed on any
SHA-256 / key-alignment mismatch. Only the pre-registered CatBoost input (cb_decay_3m_seed42) enters the acceptance contract;
cb_uniform_3seed_avg appears only in the EXPLORATORY section. Artifacts: models/challenger_v5/grand_ensemble/,
reports/experiments/e03_grand_ensemble_audit.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

import run_e05_ensemble as e05  # noqa: E402  (sha256, metrics, weekly_analysis, PLATT_E02_BENCH, MATURE_MONTHS)
from credit_risk.gold.pit_scanner import get_peak_working_set_bytes  # noqa: E402
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models.calibration import (  # noqa: E402
    PROB_MAX,
    PROB_MIN,
    ProbabilityCalibrator,
    _safe_logit,
    compute_monthly_calibration_summary,
)
from credit_risk.models.ensemble import (  # noqa: E402
    E03_METHODS,
    E03_SPEC_ID,
    MultiFamilyEnsemble,
    fit_logit_betas,
    holm_bonferroni_correction,
)

V5, CB, TABM, E05D = "models/challenger_v5/", "models/challenger_v5/catboost/", "models/challenger_v5/tabm/", "models/challenger_v5/ensemble/"
OUT, SMOKE_OUT = "models/challenger_v5/grand_ensemble", ".tmp/e03_smoke"
SMOKE_ROWS, GB = 5_000, 1024**3
E05_VAL = E05D + "predictions_validation_ensemble_track1_logit_stack.parquet"
# AC-E03-01: the 16 hard-locked inputs (each SHA-256 verified against the real file before it was pinned here)
PINNED = {
    "docs/plans/plan_e03_grand_ensemble.md":
        "1ae688030266735bb7986a32abfe7f5a1ca43c03556ede00d04b7d2e62b4a0b1",
    "models/challenger_v5/categorical_vocabulary_v2.json":
        "03c1387519bcbc9cb7f3ad87412fe5bc4f79ef32bcfdc5480b0f0bed94309fc1",
    "models/challenger_v5/predictions_train_stop_clean_3way.parquet":
        "f63a0e414a6600421f5846185893d34dc1519153f8c40a6ee7e0bc3ca0054578",
    "models/challenger_v5/predictions_validation_clean_3way.parquet":
        "7ac51fde80316003e0e172e7b311c2955e8c4f0ac8d10995ce0f5e6eedfe9150",
    "models/challenger_v5/catboost/selected_catboost.json":
        "c22594631fd2cfc3af46327ab88ce6227c014d6eba754ab040d61485319a0972",
    "models/challenger_v5/catboost/predictions_train_stop_cb_decay_3m_seed42.parquet":
        "6c19a10e2d1c1708af45c116890973da7697b4773036dd7ba9903e22d19ed0f3",
    "models/challenger_v5/catboost/predictions_validation_cb_decay_3m_seed42.parquet":
        "ca3a1dd6daaa0c5e0b87fbfc319556f84536c08c914165f2fa7d835151486f51",
    "models/challenger_v5/tabm/selected_variant.json":
        "7c98cc9d47e6f300ec66f5f0d6de33e21ffc29e73c71cc80185ea6befe27e70a",
    "models/challenger_v5/tabm/predictions_train_stop_tabm_mini_ple_seed42.parquet":
        "53cc05d24b842820f5f54552aa9fb5e222e5ac42827f250570cceeacc5aa0442",
    "models/challenger_v5/tabm/predictions_train_stop_tabm_mini_ple_seed43.parquet":
        "a5596ac83bfff8e14680eeccbbb150800672794c696563c5c3b51729484d7ee0",
    "models/challenger_v5/tabm/predictions_train_stop_tabm_mini_ple_seed44.parquet":
        "474481f053c018f80ea90809ff1886715702b61655e1d2da84d80a707e2307b4",
    "models/challenger_v5/tabm/predictions_validation_tabm_mini_ple_seed42.parquet":
        "b5e4ed8aade01bb3709f68fa265c66d260193bb6115680f54bb83b9e46b91f6f",
    "models/challenger_v5/tabm/predictions_validation_tabm_mini_ple_seed43.parquet":
        "041c2f0b10a69cd45aeff4a7394577cbbf0afd4c5e96e7a39d1f4360e9257719",
    "models/challenger_v5/tabm/predictions_validation_tabm_mini_ple_seed44.parquet":
        "a3918b8228810b75ff1eadd713d1da1f138afa3dcb0eebd6c73fda980e5bf487",
    "models/challenger_v5/ensemble/selected_ensemble.json":
        "2636c739e5e7c1a410a231e79fba45031400dd634d8c6484dd465bbcf5b37039",
    "models/challenger_v5/ensemble/predictions_validation_ensemble_track1_logit_stack.parquet":
        "54b4d18ab3347389070e48bd15b8f348cb5b16d1405b82115b686b38ac2cffbd",
}
BRANCHES = {"e03_gbdt": ["v5_clean", "catboost_decay_3m"], "e03_grand": ["v5_clean", "catboost_decay_3m", "tabm_3seed_avg"]}


def fail(msg: str) -> None:
    raise SystemExit(f"E03 FAIL-CLOSED: {msg}")


def rj(rel: str) -> Any:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------------------
def verify_and_load(args: argparse.Namespace) -> dict[str, Any]:
    """AC-E03-01: SAFE-01, DATA_LOCK, matrix SHA sweep (full), 16 pins, pointer consistency, 1:1 keys. Returns the score frames."""
    lock = rj("DATA_LOCK.json")["gold_rev1"]
    mdir = args.matrix_dir
    manifest = json.loads((mdir / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        fail(f"SAFE-01: matrix_manifest test_rows={manifest.get('test_rows')} != 0")
    if manifest["gold_release_id"] != lock["release_id"] or manifest["gold_manifest_sha256"] != lock["manifest_sha256"]:
        fail("matrix_manifest does not match DATA_LOCK.json gold_rev1")
    if not args.smoke_test:
        for name, meta in manifest["files"].items():
            if e05.sha256(mdir / name) != meta["sha256"]:
                fail(f"matrix file {name} SHA-256 differs from matrix_manifest.json")
    pins = []
    for rel, pin in PINNED.items():
        actual = e05.sha256(REPO_ROOT / rel)
        if actual != pin:
            fail(f"{rel}: SHA-256 {actual} != pinned {pin}")
        pins.append({"path": rel, "sha256": actual})
    # the pointer files must reference exactly the pinned predictions
    sel_cb, sel_tabm, sel_e05 = rj(CB + "selected_catboost.json"), rj(TABM + "selected_variant.json"), rj(E05D + "selected_ensemble.json")
    cb_files = {sp: CB + fn for sp, fn in sel_cb["e03_input_prediction_files"].items()}
    if sel_cb["selected_variant"] != "cb_decay_3m" or sel_cb["e03_input_name"] != "cb_decay_3m_seed42" or any(f not in PINNED for f in cb_files.values()):
        fail("selected_catboost.json does not point to the pinned cb_decay_3m_seed42 predictions")
    seeds = sorted(int(s) for s in sel_tabm["runs"])
    tabm_files = {(sp, s): TABM + sel_tabm["runs"][str(s)]["prediction_files"][sp] for sp in ("train_stop", "validation") for s in seeds}
    if any(f not in PINNED for f in tabm_files.values()):
        fail("selected_variant.json references unpinned TabM files")
    if sel_e05["selected"] != "track1_logit_stack":
        fail(f"selected_ensemble.json selected {sel_e05['selected']!r}, expected track1_logit_stack")

    data: dict[str, Any] = {"manifest": manifest, "lock": lock, "pins": pins, "tabm_seeds": seeds, "tabm_selected": sel_tabm["selected_variant"]}
    for sp in ("train_stop", "validation"):
        path = mdir / f"y_{sp}_v2.parquet"
        ref = next(pq.ParquetFile(path).iter_batches(batch_size=SMOKE_ROWS)).to_pandas().iloc[:SMOKE_ROWS] if args.smoke_test else pd.read_parquet(path)
        n = len(ref)
        frames = {"v5_clean": pd.read_parquet(REPO_ROOT / V5 / f"predictions_{sp}_clean_3way.parquet"), "catboost_decay_3m": pd.read_parquet(REPO_ROOT / cb_files[sp])}
        frames |= {f"tabm{s}": pd.read_parquet(REPO_ROOT / tabm_files[(sp, s)]) for s in seeds}
        if sp == "validation":
            frames["e05_logit_stack"] = pd.read_parquet(REPO_ROOT / E05_VAL)
        for key, df in frames.items():
            df = df.iloc[:n]
            if not (np.array_equal(df["case_id"].to_numpy(), ref["case_id"].to_numpy()) and np.array_equal(df["y_true"].to_numpy(), ref["target"].to_numpy())
                    and np.array_equal(df["date_decision"].astype(str).to_numpy(), ref["date_decision"].astype(str).to_numpy())):
                fail(f"{sp}/{key}: case_id / y_true / date_decision not 1:1 with y_{sp}_v2.parquet")
        d = {"y": ref["target"].to_numpy().astype(np.int32), "case_id": ref["case_id"].to_numpy(), "date": ref["date_decision"].astype(str).to_numpy(),
             "v5_clean": frames["v5_clean"]["y_score"].to_numpy()[:n], "catboost_decay_3m": frames["catboost_decay_3m"]["y_score"].to_numpy()[:n],
             "tabm_3seed_avg": np.column_stack([frames[f"tabm{s}"]["y_score"].to_numpy()[:n] for s in seeds]).mean(axis=1)}
        if sp == "validation":
            d["e05_logit_stack"] = frames["e05_logit_stack"]["y_score"].to_numpy()[:n]
        data[sp] = d
    # EXPLORATORY input (not pinned, outside the acceptance contract): cb_uniform_3seed_avg, SHA taken from the E01 audit
    e01_sha = rj("reports/experiments/e01_catboost_audit.json")["artifacts_sha256"]
    expl = {}
    for sp in ("train_stop", "validation"):
        fn = f"predictions_{sp}_cb_uniform_3seed_avg.parquet"
        if e05.sha256(REPO_ROOT / CB / fn) != e01_sha[fn]:
            fail(f"{fn}: SHA-256 differs from e01_catboost_audit.json")
        frame = pd.read_parquet(REPO_ROOT / CB / fn).iloc[: len(data[sp]["y"])]
        if not np.array_equal(frame["case_id"].to_numpy(), data[sp]["case_id"]):
            fail(f"{fn}: case_id not 1:1")
        expl[sp] = frame["y_score"].to_numpy()
    data["exploratory"] = expl
    return data


def metrics_pair(tr: dict, va: dict, s_tr: np.ndarray, s_va: np.ndarray) -> dict[str, Any]:
    return {"train_stop": e05.metrics(tr["y"], s_tr), "validation": e05.metrics(va["y"], s_va)}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--matrix-dir", type=Path, default=REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1")
    p.add_argument("--bootstrap-iters", type=int, default=None, help="default 1000 (20 with --smoke-test)")
    args = p.parse_args()
    smoke = args.smoke_test
    if args.bootstrap_iters is None:
        args.bootstrap_iters = 20 if smoke else 1000
    t0 = time.monotonic()
    out_dir = REPO_ROOT / (SMOKE_OUT if smoke else OUT)
    report_dir = out_dir if smoke else REPO_ROOT / "reports" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    d = verify_and_load(args)
    tr, va = d["train_stop"], d["validation"]
    print(f"[1/6] inputs verified (SAFE-01, mode={'smoke' if smoke else 'full'}, {len(d['pins'])} pins, rows stop/val = {len(tr['y']):,}/{len(va['y']):,})", flush=True)

    # ---- fit 2 branches x 2 methods on TRAIN_STOP; winner per branch, then Grand Winner = min TRAIN_STOP Log-Loss ----
    ens: dict[str, MultiFamilyEnsemble] = {}
    cand: dict[str, dict[str, Any]] = {}
    s_stop: dict[str, np.ndarray] = {}
    s_val: dict[str, np.ndarray] = {}
    for br, names in BRANCHES.items():
        for m in E03_METHODS:
            key = f"{br}__{m}"
            ens[key] = MultiFamilyEnsemble(m).fit({k: tr[k] for k in names}, tr["y"])
            s_stop[key], s_val[key] = ens[key].predict_proba({k: tr[k] for k in names}), ens[key].predict_proba({k: va[k] for k in names})
            cand[key] = {"branch": br, "method": m, **metrics_pair(tr, va, s_stop[key], s_val[key])}

    def rank(k: str) -> tuple[float, float]:
        return cand[k]["train_stop"]["log_loss"], -cand[k]["train_stop"]["roc_auc"]
    winners = {br: min((f"{br}__{m}" for m in E03_METHODS), key=rank) for br in BRANCHES}
    grand_winner = min(winners.values(), key=rank)
    gb, gr = winners["e03_gbdt"], winners["e03_grand"]
    print(f"[2/6] fitted 4 ensembles; branch winners {winners}; Grand Winner = {grand_winner}", flush=True)

    # ---- DeLong (VALIDATION) in two Holm families ----
    yv, dl = va["y"], benchmark.delong_paired_test
    fam1 = {"gbdt_vs_v5_clean": dl(yv, s_val[gb], va["v5_clean"]), "gbdt_vs_catboost": dl(yv, s_val[gb], va["catboost_decay_3m"])}
    fam2 = {"grand_vs_v5_clean": dl(yv, s_val[gr], va["v5_clean"]), "grand_vs_catboost": dl(yv, s_val[gr], va["catboost_decay_3m"]),
            "grand_vs_gbdt": dl(yv, s_val[gr], s_val[gb]), "grand_vs_e05": dl(yv, s_val[gr], va["e05_logit_stack"])}
    holm1 = holm_bonferroni_correction({k: v["p_value"] for k, v in fam1.items()})
    holm2 = holm_bonferroni_correction({k: v["p_value"] for k, v in fam2.items()})
    print(f"[3/6] DeLong: family1 {[(k, round(v['p_adj'], 4)) for k, v in holm1.items()]}; family2 {[(k, round(v['p_adj'], 4)) for k, v in holm2.items()]}", flush=True)

    # ---- EXPLORATORY (outside the acceptance contract): same 3-family stack with cb_uniform_3seed_avg ----
    ex_in_tr = {"v5_clean": tr["v5_clean"], "catboost_uniform_3seed_avg": d["exploratory"]["train_stop"], "tabm_3seed_avg": tr["tabm_3seed_avg"]}
    ex_in_va = {"v5_clean": va["v5_clean"], "catboost_uniform_3seed_avg": d["exploratory"]["validation"], "tabm_3seed_avg": va["tabm_3seed_avg"]}
    ex_ens = MultiFamilyEnsemble("logit_stack").fit(ex_in_tr, tr["y"])
    ex_val = ex_ens.predict_proba(ex_in_va)

    # ---- weekly stability: 4 tracks => sign tests vs V5 and E05, and one bootstrap against each ----
    wk_scores = {"v5_clean": va["v5_clean"], "e05_logit_stack": va["e05_logit_stack"], "catboost_decay_3m": va["catboost_decay_3m"],
                 "e03_gbdt": s_val[gb], "e03_grand": s_val[gr], "exploratory_grand_cb_uniform_avg": ex_val}
    tracks = {}
    for m in ("e03_gbdt", "e03_grand"):
        tracks[f"{m}_vs_v5"] = {"winner": m, "v5": "v5_clean", "tabm": "e05_logit_stack"}  # sign_vs_v5 = vs V5, sign_vs_tabm = vs E05
        tracks[f"{m}_vs_e05"] = {"winner": m, "v5": "e05_logit_stack", "tabm": "v5_clean"}  # bootstrap_winner_minus_v5 = vs E05
    weekly = e05.weekly_analysis(yv, va["date"], wk_scores, tracks, args.bootstrap_iters)
    print(f"[4/6] weekly stability: {weekly['n_weeks']} mature weeks, bootstrap {args.bootstrap_iters} x {len(tracks)}", flush=True)

    # ---- calibration + diagnostics ----
    platt_v5 = ProbabilityCalibrator("platt").fit(tr["v5_clean"], tr["y"])
    v5_platt_val = platt_v5.predict_proba(va["v5_clean"])
    baselines = {"v5_clean": metrics_pair(tr, va, tr["v5_clean"], va["v5_clean"]), "v5_platt_e02": {"validation": e05.metrics(yv, v5_platt_val)},
                 "e05_logit_stack": {"validation": e05.metrics(yv, va["e05_logit_stack"])},
                 "catboost_decay_3m": metrics_pair(tr, va, tr["catboost_decay_3m"], va["catboost_decay_3m"]),
                 "tabm_3seed_avg": metrics_pair(tr, va, tr["tabm_3seed_avg"], va["tabm_3seed_avg"])}
    pd_models = {"v5_clean": va["v5_clean"], "v5_platt_e02": v5_platt_val, "e05_logit_stack": va["e05_logit_stack"], "e03_gbdt": s_val[gb], "e03_grand": s_val[gr]}
    monthly = [m for m in compute_monthly_calibration_summary(yv, pd_models, va["date"]) if m["month"] in e05.MATURE_MONTHS]
    # the spec's unconstrained logistic comparator: diagnostic only (it may violate the beta >= 0 guardrail)
    z3 = np.column_stack([_safe_logit(tr[k]) for k in BRANCHES["e03_grand"]])
    b0u, bu = fit_logit_betas(z3, tr["y"].astype(float), nonneg=False)
    unconstrained = {"intercept": b0u, "betas": dict(zip(BRANCHES["e03_grand"], bu.tolist()))}
    print("[5/6] calibration + diagnostics done; writing artifacts", flush=True)

    # ---- artifacts ----
    (out_dir / "grand_ensemble_params.json").write_text(json.dumps({"spec_id": E03_SPEC_ID, "fit_split": "train_stop", "ensembles": {k: e.to_dict() for k, e in ens.items()},
                                                                      "unconstrained_diagnostic_grand": unconstrained}, indent=2, sort_keys=True), encoding="utf-8")
    pred_files: dict[str, str] = {}
    for tag, key in (("e03_gbdt", gb), ("e03_grand", gr)):
        for sp, dd, sc in (("train_stop", tr, s_stop), ("validation", va, s_val)):
            fn = f"predictions_{sp}_{tag}.parquet"
            pd.DataFrame({"case_id": dd["case_id"], "date_decision": dd["date"], "y_true": dd["y"], "y_score": sc[key]}).to_parquet(out_dir / fn, index=False)
            pred_files[fn] = e05.sha256(out_dir / fn)
    selected = {"spec_id": E03_SPEC_ID, "mode": "smoke" if smoke else "full", "selected": grand_winner, "branch": cand[grand_winner]["branch"], "method": cand[grand_winner]["method"],
                "selection_rule": "lowest TRAIN_STOP Log-Loss per branch (method) and then across branches (TRAIN_STOP ROC-AUC tie-break); VALIDATION never used for selection",
                "branch_winners": winners, "ensemble": ens[grand_winner].to_dict(), "inputs": {k["path"]: k["sha256"] for k in d["pins"]},
                "catboost_input": "cb_decay_3m_seed42", "prediction_files": pred_files, "promotion": "NONE: serving pointer unchanged pending Codex acceptance",
                "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "selected_grand_ensemble.json").write_text(json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8")

    # ---- acceptance ----
    peak_gb, runtime = get_peak_working_set_bytes() / GB, time.monotonic() - t0

    def betas_ok(e: MultiFamilyEnsemble) -> bool:
        w = np.array(list((e.params.get("betas") or e.params["weights"]).values()))
        return bool((w >= 0).all() and w.sum() > 0)
    ok_range = all(np.isfinite(s).all() and s.min() >= PROB_MIN and s.max() <= PROB_MAX for s in list(s_stop.values()) + list(s_val.values()))
    ac: dict[str, bool | None] = {
        "AC-E03-01 SAFE-01, 16/16 SHA-256 pins, 1:1 keys" + (" (smoke: matrix sweep skipped)" if smoke else ""): True,
        "AC-E03-02 beta_k >= 0, sum > 0, winners by min TRAIN_STOP Log-Loss": bool(all(betas_ok(e) for e in ens.values()) and ok_range),
        "AC-E03-03 Branch 1: 2 DeLong pairs + Holm": len(holm1) == 2,
        "AC-E03-04 Branch 2: 4 DeLong pairs + Holm": len(holm2) == 4,
        "AC-E03-05 13 mature weeks, sign tests, OLS slope, bootstrap 1,000 (seed 42)": None if smoke else bool(weekly["n_weeks"] == 13 and args.bootstrap_iters == 1000),
        "AC-E03-06 Brier/LogLoss/ECE + monthly PD gap vs E02 Platt and E05": None if smoke else len(monthly) == 3,
        "AC-E03-07 runtime (smoke < 15 s | full < 600 s), peak RAM < 2.0 GB, JSON-only": bool(runtime < (15 if smoke else 600) and peak_gb < 2.0 and not list(out_dir.glob("*.pkl"))),
        "AC-E03-08 unit tests": None,  # evidenced by pytest (tests/unit/test_grand_ensemble.py)
    }
    report = {"spec_id": E03_SPEC_ID, "mode": selected["mode"], "timestamp_utc": selected["timestamp_utc"],
              "provenance": {"data_lock_release": d["lock"]["release_id"], "test_rows": d["manifest"]["test_rows"], "sha256_swept": not smoke, "pinned_inputs": d["pins"],
                             "tabm": {"selected_variant": d["tabm_selected"], "seeds": d["tabm_seeds"]}},
              "baselines": baselines, "candidates": cand, "branch_winners": winners, "grand_winner": grand_winner,
              "delong": {"family_1_gbdt": fam1, "family_2_grand": fam2}, "holm": {"family_1_gbdt": holm1, "family_2_grand": holm2},
              "weekly_stability": weekly, "monthly_pd_gap": monthly, "winner_params": {k: ens[k].to_dict() for k in winners.values()},
              "unconstrained_diagnostic_grand": unconstrained,
              "exploratory": {"note": "NOT part of the acceptance contract; post-hoc, uses cb_uniform_3seed_avg instead of the pre-registered cb_decay_3m_seed42",
                              "metrics": {"train_stop": e05.metrics(tr["y"], ex_ens.predict_proba(ex_in_tr)), "validation": e05.metrics(yv, ex_val)},
                              "params": ex_ens.to_dict(), "delong_vs_e05": dl(yv, ex_val, va["e05_logit_stack"]), "delong_vs_official_grand": dl(yv, ex_val, s_val[gr])},
              "artifacts_sha256": pred_files | {f: e05.sha256(out_dir / f) for f in ("grand_ensemble_params.json", "selected_grand_ensemble.json")},
              "resources": {"runtime_seconds": round(runtime, 1), "peak_ram_gb": round(peak_gb, 3)}, "acceptance": ac}
    (report_dir / "e03_grand_ensemble_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (report_dir / "e03_grand_ensemble_audit.md").write_text(render_markdown(report), encoding="utf-8")
    for k, ok in ac.items():
        print(f"  {'PASS' if ok else ('SKIP' if ok is None else 'FAIL')}  {k}")
    print(f"[6/6] done in {runtime:.1f}s, peak RAM {peak_gb:.2f} GB -> {report_dir / 'e03_grand_ensemble_audit.md'}")
    return 0 if all(v is not False for v in ac.values()) else 1


# ---------------------------------------------------------------------------------------------------------------------
def render_markdown(r: dict[str, Any]) -> str:
    f = lambda x: f"{x:.6f}"  # noqa: E731
    c, b, wn, wk = r["candidates"], r["baselines"], r["branch_winners"], r["weekly_stability"]
    gb, gr, gw = wn["e03_gbdt"], wn["e03_grand"], r["grand_winner"]
    L = [f"# E03 — Grand Ensemble LightGBM V5 + CatBoost E01 (+ TabM E04) (`{r['spec_id']}`)", "",
         f"- Chế độ: **{r['mode']}** | `{r['timestamp_utc']}` | Dữ liệu `{r['provenance']['data_lock_release']}` | `test_rows = {r['provenance']['test_rows']}` (SAFE-01), quét SHA-256 ma trận: {r['provenance']['sha256_swept']}",
         f"- Đầu vào CatBoost chính thức: `cb_decay_3m_seed42` (theo đặc tả khóa SHA); TabM = `{r['provenance']['tabm']['selected_variant']}` 3-seed avg, seeds {r['provenance']['tabm']['seeds']}",
         f"- Chạy **{r['resources']['runtime_seconds']} s**, peak RAM **{r['resources']['peak_ram_gb']} GB**", "",
         "## 1. Kết quả (TRAIN_STOP để fit/chọn; VALIDATION chỉ để kiểm toán)", "",
         "| Mô hình | TS AUC | TS LogLoss | VAL AUC | VAL PR-AUC | VAL LogLoss | VAL Brier | VAL ECE |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n, m in b.items():
        t = m.get("train_stop")
        L.append(f"| *{n}* | {f(t['roc_auc']) if t else '—'} | {f(t['log_loss']) if t else '—'} | {f(m['validation']['roc_auc'])} | {f(m['validation']['pr_auc'])} | "
                 f"{f(m['validation']['log_loss'])} | {f(m['validation']['brier'])} | {f(m['validation']['ece'])} |")
    for n, m in c.items():
        mark = " ✔" if n in wn.values() else ""
        L.append(f"| {n}{mark} | {f(m['train_stop']['roc_auc'])} | {f(m['train_stop']['log_loss'])} | {f(m['validation']['roc_auc'])} | {f(m['validation']['pr_auc'])} | "
                 f"{f(m['validation']['log_loss'])} | {f(m['validation']['brier'])} | {f(m['validation']['ece'])} |")
    L += ["", f"Quy tắc chọn: `TRAIN_STOP` Log-Loss nhỏ nhất mỗi nhánh (giữa `logit_stack` β≥0 và `prob_blend` softmax+Platt), rồi giữa hai nhánh. **E03-GBDT: `{gb}`; E03-GRAND: `{gr}`; Grand Winner: `{gw}`.** "
          "Lưu ý: `E03-GRAND` lồng `E03-GBDT` (thêm TabM) nên thắng Log-Loss trên TRAIN_STOP gần như tất yếu; V5 và CatBoost đều early-stop trên `TRAIN_STOP` nên điểm của chúng hơi lạc quan.", "",
          "Tham số các bộ ghép thắng cuộc:", ""]
    for n, e in r["winner_params"].items():
        L.append(f"- `{n}`: " + json.dumps(e["params"], ensure_ascii=False))
    L += ["- Chẩn đoán hồi quy Logistic không ràng buộc (comparator của đặc tả, KHÔNG phải ứng viên): " + json.dumps(r["unconstrained_diagnostic_grand"], ensure_ascii=False), ""]
    for fam, title in (("family_1_gbdt", "2a. Họ 1 — E03-GBDT (AC-E03-03)"), ("family_2_grand", "2b. Họ 2 — E03-GRAND (AC-E03-04)")):
        L += [f"## {title}: DeLong ghép đôi trên VALIDATION + Holm–Bonferroni", "", "| Cặp | ΔAUC | z | p thô | p hiệu chỉnh | Bác bỏ H0 (α=0.05) |", "| --- | ---: | ---: | ---: | ---: | :---: |"]
        for k, h in r["holm"][fam].items():
            x = r["delong"][fam][k]
            L.append(f"| {k} | {x['auc_diff']:+.6f} | {x['z_score']:+.2f} | {h['p_raw']:.3g} | {h['p_adj']:.3g} | {'có' if h['reject'] else 'không'} |")
        L.append("")
    m4, h4 = r["delong"]["family_2_grand"]["grand_vs_e05"], r["holm"]["family_2_grand"]["grand_vs_e05"]
    L += [f"**Đóng góp biên của CatBoost khi thêm vào `V5 + TabM` (E05):** ΔAUC(E03-GRAND − E05) = {m4['auc_diff']:+.6f}, z = {m4['z_score']:+.2f}, p_adj = {h4['p_adj']:.3g} "
          + ("— vượt ngưỡng 0.05." if h4["reject"] else "— không đạt ngưỡng p_adj < 0.05 (không có ý nghĩa thống kê)."), "",
          "## 3. Ổn định theo tuần (AC-E03-05)", "", f"{wk['n_weeks']} tuần trưởng thành (`date_decision < 2020-04-01`, `month_rows >= 10000`). Composite = `mean(gini) + 88*min(0, slope) - 0.5*std(resid)`.", ""]
    if wk["n_weeks"]:
        L += ["| Mô hình | Mean Gini | Slope | Composite Stability |", "| --- | ---: | ---: | ---: |"]
        L += [f"| {n} | {m['mean_gini']:.4f} | {m['slope']:+.6f} | {m['stability']:.4f} |" for n, m in wk["block"]["models"].items()]
        L += ["", "| Mô hình | Thắng V5 (tuần) | Sign p vs V5 | Thắng E05 (tuần) | Sign p vs E05 | Bootstrap ΔStability vs V5 (mean [95% CI]) | Bootstrap ΔStability vs E05 (mean [95% CI]) |", "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
        ci = lambda x: f"{x['mean_diff']:+.4f} [{x['ci_95_low']:+.4f}, {x['ci_95_high']:+.4f}]" if x else "—"  # noqa: E731
        for mname in ("e03_gbdt", "e03_grand"):
            tv, te = wk["tracks"][f"{mname}_vs_v5"], wk["tracks"][f"{mname}_vs_e05"]
            L.append(f"| {mname} | {tv['sign_vs_v5']['wins']}/{tv['sign_vs_v5']['n_weeks']} | {tv['sign_vs_v5']['p_value']:.3g} | {tv['sign_vs_tabm']['wins']}/{tv['sign_vs_tabm']['n_weeks']} | "
                     f"{tv['sign_vs_tabm']['p_value']:.3g} | {ci(tv.get('bootstrap_winner_minus_v5'))} | {ci(te.get('bootstrap_winner_minus_v5'))} |")
    else:
        L.append("(Không có tuần trưởng thành trong lát cắt smoke.)")
    L += ["", "## 4. Hiệu chuẩn (AC-E03-06)", "", f"Mốc E02 `V5 + Platt` (VALIDATION): Brier {e05.PLATT_E02_BENCH['brier']}, LogLoss {e05.PLATT_E02_BENCH['log_loss']}, ECE {e05.PLATT_E02_BENCH['ece']}. Độ lệch PD trung bình theo tháng (%):", ""]
    if r["monthly_pd_gap"]:
        names = list(r["monthly_pd_gap"][0]["models"])
        L += ["| Tháng | Tỉ lệ vỡ nợ thực | " + " | ".join(names) + " |", "| --- | ---: | " + " | ".join("---:" for _ in names) + " |"]
        L += [f"| {m['month']} | {m['actual_default_rate']:.4f} | " + " | ".join(f"{m['models'][n]['gap_pct']:+.2f}" for n in names) + " |" for m in r["monthly_pd_gap"]]
    ex = r["exploratory"]
    sm = wk["block"]["models"].get("exploratory_grand_cb_uniform_avg") if wk["n_weeks"] else None
    L += ["", "## 5. EXPLORATORY — Phân tích Thăm dò Hậu nghiệm (Không thuộc Hợp đồng Nghiệm thu)", "",
          f"{ex['note']}. Không ảnh hưởng đến AC, chọn mô hình hay `selected_grand_ensemble.json`.", "",
          f"- Logit stack V5 + `cb_uniform_3seed_avg` + TabM: TS LogLoss {f(ex['metrics']['train_stop']['log_loss'])}, VAL AUC {f(ex['metrics']['validation']['roc_auc'])}, VAL LogLoss {f(ex['metrics']['validation']['log_loss'])}; β = {json.dumps(ex['params']['params']['betas'])}",
          f"- DeLong vs E05: ΔAUC {ex['delong_vs_e05']['auc_diff']:+.6f}, p {ex['delong_vs_e05']['p_value']:.3g}; vs E03-GRAND chính thức: ΔAUC {ex['delong_vs_official_grand']['auc_diff']:+.6f}, p {ex['delong_vs_official_grand']['p_value']:.3g} (p thô, không hiệu chỉnh đa kiểm định)."]
    if sm:
        L.append(f"- Ổn định tuần: Mean Gini {sm['mean_gini']:.4f}, slope {sm['slope']:+.6f}, composite {sm['stability']:.4f}.")
    L += ["", "## 6. Tiêu chí nghiệm thu", "", "| Tiêu chí | Kết quả |", "| --- | :---: |"]
    L += [f"| {k} | {'PASS' if v else ('pytest / bỏ qua' if v is None else 'FAIL')} |" for k, v in r["acceptance"].items()]
    L += ["", "## 7. Khai báo hậu kiểm", "", "Tham số các bộ ghép khớp 100% trên `TRAIN_STOP`; `TEST` không được đọc (SAFE-01). `TRAIN_STOP` đã được dùng nhiều lần (early-stopping V5/E04/E01, chọn biến thể E04/E01, fit E05) và `VALIDATION` đã được probe khi thiết kế, "
          "nên tiêu chí là ưu thế tương đối, không phải ngưỡng số hậu nghiệm. Không đề xuất thay V5 Clean trên API serving; quyết định thăng hạng thuộc hội đồng sau nghiệm thu độc lập của Codex.", "",
          "## 8. Artifacts (SHA-256)", ""] + [f"- `{k}`: `{v}`" for k, v in r["artifacts_sha256"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
