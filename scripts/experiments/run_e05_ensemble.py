"""E05 (SPEC-E05-ENSEMBLE-V1 Rev 2): LightGBM V5 Clean + TabM-mini+PLE heterogeneous ensemble.

    .venv\\Scripts\\python.exe scripts/experiments/run_e05_ensemble.py

Fit/selection use TRAIN_STOP only; VALIDATION is a confirmatory audit; TEST is never read (SAFE-01). Fail-closed on any
SHA-256 / key-alignment / provenance mismatch. Artifacts: models/challenger_v5/ensemble/, reports/experiments/e05_ensemble_audit.{md,json}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))

from credit_risk.gold.pit_scanner import get_peak_working_set_bytes  # noqa: E402
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models.calibration import (  # noqa: E402
    PROB_MAX,
    PROB_MIN,
    ProbabilityCalibrator,
    compute_brier_score,
    compute_ece,
    compute_log_loss,
    compute_monthly_calibration_summary,
)
from credit_risk.models.ensemble import (  # noqa: E402
    METHODS,
    SPEC_ID,
    W_GRID,
    HeterogeneousEnsemble,
    compute_diversity_diagnostics,
    exact_binomial_sign_test,
    holm_bonferroni_correction,
)

V5 = "models/challenger_v5/"
TABM = V5 + "tabm/"
# SHA-256 pins of the 10 inputs (§3.1). Items 2 and 5-10 were corrected against their cited sources (see plan errata):
# vocabulary = matrix_manifest.json; TabM = e04_tabm_audit.json["artifacts"]; items 1/3/4 = challenger_v5_3way_audit.json + replay.
PINNED = {
    V5 + "model_clean_3way.txt": "58979fd0db31df6e7f84fbbe6cbd9b8a8993393ca9bc75a029c625a65cdcf8bd",
    V5 + "categorical_vocabulary_v2.json": "03c1387519bcbc9cb7f3ad87412fe5bc4f79ef32bcfdc5480b0f0bed94309fc1",
    V5 + "predictions_train_stop_clean_3way.parquet": "f63a0e414a6600421f5846185893d34dc1519153f8c40a6ee7e0bc3ca0054578",
    V5 + "predictions_validation_clean_3way.parquet": "7ac51fde80316003e0e172e7b311c2955e8c4f0ac8d10995ce0f5e6eedfe9150",
    TABM + "predictions_train_stop_tabm_mini_ple_seed42.parquet": "53cc05d24b842820f5f54552aa9fb5e222e5ac42827f250570cceeacc5aa0442",
    TABM + "predictions_validation_tabm_mini_ple_seed42.parquet": "b5e4ed8aade01bb3709f68fa265c66d260193bb6115680f54bb83b9e46b91f6f",
    TABM + "predictions_train_stop_tabm_mini_ple_seed43.parquet": "a5596ac83bfff8e14680eeccbbb150800672794c696563c5c3b51729484d7ee0",
    TABM + "predictions_validation_tabm_mini_ple_seed43.parquet": "041c2f0b10a69cd45aeff4a7394577cbbf0afd4c5e96e7a39d1f4360e9257719",
    TABM + "predictions_train_stop_tabm_mini_ple_seed44.parquet": "474481f053c018f80ea90809ff1886715702b61655e1d2da84d80a707e2307b4",
    TABM + "predictions_validation_tabm_mini_ple_seed44.parquet": "a3918b8228810b75ff1eadd713d1da1f138afa3dcb0eebd6c73fda980e5bf487",
}
TRACKS = {"track1": "tabm_3seed_avg", "track2": "tabm_seed42"}
PLATT_E02_BENCH = {"brier": 0.039393, "log_loss": 0.157771, "ece": 0.005903}
MATURE_MONTHS = ("2020-01", "2020-02", "2020-03")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(msg: str) -> None:
    raise SystemExit(f"E05 FAIL-CLOSED: {msg}")


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"roc_auc": round(float(roc_auc_score(y, p)), 6), "pr_auc": round(float(average_precision_score(y, p)), 6),
            "log_loss": round(compute_log_loss(y, p), 6), "brier": round(compute_brier_score(y, p), 6), "ece": round(compute_ece(y, p), 6)}


# ---------------------------------------------------------------------------------------------------------------------
def verify_inputs(args: argparse.Namespace) -> dict[str, Any]:
    """AC-E05-01: SAFE-01, matrix <-> DATA_LOCK, 10 pinned inputs (+ their cited sources). Returns provenance for the report."""
    lock = json.loads(args.data_lock.read_text(encoding="utf-8"))["gold_rev1"]
    mdir = args.matrix_dir
    manifest = json.loads((mdir / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        fail(f"SAFE-01: matrix_manifest test_rows={manifest.get('test_rows')} != 0")
    if manifest["gold_release_id"] != lock["release_id"] or manifest["gold_manifest_sha256"] != lock["manifest_sha256"]:
        fail("matrix_manifest does not match DATA_LOCK.json gold_rev1")
    for name, meta in manifest["files"].items():
        if sha256(mdir / name) != meta["sha256"]:
            fail(f"matrix file {name} SHA-256 differs from matrix_manifest.json")
    vocab_name = manifest["categorical_vocabulary_file"]
    if sha256(mdir / vocab_name) != manifest["categorical_vocabulary_file_sha256"]:
        fail("matrix vocabulary SHA-256 differs from matrix_manifest.json")

    # cited sources of the pins
    audit_v5 = json.loads((REPO_ROOT / "reports/benchmarks/challenger_v5_3way_audit.json").read_text(encoding="utf-8"))["sha256"]
    audit_e04 = json.loads(args.e04_audit.read_text(encoding="utf-8"))["artifacts"]
    cited = {V5 + "model_clean_3way.txt": audit_v5["v5_model_txt"],
             V5 + "predictions_validation_clean_3way.parquet": audit_v5["v5_clean_predictions"],
             V5 + "categorical_vocabulary_v2.json": manifest["categorical_vocabulary_file_sha256"]}
    cited |= {k: audit_e04[Path(k).name] for k in PINNED if k.startswith(TABM)}
    files = []
    for rel, pin in PINNED.items():
        actual = sha256(REPO_ROOT / rel)
        if actual != pin:
            fail(f"{rel}: SHA-256 {actual} != pinned {pin}")
        if rel in cited and cited[rel] != pin:
            fail(f"{rel}: pin {pin} disagrees with its cited source ({cited[rel]})")
        files.append({"path": rel, "sha256": actual, "source": "pin + cited source" if rel in cited else "pin + deterministic replay"})
    return {"data_lock_release": lock["release_id"], "test_rows": 0, "matrix_files_verified": len(manifest["files"]) + 1,
            "pinned_inputs": files, "vocabulary_file": vocab_name}


def load_frames(args: argparse.Namespace) -> dict[str, Any]:
    """Read the pinned predictions (TabM names read dynamically from selected_variant.json) and enforce 1:1 keys with y_*_v2."""
    sel = json.loads((REPO_ROOT / TABM / "selected_variant.json").read_text(encoding="utf-8"))
    runs = sel["runs"]
    seeds = sorted(int(s) for s in runs)
    rep = str(sel["representative_seed"])
    names = {f"{sp}:{s}": TABM + runs[str(s)]["prediction_files"][sp] for sp in ("train_stop", "validation") for s in seeds}
    unpinned = [n for n in names.values() if n not in PINNED]
    if unpinned:
        fail(f"selected_variant.json references unpinned files: {unpinned}")
    out: dict[str, Any] = {"selected_variant": sel["selected_variant"], "seeds": seeds, "representative_seed": int(rep)}
    for sp in ("train_stop", "validation"):
        ref = pd.read_parquet(args.matrix_dir / f"y_{sp}_v2.parquet")[["case_id", "target", "date_decision"]]
        v5 = pd.read_parquet(REPO_ROOT / V5 / f"predictions_{sp}_clean_3way.parquet")
        frames = {"v5": v5} | {f"s{s}": pd.read_parquet(REPO_ROOT / names[f"{sp}:{s}"]) for s in seeds}
        for key, df in frames.items():
            if not (np.array_equal(df["case_id"].to_numpy(), ref["case_id"].to_numpy())
                    and np.array_equal(df["y_true"].to_numpy(), ref["target"].to_numpy())
                    and np.array_equal(df["date_decision"].astype(str).to_numpy(), ref["date_decision"].astype(str).to_numpy())):
                fail(f"{sp}/{key}: case_id / y_true / date_decision not 1:1 with y_{sp}_v2.parquet")
        tabm = np.column_stack([frames[f"s{s}"]["y_score"].to_numpy() for s in seeds])
        out[sp] = {"y": ref["target"].to_numpy().astype(np.int32), "case_id": ref["case_id"].to_numpy(), "date": ref["date_decision"].astype(str).to_numpy(),
                   "v5": v5["y_score"].to_numpy(), "tabm_3seed_avg": tabm.mean(axis=1),
                   "tabm_seed42": frames[f"s{out['representative_seed']}"]["y_score"].to_numpy()}
    return out


def dual_provenance(args: argparse.Namespace, v5_stop: np.ndarray) -> dict[str, Any]:
    """Re-score X_train_stop_v2 with model_clean_3way.txt and require max|delta| <= 1e-12 against the pinned predictions."""
    vocab = json.loads((args.matrix_dir / "categorical_vocabulary_v2.json").read_text(encoding="utf-8"))
    x = pd.read_parquet(args.matrix_dir / "X_train_stop_v2.parquet").drop(columns=["case_id"])
    for col, cats in vocab.items():
        x[col] = x[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
    booster = lgb.Booster(model_str=(REPO_ROOT / V5 / "model_clean_3way.txt").read_text(encoding="utf-8"))
    rescored = booster.predict(x)
    delta = float(np.max(np.abs(rescored - v5_stop)))
    if not np.isfinite(delta) or delta > 1e-12 or not np.allclose(v5_stop, rescored, rtol=0.0, atol=1e-12):
        fail(f"dual provenance: max|delta| = {delta:.3e} > 1e-12")
    return {"rows": len(rescored), "max_abs_delta": delta, "rtol": 0.0, "atol": 1e-12, "passed": True}


# ---------------------------------------------------------------------------------------------------------------------
def weekly_analysis(y, dates, scores: dict[str, np.ndarray], track_pairs: dict[str, dict[str, str]], iters: int) -> dict[str, Any]:
    dt = pd.to_datetime(pd.Series(dates))
    week = ((dt - dt.min()).dt.days // 7).to_numpy()
    month = dt.dt.strftime("%Y-%m")
    mature = ((dt < pd.Timestamp("2020-04-01")).to_numpy()) & (month.map(month.value_counts()).to_numpy() >= 10_000)
    weeks = [w for w in sorted(np.unique(week[mature])) if len(np.unique(y[mature & (week == w)])) == 2]
    block = benchmark._weekly_stability_block(y, scores, week, mature)
    gini = {k: benchmark._weekly_gini(y[mature], sc[mature], week[mature], weeks) for k, sc in scores.items()}
    out: dict[str, Any] = {"n_weeks": len(weeks), "weeks": [int(w) for w in weeks], "block": block, "tracks": {}}
    for track, names in track_pairs.items():
        win, v5, tabm = names["winner"], names["v5"], names["tabm"]
        t: dict[str, Any] = {"sign_vs_v5": exact_binomial_sign_test(gini[win], gini[v5]),
                             "sign_vs_tabm": exact_binomial_sign_test(gini[win], gini[tabm]),
                             "weekly_gini": {k: [round(float(v), 6) for v in gini[k]] for k in (v5, tabm, win)}}
        if iters > 0:
            t["bootstrap_winner_minus_v5"] = benchmark._bootstrap_stability_diff(y, scores[win], scores[v5], week, mature, n_boot=iters, seed=42)
        out["tracks"][track] = t
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix-dir", type=Path, default=REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1")
    p.add_argument("--data-lock", type=Path, default=REPO_ROOT / "DATA_LOCK.json")
    p.add_argument("--e04-audit", type=Path, default=REPO_ROOT / "reports" / "experiments" / "e04_tabm_audit.json")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / V5 / "ensemble")
    p.add_argument("--report-dir", type=Path, default=REPO_ROOT / "reports" / "experiments")
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    args = p.parse_args()
    t0 = time.monotonic()

    prov = verify_inputs(args)
    d = load_frames(args)
    tr, va = d["train_stop"], d["validation"]
    prov["dual_provenance"] = dual_provenance(args, tr["v5"])
    print(f"[1/6] inputs verified (SAFE-01, {len(prov['pinned_inputs'])} pins, dual provenance max|d|={prov['dual_provenance']['max_abs_delta']:.2e})")

    # ---- fit 4 methods x 2 tracks on TRAIN_STOP ----
    ens: dict[str, HeterogeneousEnsemble] = {}
    cand: dict[str, dict[str, Any]] = {}
    sc_stop: dict[str, np.ndarray] = {}
    sc_val: dict[str, np.ndarray] = {}
    for track, key in TRACKS.items():
        for m in METHODS:
            name = f"{track}_{m}"
            ens[name] = HeterogeneousEnsemble(m).fit(tr["v5"], tr[key], tr["y"])
            sc_stop[name] = ens[name].predict_proba(tr["v5"], tr[key])
            sc_val[name] = ens[name].predict_proba(va["v5"], va[key])
            cand[name] = {"track": track, "method": m, "train_stop": metrics(tr["y"], sc_stop[name]), "validation": metrics(va["y"], sc_val[name])}
    platt_v5 = ProbabilityCalibrator("platt").fit(tr["v5"], tr["y"])
    base_stop = {"v5_clean": tr["v5"], "v5_platt": platt_v5.predict_proba(tr["v5"]), "tabm_3seed_avg": tr["tabm_3seed_avg"], "tabm_seed42": tr["tabm_seed42"]}
    base_val = {"v5_clean": va["v5"], "v5_platt": platt_v5.predict_proba(va["v5"]), "tabm_3seed_avg": va["tabm_3seed_avg"], "tabm_seed42": va["tabm_seed42"]}
    baselines = {k: {"train_stop": metrics(tr["y"], base_stop[k]), "validation": metrics(va["y"], base_val[k])} for k in base_stop}

    winners: dict[str, str] = {}  # lowest TRAIN_STOP Log-Loss, ROC-AUC tie-break
    for track in TRACKS:
        winners[track] = min((f"{track}_{m}" for m in METHODS), key=lambda n: (cand[n]["train_stop"]["log_loss"], -cand[n]["train_stop"]["roc_auc"]))
    print(f"[2/6] fitted 8 ensembles; winners: {winners}")

    # ---- DeLong (VALIDATION) ----
    delong: dict[str, dict[str, Any]] = {}
    for name in cand:
        tkey = TRACKS[cand[name]["track"]]
        delong[name] = {"vs_v5_clean": benchmark.delong_paired_test(va["y"], sc_val[name], va["v5"]),
                        f"vs_{tkey}": benchmark.delong_paired_test(va["y"], sc_val[name], va[tkey])}
    pairs = {f"{t}_winner_vs_v5_clean": delong[winners[t]]["vs_v5_clean"]["p_value"] for t in TRACKS}
    pairs |= {f"{t}_winner_vs_{TRACKS[t]}": delong[winners[t]][f"vs_{TRACKS[t]}"]["p_value"] for t in TRACKS}
    holm = holm_bonferroni_correction(pairs)
    print(f"[3/6] DeLong x{2 * len(cand)}, Holm on 4 pairs: {[(k, v['p_adj']) for k, v in holm.items()]}")

    # ---- weekly stability + bootstrap (2 main pairs) ----
    wk_scores = {"v5_clean": va["v5"], "tabm_3seed_avg": va["tabm_3seed_avg"], "tabm_seed42": va["tabm_seed42"],
                 **{winners[t]: sc_val[winners[t]] for t in TRACKS}}
    pairs_wk = {t: {"winner": winners[t], "v5": "v5_clean", "tabm": TRACKS[t]} for t in TRACKS}
    weekly = weekly_analysis(va["y"], va["date"], wk_scores, pairs_wk, args.bootstrap_iters)
    print(f"[4/6] weekly stability on {weekly['n_weeks']} mature weeks, bootstrap {args.bootstrap_iters}x2")

    # ---- calibration (monthly PD gap) + diversity ----
    pd_models = {"v5_clean": va["v5"], "v5_platt": base_val["v5_platt"], **{w: sc_val[w] for w in winners.values()}}
    monthly = [m for m in compute_monthly_calibration_summary(va["y"], pd_models, va["date"]) if m["month"] in MATURE_MONTHS]
    diversity = compute_diversity_diagnostics(tr["y"], tr["v5"], tr["tabm_3seed_avg"])

    print("[5/6] calibration + diversity done; writing artifacts")
    # ---- artifacts ----
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    all_params = {n: e.to_dict() for n, e in ens.items()}
    (out_dir / "ensemble_params.json").write_text(json.dumps({"spec_id": SPEC_ID, "fit_split": "train_stop", "ensembles": all_params}, indent=2, sort_keys=True), encoding="utf-8")
    pred_files: dict[str, str] = {}
    for track, name in winners.items():
        for sp, dd, sc in (("train_stop", tr, sc_stop), ("validation", va, sc_val)):
            fn = f"predictions_{sp}_ensemble_{name}.parquet"
            pd.DataFrame({"case_id": dd["case_id"], "date_decision": dd["date"], "y_true": dd["y"], "y_score": sc[name]}).to_parquet(out_dir / fn, index=False)
            pred_files[fn] = sha256(out_dir / fn)
    t1 = winners["track1"]
    selected = {"spec_id": SPEC_ID, "selected": t1, "track": "track1 (tabm_3seed_avg)", "method": cand[t1]["method"],
                "selection_rule": "lowest TRAIN_STOP Log-Loss per track (TRAIN_STOP ROC-AUC tie-break); VALIDATION never used for selection",
                "track_winners": winners, "ensemble": all_params[t1], "inputs": {k["path"]: k["sha256"] for k in prov["pinned_inputs"]},
                "tabm_seeds": d["seeds"], "prediction_files": pred_files, "promotion": "NONE: serving pointer unchanged pending Codex acceptance"}
    (out_dir / "selected_ensemble.json").write_text(json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8")

    # ---- acceptance criteria ----
    def stab(n: str) -> float:
        return weekly["block"]["models"][n]["stability"]

    def mean_gini(n: str) -> float:
        return weekly["block"]["models"][n]["mean_gini"]

    ac: dict[str, bool] = {"AC-E05-01 SAFE-01 + 10 SHA pins + dual provenance": True}  # verify_inputs/dual_provenance fail-closed above
    ac["AC-E05-02 1:1 keys, selected_variant.json dynamic, fit on TRAIN_STOP, winner = min TRAIN_STOP LogLoss"] = all(
        cand[winners[t]]["train_stop"]["log_loss"] == min(cand[f"{t}_{m}"]["train_stop"]["log_loss"] for m in METHODS) for t in TRACKS)
    ok03 = True
    for n, e in ens.items():
        for sc in (sc_stop[n], sc_val[n]):
            ok03 &= bool(np.isfinite(sc).all() and sc.min() >= PROB_MIN and sc.max() <= PROB_MAX)
        if e.method == "logit_stack":
            ok03 &= e.params["beta_gbdt"] > 0 and e.params["beta_dl"] > 0
        else:
            ok03 &= e.calibrator.params["A"] > 0
        if e.method == "prob_blend":
            ok03 &= 0.0 <= e.params["w"] <= 1.0
        if e.method == "ecdf_rank":
            ok03 &= len(e.params["ecdf_knots"]["gbdt"]) == 1001 and e.params["w_rank"] in set(W_GRID.tolist())
    ac["AC-E05-03 monotone params, clipping, 1001-knot ECDF + 101-point grid"] = bool(ok03)
    ac["AC-E05-04 4 paired DeLong, Holm-Bonferroni p_adj < 0.01"] = all(v["p_adj"] < 0.01 for v in holm.values())
    w1 = weekly["tracks"]["track1"]
    ac["AC-E05-05 T1 winner: mean Gini > V5 & TabM, sign test p<0.05 vs V5, stability > TabM"] = bool(
        mean_gini(t1) > mean_gini("v5_clean") and mean_gini(t1) > mean_gini("tabm_3seed_avg") and w1["sign_vs_v5"]["p_value"] < 0.05
        and stab(t1) > stab("tabm_3seed_avg"))
    v = cand[t1]["validation"]
    gaps_ok = all(abs(m["models"][t1]["gap_pct"]) < abs(m["models"]["v5_clean"]["gap_pct"]) for m in monthly) and len(monthly) == 3
    ac["AC-E05-06 T1 winner Brier/LogLoss/ECE < both components and < V5+Platt, monthly PD gap < V5 raw"] = bool(
        all(v[k] < baselines[b]["validation"][k] for k in ("brier", "log_loss", "ece") for b in ("v5_clean", "tabm_3seed_avg"))
        and all(v[k] < PLATT_E02_BENCH[k] for k in PLATT_E02_BENCH) and gaps_ok)
    peak_gb = get_peak_working_set_bytes() / 1024**3
    runtime = time.monotonic() - t0
    ac["AC-E05-07 JSON-only artifacts, runtime < 180 s, peak RAM < 2.0 GB"] = bool(
        runtime < 180 and peak_gb < 2.0 and not list(out_dir.glob("*.pkl")))
    ac["AC-E05-08 unit tests"] = None  # evidenced by pytest (tests/unit/test_ensemble.py, test_calibration.py, test_tabm.py), not by this script

    report = {"spec_id": SPEC_ID, "timestamp_utc": datetime.now(timezone.utc).isoformat(), "provenance": prov, "tabm": {k: d[k] for k in ("selected_variant", "seeds", "representative_seed")},
              "baselines": baselines, "candidates": cand, "winners": winners, "delong_vs_components": delong, "holm_bonferroni": holm,
              "weekly_stability": weekly, "monthly_pd_gap": monthly, "diversity_train_stop": diversity,
              "winner_params": {t: all_params[w] for t, w in winners.items()}, "artifacts_sha256": pred_files |
              {f: sha256(out_dir / f) for f in ("ensemble_params.json", "selected_ensemble.json")},
              "resources": {"runtime_seconds": round(runtime, 1), "peak_ram_gb": round(peak_gb, 3)},
              "acceptance": ac}
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "e05_ensemble_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.report_dir / "e05_ensemble_audit.md").write_text(render_markdown(report), encoding="utf-8")
    for k, ok in ac.items():
        print(f"  {'PASS' if ok else ('SKIP' if ok is None else 'FAIL')}  {k}")
    print(f"[6/6] done in {runtime:.1f}s, peak RAM {peak_gb:.2f} GB -> {args.report_dir / 'e05_ensemble_audit.md'}")
    return 0 if all(v is not False for v in ac.values()) else 1


# ---------------------------------------------------------------------------------------------------------------------
def render_markdown(r: dict[str, Any]) -> str:
    c, b, w, wk = r["candidates"], r["baselines"], r["winners"], r["weekly_stability"]
    t1, t2 = w["track1"], w["track2"]
    sm = wk["block"]["models"]
    f = lambda x: f"{x:.6f}"  # noqa: E731
    L = [f"# E05 — Ensemble LightGBM V5 Clean + TabM-mini+PLE (`{r['spec_id']}`)", "",
         f"- Thời điểm: `{r['timestamp_utc']}` | Dữ liệu: `{r['provenance']['data_lock_release']}` | `test_rows = {r['provenance']['test_rows']}` (SAFE-01)",
         f"- Biến thể TabM đọc từ `selected_variant.json`: **{r['tabm']['selected_variant']}**, seeds {r['tabm']['seeds']} (Track 2 = seed {r['tabm']['representative_seed']})",
         f"- Chạy **{r['resources']['runtime_seconds']} s**, peak RAM **{r['resources']['peak_ram_gb']} GB**", "",
         "## 1. Provenance (AC-E05-01)", "",
         f"Xác minh Kép: tái chấm `X_train_stop_v2` bằng `model_clean_3way.txt` → max|Δ| = `{r['provenance']['dual_provenance']['max_abs_delta']:.2e}` (≤ 1e-12), {r['provenance']['dual_provenance']['rows']:,} dòng.", "",
         "| Tệp | SHA-256 | Nguồn đối chiếu |", "| --- | --- | --- |"]
    L += [f"| `{k['path']}` | `{k['sha256']}` | {k['source']} |" for k in r["provenance"]["pinned_inputs"]]
    L += ["", "> Hiệu đính: SHA ghim của Bảng §3.1 trong bản kế hoạch gốc sai ở vocabulary và 6 tệp TabM; chương trình dùng giá trị khớp nguồn đối chiếu "
          "(`matrix_manifest.json`, `e04_tabm_audit.json`) — xem Errata trong `docs/plans/plan_e05_heterogeneous_ensemble.md`.", "",
          "## 2. Kết quả (TRAIN_STOP dùng để fit/chọn; VALIDATION chỉ để kiểm toán)", "",
          "| Mô hình | TS AUC | TS LogLoss | VAL AUC | VAL PR-AUC | VAL LogLoss | VAL Brier | VAL ECE |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, m in list(b.items()) + list(c.items()):
        mark = " ✔" if name in w.values() else ""
        L.append(f"| {name}{mark} | {f(m['train_stop']['roc_auc'])} | {f(m['train_stop']['log_loss'])} | {f(m['validation']['roc_auc'])} | "
                 f"{f(m['validation']['pr_auc'])} | {f(m['validation']['log_loss'])} | {f(m['validation']['brier'])} | {f(m['validation']['ece'])} |")
    L += ["", f"Quy tắc chọn: `TRAIN_STOP` Log-Loss nhỏ nhất mỗi Track (phá hòa bằng AUC). **Track 1: `{t1}`; Track 2: `{t2}`.** `selected_ensemble.json` = Track 1.", "",
          "## 3. DeLong ghép đôi trên VALIDATION + Holm–Bonferroni (AC-E05-04)", "",
          "| Cặp | ΔAUC | z | p thô | p hiệu chỉnh | Bác bỏ H0 (α=0.05) |", "| --- | ---: | ---: | ---: | ---: | :---: |"]
    pair_src = {"track1_winner_vs_v5_clean": (t1, "vs_v5_clean"), "track1_winner_vs_tabm_3seed_avg": (t1, "vs_tabm_3seed_avg"),
                "track2_winner_vs_v5_clean": (t2, "vs_v5_clean"), "track2_winner_vs_tabm_seed42": (t2, "vs_tabm_seed42")}
    for k, h in r["holm_bonferroni"].items():
        dl = r["delong_vs_components"][pair_src[k][0]][pair_src[k][1]]
        L.append(f"| {k} | {dl['auc_diff']:+.6f} | {dl['z_score']:+.2f} | {h['p_raw']:.3g} | {h['p_adj']:.3g} | {'có' if h['reject'] else 'không'} |")
    L += ["", "## 4. Ổn định theo tuần (AC-E05-05)", "",
          f"{wk['n_weeks']} tuần trưởng thành (`date_decision < 2020-04-01`, `month_rows >= 10000`). Công thức: `mean(gini) + 88*min(0, slope) - 0.5*std(resid)`.", "",
          "| Mô hình | Mean Gini | Slope | Composite Stability |", "| --- | ---: | ---: | ---: |"]
    L += [f"| {n} | {m['mean_gini']:.4f} | {m['slope']:+.6f} | {m['stability']:.4f} |" for n, m in sm.items()]
    for tname, t in wk["tracks"].items():
        s5, st = t["sign_vs_v5"], t["sign_vs_tabm"]
        L += ["", f"**{tname}** — thắng V5: {s5['wins']}/{s5['n_weeks']} tuần (thua {s5['losses']}, hòa {s5['ties']}), Exact Binomial two-sided p = {s5['p_value']:.3g}; "
              f"thắng TabM cùng Track: {st['wins']}/{st['n_weeks']} (p = {st['p_value']:.3g})."]
        if "bootstrap_winner_minus_v5" in t:
            bs = t["bootstrap_winner_minus_v5"]
            L.append(f"Bootstrap {bs['iterations']} vòng (seed {bs['seed']}) ΔStability(winner − V5): mean {bs['mean_diff']:+.4f}, 95% CI [{bs['ci_95_low']:+.4f}, {bs['ci_95_high']:+.4f}].")
    s_w, s_v5, s_tb = sm[t1]["stability"], sm["v5_clean"]["stability"], sm["tabm_3seed_avg"]["stability"]
    ci = wk["tracks"]["track1"].get("bootstrap_winner_minus_v5")
    L += ["", "### Nhận định trung thực về trade-off Composite Stability", "",
          f"- Mean Gini: winner **{sm[t1]['mean_gini']:.4f}** vs V5 {sm['v5_clean']['mean_gini']:.4f} vs TabM {sm['tabm_3seed_avg']['mean_gini']:.4f}; "
          f"slope winner {sm[t1]['slope']:+.6f} vs V5 {sm['v5_clean']['slope']:+.6f}.",
          f"- Composite Stability: winner **{s_w:.4f}** vs V5 **{s_v5:.4f}** vs TabM {s_tb:.4f}. "
          + ("Winner **vượt** V5 Clean." if s_w > s_v5 else "Winner **KHÔNG vượt** V5 Clean: đây là kết quả âm tính/trade-off trên chỉ số heuristic `88×slope` (mức tăng Gini ở các tuần đầu lớn hơn ở các tuần cuối làm độ dốc âm hơn).")
          + (f" CI 95% của ΔStability = [{ci['ci_95_low']:+.4f}, {ci['ci_95_high']:+.4f}]" + (" (không nằm hoàn toàn trên 0)." if ci['ci_95_low'] <= 0 else " (nằm trên 0).") if ci else ""),
          "- Khuyến nghị: **không tự động thay V5 Clean trên API serving**; quyết định thăng hạng thuộc hội đồng sau nghiệm thu độc lập của Codex.", "",
          "## 5. Hiệu chuẩn (AC-E05-06)", "",
          f"Mốc E02 `V5 Clean + Platt` (VALIDATION): Brier {PLATT_E02_BENCH['brier']}, LogLoss {PLATT_E02_BENCH['log_loss']}, ECE {PLATT_E02_BENCH['ece']}. Độ lệch PD trung bình theo tháng (%):", "",
          "| Tháng | Tỉ lệ vỡ nợ thực | " + " | ".join(monthly_names(r)) + " |", "| --- | ---: | " + " | ".join("---:" for _ in monthly_names(r)) + " |"]
    for m in r["monthly_pd_gap"]:
        L.append(f"| {m['month']} | {m['actual_default_rate']:.4f} | " + " | ".join(f"{m['models'][n]['gap_pct']:+.2f}" for n in monthly_names(r)) + " |")
    L += ["", f"`ecdf_rank` là đối chứng Rank-Only; ECE VALIDATION {f(c['track1_ecdf_rank']['validation']['ece'])} so với winner {f(c[t1]['validation']['ece'])} cho thấy ép phân phối đều của rank làm giảm hiệu chuẩn.", "",
          "## 6. Đa dạng giữa hai họ mô hình (TRAIN_STOP, V5 vs TabM 3-seed)", "", "| Chỉ số | Giá trị |", "| --- | ---: |"]
    L += [f"| {k} | {v:.4f} |" for k, v in r["diversity_train_stop"].items()]
    L += ["", "## 7. Khai báo hậu kiểm (Confirmatory Post-Hoc Audit)", "",
          "Mọi tham số kết hợp (w, β₀, β₁, β₂, A, B, mốc ECDF) khớp 100% trên `TRAIN_STOP`; `TEST` không được đọc (SAFE-01). `VALIDATION` đã được probe trong bước thiết kế đặc tả và "
          "`TRAIN_STOP` đã dùng lần thứ 4 (early-stop V5, early-stop E04, chọn biến thể E04, fit meta-learner E05), nên tiêu chí được phát biểu theo ưu thế tương đối, không theo ngưỡng số hậu nghiệm. "
          "Meta-learner có ≤ 3 tham số trên 241,856 mẫu nên nguy cơ quá khớp tham số là nhỏ.", "",
          "## 8. Tiêu chí nghiệm thu", "", "| Tiêu chí | Kết quả |", "| --- | :---: |"]
    L += [f"| {k} | {'PASS' if v else ('chạy bằng pytest' if v is None else 'FAIL')} |" for k, v in r["acceptance"].items()]
    L += ["", "## 9. Artifacts (SHA-256)", ""] + [f"- `{k}`: `{v}`" for k, v in r["artifacts_sha256"].items()]
    return "\n".join(L) + "\n"


def monthly_names(r: dict[str, Any]) -> list[str]:
    return list(r["monthly_pd_gap"][0]["models"])


if __name__ == "__main__":
    raise SystemExit(main())
