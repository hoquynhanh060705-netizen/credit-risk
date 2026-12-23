"""E01 (SPEC-E01-CATBOOST-V1): CatBoost + time-decay ablation on the 134 W4 rev1 features.

    .venv\\Scripts\\python.exe scripts/experiments/run_e01_catboost.py --smoke-test   # 10,000 rows, 30 trees, < 15 s, writes .tmp/e01_smoke
    .venv\\Scripts\\python.exe scripts/experiments/run_e01_catboost.py                # full: 3 x cb_uniform + cb_decay_6m + cb_decay_3m

Fit = TRAIN_FIT (optionally time-decay weighted); early stopping and variant selection = TRAIN_STOP (never weighted);
VALIDATION is a confirmatory audit; TEST is never read (SAFE-01). Fail-closed on any SHA-256 / key-alignment mismatch.
Artifacts: models/challenger_v5/catboost/, reports/experiments/e01_catboost_audit.{md,json}.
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

import run_e05_ensemble as e05  # noqa: E402  (PINNED SHA-256 of V5/TabM predictions, metrics(), weekly_analysis(), sha256())
from credit_risk.gold.pit_scanner import get_peak_working_set_bytes  # noqa: E402
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models.catboost_e01 import (  # noqa: E402
    CATBOOST_PARAMS,
    MISSING_TOKEN,
    SPEC_ID,
    VALUE_PREFIX,
    compute_time_decay_weights,
    kish_effective_sample_size,
    load_catboost_relative,
    make_pool,
    prepare_catboost_frame,
    save_catboost_relative,
    train_catboost_variant,
)
from credit_risk.models.ensemble import compute_diversity_diagnostics, holm_bonferroni_correction  # noqa: E402

V5, TABM, OUT = "models/challenger_v5/", "models/challenger_v5/tabm/", "models/challenger_v5/catboost"
SMOKE_OUT = ".tmp/e01_smoke"  # gitignored; relative so CatBoost only ever sees ASCII paths
E01_SPEC = "docs/plans/plan_e01_catboost_w4_rev1.md"
E03_SPEC = "docs/plans/plan_e03_grand_ensemble.md"
E03_SPEC_SHA256 = "1ae688030266735bb7986a32abfe7f5a1ca43c03556ede00d04b7d2e62b4a0b1"  # pre-registration lock (written before any E01 run)
VARIANTS = {"cb_uniform": (None, (42, 43, 44)), "cb_decay_6m": (6.0, (42,)), "cb_decay_3m": (3.0, (42,))}  # name -> (half-life months, seeds)
SMOKE_ROWS, SMOKE_TREES, GB = 10_000, 30, 1024**3


def fail(msg: str) -> None:
    raise SystemExit(f"E01 FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------------------------------------------------
def verify_and_load(args: argparse.Namespace) -> dict[str, Any]:
    """AC-E01-01/02: SAFE-01, DATA_LOCK, matrix SHA-256 (full only), V5/TabM prediction pins; returns prepared frames."""
    if e05.sha256(REPO_ROOT / E03_SPEC) != E03_SPEC_SHA256:
        fail(f"{E03_SPEC} changed after pre-registration (SHA-256 mismatch)")
    lock = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))["gold_rev1"]
    mdir = args.matrix_dir
    manifest = json.loads((mdir / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        fail(f"SAFE-01: matrix_manifest test_rows={manifest.get('test_rows')} != 0")
    if manifest["gold_release_id"] != lock["release_id"] or manifest["gold_manifest_sha256"] != lock["manifest_sha256"]:
        fail("matrix_manifest does not match DATA_LOCK.json gold_rev1")
    parquet_pins = {k: v for k, v in e05.PINNED.items() if k.endswith(".parquet")}
    if not args.smoke_test:
        for name, meta in manifest["files"].items():
            if e05.sha256(mdir / name) != meta["sha256"]:
                fail(f"matrix file {name} SHA-256 differs from matrix_manifest.json")
        if e05.sha256(mdir / manifest["categorical_vocabulary_file"]) != manifest["categorical_vocabulary_file_sha256"]:
            fail("vocabulary SHA-256 differs from matrix_manifest.json")
        for rel, pin in parquet_pins.items():
            if e05.sha256(REPO_ROOT / rel) != pin:
                fail(f"{rel}: SHA-256 differs from the pinned value")
    vocab = json.loads((mdir / manifest["categorical_vocabulary_file"]).read_text(encoding="utf-8"))

    sel = json.loads((REPO_ROOT / TABM / "selected_variant.json").read_text(encoding="utf-8"))
    tabm_seeds = sorted(int(s) for s in sel["runs"])
    tabm_files = {(sp, s): TABM + sel["runs"][str(s)]["prediction_files"][sp] for sp in ("train_stop", "validation") for s in tabm_seeds}
    if any(f not in parquet_pins for f in tabm_files.values()):
        fail("selected_variant.json references TabM prediction files that are not SHA-pinned")

    def head(path: Path) -> pd.DataFrame:
        if args.smoke_test:
            return next(pq.ParquetFile(path).iter_batches(batch_size=SMOKE_ROWS)).to_pandas().iloc[:SMOKE_ROWS]
        return pd.read_parquet(path)

    data: dict[str, Any] = {"vocab": vocab, "manifest": manifest, "tabm_seeds": tabm_seeds}
    for sp in ("train_fit", "train_stop", "validation"):
        x, y = head(mdir / f"X_{sp}_v2.parquet"), head(mdir / f"y_{sp}_v2.parquet")
        if not np.array_equal(x["case_id"].to_numpy(), y["case_id"].to_numpy()):
            fail(f"{sp}: X and y case_id differ")
        x = x.drop(columns=["case_id"])
        if x.shape[1] != manifest["feature_count"] or not set(vocab) <= set(x.columns):
            fail(f"{sp}: expected {manifest['feature_count']} predictors including the {len(vocab)} categorical columns")
        d = {"frame": prepare_catboost_frame(x, vocab), "y": y["target"].to_numpy(dtype=np.int32), "case_id": y["case_id"].to_numpy(),
             "date": y["date_decision"].astype(str).to_numpy()}
        del x
        if sp != "train_fit":  # 1:1 with the pinned V5 predictions (+ TabM seeds for the diversity block)
            refs = {"v5": pd.read_parquet(REPO_ROOT / V5 / f"predictions_{sp}_clean_3way.parquet")}
            refs |= {f"tabm{s}": pd.read_parquet(REPO_ROOT / tabm_files[(sp, s)]) for s in tabm_seeds}
            n = len(d["y"])
            for key, r in refs.items():
                r = r.iloc[:n]
                if not (np.array_equal(r["case_id"].to_numpy(), d["case_id"]) and np.array_equal(r["y_true"].to_numpy(), d["y"])
                        and np.array_equal(r["date_decision"].astype(str).to_numpy(), d["date"])):
                    fail(f"{sp}/{key}: case_id / y_true / date_decision not 1:1 with y_{sp}_v2.parquet")
            d["v5"] = refs["v5"]["y_score"].to_numpy()[:n]
            d["tabm_3seed_avg"] = np.column_stack([refs[f"tabm{s}"]["y_score"].to_numpy()[:n] for s in tabm_seeds]).mean(axis=1)
        data[sp] = d
    # AC-E01-02: only 'v:<known value>' or '__MISSING__' strings, nothing else, no NaN in the categorical columns
    ok02 = all(set(data[sp]["frame"][c].unique()) <= {VALUE_PREFIX + str(v) for v in vocab[c]} | {MISSING_TOKEN}
               and data[sp]["frame"][c].notna().all() for sp in ("train_fit", "train_stop", "validation") for c in vocab)
    ok02 &= set(data["train_fit"]["frame"]["housing_type"].unique()) == {MISSING_TOKEN} if "housing_type" in vocab and not vocab["housing_type"] else True
    data["ac02"] = bool(ok02)
    return data


# ---------------------------------------------------------------------------------------------------------------------
def weight_stats(dates: np.ndarray, half_life: float | None) -> tuple[np.ndarray, dict[str, Any]]:
    w = compute_time_decay_weights(dates, half_life)
    per_date = pd.Series(w).groupby(pd.to_datetime(pd.Series(dates)).to_numpy()).first().sort_index()
    increasing = bool((per_date.diff().dropna() > 0).all()) if half_life else bool(np.all(w == 1.0))
    return w, {"half_life_months": half_life, "lambda_per_month": float(np.log(2) / half_life) if half_life else 0.0,
               "mean": float(w.mean()), "min": float(w.min()), "max": float(w.max()), "n_eff": kish_effective_sample_size(w),
               "n": len(w), "strictly_increasing_with_recency": increasing, "mean_is_one": abs(float(w.mean()) - 1.0) <= 1e-12}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--matrix-dir", type=Path, default=REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1")
    p.add_argument("--bootstrap-iters", type=int, default=1000)
    args = p.parse_args()
    smoke = args.smoke_test
    if smoke:
        args.bootstrap_iters = 0
    t0 = time.monotonic()
    out_rel = SMOKE_OUT if smoke else OUT
    out_dir = REPO_ROOT / out_rel
    report_dir = out_dir if smoke else REPO_ROOT / "reports" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    overrides = {"iterations": SMOKE_TREES} if smoke else {}

    d = verify_and_load(args)
    vocab, fit, stop, val = d["vocab"], d["train_fit"], d["train_stop"], d["validation"]
    print(f"[1/6] inputs verified (SAFE-01, mode={'smoke' if smoke else 'full'}, rows fit/stop/val = {len(fit['y']):,}/{len(stop['y']):,}/{len(val['y']):,}), "
          f"peak={get_peak_working_set_bytes() / GB:.2f} GB", flush=True)

    train_pool = make_pool(fit["frame"], vocab, fit["y"])  # built once, re-weighted per variant
    stop_pool = make_pool(stop["frame"], vocab, stop["y"])  # unweighted: represents the future distribution
    val_pool = make_pool(val["frame"], vocab)
    del fit["frame"], stop["frame"], val["frame"]

    runs: dict[str, dict[str, Any]] = {}
    weights_info: dict[str, Any] = {}
    roundtrip_ok = True
    for name, (half_life, seeds) in VARIANTS.items():
        w, weights_info[name] = weight_stats(fit["date"], half_life)
        train_pool.set_weight(w)
        print(f"  {name}: N_eff={weights_info[name]['n_eff']:,.0f}, w in [{w.min():.3f}, {w.max():.3f}]", flush=True)
        for seed in seeds:
            tag = f"{name}_seed{seed}"
            t_run = time.monotonic()
            model = train_catboost_variant(train_pool, stop_pool, seed, **overrides)
            s_stop, s_val = model.predict_proba(stop_pool)[:, 1], model.predict_proba(val_pool)[:, 1]
            rel = f"{out_rel}/catboost_{tag}.cbm"
            save_catboost_relative(model, REPO_ROOT, rel)
            delta = float(np.max(np.abs(load_catboost_relative(REPO_ROOT, rel).predict_proba(val_pool)[:, 1] - s_val)))
            roundtrip_ok &= delta <= 1e-12
            runs[tag] = {"variant": name, "seed": seed, "best_iteration": int(model.get_best_iteration()), "n_trees": int(model.tree_count_),
                         "seconds": round(time.monotonic() - t_run, 1), "cbm_roundtrip_max_abs_delta": delta, "model_file": f"catboost_{tag}.cbm",
                         "scores": {"train_stop": s_stop, "validation": s_val},
                         "metrics": {"train_stop": e05.metrics(stop["y"], s_stop), "validation": e05.metrics(val["y"], s_val)}}
            print(f"    {tag}: trees={runs[tag]['n_trees']} stop_auc={runs[tag]['metrics']['train_stop']['roc_auc']:.6f} "
                  f"val_auc={runs[tag]['metrics']['validation']['roc_auc']:.6f} {runs[tag]['seconds']}s peak={get_peak_working_set_bytes() / GB:.2f} GB", flush=True)
            del model
    # 3-seed probability average of cb_uniform (E03 input when cb_uniform wins)
    uni = [runs[f"cb_uniform_seed{s}"] for s in VARIANTS["cb_uniform"][1]]
    avg = {sp: np.mean([r["scores"][sp] for r in uni], axis=0) for sp in ("train_stop", "validation")}
    avg_metrics = {sp: e05.metrics((stop if sp == "train_stop" else val)["y"], avg[sp]) for sp in avg}

    # ---- selection on TRAIN_STOP: ROC-AUC, tie-break Log-Loss; cb_uniform represented by seed 42 ----
    rep = {name: runs[f"{name}_seed42"] for name in VARIANTS}
    winner = max(rep, key=lambda n: (rep[n]["metrics"]["train_stop"]["roc_auc"], -rep[n]["metrics"]["train_stop"]["log_loss"]))
    e03_name = "cb_uniform_3seed_avg" if winner == "cb_uniform" else f"{winner}_seed42"
    e03_scores = avg if winner == "cb_uniform" else rep[winner]["scores"]
    print(f"[2/6] 5 runs done; winner (TRAIN_STOP ROC-AUC, seed 42) = {winner}; E03 input = {e03_name}", flush=True)

    # ---- predictions parquet + selected_catboost.json ----
    def write_pred(fname: str, sp: str, score: np.ndarray) -> str:
        dd = stop if sp == "train_stop" else val
        pd.DataFrame({"case_id": dd["case_id"], "date_decision": dd["date"], "y_true": dd["y"], "y_score": score}).to_parquet(out_dir / fname, index=False)
        return fname
    pred_files: dict[str, dict[str, str]] = {}
    for tag, r in runs.items():
        pred_files[tag] = {sp: write_pred(f"predictions_{sp}_{tag}.parquet", sp, r["scores"][sp]) for sp in ("train_stop", "validation")}
    pred_files["cb_uniform_3seed_avg"] = {sp: write_pred(f"predictions_{sp}_cb_uniform_3seed_avg.parquet", sp, avg[sp]) for sp in avg}

    # ---- DeLong on VALIDATION + Holm (3 pairs) ----
    yv = val["y"]
    delong = {"cb_decay_6m_vs_cb_uniform": benchmark.delong_paired_test(yv, rep["cb_decay_6m"]["scores"]["validation"], rep["cb_uniform"]["scores"]["validation"]),
              "cb_decay_3m_vs_cb_uniform": benchmark.delong_paired_test(yv, rep["cb_decay_3m"]["scores"]["validation"], rep["cb_uniform"]["scores"]["validation"]),
              "winner_vs_v5_clean": benchmark.delong_paired_test(yv, rep[winner]["scores"]["validation"], val["v5"])}
    holm = holm_bonferroni_correction({k: v["p_value"] for k, v in delong.items()})
    print(f"[3/6] DeLong x3 + Holm: {[(k, round(v['p_adj'], 4)) for k, v in holm.items()]}", flush=True)

    # ---- weekly stability (13 mature weeks) + sign test + bootstrap vs V5 Clean ----
    wk_scores = {"v5_clean": val["v5"], "tabm_3seed_avg": val["tabm_3seed_avg"], winner: rep[winner]["scores"]["validation"], "cb_uniform_3seed_avg": avg["validation"]}
    weekly = e05.weekly_analysis(yv, val["date"], wk_scores, {"main": {"winner": winner, "v5": "v5_clean", "tabm": "tabm_3seed_avg"}}, args.bootstrap_iters)
    print(f"[4/6] weekly stability: {weekly['n_weeks']} mature weeks, bootstrap {args.bootstrap_iters}", flush=True)

    # ---- diversity (E03 input score vs V5 / TabM 3-seed) ----
    diversity = {sp: {"catboost_vs_v5": compute_diversity_diagnostics(dd["y"], dd["v5"], e03_scores[sp]),
                      "catboost_vs_tabm_3seed": compute_diversity_diagnostics(dd["y"], dd["tabm_3seed_avg"], e03_scores[sp]),
                      "v5_vs_tabm_3seed": compute_diversity_diagnostics(dd["y"], dd["v5"], dd["tabm_3seed_avg"])}
                 for sp, dd in (("train_stop", stop), ("validation", val))}
    baselines = {"v5_clean": {sp: e05.metrics(dd["y"], dd["v5"]) for sp, dd in (("train_stop", stop), ("validation", val))},
                 "tabm_3seed_avg": {sp: e05.metrics(dd["y"], dd["tabm_3seed_avg"]) for sp, dd in (("train_stop", stop), ("validation", val))}}
    print("[5/6] diversity done; writing artifacts", flush=True)

    summary = {}
    for name, (_, seeds) in VARIANTS.items():
        rs = [runs[f"{name}_seed{s}"] for s in seeds]
        summary[name] = {"n_seeds": len(rs), **{f"{sp}_{k}": {"mean": float(np.mean([r["metrics"][sp][k] for r in rs])),
                                                          "std": float(np.std([r["metrics"][sp][k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0}
                                                for sp in ("train_stop", "validation") for k in ("roc_auc", "log_loss")},
                         "best_iteration": [r["best_iteration"] for r in rs]}
    selected = {"spec_id": SPEC_ID, "mode": "smoke" if smoke else "full", "selected_variant": winner, "representative_seed": 42,
                "selection_rule": "highest TRAIN_STOP ROC-AUC (tie-break lowest TRAIN_STOP Log-Loss); cb_uniform represented by seed 42; VALIDATION never used for selection",
                "model_file": rep[winner]["model_file"], "prediction_files": pred_files[f"{winner}_seed42"],
                "e03_input_name": e03_name, "e03_input_prediction_files": pred_files[e03_name], "hyperparameters": CATBOOST_PARAMS | overrides,
                "e03_spec_sha256": E03_SPEC_SHA256, "promotion": "NONE: serving pointer unchanged pending Codex acceptance",
                "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "selected_catboost.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    peak_gb, runtime = get_peak_working_set_bytes() / GB, time.monotonic() - t0
    ac: dict[str, bool | None] = {
        "AC-E01-01 SAFE-01 test_rows == 0, DATA_LOCK/matrix/prediction SHA-256" + (" (smoke: sweep skipped)" if smoke else ""): True,
        "AC-E01-02 categorical mapping from TRAIN_FIT vocabulary, housing_type -> __MISSING__, no NaN": d["ac02"],
        "AC-E01-03 weights strictly monotone, mean == 1 (1e-12), N_eff reported": all(w["strictly_increasing_with_recency"] and w["mean_is_one"] for w in weights_info.values()),
        "AC-E01-04 1:1 keys with V5, .cbm round-trip max|dp| <= 1e-12 (relative ASCII path)": bool(roundtrip_ok),
        "AC-E01-05 ablation table + 3 DeLong + Holm-Bonferroni": len(holm) == 3,
        "AC-E01-06 13 mature weeks + sign test + bootstrap + diversity": None if smoke else bool(weekly["n_weeks"] == 13 and args.bootstrap_iters == 1000),
        "AC-E01-07 resources (smoke < 15 s | full peak RAM < 4.0 GB), UTF-8": bool(runtime < 15) if smoke else bool(peak_gb < 4.0),
        "AC-E01-08 unit tests": None,  # evidenced by pytest (tests/unit/test_catboost_e01.py)
    }
    report = {"spec_id": SPEC_ID, "mode": selected["mode"], "timestamp_utc": selected["timestamp_utc"],
              "provenance": {"data_lock_release": d["manifest"]["gold_release_id"], "test_rows": d["manifest"]["test_rows"], "sha256_swept": not smoke,
                             "e01_spec_sha256": e05.sha256(REPO_ROOT / E01_SPEC), "e03_spec_sha256_pinned": E03_SPEC_SHA256,
                             "rows": {sp: len(d[sp]["y"]) for sp in ("train_fit", "train_stop", "validation")},
                             "tabm_seeds": d["tabm_seeds"]},
              "hyperparameters": CATBOOST_PARAMS | overrides, "time_decay_weights": weights_info,
              "runs": {t: {k: v for k, v in r.items() if k != "scores"} for t, r in runs.items()},
              "variant_summary": summary, "cb_uniform_3seed_avg": avg_metrics, "baselines": baselines,
              "winner": winner, "e03_input": e03_name, "delong_validation": delong, "holm_bonferroni": holm,
              "weekly_stability": weekly, "diversity": diversity, "prediction_files": pred_files,
              "resources": {"runtime_seconds": round(runtime, 1), "peak_ram_gb": round(peak_gb, 3), "thread_count": CATBOOST_PARAMS["thread_count"]},
              "acceptance": ac}
    report["artifacts_sha256"] = {f.name: e05.sha256(f) for f in sorted(out_dir.glob("*")) if f.is_file() and f.suffix in (".cbm", ".parquet", ".json")}
    (report_dir / "e01_catboost_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (report_dir / "e01_catboost_audit.md").write_text(render_markdown(report), encoding="utf-8")
    for k, ok in ac.items():
        print(f"  {'PASS' if ok else ('SKIP' if ok is None else 'FAIL')}  {k}")
    print(f"[6/6] done in {runtime:.1f}s, peak RAM {peak_gb:.2f} GB -> {report_dir / 'e01_catboost_audit.md'}")
    return 0 if all(v is not False for v in ac.values()) else 1


# ---------------------------------------------------------------------------------------------------------------------
def render_markdown(r: dict[str, Any]) -> str:
    f = lambda x: f"{x:.6f}"  # noqa: E731
    w, wk, b = r["winner"], r["weekly_stability"], r["baselines"]
    L = [f"# E01 — CatBoost + Time-Decay Ablation (`{r['spec_id']}`)", "",
         f"- Chế độ: **{r['mode']}** | `{r['timestamp_utc']}` | Dữ liệu `{r['provenance']['data_lock_release']}` | `test_rows = {r['provenance']['test_rows']}` (SAFE-01), quét SHA-256: {r['provenance']['sha256_swept']}",
         f"- Hàng fit/stop/val: {r['provenance']['rows']['train_fit']:,} / {r['provenance']['rows']['train_stop']:,} / {r['provenance']['rows']['validation']:,}",
         f"- Chạy **{r['resources']['runtime_seconds']} s**, peak RAM **{r['resources']['peak_ram_gb']} GB**, `thread_count={r['resources']['thread_count']}`",
         f"- SHA-256 đặc tả: E01 `{r['provenance']['e01_spec_sha256']}`; E03 (khóa tiền đăng ký) `{r['provenance']['e03_spec_sha256_pinned']}`", "",
         "## 1. Trọng số Time-Decay (AC-E01-03)", "", "| Biến thể | Half-life (tháng) | w min | w max | mean(w) | N_eff (Kish) | N_eff / N |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    L += [f"| {n} | {x['half_life_months'] or '—'} | {x['min']:.4f} | {x['max']:.4f} | {x['mean']:.12f} | {x['n_eff']:,.0f} | {x['n_eff'] / x['n']:.3f} |" for n, x in r["time_decay_weights"].items()]
    L += ["", "## 2. Ablation (AC-E01-05; `cb_uniform` = Mean ± Std của 3 seed)", "",
          "| Biến thể | Seeds | best_iter | TS AUC | TS LogLoss | VAL AUC | VAL LogLoss |", "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for n, s in r["variant_summary"].items():
        g = lambda k: f"{s[k]['mean']:.6f} ± {s[k]['std']:.6f}"  # noqa: E731
        L.append(f"| {n}{' ✔' if n == w else ''} | {s['n_seeds']} | {s['best_iteration']} | {g('train_stop_roc_auc')} | {g('train_stop_log_loss')} | {g('validation_roc_auc')} | {g('validation_log_loss')} |")
    a = r["cb_uniform_3seed_avg"]
    L += [f"| cb_uniform_3seed_avg | 3 | — | {f(a['train_stop']['roc_auc'])} | {f(a['train_stop']['log_loss'])} | {f(a['validation']['roc_auc'])} | {f(a['validation']['log_loss'])} |"]
    for n in ("v5_clean", "tabm_3seed_avg"):
        L.append(f"| *{n}* | — | — | {f(b[n]['train_stop']['roc_auc'])} | {f(b[n]['train_stop']['log_loss'])} | {f(b[n]['validation']['roc_auc'])} | {f(b[n]['validation']['log_loss'])} |")
    L += ["", f"Quy tắc chọn: `TRAIN_STOP` ROC-AUC cao nhất (seed 42; phá hòa Log-Loss). **Thắng cuộc: `{w}`**; đầu vào E03: `{r['e03_input']}`. "
          "`TRAIN_STOP` cũng là tập early-stopping nên AUC trên đó hơi lạc quan (như nhau giữa các biến thể).", "",
          "### Từng lượt", "", "| Lượt | Cây (best_iter) | Giây | TS AUC | VAL AUC | VAL PR-AUC | VAL LogLoss | VAL Brier | VAL ECE | cbm max abs Δ |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for t, x in r["runs"].items():
        m = x["metrics"]["validation"]
        L.append(f"| {t} | {x['best_iteration']} | {x['seconds']} | {f(x['metrics']['train_stop']['roc_auc'])} | {f(m['roc_auc'])} | {f(m['pr_auc'])} | {f(m['log_loss'])} | {f(m['brier'])} | {f(m['ece'])} | {x['cbm_roundtrip_max_abs_delta']:.1e} |")
    L += ["", "## 3. Paired DeLong trên VALIDATION + Holm–Bonferroni (3 cặp, α = 0.05)", "", "| Cặp | ΔAUC | z | p thô | p hiệu chỉnh | Bác bỏ H0 |", "| --- | ---: | ---: | ---: | ---: | :---: |"]
    for k, h in r["holm_bonferroni"].items():
        dl = r["delong_validation"][k]
        L.append(f"| {k.replace('winner', w)} | {dl['auc_diff']:+.6f} | {dl['z_score']:+.2f} | {h['p_raw']:.3g} | {h['p_adj']:.3g} | {'có' if h['reject'] else 'không'} |")
    L += ["", "## 4. Ổn định theo tuần (AC-E01-06)", "", f"{wk['n_weeks']} tuần trưởng thành (`date_decision < 2020-04-01`, `month_rows >= 10000`). Composite = `mean(gini) + 88*min(0, slope) - 0.5*std(resid)`.", ""]
    if wk["n_weeks"]:
        L += ["| Mô hình | Mean Gini | Slope | Composite Stability |", "| --- | ---: | ---: | ---: |"]
        L += [f"| {n} | {m['mean_gini']:.4f} | {m['slope']:+.6f} | {m['stability']:.4f} |" for n, m in wk["block"]["models"].items()]
        t = wk["tracks"]["main"]
        sv, st = t["sign_vs_v5"], t["sign_vs_tabm"]
        L += ["", f"`{w}` thắng V5 Clean {sv['wins']}/{sv['n_weeks']} tuần (thua {sv['losses']}, hòa {sv['ties']}), Exact Binomial two-sided p = {sv['p_value']:.3g}; thắng TabM 3-seed {st['wins']}/{st['n_weeks']} (p = {st['p_value']:.3g})."]
        if "bootstrap_winner_minus_v5" in t:
            bs = t["bootstrap_winner_minus_v5"]
            L.append(f"Bootstrap {bs['iterations']} vòng (seed {bs['seed']}) ΔStability({w} − V5): mean {bs['mean_diff']:+.4f}, 95% CI [{bs['ci_95_low']:+.4f}, {bs['ci_95_high']:+.4f}].")
    else:
        L.append("(Không có tuần trưởng thành trong lát cắt smoke.)")
    L += ["", "## 5. Đa dạng (điểm của đầu vào E03 vs V5 Clean / TabM 3-seed)", "", "| Split | Cặp | Residual Pearson | Score Spearman | Log-odds Pearson | Cond. number (chuẩn hóa) |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    L += [f"| {sp} | {pair} | {m['residual_pearson']:.4f} | {m['score_spearman']:.4f} | {m['logodds_pearson']:.4f} | {m['condition_number_standardised']:.3f} |"
          for sp, pairs in r["diversity"].items() for pair, m in pairs.items()]
    L += ["", "## 6. Tiêu chí nghiệm thu", "", "| Tiêu chí | Kết quả |", "| --- | :---: |"]
    L += [f"| {k} | {'PASS' if v else ('pytest / bỏ qua' if v is None else 'FAIL')} |" for k, v in r["acceptance"].items()]
    L += ["", "## 7. Artifacts (SHA-256)", ""] + [f"- `{k}`: `{v}`" for k, v in r["artifacts_sha256"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
