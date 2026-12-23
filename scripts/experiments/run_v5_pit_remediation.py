"""V5 PIT remediation (SPEC-V5-PIT-REMEDIATION-V3 / DEC-EXP-010): the pre-registered, fail-closed experiment runner.

    .venv\\Scripts\\python.exe scripts/experiments/run_v5_pit_remediation.py

Order (plan §4.2 / §6): AC-0 -> baseline -> output guard -> inputs -> AC-3 -> AC-4 (A_repro) -> B -> B_R -> C -> AC-7; stops at the
first failed gate and never deletes, cleans or overwrites anything. Reads TRAIN_FIT / TRAIN_STOP / VALIDATION only (TEST is never read).
POST-LOCKBOX EXPLORATORY, promotion: NONE. No .pkl, no MLflow, no API / UI / policy / Gold change.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.models import v5_pit_remediation as R  # noqa: E402
from credit_risk.models import v5_sr11_7_clean as S  # noqa: E402
from credit_risk.models.calibration import ProbabilityCalibrator  # noqa: E402
from credit_risk.models.train_v5 import load_verified_v5_matrices  # noqa: E402
from credit_risk.silver.reader import read_silver_table  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402  (USS sampler of the SR11-7 runner)

V5_DIR = REPO_ROOT / "models" / "challenger_v5"
SILVER_RELEASE = "SREL_20261110_train_v2"
SPLITS = ("train_fit", "train_stop", "validation")
SILVER_SPLITS = {"train_fit": "TRAIN_FIT", "train_stop": "TRAIN_STOP", "validation": "VALIDATION"}
EVAL = ("train_stop", "validation")
ROWS = {"train_stop": 241_856, "validation": 226_794}
USS_CAP_GB = 3.5
SOURCE_EQUIV_MIN = 0.99
DUCKDB_MEMORY = "2GB"
A_BEST_ITERATION = 393
CODE_FILES = ["src/credit_risk/models/v5_pit_remediation.py", "scripts/experiments/run_v5_pit_remediation.py",
              "tests/unit/test_v5_pit_remediation.py", R.PLAN_PATH, R.BASELINE_PATH]


class Blocked(Exception):
    """A registered gate failed: stop, keep every file, report BLOCKED."""


def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def runtime_versions() -> dict[str, str]:
    return {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "duckdb": duckdb.__version__,
            "note": "the LightGBM version used to train A was not recorded (model file says only format v4)"}


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------- inputs
def verify_inputs(matrix_dir: Path) -> dict[str, Any]:
    lock_all = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    lock = lock_all["gold_rev1"]
    if lock_all["bronze"].get("test_shards_count") != 0:
        raise Blocked("DATA_LOCK bronze test_shards_count != 0")
    if R.file_sha256(matrix_dir / "matrix_manifest.json") != R.file_sha256(V5_DIR / "matrix_manifest.json"):
        raise Blocked("matrix_manifest.json differs from models/challenger_v5/matrix_manifest.json")
    manifest = json.loads((matrix_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    try:
        S.check_manifest_against_spec(manifest)  # test_rows == 0 and the 7 SPEC_INPUT_SHA256 pins
    except ValueError as exc:
        raise Blocked(str(exc)) from exc
    if manifest["gold_release_id"] != lock["release_id"] or manifest["gold_manifest_sha256"] != lock["manifest_sha256"]:
        raise Blocked("matrix_manifest does not match DATA_LOCK.json gold_rev1")
    locked = json.loads((V5_DIR / "feature_list.json").read_text(encoding="utf-8"))
    if len(locked) != 134:
        raise Blocked("feature_list.json does not hold 134 predictors")
    return {"manifest": manifest, "locked_features": locked, "release_id": lock["release_id"], "test_rows": manifest["test_rows"]}


def load_a(ids: dict[str, np.ndarray], y: dict[str, np.ndarray]) -> dict[str, Any]:
    """Reuse artifacts of A (plan §4.1): raw scores, Platt params, verified row order and labels."""
    raw = {"train_stop": pd.read_parquet(V5_DIR / "predictions_train_stop_clean_3way.parquet"),
           "validation": pd.read_parquet(V5_DIR / "predictions_validation_clean_3way.parquet")}
    calv = pd.read_parquet(V5_DIR / "calibrated" / "predictions_validation_calibrated.parquet")
    for sp, df in raw.items():
        if not (np.array_equal(df["case_id"].to_numpy(), ids[sp]) and np.array_equal(df["y_true"].to_numpy(), y[sp])):
            raise Blocked(f"A {sp} predictions: case_id order or labels differ from y_{sp}_v2")
    if not np.array_equal(calv["case_id"].to_numpy(), ids["validation"]):
        raise Blocked("A calibrated VALIDATION predictions: case_id order differs")
    platt = ProbabilityCalibrator.from_json(V5_DIR / "calibrated" / "calibrator_params.json")
    if platt.method != "platt":
        raise Blocked("A recommended calibrator is not Platt")
    out_raw = {sp: df["y_score"].to_numpy(np.float64) for sp, df in raw.items()}
    cal = {sp: platt.predict_proba(v) for sp, v in out_raw.items()}
    return {"raw": out_raw, "cal": cal, "platt": dict(platt.params),
            "cal_vs_artifact_max_abs": float(np.max(np.abs(cal["validation"] - calv["y_prob_platt"].to_numpy())))}


# ---------------------------------------------------------------- AC-3 + subgroups (DuckDB, before matrices are loaded)
def build_reconstruction(matrix_dir: Path) -> dict[str, Any]:
    ys = {sp: pd.read_parquet(matrix_dir / f"y_{sp}_v2.parquet", columns=["case_id", "date_decision"]) for sp in SPLITS}
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads=2")
    allowed = list(SILVER_SPLITS.values())  # TEST rows are filtered out at scan time by the pinned split map
    read_silver_table("applprev_1", release_id=SILVER_RELEASE, allowed_internal_splits=allowed, con=con).create_view("src")
    read_silver_table("static_0", release_id=SILVER_RELEASE, allowed_internal_splits=["TRAIN_FIT"], con=con).create_view("st")
    read_silver_table("static_0", release_id=SILVER_RELEASE, allowed_internal_splits=["TRAIN_STOP", "VALIDATION"], con=con).create_view("st0")
    recon, groups, equiv = {}, {}, None
    for sp in SPLITS:
        ids = pd.DataFrame({"case_id": ys[sp]["case_id"].to_numpy(), "t0": pd.to_datetime(ys[sp]["date_decision"]).dt.date})
        recon[sp] = R.reconstruct(con, ids)  # raises on any row with creationdate >= T0
        if sp == "train_fit":
            n, share = con.execute(R.SOURCE_EQUIV_SQL).fetchone()
            equiv = {"cases_with_static_0": int(n), "share_equal": float(share), "threshold": SOURCE_EQUIV_MIN, "scope": "TRAIN_FIT"}
        else:
            gt = " OR ".join(f'TRY_CAST(s."{c}" AS DATE) > i.t0' for c in R.SUBGROUP_DATES)
            eq = " OR ".join(f'TRY_CAST(s."{c}" AS DATE) = i.t0' for c in R.SUBGROUP_DATES)
            g = con.execute(f"""SELECT i.case_id,
                  CASE WHEN {gt} THEN 'GT_ANY' WHEN {eq} THEN 'EQ_ONLY' ELSE 'NO_OBSERVED_FUTURE_DATE' END AS grp,
                  COALESCE(TRY_CAST(s.lastrejectdate_50D AS DATE) > i.t0, FALSE) AS reject_gt_t0
                FROM ids i LEFT JOIN st0 s ON s.case_id = i.case_id""").df()
            groups[sp] = ids[["case_id"]].merge(g, on="case_id", how="left", validate="one_to_one")
        recon[sp]["case_id_matches_y"] = bool(np.array_equal(recon[sp]["case_id"].to_numpy(), ys[sp]["case_id"].to_numpy()))
    con.close()
    if equiv["share_equal"] < SOURCE_EQUIV_MIN:
        raise Blocked(f"AC-3: source fidelity {equiv['share_equal']:.5f} < {SOURCE_EQUIV_MIN}")
    if not all(r["case_id_matches_y"].all() for r in recon.values()):
        raise Blocked("AC-3: reconstruction row order differs from y_*_v2")
    stats = {sp: {"rows": len(r), "mean": float(r[R.RECON].mean()), "share_ge1": float((r[R.RECON] >= 1).mean()),
                  "max": int(r[R.RECON].max()), "rows_with_creationdate_ge_t0": 0} for sp, r in recon.items()}
    return {"recon": {sp: r.drop(columns=["case_id_matches_y"]) for sp, r in recon.items()}, "groups": groups,
            "source_equivalence": equiv, "stats": stats}


# ---------------------------------------------------------------- fits
def matrix(x: pd.DataFrame, feats: list[str], recon: pd.DataFrame) -> pd.DataFrame:
    base = [c for c in feats if c != R.RECON]
    out = x[base]  # a copy (column selection); the column is added in place to avoid a second copy
    if R.RECON in feats:
        out.insert(len(base), R.RECON, recon[R.RECON].to_numpy(np.float32))
    if list(out.columns) != feats:
        raise Blocked("matrix column order differs from the registered predictor list")
    return out


def a_repro_diagnostics(ds: Any, feats: list[str], params: dict[str, Any], info: dict[str, Any], raw: dict[str, np.ndarray],
                        a: dict[str, Any], y: dict[str, np.ndarray], matrix_dir: Path) -> dict[str, Any]:
    vocab = json.loads((matrix_dir / "categorical_vocabulary_v2.json").read_text(encoding="utf-8"))
    a_model_feats = lgb.Booster(model_str=(V5_DIR / "model_clean_3way.txt").read_text(encoding="utf-8")).feature_name()
    a_cfg = json.loads((V5_DIR / "training_config_clean_3way.json").read_text(encoding="utf-8"))
    refit = S.fit_platt(raw["train_stop"], y["train_stop"]).params
    diffs = {}
    for sp in EVAL:
        d = np.abs(raw[sp] - a["raw"][sp])
        diffs[sp] = {"max": float(d.max()), "mean": float(d.mean()), "p99": float(np.quantile(d, 0.99)), "rows_gt_1e-6": int((d > R.PARITY_TOL).sum())}
    return {
        "data_hash": {n: {"sha256": R.file_sha256(matrix_dir / n), "pin": p, "match": R.file_sha256(matrix_dir / n) == p}
                      for n, p in S.SPEC_INPUT_SHA256.items()},
        "feature_order": {"equals_feature_list_json": feats == json.loads((V5_DIR / "feature_list.json").read_text(encoding="utf-8")),
                          "equals_model_clean_3way_feature_names": feats == a_model_feats},
        "preprocessing": {c: {"categorical": isinstance(ds.X_fit[c].dtype, pd.CategoricalDtype),
                              "categories_equal_vocabulary": list(ds.X_fit[c].cat.categories) == vocab[c]} for c in vocab},
        "hyperparameters": {"used": params, "a_training_config": a_cfg["lightgbm"], "equal": params == a_cfg["lightgbm"]},
        "runtime_versions": runtime_versions(),
        "iterations": {"a_repro_best_iteration": info["best_iteration"], "a_repro_iterations_run": info["iterations_run"],
                       "a_best_iteration": a_cfg["best_iteration"]},
        "raw_prediction_abs_diff": diffs,
        "calibration": {"a_repro_platt_refit_train_stop": refit, "a_platt": a["platt"]},
        "pass": all(v["max"] < R.PARITY_TOL for v in diffs.values()),
    }


def run_fit(cfg: str, ds: Any, recon: dict[str, pd.DataFrame], params: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    feats = R.select_features(ds.feature_names, cfg)
    xs = {"fit": matrix(ds.X_fit, feats, recon["train_fit"]), "train_stop": matrix(ds.X_stop, feats, recon["train_stop"]),
          "validation": matrix(ds.X_val, feats, recon["validation"])}
    clf, info = S.fit_model(xs["fit"], ds.y_fit, xs["train_stop"], ds.y_stop, params)
    raw = {sp: clf.predict_proba(xs[sp])[:, 1] for sp in EVAL}
    model_str = clf.booster_.model_to_string()
    parity = S.model_str_parity(model_str, {sp: xs[sp] for sp in EVAL}, raw)
    booster_feats = clf.booster_.feature_name()
    del xs, clf
    gc.collect()
    return {"config": cfg, "features": feats, "booster_features": booster_feats, "fit_info": info, "raw": raw,
            "model_str": model_str, "model_str_parity": parity}


def save_fit(res: dict[str, Any], cal: ProbabilityCalibrator, cal_pd: dict[str, np.ndarray], ds: Any, params: dict[str, Any], out_dir: Path) -> None:
    d = out_dir / res["config"]
    d.mkdir(parents=True, exist_ok=False)
    (d / "model.txt").write_text(res["model_str"], encoding="utf-8")
    jdump(d / "feature_list.json", res["features"])
    jdump(d / "calibrator_params.json", {**cal.params, "fit_dataset": "TRAIN_STOP", "fit_rows": int(len(ds.y_stop)), "clip": [1e-6, 1 - 1e-6]})
    jdump(d / "training_config.json", {"spec_id": R.SPEC_ID, "decision": R.DEC_ID, "config": res["config"], "n_features": len(res["features"]),
                                       "lightgbm": params, "early_stopping": "train_stop binary_logloss patience=30", **res["fit_info"],
                                       "gold_release_id": ds.release_id, "reconstructed_predictor": R.RECON if R.RECON in res["features"] else None})
    for sp, ids in (("train_stop", ds.case_ids_stop), ("validation", ds.case_ids_val)):
        pd.DataFrame({"case_id": ids.to_numpy(), "raw_pd": res["raw"][sp], "calibrated_pd": cal_pd[sp]}).to_parquet(d / f"predictions_{sp}.parquet", index=False)


def ac5(res: dict[str, Any], cal: ProbabilityCalibrator, cal_pd: dict[str, np.ndarray], ds: Any, out_dir: Path, metrics: dict[str, Any]) -> dict[str, bool]:
    d = out_dir / res["config"]
    preds = {sp: pd.read_parquet(d / f"predictions_{sp}.parquet") for sp in EVAL}
    ids = {"train_stop": ds.case_ids_stop.to_numpy(), "validation": ds.case_ids_val.to_numpy()}
    vals = [v for sp in EVAL for blk in metrics[sp].values() for k, v in blk.items() if isinstance(v, float)]
    rng01 = [metrics[sp][kind][k] for sp in EVAL for kind in ("raw", "calibrated") for k in ("roc_auc", "ap", "ece_10")]
    return {
        "a_rows": all(len(preds[sp]) == ROWS[sp] for sp in EVAL),
        "b_case_id_order_unique_complete": all(np.array_equal(preds[sp]["case_id"].to_numpy(), ids[sp]) and preds[sp]["case_id"].is_unique for sp in EVAL),
        "c_feature_list_registered_order": json.loads((d / "feature_list.json").read_text(encoding="utf-8")) == R.select_features(ds.feature_names, res["config"])
                                          == res["booster_features"],
        "d_finite_pd_and_metrics_in_range": all(R.technical_invariants(cal_pd[sp]) for sp in EVAL) and all(np.isfinite(vals)) and all(0 <= v <= 1 for v in rng01),
        "e_platt_a_positive": cal.params["A"] > 0,
        "f_model_str_parity_lt_1e-12": max(res["model_str_parity"].values()) < S.MODEL_STR_TOL,
    }


# ---------------------------------------------------------------- metrics
def evaluate(scores: dict[str, dict[str, dict[str, np.ndarray]]], y: dict[str, np.ndarray], dates: dict[str, pd.Series],
             groups: dict[str, pd.DataFrame], no_d01: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {"per_model": {}, "monthly": {}, "weekly_gini": {}, "subgroups": {}}
    for m, s in scores.items():
        out["per_model"][m] = {sp: {"raw": R.metric_block(y[sp], s["raw"][sp]), "calibrated": R.metric_block(y[sp], s["cal"][sp]),
                                    "deciles_calibrated": R.decile_table(y[sp], s["cal"][sp])} for sp in EVAL}
    for sp in EVAL:
        out["monthly"][sp] = R.monthly_calibration(y[sp], {m: s["cal"][sp] for m, s in scores.items()}, dates[sp])
        out["weekly_gini"][sp] = R.weekly_gini(y[sp], {m: s["raw"][sp] for m, s in scores.items()}, dates[sp])
        g = groups[sp]
        masks = {k: (g["grp"] == k).to_numpy() for k in ("NO_OBSERVED_FUTURE_DATE", "EQ_ONLY", "GT_ANY")}
        masks["REJECT_GT_T0"] = g["reject_gt_t0"].to_numpy(bool)
        masks["NO_D01_HISTORY"] = no_d01[sp]
        out["subgroups"][sp] = {k: {m: R.metric_block(y[sp][mk], s["cal"][sp][mk]) for m, s in scores.items()} for k, mk in masks.items()}
    out["delong_holm_validation"] = R.delong_holm(y["validation"], {m: s["raw"]["validation"] for m, s in scores.items() if m != "A_repro"})
    return out


# ---------------------------------------------------------------- report
def f(v: Any, nd: int = 4) -> str:
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_report(r: dict[str, Any]) -> None:
    ev, models = r["metrics"], ["A", "B", "B_R", "C"]
    L = [f"# V5 PIT Remediation — báo cáo thí nghiệm ({R.SPEC_ID}, {R.DEC_ID})", "",
         "**POST-LOCKBOX EXPLORATORY.** `promotion: NONE`. Không chọn, không tinh chỉnh, không promote dựa trên kết quả. LOCKBOX TEST không được đọc.",
         f"C = \"{R.C_NAME}\": không phải tập đã chứng nhận PIT, không phải cận dưới hiệu năng.", "",
         f"- Plan canonical SHA-256 `{r['preflight']['plan_sha256_canonical']}`; baseline pin `{r['preflight']['baseline_pin']}`.",
         f"- Gold release `{r['inputs']['release_id']}`, `test_rows = {r['inputs']['test_rows']}`, git `{r['meta']['git_commit'][:12]}`.",
         f"- Thời gian {r['meta']['runtime_seconds']} s; peak USS {r['meta']['peak_uss_gb']} GB (trần {USS_CAP_GB}); `.pkl` = {r['meta']['pkl_files']}.", "",
         "## 1. Cổng", "", "| Cổng | Kết quả |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in r["acceptance"].items()]
    eq = r["ac3"]["source_equivalence"]
    L += ["", f"AC-3: độ khớp nguồn `applications30d_658L` (TRAIN_FIT) = {eq['share_equal']:.5f} trên {eq['cases_with_static_0']:,} ca; "
          f"0 dòng `creationdate ≥ T0` trong biến tái tạo ở cả 3 split.", "",
          "| Split | Dòng | Trung bình | Tỷ lệ ≥ 1 | Max |", "|---|---:|---:|---:|---:|"]
    L += [f"| {sp} | {s['rows']:,} | {s['mean']:.4f} | {s['share_ge1']:.4f} | {s['max']} |" for sp, s in r["ac3"]["stats"].items()]
    par = r["a_repro"]["raw_prediction_abs_diff"]
    L += ["", "## 2. A_repro parity (AC-4)", "", "| Split | max \\|Δ\\| | mean | p99 | dòng > 1e-6 |", "|---|---:|---:|---:|---:|"]
    L += [f"| {sp} | {v['max']:.3e} | {v['mean']:.3e} | {v['p99']:.3e} | {v['rows_gt_1e-6']} |" for sp, v in par.items()]
    it = r["a_repro"]["iterations"]
    L += ["", f"best_iteration A_repro {it['a_repro_best_iteration']} (A {it['a_best_iteration']}); iterations_run {it['a_repro_iterations_run']}.", ""]
    for sp in ("validation", "train_stop"):
        L += [f"## {'3' if sp == 'validation' else '4'}. Chỉ số {sp.upper()} (PD đã Platt; AUC/AP không đổi qua Platt)", "",
              "| Mô hình | n biến | ROC-AUC | Gini | AP | Log Loss | Brier | ECE (10) | PD TB | Tỷ lệ vỡ nợ | best_iter | iter_run |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m in models:
            c = ev["per_model"][m][sp]["calibrated"]
            fi = r["fits"].get(m, {}).get("fit_info", {"best_iteration": A_BEST_ITERATION, "iterations_run": "—"})
            L.append(f"| {m} | {r['n_features'][m]} | {f(c['roc_auc'])} | {f(c['gini'])} | {f(c['ap'])} | {f(c['log_loss'])} | {f(c['brier'])} | "
                     f"{f(c['ece_10'])} | {f(c['mean_pd'])} | {f(c['default_rate'])} | {fi['best_iteration']} | {fi['iterations_run']} |")
        L.append("")
    L += ["## 5. Calibration theo decile (VALIDATION, PD TB / tỷ lệ vỡ nợ)", "", "| Decile | " + " | ".join(models) + " |", "|---:|" + "---|" * len(models)]
    for k in range(10):
        L.append(f"| {k + 1} | " + " | ".join(f"{ev['per_model'][m]['validation']['deciles_calibrated'][k]['mean_pd']:.4f} / "
                                              f"{ev['per_model'][m]['validation']['deciles_calibrated'][k]['default_rate']:.4f}" for m in models) + " |")
    L += ["", "## 6. Theo tháng (VALIDATION): PD TB và tỷ lệ vỡ nợ thực tế", "", "| Tháng | Dòng | Thực tế | " + " | ".join(models) + " |",
          "|---|---:|---:|" + "---:|" * len(models)]
    for e in ev["monthly"]["validation"]:
        L.append(f"| {e['month']} | {e['rows']:,} | {e['actual_default_rate']:.4f} | " + " | ".join(f"{e['models'][m]['mean_pd']:.4f}" for m in models) + " |")
    wg = ev["weekly_gini"]["validation"]
    L += ["", f"## 7. Gini theo tuần (VALIDATION, {wg['n_weeks']} tuần)", "", "| Mô hình | Gini TB | Slope | Stability |", "|---|---:|---:|---:|"]
    L += [f"| {m} | {wg['models'][m]['mean_gini']:.4f} | {wg['models'][m]['slope']:.5f} | {wg['models'][m]['stability']:.4f} |" for m in models]
    L += ["", "## 8. Nhóm khách hàng (VALIDATION; AUC / PD TB / tỷ lệ vỡ nợ)", "", "| Nhóm | n | " + " | ".join(models) + " |", "|---|---:|" + "---|" * len(models)]
    for g, blk in ev["subgroups"]["validation"].items():
        L.append(f"| {g} | {blk['A']['n']:,} | " + " | ".join(f"{f(blk[m].get('roc_auc'))} / {blk[m]['mean_pd']:.4f} / {blk[m]['default_rate']:.4f}" for m in models) + " |")
    L += ["", "## 9. DeLong ghép cặp + Holm (m = 5, VALIDATION, chỉ mô tả)", "", "| Cặp | ΔAUC | 95% CI | p | p Holm |", "|---|---:|---|---:|---:|"]
    L += [f"| {k} | {v['auc_diff']:+.6f} | [{v['ci_95_low']:+.6f}, {v['ci_95_high']:+.6f}] | {v['p_value']:.3g} | {v['holm']['p_adj']:.3g} |"
          for k, v in ev["delong_holm_validation"].items()]
    L += ["", "Đây là kiểm định trên VALIDATION đã được xem nhiều lần: chỉ mang giá trị mô tả, không suy diễn nhân quả, không dùng để chọn mô hình.", "",
          "## 10. Giới hạn", "", *[f"- {x}" for x in r["limitations"]], ""]
    (REPO_ROOT / (R.REPORT_STEM + ".md")).write_text("\n".join(L), encoding="utf-8")


LIMITATIONS = [
    "Không có availability timestamp: B, B_R, C chỉ không còn thông tin sau T0 đã quan sát được trong 4 predictor CONFIRMED; không phải PIT tuyệt đối.",
    "18 predictor UNRESOLVED vẫn có trong B và B_R; 102 predictor ngoài static_0 không được đánh giá lại.",
    "Hai biến về từ chối bị loại hẳn; phần tín hiệu hợp lệ trước T0 của chúng (nếu có) không được đo.",
    "Biến tái tạo chỉ đạt PIT cấu trúc (creationdate_885D < T0), dựa trên giả định giống D01.",
    "VALIDATION đã lộ: mọi so sánh là exploratory.",
    "Trần 400 cây giữ nguyên cho mọi cấu hình; mức chênh có thể khác nếu mô hình được train đủ.",
    "P2, E08, E10, TabM, GRU, GNN và các ensemble không được khắc phục; không suy kết quả B/C sang E08.",
]


# ---------------------------------------------------------------- main
def post_check(report: dict[str, Any], pin: str, out_dir: Path) -> bool:
    """AC-7: baseline still equals its pin and the protected paths still equal the baseline. Writes a mismatch file on FAIL."""
    try:
        R.verify_baseline(REPO_ROOT, pin)
        report["ac7"] = {"pass": True}
        return True
    except ValueError as exc:
        report["ac7"] = {"pass": False, "error": str(exc)}
        if out_dir.exists():
            jdump(out_dir / "ac7_baseline_mismatch.json", report["ac7"])
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matrix-dir", type=Path, default=REPO_ROOT / "kaggle_staging" / "data")
    args = ap.parse_args()
    t_start = time.monotonic()
    try:  # step 5: nothing is created before these three checks pass
        pre = R.preflight(REPO_ROOT)
    except ValueError as exc:
        print(f"BLOCKED (preflight): {exc}")
        return 2
    print(f"[0] AC-0, baseline, output guard: OK {pre}", flush=True)
    out_dir = REPO_ROOT / R.OUT_DIR
    report: dict[str, Any] = {"preflight": pre, "fits": {}, "acceptance": {"AC-0": "PASS"}}
    with PeakUss() as ram:
        def ram_guard(stage: str) -> None:
            if ram.gb >= USS_CAP_GB:
                raise Blocked(f"peak USS {ram.gb:.3f} GB >= {USS_CAP_GB} GB after {stage}")
        try:
            inputs = verify_inputs(args.matrix_dir)
            report["inputs"] = {k: v for k, v in inputs.items() if k != "manifest"}
            print("[1] inputs: DATA_LOCK, manifest pins, test_rows == 0: OK", flush=True)
            ac3 = build_reconstruction(args.matrix_dir)
            report["ac3"] = {"source_equivalence": ac3["source_equivalence"], "stats": ac3["stats"]}
            report["acceptance"]["AC-3"] = "PASS"
            ram_guard("AC-3")
            out_dir.mkdir(parents=True, exist_ok=True)
            for sp, rec in ac3["recon"].items():
                rec.to_parquet(out_dir / f"features_{sp}_pit_recon.parquet", index=False)
            print(f"[2] AC-3 PASS: source fidelity {ac3['source_equivalence']['share_equal']:.5f} ({time.monotonic() - t_start:.0f} s)", flush=True)

            ds = load_verified_v5_matrices(args.matrix_dir, REPO_ROOT / "DATA_LOCK.json")
            if ds.feature_names != inputs["locked_features"]:
                raise Blocked("loaded predictor order differs from feature_list.json")
            ds.X_train_combined = ds.y_train_combined = ds.case_ids_train_combined = None
            for sp, ids in (("train_fit", ds.case_ids_fit), ("train_stop", ds.case_ids_stop), ("validation", ds.case_ids_val)):
                if not np.array_equal(ac3["recon"][sp]["case_id"].to_numpy(), ids.to_numpy()):
                    raise Blocked(f"reconstruction order differs from X_{sp}")
            y = {"train_stop": ds.y_stop, "validation": ds.y_val}
            ids = {"train_stop": ds.case_ids_stop.to_numpy(), "validation": ds.case_ids_val.to_numpy()}
            a = load_a(ids, y)
            report["a_artifact"] = {"platt": a["platt"], "calibrated_validation_vs_artifact_max_abs": a["cal_vs_artifact_max_abs"]}
            params = json.loads((V5_DIR / "training_config_clean_3way.json").read_text(encoding="utf-8"))["lightgbm"]
            drift = {k: (params.get(k), v) for k, v in S.V5_HYPERPARAMETERS.items() if params.get(k) != v}
            if drift:
                raise Blocked(f"hyper-parameters differ from V5: {drift}")
            ram_guard("matrix load")
            print(f"[3] matrices + A artifacts verified ({time.monotonic() - t_start:.0f} s)", flush=True)

            scores = {"A": {"raw": a["raw"], "cal": a["cal"]}}
            for cfg in R.FIT_CONFIGS:
                res = run_fit(cfg, ds, ac3["recon"], params, out_dir)
                if cfg == "A_repro":
                    diag = a_repro_diagnostics(ds, res["features"], params, res["fit_info"], res["raw"], a, {"train_stop": ds.y_stop}, args.matrix_dir)
                    report["a_repro"] = diag
                    if not diag["pass"]:
                        jdump(out_dir / "a_repro_parity_failure.json", diag)
                        report["acceptance"]["AC-4"] = "FAIL"
                        raise Blocked("AC-4: A_repro parity FAIL (no further fit)")
                    report["acceptance"]["AC-4"] = "PASS"
                cal = S.fit_platt(res["raw"]["train_stop"], ds.y_stop)
                cal_pd = {sp: cal.predict_proba(res["raw"][sp]) for sp in EVAL}
                save_fit(res, cal, cal_pd, ds, params, out_dir)
                scores[cfg] = {"raw": res["raw"], "cal": cal_pd}
                m = {sp: {"raw": R.metric_block(y[sp], res["raw"][sp]), "calibrated": R.metric_block(y[sp], cal_pd[sp])} for sp in EVAL}
                report["fits"][cfg] = {"fit_info": res["fit_info"], "platt": dict(cal.params), "model_str_parity": res["model_str_parity"],
                                       "ac5": ac5(res, cal, cal_pd, ds, out_dir, m)}
                ram_guard(cfg)
                print(f"[4] {cfg}: {len(res['features'])} predictors, best {res['fit_info']['best_iteration']}, "
                      f"VAL AUC {m['validation']['raw']['roc_auc']:.6f} ({time.monotonic() - t_start:.0f} s, USS {ram.gb:.2f} GB)", flush=True)
                del res
                gc.collect()

            dates = {"train_stop": ds.dates_stop, "validation": ds.dates_val}
            no_d01 = {"train_stop": ~ds.X_stop["has_d01_applprev_records"].to_numpy(bool), "validation": ~ds.X_val["has_d01_applprev_records"].to_numpy(bool)}
            report["metrics"] = evaluate(scores, y, dates, ac3["groups"], no_d01)
        except Blocked as exc:
            report["blocked"] = str(exc)
        except Exception as exc:  # any unexpected error is a FAIL too: keep files, record evidence, never retry
            import traceback
            report["blocked"] = f"unexpected error: {exc!r}"
            report["traceback"] = traceback.format_exc()
    pkl = sum(1 for _ in out_dir.rglob("*.pkl")) if out_dir.exists() else 0
    report["meta"] = {"runtime_seconds": round(time.monotonic() - t_start, 1), "peak_uss_gb": round(ram.gb, 3), "pkl_files": pkl,
                      "git_commit": git_commit(), "timestamp_utc": datetime.now(timezone.utc).isoformat(), "runtime_versions": runtime_versions()}
    ac7 = post_check(report, pre["baseline_pin"], out_dir)
    if "blocked" in report:
        if out_dir.exists():
            jdump(out_dir / "run_blocked.json", report)
        print(f"BLOCKED: {report['blocked']}; AC-7 {'PASS' if ac7 else 'FAIL'}")
        return 1

    report["n_features"] = {"A": 134, **{c: R.EXPECTED_N[c] for c in R.FIT_CONFIGS}}
    report["acceptance"]["AC-5"] = "PASS" if all(all(v["ac5"].values()) for v in report["fits"].values()) and ram.gb < USS_CAP_GB and pkl == 0 else "FAIL"
    report.update({"spec_id": R.SPEC_ID, "decision": R.DEC_ID, "label": "POST-LOCKBOX EXPLORATORY", "promotion": "NONE",
                   "c_name": R.C_NAME, "holm_family_m": len(R.HOLM_PAIRS), "test_split_read": False, "limitations": LIMITATIONS})
    ev = report["metrics"]
    need = ("roc_auc", "ap", "log_loss", "brier", "ece_10", "mean_pd", "default_rate")
    report["acceptance"]["AC-6"] = "PASS" if (
        all(all(k in ev["per_model"][m][sp]["calibrated"] for k in need) and len(ev["per_model"][m][sp]["deciles_calibrated"]) == 10
            for m in ("A", "B", "B_R", "C") for sp in EVAL)
        and all(ev["monthly"][sp] and ev["weekly_gini"][sp]["n_weeks"] > 0 and len(ev["subgroups"][sp]) == 5 for sp in EVAL)
        and len(ev["delong_holm_validation"]) == 5 and report["holm_family_m"] == 5
        and report["label"] == "POST-LOCKBOX EXPLORATORY" and report["promotion"] == "NONE"
        and report["c_name"] == "Conservative Feature Subset — within R-P0-02 scope") else "FAIL"
    report["acceptance"]["AC-7"] = "PASS" if ac7 else "FAIL"
    jdump(REPO_ROOT / (R.REPORT_STEM + ".json"), report)
    write_report(report)
    write_candidate(report, out_dir)
    print(json.dumps({"acceptance": report["acceptance"], "meta": report["meta"]}, indent=2, default=str))
    return 0 if all(v == "PASS" for v in report["acceptance"].values()) else 1


def write_candidate(report: dict[str, Any], out_dir: Path) -> None:
    files = CODE_FILES + [R.REPORT_STEM + ".md", R.REPORT_STEM + ".json"]
    files += sorted(p.relative_to(REPO_ROOT).as_posix() for p in out_dir.rglob("*") if p.is_file())
    jdump(REPO_ROOT / R.CANDIDATE, {
        "candidate_id": f"CR_V5_PIT_REMEDIATION_{datetime.now(timezone.utc):%Y%m%d}", "task": "TASK-02C-V5-PIT-REMEDIATION", "spec_id": R.SPEC_ID,
        "plan_sha256_canonical": report["preflight"]["plan_sha256_canonical"], "baseline_pin": report["preflight"]["baseline_pin"],
        "decision": R.DEC_ID, "label": "POST-LOCKBOX EXPLORATORY", "promotion": "NONE", "timestamp_utc": report["meta"]["timestamp_utc"],
        "file_inventory": {rel: {"sha256": R.file_sha256(REPO_ROOT / rel), "size_bytes": (REPO_ROOT / rel).stat().st_size} for rel in files},
        "acceptance": report["acceptance"], "meta": report["meta"],
    })


if __name__ == "__main__":
    raise SystemExit(main())
