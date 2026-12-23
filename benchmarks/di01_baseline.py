"""DI-01 CP0: read-only PD parity baseline over all 226,794 VALIDATION cases.

Sources (V5 Clean + Platt; nothing is retrained, recalibrated or re-thresholded):
  O  offline   models/challenger_v5/calibrated/predictions_validation_calibrated.parquet (y_prob_platt)
  C  cached    tbl_dual_validation.challenger_pd (queue / senior authority / override governance)
  L  live      Gold row -> DualModelEngine._row_to_matrix -> booster -> Platt (case detail / What-If)
  S  serialized _clamp_pd(x) (6 dp) as returned in ModelScoreDetail.pd; S_L = detail, S_C = queue

Safety: sqlite3.connect is disabled and CaseDataRepository gets a tripwire audit repo, so the official
audit DB cannot be opened; its files are hashed before/after anyway. Only VALIDATION parquet is read.
Process-tree RAM is sampled every 100 ms and the run hard-stops above 3.5 GB.

Usage: .venv/Scripts/python.exe benchmarks/di01_baseline.py --out reports/di01
For another served model pass its candidate manifest, which then supplies the pins, the offline predictions
(columns raw_pd, calibrated_pd) and the predictor count: --manifest models/web_prototype_b/candidate_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
RAM_LIMIT_BYTES = 3_500_000_000
N_VALIDATION = 1_526_659 - 1_070_762 - 229_103  # 226,794 (CLAUDE.md reference numbers)
BOUNDARIES = (0.03, 0.08, 0.15)
NEAR = 1e-4
TOLS = (1e-8, 1e-6, 1e-4)
BATCH = 10_000
REF_SAMPLE = 1_000
SEED = 20261205

# CP0 pins (sha256 prefixes recorded during CP0 preparation on HEAD 788f1c8).
PINS = {
    "models/challenger_v5/model.txt": "58979fd0db31df6e",
    "models/challenger_v5/calibrated/calibrator_params.json": "01aa15dc09219808",
    "models/challenger_v5/categorical_vocabulary_v2.json": "03c1387519bcbc9c",
    "models/challenger_v5/feature_list.json": "ad865b0d5396b869",
    "models/challenger_v5/predictions_validation_clean_3way.parquet": "7ac51fde80316003",
    "models/challenger_v5/calibrated/predictions_validation_calibrated.parquet": "7917021bd46e5598",
    "../credit-risk-data/03_gold/foundation/releases/GREL_20261118_foundation_w4_rev1/gold_release_manifest.json": "af59f48caa1e1861",
    "../credit-risk-data/03_gold/foundation/releases/GREL_20261118_foundation_w4_rev1/scaffolds/validation_scaffold.parquet": "17338723551c11a4",
}
SENIOR_SCENARIOS = (("APPROVE", None), ("ESCALATE", None), ("OVERRIDE", 0.02), ("OVERRIDE", 0.10), ("OVERRIDE", 0.20))


# --- safety tripwires (installed before credit_risk.api is imported) --------------------------------------------------
def _no_sqlite(*_a, **_k):
    raise RuntimeError("CP0 tripwire: sqlite3.connect is forbidden (official audit DB must not be opened)")


sqlite3.connect = _no_sqlite  # repository.py calls sqlite3.connect at call time, so this covers every path


class _NoAudit:
    def __getattr__(self, name):
        raise RuntimeError(f"CP0 tripwire: audit_repo.{name} accessed")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_db_state(db: Path) -> dict:
    out = {}
    for p in (db, db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")):
        out[p.name] = {"exists": p.exists(), **({"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns, "sha256": sha256(p)} if p.exists() else {})}
    return out


class TreeRAM(threading.Thread):
    """Sum of RSS (working set) and private bytes over this process and all descendants; hard-stop above the limit."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.root = psutil.Process()
        self.peak_rss = self.peak_private = 0
        self.max_procs = 1
        self._stop = threading.Event()

    def sample(self) -> None:
        rss = priv = 0
        procs = [self.root, *self.root.children(recursive=True)]
        for p in procs:
            try:
                m = p.memory_info()
                rss += m.rss
                priv += getattr(m, "private", m.rss)
            except psutil.Error:
                pass
        self.peak_rss, self.peak_private = max(self.peak_rss, rss), max(self.peak_private, priv)
        self.max_procs = max(self.max_procs, len(procs))
        if max(rss, priv) > RAM_LIMIT_BYTES:
            sys.stderr.write(f"CP0 HARD STOP: process-tree RAM {max(rss, priv) / 1e9:.3f} GB > 3.5 GB\n")
            os._exit(3)

    def run(self) -> None:
        while not self._stop.wait(0.1):
            self.sample()

    def stop(self) -> dict:
        self._stop.set()
        self.sample()
        mi = self.root.memory_info()
        return {
            "process_tree_peak_rss_gb": round(self.peak_rss / 1e9, 3),
            "process_tree_peak_private_gb": round(self.peak_private / 1e9, 3),
            "max_processes_in_tree": self.max_procs,
            "main_process_os_peak_working_set_gb": round(getattr(mi, "peak_wset", 0) / 1e9, 3),
            "limit_gb": RAM_LIMIT_BYTES / 1e9,
            "sampling": "psutil 100 ms, sum over process + recursive children; system-wide RAM not measured",
        }


def build_matrix(df: pd.DataFrame, predictors: list[str], vocab: dict[str, list[str]]) -> np.ndarray:
    """Vectorised mirror of DualModelEngine._row_to_matrix (parity proven per-row on a sample below)."""
    m = np.full((len(df), len(predictors)), np.nan, dtype=np.float32)
    for i, p in enumerate(predictors):
        if p not in df.columns:
            continue
        col = df[p]
        na = col.isna().to_numpy()
        if p in vocab:
            v_map = {cat: idx for idx, cat in enumerate(vocab[p])}
            vals = np.array([v_map.get(v, -2) for v in col.to_numpy(dtype=object)], dtype=np.float64)
            vals[na] = -1
        elif pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_timedelta64_dtype(col):
            vals = np.full(len(col), np.nan)  # float(Timestamp) raises -> NaN in _row_to_matrix
        else:
            vals = pd.to_numeric(col.astype(object), errors="coerce").to_numpy(dtype=np.float64, copy=True)
            vals[na] = np.nan
        m[:, i] = vals.astype(np.float32)
    return m


def delta_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    q = np.percentile(d, [50, 95, 99])
    return {"max": float(d.max()), "p50": float(q[0]), "p95": float(q[1]), "p99": float(q[2]),
            **{f"n_gt_{t:g}": int((d > t).sum()) for t in TOLS}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/di01")
    ap.add_argument("--manifest", default=None, help="candidate_manifest.json of the served model; default: the CP0 V5 pins")
    args = ap.parse_args()
    if args.manifest:
        man = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
        expected_pins = {**{k: v["sha256"] for k, v in man["files"].items()},
                         **{k: v for k, v in PINS.items() if k.startswith("../")}}  # the Gold release is the same
        serving_name = Path(man["serving_predictions"]).name
        offline_path = man["offline_predictions"]
        offline_cols = {"raw_pd": "y_score_uncalibrated", "calibrated_pd": "y_prob_platt"}
        n_predictors = man["n_features"]
        calibrator_path = f"{man['model_dir']}/calibrator_params.json"
        artifacts = {
            "challenger_model_path": f"{man['model_dir']}/model.txt",
            "challenger_feature_list_path": f"{man['model_dir']}/feature_list.json",
            "challenger_training_config_path": f"{man['model_dir']}/training_config.json",
            "challenger_vocab_path": man["categorical_vocabulary"],
            "challenger_predictions_path": man["serving_predictions"],
            "challenger_calibrator_params_path": calibrator_path,
            "candidate_manifest_path": args.manifest,
        }
    else:
        expected_pins = PINS
        serving_name = "predictions_validation_clean_3way.parquet"
        offline_path = "models/challenger_v5/calibrated/predictions_validation_calibrated.parquet"
        offline_cols = {"y_score_uncalibrated": "y_score_uncalibrated", "y_prob_platt": "y_prob_platt"}
        n_predictors = 134
        calibrator_path = "models/challenger_v5/calibrated/calibrator_params.json"
        # APIConfig() defaults follow the served model, so the V5 run names every V5 artifact itself.
        artifacts = {
            "challenger_model_path": "models/challenger_v5/model.txt",
            "challenger_feature_list_path": "models/challenger_v5/feature_list.json",
            "challenger_training_config_path": "models/challenger_v5/training_config_clean_3way.json",
            "challenger_vocab_path": "models/challenger_v5/categorical_vocabulary_v2.json",
            "challenger_predictions_path": "models/challenger_v5/predictions_validation_clean_3way.parquet",
            "challenger_calibrator_params_path": calibrator_path,
            "candidate_manifest_path": "docs/audits/challenger_v5_training_20261118/candidate_manifest.json",
            "stability_report_path": "models/challenger_v5/stability_report_train_vs_val.json",
            "benchmark_report_json_path": "reports/benchmarks/challenger_v5_3way_audit.json",
            "benchmark_report_md_path": "reports/benchmarks/challenger_v5_3way_audit.md",
        }
    out_dir = ROOT / args.out
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    ram = TreeRAM()
    ram.start()

    # 1. Provenance + pins (fail closed before any scoring).
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    porcelain = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    pins = {k: sha256((ROOT / k).resolve()) for k in expected_pins}
    bad = {k: v[:16] for k, v in pins.items() if not v.startswith(expected_pins[k])}
    assert not bad, f"pinned artifact hash mismatch: {bad}"

    from credit_risk.api.config import APIConfig
    from credit_risk.api.policy_guardrails import PolicyEvaluation, evaluate_case_policy, requires_senior_checker_for_decision
    from credit_risk.api.repository import CaseDataRepository, _calculate_fico_score, _clamp_pd, _classify_risk_and_recommendation
    from credit_risk.api.service import DualModelEngine
    from credit_risk.models.calibration import ProbabilityCalibrator

    config = APIConfig(**{name: ROOT / path for name, path in artifacts.items()})
    audit_before = audit_db_state(config.audit_db_path)
    gold_dir = config.gold_release_w4_dir
    assert gold_dir.name == "GREL_20261118_foundation_w4_rev1"
    assert config.challenger_predictions_path.name == serving_name

    # 2. Load serving components exactly as the API does (no AuditRepository, no DecisionSupportService).
    t = time.perf_counter()
    repo = CaseDataRepository(config, _NoAudit())
    engine = DualModelEngine(config)
    assert engine.challenger_calibrator is not None and repo.challenger_calibrator is not None
    timings["load_s"] = round(time.perf_counter() - t, 2)

    con = repo.con
    n_dual, n_dual_ids, dmin, dmax = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT case_id), MIN(date_decision), MAX(date_decision) FROM tbl_dual_validation").fetchone()
    n_gold, n_gold_ids = con.execute("SELECT COUNT(*), COUNT(DISTINCT case_id) FROM tbl_gold_validation").fetchone()
    assert n_dual == n_dual_ids == n_gold == n_gold_ids == N_VALIDATION, (n_dual, n_dual_ids, n_gold, n_gold_ids)
    assert str(dmin) >= "2020-01-01" and str(dmax) <= "2020-04-09", (dmin, dmax)  # VALIDATION window only, no TEST

    # 3. O and C.
    off = pd.read_parquet(ROOT / offline_path, columns=["case_id", *offline_cols]).rename(columns=offline_cols)
    cached = con.execute("SELECT case_id, challenger_pd, challenger_raw_pd, challenger_tier FROM tbl_dual_validation").fetchdf()
    base = cached.merge(off, on="case_id", how="inner", validate="1:1").sort_values("case_id").reset_index(drop=True)
    assert len(base) == N_VALIDATION

    # 4. L in bounded batches through the same booster + calibrator objects as the API.
    t = time.perf_counter()
    preds, vocab, booster = engine.challenger_predictors, engine.challenger_vocab, engine.challenger_booster
    assert len(preds) == n_predictors
    live_ids, live_raw = [], []
    for off_ in range(0, N_VALIDATION, BATCH):
        chunk = con.execute(f"SELECT * FROM tbl_gold_validation ORDER BY case_id LIMIT {BATCH} OFFSET {off_}").fetchdf()
        live_ids.append(chunk["case_id"].to_numpy())
        live_raw.append(booster.predict(build_matrix(chunk, preds, vocab)))
        del chunk
    live = pd.DataFrame({"case_id": np.concatenate(live_ids), "L_raw": np.concatenate(live_raw)})
    live["L"] = engine.challenger_calibrator.predict_proba(live["L_raw"].to_numpy())
    base = base.merge(live, on="case_id", how="inner", validate="1:1")
    assert len(base) == N_VALIDATION
    timings["live_batch_s"] = round(time.perf_counter() - t, 2)

    O, C, L = base["y_prob_platt"].to_numpy(), base["challenger_pd"].to_numpy(), base["L"].to_numpy()
    S_L = np.array([_clamp_pd(x) for x in L])
    S_C = np.array([_clamp_pd(x) for x in C])

    near = np.zeros(N_VALIDATION, bool)
    for b in BOUNDARIES:
        near |= (np.abs(C - b) <= NEAR) | (np.abs(L - b) <= NEAR) | (np.abs(O - b) <= NEAR)

    # 5. Per-row reference parity: batch path vs the API's own per-row functions (random sample + every near-boundary case).
    t = time.perf_counter()
    rng = np.random.default_rng(SEED)
    ref_idx = np.union1d(rng.choice(N_VALIDATION, REF_SAMPLE, replace=False), np.nonzero(near)[0])
    mat_mismatch, raw_ref_d, cal_ref_d = [], [], []
    for i in ref_idx:
        cid = int(base.at[i, "case_id"])
        row_df = repo.get_gold_feature_row(cid)
        m_ref = engine._row_to_matrix(row_df.iloc[0], preds, vocab)
        m_bat = build_matrix(row_df, preds, vocab)
        if not np.array_equal(m_ref, m_bat, equal_nan=True):
            mat_mismatch.append(cid)
        raw_ref_d.append(abs(engine.predict_challenger_raw(row_df) - base.at[i, "L_raw"]))
        cal_ref_d.append(abs(engine.predict_challenger(row_df) - L[i]))
    ref = {"n_checked": int(len(ref_idx)), "n_near_boundary_included": int(near.sum()),
           "matrix_mismatches": mat_mismatch[:50], "n_matrix_mismatches": len(mat_mismatch),
           "max_abs_raw_delta_vs_predict_challenger_raw": float(max(raw_ref_d)),
           "max_abs_cal_delta_vs_predict_challenger": float(max(cal_ref_d))}
    assert not mat_mismatch, f"batch matrix != _row_to_matrix for {len(mat_mismatch)} cases"
    timings["ref_parity_s"] = round(time.perf_counter() - t, 2)

    # 6. Continuous parity.
    parity = {
        "O_vs_C": delta_stats(O, C), "O_vs_L": delta_stats(O, L), "C_vs_L": delta_stats(C, L),
        "L_vs_S_L": delta_stats(L, S_L), "C_vs_S_C": delta_stats(C, S_C),
        "raw_offline_parquet_vs_raw_cached": delta_stats(base["y_score_uncalibrated"].to_numpy(), base["challenger_raw_pd"].to_numpy()),
        "raw_cached_vs_raw_live": delta_stats(base["challenger_raw_pd"].to_numpy(), base["L_raw"].to_numpy()),
        "raw_offline_parquet_vs_raw_live": delta_stats(base["y_score_uncalibrated"].to_numpy(), base["L_raw"].to_numpy()),
    }

    # 7. Discrete outcomes with the API's own functions.
    def discrete(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tr = [_classify_risk_and_recommendation(float(v)) for v in x]
        return (np.array([a.value for a, _ in tr]), np.array([b.value for _, b in tr]),
                np.array([_calculate_fico_score(float(v)) for v in x]))

    D = {k: discrete(v) for k, v in {"O": O, "C": C, "L": L, "S_L": S_L, "S_C": S_C}.items()}
    sql_tier = base["challenger_tier"].to_numpy()
    ids = base["case_id"].to_numpy()

    def cmp(a: str, b: str) -> dict:
        out = {}
        for j, name in enumerate(("tier", "recommendation", "score")):
            mm = D[a][j] != D[b][j]
            out[name] = {"n": int(mm.sum()), "case_ids": ids[mm][:50].tolist()}
        return out

    discrete_cmp = {"C_vs_L (queue vs detail)": cmp("C", "L"), "O_vs_C": cmp("O", "C"), "O_vs_L": cmp("O", "L"),
                    "L_vs_S_L (detail classification vs re-derived from serialized pd)": cmp("L", "S_L"),
                    "C_vs_S_C (queue classification vs re-derived from serialized pd)": cmp("C", "S_C")}
    sql_mm = sql_tier != D["C"][0]
    discrete_cmp["sql_tier_vs_python_tier_on_C"] = {"n": int(sql_mm.sum()), "case_ids": ids[sql_mm][:50].tolist()}

    # 8. Senior authority: PD enters only via classify_override_direction (0.03 / 0.15). Isolate it with an empty policy,
    # then re-evaluate every flipped case with its real case policy (same inputs as DecisionSupportService._case_policy).
    empty = PolicyEvaluation(False, False, False, (), "")
    senior = {}
    for action, ovr in SENIOR_SCENARIOS:
        f = {k: np.array([requires_senior_checker_for_decision(empty, action, ovr, float(v))[0] for v in x])
             for k, x in {"C": C, "L": L, "S_L": S_L}.items()}
        for pair in (("C", "L"), ("L", "S_L")):
            flip = np.nonzero(f[pair[0]] != f[pair[1]])[0]
            full = []
            for i in flip:
                app = repo.get_dual_applicant_detail(int(ids[i]))
                pol = evaluate_case_policy(
                    credit_amount=app.credit_amount if app else None, dsr=app.dsr if app else None,
                    cba_active_overdue_max=app.cba_active_overdue_max if app else None,
                    bureau_unavailable=config.simulate_bureau_outage or not repo.has_bureau_sources(),
                    credit_amount_threshold=config.senior_approval_credit_amount_threshold,
                    dsr_block_threshold=config.guardrail_dsr_max_pct)
                a = requires_senior_checker_for_decision(pol, action, ovr, float({"C": C, "L": L, "S_L": S_L}[pair[0]][i]))[0]
                b = requires_senior_checker_for_decision(pol, action, ovr, float({"C": C, "L": L, "S_L": S_L}[pair[1]][i]))[0]
                if a != b:
                    full.append(int(ids[i]))
            senior[f"{action}/{ovr}/{pair[0]}_vs_{pair[1]}"] = {
                "pd_component_flips": int(len(flip)), "final_senior_flips": len(full), "case_ids": full[:50]}

    # 9. Near-boundary register (every case within 1e-4 of 3% / 8% / 15% under any source).
    bidx = np.nonzero(near)[0]
    boundary_cases = [{"case_id": int(ids[i]), "O": float(O[i]), "C": float(C[i]), "L": float(L[i]), "S_L": float(S_L[i]),
                       "tier_C": D["C"][0][i], "tier_L": D["L"][0][i], "tier_S_L": D["S_L"][0][i],
                       "rec_C": D["C"][1][i], "rec_L": D["L"][1][i]} for i in bidx]
    boundary_summary = {f"{b:g}": {k: int((np.abs(v - b) <= NEAR).sum()) for k, v in {"O": O, "C": C, "L": L}.items()} for b in BOUNDARIES}

    timings["total_s"] = round(time.perf_counter() - t0, 2)
    ram_report = ram.stop()
    audit_after = audit_db_state(config.audit_db_path)
    assert audit_before == audit_after, "official audit DB changed"

    report = {
        "task": "DI-01 CP0 PD baseline (read-only, VALIDATION only)",
        "provenance": {"head": head, "porcelain_sha256": hashlib.sha256(porcelain.encode()).hexdigest(),
                       "porcelain_entries": len(porcelain.splitlines()), "pins_sha256": pins,
                       "calibrator": ProbabilityCalibrator.load_json(ROOT / calibrator_path).params,
                       "n_cases": N_VALIDATION, "date_range": [str(dmin), str(dmax)], "n_predictors": len(preds)},
        "parity": parity, "reference_parity": ref, "discrete": discrete_cmp, "senior_authority": senior,
        "boundary_summary_within_1e-4": boundary_summary, "boundary_cases": boundary_cases,
        "resources": {**ram_report, **timings},
        "safety": {"sqlite3_connect_disabled": True, "audit_repo": "tripwire (no AuditRepository constructed)",
                   "official_audit_db_unchanged": True, "official_audit_db": audit_before},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cp0_pd_baseline.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["# DI-01 CP0 — PD parity baseline (VALIDATION, 226,794 cases)", "",
          f"HEAD `{head}` · {len(porcelain.splitlines())} working-tree entries · runtime {timings['total_s']} s · "
          f"process-tree peak RSS {ram_report['process_tree_peak_rss_gb']} GB / private {ram_report['process_tree_peak_private_gb']} GB", "",
          "| pair | max | p50 | p95 | p99 | >1e-8 | >1e-6 | >1e-4 |", "|---|---|---|---|---|---|---|---|"]
    for k, s in parity.items():
        md.append(f"| {k} | {s['max']:.3e} | {s['p50']:.3e} | {s['p95']:.3e} | {s['p99']:.3e} | {s['n_gt_1e-08']} | {s['n_gt_1e-06']} | {s['n_gt_0.0001']} |")
    md += ["", "## Discrete mismatches", ""]
    for k, v in discrete_cmp.items():
        md.append(f"- {k}: " + (f"{v['n']}" if "n" in v else ", ".join(f"{n}={d['n']}" for n, d in v.items())))
    md += ["", "## Senior authority flips (PD component / final with real policy)", ""]
    md += [f"- {k}: {v['pd_component_flips']} / {v['final_senior_flips']}" for k, v in senior.items()]
    md += ["", f"Reference parity: {ref['n_checked']} cases, matrix mismatches {ref['n_matrix_mismatches']}, "
           f"max raw delta {ref['max_abs_raw_delta_vs_predict_challenger_raw']:.3e}, max cal delta {ref['max_abs_cal_delta_vs_predict_challenger']:.3e}",
           f"Near-boundary (±1e-4) cases: {len(boundary_cases)} — full list in cp0_pd_baseline.json",
           "Official audit DB: unchanged (sha256/mtime/size); sqlite3.connect disabled during the run."]
    (out_dir / "cp0_pd_baseline.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
