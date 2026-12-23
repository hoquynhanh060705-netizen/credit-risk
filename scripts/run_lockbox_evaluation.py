"""Lockbox runner (SPEC-LOCKBOX-EVAL-V1.1, DEC-FINAL-TEST-001).

    .venv\\Scripts\\python.exe scripts/run_lockbox_evaluation.py --mode dry-run [--reuse-work]
    .venv\\Scripts\\python.exe scripts/run_lockbox_evaluation.py --mode phase5a      (blind scoring; then git commit the manifest)
    .venv\\Scripts\\python.exe scripts/run_lockbox_evaluation.py --mode phase5b      (one-shot label reveal)

Dry-Run: score VALIDATION and TRAIN_STOP through `credit_risk.lockbox.pipeline.score_split` (4 isolated phases from Silver), then
  gate 1  max |lockbox - locked reference| < 1e-6 for each of the 6 streams on both splits,
  gate 2  per-source non-null coverage (applprev, cba, cbb, person, static) of the rebuilt 134 columns == the locked V5 matrix, exactly,
  gate 3  peak USS of every phase subprocess < 3.5 GB,
plus layer-by-layer parity diagnostics (X134, P2, E06, E08, TabM, LightGBM members). Only when every gate passes are the six VALIDATION
intercept shifts (M6) fitted and locked in models/challenger_v5/lockbox_val_shifts.json. Report: reports/lockbox/dry_run_parity_report.{md,json}.

Phase 5A (M5, no label is read): verify every lock, score the quarantined split blind, export the 6 prediction files + label-free case metadata
to models/challenger_v5/lockbox_test/, run the X_test monotonicity audit of V5-SR11-7-Clean, write reports/lockbox/test_predictions_manifest.json
(refuses to run when it exists). Phase 5B: only after that manifest is committed; reveals the labels once through
evaluate.load_lockbox_labels_phase_5b and writes reports/lockbox/lockbox_final_report.{md,json} (refuses to run when it exists).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from credit_risk.lockbox import contracts as C  # noqa: E402
from credit_risk.lockbox import evaluate as EV  # noqa: E402
from credit_risk.lockbox import pipeline as P  # noqa: E402

WORK = REPO_ROOT / ".tmp" / "lockbox" / "dry_run"
REPORT = REPO_ROOT / "reports" / "lockbox" / "dry_run_parity_report"
EXPECTED_ROWS = {"VALIDATION": 226_794, "TRAIN_STOP": 241_856}
SPLIT_ORDER = ("VALIDATION", "TRAIN_STOP")
V5 = REPO_ROOT / C.V5
COVERAGE_GROUPS = {  # source table family -> W4 column predicate
    "applprev": lambda c: c.startswith(("d01_applprev", "has_d01_applprev")),
    "cba": lambda c: c.startswith(("cba_", "has_credit_bureau_a")),
    "cbb": lambda c: c.startswith(("cbb_", "has_credit_bureau_b")),
    "person": lambda c: c.startswith("person_"),
    "static": lambda c: c.startswith("static_"),
}


def fail(msg: str) -> None:
    raise SystemExit(f"LOCKBOX FAIL-CLOSED: {msg}")


def locked_matrix_dir() -> Path:
    for d in (C.real_data_root() / "03_gold" / "model_matrices" / "v5_rev1", REPO_ROOT / "kaggle_staging" / "data"):
        if (d / "X_validation_v2.parquet").is_file():
            return d
    fail("locked V5 matrix folder not found")
    raise AssertionError


def verify_locked_matrix(mdir: Path) -> None:
    manifest = json.loads((V5 / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest["test_rows"] != 0:
        fail("matrix_manifest test_rows != 0")
    for sp in ("validation", "train_stop"):
        name = f"X_{sp}_v2.parquet"
        if C.sha256_file(mdir / name) != manifest["files"][name]["sha256"]:
            fail(f"{mdir / name}: SHA-256 differs from matrix_manifest.json")


# ---------------------------------------------------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------------------------------------------------
def _aligned(ours: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    if len(ours) != len(ref) or set(ours["case_id"]) != set(ref["case_id"]):
        raise ValueError(f"case_id sets differ ({len(ours)} vs {len(ref)} rows)")
    return ref.set_index("case_id").loc[ours["case_id"].to_numpy()].reset_index()


def compare_numeric(ours: pd.DataFrame, ref: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Per-column max |diff| (NaN == NaN), number of differing cells and NaN-pattern mismatches."""
    ref = _aligned(ours, ref)
    out, worst = {}, 0.0
    for c in cols:
        a, b = ours[c].to_numpy(np.float64), ref[c].to_numpy(np.float64)
        na, nb = np.isnan(a), np.isnan(b)
        both = ~na & ~nb
        d = np.abs(a[both] - b[both])
        mx = float(d.max()) if d.size else 0.0
        out[c] = {"max_abs_diff": mx, "cells_diff": int((d > 0).sum()), "nan_mismatch": int((na != nb).sum())}
        worst = max(worst, mx if not out[c]["nan_mismatch"] else float("inf"))
    n_bad = sum(1 for v in out.values() if v["cells_diff"] or v["nan_mismatch"])
    return {"n_columns": len(cols), "columns_not_identical": n_bad, "max_abs_diff": worst,
            "worst_columns": sorted(((k, v) for k, v in out.items() if v["cells_diff"] or v["nan_mismatch"]), key=lambda kv: -kv[1]["max_abs_diff"])[:5]}


def compare_x(ours: pd.DataFrame, ref: pd.DataFrame, vocab: dict[str, list[str]]) -> dict[str, Any]:
    num = [c for c in ours.columns if c != "case_id" and c not in vocab]
    res = compare_numeric(ours, ref, num)
    ref = _aligned(ours, ref)
    cat_bad = {c: int((ours[c].astype(object).fillna("<NA>").to_numpy() != ref[c].astype(object).fillna("<NA>").to_numpy()).sum()) for c in vocab}
    res["categorical_cells_diff"] = {c: n for c, n in cat_bad.items() if n}
    res["identical"] = res["columns_not_identical"] == 0 and not res["categorical_cells_diff"]
    return res


def coverage(x: pd.DataFrame) -> dict[str, dict[str, float]]:
    cols = [c for c in x.columns if c != "case_id"]
    return {g: {c: float(x[c].notna().mean()) for c in cols if pred(c)} for g, pred in COVERAGE_GROUPS.items()}


def stream_parity(split: str, work: Path) -> dict[str, Any]:
    from credit_risk.models.calibration import ProbabilityCalibrator

    out = {}
    for s in C.STREAMS:
        ours = pd.read_parquet(work / "streams" / f"{s}.parquet")
        rel, col, platt = C.REFERENCES[s][split]
        ref = pd.read_parquet(REPO_ROOT / rel, columns=["case_id", col]).rename(columns={col: "ref"})
        if platt:
            cal = json.loads((V5 / "calibrated/calibrator_params.json").read_text(encoding="utf-8"))["calibrators"]["platt"]
            ref["ref"] = ProbabilityCalibrator.from_dict(cal).predict_proba(ref["ref"].to_numpy())
        ref = _aligned(ours, ref)
        d = np.abs(ours["y_score"].to_numpy(np.float64) - ref["ref"].to_numpy(np.float64))
        out[s] = {"reference": rel, "column": col + (" (+ V5 Platt)" if platt else ""), "rows": len(ours), "max_abs_diff": float(d.max()),
                  "rows_over_tol": int((d >= C.PARITY_TOL).sum()), "pass": bool(d.max() < C.PARITY_TOL)}
    return out


def layer_parity(split: str, work: Path, mdir: Path, vocab: dict[str, list[str]]) -> tuple[dict[str, Any], dict[str, Any]]:
    from credit_risk.models import bureau_depth2_p2_e09 as D
    from credit_risk.models import hetero_gnn_e08 as G
    from credit_risk.models import sequence_e06_e07 as S

    sp = split.lower()
    x_ours = P.load_x(P.LockboxContext(split, "", "", str(work)))
    x_ref = pd.read_parquet(mdir / f"X_{sp}_v2.parquet")
    for col, cats in vocab.items():
        x_ref[col] = x_ref[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
    layers = {"x_w4_134": compare_x(x_ours, x_ref, vocab)}
    cov_ours, cov_ref = coverage(x_ours), coverage(x_ref)
    cov = {g: {"columns": len(cov_ours[g]), "max_abs_rate_diff": max((abs(cov_ours[g][c] - cov_ref[g][c]) for c in cov_ours[g]), default=0.0),
               "mean_non_null_rate": float(np.mean(list(cov_ours[g].values()))) if cov_ours[g] else float("nan")} for g in COVERAGE_GROUPS}
    for g in cov:
        cov[g]["pass"] = cov[g]["max_abs_rate_diff"] == 0.0 and cov[g]["columns"] > 0
    del x_ours, x_ref
    f = work / "features"
    pairs = {
        "p2_depth2_28": (f / "p2_depth2.parquet", V5 / f"depth2/features_{sp}_p2_depth2.parquet", D.FEATURES),
        "e06_gru_4": (f / "e06.parquet", V5 / f"sequence/features_{sp}_e06_e07.parquet", S.E06_COLS + ["seq_capped"]),
        "e08_static_8": (f / "e08_static.parquet", V5 / f"hetero_gnn/features_{sp}_e08_static.parquet", G.E08_STATIC_COLS),
        "e08_gnn_sup_12": (f / "e08_sup.parquet", V5 / f"hetero_gnn/features_{sp}_e08_hetero_gnn.parquet", G.E08_SUP_COLS),
    }
    for name, (a, b, cols) in pairs.items():
        layers[name] = compare_numeric(pd.read_parquet(a), pd.read_parquet(b, columns=["case_id"] + cols), cols)
    tabm = pd.read_parquet(f / "tabm.parquet")
    for s in P.TABM_SEEDS:
        ref = pd.read_parquet(V5 / f"tabm/predictions_{sp}_tabm_mini_ple_seed{s}.parquet", columns=["case_id", "y_score"]).rename(columns={"y_score": f"tabm_seed{s}"})
        layers[f"tabm_seed{s}"] = compare_numeric(tabm, ref, [f"tabm_seed{s}"])
    members = pd.read_parquet(f / "lgbm_members.parquet")
    for m, rel in (("lgbm_p2_seq", f"depth2/predictions_{sp}_lgbm_p2_seq.parquet"), ("lgbm_p2_e08_full", f"hetero_gnn/predictions_{sp}_lgbm_p2_e08_full.parquet"),
                   ("lgbm_e10_no_emb", f"e10_routing/predictions_{sp}_lgbm_e10_no_emb.parquet")):
        layers[m] = compare_numeric(members, pd.read_parquet(V5 / rel, columns=["case_id", "y_score"]).rename(columns={"y_score": m}), [m])
    raw = pd.read_parquet(f / "v5_raw.parquet")
    layers["v5_clean_raw"] = compare_numeric(raw, pd.read_parquet(V5 / f"predictions_{sp}_clean_3way.parquet", columns=["case_id", "y_score"]).rename(
        columns={"y_score": "v5_clean_raw"}), ["v5_clean_raw"])
    layers["v5_sr11_7_clean_raw"] = compare_numeric(raw, pd.read_parquet(V5 / f"sr11_7_clean/predictions_{sp}.parquet", columns=["case_id", "raw_pd"]).rename(
        columns={"raw_pd": "v5_sr11_7_clean_raw"}), ["v5_sr11_7_clean_raw"])
    return layers, cov


# ---------------------------------------------------------------------------------------------------------------------
# shifts (M6): fitted only after every gate passed, on the Lockbox's own VALIDATION streams
# ---------------------------------------------------------------------------------------------------------------------
def fit_val_shifts(work: Path, mdir: Path) -> dict[str, Any]:
    from credit_risk.models.calibration import ProbabilityCalibrator

    streams = {s: pd.read_parquet(work / "streams" / f"{s}.parquet") for s in C.STREAMS}
    case_id = streams[C.STREAMS[0]]["case_id"].to_numpy()
    y = EV.load_lockbox_labels_phase_5b("VALIDATION", case_id, silver_release_id=C.LOCKED_SILVER_RELEASE, data_root=C.real_data_root())
    y_locked = pd.read_parquet(mdir / "y_validation_v2.parquet", columns=["case_id", "target"]).set_index("case_id").loc[case_id, "target"].to_numpy()
    if not np.array_equal(y, y_locked):
        fail("Silver VALIDATION labels differ from the locked y_validation_v2.parquet")
    shifts = {}
    for s, df in streams.items():
        if not np.array_equal(df["case_id"].to_numpy(), case_id):
            fail(f"{s}: case order differs between streams")
        cal = ProbabilityCalibrator(method="shift").fit(df["y_score"].to_numpy(), y)
        shifts[s] = {"b": float(cal.params["b"]), "method": "shift", "A": 1.0}
    data = {"spec_id": C.SPEC_ID, "decision": C.DEC_ID, "fit_split": "VALIDATION", "fit_rows": int(len(y)), "applied_to": "the 6 calibrated / ensemble PD streams",
            "label": "frozen before Phase 5A; 0 fit on the quarantined split", "shifts": shifts,
            "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    path = REPO_ROOT / C.VAL_SHIFTS
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if set(EV.load_val_shifts()) != set(C.STREAMS):
        fail("lockbox_val_shifts.json does not round-trip")
    return {"path": C.VAL_SHIFTS, "sha256": C.sha256_file(path), "shifts": {k: v["b"] for k, v in shifts.items()}}


# ---------------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------------
def write_report(rep: dict[str, Any]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    g = rep["gates"]
    md = [f"# Lockbox Dry-Run Parity Gate — {C.SPEC_ID} / {C.DEC_ID} ({rep['dec_status']})", "",
          f"- Spec SHA-256 `{C.SPEC_SHA256}`; Silver `{C.LOCKED_SILVER_RELEASE}`; git `{rep['git_commit'][:12]}`; {rep['timestamp_utc']}.",
          "- Splits scored: VALIDATION, TRAIN_STOP only. **0 rows of the quarantined split were read** (`test_rows = 0`).",
          f"- **Overall: {'PASS' if g['all_pass'] else 'FAIL'}** — stream parity {g['stream_parity']}, Silver coverage {g['coverage']}, "
          f"USS < {C.USS_CAP_GB} GB {g['uss']}, row counts {g['rows']}.", "",
          "## 1. Six streams: max |Lockbox − locked reference| (gate < 1e-6)", "",
          "| # | Stream | VALIDATION | rows ≥ 1e-6 | TRAIN_STOP | rows ≥ 1e-6 | Result |", "|---|---|---:|---:|---:|---:|:---:|"]
    for i, s in enumerate(C.STREAMS, 1):
        v, t = rep["splits"]["VALIDATION"]["streams"][s], rep["splits"]["TRAIN_STOP"]["streams"][s]
        md.append(f"| {i} | `{s}` | {v['max_abs_diff']:.3e} | {v['rows_over_tol']} | {t['max_abs_diff']:.3e} | {t['rows_over_tol']} | "
                  f"{'PASS' if v['pass'] and t['pass'] else 'FAIL'} |")
    md += ["", "## 2. Peak USS per phase subprocess (gate < 3.5 GB)", "", "| Split | Phase 1 Gold | Phase 2 V5/SR | Phase 3 P2/E06/E08/TabM | Phase 4 stacks | Total s |",
           "|---|---:|---:|---:|---:|---:|"]
    for sp in SPLIT_ORDER:
        ph = rep["splits"][sp]["phases"]
        md.append(f"| {sp} | " + " | ".join(f"{ph[str(n)]['peak_uss_gb']:.3f} GB ({ph[str(n)]['seconds']:.0f} s)" for n in (1, 2, 3, 4))
                  + f" | {sum(ph[str(n)]['seconds'] for n in (1, 2, 3, 4)):.0f} |")
    md += ["", "## 3. Silver source coverage parity (non-null rate of the rebuilt 134 columns vs locked matrix; gate = exact)", "",
           "| Split | " + " | ".join(COVERAGE_GROUPS) + " |", "|---|" + "---:|" * len(COVERAGE_GROUPS)]
    for sp in SPLIT_ORDER:
        cov = rep["splits"][sp]["coverage"]
        md.append(f"| {sp} | " + " | ".join(f"{cov[k]['mean_non_null_rate']:.4f} (Δ {cov[k]['max_abs_rate_diff']:.1e}, {cov[k]['columns']} cols)" for k in COVERAGE_GROUPS) + " |")
    md += ["", "## 4. Layer-by-layer diagnostics (max |diff|, differing columns)", "", "| Layer | VALIDATION | TRAIN_STOP |", "|---|---|---|"]
    for layer in rep["splits"]["VALIDATION"]["layers"]:
        cells = []
        for sp in SPLIT_ORDER:
            L = rep["splits"][sp]["layers"][layer]
            cells.append(f"{L['max_abs_diff']:.3e} ({L['columns_not_identical']}/{L['n_columns']} cols)")
        md.append(f"| `{layer}` | " + " | ".join(cells) + " |")
    md += ["", "## 5. Frozen VALIDATION intercept shifts (M6)", ""]
    if rep.get("val_shifts"):
        md += [f"- `{rep['val_shifts']['path']}` SHA-256 `{rep['val_shifts']['sha256']}`", "", "| Stream | b |", "|---|---:|"]
        md += [f"| `{k}` | {v:+.6f} |" for k, v in rep["val_shifts"]["shifts"].items()]
    else:
        md.append("- NOT WRITTEN: a Dry-Run gate failed (fail-closed).")
    md += ["", "## 6. Locked artifacts", "", f"- {len(C.ARTIFACT_PINS)} SHA-256 pins verified before every scoring run (incl. `{C.E08_SCALERS}` = "
           f"`{C.ARTIFACT_PINS[C.E08_SCALERS]}`).", ""]
    REPORT.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")


def dry_run(reuse_work: bool) -> int:
    if C.sha256_file(REPO_ROOT / C.SPEC_PATH) != C.SPEC_SHA256:
        fail(f"{C.SPEC_PATH} differs from the approved {C.SPEC_ID}")
    if not (REPO_ROOT / C.E08_SCALERS).exists():  # L6: one-off extraction from the locked audit, then pinned in contracts
        (REPO_ROOT / C.E08_SCALERS).write_text(json.dumps(C.extract_e08_scalers(), indent=2), encoding="utf-8")
    C.verify_pins(C.ARTIFACT_PINS)
    C.load_e08_scalers()
    mdir = locked_matrix_dir()
    verify_locked_matrix(mdir)
    vocab = P.load_vocab()
    t0 = time.monotonic()
    rep: dict[str, Any] = {"spec_id": C.SPEC_ID, "spec_sha256": C.SPEC_SHA256, "dec_status": C.decision_status(), "silver_release_id": C.LOCKED_SILVER_RELEASE,
                           "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip(),
                           "timestamp_utc": datetime.now(timezone.utc).isoformat(), "test_rows": 0, "splits": {}}
    for split in SPLIT_ORDER:
        work = WORK / split.lower()
        done = work / "score_result.json"
        if reuse_work and done.is_file():
            scored = json.loads(done.read_text(encoding="utf-8"))
            print(f"[{split}] re-using {work}", flush=True)
        else:
            print(f"[{split}] scoring through the 4 Lockbox phases ...", flush=True)
            scored = P.score_split(split, silver_release_id=C.LOCKED_SILVER_RELEASE, data_root=C.real_data_root(), work_dir=work)
        streams = stream_parity(split, work)
        layers, cov = layer_parity(split, work, mdir, vocab)
        rows = scored["phases"]["1"]["rows"] if "1" in scored["phases"] else scored["phases"][1]["rows"]
        rep["splits"][split] = {"rows": rows, "phases": {str(k): v for k, v in scored["phases"].items()}, "streams": streams, "coverage": cov, "layers": layers}
        print(f"[{split}] rows {rows}; stream max |diff| " + ", ".join(f"{s} {v['max_abs_diff']:.2e}" for s, v in streams.items()), flush=True)
    S = rep["splits"]
    gates = {
        "stream_parity": all(v["pass"] for sp in S.values() for v in sp["streams"].values()),
        "coverage": all(v["pass"] for sp in S.values() for v in sp["coverage"].values()),
        "uss": all(ph["peak_uss_gb"] < C.USS_CAP_GB for sp in S.values() for ph in sp["phases"].values()),
        "rows": all(S[sp]["rows"] == n for sp, n in EXPECTED_ROWS.items()),
    }
    gates["all_pass"] = all(gates.values())
    rep["gates"] = gates
    if gates["all_pass"]:
        rep["val_shifts"] = fit_val_shifts(WORK / "validation", mdir)
    rep["runtime_seconds"] = round(time.monotonic() - t0, 1)
    write_report(rep)
    print(json.dumps({"gates": gates, "val_shifts": rep.get("val_shifts", "NOT WRITTEN"), "report": str(REPORT.relative_to(REPO_ROOT)) + ".{md,json}"}, indent=2))
    return 0 if gates["all_pass"] else 1


# ---------------------------------------------------------------------------------------------------------------------
# Phase 5A: blind scoring of the quarantined split (no label is read)
# ---------------------------------------------------------------------------------------------------------------------
QUARANTINED = "QUARANTINED_INTERNAL_TEST"
TEST_ROWS = 229_103
TRAIN_STOP_ROWS = 241_856
WORK_5A = REPO_ROOT / ".tmp" / "lockbox" / "phase5a"
ROUTING_POLICY = C.V5 + "e10_routing/routing_policy_e10.json"
CHAMPION_A_METRICS = "models/champion_a/metrics.json"


def _git_head(root: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()


def coverage_summary(x: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {g: {"columns": len(v), "mean_non_null_rate": float(np.mean(list(v.values()))) if v else None} for g, v in coverage(x).items()}


def phase5a(*, repo_root: Path = REPO_ROOT, split: str = QUARANTINED, silver_release_id: str = C.LOCKED_SILVER_RELEASE,
            data_root: Path | None = None, work_dir: Path = WORK_5A, expected_rows: int = TEST_ROWS, decisions_path: Path | None = None) -> dict[str, Any]:
    """`repo_root` receives the outputs and holds the hashed spec / shifts / scalers / routing policy (a temporary git repo in the tests)."""
    root = Path(repo_root)
    manifest_path = root / C.TEST_MANIFEST
    if manifest_path.exists():
        fail(f"{C.TEST_MANIFEST} already exists: Phase 5A is one-shot and has run already")
    # 1. every lock, before one row is read
    if C.sha256_file(root / C.SPEC_PATH) != C.SPEC_SHA256:
        fail(f"{C.SPEC_PATH} differs from the approved {C.SPEC_ID}")
    if C.sha256_file(root / C.VAL_SHIFTS) != C.VAL_SHIFTS_SHA256:
        fail(f"{C.VAL_SHIFTS} differs from the SHA-256 frozen at Step 4")
    if C.sha256_file(root / C.E08_SCALERS) != C.ARTIFACT_PINS[C.E08_SCALERS]:
        fail(f"{C.E08_SCALERS} differs from its pin")
    if C.decision_status(C.DEC_ID, decisions_path) != "ACCEPTED":
        fail(f"{C.DEC_ID} is not ACCEPTED")
    if len(C.ARTIFACT_PINS) != 34:
        fail(f"{len(C.ARTIFACT_PINS)} artifact pins instead of the 34 recorded in {C.DEC_ID}")
    C.verify_pins(C.ARTIFACT_PINS)
    EV.load_val_shifts(root)

    # 2. blind scoring (4 isolated phases)
    t0 = time.monotonic()
    scored = P.score_split(split, silver_release_id=silver_release_id, data_root=data_root or C.real_data_root(), work_dir=work_dir, blind=True,
                           decisions_path=decisions_path)
    ph = {str(k): v for k, v in scored["phases"].items()}
    rows = ph["1"]["rows"]
    if ph["1"]["outside_count"] != 0 or rows != expected_rows:
        fail(f"{split}: {rows} rows (expected {expected_rows}), outside_count {ph['1']['outside_count']}")
    peak = {n: v["peak_uss_gb"] for n, v in ph.items()}
    if max(peak.values()) >= C.USS_CAP_GB:
        fail(f"peak USS {peak} reaches {C.USS_CAP_GB} GB")

    # 3. export the 6 blind prediction files and the label-free metadata
    (root / C.LOCKBOX_TEST_DIR).mkdir(parents=True, exist_ok=True)
    case_ids = None
    outputs = []
    for s in C.STREAMS:
        df = P.read_blind(Path(scored["streams"][s]))
        if list(df.columns) != C.PREDICTION_COLUMNS or len(df) != rows or not np.isfinite(df["y_score"]).all():
            fail(f"{s}: columns {list(df.columns)}, {len(df)} rows or non-finite scores")
        if case_ids is None:
            case_ids = df["case_id"].to_numpy()
        elif not np.array_equal(df["case_id"].to_numpy(), case_ids):
            fail(f"{s}: case order differs between streams")
        shutil.copyfile(scored["streams"][s], root / C.phase5a_prediction_file(s))
        outputs.append(C.phase5a_prediction_file(s))
    meta = P.blind_metadata(work_dir)
    if not np.array_equal(meta["case_id"].to_numpy(), case_ids):
        fail("blind metadata is not 1:1 with the predictions")
    P.write_blind(meta, root / C.BLIND_METADATA)
    outputs.append(C.BLIND_METADATA)
    for rel in outputs:
        C.assert_blind(pq.read_schema(root / rel).names, rel)

    # 4. Silver coverage on the scored split and the label-free monotonicity audit
    x = P.load_x(P.load_context(work_dir))
    cov = coverage_summary(x)
    del x
    mono = P.monotonicity_x(work_dir)

    # 5. manifest (exclusive create: never overwritten)
    hashed = outputs + [C.E08_SCALERS, C.VAL_SHIFTS, C.SPEC_PATH, ROUTING_POLICY]
    dates = meta["date_decision"].astype(str)
    manifest = {
        "spec_id": C.SPEC_ID, "spec_sha256": C.SPEC_SHA256, "decision": C.DEC_ID, "decision_status": C.decision_status(C.DEC_ID, decisions_path),
        "phase": "5A_BLIND_SCORING", "labels_read": 0, "silver_release_id": silver_release_id, "split": split,
        "git_head_at_phase5a": _git_head(root), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(rows), "outside_count": int(ph["1"]["outside_count"]), "date_min": dates.min(), "date_max": dates.max(),
        "files": {rel: C.sha256_file(root / rel) for rel in hashed},
        # traceability only (not re-verified in 5B): the code that produced the predictions, which may be uncommitted at 5A time
        "code_sha256": {Path(p).resolve().relative_to(REPO_ROOT).as_posix(): C.sha256_file(p) for p in (C.__file__, P.__file__, EV.__file__, __file__)},
        "git_dirty_at_phase5a": bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout.strip()),
        "artifact_pins_verified": len(C.ARTIFACT_PINS), "sr11_7_audit_sha256": C.SR_AUDIT_SHA256,
        "silver_coverage": cov,
        "phases": {n: {"peak_uss_gb": v["peak_uss_gb"], "seconds": v["seconds"]} for n, v in ph.items()}, "uss_cap_gb": C.USS_CAP_GB,
        "phase3_ood": {k: ph["3"][k] for k in ("n_ev_gt_cap", "seq_capped_cases", "applprev_active", "cba_nodes")},
        "group_sizes": {g: int(m.sum()) for g, m in EV.thin_file_masks(meta).items()},
        "monotonicity_x_test": mono,
        "runtime_seconds": round(time.monotonic() - t0, 1),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


# ---------------------------------------------------------------------------------------------------------------------
# Phase 5B: one-shot label reveal (only after the Phase 5A manifest is committed)
# ---------------------------------------------------------------------------------------------------------------------
def train_stop_sla_cuts(shifts: dict[str, float]) -> dict[str, dict[str, float]]:
    """SLA <= 2% cut-off of each stream frozen on TRAIN_STOP (locked reference scores, Silver labels), with and without the VALIDATION shift."""
    from credit_risk.models import e10_skew_fix_and_routing as E
    from credit_risk.models.calibration import ProbabilityCalibrator

    platt = ProbabilityCalibrator.from_dict(json.loads((V5 / "calibrated/calibrator_params.json").read_text(encoding="utf-8"))["calibrators"]["platt"])
    ids, scores = None, {}
    for s in C.STREAMS:
        rel, col, use_platt = C.REFERENCES[s]["TRAIN_STOP"]
        df = pd.read_parquet(REPO_ROOT / rel, columns=["case_id", col])
        ids = df["case_id"].to_numpy() if ids is None else ids
        p = _aligned(pd.DataFrame({"case_id": ids}), df)[col].to_numpy(np.float64)
        scores[s] = platt.predict_proba(p) if use_platt else p
    if len(ids) != TRAIN_STOP_ROWS:
        fail(f"TRAIN_STOP references hold {len(ids)} rows")
    y = EV.load_lockbox_labels_phase_5b("TRAIN_STOP", ids, silver_release_id=C.LOCKED_SILVER_RELEASE, data_root=C.real_data_root())
    return {s: {"frozen": E.sla_threshold(p, y), "shift": E.sla_threshold(EV.apply_shift(p, shifts[s]), y)} for s, p in scores.items()}


def phase5b(*, repo_root: Path = REPO_ROOT, split: str = QUARANTINED, silver_release_id: str = C.LOCKED_SILVER_RELEASE, data_root: Path | None = None,
            decisions_path: Path | None = None, n_boot: int = EV.N_BOOT, min_rows: int = EV.MATURE_MIN_ROWS) -> dict[str, Any]:
    root = Path(repo_root)
    report = root / C.FINAL_REPORT
    if report.with_suffix(".json").exists():
        fail(f"{C.FINAL_REPORT}.json already exists: the labels were revealed once already")
    manifest_path = root / C.TEST_MANIFEST
    manifest = EV.verify_phase5a_manifest(manifest_path, root)  # every SHA + committed, before any label
    if manifest["split"] != split or manifest["silver_release_id"] != silver_release_id or manifest["labels_read"] != 0:
        fail("the Phase 5A manifest belongs to another split / release")
    meta = pd.read_parquet(root / C.BLIND_METADATA)
    ids = meta["case_id"].to_numpy()
    streams = {}
    for s in C.STREAMS:
        df = pd.read_parquet(root / C.phase5a_prediction_file(s))
        if not np.array_equal(df["case_id"].to_numpy(), ids):
            fail(f"{s}: case order differs from the metadata")
        streams[s] = df["y_score"].to_numpy(np.float64)
    shifts = EV.load_val_shifts(root)
    policy = json.loads((root / ROUTING_POLICY).read_text(encoding="utf-8"))
    sla_cuts = train_stop_sla_cuts(shifts)
    y = EV.load_lockbox_labels_phase_5b(split, ids, silver_release_id=silver_release_id, data_root=data_root or C.real_data_root(),
                                        phase5a_manifest=manifest_path, decisions_path=decisions_path, repo_root=root)
    results = EV.final_report(y, streams, meta, sla_cuts, shifts, policy, manifest["monotonicity_x_test"]["violations"], n_boot, min_rows)
    prim = results["primary"]
    champion = json.loads((REPO_ROOT / CHAMPION_A_METRICS).read_text(encoding="utf-8"))
    rep = {
        "spec_id": C.SPEC_ID, "spec_sha256": C.SPEC_SHA256, "decision": C.DEC_ID, "phase": "5B_ONE_SHOT_REVEAL", "split": split,
        "silver_release_id": silver_release_id, "git_head": _git_head(root), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase5a_manifest": {"path": C.TEST_MANIFEST, "sha256": C.sha256_file(manifest_path), "git_head_at_phase5a": manifest["git_head_at_phase5a"]},
        "sla_cuts_train_stop": sla_cuts, "val_shifts": shifts, "routing_policy": ROUTING_POLICY,
        "verdict": {"Q1_superiority_e08_vs_v5": bool(prim["confirmatory"]["Q1"]["reject_h0"]),
                    "Q2_noninferiority_sr11_7_vs_v5": bool(prim["confirmatory"]["Q2"]["reject_h0"] and prim["q2_business_gate"]["pass"]),
                    "Q2_delong_only": bool(prim["confirmatory"]["Q2"]["reject_h0"]), "Q2_business_gate": bool(prim["q2_business_gate"]["pass"])},
        "results": results,
        "champion_a_historical": {"label": "Historical reference (non-PIT, scored before this protocol) - not part of the One-Shot test family",
                                  "source": CHAMPION_A_METRICS, "test": champion.get("test")},
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report.with_suffix(".json"), "x", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, default=str)
    report.with_suffix(".md").write_text(final_report_md(rep), encoding="utf-8")
    return rep


def _f(v: Any, nd: int = 4) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _subset_md(sub: dict[str, Any], title: str) -> list[str]:
    md = [f"## {title}", "", f"- Rows {sub['rows']:,}, defaults {sub['n_pos']:,} ({sub['default_rate']:.4%}), {sub['date_min']} .. {sub['date_max']}.", "",
          "| Q | Model | Reference | AUC model | AUC ref | ΔAUC | SE | margin | p (1-sided) | p Holm | Reject H0 |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for q in EV.CONFIRMATORY:
        t = sub["confirmatory"][q]
        md.append(f"| {q} | `{t['model']}` | `{t['reference']}` | {_f(t['auc_a'], 6)} | {_f(t['auc_b'], 6)} | {t['auc_diff']:+.6f} | {_f(t['se'], 6)} | "
                  f"{t['margin']} | {t['p_one_sided']:.3e} | {t['p_holm']:.3e} | {'YES' if t['reject_h0'] else 'no'} |")
    g = sub["q2_business_gate"]
    md += ["", f"- Q2 business gate: ΔPR-AUC {g['pr_auc']['delta_pr_auc']:+.6f}, 95% CI [{g['pr_auc']['ci_95_low']:+.6f}, {g['pr_auc']['ci_95_high']:+.6f}] "
           f"(pass iff low ≥ {EV.PR_AUC_MARGIN}: {'PASS' if g['pr_auc_pass'] else 'FAIL'}); monotonicity violations on X_test {g['monotonicity_violations']} "
           f"→ **{'PASS' if g['pass'] else 'FAIL'}**.", "",
           "| Stream | ROC-AUC | PR-AUC | Top-10% capture | Mean weekly Gini | OLS slope | Theil-Sen slope | weeks |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, v in sub["streams"].items():
        r, w = v["ranking"], v["weekly"]
        md.append(f"| `{s}` | {_f(r.get('roc_auc'), 6)} | {_f(r.get('pr_auc'), 6)} | {_f(r.get('top10_capture'))} | {_f(w['mean_gini'])} | "
                  f"{_f(w['ols_slope'], 5)} | {_f(w['theil_sen_slope'], 5)} | {w['n_weeks']} |")
    md += ["", "| Stream | Variant | LogLoss | Brier | ECE | Mean PD | Default rate | SLA cut | Auto-approve | Approve bad rate | CI95 low | SLA violated |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for s, v in sub["streams"].items():
        for variant in ("calibration_frozen", "calibration_shift"):
            c, a = v[variant], v[variant]["sla_2pct"]
            md.append(f"| `{s}` | {'frozen' if variant.endswith('frozen') else 'shift b=' + format(c['b'], '+.4f')} | {_f(c['log_loss'], 5)} | {_f(c['brier_score'], 5)} | "
                      f"{_f(c['expected_calibration_error'], 5)} | {_f(c['mean_predicted_pd'])} | {_f(c['empirical_default_rate'])} | {_f(a['threshold'])} | "
                      f"{_f(a['approved_pct'])} | {_f(a['bad_rate'])} | {_f(a['ci95_low'])} | {'YES' if a['violation'] else 'no'} |")
    md += ["", "| Stream | " + " | ".join(f"{g} (n={sub['group_sizes'][g]:,})" for g in EV.THIN_FILE_GROUPS) + " |", "|---|" + "---:|" * len(EV.THIN_FILE_GROUPS)]
    for s, v in sub["streams"].items():
        md.append(f"| `{s}` ROC-AUC | " + " | ".join(_f(v["thin_file"][g].get("roc_auc")) for g in EV.THIN_FILE_GROUPS) + " |")
    gz = sub["grey_zone"]
    md += ["", f"Grey zone simulation on `{gz['stream']}` (frozen `routing_policy_e10.json` cut-offs):", "",
           "| Capacity | Review band | AUTO_APPROVE share / bad | MAKER_CHECKER share / bad | AUTO_REJECT share / bad |", "|---|---|---:|---:|---:|"]
    for cap, z in gz["capacities"].items():
        md.append(f"| {cap} | [{z['pd_ge']:.4f}, {z['pd_le']:.4f}] | " + " | ".join(
            f"{z[k]['share']:.2%} / {_f(z[k]['bad_rate'])}" for k in ("AUTO_APPROVE", "MAKER_CHECKER_REVIEW", "AUTO_REJECT")) + " |")
    return md + [""]


def final_report_md(rep: dict[str, Any]) -> str:
    v = rep["verdict"]
    md = [f"# Lockbox Final Report — {rep['spec_id']} / {rep['decision']} (Phase 5B, one-shot)", "",
          f"- Split `{rep['split']}`, Silver `{rep['silver_release_id']}`, git `{rep['git_head'][:12]}`, {rep['timestamp_utc']}.",
          f"- Phase 5A manifest `{rep['phase5a_manifest']['path']}` SHA-256 `{rep['phase5a_manifest']['sha256']}` (committed before this reveal).",
          f"- **Q1 (E08 > V5 Clean): {'CONFIRMED' if v['Q1_superiority_e08_vs_v5'] else 'NOT CONFIRMED'}**; "
          f"**Q2 (SR11-7-Clean non-inferior to V5 Clean, δ = {EV.NI_MARGIN}): {'CONFIRMED' if v['Q2_noninferiority_sr11_7_vs_v5'] else 'NOT CONFIRMED'}** "
          f"(DeLong {'reject' if v['Q2_delong_only'] else 'no reject'}, business gate {'PASS' if v['Q2_business_gate'] else 'FAIL'}). Holm m = 2, α = {EV.ALPHA}.", ""]
    md += _subset_md(rep["results"]["primary"], "1. Primary — every labelled case (confirmatory)")
    md += _subset_md(rep["results"]["sensitivity"], f"2. Sensitivity — {rep['results']['sensitivity']['rule']} (descriptive only)")
    ch = rep["champion_a_historical"]
    md += ["## 3. Champion A — historical reference", "", f"*{ch['label']}.* Source `{ch['source']}`.", ""]
    if ch["test"]:
        md += ["| Rows | Default rate | ROC-AUC | PR-AUC | LogLoss | Brier | Mean PD |", "|---:|---:|---:|---:|---:|---:|---:|",
               f"| {ch['test']['rows']:,} | {_f(ch['test']['positive_rate'])} | {_f(ch['test']['ROC_AUC'], 6)} | {_f(ch['test']['PR_AUC'], 6)} | "
               f"{_f(ch['test']['LOG_LOSS'], 5)} | {_f(ch['test']['BRIER'], 5)} | {_f(ch['test']['mean_prediction'])} |", ""]
    md += ["## 4. Frozen inputs", "", "| Stream | VALIDATION shift b | SLA cut TRAIN_STOP (frozen) | SLA cut (shift) |", "|---|---:|---:|---:|"]
    md += [f"| `{s}` | {rep['val_shifts'][s]:+.6f} | {_f(rep['sla_cuts_train_stop'][s]['frozen'], 6)} | {_f(rep['sla_cuts_train_stop'][s]['shift'], 6)} |" for s in C.STREAMS]
    return "\n".join(md + ["", "After this report no retraining, threshold tuning or champion switch is permitted (DEC-FINAL-TEST-001)."]) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["dry-run", "phase5a", "phase5b"], required=True)
    parser.add_argument("--reuse-work", action="store_true", help="dry-run only: re-use completed work folders instead of re-scoring")
    args = parser.parse_args()
    if args.mode == "dry-run":
        return dry_run(args.reuse_work)
    if args.mode == "phase5a":
        m = phase5a()
        print(json.dumps({k: m[k] for k in ("rows", "date_min", "date_max", "outside_count", "silver_coverage", "phases", "files")}
                         | {"monotonicity": {k: m["monotonicity_x_test"][k] for k in ("pairs", "violations_raw", "violations_calibrated", "sample_rows")}},
                         indent=2))
        print(f"Phase 5A done. Commit {C.TEST_MANIFEST} before running --mode phase5b.")
        return 0
    rep = phase5b()
    print(json.dumps(rep["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
