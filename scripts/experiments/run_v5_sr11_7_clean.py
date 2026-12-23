"""V5-SR11-7-Clean (SPEC-V5-SR11-7-CLEAN-V1 / DEC-EXP-009): the single pre-registered fit.

    .venv\\Scripts\\python.exe scripts/experiments/run_v5_sr11_7_clean.py

Fail-closed: spec SHA-256, DATA_LOCK gold_rev1, matrix_manifest (test_rows == 0, spec pins), every matrix file SHA-256 (inside
`load_verified_v5_matrices`). Reads TRAIN_FIT / TRAIN_STOP / VALIDATION only. Refuses to run when the output folder already holds files, so the
fit cannot be repeated or tuned after VALIDATION was seen. No .pkl, no MLflow registration, no API / frontend change (promotion: NONE).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))

from credit_risk.models import v5_sr11_7_clean as M  # noqa: E402
from credit_risk.models.train_v5 import load_verified_v5_matrices  # noqa: E402

PLAN = "docs/plans/plan_v5_sr11_7_clean.md"
PLAN_SHA256 = "bd78c6969fefe210b939dcd594728e6149da15e8d136c8e7c0183a66d51d1c4d"
V5_DIR = "models/challenger_v5"
OUT_DIR = "models/challenger_v5/sr11_7_clean"
REPORT_STEM = "reports/experiments/v5_sr11_7_clean_audit"
CANDIDATE = "docs/handoffs/cr_v5_sr11_7_clean_candidate.json"
CODE_FILES = ["src/credit_risk/models/v5_sr11_7_clean.py", "scripts/experiments/run_v5_sr11_7_clean.py",
              "tests/unit/test_v5_sr11_7_clean.py", "src/credit_risk/models/train_v5.py", "tests/unit/test_g1_5_challenger_v5.py", PLAN]
GB = 1024 ** 3
USS_CAP_GB = 3.5


def fail(msg: str) -> None:
    raise SystemExit(f"V5-SR11-7-CLEAN FAIL-CLOSED: {msg}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PeakUss:
    """Peak of the summed private memory (USS) of this process and its children, sampled twice a second."""

    def __init__(self) -> None:
        self.peak, self._stop = 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        me = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, sum(p.memory_full_info().uss for p in [me] + me.children(recursive=True)))
            except Exception:  # a child may exit between listing and reading
                pass
            self._stop.wait(0.5)

    def __enter__(self) -> "PeakUss":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    @property
    def gb(self) -> float:
        return self.peak / GB


def verify_inputs(matrix_dir: Path) -> dict[str, Any]:
    """AC-SR-01 (pre-load part): spec SHA, DATA_LOCK, manifest copies agree, spec pins, 134 locked predictors."""
    if sha256(REPO_ROOT / PLAN) != PLAN_SHA256:
        fail(f"{PLAN} SHA-256 differs from the approved spec")
    lock_all = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    lock = lock_all["gold_rev1"]
    if lock_all["bronze"].get("test_shards_count") != 0:
        fail("DATA_LOCK bronze test_shards_count != 0")
    manifest_path, v5_manifest_path = matrix_dir / "matrix_manifest.json", REPO_ROOT / V5_DIR / "matrix_manifest.json"
    if sha256(manifest_path) != sha256(v5_manifest_path):
        fail(f"{manifest_path} differs from {V5_DIR}/matrix_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        M.check_manifest_against_spec(manifest)
    except ValueError as exc:
        fail(str(exc))
    if manifest["gold_release_id"] != lock["release_id"] or manifest["gold_manifest_sha256"] != lock["manifest_sha256"]:
        fail("matrix_manifest does not match DATA_LOCK.json gold_rev1")
    locked_features = json.loads((REPO_ROOT / V5_DIR / "feature_list.json").read_text(encoding="utf-8"))
    if len(locked_features) != 134:
        fail(f"{V5_DIR}/feature_list.json has {len(locked_features)} predictors, expected 134")
    return {"manifest": manifest, "locked_features": locked_features, "release_id": lock["release_id"], "test_rows": manifest["test_rows"]}


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def evaluate_acceptance(res: dict[str, Any], inputs: dict[str, Any], pkl: int, peak_gb: float) -> dict[str, bool]:
    audits_ok = all(a["violations_raw"] == 0 and a["violations_calibrated"] == 0 and a["pairs"] > 0 for a in res["audits"].values())
    return {
        "AC-SR-01 SHA pins + DATA_LOCK match, test_rows == 0, 0 .pkl": bool(inputs["test_rows"] == 0 and pkl == 0),
        "AC-SR-02 129 features (5 tax dropped), 9 monotone +1, method intermediate, platt A > 0": bool(
            len(res["features"]) == 129 and not set(M.DROPPED_TAX5) & set(res["features"]) and res["n_monotone"] == 9
            and res["params"]["monotone_constraints_method"] == "intermediate" and res["platt"]["A"] > 0),
        "AC-SR-03 0 empirical monotonicity violations on raw and calibrated PD (9 features, non-null)": audits_ok,
        "AC-SR-04 model_str parity < 1e-12 and peak USS < 3.5 GB": bool(res["gates"]["G4_model_str_parity_lt_1e-12"]["pass"] and peak_gb < USS_CAP_GB),
        "technical gates G1-G4 (finite+range, AUC > 0.70, 0 violations, parity)": bool(res["gates"]["all_pass"]),
    }


def write_report(res: dict[str, Any], inputs: dict[str, Any], ac: dict[str, bool], meta: dict[str, Any]) -> None:
    g, fi = res["gates"], res["fit_info"]
    audit_rows = []
    for sp, a in res["audits"].items():
        for feat, v in a["per_feature"].items():
            audit_rows.append(f"| {sp} | `{feat}` | {v['pairs']:,} | {v['violations_raw']} | {v['violations_calibrated']} |")
    md = [
        "# V5-SR11-7-Clean — báo cáo kiểm toán (SPEC-V5-SR11-7-CLEAN-V1, DEC-EXP-009)", "",
        "- **Nhãn:** một lần fit tiền đăng ký; `VALIDATION` chỉ dùng cho 3 cổng kỹ thuật + parity, **không** dùng để chọn hay tinh chỉnh. `promotion: NONE`.",
        f"- Spec SHA-256 `{PLAN_SHA256}`; gold release `{inputs['release_id']}`; `test_rows = {inputs['test_rows']}`; git `{meta['git_commit'][:12]}`.",
        f"- Thời gian **{meta['runtime_seconds']} s**, peak USS **{meta['peak_uss_gb']} GB** (trần {USS_CAP_GB} GB), `.pkl` = {meta['pkl_files']}.", "",
        "## 1. Biến & ràng buộc", "",
        f"- {len(res['features'])} biến (134 − 5 biến thuế D08: {', '.join('`'+c+'`' for c in M.DROPPED_TAX5)}), thứ tự gốc giữ nguyên.",
        f"- {res['n_monotone']} biến `+1`: {', '.join('`'+c+'`' for c in M.MONOTONE_PLUS_ONE)}; 120 biến còn lại = 0. Phương pháp `{M.MONOTONE_METHOD}`.",
        f"- Ghi chú NaN (MNAR): {M.NAN_NOTE}", "",
        "## 2. Huấn luyện (siêu tham số V5 giữ nguyên)", "",
        "| best_iteration | iterations_run | n_estimators | early_stopping_triggered | TRAIN_STOP LogLoss (raw) |", "| ---: | ---: | ---: | :---: | ---: |",
        f"| {fi['best_iteration']} | {fi['iterations_run']} | {res['params']['n_estimators']} | {fi['early_stopping_triggered']} | {res['train_stop_log_loss_raw']:.6f} |", "",
        f"Cờ dùng công thức `len(evals_result_['train_stop']['binary_logloss']) < n_estimators` (patience {fi['stopping_rounds']}).", "",
        f"Platt (fit trên TRAIN_STOP, {res['rows']['stop']:,} dòng): A = {res['platt']['A']:.6f}, B = {res['platt']['B']:.6f}.", "",
        "## 3. Cổng kỹ thuật (không phải tiêu chí chọn mô hình)", "", "| Cổng | Kết quả | Chi tiết |", "| --- | :---: | --- |",
        f"| G1 hữu hạn + PD trong [1e-6, 1−1e-6] | {'PASS' if g['G1_finite_and_in_range']['pass'] else 'FAIL'} | min {g['G1_finite_and_in_range']['min']:.3e}, max {g['G1_finite_and_in_range']['max']:.6f} |",
        f"| G2 VALIDATION ROC-AUC > 0.70 | {'PASS' if g['G2_validation_roc_auc_gt_0.70']['pass'] else 'FAIL'} | {g['G2_validation_roc_auc_gt_0.70']['validation_roc_auc']} |",
        f"| G3 0 vi phạm đơn điệu | {'PASS' if g['G3_zero_monotonicity_violations']['pass'] else 'FAIL'} | {g['G3_zero_monotonicity_violations']['violations']} / {g['G3_zero_monotonicity_violations']['pairs']:,} cặp |",
        f"| G4 `model_str` parity < 1e-12 | {'PASS' if g['G4_model_str_parity_lt_1e-12']['pass'] else 'FAIL'} | {g['G4_model_str_parity_lt_1e-12']['max_abs_diff']} |", "",
        f"Mẫu đơn điệu: {M.SAMPLE_ROWS:,} dòng/split, seed {M.SAMPLE_SEED}; nhiễu động +1, +10, +100 và nâng lên P99 của TRAIN_FIT (chỉ dòng non-null); vi phạm khi `perturbed < base − 1e-12`.", "",
        "| Split | Biến | Cặp | Vi phạm raw | Vi phạm calibrated |", "| --- | --- | ---: | ---: | ---: |", *audit_rows, "",
        "## 4. Nghiệm thu", "", *[f"- {k}: **{'PASS' if v else 'FAIL'}**" for k, v in ac.items()],
        "- AC-SR-05 (`fast_check`, pytest, `fast_verify --scope training`): chạy ngoài script, ghi trong manifest ứng viên.", "",
    ]
    (REPO_ROOT / (REPORT_STEM + ".md")).write_text("\n".join(md), encoding="utf-8")
    jdump(REPO_ROOT / (REPORT_STEM + ".json"), {
        "spec_id": M.SPEC_ID, "spec_sha256": PLAN_SHA256, "label": "SINGLE PRE-REGISTERED FIT; VALIDATION = technical gates only", "promotion": "NONE",
        "meta": meta, "inputs": {"release_id": inputs["release_id"], "test_rows": inputs["test_rows"], "rows": res["rows"]},
        "features": {"n": len(res["features"]), "dropped": list(M.DROPPED_TAX5), "monotone_plus_one": list(M.MONOTONE_PLUS_ONE), "method": M.MONOTONE_METHOD},
        "fit": {**fi, "lightgbm": res["params"] | {"monotone_constraints": "see monotone_constraints.json"}, "train_stop_log_loss_raw": res["train_stop_log_loss_raw"]},
        "platt": res["platt"], "p99_reference_train_fit": res["p99_reference"], "gates": g, "monotonicity_audit": res["audits"], "acceptance": ac,
    })


def write_candidate(res: dict[str, Any], ac: dict[str, bool], meta: dict[str, Any]) -> None:
    def entry(rel: str) -> dict[str, Any]:
        p = REPO_ROOT / rel
        return {"sha256": sha256(p), "size_bytes": p.stat().st_size}

    artifacts = sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in (REPO_ROOT / OUT_DIR).iterdir() if p.is_file())
    jdump(REPO_ROOT / CANDIDATE, {
        "candidate_id": f"CR_V5_SR11_7_CLEAN_CANDIDATE_{datetime.now(timezone.utc):%Y%m%d}", "task": "TASK-EXP-V5-SR11-7-CLEAN", "spec_id": M.SPEC_ID,
        "spec_sha256": PLAN_SHA256, "decision": "DEC-EXP-009", "round": "round1", "timestamp_utc": meta["timestamp_utc"], "promotion": "NONE",
        "label": "SINGLE PRE-REGISTERED FIT; VALIDATION = technical gates + Dry-Run parity reference only",
        "file_inventory": {rel: entry(rel) for rel in CODE_FILES + [REPORT_STEM + ".md", REPORT_STEM + ".json"] + artifacts},
        "results_summary": {
            "runtime_seconds": meta["runtime_seconds"], "peak_uss_gb": meta["peak_uss_gb"], "n_features": len(res["features"]), "n_monotone_plus_one": res["n_monotone"],
            "best_iteration": res["fit_info"]["best_iteration"], "iterations_run": res["fit_info"]["iterations_run"],
            "early_stopping_triggered": res["fit_info"]["early_stopping_triggered"], "platt": res["platt"], "gates": res["gates"],
            "monotonicity_pairs": sum(a["pairs"] for a in res["audits"].values()),
            "monotonicity_violations": sum(a["violations_raw"] + a["violations_calibrated"] for a in res["audits"].values()),
        },
        "acceptance_criteria": {**ac, "AC-SR-05": "PENDING_EXTERNAL (fast_check / pytest / fast_verify run by the coder after this script)"},
        "pkl_files": meta["pkl_files"], "git_commit": meta["git_commit"],
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix-dir", type=Path, default=REPO_ROOT / "kaggle_staging" / "data")
    args = parser.parse_args()
    out_dir = REPO_ROOT / OUT_DIR
    if out_dir.exists() and any(out_dir.iterdir()):
        fail(f"{OUT_DIR} is not empty: the single pre-registered fit must not be repeated or overwritten")

    t0 = time.monotonic()
    inputs = verify_inputs(args.matrix_dir)
    print("[1/4] spec SHA, DATA_LOCK, manifest pins, test_rows == 0: OK", flush=True)
    with PeakUss() as ram:
        ds = load_verified_v5_matrices(args.matrix_dir, REPO_ROOT / "DATA_LOCK.json")
        if ds.feature_names != inputs["locked_features"]:
            fail("loaded predictor order differs from models/challenger_v5/feature_list.json")
        ds.X_train_combined = ds.y_train_combined = ds.case_ids_train_combined = None  # Protocol-B copy is not needed (frees ~0.6 GB)
        print(f"[2/4] matrices loaded + every SHA-256 verified ({time.monotonic() - t0:.0f} s)", flush=True)
        base = json.loads((REPO_ROOT / V5_DIR / "training_config_clean_3way.json").read_text(encoding="utf-8"))["lightgbm"]
        res = M.train_sr11_7_clean(ds, base, out_dir)
        print(f"[3/4] fit + calibration + gates done ({time.monotonic() - t0:.0f} s): all_pass={res['gates']['all_pass']}", flush=True)
    pkl = sum(1 for _ in out_dir.rglob("*.pkl"))
    meta = {"runtime_seconds": round(time.monotonic() - t0, 1), "peak_uss_gb": round(ram.gb, 3), "pkl_files": pkl,
            "git_commit": git_commit(), "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    ac = evaluate_acceptance(res, inputs, pkl, ram.gb)
    write_report(res, inputs, ac, meta)
    write_candidate(res, ac, meta)
    print("[4/4] report + candidate manifest written", flush=True)
    print(json.dumps({"acceptance": ac, "fit": res["fit_info"], "platt": res["platt"], "gates": res["gates"], **meta}, indent=2, default=str))
    return 0 if all(ac.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
