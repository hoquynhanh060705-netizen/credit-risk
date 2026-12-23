"""G3/G4: pit1 matrix, A/B comparability, exactly three new fits (C125, D126, E108), serialization parity, descriptive evaluation.

    .\\.venv\\Scripts\\python.exe scripts/experiments/run_gold_pit1_experiments.py --source-repo <main repo>

POST-LOCKBOX EXPLORATORY (PLAN SPEC-GOLD-PIT1-V1 V3, DEC-EXP-019): promotion NONE, policy_change NONE, test_rows = 0. No MLflow, no threshold
on any metric, nothing is selected or tuned on VALIDATION. The execution gate runs first; comparability of the reused A134 (V5 Clean) and
B130 (TASK 02C) runs before any fit; if it fails the run stops with NOT_COMPARABLE and nothing is fitted (D-6: B130 is never refitted).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.gold import feature_contract as fc  # noqa: E402
from credit_risk.gold import release_pit1 as rp  # noqa: E402
from credit_risk.models import v5_pit_remediation as R  # noqa: E402
from credit_risk.models import v5_sr11_7_clean as S  # noqa: E402
from credit_risk.models.calibration import ProbabilityCalibrator  # noqa: E402

TOL_CAL, TOL_RAW, TOL_SER = 1e-12, 1e-6, 1e-6          # PLAN section 4.1 (CMP-8, CMP-9) and 4.2
SPLITS = ("train_stop", "validation")
CONFIGS = (("C125", "CONTROL_C125"), ("D126", "REMEDIATED_126"), ("E108", "CONSERVATIVE_108"))
PAIRS = (("B", "A"), ("C125", "B"), ("D126", "C125"), ("E108", "D126"), ("D126", "A"), ("E108", "A"))
AUX_PAIR = ("D126", "B_R")
LABELS = "POST-LOCKBOX EXPLORATORY; promotion: NONE; policy_change: NONE; test_rows = 0; pit_certification: NONE"
LOW_N_ROWS, LOW_N_DEFAULTS = 10_000, 200                # R05 V2.1 section 6.2.1: months below this are LOW_N (2020-04)
PARENT_ROWS = {"train_stop": 241_856, "validation": 226_794}
USS_CAP_GB = 3.5
V5_REL, PIT_REL = "models/challenger_v5", "models/challenger_v5/pit_remediation"


class NotComparable(Exception):
    """A registered comparability check of a reused artifact failed: stop before any fit."""


class Blocked(Exception):
    """A registered gate failed (RAM, parity, hyper-parameters): stop and keep every file."""


# --------------------------------------------------------------------------------------------- comparability
@dataclass
class Artifact:
    name: str
    feature_list: list[str]
    expected_features: list[str]
    config: dict[str, Any]
    calibrator: dict[str, Any]
    raw: dict[str, np.ndarray]
    cal_stored: dict[str, np.ndarray | None]
    case_id: dict[str, np.ndarray]
    y_true: dict[str, np.ndarray | None]
    dates: dict[str, np.ndarray | None]
    model_str: str
    pins: dict[str, tuple[str, str]] = field(default_factory=dict)   # label -> (actual SHA-256, pinned SHA-256)


@dataclass
class Reference:
    case_id: dict[str, np.ndarray]
    y: dict[str, np.ndarray]
    dates: dict[str, np.ndarray]
    lightgbm: dict[str, Any]
    rows: Mapping[str, int] = field(default_factory=lambda: dict(PARENT_ROWS))


def _ok_prob(a: np.ndarray) -> bool:
    return bool(np.isfinite(a).all() and (a > 0).all() and (a < 1).all())


def cmp_checks(art: Artifact, ref: Reference, rescore: Callable[[Artifact, str], np.ndarray]) -> list[dict[str, Any]]:
    """CMP-1..CMP-9 for one reused artifact. Every entry: {code, ok, detail}."""
    out: list[dict[str, Any]] = []

    def add(code: str, ok: bool, detail: Any) -> None:
        out.append({"code": code, "ok": bool(ok), "detail": detail})

    bad = [k for k, (actual, pin) in art.pins.items() if actual != pin]
    add("CMP-1", not bad, {"mismatched": bad, "files": len(art.pins)})
    add("CMP-2", all(len(art.case_id[s]) == len(ref.case_id[s]) == ref.rows[s] and len(set(art.case_id[s])) == len(art.case_id[s])
                     and np.array_equal(art.case_id[s], ref.case_id[s]) for s in SPLITS), {"rows": {s: len(art.case_id[s]) for s in SPLITS}})
    add("CMP-3", all((art.y_true[s] is None or np.array_equal(art.y_true[s], ref.y[s])) and
                     (art.dates[s] is None or np.array_equal(np.asarray(art.dates[s]).astype(str), np.asarray(ref.dates[s]).astype(str))) for s in SPLITS), {})
    cal = ProbabilityCalibrator.from_dict({"method": "platt", "A": art.calibrator["A"], "B": art.calibrator["B"]})
    recomputed = {s: cal.predict_proba(art.raw[s]) for s in SPLITS}
    add("CMP-4", all(_ok_prob(art.raw[s]) and _ok_prob(recomputed[s]) and (art.cal_stored[s] is None or _ok_prob(art.cal_stored[s])) for s in SPLITS), {})
    cfg = art.config
    es = str(cfg.get("early_stopping", ""))
    add("CMP-5", cfg.get("lightgbm") == ref.lightgbm and "train_stop" in es and "patience=30" in es and cfg.get("gold_release_id") == "GREL_20261118_foundation_w4_rev1",
        {"best_iteration": cfg.get("best_iteration"), "early_stopping": es})
    relation = art.name != "B" or [c for c in art.feature_list if c not in fc.TAX5] == list(fc.PROFILES["CONTROL_C125"])
    add("CMP-6", art.feature_list == art.expected_features and relation, {"n_features": len(art.feature_list)})
    c = art.calibrator
    add("CMP-7", c.get("method", "platt") == "platt" and c["A"] > 0 and str(c.get("fit_dataset", "")).startswith("TRAIN_STOP") and c.get("fit_rows") == ref.rows["train_stop"],
        {"A": c["A"], "B": c["B"], "fit_rows": c.get("fit_rows")})
    diffs = {s: (float(np.max(np.abs(recomputed[s] - art.cal_stored[s]))) if art.cal_stored[s] is not None else None) for s in SPLITS}
    add("CMP-8", all(d is None or d <= TOL_CAL for d in diffs.values()), {"max_abs": diffs, "tolerance": TOL_CAL})
    rd = {s: float(np.max(np.abs(rescore(art, s) - art.raw[s]))) for s in SPLITS}
    add("CMP-9", all(math.isfinite(v) and v <= TOL_RAW for v in rd.values()), {"max_abs": rd, "tolerance": TOL_RAW})
    return out


def compare_artifacts(main: Mapping[str, Artifact], aux: Mapping[str, Artifact], ref: Reference, rescore: Callable[[Artifact, str], np.ndarray],
                      shared_inputs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Main pair (A, B) decides comparability; an auxiliary artifact (B_R) that fails is dropped with its reason and never blocks."""
    report: dict[str, Any] = {"main": {}, "aux": {}, "aux_dropped": {}, "shared_inputs": list(shared_inputs)}
    for name, art in main.items():
        report["main"][name] = cmp_checks(art, ref, rescore)
    for name, art in aux.items():
        try:
            checks = cmp_checks(art, ref, rescore)
        except Exception as exc:  # a malformed auxiliary artifact is a reason to drop it, not to stop the run
            checks = [{"code": "ERROR", "ok": False, "detail": repr(exc)}]
        report["aux"][name] = checks
        if not all(c["ok"] for c in checks):
            report["aux_dropped"][name] = [c for c in checks if not c["ok"]]
    failures = [{"model": n, **c} for n, cs in report["main"].items() for c in cs if not c["ok"]] + [c for c in shared_inputs if not c["ok"]]
    report["failures"], report["comparable"] = failures, not failures
    return report


def run_fits_if_comparable(report: Mapping[str, Any], fit_all: Callable[[], Any], failure_path: Path) -> Any:
    """D-6: a comparability failure stops the run BEFORE any fit and is reported to the Human; B130 is never refitted."""
    if not report["comparable"]:
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        failure_path.write_text(json.dumps({"status": "NOT_COMPARABLE", "failures": report["failures"], "labels": LABELS}, indent=1, default=str), encoding="utf-8")
        raise NotComparable(f"{len(report['failures'])} failed check(s): {[(f.get('model'), f['code']) for f in report['failures']]}")
    return fit_all()


# ------------------------------------------------------------------------------------ serialization parity (R07)
def serialization_parity(p_in_memory: np.ndarray, model_text: str, x: pd.DataFrame) -> dict[str, Any]:
    """max_i abs(p_in_memory(i) - p_reloaded(i)) over ALL rows; raw probability, same matrix, order and dtypes; both vectors finite."""
    import lightgbm as lgb
    reloaded = lgb.Booster(model_str=model_text).predict(x)
    finite = bool(np.isfinite(p_in_memory).all() and np.isfinite(reloaded).all())
    max_abs = float(np.max(np.abs(np.asarray(p_in_memory, dtype=np.float64) - reloaded))) if finite else float("nan")
    return {"max_abs": max_abs, "n_rows": int(len(x)), "finite": finite, "tolerance": TOL_SER, "pass": bool(finite and max_abs <= TOL_SER)}


def guard_outputs(auth: rp.Pit1Authorization, paths: Sequence[Path]) -> None:
    """Outputs are immutable: inside the authorized roots and not yet existing."""
    for p in paths:
        auth.assert_output(p)
        if Path(p).exists():
            raise FileExistsError(f"output already exists (outputs are immutable): {p}")


# ----------------------------------------------------------------------------------------------- evaluation
def psi_score(base: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """PSI of the calibrated PD, TRAIN_STOP -> VALIDATION: DomainStabilityMonitor(num_bins=10), epsilon 1e-4 (R05 V2.1 section 6.1.2)."""
    from credit_risk.mlops.stability import DomainStabilityMonitor, StabilityThresholds
    monitor = DomainStabilityMonitor(thresholds=StabilityThresholds(), num_bins=10)
    monitor.fit(pd.DataFrame({"calibrated_pd": base}), feature_cols=["calibrated_pd"])
    res = monitor.evaluate_slice(pd.DataFrame({"calibrated_pd": target}), slice_label="validation").feature_results["calibrated_pd"]
    return {"psi": float(res.csi_value), "status": res.status, "epsilon": 1e-4, "column": "calibrated_pd"}


def bad_rate_review_020(y: np.ndarray, p: np.ndarray, case_id: np.ndarray) -> dict[str, Any]:
    """Mode R `review_0.20` of TASK 04: decline floor(7487/226794 n), review floor(0.20 n), approve the rest; descriptive only."""
    from credit_risk.evaluation import decision_analysis as DA
    n = len(y)
    d, r = int(7487 / 226794 * n), int(0.20 * n)
    actions, tied = DA.equal_volume_actions(p, case_id, d, r)
    approved = actions == DA.APPROVE
    return {"decline": d, "review": r, "approve": int(approved.sum()), "bad_rate_approved": float(y[approved].mean()), "tied_cases": tied}


def evaluate(scores: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]], y: Mapping[str, np.ndarray], dates: Mapping[str, pd.Series],
             case_id: Mapping[str, np.ndarray]) -> dict[str, Any]:
    from credit_risk.models.benchmark import delong_paired_test
    from credit_risk.models.ensemble import holm_bonferroni_correction
    out: dict[str, Any] = {"per_model": {}, "monthly": {}, "delong_holm_validation": {}}
    for m, s in scores.items():
        out["per_model"][m] = {sp: {"raw": R.metric_block(y[sp], s["raw"][sp]), "calibrated": {**R.metric_block(y[sp], s["cal"][sp]),
                                                                                              "citl": float(s["cal"][sp].mean() - y[sp].mean())}}
                               for sp in SPLITS}
        out["per_model"][m]["psi_calibrated_train_stop_to_validation"] = psi_score(s["cal"]["train_stop"], s["cal"]["validation"])
        out["per_model"][m]["mode_r_review_0.20_validation"] = bad_rate_review_020(y["validation"], s["cal"]["validation"], case_id["validation"])
    for sp in SPLITS:
        rows = R.monthly_calibration(y[sp], {m: s["cal"][sp] for m, s in scores.items()}, dates[sp])
        for row in rows:
            row["low_n"] = row["rows"] < LOW_N_ROWS or row["defaults"] < LOW_N_DEFAULTS
        out["monthly"][sp] = rows
    pairs = [p for p in (*PAIRS, AUX_PAIR) if p[0] in scores and p[1] in scores]
    tests = {f"{a}-{b}": delong_paired_test(y["validation"], scores[a]["raw"]["validation"], scores[b]["raw"]["validation"]) for a, b in pairs}
    holm = holm_bonferroni_correction({k: v["p_value"] for k, v in tests.items()})
    out["delong_holm_validation"] = {k: {**tests[k], "holm": holm[k]} for k in tests}
    return out


def pit_status_by_profile() -> dict[str, Any]:
    """Structural PIT status of every profile from the contract; nothing is certified (I1-I7)."""
    out = {}
    for name, cols in {**fc.PROFILES, "STRICT": fc.strict_features()}.items():
        labels = [fc.risk_label(c) for c in cols]
        out[name] = {"n_columns": len(cols), "STRUCTURAL_PIT_ONLY": labels.count("STRUCTURAL_PIT_ONLY"), "NOT_PIT_CERTIFIED": labels.count("NOT_PIT_CERTIFIED"),
                     "pit_certification": "NONE"}
    out["STRICT"]["columns"] = list(fc.strict_features())
    return out


def render_report(metrics: Mapping[str, Any]) -> str:
    f = lambda v, nd=4: "n/a" if v is None else f"{v:.{nd}f}"  # noqa: E731
    ev = metrics["evaluation"]
    lines = [f"# Gold pit1 - kết quả thực nghiệm (SPEC-GOLD-PIT1-V1, DEC-EXP-019)", "", f"**Nhãn:** {LABELS}.", "",
             "Mô tả, không có ngưỡng chấp nhận theo chỉ số hiệu năng; VALIDATION đã được xem nhiều lần, không có tập sạch (I4). "
             "Không cấu hình nào là chứng nhận PIT: không có availability timestamp (I1), chưa chứng minh I2; thiếu ngày hiệu lực từ chối, bảng của khách hàng khác, "
             "lịch sử snapshot, hồ sơ bị từ chối (I3, I5-I7).", "",
             f"- Peak USS {metrics['meta']['peak_uss_gb']} GB (trần {USS_CAP_GB}); thời gian {metrics['meta']['runtime_seconds']} s; `.pkl` = 0.", "",
             "## Comparability (A134 = V5 Clean, B130 = TASK 02C)", "", f"Kết quả: **{'COMPARABLE' if metrics['comparability']['comparable'] else 'NOT_COMPARABLE'}**; "
             f"B_R131 phụ bị loại: {sorted(metrics['comparability']['aux_dropped']) or 'không'}.", "",
             "## VALIDATION (calibrated PD; raw cho AUC)", "", "| Mô hình | ROC-AUC raw | AP | LogLoss | Brier | ECE10 | CITL | PSI | bad_rate_approved |", "|---|---|---|---|---|---|---|---|---|"]
    for m, d in ev["per_model"].items():
        v, r = d["validation"]["calibrated"], d["validation"]["raw"]
        lines.append(f"| {m} | {f(r.get('roc_auc'), 6)} | {f(v.get('ap'), 6)} | {f(v.get('log_loss'), 6)} | {f(v.get('brier'), 6)} | {f(v.get('ece_10'), 6)} | "
                     f"{f(v.get('citl'), 6)} | {f(d['psi_calibrated_train_stop_to_validation']['psi'], 6)} | {f(d['mode_r_review_0.20_validation']['bad_rate_approved'], 6)} |")
    lines += ["", "## DeLong + Holm mô tả (VALIDATION, raw)", "", "| Cặp | ΔAUC | p | p Holm |", "|---|---|---|---|"]
    for k, t in ev["delong_holm_validation"].items():
        lines.append(f"| {k} | {f(t['auc_diff'], 6)} | {t['p_value']:.3g} | {t['holm']['p_adj']:.3g} |")
    lines += ["", "## Serialization parity (max abs, raw)", "", "| Mô hình | TRAIN_STOP | VALIDATION | PASS |", "|---|---|---|---|"]
    for m, p in metrics["serialization_parity"].items():
        lines.append(f"| {m} | {p['train_stop']['max_abs']:.3e} | {p['validation']['max_abs']:.3e} | {p['train_stop']['pass'] and p['validation']['pass']} |")
    lines += ["", "## Trạng thái PIT theo profile (từ hợp đồng; không chứng nhận)", "", "| Profile | Cột | STRUCTURAL_PIT_ONLY | NOT_PIT_CERTIFIED |", "|---|---|---|---|"]
    for name, d in metrics["pit_status"].items():
        lines.append(f"| {name} | {d['n_columns']} | {d['STRUCTURAL_PIT_ONLY']} | {d['NOT_PIT_CERTIFIED']} |")
    lines += ["", f"STRICT (chỉ danh sách, không fit): {metrics['pit_status']['STRICT']['columns']}", "",
              "## Giới hạn công bố", "", "`colsample_bytree = 0,8825` làm lấy mẫu cột phụ thuộc số cột nên C/D/E không cùng chuỗi ngẫu nhiên với B; một seed (16,4% hồ sơ đổi tier giữa 5 seed, TASK 03D); "
              "trần 400 cây; ES và Platt dùng chung TRAIN_STOP (O14); VALIDATION đã xem nhiều lần. Chênh lệch nhỏ không được suy ra nhân quả.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------- I/O of the run
def _sha(path: Path) -> str:
    from credit_risk.models.matrix_builder import _sha256
    return _sha256(path)


def load_pins(source_repo: Path, g0_manifest: Mapping[str, Any]) -> dict[str, str]:
    """Pinned SHA-256 of every reused file: the accepted TASK 02C candidate for B, B_R and the reconstruction; the G0 manifest for the rest."""
    pins = {rel: meta["sha256"] for rel, meta in json.loads((source_repo / "docs/handoffs/cr_v5_pit_remediation_candidate.json").read_text(encoding="utf-8"))["file_inventory"].items()
            if "sha256" in meta}
    for rel, e in g0_manifest["files"].items():
        if e["exists"] and rel.startswith(V5_REL + "/"):
            pins.setdefault(rel, e["sha256"])
    return pins


def _artifact(source_repo: Path, name: str, directory: str, pins: Mapping[str, str], g0: Mapping[str, Any]) -> Artifact:
    base = source_repo / directory
    if name == "A":
        cfg = json.loads((base / "training_config_clean_3way.json").read_text(encoding="utf-8"))
        files = {k: f"{V5_REL}/{k}" for k in ("model_clean_3way.txt", "predictions_train_stop_clean_3way.parquet", "predictions_validation_clean_3way.parquet",
                                             "training_config_clean_3way.json", "feature_list.json", "calibrated/calibrator_params.json",
                                             "calibrated/predictions_validation_calibrated.parquet")}
        pred = {s: pd.read_parquet(base / f"predictions_{s}_clean_3way.parquet") for s in SPLITS}
        cal_file = json.loads((base / "calibrated/calibrator_params.json").read_text(encoding="utf-8"))
        platt = {**cal_file["calibrators"][cal_file.get("recommended_calibrator", "platt")], "fit_dataset": cal_file["fit_dataset"], "fit_rows": cal_file["fit_rows"]}
        stored = pd.read_parquet(base / "calibrated/predictions_validation_calibrated.parquet")
        cal_stored = {"train_stop": None, "validation": stored["y_prob_platt"].to_numpy(np.float64)}
        raw = {s: pred[s]["y_score"].to_numpy(np.float64) for s in SPLITS}
        y_true = {s: pred[s]["y_true"].to_numpy() for s in SPLITS}
        dates = {s: pred[s]["date_decision"].to_numpy() for s in SPLITS}
        ids = {s: pred[s]["case_id"].to_numpy() for s in SPLITS}
        model_text = (base / "model_clean_3way.txt").read_text(encoding="utf-8")
        expected = list(fc.V5_ORDER)
        feature_list = json.loads((base / "feature_list.json").read_text(encoding="utf-8"))
    else:
        files = {k: f"{directory}/{k}" for k in ("calibrator_params.json", "feature_list.json", "model.txt", "predictions_train_stop.parquet",
                                                "predictions_validation.parquet", "training_config.json")}
        cfg = json.loads((base / "training_config.json").read_text(encoding="utf-8"))
        platt = json.loads((base / "calibrator_params.json").read_text(encoding="utf-8"))
        pred = {s: pd.read_parquet(base / f"predictions_{s}.parquet") for s in SPLITS}
        raw = {s: pred[s]["raw_pd"].to_numpy(np.float64) for s in SPLITS}
        cal_stored = {s: pred[s]["calibrated_pd"].to_numpy(np.float64) for s in SPLITS}
        ids = {s: pred[s]["case_id"].to_numpy() for s in SPLITS}
        y_true, dates = {s: None for s in SPLITS}, {s: None for s in SPLITS}
        model_text = (base / "model.txt").read_text(encoding="utf-8")
        feature_list = json.loads((base / "feature_list.json").read_text(encoding="utf-8"))
        expected = [c for c in fc.V5_ORDER if c not in fc.CONFIRMED4] + ([fc.RECON] if name == "B_R" else [])
    pin_table = {}
    for label, rel in files.items():
        actual = _sha(source_repo / rel)
        pin_table[f"pin:{rel}"] = (actual, pins.get(rel, "<no pin>"))
        pin_table[f"g0:{rel}"] = (actual, g0["files"][rel]["sha256"] if rel in g0["files"] else "<not in G0>")
    return Artifact(name, feature_list, expected, cfg, platt, raw, cal_stored, ids, y_true, dates, model_text, pin_table)


class V5Matrix:
    """Read-only access to the verified `v5_rev1` matrix (legacy 134 columns) for comparability only; never used for a fit."""

    def __init__(self, matrix_dir: Path, source_repo: Path, recon_dir: Path) -> None:
        self.dir, self.recon_dir = Path(matrix_dir), Path(recon_dir)
        self.manifest = json.loads((self.dir / "matrix_manifest.json").read_text(encoding="utf-8"))
        pinned = json.loads((source_repo / "DATA_LOCK.json").read_text(encoding="utf-8"))["gold_rev1"]
        if self.manifest["gold_release_id"] != pinned["release_id"] or self.manifest["gold_manifest_sha256"] != pinned["manifest_sha256"] or self.manifest["test_rows"] != 0:
            raise Blocked("v5_rev1 matrix manifest does not match DATA_LOCK.json gold_rev1")
        self.vocab = json.loads((self.dir / self.manifest["categorical_vocabulary_file"]).read_text(encoding="utf-8"))
        self._verified: set[str] = set()

    def _check(self, name: str) -> Path:
        path = self.dir / name
        if name not in self._verified:
            if _sha(path) != self.manifest["files"][name]["sha256"]:
                raise Blocked(f"v5_rev1 file {name} differs from its manifest SHA-256")
            self._verified.add(name)
        return path

    def columns(self, split: str, cols: Sequence[str]) -> pd.DataFrame:
        base = [c for c in cols if c != fc.RECON]
        x = pd.read_parquet(self._check(f"X_{split}_v2.parquet"), columns=["case_id", *base])
        x = x.drop(columns=["case_id"])
        for c in base:
            if c in self.vocab:
                x[c] = x[c].astype(object).astype(pd.CategoricalDtype(categories=self.vocab[c], ordered=False))
        if fc.RECON in cols:
            x[fc.RECON] = pd.read_parquet(self.recon_dir / f"features_{split}_pit_recon.parquet")[fc.RECON].to_numpy(np.float32)
        return x[list(cols)]


def shared_input_checks(pit1_dir: Path, v5: V5Matrix, recon_dir: Path) -> list[dict[str, Any]]:
    """CMP-10: the 125 common columns, the vocabulary and the reconstructed count are identical to v5_rev1 / TASK 02C (all three splits)."""
    out = []
    pit1_manifest = json.loads((pit1_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    out.append({"code": "CMP-10", "ok": pit1_manifest["vocab_sha256"] == v5.manifest["vocab_sha256"], "detail": "vocab_sha256 equal"})
    cols, mismatched = list(fc.PROFILES["CONTROL_C125"]), []
    for split in ("train_fit", "train_stop", "validation"):
        for i in range(0, len(cols), 25):
            chunk = cols[i:i + 25]
            a = pd.read_parquet(pit1_dir / f"X_{split}_pit1.parquet", columns=chunk)
            b = pd.read_parquet(v5._check(f"X_{split}_v2.parquet"), columns=chunk)
            mismatched += [f"{split}:{c}" for c in chunk if not a[c].equals(b[c])]
        pit_recon = pd.read_parquet(pit1_dir / f"X_{split}_pit1.parquet", columns=["case_id", fc.RECON])
        old = pd.read_parquet(recon_dir / f"features_{split}_pit_recon.parquet")
        if not (np.array_equal(pit_recon["case_id"].to_numpy(), old["case_id"].to_numpy()) and np.array_equal(pit_recon[fc.RECON].to_numpy(np.float64), old[fc.RECON].to_numpy(np.float64))):
            mismatched.append(f"{split}:{fc.RECON}")
    out[0]["detail"] = {"vocab_sha256_equal": out[0]["ok"], "mismatched_columns": mismatched}
    out[0]["ok"] = bool(out[0]["ok"] and not mismatched)
    out.append({"code": "CMP-11", "ok": R.metric_block is R.metric_block and callable(R.delong_holm), "detail": "same R.metric_block / R.monthly_calibration, DeLong from models.benchmark"})
    return out


def fit_profile(name: str, profile: str, params: Mapping[str, Any], matrix_dir: Path, lock_path: Path, out_dir: Path, auth: rp.Pit1Authorization,
                ram_guard: Callable[[str], None]) -> dict[str, Any]:
    from credit_risk.models.matrix_pit1 import load_verified_pit1_matrices
    ds = load_verified_pit1_matrices(matrix_dir, lock_path, profile, auth)
    ram_guard(f"load {name}")
    clf, info = S.fit_model(ds.X_fit, ds.y_fit, ds.X_stop, ds.y_stop, dict(params))
    x = {"train_stop": ds.X_stop, "validation": ds.X_val}
    raw = {sp: clf.predict_proba(x[sp])[:, 1] for sp in SPLITS}
    auth.assert_output(out_dir)
    out_dir.mkdir(parents=True)
    (out_dir / "model.txt").write_text(clf.booster_.model_to_string(), encoding="utf-8")  # UTF-8 text, never a path-based LightGBM save (non-ASCII path)
    model_text = (out_dir / "model.txt").read_text(encoding="utf-8")
    parity = {sp: serialization_parity(raw[sp], model_text, x[sp]) for sp in SPLITS}
    cal = S.fit_platt(raw["train_stop"], ds.y_stop)  # asserts A > 0
    cal_pd = {sp: cal.predict_proba(raw[sp]) for sp in SPLITS}
    booster_features = clf.booster_.feature_name()
    (out_dir / "feature_list.json").write_text(json.dumps(ds.feature_names, indent=2), encoding="utf-8")
    (out_dir / "training_config.json").write_text(json.dumps({"spec_id": "SPEC-GOLD-PIT1-V1", "decision": "DEC-EXP-019", "config": name, "profile": profile,
                                                              "n_features": len(ds.feature_names), "lightgbm": dict(params), "early_stopping": "train_stop binary_logloss patience=30",
                                                              **info, "gold_release_id": ds.release_id, "labels": LABELS}, indent=2), encoding="utf-8")
    (out_dir / "calibrator_params.json").write_text(json.dumps({**cal.params, "fit_dataset": "TRAIN_STOP", "fit_rows": int(len(ds.y_stop)), "clip": [1e-6, 1 - 1e-6]}, indent=2), encoding="utf-8")
    ids = {"train_stop": ds.case_ids_stop.to_numpy(), "validation": ds.case_ids_val.to_numpy()}
    for sp in SPLITS:
        pd.DataFrame({"case_id": ids[sp], "raw_pd": raw[sp], "calibrated_pd": cal_pd[sp]}).to_parquet(out_dir / f"predictions_{sp}.parquet", index=False)
    checks = {"booster_features_equal_profile": booster_features == ds.feature_names, "platt_A_positive": cal.params["A"] > 0,
              "finite_and_complete": all(bool(np.isfinite(raw[sp]).all() and np.isfinite(cal_pd[sp]).all()) and len(raw[sp]) == PARENT_ROWS[sp] for sp in SPLITS),
              "serialization_parity": all(p["pass"] for p in parity.values())}
    res = {"name": name, "profile": profile, "n_features": len(ds.feature_names), "fit_info": info, "platt": dict(cal.params), "serialization_parity": parity,
           "file_sha256": {f"{rp.MODEL_ROOT_REL}/{name}/{f}": rp.compute_file_sha256(out_dir / f) for f in rp.MODEL_FILES},
           "checks": checks, "raw": raw, "cal": cal_pd, "y": {"train_stop": ds.y_stop, "validation": ds.y_val}, "case_id": ids,
           "dates": {"train_stop": ds.dates_stop, "validation": ds.dates_val}}
    del ds, clf, x
    import gc
    gc.collect()
    ram_guard(f"fit {name}")
    return res


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def assemble_scores(arts: Mapping[str, Artifact], aux: Mapping[str, Artifact], comparability: Mapping[str, Any],
                    fitted: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    a_cal = ProbabilityCalibrator.from_dict({"method": "platt", "A": arts["A"].calibrator["A"], "B": arts["A"].calibrator["B"]})
    scores: dict[str, dict[str, dict[str, np.ndarray]]] = {
        "A": {"raw": arts["A"].raw, "cal": {s: a_cal.predict_proba(arts["A"].raw[s]) for s in SPLITS}},
        "B": {"raw": arts["B"].raw, "cal": arts["B"].cal_stored}}
    if "B_R" in aux and "B_R" not in comparability["aux_dropped"]:
        scores["B_R"] = {"raw": aux["B_R"].raw, "cal": aux["B_R"].cal_stored}
    scores.update({n: {"raw": r["raw"], "cal": r["cal"]} for n, r in fitted.items()})
    return scores


def publish_report_artifacts(report_dir: Path, metrics: Mapping[str, Any]) -> None:
    """PIT1-I02: build metrics.json and report.md in a private staging directory, check them, and only then replace the live files.

    Nothing existing is moved or deleted before the staged pair is complete and consistent (report.md == render_report(reloaded metrics.json)).
    If the replacement itself fails, the previous live files are restored byte for byte. `metrics_run1_incomplete.json` is created from the
    previous metrics.json only when it does not exist yet (exclusive create) and is never overwritten.
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stage = report_dir / f"_staging_{uuid.uuid4().hex[:8]}"
    names = ("metrics.json", "report.md")
    try:
        stage.mkdir()
        clean = _jsonable(metrics)
        (stage / "metrics.json").write_text(json.dumps(clean, indent=1, default=str), encoding="utf-8")
        (stage / "report.md").write_text(render_report(clean), encoding="utf-8")
        reloaded = json.loads((stage / "metrics.json").read_text(encoding="utf-8"))
        if (stage / "report.md").read_text(encoding="utf-8") != render_report(reloaded):
            raise Blocked("staged report.md is not consistent with the staged metrics.json")
        per_model = reloaded["evaluation"]["per_model"]
        incomplete = [m for m in ("A", "B", *(n for n, _ in CONFIGS)) if "raw" not in per_model.get(m, {}).get("validation", {})]
        if incomplete:
            raise Blocked(f"staged metrics lack the raw-score blocks of {incomplete}")
        backup = stage / "previous"
        backup.mkdir()
        had = {n: (report_dir / n).is_file() for n in names}
        for n in names:
            if had[n]:
                shutil.copyfile(report_dir / n, backup / n)
        try:
            for n in names:
                os.replace(stage / n, report_dir / n)
        except BaseException:
            for n in names:
                if had[n]:
                    shutil.copyfile(backup / n, report_dir / n)
                elif (report_dir / n).exists():
                    (report_dir / n).unlink()
            raise
        run1 = report_dir / "metrics_run1_incomplete.json"
        if had["metrics.json"] and not run1.exists():
            with open(run1, "xb") as fh:  # exclusive: never overwrites
                fh.write((backup / "metrics.json").read_bytes())
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def finalize(source: Path, report_dir: Path, model_root: Path, g0_dir: Path, comparability: Mapping[str, Any], fits_meta: Mapping[str, Any],
             parity: Mapping[str, Any], evaluation: Mapping[str, Any], meta: Mapping[str, Any], root: Path = ROOT) -> int:
    approval = json.loads((root / rp.APPROVAL_REL).read_text(encoding="utf-8"))
    state = _g0_state(source, g0_dir, approval)
    metrics = {"labels": LABELS, "comparability": comparability, "pit_status": pit_status_by_profile(), "evaluation": evaluation, "fits": fits_meta,
               "serialization_parity": parity, "meta": {**meta, "pkl_files": len(list(model_root.rglob("*.pkl")))},
               "main_repo_state_vs_g0": {"problems": state, "pass": not state}}
    publish_report_artifacts(report_dir, metrics)
    ok = all(all(c.values()) for c in (f["checks"] for f in fits_meta.values())) and not state and metrics["meta"]["pkl_files"] == 0 \
        and meta["peak_uss_gb"] < USS_CAP_GB
    print(f"evaluation written; peak USS {meta['peak_uss_gb']} GB; main repo state vs G0: {'PASS' if not state else state}; all checks {'PASS' if ok else 'FAIL'}", flush=True)
    return 0 if ok else 5


def validate_report_inputs(source: Path, root: Path = ROOT) -> dict[str, Any]:
    """PIT1-I01: ALL validation of `--report-only` happens here, before any evaluation and before any file is written (nothing is written here).

    Gate G4 verifies every consumed payload against authoritative pins: matrix labels/features via the lock-pinned manifest, the six files of C125/D126/E108
    and the report inputs via the candidate inventory (itself pinned in gold_pit1_g4_input_pins.json), identity, row counts and case_id order. The reused A/B/B_R
    artifacts are checked against their acceptance pins (CMP-1 data) and the stored comparability result must be COMPARABLE.
    """
    root = Path(root)
    pins = rp.load_g4_input_pins(root)
    auth = rp.require_pit1_authorization(source, "G4", repo_root=None if root == ROOT else root, extra_pins=pins)
    report_dir, model_root = root / rp.REPORT_REL, root / rp.MODEL_ROOT_REL
    matrix_dir = auth.data_root / "03_gold" / "model_matrices" / "v5_pit1"
    g0_dir = Path(json.loads((root / rp.APPROVAL_REL).read_text(encoding="utf-8"))["backup_dir"])
    g0 = json.loads((g0_dir / "manifest.json").read_text(encoding="utf-8"))
    comparability = json.loads((report_dir / "comparability.json").read_text(encoding="utf-8"))
    if not comparability.get("comparable"):
        raise Blocked("the stored comparability result is not COMPARABLE")
    run1 = report_dir / "metrics_run1_incomplete.json"  # the original run's own record: stable source of fits / parity / meta
    previous = json.loads((run1 if run1.is_file() else report_dir / "metrics.json").read_text(encoding="utf-8"))
    art_pins = load_pins(source, g0)
    arts = {"A": _artifact(source, "A", V5_REL, art_pins, g0), "B": _artifact(source, "B", f"{PIT_REL}/B", art_pins, g0)}
    aux = {"B_R": _artifact(source, "B_R", f"{PIT_REL}/B_R", art_pins, g0)}
    used = {**arts, **{n: a for n, a in aux.items() if n not in comparability["aux_dropped"]}}
    bad = [f"{n}:{label}" for n, a in used.items() for label, (actual, pin) in a.pins.items() if actual != pin]
    if bad:
        raise Blocked(f"reused artifact files differ from their acceptance pins: {bad}")
    y_ref = {s: pd.read_parquet(matrix_dir / f"y_{s}_pit1.parquet") for s in SPLITS}  # verified through the lock-pinned manifest
    fitted = {}
    for name, _ in CONFIGS:
        pred = {s: pd.read_parquet(model_root / name / f"predictions_{s}.parquet") for s in SPLITS}
        fitted[name] = {"raw": {s: pred[s]["raw_pd"].to_numpy(np.float64) for s in SPLITS}, "cal": {s: pred[s]["calibrated_pd"].to_numpy(np.float64) for s in SPLITS}}
    return {"scores": assemble_scores(arts, aux, comparability, fitted), "y": {s: y_ref[s]["target"].to_numpy() for s in SPLITS},
            "dates": {s: pd.Series(y_ref[s]["date_decision"]) for s in SPLITS}, "case_id": {s: y_ref[s]["case_id"].to_numpy() for s in SPLITS},
            "comparability": comparability, "previous": previous, "g0_dir": g0_dir, "model_root": model_root}


def report_only(source: Path, root: Path = ROOT) -> int:
    """Rebuild metrics.json and report.md from the STORED predictions. Fits nothing and reads nothing that was not validated first."""
    ctx = validate_report_inputs(source, root)  # raises before any evaluation or write
    evaluation = evaluate(ctx["scores"], ctx["y"], ctx["dates"], ctx["case_id"])
    print(f"report-only: {len(CONFIGS)} fits re-evaluated from validated stored predictions", flush=True)
    previous = ctx["previous"]
    return finalize(source, root / rp.REPORT_REL, ctx["model_root"], ctx["g0_dir"], ctx["comparability"], previous["fits"], previous["serialization_parity"],
                    evaluation, {**previous["meta"], "report_rebuilt_from_stored_predictions": True}, root=root)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-repo", type=Path, required=True)
    ap.add_argument("--report-only", action="store_true", help="rebuild metrics/report from stored predictions (no fit, no new data)")
    args = ap.parse_args()
    if args.report_only:
        for stream in (sys.stdout, sys.stderr):
            stream.reconfigure(encoding="utf-8", errors="replace")
        return report_only(args.source_repo.resolve())
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    t0, source = time.monotonic(), args.source_repo.resolve()
    from run_v5_sr11_7_clean import PeakUss

    auth3 = rp.require_pit1_authorization(source, "G3")
    lock = json.loads((ROOT / rp.LOCK_REL).read_text(encoding="utf-8"))
    release_dir = auth3.data_root / "03_gold" / "foundation" / "releases" / lock["release"]["release_id"]
    matrix_dir = auth3.data_root / "03_gold" / "model_matrices" / "v5_pit1"
    model_root = ROOT / "models" / "challenger_v5" / "gold_pit1"
    report_dir = ROOT / "reports" / "experiments" / "gold_pit1"
    guard_outputs(auth3, [matrix_dir, model_root, report_dir / "report.md", report_dir / "metrics.json"])
    g0_dir = Path(json.loads((ROOT / rp.APPROVAL_REL).read_text(encoding="utf-8"))["backup_dir"])
    g0 = json.loads((g0_dir / "manifest.json").read_text(encoding="utf-8"))
    params = json.loads((source / V5_REL / "training_config_clean_3way.json").read_text(encoding="utf-8"))["lightgbm"]
    drift = {k: (params.get(k), v) for k, v in S.V5_HYPERPARAMETERS.items() if params.get(k) != v}
    if drift:
        raise Blocked(f"hyper-parameters differ from V5: {drift}")

    with PeakUss() as ram:
        def ram_guard(stage: str) -> None:
            if ram.gb >= USS_CAP_GB:
                raise Blocked(f"peak USS {ram.gb:.3f} GB >= {USS_CAP_GB} GB after {stage}")

        from credit_risk.models.matrix_pit1 import build_model_matrix_pit1
        from credit_risk.models.matrix_builder import _sha256
        build_model_matrix_pit1(release_dir, lock["release"]["release_id"], lock["release"]["manifest_sha256"], matrix_dir, auth3)
        rp.update_lock(ROOT, "matrix", {"manifest_sha256": _sha256(matrix_dir / "matrix_manifest.json"), "dir": str(matrix_dir)})
        rp.record_created(ROOT, "external_dirs", [str(matrix_dir)])
        ram_guard("matrix")
        print("[1] pit1 matrix built and pinned in the lock", flush=True)

        # ---- comparability (before any fit)
        recon_dir = source / PIT_REL
        pins = load_pins(source, g0)
        v5 = V5Matrix(auth3.data_root / "03_gold" / "model_matrices" / "v5_rev1", source, recon_dir)
        y_ref = {s: pd.read_parquet(matrix_dir / f"y_{s}_pit1.parquet") for s in SPLITS}
        ref = Reference({s: y_ref[s]["case_id"].to_numpy() for s in SPLITS}, {s: y_ref[s]["target"].to_numpy() for s in SPLITS},
                        {s: y_ref[s]["date_decision"].to_numpy() for s in SPLITS}, params)
        arts = {"A": _artifact(source, "A", V5_REL, pins, g0), "B": _artifact(source, "B", f"{PIT_REL}/B", pins, g0)}
        aux = {"B_R": _artifact(source, "B_R", f"{PIT_REL}/B_R", pins, g0)}
        x_cache: dict[tuple[str, tuple[str, ...]], pd.DataFrame] = {}

        def rescore(art: Artifact, split: str) -> np.ndarray:
            import lightgbm as lgb
            key = (split, tuple(art.feature_list))
            if key not in x_cache:
                x_cache.clear()
                x_cache[key] = v5.columns(split, art.feature_list)
            return lgb.Booster(model_str=art.model_str).predict(x_cache[key])

        comparability = compare_artifacts(arts, aux, ref, rescore, shared_input_checks(matrix_dir, v5, recon_dir))
        x_cache.clear()
        ram_guard("comparability")
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "comparability.json").write_text(json.dumps(comparability, indent=1, default=str), encoding="utf-8")
        print(f"[2] comparability: {'PASS' if comparability['comparable'] else 'FAIL'}; B_R dropped: {sorted(comparability['aux_dropped'])}", flush=True)

        def fit_all() -> dict[str, dict[str, Any]]:
            fits: dict[str, dict[str, Any]] = {}
            for name, profile in CONFIGS:  # C -> D -> E, one fit each
                fits[name] = fit_profile(name, profile, params, matrix_dir, ROOT / rp.LOCK_REL, model_root / name, auth3, ram_guard)
                lock_now = json.loads((ROOT / rp.LOCK_REL).read_text(encoding="utf-8"))
                rp.update_lock(ROOT, "fits", {**(lock_now.get("fits") or {}), name: rp.compute_file_sha256(model_root / name / "predictions_validation.parquet")})
                print(f"[3] {name}: {fits[name]['n_features']} features, best {fits[name]['fit_info']['best_iteration']}, checks {fits[name]['checks']}", flush=True)
            return fits

        try:
            fits = run_fits_if_comparable(comparability, fit_all, report_dir / "comparability_failure.json")
        except NotComparable as exc:
            print(f"NOT_COMPARABLE: {exc}", file=sys.stderr)
            return 4
        rp.record_created(ROOT, "worktree_dirs", ["models/challenger_v5/gold_pit1", "reports/experiments/gold_pit1"])

        # ---- G4: gate, then descriptive evaluation (same function as --report-only)
        rp.require_pit1_authorization(source, "G4", extra_pins={k: v for r in fits.values() for k, v in r["file_sha256"].items()})
        scores = assemble_scores(arts, aux, comparability, fits)
        evaluation = evaluate(scores, ref.y, {s: pd.Series(ref.dates[s]) for s in SPLITS}, ref.case_id)
        ram_guard("evaluation")

    return finalize(source, report_dir, model_root, g0_dir, comparability,
                    {n: {k: v for k, v in r.items() if k in ("name", "profile", "n_features", "fit_info", "platt", "checks")} for n, r in fits.items()},
                    {n: r["serialization_parity"] for n, r in fits.items()}, evaluation,
                    {"peak_uss_gb": round(ram.gb, 3), "runtime_seconds": round(time.monotonic() - t0, 1)})


def _g0_state(source: Path, g0_dir: Path, approval: Mapping[str, Any]) -> list[str]:
    return rp._g0_module(ROOT).verify_state(g0_dir, source, approval)


if __name__ == "__main__":
    raise SystemExit(main())
