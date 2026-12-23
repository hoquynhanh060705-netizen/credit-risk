"""TASK 03B (SPEC-TASK03B-DIAGNOSTICS-V3): fail-closed runner of the fundamentals-first evaluation diagnostics.

    .venv\\Scripts\\python.exe scripts/experiments/run_task03b_diagnostics.py

Order: AC-0 -> AC-3 (a..f) -> P0 -> P1 -> AC-4..AC-8. Reads only the 14 pinned inputs; no model is fitted, refitted or scored;
no TEST / Lockbox path. A failed gate stops the run and nothing is deleted. POST-LOCKBOX EXPLORATORY, promotion: NONE.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.evaluation import fundamentals_diagnostics as F  # noqa: E402
from credit_risk.mlops.metrics import compute_credit_risk_metrics  # noqa: E402
from credit_risk.mlops.stability import DomainStabilityMonitor, StabilityThresholds, _assign_numeric_bins  # noqa: E402
from credit_risk.models.calibration import ProbabilityCalibrator, compute_ece, compute_monthly_calibration_summary  # noqa: E402
from credit_risk.models.v5_pit_remediation import metric_block, plan_sha256  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402

SPEC_ID = "SPEC-TASK03B-DIAGNOSTICS-V3"
LABEL = "POST-LOCKBOX EXPLORATORY"
PLAN = "docs/plans/plan_task03b_evaluation_diagnostics.md"
APPROVED_PLAN_SHA256 = "64ac53dc70949d972a127b4bb3bccef0b18df2ca93bf89d1370479252bce1af3"  # Human approval 2026-12-08
OUT = "reports/experiments/task03b_diagnostics"
CANDIDATE = "docs/handoffs/cr_task03b_diagnostics_candidate.json"
CODE_FILES = ["src/credit_risk/evaluation/fundamentals_diagnostics.py", "scripts/experiments/run_task03b_diagnostics.py",
              "tests/unit/test_fundamentals_diagnostics.py", PLAN]
M, P = "models/challenger_v5/", "models/challenger_v5/pit_remediation/"
INPUTS: dict[str, tuple[str, str]] = {
    "I1": (M + "predictions_train_stop_clean_3way.parquet", "f63a0e414a6600421f5846185893d34dc1519153f8c40a6ee7e0bc3ca0054578"),
    "I2": (M + "predictions_validation_clean_3way.parquet", "7ac51fde80316003e0e172e7b311c2955e8c4f0ac8d10995ce0f5e6eedfe9150"),
    "I3": (M + "calibrated/predictions_validation_calibrated.parquet", "7917021bd46e559882e09baa5f0e3f14bcf3a256937d621b8e66cfe55e8be3b9"),
    "I4": (M + "calibrated/calibrator_params.json", "01aa15dc0921980867199b88dafde754b348e0339689138e42f217de42265121"),
    "I5": (M + "training_config_clean_3way.json", "81c5d077f5b599d589e3c54ae3a2bf61469b3d1a268b813570834bf26947b89c"),
    "I6": ("kaggle_staging/data/y_train_stop_v2.parquet", "82fb5b3aebcf8aa309c16392527c0a0b369e59143152b02814e174f6b823dad9"),
    "I7": ("kaggle_staging/data/y_validation_v2.parquet", "b4d1324803e3067610e3b1c8feb802b584d1c9c4303d1fdc921e1a8c973068f6"),
    "I8": (P + "B/predictions_train_stop.parquet", "decc7b6cf8af59292e5ab045aa29a819d785b96e541575a3e12fe1016bb1a5e7"),
    "I9": (P + "B/predictions_validation.parquet", "df2a837cd8f7e311f20d9a5e2aeca2ef2657b252dc2da7816d6bc89014de6298"),
    "I10": (P + "B_R/predictions_train_stop.parquet", "3787bf556c6c16734d5aab20a5eb0f80de62614b18d3fc0f50293d1b647d4955"),
    "I11": (P + "B_R/predictions_validation.parquet", "e1bd33789b49cf8088b1794b0dc90bc32e73fdf82b882f4475984855ecf8f74b"),
    "I12": (P + "C/predictions_train_stop.parquet", "2b12d03362a5e7db5a0e8d5d09f6e96e05374459f56bfaaaa21a227360575533"),
    "I13": (P + "C/predictions_validation.parquet", "0e410b95178a5869bbf5befc126afed1d3815fefdee913fd3f4a864915a37d30"),
    "I14": ("reports/experiments/v5_pit_remediation_audit.json", "59989a1d7885534d09e4769bbf4cd572ad0b4b474a0dd94b90d8058a72ba934a"),
}
SPLITS = ("train_stop", "validation")
ROWS = {"train_stop": 241_856, "validation": 226_794}
VAL_DEFAULTS = 9_913
E02_REF = {"raw": {"log_loss": 0.158245, "brier": 0.039443, "ece_10": 0.008047, "roc_auc": 0.775809},
           "calibrated": {"log_loss": 0.157771, "brier": 0.039393, "ece_10": 0.005903, "roc_auc": 0.775809}}
CODEX_GRAD = (-3.58909187175e-5, 7.61297327541e-6)
CODEX_NORM = 3.66894454643e-5
BOOTSTRAP_B, BOOTSTRAP_SEED = 2000, 20261208
USS_CAP_GB = 3.5

NOTE_THRESHOLD = "Ngưỡng 0,03 / 0,08 / 0,15 là ngưỡng chính sách hiện có, không phải ngưỡng tối ưu."
NOTE_ORACLE = "Mốc dùng tỷ lệ vỡ nợ của chính VALIDATION là oracle reference, chỉ để minh họa hồi cứu."
NOTE_STOP = ("TRAIN_STOP đã được dùng để chọn hyperparameter, early stopping và fit Platt, nên chỉ số trên tập này có nguy cơ lạc quan "
             "(không khẳng định mọi chỉ số chắc chắn bị chệch lên).")
NOTE_IID = ("CI giả định các hồ sơ độc lập (i.i.d.). Dữ liệu không có mã khách hàng xuyên hồ sơ và các hồ sơ cùng tuần, tháng chịu chung "
            "cú sốc, nên CI có thể hẹp hơn thực tế. CI không bao gồm bất định của mô hình (tham số, hyperparameter, seed) hay của shift.")
NOTE_SE = ("SE Platt là xấp xỉ dựa trên độ cong tại tham số đã lưu, có điều kiện trên điểm V5 cố định; không phải sai số chuẩn MLE đã được "
           "xác thực, không phải sai số tham số của V5, và dải ±1,96·SE không bảo đảm độ phủ 95%.")
FORBIDDEN_WORDS = ("horizon", "12 tháng", "12-month", "12 months")


class Blocked(Exception):
    """A registered gate failed: stop, keep every file, report BLOCKED."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_mismatches() -> list[str]:
    return [k for k, (rel, sha) in INPUTS.items() if not (REPO_ROOT / rel).is_file() or sha256(REPO_ROOT / rel) != sha]


def preflight() -> None:
    """AC-0. Creates nothing."""
    got = plan_sha256((REPO_ROOT / PLAN).read_bytes())
    if got != APPROVED_PLAN_SHA256:
        raise Blocked(f"AC-0: plan canonical SHA-256 {got} != approved {APPROVED_PLAN_SHA256}")
    bad = input_mismatches()
    if bad:
        raise Blocked(f"AC-0: input SHA-256 mismatch: {bad}")
    out = REPO_ROOT / OUT
    if out.exists() and any(out.iterdir()):
        raise Blocked(f"AC-0: output guard: {OUT} is not empty")
    if (REPO_ROOT / CANDIDATE).exists():
        raise Blocked(f"AC-0: output guard: {CANDIDATE} already exists")


def worktree_status() -> set[str]:
    raw = subprocess.run(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd=REPO_ROOT, check=True,
                         capture_output=True).stdout.decode("utf-8")
    return {e for e in raw.split("\0") if e}


def jdump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=_py), encoding="utf-8")


def _py(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(f"not JSON serialisable: {type(v)}")


def inp(key: str) -> Path:
    return REPO_ROOT / INPUTS[key][0]


# ---------------------------------------------------------------- load
def load() -> dict[str, Any]:
    y = {sp: pd.read_parquet(inp(k)) for sp, k in (("train_stop", "I6"), ("validation", "I7"))}
    v5 = {sp: pd.read_parquet(inp(k)) for sp, k in (("train_stop", "I1"), ("validation", "I2"))}
    cal_file = pd.read_parquet(inp("I3"))
    platt = ProbabilityCalibrator.from_json(inp("I4"))
    if platt.method != "platt":
        raise Blocked("I4 recommended calibrator is not Platt")
    data: dict[str, Any] = {
        "y": {sp: y[sp]["target"].to_numpy(np.int32) for sp in SPLITS},
        "months": {sp: pd.to_datetime(y[sp]["date_decision"]).dt.strftime("%Y-%m").to_numpy() for sp in SPLITS},
        "dates": {sp: y[sp]["date_decision"] for sp in SPLITS},
        "platt": dict(platt.params), "scores": {}, "training_config": json.loads(inp("I5").read_text(encoding="utf-8")),
    }
    ids = {sp: y[sp]["case_id"].to_numpy() for sp in SPLITS}
    raw = {sp: v5[sp]["y_score"].to_numpy(np.float64) for sp in SPLITS}
    cal = {sp: platt.predict_proba(raw[sp]) for sp in SPLITS}  # the only allowed transform: stored mapping on stored scores
    data["scores"]["A"] = {"raw": raw, "calibrated": cal}
    order_ok = all(np.array_equal(v5[sp]["case_id"].to_numpy(), ids[sp]) and np.array_equal(v5[sp]["y_true"].to_numpy(), data["y"][sp])
                   for sp in SPLITS)
    order_ok &= bool(np.array_equal(cal_file["case_id"].to_numpy(), ids["validation"])
                     and np.array_equal(cal_file["y_true"].to_numpy(), data["y"]["validation"]))
    for model, (k_stop, k_val) in {"B": ("I8", "I9"), "B_R": ("I10", "I11"), "C": ("I12", "I13")}.items():
        frames = {"train_stop": pd.read_parquet(inp(k_stop)), "validation": pd.read_parquet(inp(k_val))}
        order_ok &= all(np.array_equal(frames[sp]["case_id"].to_numpy(), ids[sp]) for sp in SPLITS)
        data["scores"][model] = {"raw": {sp: frames[sp]["raw_pd"].to_numpy(np.float64) for sp in SPLITS},
                                 "calibrated": {sp: frames[sp]["calibrated_pd"].to_numpy(np.float64) for sp in SPLITS}}
    order_ok &= all(len(data["y"][sp]) == ROWS[sp] and len(np.unique(ids[sp])) == ROWS[sp] for sp in SPLITS)
    data["order_ok"] = bool(order_ok)
    data["i3_max_abs"] = float(np.max(np.abs(cal["validation"] - cal_file["y_prob_platt"].to_numpy(np.float64))))
    return data


# ---------------------------------------------------------------- AC-3
def ac3(data: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    checks["AC-3a"] = {"pass": data["i3_max_abs"] <= 1e-12, "max_abs_diff": data["i3_max_abs"]}
    checks["AC-3d"] = {"pass": data["order_ok"]}
    y = data["y"]
    got = {k: metric_block(y["validation"], data["scores"]["A"][k]["validation"]) for k in ("raw", "calibrated")}
    e02 = {f"{k}.{m}": [round(got[k][m], 6), ref] for k, refs in E02_REF.items() for m, ref in refs.items()}
    checks["AC-3b"] = {"pass": all(abs(a - b) < 5e-7 for a, b in e02.values()), "got_vs_e02": e02}
    audit = json.loads(inp("I14").read_text(encoding="utf-8"))["metrics"]["per_model"]
    worst = 0.0
    for model in ("A", "B", "B_R", "C"):
        for sp in SPLITS:
            for kind in ("raw", "calibrated"):
                new = metric_block(y[sp], data["scores"][model][kind][sp])
                worst = max([worst] + [abs(new[m] - v) for m, v in audit[model][sp][kind].items()])
    checks["AC-3c"] = {"pass": worst <= 1e-12, "max_abs_diff": worst}

    s_stop = data["scores"]["A"]["raw"]["train_stop"]
    z, a, b = F.platt_logit(s_stop), data["platt"]["A"], data["platt"]["B"]
    grad = F.platt_gradient(z, y["train_stop"], a, b)
    grad.update(s_min=float(s_stop.min()), s_max=float(s_stop.max()), clip_active=bool(s_stop.min() < 1e-7 or s_stop.max() > 1 - 1e-7),
                codex_reference={"grad_over_n": list(CODEX_GRAD), "grad_l2_over_n": CODEX_NORM},
                reproduction=F.reproduce_reference(grad, CODEX_GRAD, CODEX_NORM))
    status_ok = (grad["diagnostic_status"] == "STATIONARITY_REFERENCE_NOT_MET") == (grad["grad_l2_over_n"] >= F.STATIONARITY_REFERENCE)
    parts = {"e1_finite": grad["finite"], "e2_bitwise": grad["repeat_bitwise_identical"], "e3_finite_difference": grad["fd_check"]["pass"],
             "e4_codex_reproduction": grad["reproduction"]["pass"], "e5_status_consistent": status_ok}
    checks["AC-3e"] = {"pass": all(parts.values()), **parts}
    fisher = F.platt_fisher(z, a, b)
    checks["AC-3f"] = {"pass": fisher["valid"]}
    return {"checks": checks, "gradient": grad, "fisher": fisher}


# ---------------------------------------------------------------- P0
def metric_row(model: str, split: str, kind: str, y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    m = metric_block(y, p)
    ks = compute_credit_risk_metrics(y, p, decimals=12)["ks_statistic"]
    return {"model": model, "split": split, "score_type": kind, "n": m["n"], "defaults": m["defaults"], "default_rate": m["default_rate"],
            "mean_pd": m["mean_pd"], "roc_auc": m["roc_auc"], "ap": m["ap"], "gini": m["gini"], "ks": ks, "log_loss": m["log_loss"],
            "brier": m["brier"], "ece_10": m["ece_10"], "label": LABEL}


def p0(data: dict[str, Any]) -> dict[str, Any]:
    y, sc = data["y"], data["scores"]
    table = [metric_row("V5", sp, k, y[sp], sc["A"][k][sp]) for sp in SPLITS for k in ("raw", "calibrated")]
    table += [metric_row(m, sp, "calibrated", y[sp], sc[m]["calibrated"][sp]) for m in ("A", "B", "B_R", "C") for sp in SPLITS]
    yv, cal = y["validation"], sc["A"]["calibrated"]["validation"]
    tag = {"split": "validation", "score_type": "calibrated", "label": LABEL}
    confusion = [{**F.confusion_rates(yv, cal, t), **tag} for t in F.POLICY_THRESHOLDS]
    tiers = [{**r, **tag} for r in F.tier_table(yv, cal)]
    reliability = [{**r, "split": "validation", "score_type": k, "label": LABEL}
                   for k in ("raw", "calibrated") for r in F.reliability_table(yv, sc["A"][k]["validation"])]
    monthly = []
    summary = compute_monthly_calibration_summary(yv, {k: sc["A"][k]["validation"] for k in ("raw", "calibrated")}, data["dates"]["validation"])
    for e in summary:
        mask = data["months"]["validation"] == e["month"]
        rate = float(yv[mask].mean())
        for k in ("raw", "calibrated"):
            mean_pd = float(sc["A"][k]["validation"][mask].mean())
            monthly.append({"month": e["month"], "n": e["rows"], "defaults": e["defaults"], "default_rate": rate, "mean_pd": mean_pd,
                            "gap_abs": mean_pd - rate, "gap_rel": (mean_pd - rate) / rate, "flag": "LOW_N" if e["rows"] < 10_000 else "",
                            "split": "validation", "score_type": k, "label": LABEL})
    base = F.reference_baselines(yv, float(y["train_stop"].mean()))
    for k in ("raw", "calibrated"):
        row = next(r for r in table if r["model"] == "V5" and r["split"] == "validation" and r["score_type"] == k)
        base[f"v5_{k}_brier_skill_vs_oracle"] = 1 - row["brier"] / base["oracle_brier"]
    return {"metric_table": table, "confusion": confusion, "tiers": tiers, "reliability": reliability, "monthly": monthly, "baselines": base}


# ---------------------------------------------------------------- P1
def score_psi(base: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    monitor = DomainStabilityMonitor(thresholds=StabilityThresholds(), num_bins=10)
    monitor.fit(pd.DataFrame({"risk_score": base}), feature_cols=["risk_score"])  # histogram of the reference, no model
    res = monitor.evaluate_slice(pd.DataFrame({"risk_score": target}), slice_label="validation").feature_results["risk_score"]
    spec = monitor.specs["risk_score"]
    counts = np.bincount(_assign_numeric_bins(target, spec.bin_edges, len(spec.bin_labels) - 1), minlength=len(spec.bin_labels))
    edges = [None, *spec.bin_edges[1:-1], None]
    bins = []
    for i, name in enumerate(spec.bin_labels):
        low, high = (edges[i], edges[i + 1]) if name != "missing" else (None, None)
        bins.append({"bin": name, "lower": low, "upper": high, "train_stop_count": int(spec.baseline_counts[i]),
                     "validation_count": int(counts[i]), "psi_contribution": float(res.bucket_contributions[i]),
                     "split": "train_stop->validation", "score_type": "raw", "label": LABEL})
    return {"psi": float(res.csi_value), "status": res.status, "epsilon": 1e-4, "bins": bins}


def p1(data: dict[str, Any]) -> dict[str, Any]:
    y, sc = data["y"], data["scores"]
    boot = F.bootstrap_ci(y["validation"], {k: sc["A"][k]["validation"] for k in ("raw", "calibrated")}, data["months"]["validation"],
                          BOOTSTRAP_B, BOOTSTRAP_SEED)
    boot["ci"] = [{**r, "split": "validation", "label": LABEL} for r in boot["ci"]]
    murphy = [{"model": "V5", "split": sp, "score_type": k, **F.murphy_decomposition(y[sp], sc["A"][k][sp]), "label": LABEL}
              for sp in SPLITS for k in ("raw", "calibrated")]
    murphy += [{"model": m, "split": "validation", "score_type": "calibrated",
                **F.murphy_decomposition(y["validation"], sc[m]["calibrated"]["validation"]), "label": LABEL} for m in ("A", "B", "B_R", "C")]
    return {"bootstrap": boot, "murphy": murphy, "score_psi": score_psi(sc["A"]["raw"]["train_stop"], sc["A"]["raw"]["validation"])}


# ---------------------------------------------------------------- outputs
def figures(res: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rel = pd.DataFrame(res["p0"]["reliability"])
    fig, ax = plt.subplots(figsize=(6.4, 6))
    top = float(max(rel["wilson_high"].max(), rel["mean_pd"].max())) * 1.05
    ax.plot([0, top], [0, top], "--", color="grey", label="Hiệu chỉnh hoàn hảo")
    for kind, marker, name in (("raw", "o", "V5 raw"), ("calibrated", "s", "V5 sau Platt")):
        d = rel[rel["score_type"] == kind]
        err = [d["default_rate"] - d["wilson_low"], d["wilson_high"] - d["default_rate"]]
        ax.errorbar(d["mean_pd"], d["default_rate"], yerr=err, marker=marker, capsize=3, label=name)
    ax.set(xlabel="PD dự báo trung bình trong bin", ylabel="Tỷ lệ vỡ nợ quan sát", xlim=(0, top), ylim=(0, top),
           title="Reliability — VALIDATION, 10 bin phân vị (Wilson 95%)\nPOST-LOCKBOX EXPLORATORY")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "reliability_v5_validation.png", dpi=150)
    plt.close(fig)

    mon = pd.DataFrame(res["p0"]["monthly"])
    months = sorted(mon["month"].unique())
    x = np.arange(len(months))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(x - 0.25, mon[mon["score_type"] == "calibrated"]["default_rate"], 0.25, label="Tỷ lệ vỡ nợ quan sát")
    ax.bar(x, mon[mon["score_type"] == "raw"]["mean_pd"], 0.25, label="PD trung bình (raw)")
    ax.bar(x + 0.25, mon[mon["score_type"] == "calibrated"]["mean_pd"], 0.25, label="PD trung bình (Platt)")
    counts = mon[mon["score_type"] == "raw"]["n"].tolist()
    ax.set_xticks(x, [f"{m}\nn={n:,}" for m, n in zip(months, counts)])
    ax.set_title("V5 — PD dự báo và tỷ lệ vỡ nợ theo tháng, VALIDATION\nPOST-LOCKBOX EXPLORATORY")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "monthly_pd_vs_default_rate.png", dpi=150)
    plt.close(fig)

    tiers = pd.DataFrame(res["p0"]["tiers"])
    x = np.arange(len(tiers))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    a1.bar(x, tiers["n"])
    a1.set_xticks(x, tiers["tier"])
    a1.set_title("Số hồ sơ theo tier")
    a2.bar(x - 0.2, tiers["default_rate"], 0.4, label="Tỷ lệ vỡ nợ quan sát")
    a2.bar(x + 0.2, tiers["mean_pd"], 0.4, label="PD trung bình (Platt)")
    a2.set_xticks(x, tiers["tier"])
    a2.set_title("Thực tế và dự báo theo tier")
    a2.legend()
    fig.suptitle("VALIDATION, PD sau Platt — ngưỡng chính sách, không phải ngưỡng tối ưu — POST-LOCKBOX EXPLORATORY")
    fig.tight_layout()
    fig.savefig(out / "tiers_validation.png", dpi=150)
    plt.close(fig)


def tables(res: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fisher = res["p1"]["platt_fisher"]
    bands = [{**b, "split": "train_stop", "score_type": "raw s -> calibrated", "se_type": fisher["se_type"], "label": LABEL}
             for b in fisher["pd_bands"]]
    frames = {"metric_table": res["p0"]["metric_table"], "confusion_validation": res["p0"]["confusion"], "tiers_validation": res["p0"]["tiers"],
              "reliability_validation": res["p0"]["reliability"], "monthly_validation": res["p0"]["monthly"],
              "bootstrap_ci_validation": res["p1"]["bootstrap"]["ci"], "murphy": res["p1"]["murphy"], "platt_pd_bands": bands,
              "score_psi_bins": res["p1"]["score_psi"]["bins"]}
    for name, rows in frames.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, encoding="utf-8")


def f(v: Any, nd: int = 4) -> str:
    return "—" if v is None else f"{v:.{nd}f}".replace(".", ",")


def pct(v: Any, nd: int = 2) -> str:
    return "—" if v is None else f"{100 * v:.{nd}f}%".replace(".", ",")


def num(v: int) -> str:
    return f"{v:,}".replace(",", ".")


def md_table(head: list[str], rows: list[list[Any]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *["| " + " | ".join(str(c) for c in r) + " |" for r in rows], ""]


def tag(split: str, kind: str) -> str:
    return f"*[{split} · {kind} · {LABEL}]*"


def report(res: dict[str, Any]) -> str:
    p0r, p1r, base = res["p0"], res["p1"], res["p0"]["baselines"]
    grad, fis, boot, psi = p1r["platt_gradient"], p1r["platt_fisher"], p1r["bootstrap"], p1r["score_psi"]
    a, b = grad["A"], grad["B"]
    v = {(r["model"], r["split"], r["score_type"]): r for r in p0r["metric_table"]}
    L = [f"# Đánh giá mô hình V5 và phân tích sai số — từ nền tảng đến số liệu dự án ({SPEC_ID})", "",
         f"**{LABEL}.** `promotion: NONE`. Không fit, không scoring lại mô hình; không đọc tập TEST. Các số liệu không dùng để chọn mô hình.", "",
         "## 0. Cách đọc báo cáo", "",
         "- **PD dự báo** là ước lượng của mô hình, không phải xác suất vỡ nợ thật. **Kết cục** của mỗi hồ sơ chỉ là 0 hoặc 1.",
         "- **raw**: xác suất do V5 xuất ra. **Platt (calibrated)**: raw đã hiệu chỉnh bằng tham số lưu sẵn.",
         "- **VALIDATION**: các hồ sơ nằm sau giai đoạn huấn luyện theo thời gian. VALIDATION đã được xem nhiều lần trong các thí nghiệm trước.",
         f"- {NOTE_STOP}",
         "- Định nghĩa chi tiết của nhãn mục tiêu không có trong tài liệu nguồn; báo cáo không giả định thêm.", ""]

    L += ["## 1. Confusion matrix và các chỉ số phân loại", "",
          "Chọn một ngưỡng t, coi hồ sơ có PD ≥ t là \"dự báo vỡ nợ\", rồi so với kết cục thật:", "",
          "- TP: dự báo vỡ nợ và vỡ nợ thật. FP: dự báo vỡ nợ nhưng không vỡ. FN: bỏ sót ca vỡ nợ. TN: dự báo đúng ca không vỡ.",
          "- Accuracy = (TP+TN)/n; Precision = TP/(TP+FP); Recall = TP/(TP+FN); Specificity = TN/(TN+FP); F1 = 2PR/(P+R).",
          "- Ví dụ 8 hồ sơ giả định (tài liệu nền tảng), ngưỡng 0,5: TP 2, FP 1, FN 1, TN 4; Accuracy 0,75; Precision = Recall = F1 = 0,667; Specificity 0,80.", "",
          tag("VALIDATION", "PD sau Platt"), "", f"**{NOTE_THRESHOLD}**", ""]
    L += md_table(["Ngưỡng", "TP", "FP", "FN", "TN", "Accuracy", "Precision", "Recall", "Specificity", "F1"],
                  [[f(c["threshold"], 2), num(c["TP"]), num(c["FP"]), num(c["FN"]), num(c["TN"]), pct(c["accuracy"]), pct(c["precision"]),
                    pct(c["recall"]), pct(c["specificity"]), f(c["f1"])] for c in p0r["confusion"]])

    cal_val, raw_val = v[("V5", "validation", "calibrated")], v[("V5", "validation", "raw")]
    L += ["## 2. Mốc tham chiếu và nghịch lý Accuracy", "",
          "Một chỉ số chỉ có nghĩa khi so với một mốc. Ba dòng đầu là mốc không dùng mô hình; hai dòng cuối là V5 để so sánh.", "",
          tag("VALIDATION", "dự báo hằng"), "", f"**{NOTE_ORACLE}** Mốc lấy tỷ lệ của TRAIN_STOP không dùng thông tin của VALIDATION.", ""]
    L += md_table(["Mốc / mô hình", "Brier", "Log Loss", "AP", "Accuracy", "Recall"], [
        [f"Hằng = tỷ lệ vỡ nợ VALIDATION {pct(base['default_rate'])} (oracle)", f(base["oracle_brier"], 6), f(base["oracle_log_loss"], 6), f(base["random_ap"]), "—", "—"],
        [f"Hằng = tỷ lệ vỡ nợ TRAIN_STOP {pct(base['train_stop_rate'])} (không oracle)", f(base["train_stop_constant_brier"], 6), f(base["train_stop_constant_log_loss"], 6), "—", "—", "—"],
        ["Luôn dự báo \"không vỡ nợ\"", "—", "—", "—", pct(base["always_zero_accuracy"]), "0%"],
        ["V5 raw", f(raw_val["brier"], 6), f(raw_val["log_loss"], 6), f(raw_val["ap"]), "—", "—"],
        ["V5 sau Platt", f(cal_val["brier"], 6), f(cal_val["log_loss"], 6), f(cal_val["ap"]), "—", "—"]])
    L += [f"- **Nghịch lý Accuracy:** không phát hiện được ca vỡ nợ nào vẫn đạt Accuracy {pct(base['always_zero_accuracy'])}, vì ca vỡ nợ chỉ chiếm {pct(base['default_rate'])}.",
          f"- Brier của V5 trông nhỏ nhưng phải so với mốc {f(base['oracle_brier'], 6)}, không phải với 0. Brier skill (1 − Brier/Brier mốc oracle): raw {pct(base['v5_raw_brier_skill_vs_oracle'])}, Platt {pct(base['v5_calibrated_brier_skill_vs_oracle'])}.",
          "- AP của một bộ xếp hạng ngẫu nhiên xấp xỉ tỷ lệ vỡ nợ, không phải 0,5.", ""]

    L += ["## 3. Phân hạng rủi ro (risk tier)", "",
          "Hệ thống chia PD thành 4 hạng: LOW [0; 0,03), MEDIUM [0,03; 0,08), HIGH [0,08; 0,15), CRITICAL [0,15; 1].", "",
          tag("VALIDATION", "PD sau Platt"), "", f"**{NOTE_THRESHOLD}**", ""]
    L += md_table(["Tier", "Số hồ sơ", "Tỷ trọng", "Số vỡ nợ", "Tỷ lệ vỡ nợ", "PD trung bình", "PD − thực tế"],
                  [[t["tier"], num(t["n"]), pct(t["share"]), num(t["defaults"]), pct(t["default_rate"]), pct(t["mean_pd"]), pct(t["pd_minus_rate"])]
                   for t in p0r["tiers"]])
    L += ["![Tier](figures/tiers_validation.png)", ""]

    L += ["## 4. Bảng chỉ số thống nhất", "",
          "| Chỉ số | Đo điều gì | Tốt hơn khi |", "|---|---|---|",
          "| ROC-AUC | Xác suất một ca vỡ nợ được xếp trên một ca không vỡ nợ | cao (0,5 = ngẫu nhiên) |",
          "| Gini = 2·AUC − 1 | Cùng thông tin với AUC, thang [−1, 1] (0 = ngẫu nhiên) | cao |",
          "| KS | Khoảng cách lớn nhất giữa phân phối điểm của hai nhóm | cao |",
          "| AP (trường `pr_auc` của dự án) | Precision trung bình theo các mức Recall | cao (mốc ngẫu nhiên = tỷ lệ vỡ nợ) |",
          "| Log Loss | Phạt xác suất sai, rất nặng khi tự tin mà sai | thấp |",
          "| Brier | Trung bình bình phương (PD − kết cục) | thấp |",
          "| ECE | Chênh lệch trung bình giữa PD và tỷ lệ thực tế theo 10 bin phân vị | thấp |", "",
          f"AUC, Gini, KS, AP đo khả năng **xếp hạng**; Log Loss, Brier, ECE phụ thuộc cả **giá trị xác suất**. {NOTE_STOP}", "",
          tag("TRAIN_STOP và VALIDATION", "raw và Platt (cột riêng)"), ""]
    L += md_table(["Mô hình", "Split", "Loại PD", "ROC-AUC", "Gini", "KS", "AP", "Log Loss", "Brier", "ECE", "PD TB", "Tỷ lệ vỡ nợ"],
                  [[r["model"], r["split"], r["score_type"], f(r["roc_auc"]), f(r["gini"]), f(r["ks"]), f(r["ap"]), f(r["log_loss"]),
                    f(r["brier"], 6), f(r["ece_10"], 6), pct(r["mean_pd"]), pct(r["default_rate"])] for r in p0r["metric_table"]])
    L += ["A là V5 gốc (trùng dòng V5 sau Platt); B, B_R, C là các biến thể của thí nghiệm khắc phục PIT (TASK 02C): B bỏ 4 biến có thông tin sau thời điểm quyết định, B_R thêm 1 biến tái tạo, C bỏ thêm 18 biến chưa xác định được.", ""]

    L += ["## 5. Reliability diagram", "",
          "Xếp hồ sơ theo PD, chia 10 bin có số hồ sơ bằng nhau (đúng cách tính ECE của dự án), so PD trung bình với tỷ lệ vỡ nợ thật trong mỗi bin. Khoảng Wilson 95% cho biết độ bất định lấy mẫu của tỷ lệ thật.", "",
          "![Reliability](figures/reliability_v5_validation.png)", "", tag("VALIDATION", "raw và Platt"), ""]
    L += md_table(["Loại PD", "Bin", "Số hồ sơ", "PD TB", "Tỷ lệ vỡ nợ", "Wilson 95%"],
                  [[r["score_type"], r["bin"], num(r["n"]), pct(r["mean_pd"]), pct(r["default_rate"]), f"[{pct(r['wilson_low'])}; {pct(r['wilson_high'])}]"]
                   for r in p0r["reliability"]])

    L += ["## 6. PD dự báo so với thực tế theo tháng", "", "Gap âm: mô hình dự báo thấp hơn thực tế. Tháng có dưới 10.000 hồ sơ được gắn cờ LOW_N.", "",
          tag("VALIDATION", "raw và Platt"), ""]
    L += md_table(["Tháng", "Loại PD", "Số hồ sơ", "Tỷ lệ vỡ nợ", "PD TB", "Gap tuyệt đối", "Gap tương đối", "Cờ"],
                  [[r["month"], r["score_type"], num(r["n"]), pct(r["default_rate"]), pct(r["mean_pd"]), pct(r["gap_abs"]), pct(r["gap_rel"], 1), r["flag"]]
                   for r in p0r["monthly"]])
    L += ["![Theo tháng](figures/monthly_pd_vs_default_rate.png)", "", "Báo cáo chỉ ghi nhận chênh lệch; nguyên nhân chưa được xác minh.", ""]

    L += ["## 7. Độ bất định lấy mẫu (bootstrap CI)", "",
          f"Lấy mẫu lại {num(ROWS['validation'])} hồ sơ có hoàn lại {num(boot['B'])} lần (seed {boot['seed']}), tính lại chỉ số mỗi lần, lấy phân vị 2,5% và 97,5%. Cùng bộ chỉ số lấy mẫu cho raw và Platt. Số lần thoái hóa: {boot['degenerate']}.", "",
          f"**Giới hạn:** {NOTE_IID}", "", tag("VALIDATION", "raw và Platt"), ""]
    L += md_table(["Loại PD", "Chỉ số", "Ước lượng", "CI 95% dưới", "CI 95% trên", "Cờ"],
                  [[r["score_type"], r["metric"], f(r["estimate"], 6), f(r["ci_low"], 6), f(r["ci_high"], 6), r["flag"]] for r in boot["ci"]])
    L += ["Ghi chú: không đủ bằng chứng trên dữ liệu hiện tại để kết luận chiều hay độ lớn của bias bootstrap đối với ECE; đọc CI của ECE một cách thận trọng.", ""]

    L += ["## 8. Phân rã Murphy của Brier", "",
          "Brier = REL − RES + UNC + phần dư.", "",
          "- **REL** (reliability): PD của bin lệch tỷ lệ thật bao nhiêu — càng thấp càng tốt.",
          "- **RES** (resolution): mô hình tách được các nhóm có rủi ro khác nhau bao nhiêu — càng cao càng tốt.",
          "- **UNC** (uncertainty): độ khó của bài toán, chỉ phụ thuộc tỷ lệ vỡ nợ.",
          "- **Phần dư**: do PD vẫn thay đổi bên trong mỗi bin (within-bin variance và covariance; Stephenson và cộng sự, 2008). Các thành phần này không phải tỷ lệ phần trăm của các nguồn sai số.", "",
          tag("TRAIN_STOP và VALIDATION", "raw và Platt (cột riêng)"), ""]
    L += md_table(["Mô hình", "Split", "Loại PD", "Brier", "REL", "RES", "UNC", "Phần dư"],
                  [[r["model"], r["split"], r["score_type"], f(r["brier"], 6), f(r["reliability"], 6), f(r["resolution"], 6), f(r["uncertainty"], 6),
                    f(r["residual"], 6)] for r in p1r["murphy"]])

    L += ["## 9. Hiệu chỉnh Platt: gradient và độ bất định của hai tham số", "",
          f"PD sau Platt = σ(A·logit(s) + B), với A = {f(a, 6)}, B = {f(b, 6)} (lưu sẵn, không fit lại). Platt điều chỉnh **cả slope (A) và intercept (B)**; thay đổi logit là (A − 1)·logit(s) + B, nên A gần 1 chưa đủ để nói tác động chủ yếu qua intercept.", "",
          "### 9.1. Chẩn đoán gradient (không phải tiêu chí đạt/không đạt)", "",
          "Nếu (A, B) làm log-likelihood đạt cực đại thì gradient bằng 0. Đo gradient trung bình tại tham số đã lưu:", "",
          tag("TRAIN_STOP", "raw s → Platt"), ""]
    L += md_table(["Đại lượng", "Giá trị"], [
        ["∇_A / n", f"{grad['grad_over_n'][0]:.6e}"], ["∇_B / n", f"{grad['grad_over_n'][1]:.6e}"], ["‖∇‖₂ / n", f"{grad['grad_l2_over_n']:.6e}"],
        ["Ngưỡng tham chiếu", "1e-06"], ["Đạt ngưỡng", "có" if grad["stationarity_reference_met"] else "không"],
        ["Trạng thái chẩn đoán", f"`{grad['diagnostic_status']}`"]])
    L += ["Báo cáo không khẳng định tham số đã lưu là nghiệm cực đại hợp lý, và không nêu nguyên nhân của gradient khi chưa có bằng chứng.", "",
          "### 9.2. Fisher information và sai số chuẩn theo độ cong", "",
          "Độ cong của log-likelihood quanh một điểm cho biết dữ liệu ràng buộc tham số chặt đến đâu: cong nhiều thì sai số chuẩn xấp xỉ nhỏ.", "",
          f"**{NOTE_SE}** Phép tính giả định các hồ sơ TRAIN_STOP độc lập.", "", tag("TRAIN_STOP", "raw s → Platt"), ""]
    L += md_table(["SE_curv(A)", "SE_curv(B)", "corr(A, B)", "Số điều kiện", "Sai số nghịch đảo"],
                  [[f(fis["se_A"], 6), f(fis["se_B"], 6), f(fis["corr"]), f(fis["condition_number"], 1), f"{fis['inversion_residual_max']:.1e}"]])
    L += ["Dải PD xấp xỉ (delta method):", "", tag("TRAIN_STOP", "raw s → Platt"), ""]
    L += md_table(["Raw s", "PD sau Platt", "Dải xấp xỉ ±1,96·SE"],
                  [[pct(x["s"], 0), pct(x["pd"], 3), f"[{pct(x['low'], 3)}; {pct(x['high'], 3)}]"] for x in fis["pd_bands"]])
    L += ["Dải này chỉ phản ánh bất định của hai tham số Platt; nó không bao gồm bất định của mô hình V5 hay của dữ liệu thay đổi theo thời gian.", ""]

    L += ["## 10. Phân phối điểm có thay đổi không (Score PSI)", "",
          "PSI = Σ (q − p)·ln(q/p), với p, q là tỷ trọng hồ sơ trong từng bin của TRAIN_STOP và VALIDATION; bin là decile của raw s trên TRAIN_STOP. Quy ước: < 0,10 ổn định; 0,10–0,25 dịch chuyển vừa; ≥ 0,25 dịch chuyển lớn.", "",
          tag("TRAIN_STOP → VALIDATION", "raw"), "", f"**Score PSI = {f(psi['psi'], 6)}** ({psi['status']}).", ""]
    L += md_table(["Bin", "TRAIN_STOP", "VALIDATION", "Đóng góp PSI"],
                  [[x["bin"], num(x["train_stop_count"]), num(x["validation_count"]), f(x["psi_contribution"], 6)] for x in psi["bins"]])
    L += ["PSI chỉ nói phân phối điểm có đổi hay không; không nói về tỷ lệ vỡ nợ hay độ đúng của mô hình.", "",
          "## 11. Giới hạn", "",
          f"- Kết quả {LABEL}; không phải đánh giá độc lập mới và không dùng để chọn mô hình.",
          "- V5 và A có 4 biến mang thông tin sau thời điểm quyết định (R-P0-02); 18 biến khác chưa xác định được; không có availability timestamp.",
          f"- {NOTE_IID}", f"- {NOTE_SE}",
          "- Không suy ra sai số tham số của V5 từ độ nhạy seed của các mô hình khác. Sai số do tham số và hyperparameter của V5 chưa được đo.",
          "- Calibration slope/intercept tạm hoãn.", ""]
    return "\n".join(L)


def check_report(text: str) -> dict[str, bool]:
    low = text.lower()
    return {"labels": LABEL in text, "threshold_note": NOTE_THRESHOLD in text, "oracle_note": NOTE_ORACLE in text, "train_stop_note": NOTE_STOP in text,
            "iid_note": NOTE_IID in text, "se_note": NOTE_SE in text, "stationarity_reported": "STATIONARITY_REFERENCE_" in text and "1e-06" in text,
            "no_forbidden_words": not any(w in low for w in FORBIDDEN_WORDS)}


def finite_tree(obj: Any) -> bool:
    if isinstance(obj, dict):
        return all(finite_tree(v) for v in obj.values())
    if isinstance(obj, list):
        return all(finite_tree(v) for v in obj)
    return not isinstance(obj, float) or np.isfinite(obj)


def ac4_5_6(res: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    p0r, p1r = res["p0"], res["p1"]
    tiers, rate = p0r["tiers"], VAL_DEFAULTS / ROWS["validation"]
    weighted = sum(t["n"] * t["default_rate"] for t in tiers if t["n"]) / ROWS["validation"]
    in01 = all(0 <= r[k] <= 1 for r in p0r["metric_table"] for k in ("roc_auc", "ap", "ece_10"))
    ac4 = (all(c["n"] == ROWS["validation"] and c["TP"] + c["FN"] == VAL_DEFAULTS for c in p0r["confusion"])
           and sum(t["n"] for t in tiers) == ROWS["validation"] and sum(t["defaults"] for t in tiers) == VAL_DEFAULTS
           and abs(weighted - rate) <= 1e-12 and in01 and finite_tree(res["p0"]) and finite_tree(res["p1"]))
    mur = p1r["murphy"]
    ece_ok = all(abs(round(F.ece_from_bins(data["y"][sp], data["scores"]["A"][k][sp]), 6) - compute_ece(data["y"][sp], data["scores"]["A"][k][sp])) <= 1e-12
                 for sp in SPLITS for k in ("raw", "calibrated"))
    unc_ok = all(abs(r["uncertainty"] - data["y"][r["split"]].mean() * (1 - data["y"][r["split"]].mean())) <= 1e-12 for r in mur)
    ac5 = all(r["reliability"] >= 0 and r["resolution"] >= 0 and np.isfinite(r["residual"]) for r in mur) and unc_ok and ece_ok
    boot = p1r["bootstrap"]
    low_n = {m for m, n in boot["month_rows"].items() if n < 10_000}
    ac6 = (boot["B"] == BOOTSTRAP_B and boot["seed"] == BOOTSTRAP_SEED and boot["degenerate"] == 0
           and all({"estimate", "ci_low", "ci_high"} <= set(r) for r in boot["ci"])
           and all((r["flag"] == "LOW_N") == (r["metric"].removeprefix("calibration_gap_") in low_n) for r in boot["ci"]))
    return {"AC-4": {"pass": bool(ac4)}, "AC-5": {"pass": bool(ac5)}, "AC-6": {"pass": bool(ac6)}}


def main() -> int:
    t0 = time.monotonic()
    try:
        preflight()
    except Blocked as exc:
        print(f"BLOCKED: {exc}")
        return 2
    print("[AC-0] plan SHA, 14 input SHA-256, output guard: PASS", flush=True)
    before = worktree_status()
    out = REPO_ROOT / OUT
    res: dict[str, Any] = {"spec_id": SPEC_ID, "plan_sha256_canonical": APPROVED_PLAN_SHA256, "label": LABEL, "promotion": "NONE",
                           "inputs": {rel: sha for rel, sha in INPUTS.values()}, "checks": {"AC-0": {"pass": True}}}
    with PeakUss() as ram:
        def ram_guard(stage: str) -> None:
            if ram.gb >= USS_CAP_GB:
                raise Blocked(f"peak USS {ram.gb:.3f} GB >= {USS_CAP_GB} GB after {stage}")
        try:
            data = load()
            step3 = ac3(data)
            res["checks"].update(step3["checks"])
            res["p1_pre"] = {"platt_gradient": step3["gradient"], "platt_fisher": step3["fisher"]}
            failed = [k for k, v in step3["checks"].items() if not v["pass"]]
            if failed:
                raise Blocked(f"reproduction gate failed before P0/P1: {failed}")
            ram_guard("AC-3")
            print(f"[AC-3] a-f PASS; gradient: {step3['gradient']['diagnostic_status']} ({time.monotonic() - t0:.0f} s)", flush=True)
            res["conventions"] = {"clip": [1e-6, 1 - 1e-6], "logit_clip": 1e-7, "ece_bins": "10 equal-count (quantile) bins",
                                  "policy_thresholds": list(F.POLICY_THRESHOLDS), "wilson_z": F.Z_WILSON, "delta_z": F.Z_DELTA,
                                  "bootstrap": {"B": BOOTSTRAP_B, "seed": BOOTSTRAP_SEED, "unit": "case_id i.i.d.", "ci": "percentile 2.5/97.5 linear"},
                                  "psi": "deciles of TRAIN_STOP raw scores, open ends, epsilon 1e-4", "platt": data["platt"],
                                  "v5_best_iteration": data["training_config"]["best_iteration"], "v5_lightgbm": data["training_config"]["lightgbm"]}
            res["p0"] = p0(data)
            ram_guard("P0")
            print(f"[P0] done ({time.monotonic() - t0:.0f} s)", flush=True)
            res["p1"] = {**res.pop("p1_pre"), **p1(data)}
            res["p1"]["platt_fisher"]["interpretation"] = NOTE_SE
            ram_guard("P1")
            print(f"[P1] done ({time.monotonic() - t0:.0f} s, USS {ram.gb:.2f} GB)", flush=True)
            res["checks"].update(ac4_5_6(res, data))
            failed = [k for k, v in res["checks"].items() if not v["pass"]]
            if failed:
                raise Blocked(f"acceptance gate failed: {failed}")
            tables(res, out / "tables")
            figures(res, out / "figures")
            text = report(res)
            res["checks"]["AC-7"] = {"pass": all(check_report(text).values()), **check_report(text)}
            (out / "report.md").write_text(text, encoding="utf-8")
            ram_guard("outputs")
        except Exception as exc:  # any failure is a stop: keep every file, record the evidence, never retry
            res["blocked"] = str(exc) if isinstance(exc, Blocked) else f"unexpected error: {exc!r}"
            if not isinstance(exc, Blocked):
                res["traceback"] = traceback.format_exc()
    bad_after = input_mismatches()
    new_entries = sorted(worktree_status() - before)
    gone = sorted(before - worktree_status())
    outside = [e for e in new_entries if not (e[3:].startswith(OUT + "/") or e[3:] == CANDIDATE)] + gone
    pkl = sum(1 for _ in out.rglob("*.pkl")) if out.exists() else 0
    res["meta"] = {"runtime_s": round(time.monotonic() - t0, 1), "peak_uss_gb": round(ram.gb, 3), "pkl_files": pkl,
                   "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    res["checks"]["AC-8"] = {"pass": bool(ram.gb < USS_CAP_GB and not bad_after and not outside and pkl == 0),
                             "input_mismatches_after": bad_after, "changes_outside_output": outside}
    if "blocked" in res or not res["checks"]["AC-8"]["pass"] or not res["checks"].get("AC-7", {}).get("pass", False):
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_blocked.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"BLOCKED: {res.get('blocked', 'AC-7/AC-8 failed')}")
        return 1
    jdump(out / "results.json", res)
    files = CODE_FILES + sorted(p.relative_to(REPO_ROOT).as_posix() for p in out.rglob("*") if p.is_file())
    jdump(REPO_ROOT / CANDIDATE, {
        "candidate_id": f"CR_TASK03B_DIAGNOSTICS_{datetime.now(timezone.utc):%Y%m%d}", "task": "TASK-03B", "spec_id": SPEC_ID,
        "plan_sha256_canonical": APPROVED_PLAN_SHA256, "label": LABEL, "promotion": "NONE",
        "file_inventory": {rel: {"sha256": sha256(REPO_ROOT / rel), "size_bytes": (REPO_ROOT / rel).stat().st_size} for rel in files},
        "checks": {k: v["pass"] for k, v in res["checks"].items()}, "meta": res["meta"]})
    print(json.dumps({"checks": {k: v["pass"] for k, v in res["checks"].items()}, "meta": res["meta"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
