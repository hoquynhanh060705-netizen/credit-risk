"""DEC-EXP-021: decision-threshold analysis of D126 on STORED predictions (A: current policy, B: capacity-constrained thresholds, C: threshold-pair sensitivity).

Reuses the TASK 04 runner (`ws34`, `Tables`, grid, capacities) and `decision_analysis.py` by import only. Zero model fit, zero calibrator fit, no TEST.
POST-LOCKBOX EXPLORATORY; every threshold is conditional on assumed costs and is not a policy threshold. `--scratch` writes to a temporary directory.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "2"  # must precede the numpy import

import argparse  # noqa: E402
import ast  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

import run_task04_decision_analysis as T4  # noqa: E402
from credit_risk.evaluation import decision_analysis as DA  # noqa: E402
from credit_risk.evaluation import fundamentals_diagnostics as F  # noqa: E402
from credit_risk.models.v5_pit_remediation import file_sha256, plan_sha256  # noqa: E402
from run_task03b_diagnostics import md_table  # noqa: E402
from run_task03b_ext_multimodel import _py, jdump, worktree_status  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402

Blocked = T4.Blocked
DEC = "DEC-EXP-021"
LABEL = "POST-LOCKBOX EXPLORATORY"
OUT = "reports/experiments/d126_threshold_analysis"
PLAN = "docs/plans/plan_d126_threshold_analysis.md"
PLAN_SHA256 = "d1f786e86e755a352e43c547963310afdd4e5e2e545019e65e12657b4c6c90d7"
D126_REL = "models/challenger_v5/gold_pit1/D126"
STAB = "reports/experiments/d126_decision_stability"
PINS = {  # not in the TASK 04 pin list: pinned here at DEC-EXP-021 time
    "D126t": (f"{D126_REL}/predictions_train_stop.parquet", "463b7d07e54a126cc35d1fb7a2898dd5b2c8bf21be726282b36f7c6c24d50e95"),
    "D126v": (f"{D126_REL}/predictions_validation.parquet", "5d3e5095fd07ca423f2a60048dc870e261a6b7620eb99d802c96ed07b216adc8"),
    "SEEDS": (f"{STAB}/case_level_validation.parquet", "5fe143bef75774498c5262aa5bf8e6161a1f1ccf0df451083aa70049bfa1d03f"),
    "V5POL": ("reports/experiments/task04_decision_analysis/tables/ws1_policy_baseline.csv", None),  # compared with itself before/after
}
TASK04_INPUTS = ("L1", "L2", "C1t", "C1v", "P1", "X1")
PROTECTED = ("reports/experiments/task04_decision_analysis", STAB, "models/challenger_v5/gold_pit1", "models/challenger_v5/gold_pit1_stability",
             "DATA_LOCK.json", "docs/handoffs/cr_task04_decision_candidate.json", "src/credit_risk/evaluation/decision_analysis.py",
             "scripts/experiments/run_task04_decision_analysis.py", "scripts/experiments/run_d126_decision_stability.py", "DECISIONS.md")
SEEDS = (42, 43, 44, 45, 46)
TIERS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
ACTION_NAME = {DA.APPROVE: "approve", DA.REVIEW: "review", DA.DECLINE: "decline"}
GRID_TA, GRID_TD = (0.02, 0.025, 0.03, 0.035, 0.04, 0.05), (0.10, 0.12, 0.15, 0.20)
N_VAL, N_STOP = T4.ROWS["validation"], T4.ROWS["train_stop"]
ANCHOR = {"actions": [137_961, 81_249, 7_584], "tiers": [137_961, 63_393, 17_856, 7_584], "flips": [26_894, 22_059, 4_835], "bands": [54, 103, 162, 34]}
S_BASE = T4.scen(T4.BASE)
SCOPE = "D126 LightGBM 126 | VALIDATION n=226794 | PD-only simulated policy | POST-LOCKBOX EXPLORATORY | test_rows=0 | promotion=NONE | policy_change=NONE"
SCOPE_SHORT = "D126|VALIDATION|PD-only|POST-LOCKBOX EXPLORATORY"
T4.ID_COLUMNS.update({"level", "group", "pair_id", "pair_kind", "scope"})  # id columns of this task's tables (module-level set of the TASK 04 runner)

LIMITS_TEXT = "\n".join([
    "1. Mọi ngưỡng là đại lượng có điều kiện trên giả định chi phí (m, LGD, ρ, φ, κ, K) chưa được xác nhận trong thực tế; không phải ngưỡng chính sách và không được đưa vào API, UI hay policy. DEC-FINAL-TEST-001 và DEC-EXP-015 giữ nguyên hiệu lực.",
    "2. Tỷ lệ vỡ nợ trong nhóm đề xuất duyệt là tỷ lệ quan sát trên hồ sơ lịch sử đã được giải ngân; không phải tỷ lệ vỡ nợ của danh mục giải ngân theo chính sách mới và không có hồ sơ bị từ chối.",
    "3. VALIDATION đã được xem nhiều lần và TEST đóng; chính sách `hindsight` dùng nhãn VALIDATION nên là cận trong mẫu khảo sát, `ts_selected` chọn trên TRAIN_STOP nơi Platt đã được fit; không có kiểm chứng độc lập cho ngưỡng.",
    "4. Chính sách mô phỏng chỉ dựa trên PD: không gồm hard-block, DSR, 4-mắt, override; không có định nghĩa target và kỳ hạn quan sát; `requested_credit_amount` là số tiền đề nghị, không phải EAD.",
    "5. Seed 43–46 không có điểm TRAIN_STOP nên phân tích năng lực (B) chỉ chạy trên seed 42; độ nhạy theo seed (C) chỉ đo biến động khi đổi random seed (mô hình cùng Platt của seed đó), n = 5, không có CI, và không phải tỷ lệ quyết định sai.",
    "6. D126 không chứng nhận PIT tuyệt đối (còn I1–I7); `analytic`, `hindsight` và `ts_selected` ở kịch bản có năng lực ràng buộc chỉ biểu diễn được bằng cặp ngưỡng khi kiểm tra tái lập hành động đạt; K_cur = 81.511/226.794 là năng lực lịch sử của V5-134, không phải năng lực thực.",
    "7. λ (`shadow_price`) không phải giá trị biên của năng lực thẩm định; kết quả kịch bản (tiện ích, regret, quá tải) chỉ phụ thuộc giả định và chưa được kiểm chứng độc lập ngoài tái lập TASK 04.",
])
COLUMN_CLASSES = {
    "toán học (hàm của tham số, không phụ thuộc mô hình)": "t_star, t_ar, t_rd, empty_band, t003_in_band, t015_in_band",
    "thực nghiệm (đếm trên nhãn và PD đã lưu, có điều kiện theo ngưỡng)": "n_approve, n_review, n_decline, bad_rate_approved, tỷ lệ đổi hành động, tỷ lệ theo nhóm",
    "phụ thuộc giả định chi phí": "tau_a/tau_d của analytic, utility, regret, overload, shadow_price, năng lực K",
}


# ================================================================ loading and joins (by case_id, never by position)
def aligned(df: pd.DataFrame, ids: np.ndarray, col: str, what: str, unit: bool = True) -> np.ndarray:
    index = pd.Index(df["case_id"].to_numpy(np.int64))
    if len(df) != len(ids) or not index.is_unique:
        raise Blocked(f"join {what}: {len(df)} rows vs {len(ids)}, unique={index.is_unique}")
    pos = index.get_indexer(ids)
    if (pos < 0).any():
        raise Blocked(f"join {what}: {int((pos < 0).sum())} case_id missing")
    v = df[col].to_numpy(np.float64)[pos]
    if unit and not (np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1):
        raise Blocked(f"join {what}.{col}: not a probability in [0, 1]")
    return v


def load_labels() -> dict[str, Any]:
    lab: dict[str, Any] = {}
    for sp, key, lo, hi in (("train_stop", "L1", "2019-11-01", "2019-12-31"), ("validation", "L2", "2020-01-01", "2020-04-09")):
        df = T4.read_pq(key, ["case_id", "target", "date_decision"])
        dd = pd.to_datetime(df["date_decision"])
        if len(df) != T4.ROWS[sp] or not df["case_id"].is_unique or dd.min() != pd.Timestamp(lo) or dd.max() != pd.Timestamp(hi):
            raise Blocked(f"labels {key}: rows / uniqueness / date range {dd.min().date()}..{dd.max().date()} differ from {lo}..{hi}")
        lab[sp] = {"ids": df["case_id"].to_numpy(np.int64), "y": df["target"].to_numpy(np.int64), "month": dd.dt.strftime("%Y-%m").to_numpy()}
    if int(lab["validation"]["y"].sum()) != T4.VAL_DEFAULTS:
        raise Blocked("VALIDATION default count differs from 9,913")
    return lab


def make_d(lab: dict[str, Any], p_train: np.ndarray, p_val: np.ndarray, amount: np.ndarray) -> dict[str, Any]:
    """Adapter for `ws34`: it reads the scores under the key 'v5_platt'. Internal detail only; every artifact of this task states its model."""
    return {"ids": {sp: lab[sp]["ids"] for sp in T4.SPLITS}, "y": {sp: lab[sp]["y"] for sp in T4.SPLITS}, "month": {sp: lab[sp]["month"] for sp in T4.SPLITS},
            "scores": {"v5_platt": {"train_stop": p_train, "validation": p_val}}, "amount": amount}


def load_inputs(lab: dict[str, Any]) -> dict[str, Any]:
    ids_v, ids_t, y_v = lab["validation"]["ids"], lab["train_stop"]["ids"], lab["validation"]["y"]
    amount = aligned(T4.read_pq("X1", ["case_id", "requested_credit_amount"]), ids_v, "requested_credit_amount", "X1", unit=False)
    if not (np.isfinite(amount).all() and (amount > 0).all()):
        raise Blocked("X1 requested_credit_amount has null / non-finite / non-positive values")
    p1 = json.loads(T4.read_text("P1"))["calibrators"]["platt"]
    platt = T4._platt(p1["A"], p1["B"])  # stored parameters, nothing is fitted
    v5 = make_d(lab, platt.predict_proba(aligned(T4.read_pq("C1t", ["case_id", "y_score"]), ids_t, "y_score", "C1t")),
                platt.predict_proba(aligned(T4.read_pq("C1v", ["case_id", "y_score"]), ids_v, "y_score", "C1v")), amount)
    dt = pd.read_parquet(REPO_ROOT / DA.guard_path(PINS["D126t"][0]), columns=["case_id", "calibrated_pd"])
    dv = pd.read_parquet(REPO_ROOT / DA.guard_path(PINS["D126v"][0]), columns=["case_id", "calibrated_pd"])
    d126 = make_d(lab, aligned(dt, ids_t, "calibrated_pd", "D126 train_stop"), aligned(dv, ids_v, "calibrated_pd", "D126 validation"), amount)
    cols = ["case_id", "target", "tier_s42", "action_s42"] + [f"pd_s{s}" for s in SEEDS]
    case5 = pd.read_parquet(REPO_ROOT / DA.guard_path(PINS["SEEDS"][0]), columns=cols)
    index = pd.Index(case5["case_id"].to_numpy(np.int64))
    if len(case5) != N_VAL or not index.is_unique or (index.get_indexer(ids_v) < 0).any():
        raise Blocked("DEC-EXP-020 case-level parquet does not cover VALIDATION case_id exactly")
    pos = index.get_indexer(ids_v)
    if not np.array_equal(case5["target"].to_numpy()[pos], y_v):
        raise Blocked("target of the DEC-EXP-020 parquet differs from L2 after joining by case_id")
    P = np.vstack([aligned(case5, ids_v, f"pd_s{s}", f"pd_s{s}") for s in SEEDS])
    if not np.array_equal(P[0], d126["scores"]["v5_platt"]["validation"]):
        raise Blocked("pd_s42 of the DEC-EXP-020 parquet differs from the stored D126 calibrated_pd")
    stored = {"tier": case5["tier_s42"].to_numpy()[pos], "action": case5["action_s42"].to_numpy()[pos]}
    return {"v5": v5, "d126": d126, "P": P, "stored_s42": stored, "amount": amount}


# ================================================================ Experiment A
def group_row(level: str, group: str, month: str, mask: np.ndarray, y: np.ndarray, n_total: int) -> dict[str, Any]:
    n, k = int(mask.sum()), int(y[mask].sum())
    lo, hi = F.wilson_interval(k, n) if n else (None, None)
    return {"model_id": "D126", "scope": SCOPE_SHORT, "level": level, "group": group, "month": month, "n": n, "share": n / n_total, "defaults": k,
            "default_rate": k / n if n else None, "wilson_low": lo, "wilson_high": hi, "reason_code": None if n else "EMPTY_GROUP_RATE_NA"}


def experiment_a(y: np.ndarray, month: np.ndarray, p: np.ndarray, t: Any) -> dict[str, Any]:
    tier = np.digitize(p, [0.03, 0.08, 0.15])  # half-open: tier boundary value belongs to the higher tier
    act = DA.apply_thresholds(p, *T4.CURRENT)
    v5 = pd.read_csv(REPO_ROOT / PINS["V5POL"][0])
    v5 = v5[v5["month"] == "ALL"].set_index("action")
    rows, by_month = [], []
    for level, codes, names in (("tier", tier, TIERS), ("action", act, [ACTION_NAME[a] for a in sorted(ACTION_NAME)])):
        for code, name in enumerate(names):
            r = group_row(level, name, "ALL", codes == code, y, len(y))
            if level == "action":
                r.update(v5_134_n=int(v5.loc[name, "n"]), v5_134_default_rate=float(v5.loc[name, "default_rate"]), delta_n_vs_v5_134=r["n"] - int(v5.loc[name, "n"]),
                         delta_default_rate_pp_vs_v5_134=100 * (r["default_rate"] - float(v5.loc[name, "default_rate"])))
            if level == "tier":
                r["reason_code"] = r["reason_code"] or "NO_V5_134_TIER_COUNTERPART"
            rows.append(r)
            for m in sorted(set(month)):
                mm = month == m
                by_month.append({**group_row(level, name, m, (codes == code) & mm, y, int(mm.sum())), "low_n": int(mm.sum()) < T4.LOW_N})
    n_review = int((act == DA.REVIEW).sum())
    cap_rows = [{"model_id": "D126", "scope": SCOPE_SHORT, "K": k, "capacity": T4.capacity(k, len(y)), "n_review_current_policy": n_review,
                 "overload": max(0, n_review - T4.capacity(k, len(y))), "headroom": max(0, T4.capacity(k, len(y)) - n_review),
                 "review_over_capacity": n_review / T4.capacity(k, len(y))} for k in T4.CAPACITIES]
    t.add("A_current_policy", rows, "validation", e="n share defaults default_rate wilson_low wilson_high v5_134_n v5_134_default_rate delta_n_vs_v5_134 delta_default_rate_pp_vs_v5_134")
    t.add("A_by_month", by_month, "validation", e="n share defaults default_rate wilson_low wilson_high low_n")
    t.add("A_capacity", cap_rows, "validation", a="capacity n_review_current_policy overload headroom review_over_capacity")
    return {"actions": [int((act == a).sum()) for a in (0, 1, 2)], "tiers": np.bincount(tier, minlength=4).tolist(), "defaults": int(y.sum()), "n_review": n_review,
            "rows": rows, "capacity": cap_rows, "act": act, "tier": tier}


# ================================================================ Experiment C
def pair_row(P: np.ndarray, y: np.ndarray, ta: float, td: float, kind: str, pair_id: str, k: str) -> dict[str, Any]:
    """Action sensitivity of one threshold pair over the seeds in P (seeds x cases); seed index 0 is the stored D126 (seed 42)."""
    n = P.shape[1]
    acts = np.stack([DA.apply_thresholds(P[i], ta, td) for i in range(len(P))])
    flip = (acts != acts[0]).any(axis=0)
    lo, hi = P.min(axis=0), P.max(axis=0)
    ca, cd = (lo < ta) & (ta <= hi), (lo < td) & (td <= hi)
    if not np.array_equal(flip, ca | cd):
        raise Blocked(f"pair {pair_id}: action flip != crossing of a threshold")
    rate = {a: (acts == a).sum(axis=1) / n for a in (DA.APPROVE, DA.REVIEW, DA.DECLINE)}
    bad = [float(y[acts[i] == DA.APPROVE].mean()) if (acts[i] == DA.APPROVE).any() else None for i in range(len(P))]
    seen = [b for b in bad if b is not None]
    row: dict[str, Any] = {"model_id": "D126", "scope": SCOPE_SHORT, "pair_id": pair_id, "pair_kind": kind, "K": k, "tau_a": T4.fin(ta), "tau_d": T4.fin(td),
                           "n_flip": int(flip.sum()), "flip_rate": float(flip.mean()), "n_flip_only_tau_a": int((ca & ~cd).sum()), "n_flip_only_tau_d": int((cd & ~ca).sum()),
                           "n_flip_both": int((ca & cd).sum())}
    for a, name in ACTION_NAME.items():
        row.update({f"{name}_rate_s42": float(rate[a][0]), f"{name}_rate_min": float(rate[a].min()), f"{name}_rate_max": float(rate[a].max())})
    row["review_rate_sd"] = float(np.std(rate[DA.REVIEW], ddof=1))
    n_review = int((acts[0] == DA.REVIEW).sum())
    row.update(n_approve_s42=int((acts[0] == DA.APPROVE).sum()), n_review_s42=n_review, bad_rate_approved_s42=bad[0],
               bad_rate_approved_min=min(seen) if seen else None, bad_rate_approved_max=max(seen) if seen else None,
               utility_base_per_case_s42=DA.realized_utility(acts[0], y, S_BASE) / n,
               **{f"overload_K_{key}": max(0, n_review - T4.capacity(key, n)) for key in T4.CAPACITIES})
    row["reason_code"] = T4.reasons("TAU_INF" if not math.isfinite(td) or not math.isfinite(ta) else None,
                                    "EMPTY_APPROVE_GROUP_RATE_NA" if any(b is None for b in bad) else None)
    return row


def named_pairs(d: dict[str, Any], base_rows: list[dict[str, Any]], p42: np.ndarray, y: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pairs of the base scenario; kept only if the pair reproduces the policy's counts, approved default rate and realised utility on seed 42."""
    g_ts = DA.make_groups(d["scores"]["v5_platt"]["train_stop"], d["y"]["train_stop"])
    pairs, checks = [], []
    for r in (r for r in base_rows if r["variant"] == "N"):
        name, k = r["policy"], r["K"]
        if name == "current" and k != "K_cur":
            continue  # the current policy does not depend on K
        if name == "current":  # the table holds the validation score boundary; the policy itself is the exact pair
            ta, td = T4.CURRENT
        elif name == "ts_selected":  # exact TRAIN_STOP threshold (the table reports the matching VALIDATION score boundary)
            ht = DA.hindsight_policy(g_ts, S_BASE, T4.capacity(k, g_ts.total))
            ta, td = ht["tau_a"], ht["tau_d"]
        else:
            ta, td = (math.inf if r[c] is None else r[c] for c in ("tau_a", "tau_d"))
        acts = DA.apply_thresholds(p42, ta, td)
        ap = acts == DA.APPROVE
        got = (int(ap.sum()), int((acts == DA.REVIEW).sum()), int((acts == DA.DECLINE).sum()))
        ok = (got == (r["n_approve"], r["n_review"], r["n_decline"]) and abs(DA.realized_utility(acts, y, S_BASE) - r["utility"]) < 1e-9
              and ((float(y[ap].mean()) if ap.any() else None) == r["bad_rate_approved"]))
        pid = "current" if name == "current" else f"{name}_{k}" if k == "K_cur" else f"{name}_K{k}"
        checks.append({"pair_id": pid, "reproduces_policy": bool(ok), "counts_pair": list(got), "counts_policy": [r["n_approve"], r["n_review"], r["n_decline"]]})
        if ok:
            pairs.append({"pair_id": pid, "kind": name, "K": "NA" if name == "current" else k, "tau_a": ta, "tau_d": td})
    return pairs, checks


def experiment_c(P: np.ndarray, y: np.ndarray, named: list[dict[str, Any]], t: Any) -> dict[str, Any]:
    rows = [pair_row(P, y, ta, td, "grid", f"grid_{ta:g}_{td:g}", "NA") for ta in GRID_TA for td in GRID_TD]
    rows += [pair_row(P, y, n["tau_a"], n["tau_d"], n["kind"], n["pair_id"], n["K"]) for n in named]
    grid = [r for r in rows if r["pair_kind"] == "grid"]
    cls = {"e": "tau_a tau_d n_flip flip_rate n_flip_only_tau_a n_flip_only_tau_d n_flip_both approve_rate_s42 approve_rate_min approve_rate_max review_rate_s42 "
                "review_rate_min review_rate_max decline_rate_s42 decline_rate_min decline_rate_max review_rate_sd n_approve_s42 n_review_s42 "
                "bad_rate_approved_s42 bad_rate_approved_min bad_rate_approved_max",
           "a": "utility_base_per_case_s42 " + " ".join(f"overload_K_{k}" for k in T4.CAPACITIES)}
    t.add("C_threshold_pairs", rows, "validation", **cls)
    rho = lambda a, b: float(spearmanr([r[a] for r in grid], [r[b] for r in grid]).statistic)  # noqa: E731
    return {"rows": rows, "spearman_grid": {"review_vs_flip": rho("review_rate_s42", "flip_rate"), "review_vs_bad_rate_approved": rho("review_rate_s42", "bad_rate_approved_s42"),
                                            "flip_vs_bad_rate_approved": rho("flip_rate", "bad_rate_approved_s42")}}


# ================================================================ acceptance helpers
def compare_to_task04(tables: Any, names: tuple[str, ...]) -> dict[str, Any]:
    """AC-2: the V5 recomputation (in memory, written to a temporary directory) against the TASK 04 CSVs, never against the repository output."""
    res: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="t04_repro_") as tmp:
        tables.write(Path(tmp))
        for name in names:
            old = REPO_ROOT / "reports/experiments/task04_decision_analysis/tables" / f"{name}.csv"
            new = Path(tmp) / f"{name}.csv"
            same = old.read_bytes() == new.read_bytes()
            diff = None
            if not same:  # float round-off only: every non-float column must still be equal
                a, b = pd.read_csv(old), pd.read_csv(new)
                diff = 0.0 if a.shape == b.shape and list(a.columns) == list(b.columns) else math.inf
                for c in a.columns if diff == 0.0 else []:
                    if a[c].dtype.kind == "f":
                        diff = max(diff, float(np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()), initial=0.0)))
                        diff = math.inf if (a[c].isna() != b[c].isna()).any() else diff
                    elif not a[c].astype(str).equals(b[c].astype(str)):
                        diff = math.inf
            res[name] = {"byte_identical": same, "max_abs_diff_float": diff, "pass": bool(same or (diff is not None and diff <= 1e-12))}
    return {"pass": all(v["pass"] for v in res.values()), "files": res}


def forbidden_calls() -> list[str]:
    """AC-5 static check: this runner never calls a fit-like method."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    return sorted({n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr in {"fit", "fit_transform", "train", "partial_fit"}})


def protected_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in PROTECTED:
        p = REPO_ROOT / rel
        for f in sorted(p.rglob("*") if p.is_dir() else [p]):
            if f.is_file():
                out[f.relative_to(REPO_ROOT).as_posix()] = file_sha256(f)
    return out


def pin_mismatches() -> list[str]:
    bad = [k for k in TASK04_INPUTS if not T4.path_of(k).is_file() or file_sha256(T4.path_of(k)) != T4.INPUTS[k][1]]
    return bad + [k for k, (rel, sha) in PINS.items() if sha and (not (REPO_ROOT / rel).is_file() or file_sha256(REPO_ROOT / rel) != sha)]


def preflight(scratch: bool) -> dict[str, Any]:
    if plan_sha256((REPO_ROOT / PLAN).read_bytes()) != PLAN_SHA256:
        raise Blocked("AC-0: plan canonical SHA-256 differs from the approved one")
    if f"## {DEC} " not in (REPO_ROOT / "DECISIONS.md").read_text(encoding="utf-8"):
        raise Blocked(f"AC-0: {DEC} is not recorded in DECISIONS.md")
    paths = [T4.INPUTS[k][0] for k in TASK04_INPUTS] + [v[0] for v in PINS.values()]
    if [p for p in paths if T4.D.is_restricted(p)]:
        raise Blocked("AC-0: an input path belongs to the restricted set R")
    bad = pin_mismatches()
    if bad:
        raise Blocked(f"AC-0: input SHA-256 mismatch: {bad}")
    man = json.loads((REPO_ROOT / STAB / "manifest.json").read_text(encoding="utf-8"))
    if man["lock_fits"]["D126"] != PINS["D126v"][1] or man["files"][PINS["SEEDS"][0]] != PINS["SEEDS"][1]:
        raise Blocked("AC-0: pins differ from the DEC-EXP-020 manifest (lock_fits.D126 / case_level_validation.parquet)")
    out = REPO_ROOT / OUT
    if not scratch and out.exists() and any(out.iterdir()):
        raise Blocked(f"AC-0: output guard: {OUT} already exists (a rerun needs Human permission)")
    return {"plan_sha_ok": True, "dec_recorded": True, "inputs_checked": len(paths), "pins_equal_dec_exp_020_manifest": True, "restricted_paths": []}


# ================================================================ report and figures
def figures(out: Path, c: dict[str, Any], base: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cap = (SCOPE_SHORT.replace("|", " · "), "Giả định chi phí chưa xác nhận · không phải ngưỡng chính sách")
    rows = c["rows"]
    grid = [r for r in rows if r["pair_kind"] == "grid"]
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    sc = ax.scatter([100 * r["review_rate_s42"] for r in grid], [100 * r["flip_rate"] for r in grid], c=[100 * r["bad_rate_approved_s42"] for r in grid], cmap="viridis", s=60, zorder=3)
    fig.colorbar(sc, ax=ax, label="Tỷ lệ vỡ nợ quan sát, nhóm đề xuất duyệt (%, seed 42)")
    marks = {"current": ("*", "#d62728"), "analytic": ("s", "#1f77b4"), "ts_selected": ("^", "#ff7f0e"), "hindsight": ("D", "#2ca02c")}
    for r in (r for r in rows if r["pair_kind"] in marks and (r["pair_kind"] in ("current", "analytic") or r["K"] in ("0.20", "K_cur"))):
        mk, col = marks[r["pair_kind"]]
        ax.scatter(100 * r["review_rate_s42"], 100 * r["flip_rate"], marker=mk, s=130 if mk == "*" else 70, color=col, edgecolor="black", zorder=4, label=f"{r['pair_id']}")
    for key, label in (("0.05", "K=5%"), ("0.10", "K=10%"), ("0.20", "K=20%"), ("K_cur", "K_cur")):
        x = 100 * T4.CAPACITIES[key]
        ax.axvline(float(x), ls=":", color="grey", zorder=1)
        ax.text(float(x), ax.get_ylim()[0], label, rotation=90, va="bottom", ha="right", fontsize=8, color="grey")
    ax.set_xlabel("Tỷ lệ hồ sơ cần thẩm định (%, seed 42)")
    ax.set_ylabel("Tỷ lệ hồ sơ đổi hành động qua 5 seed (%)")
    ax.set_title("D126: khối lượng thẩm định, độ ổn định hành động và tỷ lệ vỡ nợ nhóm duyệt theo cặp ngưỡng", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    fig.text(0.01, 0.01, " | ".join(cap), fontsize=7, color="dimgray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig1_review_volume_vs_action_flip.png", dpi=160)
    fig.savefig(out / "fig1_review_volume_vs_action_flip.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ks = list(T4.CAPACITIES)
    colours = {"analytic": "#1f77b4", "ts_selected": "#ff7f0e", "hindsight": "#2ca02c"}
    xmax = 0.25
    for i, k in enumerate(ks):
        for j, name in enumerate(colours):
            r = next(r for r in base if r["variant"] == "N" and r["policy"] == name and r["K"] == k)
            ta, td = (xmax if r["tau_a"] is None else r["tau_a"]), (xmax if r["tau_d"] is None else r["tau_d"])
            ax.barh(i + (j - 1) * 0.25, min(td, xmax) - ta, left=ta, height=0.22, color=colours[name], label=name if i == 0 else None)
    ax.axvspan(0.03, 0.15, color="#d62728", alpha=0.12, label="chính sách hiện tại [0,03; 0,15)")
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([f"K={k} ({T4.capacity(k, N_VAL):,} hồ sơ)" for k in ks])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("PD đã hiệu chuẩn: vùng thẩm định [τ_A, τ_D)")
    ax.set_title("D126 seed 42: vùng thẩm định theo năng lực K (giả định cơ sở m=0,05; LGD=0,45; ρ=0,5; φ=0,05; κ=0,002)", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    fig.text(0.01, 0.01, " | ".join(cap), fontsize=7, color="dimgray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig2_review_band_by_capacity.png", dpi=160)
    fig.savefig(out / "fig2_review_band_by_capacity.svg")
    plt.close(fig)


def findings(res: dict[str, Any]) -> list[str]:
    """Three findings, every number taken from the computed tables of this run."""
    A, C = res["A"], res["C"]
    base = {(r["policy"], r["K"]): r for r in res["B"]["base_rows"] if r["variant"] == "N"}
    cap = {r["K"]: r for r in A["capacity"]}
    rows = {r["pair_id"]: r for r in C["rows"]}
    reg = {(r["policy"], r["K_group"]): r for r in res["B"]["regret_summary"]}
    pol = {(r["level"], r["group"]): r for r in res["_A_rows"]}
    ks = ["1.0", "K_cur", "0.20", "0.10", "0.05"]
    an = {k: base[("analytic", k)] for k in ks}
    pc = T4.pct
    grid = [r for r in C["rows"] if r["pair_kind"] == "grid"]
    sp = C["spearman_grid"]
    ratio = {k: rows[f"analytic_K{k}"]["n_flip"] / rows[f"analytic_K{k}"]["n_review_s42"] for k in ("0.05", "0.10", "0.20")}
    a1 = (f"Chính sách hiện tại trên D126 (seed 42) đề xuất thẩm định **{A['n_review']:,}**/{N_VAL:,} hồ sơ ({pc(A['n_review'] / N_VAL)}), duyệt {A['actions'][0]:,} và từ chối {A['actions'][2]:,}; "
          f"tỷ lệ vỡ nợ quan sát theo nhóm duyệt / thẩm định / từ chối là {pc(pol[('action', 'approve')]['default_rate'])} / {pc(pol[('action', 'review')]['default_rate'])} / {pc(pol[('action', 'decline')]['default_rate'])} (E). "
          f"Khối lượng này vượt năng lực giả định K = 5%, 10%, 20% lần lượt {cap['0.05']['overload']:,}, {cap['0.10']['overload']:,}, {cap['0.20']['overload']:,} hồ sơ và chỉ còn dư {cap['K_cur']['headroom']:,} hồ sơ so với K_cur lịch sử ({T4.CUR_REVIEW:,}); "
          f"so với V5-134 khối lượng thẩm định chênh {A['n_review'] - T4.CUR_REVIEW:+,} hồ sơ và tỷ lệ vỡ nợ các nhóm chênh tối đa {max(abs(pol[('action', n)]['delta_default_rate_pp_vs_v5_134']) for n in ('approve', 'review', 'decline')):.2f} điểm %, nên cấu trúc vận hành của V5-134 vẫn mô tả đúng D126 (đối chiếu mô tả, khác bộ đặc trưng).")
    a2 = (f"Khi năng lực giảm từ K = 100% xuống 5% (kịch bản cơ sở, A), cặp giải tích dời τ_A từ {an['1.0']['tau_a']:.4f} lên {an['0.05']['tau_a']:.4f} và τ_D từ {an['1.0']['tau_d']:.4f} xuống {an['0.05']['tau_d']:.4f}; "
          f"tỷ lệ vỡ nợ quan sát nhóm duyệt tăng từ {pc(an['1.0']['bad_rate_approved'])} lên {pc(an['0.05']['bad_rate_approved'])} (E có điều kiện theo ngưỡng) và tiện ích kỳ vọng theo giả định giảm từ {an['1.0']['utility_per_case']:.5f} xuống {an['0.05']['utility_per_case']:.5f} mỗi hồ sơ (A). "
          f"Ở K_cur cặp giải tích ({an['K_cur']['tau_a']:.4f}; {an['K_cur']['tau_d']:.4f}) gần cặp hiện tại (0,03; 0,15), nhưng không có cơ sở tài liệu cho thấy ngưỡng hiện tại được thiết kế như vậy. "
          f"Chính sách hiện tại quá tải ở {reg[('current', 'ALL')]['n_overload']:,}/1.800 kịch bản (mọi kịch bản K ≤ 20%); ở các kịch bản khả thi regret tương đối trung vị là {pc(reg[('current', 'ALL')]['regret_relative_median'])} so với {pc(reg[('analytic', 'ALL')]['regret_relative_median'])} của chính sách giải tích "
          f"(chính sách này biết tham số từng kịch bản, và cận hindsight dùng nhãn VALIDATION, nên chênh lệch không chứng minh ưu thế ngoài thực tế).")
    a3 = (f"Trên 24 cặp lưới, khối lượng thẩm định ({pc(min(r['review_rate_s42'] for r in grid))}–{pc(max(r['review_rate_s42'] for r in grid))}) đánh đổi mạnh với tỷ lệ vỡ nợ nhóm duyệt "
          f"({pc(min(r['bad_rate_approved_s42'] for r in grid))}–{pc(max(r['bad_rate_approved_s42'] for r in grid))}; Spearman {sp['review_vs_bad_rate_approved']:+.2f}); trong lưới tỷ lệ vỡ nợ nhóm duyệt chỉ phụ thuộc τ_A. "
          f"Độ ổn định theo seed không đổi cùng nhịp với khối lượng: tỷ lệ đổi hành động chỉ dao động {pc(min(r['flip_rate'] for r in grid))}–{pc(max(r['flip_rate'] for r in grid))} (Spearman với khối lượng thẩm định {sp['review_vs_flip']:+.2f}). "
          f"Đổi (0,03; 0,15) thành (0,05; 0,15) giảm thẩm định từ {pc(rows['grid_0.03_0.15']['review_rate_s42'])} xuống {pc(rows['grid_0.05_0.15']['review_rate_s42'])} và đổi hành động từ {pc(rows['grid_0.03_0.15']['flip_rate'])} xuống {pc(rows['grid_0.05_0.15']['flip_rate'])}, "
          f"nhưng nâng vỡ nợ nhóm duyệt từ {pc(rows['grid_0.03_0.15']['bad_rate_approved_s42'])} lên {pc(rows['grid_0.05_0.15']['bad_rate_approved_s42'])}. "
          f"Với cặp giải tích ở K = 5%, 10%, 20%, số hồ sơ đổi hành động trên toàn VALIDATION bằng {ratio['0.05']:.2f}, {ratio['0.10']:.2f}, {ratio['0.20']:.2f} lần số suất thẩm định của cặp (chuẩn hóa theo số suất thẩm định); "
          f"tỷ số này không đo độ bất ổn của riêng nhóm hồ sơ được thẩm định. "
          f"Đây là độ nhạy theo random seed (n = 5), không phải tỷ lệ quyết định sai và không dùng để chọn ngưỡng.")
    return [a1, a2, a3]


def report(res: dict[str, Any], t: Any) -> str:
    a, c, w34 = res["A"], res["C"], res["B"]
    n_rev, n_tot = a["n_review"], N_VAL
    L = [f"# D126 — phân tích ngưỡng quyết định dưới ràng buộc năng lực ({DEC})", "",
         f"**{LABEL}.** `promotion: NONE`, `policy_change: NONE`, `test_rows = 0`, zero model fit, zero calibrator fit. Không chọn ngưỡng triển khai Web.", "",
         f"**Dòng phạm vi:** `{SCOPE}`", "", "Nhãn bằng chứng: **E** = đếm trực tiếp từ nhãn và PD đã lưu; **A** = phụ thuộc giả định; xem thêm phân lớp cột ở mục 8.", "",
         "## Giới hạn diễn giải", "", f"{DA.LIMITS_BEGIN}\n{LIMITS_TEXT}\n{DA.LIMITS_END}", "", "## 1. Ba phát hiện chính", ""]
    L += [f"{i}. {f}" for i, f in enumerate(findings(res), 1)] + [""]
    L += ["## 2. A — Chính sách hiện tại 0,03 / 0,08 / 0,15 (D126 seed 42, E)", ""]
    rows = [r for r in t.rows["A_current_policy"]]
    L += md_table(["Nhóm", "Giá trị", "Số hồ sơ", "Tỷ trọng", "Vỡ nợ", "Tỷ lệ vỡ nợ", "Wilson 95%", "V5-134: số hồ sơ", "V5-134: tỷ lệ vỡ nợ"],
                  [[r["level"], r["group"], f"{r['n']:,}", T4.pct(r["share"]), f"{r['defaults']:,}", T4.pct(r["default_rate"]), f"[{T4.pct(r['wilson_low'])}; {T4.pct(r['wilson_high'])}]",
                    f"{r['v5_134_n']:,}" if r.get("v5_134_n") else "—", T4.pct(r.get("v5_134_default_rate"))] for r in rows])
    L += ["Đối chiếu V5-134 chỉ mang tính mô tả: cùng split, ngưỡng và Platt fit trên TRAIN_STOP, khác bộ đặc trưng (134 so với 126) và lớp PIT. Tỷ lệ vỡ nợ nhóm duyệt là tỷ lệ quan sát trên hồ sơ lịch sử, không phải tỷ lệ của danh mục theo chính sách mới.", "",
          f"Khối lượng thẩm định hiện tại của D126: **{n_rev:,}** hồ sơ ({T4.pct(n_rev / n_tot)}); K_cur lịch sử (V5-134) = {T4.CUR_REVIEW:,}.", ""]
    L += md_table(["K", "Năng lực (A)", "Thẩm định hiện tại", "Quá tải (A)", "Dư năng lực (A)", "Thẩm định / năng lực"],
                  [[r["K"], f"{r['capacity']:,}", f"{r['n_review_current_policy']:,}", f"{r['overload']:,}", f"{r['headroom']:,}", f"{r['review_over_capacity']:.2f}"] for r in t.rows["A_capacity"]])
    L += ["Theo tháng: `tables/A_by_month.csv` (tháng 2020-04 gắn `low_n`).", "", "## 3. B — Kịch bản cơ sở theo từng mức K (D126 seed 42)", "",
          "Giả định cơ sở: m = 0,05; LGD = 0,45; ρ = 0,5; φ = 0,05; κ = 0,002 (giữ nguyên TASK 04). `hindsight` dùng nhãn VALIDATION: cận trong mẫu, không kiểm chứng độc lập.", ""]
    base = [r for r in w34["base_rows"] if r["variant"] == "N"]
    L += md_table(["K", "Năng lực", "Chính sách", "τ_A (A)", "τ_D (A)", "Thẩm định", "Vỡ nợ nhóm duyệt (E)", "Tiện ích/hồ sơ (A)", "Regret/hồ sơ (A)", "Quá tải (A)"],
                  [[r["K"], f"{r['capacity']:,}", r["policy"], T4.num(r["tau_a"], 5), T4.num(r["tau_d"], 5), f"{r['n_review']:,}", T4.pct(r["bad_rate_approved"]),
                    T4.num(r["utility_per_case"], 6), T4.num(r["regret_per_case"], 6), f"{r['overload']:,}"] for r in base])
    L += [f"Vùng thẩm định giải tích không ràng buộc (toán học): t* = {T4.BASE['m'] / (T4.BASE['m'] + T4.BASE['lgd']):.5f}; xem `B_grid_1800.csv` (t_ar, t_rd). "
          f"Trong 360 tổ hợp tham số: vùng rỗng {w34['band_map']['empty_band']}; 0,03 trong vùng {w34['band_map']['t003_in_band']}; 0,15 trong vùng {w34['band_map']['t015_in_band']}; cả hai {w34['band_map']['both_in_band']} (độc lập với mô hình).", "",
          "## 4. B — Tổng hợp 1.800 kịch bản (A)", ""]
    L += md_table(["Chính sách", "K", "Kịch bản", "Khả thi", "Quá tải", "Regret/hồ sơ trung vị", "Lớn nhất", "Regret tương đối trung vị", "Tỷ lệ ≤ 1%"],
                  [[r["policy"], r["K_group"], r["n_scenarios"], r["n_feasible"], r["n_overload"], T4.num(r["regret_per_case_median"], 6), T4.num(r["regret_per_case_max"], 6),
                    T4.pct(r["regret_relative_median"]), T4.pct(r["share_regret_relative_le_1pct"])] for r in w34["regret_summary"]])
    L += ["Regret chỉ tính cho chính sách khả thi cùng năng lực; quá tải được báo cáo riêng. Regret tương đối lớn khi tiện ích tham chiếu gần 0.", "",
          "## 5. C — Độ nhạy theo cặp ngưỡng (5 seed, E; tiện ích và quá tải: A)", ""]
    grid = pd.DataFrame([r for r in c["rows"] if r["pair_kind"] == "grid"])
    for col, title, f in (("flip_rate", "Tỷ lệ hồ sơ đổi hành động qua 5 seed", T4.pct), ("review_rate_s42", "Tỷ lệ thẩm định (seed 42)", T4.pct),
                          ("bad_rate_approved_s42", "Tỷ lệ vỡ nợ quan sát nhóm duyệt (seed 42)", T4.pct)):
        L += [f"**{title}** (hàng τ_A, cột τ_D)", ""]
        pv = grid.pivot(index="tau_a", columns="tau_d", values=col)
        L += md_table(["τ_A \\ τ_D"] + [f"{x:g}" for x in pv.columns], [[f"{i:g}"] + [f(v) for v in row] for i, row in pv.iterrows()])
    sp = c["spearman_grid"]
    L += [f"Spearman trên 24 cặp lưới (mô tả, các cặp không độc lập): thẩm định–đổi hành động {sp['review_vs_flip']:+.3f}; thẩm định–vỡ nợ nhóm duyệt {sp['review_vs_bad_rate_approved']:+.3f}; "
          f"đổi hành động–vỡ nợ nhóm duyệt {sp['flip_vs_bad_rate_approved']:+.3f}.", "", "**Các cặp có tên của kịch bản cơ sở và cặp hiện tại**", ""]
    named = [r for r in c["rows"] if r["pair_kind"] != "grid"]
    L += md_table(["Cặp", "τ_A", "τ_D", "Đổi hành động", "Thẩm định s42 [min; max]", "Vỡ nợ nhóm duyệt s42", "Tiện ích/hồ sơ (A)", "Quá tải K=0,20 (A)"],
                  [[r["pair_id"], T4.num(r["tau_a"], 5), T4.num(r["tau_d"], 5), f"{r['n_flip']:,} ({T4.pct(r['flip_rate'])})",
                    f"{T4.pct(r['review_rate_s42'])} [{T4.pct(r['review_rate_min'])}; {T4.pct(r['review_rate_max'])}]", T4.pct(r["bad_rate_approved_s42"]),
                    T4.num(r["utility_base_per_case_s42"], 6), f"{r['overload_K_0.20']:,}"] for r in named])
    excl = [x for x in c["named_checks"] if not x["reproduces_policy"]]
    L += [f"Kiểm tra biểu diễn hai ngưỡng: {len(c['named_checks']) - len(excl)}/{len(c['named_checks'])} cặp tái lập đúng số hồ sơ theo hành động, tỷ lệ vỡ nợ nhóm duyệt và tiện ích của chính sách tương ứng trên seed 42"
          + (f"; không tương đương, loại khỏi C: {[x['pair_id'] for x in excl]}." if excl else "; không có cặp bị loại."), "",
          "Ghi chú: τ của `analytic` và `hindsight` là ranh giới nhóm điểm của seed 42; `ts_selected` dùng ngưỡng chọn trên TRAIN_STOP. Đây là phân tích độ nhạy, không phải lựa chọn ngưỡng.", "",
          "## 6. Hình", "", "- `fig1_review_volume_vs_action_flip.png`: khối lượng thẩm định, tỷ lệ đổi hành động và tỷ lệ vỡ nợ nhóm duyệt theo cặp ngưỡng.",
          "- `fig2_review_band_by_capacity.png`: vùng thẩm định theo năng lực K so với chính sách hiện tại.", "", "## 7. Kiểm tra nghiệm thu (AC-0 đến AC-6)", ""]
    L += md_table(["AC", "Kết quả", "Chi tiết"], [[k, "PASS" if v["pass"] else "FAIL", json.dumps({x: y for x, y in v.items() if x != "pass"}, ensure_ascii=False, default=_py)[:300]]
                                                 for k, v in sorted(res["acceptance"].items())])
    L += ["## 8. Phân lớp cột", ""] + md_table(["Lớp", "Cột"], [[k, v] for k, v in COLUMN_CLASSES.items()])
    return "\n".join(L) + "\n"


# ================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", action="store_true", help="write to a temporary directory, skip the output guard")
    scratch = ap.parse_args().scratch
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.monotonic()
    out = Path(tempfile.mkdtemp(prefix="d126_thr_")) if scratch else REPO_ROOT / OUT
    res: dict[str, Any] = {"decision": DEC, "label": LABEL, "scope": SCOPE, "promotion": "NONE", "policy_change": "NONE", "test_rows": 0, "n_model_fits": 0,
                           "n_calibrator_fits": 0, "scratch": scratch, "acceptance": {}}
    acc = res["acceptance"]
    try:
        acc["AC-0"] = {"pass": True, **preflight(scratch)}
    except Blocked as exc:
        print(f"BLOCKED: {exc}")
        return 2
    print("[AC-0] plan SHA, DEC, input pins, restricted set: PASS", flush=True)
    status_before, hashes_before = worktree_status(), protected_hashes()
    with PeakUss() as ram:
        def guard(stage: str) -> None:
            if ram.gb > T4.USS_CAP_GB:
                raise Blocked(f"peak USS {ram.gb:.3f} GB > {T4.USS_CAP_GB} GB after {stage}")
            print(f"[{stage}] done ({time.monotonic() - t0:.0f} s, USS {ram.gb:.2f} GB)", flush=True)

        try:
            lab = load_labels()
            inp = load_inputs(lab)
            P, y, month = inp["P"], lab["validation"]["y"], lab["validation"]["month"]
            guard("load+join")
            # AC-1: anchors of A, seed-42 consistency with the stored DEC-EXP-020 columns
            t = T4.Tables()
            a = experiment_a(y, month, P[0], t)
            same_stored = bool(np.array_equal(a["act"], inp["stored_s42"]["action"]) and np.array_equal(a["tier"], inp["stored_s42"]["tier"]))
            acc["AC-1"] = {"pass": bool(a["actions"] == ANCHOR["actions"] and a["tiers"] == ANCHOR["tiers"] and a["defaults"] == T4.VAL_DEFAULTS and same_stored),
                           "actions": a["actions"], "tiers": a["tiers"], "defaults": a["defaults"], "equals_dec_exp_020_stored_columns": same_stored}
            res["A"] = {k: v for k, v in a.items() if k not in ("act", "tier", "rows")}
            guard("A")
            # AC-2: reuse check on V5 (in memory only)
            t_v5 = T4.Tables()
            T4.ws34(inp["v5"], t_v5, T4.GRID, tuple(T4.CAPACITIES))
            acc["AC-2"] = compare_to_task04(t_v5, ("ws4_grid", "ws3_bayes_base", "ws3_overload", "ws4_regret"))
            del t_v5
            guard("AC-2 (ws34 on V5)")
            # B: D126 seed 42
            t_b = T4.Tables()
            w34 = T4.ws34(inp["d126"], t_b, T4.GRID, tuple(T4.CAPACITIES))
            bm = w34["band_map"]
            acc["AC-3"] = {"pass": bool(w34["ac5"]["pass"] and not any(w34["ac6"].values()) and not t_b.problems
                                        and [bm["empty_band"], bm["t003_in_band"], bm["t015_in_band"], bm["both_in_band"]] == ANCHOR["bands"] and w34["n_scenarios"] == 1800),
                           "ac5": w34["ac5"]["pass"], "ac6": w34["ac6"], "problems": t_b.problems[:5], "band_map": bm, "n_scenarios": w34["n_scenarios"]}
            res["B"] = {k: v for k, v in w34.items() if k not in ("senior_policies", "oat")}
            guard("B (ws34 on D126)")
            # C
            named, checks = named_pairs(inp["d126"], w34["base_rows"], P[0], y)
            c = experiment_c(P, y, named, t)
            c["named_checks"] = checks
            cur = next(r for r in c["rows"] if r["pair_id"] == "grid_0.03_0.15")
            acc["AC-4"] = {"pass": bool([cur["n_flip"], cur["n_flip_only_tau_a"], cur["n_flip_only_tau_d"]] == ANCHOR["flips"] and abs(cur["flip_rate"] - 26_894 / N_VAL) < 1e-15),
                           "n_flip": cur["n_flip"], "flip_rate": cur["flip_rate"], "only_tau_a": cur["n_flip_only_tau_a"], "only_tau_d": cur["n_flip_only_tau_d"],
                           "named_pairs_checked": len(checks), "named_pairs_equivalent": sum(x["reproduces_policy"] for x in checks)}
            res["C"] = c
            guard("C")
            # tables (B tables take the model and scope columns; ws34 wrote them under TASK 04 names)
            for src, dst in (("ws4_grid", "B_grid_1800"), ("ws4_regret", "B_regret_summary"), ("ws3_bayes_base", "B_base_capacity"), ("ws3_overload", "B_overload")):
                t.rows[dst] = [{"model_id": "D126", "scope": SCOPE_SHORT, **r} for r in t_b.rows[src]]
                t.column_evidence[dst] = t_b.column_evidence[src]
            res["column_evidence"] = t.column_evidence
            figures_dir = out
            out.mkdir(parents=True, exist_ok=True)
            t.write(out / "tables")
            figures(figures_dir, c, w34["base_rows"])
            res["acceptance"]["AC-5"] = {"pass": False}  # placeholder, replaced after the preservation check below
            res["acceptance"]["AC-6"] = {"pass": False}
        except Exception as exc:  # any failure stops: keep the evidence, never retry
            res["blocked"] = str(exc) if isinstance(exc, Blocked) else f"unexpected error: {exc!r}"
            if not isinstance(exc, Blocked):
                res["traceback"] = traceback.format_exc()
    hashes_after, bad_after = protected_hashes(), pin_mismatches()
    changed = sorted(k for k in set(hashes_before) | set(hashes_after) if hashes_before.get(k) != hashes_after.get(k))
    outside = [e for e in sorted(worktree_status() - status_before) if not (e[3:].startswith(OUT + "/") or e[3:].rstrip("/") == OUT)]
    runtime = round(time.monotonic() - t0, 1)
    res["meta"] = {"runtime_s": runtime, "peak_uss_gb": round(ram.gb, 3), "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    if "blocked" in res:
        out.mkdir(parents=True, exist_ok=True)
        jdump(out / "run_blocked.json", res)
        print(f"BLOCKED: {res['blocked']}\n{res.get('traceback', '')}\nevidence: {out}")
        return 1
    acc["AC-5"] = {"pass": bool(not changed and not outside and not bad_after and ram.gb <= T4.USS_CAP_GB and not forbidden_calls()),
                   "protected_files": len(hashes_after), "changed": changed[:10], "new_outside_write_scope": outside[:10], "input_mismatches_after": bad_after,
                   "peak_uss_gb": res["meta"]["peak_uss_gb"], "n_model_fits": 0, "n_calibrator_fits": 0, "test_rows": 0, "fit_like_calls_in_runner": forbidden_calls()}
    try:
        res["_A_rows"] = t.rows["A_current_policy"]
        text = report(res, t)
        check = DA.check_report(text, LIMITS_TEXT)
        problems = [p for p in t.problems]
        acc["AC-6"] = {"pass": bool(check["pass"] and not problems), "limits_block_ok": check["limits_block_ok"], "violations": check["violations"], "table_problems": problems[:5]}
        text = report(res, t)  # AC table inside the report now holds the final AC-6 verdict
        (out / "report.md").write_text(text, encoding="utf-8")
    except Exception as exc:
        acc["AC-6"] = {"pass": False, "error": repr(exc)}
        print(traceback.format_exc())
    summary = {k: v["pass"] for k, v in sorted(acc.items())}
    jdump(out / "summary.json", {"decision": DEC, "label": LABEL, "scope": SCOPE, "A": res["A"], "B": {k: v for k, v in res["B"].items() if k != "base_rows"},
                                 "B_base_rows": [r for r in res["B"]["base_rows"] if r["variant"] == "N"], "C": {k: v for k, v in c.items() if k != "rows"},
                                 "acceptance": acc, "meta": res["meta"], "column_classes": COLUMN_CLASSES})
    if not scratch:
        files = {p.relative_to(REPO_ROOT).as_posix(): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
        code = {rel: file_sha256(REPO_ROOT / rel) for rel in ("scripts/experiments/run_d126_threshold_analysis.py", "tests/unit/test_d126_threshold_analysis.py", PLAN)}
        jdump(out / "manifest.json", {"decision": DEC, "label": LABEL, "scope": SCOPE, "plan_sha256": PLAN_SHA256, "checks": summary, "meta": res["meta"],
                                      "inputs": {k: {"path": T4.INPUTS[k][0], "sha256": T4.INPUTS[k][1]} for k in TASK04_INPUTS} | {k: {"path": v[0], "sha256": file_sha256(REPO_ROOT / v[0])} for k, v in PINS.items()},
                                      "code": code, "outputs": files, "protected_files_hashed": len(hashes_after)})
    print(json.dumps({"checks": summary, "meta": res["meta"], "out": str(out)}, indent=2, ensure_ascii=False))
    return 0 if all(summary.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
