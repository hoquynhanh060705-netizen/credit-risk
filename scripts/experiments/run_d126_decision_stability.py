"""DEC-EXP-020: Decision Stability of D126 across 5 random seeds (42 = stored D126, 43-46 = four new fits).

    .\\.venv\\Scripts\\python.exe scripts/experiments/run_d126_decision_stability.py            # gate, R1-R5, 4 fits, artifacts
    .\\.venv\\Scripts\\python.exe scripts/experiments/run_d126_decision_stability.py --verify-only   # no fit: re-verifies artifacts

Measures how the credit recommendation moves when ONLY the random seed changes (model AND its own Platt calibrator). It is not total model
uncertainty and not a wrong-decision rate. POST-LOCKBOX EXPLORATORY; promotion NONE; policy_change NONE; test_rows = 0. No threshold on any metric.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

from credit_risk.evaluation import fundamentals_diagnostics as F  # noqa: E402
from credit_risk.gold import feature_contract as fc  # noqa: E402
from credit_risk.gold import release_pit1 as rp  # noqa: E402
from credit_risk.gold.contracts import GOLD_SUBSPLITS, validate_allowed_gold_splits  # noqa: E402
from credit_risk.models import v5_sr11_7_clean as S  # noqa: E402
from credit_risk.models.calibration import ProbabilityCalibrator  # noqa: E402
from run_gold_pit1_experiments import serialization_parity  # noqa: E402
from run_v5_sr11_7_clean import PeakUss  # noqa: E402

DEC_ID, PLAN_REL = "DEC-EXP-020", "docs/plans/plan_d126_decision_stability.md"
SEEDS, NEW_SEEDS, STORED_SEED = (42, 43, 44, 45, 46), (43, 44, 45, 46), 42
PROFILE, FIT_NAME = "REMEDIATED_126", "D126"
TAU_A, TAU_D, TAU_MID = 0.03, 0.15, 0.08                  # policy: approve < 0.03, decline >= 0.15; 0.08 only splits tiers
APPROVE, REVIEW, DECLINE = 0, 1, 2
ACTION_NAME = {APPROVE: "APPROVE", REVIEW: "REVIEW", DECLINE: "DECLINE"}
TIER_NAME = {0: "LOW", 1: "MEDIUM", 2: "HIGH", 3: "CRITICAL"}
USS_CAP_GB = 3.5
LABELS = "POST-LOCKBOX EXPLORATORY; promotion: NONE; policy_change: NONE; test_rows = 0; pit_certification: NONE"
SCOPE = ("Đo biến động của đề xuất tín dụng khi CHỈ đổi random seed (gồm hiệu ứng của mô hình và calibrator Platt của chính seed đó). "
         "Không phải độ bất định toàn diện của mô hình và không phải tỷ lệ quyết định sai.")
REPORT_REL, MODEL_REL = "reports/experiments/d126_decision_stability", "models/challenger_v5/gold_pit1_stability"
D126_REL = f"{rp.MODEL_ROOT_REL}/{FIT_NAME}"
RAW_TOL, CAL_TOL = 1e-12, 1e-6
HIST_ACTION_TIER = {"action_flips": 25_827, "tier_flips": 37_274, "n": 226_794}   # TASK 04 report 1.5 / TASK 03D closeout; V5-134, NOT D126


class Blocked(Exception):
    """A registered gate failed: stop before (or while) fitting and keep every file."""


# ============================================================================== pure functions (unit-tested)
def action_codes(p: np.ndarray) -> np.ndarray:
    """PD-only policy, same rule as `decision_analysis.apply_thresholds` and serving: approve iff p < 0.03, decline iff p >= 0.15."""
    p = np.asarray(p)
    return np.where(p < TAU_A, APPROVE, np.where(p >= TAU_D, DECLINE, REVIEW)).astype(np.int8)


def tier_codes(p: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(F.POLICY_THRESHOLDS), np.asarray(p), side="right").astype(np.int8)


def flip_indicator(codes: np.ndarray) -> np.ndarray:
    """I_i = 1(|{c_i^(s)}| > 1) for codes shaped (seeds, cases)."""
    return codes.min(axis=0) != codes.max(axis=0)


def flip_indicator_nunique(codes: np.ndarray) -> np.ndarray:
    """Independent implementation of `flip_indicator` (set size per case)."""
    return pd.DataFrame(codes.T).nunique(axis=1).to_numpy() > 1


def crossed(P: np.ndarray, tau: float) -> np.ndarray:
    """A threshold is really crossed by case i iff min_s PD < tau <= max_s PD (P shaped (seeds, cases))."""
    return (P.min(axis=0) < tau) & (tau <= P.max(axis=0))


def select_case(P: np.ndarray, case_id: np.ndarray) -> int | None:
    """Pre-declared deterministic rule: among action-flipping cases the smallest |median PD - nearest policy threshold|; ties -> smallest case_id."""
    flip = np.flatnonzero(flip_indicator(action_codes(P)))
    if flip.size == 0:
        return None
    med = np.median(P[:, flip], axis=0)
    dist = np.minimum(np.abs(med - TAU_A), np.abs(med - TAU_D))
    best = flip[dist == dist.min()]
    return int(best[np.argmin(case_id[best])])


def summarize_auc(aucs: Sequence[float]) -> dict[str, float]:
    a = np.asarray(aucs, dtype=np.float64)
    return {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()), "sd_ddof1": float(a.std(ddof=1)), "range": float(a.max() - a.min())}


def auc_rank(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC from average ranks: independent of sklearn."""
    from scipy.stats import rankdata
    r, pos = rankdata(s), y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def flip_stats(P: np.ndarray) -> dict[str, Any]:
    """Everything reported for blocks B and C. P: calibrated PD, shape (seeds, cases)."""
    n = P.shape[1]
    acts, tiers = action_codes(P), tier_codes(P)
    i_act, i_risk = flip_indicator(acts), flip_indicator(tiers)
    c_a, c_d, c_m = crossed(P, TAU_A), crossed(P, TAU_D), crossed(P, TAU_MID)
    return {
        "n": n, "risk_flips": int(i_risk.sum()), "S_risk": float(i_risk.mean()), "action_flips": int(i_act.sum()), "S_action": float(i_act.mean()),
        "action_flip_only_0.03": int((c_a & ~c_d & i_act).sum()), "action_flip_only_0.15": int((c_d & ~c_a & i_act).sum()),
        "action_flip_both_0.03_and_0.15": int((c_a & c_d).sum()), "risk_flip_without_action_flip": int((i_risk & ~i_act).sum()),
        "risk_flip_only_0.08": int((c_m & ~c_a & ~c_d).sum()),
        "per_seed_action": {str(s): {ACTION_NAME[k]: int((acts[i] == k).sum()) for k in ACTION_NAME} for i, s in enumerate(SEEDS)},
        "per_seed_tier": {str(s): {TIER_NAME[k]: int((tiers[i] == k).sum()) for k in TIER_NAME} for i, s in enumerate(SEEDS)},
        "checks": {  # AC-3 / AC-4: two independent ways of counting, and the structural identities
            "risk_nunique_equal": bool(np.array_equal(i_risk, flip_indicator_nunique(tiers))),
            "action_nunique_equal": bool(np.array_equal(i_act, flip_indicator_nunique(acts))),
            "action_equals_cross_0.03_or_0.15": bool(np.array_equal(i_act, c_a | c_d)),
            "risk_equals_cross_any_cut": bool(np.array_equal(i_risk, c_a | c_d | c_m)),
            "action_subset_of_risk": bool((~i_act | i_risk).all()),
            "totals_per_seed_equal_n": bool(all(sum(v.values()) == n for v in ({k: int((acts[i] == k).sum()) for k in ACTION_NAME} for i in range(len(SEEDS))))
                                            and all(sum(int((tiers[i] == k).sum()) for k in TIER_NAME) == n for i in range(len(SEEDS)))),
        }}


def case_example(P: np.ndarray, case_id: np.ndarray, idx: int | None) -> dict[str, Any]:
    if idx is None:
        return {"status": "NO_ACTION_FLIP_CASE", "labels": LABELS, "note": "Không có hồ sơ VALIDATION nào đổi hành động qua 5 seed; không tạo ví dụ giả định."}
    p = P[:, idx]
    acts, tiers = action_codes(p), tier_codes(p)
    crossed_now = [t for t in (TAU_A, TAU_D) if p.min() < t <= p.max()]
    med = float(np.median(p))
    near = min((TAU_A, TAU_D), key=lambda t: abs(med - t))
    per = [{"seed": s, "calibrated_pd": float(p[i]), "calibrated_pd_display": fmt_pd(float(p[i])), "tier": TIER_NAME[int(tiers[i])], "action": ACTION_NAME[int(acts[i])]}
           for i, s in enumerate(SEEDS)]
    marked = [r for r in per if "(" in r["calibrated_pd_display"]]
    def _edge(x: float) -> float:
        return next(t for t in (TAU_A, TAU_MID, TAU_D) if round(x, 6) == t)

    display_note = ("; ".join(f"seed {r['seed']}: PD = {r['calibrated_pd']!r} {'<' if r['calibrated_pd'] < _edge(r['calibrated_pd']) else '>'} {_edge(r['calibrated_pd']):g} ({r['action']}); "
                              f"làm tròn 6 chữ số sẽ hiển thị {r['calibrated_pd']:.6f} nhưng giá trị thật nằm {'dưới' if r['calibrated_pd'] < _edge(r['calibrated_pd']) else 'trên'} ngưỡng"
                              for r in marked) or None)
    below = [s for s, x in zip(SEEDS, p) if crossed_now and x < crossed_now[0]]
    cause = (f"Chỉ đổi random seed: PD hiệu chuẩn dao động trong [{fmt_pd(float(p.min()))}; {fmt_pd(float(p.max()))}] (range {p.max() - p.min():.6f}), "
             f"median {fmt_pd(med)} cách ngưỡng gần nhất {near} là {abs(med - near):.2e}. Ngưỡng thực sự bị vượt (min < τ ≤ max): {crossed_now}; "
             f"các seed dưới ngưỡng thứ nhất: {below}. Đây là độ nhạy của đề xuất theo seed, không phải nhãn đúng/sai.")
    return {"status": "OK", "labels": LABELS, "scope": SCOPE, "case_id": int(case_id[idx]),
            "selection_rule": "trong hồ sơ có I_action=1: min |median PD - ngưỡng gần nhất ∈ {0.03, 0.15}|; hòa -> case_id nhỏ nhất (khai báo trước, không chọn lại)",
            "per_seed": per, "display_note": display_note, "pd_min": float(p.min()), "pd_max": float(p.max()), "pd_range": float(p.max() - p.min()), "pd_median": med,
            "nearest_threshold_to_median": near, "distance_median_to_nearest_threshold": abs(med - near),
            "thresholds_crossed": crossed_now, "multiple_thresholds_crossed": len(crossed_now) > 1,
            "threshold_check": {str(t): {"min_lt_tau": bool(p.min() < t), "tau_le_max": bool(t <= p.max())} for t in (TAU_A, TAU_D)},
            "policy": {"approve": f"PD < {TAU_A}", "decline": f"PD >= {TAU_D}", "review": "otherwise", "policy_basis": "PD-only (không gồm hard-block/DSR/4-mắt của Web)"},
            "cause": cause}


# ============================================================================== resource guard
class GuardedUss(PeakUss):
    """Peak USS sampled every 0.25 s DURING the run; at >= cap it writes the real state and kills the process (os._exit) - no more fitting."""

    def __init__(self, cap_gb: float, status_path: Path) -> None:
        super().__init__()
        self.cap, self.status_path, self.stage = cap_gb, status_path, "init"

    def _run(self) -> None:
        import psutil
        me = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, sum(p.memory_full_info().uss for p in [me] + me.children(recursive=True)))
            except Exception:
                pass
            if self.gb >= self.cap:
                self.status_path.parent.mkdir(parents=True, exist_ok=True)
                self.status_path.write_text(json.dumps({"status": "ABORTED_RESOURCE_LIMIT", "peak_uss_gb": round(self.gb, 3), "cap_gb": self.cap,
                                                        "stage": self.stage, "labels": LABELS}, indent=1), encoding="utf-8")
                os._exit(7)
            self._stop.wait(0.25)


# ============================================================================== hashing / protection
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_canonical_sha(root: Path) -> str:
    return hashlib.sha256((root / PLAN_REL).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def protected_files(root: Path) -> list[Path]:
    files = [p for d in PROTECTED_DIRS for p in sorted((root / d).rglob("*")) if p.is_file()]
    files += [root / "DATA_LOCK.json", *sorted((root / "docs/handoffs").glob("*gold_pit1*")), *sorted((root / "models/challenger_v5").glob("*.*"))]
    return [p for p in files if p.is_file()]


def protected_snapshot(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in protected_files(root)}


# ============================================================================== execution gate (no direct Pit1Authorization shortcut)
def check_dec(root: Path) -> dict[str, Any]:
    text = (root / "DECISIONS.md").read_text(encoding="utf-8")
    m = re.search(rf"^## {DEC_ID}\b.*?(?=^## |\Z)", text, re.S | re.M)
    if not m:
        raise Blocked(f"{DEC_ID} is not recorded in DECISIONS.md")
    sec, sha = m.group(0), plan_canonical_sha(root)
    need = {"plan SHA-256 equals the canonical SHA-256 of the plan file": f"`{sha}`" in sec,
            "status ACCEPTED": re.search(r"^- Status: ACCEPTED", sec, re.M) is not None,
            "scope: exactly 4 new fits (seeds 43, 44, 45, 46) and 4 Platt": "exactly 4" in sec and "43, 44, 45, 46" in sec,
            "approval evidence recorded": "Approval evidence:" in sec,
            "splits TRAIN_FIT, TRAIN_STOP, VALIDATION only": "TRAIN_FIT, TRAIN_STOP, VALIDATION" in sec}
    bad = [k for k, v in need.items() if not v]
    if bad:
        raise Blocked(f"{DEC_ID} gate failed: {bad}")
    return {"dec_id": DEC_ID, "plan_sha256": sha, "conditions": need}


def authorize(root: Path, source: Path, verify_only: bool) -> tuple[rp.Pit1Authorization, dict[str, Any]]:
    """Grants authority only after: DEC valid, C4 pin chain (`verify_g4_inputs`) intact, contract/profile/splits allowed, outputs correct. Else Blocked."""
    ev: dict[str, Any] = {"dec": check_dec(root)}
    try:
        validate_allowed_gold_splits(GOLD_SUBSPLITS)                       # rejects TEST and unknown splits
        columns = list(fc.assert_profile_allowed(PROFILE))                 # rejects ORIGINAL_134 / STRICT / unknown
        fc.validate_lineage(fc.CONTRACT)
        lock = json.loads((root / rp.LOCK_REL).read_text(encoding="utf-8"))
        if lock.get("feature_contract_sha256") != fc.contract_sha256() or len(columns) != 126:
            raise Blocked("feature contract differs from gold_pit1_lock.json, or the profile is not 126 columns")
        data_root = rp._data_root(source)
        pins = rp.load_g4_input_pins(root)                                 # authoritative pins: candidate manifest pinned by C4
        rp.verify_g4_inputs(root, data_root, lock, pins)                   # matrix payload, 3 fits x 6 files, case_id order, finite PD, pin chain
    except (rp.Pit1AuthorizationError, FileNotFoundError, KeyError, ValueError) as exc:
        raise Blocked(f"input chain failed: {exc}") from exc
    manifest = json.loads((data_root / "03_gold" / "model_matrices" / "v5_pit1" / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        raise Blocked("matrix reports test rows")
    outs = (root / REPORT_REL, root / MODEL_REL)
    stg = tuple(p.with_name(p.name + ".staging") for p in outs)
    for p in outs:
        if p.exists() != verify_only:
            raise Blocked(f"output {p} {'must exist for --verify-only' if verify_only else 'already exists (outputs are immutable)'}")
    if not verify_only and any(p.exists() for p in stg):
        raise Blocked("a staging directory exists from an earlier run; inspect it, do not overwrite")
    ev.update(g4_pins=len(pins), matrix_manifest_sha256=lock["matrix"]["manifest_sha256"], release_id=manifest["gold_release_id"], lock_fits=lock["fits"])
    return rp.Pit1Authorization("G4", data_root, (*outs, *stg), DEC_ID, ev["dec"]["plan_sha256"]), ev


# ============================================================================== R1-R5 on the stored D126
def check_r1_r5(root: Path, ds: Any, ev: Mapping[str, Any], v5_params: Mapping[str, Any], lock_path: Path) -> dict[str, Any]:
    import lightgbm as lgb
    d = root / D126_REL
    cfg = json.loads((d / "training_config.json").read_text(encoding="utf-8"))
    cal = json.loads((d / "calibrator_params.json").read_text(encoding="utf-8"))
    model_text = (d / "model.txt").read_text(encoding="utf-8")
    cols = list(fc.PROFILES[PROFILE])
    drift = {k: (v5_params.get(k), v) for k, v in S.V5_HYPERPARAMETERS.items() if v5_params.get(k) != v}
    res: dict[str, Any] = {}
    res["R1"] = {"lightgbm_equals_V5_clean_config": not drift and cfg["lightgbm"] == dict(v5_params),
                 "random_state_42": cfg["lightgbm"]["random_state"] == STORED_SEED, "n_estimators_400": cfg["lightgbm"]["n_estimators"] == 400,
                 "n_features_126": cfg["n_features"] == 126, "profile": cfg["profile"] == PROFILE and cfg["config"] == FIT_NAME,
                 "release": cfg["gold_release_id"] == ev["release_id"],
                 "feature_order_equals_contract": json.loads((d / "feature_list.json").read_text(encoding="utf-8")) == cols == list(ds.feature_names),
                 "booster_feature_order": lgb.Booster(model_str=model_text).feature_name() == cols,
                 "vocabulary_sha_in_verified_manifest": True}  # categorical vocabulary payload verified against the manifest by verify_g4_inputs / loader
    res["R2"] = {"prediction_sha_equals_lock": sha256_file(d / "predictions_validation.parquet") == ev["lock_fits"][FIT_NAME],
                 "all_six_files_pinned_by_C4_chain": True}  # verify_g4_inputs pinned every MODEL_FILES entry against the candidate inventory
    stored: dict[str, pd.DataFrame] = {}
    r3: dict[str, Any] = {}
    x = {"train_stop": ds.X_stop, "validation": ds.X_val}
    ids = {"train_stop": ds.case_ids_stop.to_numpy(), "validation": ds.case_ids_val.to_numpy()}
    calib = ProbabilityCalibrator.from_dict({"method": "platt", "A": cal["A"], "B": cal["B"]})
    for sp in ("train_stop", "validation"):
        pr = pd.read_parquet(d / f"predictions_{sp}.parquet")
        stored[sp] = pr
        raw = lgb.Booster(model_str=model_text).predict(x[sp])
        r3[sp] = {"raw_max_abs": float(np.max(np.abs(raw - pr["raw_pd"].to_numpy()))), "cal_max_abs": float(np.max(np.abs(calib.predict_proba(pr["raw_pd"].to_numpy()) - pr["calibrated_pd"].to_numpy()))),
                  "case_id_equal_matrix_order": bool(np.array_equal(pr["case_id"].to_numpy(), ids[sp])), "rows": int(len(pr))}
        r3[sp]["pass"] = r3[sp]["raw_max_abs"] <= RAW_TOL and r3[sp]["cal_max_abs"] <= CAL_TOL and r3[sp]["case_id_equal_matrix_order"]
    res["R3"], res["R4"] = {k: v for k, v in r3.items()}, {sp: r3[sp]["case_id_equal_matrix_order"] for sp in r3}
    res["R5"] = {"fit_dataset": cal.get("fit_dataset") == "TRAIN_STOP", "fit_rows": cal.get("fit_rows") == len(ds.y_stop) == 241_856, "A_positive": cal["A"] > 0}
    flat = [*res["R1"].values(), *res["R2"].values(), r3["train_stop"]["pass"], r3["validation"]["pass"], *res["R4"].values(), *res["R5"].values()]
    res["all_pass"] = bool(all(flat))
    if not res["all_pass"]:
        raise Blocked(f"R1-R5 failed, nothing fitted: {json.dumps(res, default=str)[:1500]}")
    return {"checks": res, "stored": stored, "params": dict(cfg["lightgbm"]), "calibrator": cal,
            "environment_of_stored_d126": "NOT_RECORDED (no training-environment versions in D126 artifacts); functional parity R3 used instead"}


# ============================================================================== helpers
def env_versions() -> dict[str, str]:
    import lightgbm, scipy, sklearn
    return {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "platform": platform.platform()}


def historical_context(root: Path) -> dict[str, Any]:
    """Recompute 16.44% / 11.39% from the stored TASK 03D predictions (V5-134 cap400 Platt). Context only, NOT comparable with D126."""
    try:
        P = np.vstack([pd.read_parquet(root / f"models/challenger_v5/task03d/predictions_validation_seed{s}.parquet")["platt_pd_cap400"].to_numpy() for s in SEEDS])
        st = flip_stats(P)
        ok = (st["action_flips"], st["risk_flips"], st["n"]) == (HIST_ACTION_TIER["action_flips"], HIST_ACTION_TIER["tier_flips"], HIST_ACTION_TIER["n"])
        return {"status": "VERIFIED_BY_RECOMPUTATION" if ok else "MISMATCH", "model": "V5 Clean, 134 features, cap400, Platt (TASK 03D/TASK 04)",
                "action_flips": st["action_flips"], "S_action": st["S_action"], "risk_flips": st["risk_flips"], "S_risk": st["S_risk"], "n": st["n"],
                "note": "11.39% là số của V5-134 (TASK 04 §1.5), KHÔNG phải của D126; không dùng làm kết quả D126."}
    except Exception as exc:  # noqa: BLE001 - context must not break the run
        return {"status": "UNVERIFIED", "error": repr(exc)}


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8", newline="\n")


def build_case_level(case_id: np.ndarray, y: np.ndarray, raw: np.ndarray, P: np.ndarray) -> pd.DataFrame:
    acts, tiers = action_codes(P), tier_codes(P)
    cols: dict[str, Any] = {"case_id": case_id, "target": y}
    for i, s in enumerate(SEEDS):
        cols[f"raw_pd_s{s}"], cols[f"pd_s{s}"], cols[f"tier_s{s}"], cols[f"action_s{s}"] = raw[i], P[i], tiers[i], acts[i]
    cols.update(I_risk=flip_indicator(tiers), I_action=flip_indicator(acts), crossed_0_03=crossed(P, TAU_A), crossed_0_08=crossed(P, TAU_MID), crossed_0_15=crossed(P, TAU_D))
    return pd.DataFrame(cols)


def metrics_from_case_level(df: pd.DataFrame) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score
    P = np.vstack([df[f"pd_s{s}"].to_numpy(np.float64) for s in SEEDS])
    y = df["target"].to_numpy()
    aucs = {str(s): float(roc_auc_score(y, df[f"raw_pd_s{s}"].to_numpy())) for s in SEEDS}
    aucs_rank = {str(s): auc_rank(y, df[f"raw_pd_s{s}"].to_numpy()) for s in SEEDS}
    st = flip_stats(P)
    st["checks"]["auc_sklearn_equals_rank_1e-12"] = bool(max(abs(aucs[k] - aucs_rank[k]) for k in aucs) <= 1e-12)
    st["checks"]["I_columns_equal_recomputed"] = bool(np.array_equal(df["I_risk"].to_numpy(), flip_indicator(tier_codes(P))) and np.array_equal(df["I_action"].to_numpy(), flip_indicator(action_codes(P))))
    return {"roc_auc_raw_validation": {"per_seed": aucs, **summarize_auc(list(aucs.values())), "delta_auc": summarize_auc(list(aucs.values()))["range"]}, "flips": st, "P": P}


# ============================================================================== labels and scope (F2)
SCOPE_LINE = ("LightGBM 126 đặc trưng | VALIDATION n=226794 | 5 seed 42-46 | POST-LOCKBOX EXPLORATORY | chính sách mô phỏng chỉ dựa trên PD | "
              "tỷ lệ thay đổi đề xuất không phải tỷ lệ quyết định sai | không chứng nhận PIT tuyệt đối | test_rows=0 | promotion=NONE | policy_change=NONE")
ARTIFACT_SCOPE: dict[str, Any] = {
    "decision": DEC_ID, "model": "LightGBM", "n_features": 126, "profile": f"{PROFILE} (Gold PIT1)", "split": "VALIDATION", "n_cases": 226_794,
    "seeds": list(SEEDS), "seed_42": "D126 gốc, không fit lại; seed 43-46 là 4 fit mới", "evidence_level": "POST-LOCKBOX EXPLORATORY",
    "policy": "mô phỏng chỉ dựa trên PD (approve < 0.03; decline >= 0.15; review còn lại); không gồm hard-block/DSR/4-mắt của Web",
    "interpretation": "tỷ lệ thay đổi đề xuất theo random seed (mô hình + calibrator Platt của seed) không phải tỷ lệ quyết định sai và không phải độ bất định toàn diện",
    "pit_certification": "NONE (không chứng nhận PIT tuyệt đối)", "test_rows": 0, "promotion": "NONE", "policy_change": "NONE", "scope_line": SCOPE_LINE}
REQUIRED_TOKENS = ("LightGBM", "126", "VALIDATION", "226794", "42-46", "POST-LOCKBOX EXPLORATORY", "chỉ dựa trên PD", "không phải tỷ lệ quyết định sai", "PIT",
                   "test_rows=0", "promotion=NONE", "policy_change=NONE")
FIG_CAPTION = ("LightGBM 126 đặc trưng · VALIDATION n=226.794 · 5 seed 42–46 · POST-LOCKBOX EXPLORATORY",
               "Chính sách mô phỏng chỉ dựa trên PD · tỷ lệ thay đổi đề xuất không phải tỷ lệ quyết định sai",
               "test_rows=0 · promotion=NONE · policy_change=NONE · không chứng nhận PIT tuyệt đối")
CAPTION_TOKENS = ("LightGBM 126", "VALIDATION n=226.794", "42–46", "POST-LOCKBOX EXPLORATORY", "chỉ dựa trên PD", "không phải tỷ lệ quyết định sai",
                  "test_rows=0", "promotion=NONE", "policy_change=NONE", "không chứng nhận PIT")
PARQUET_META_KEY = b"d126_decision_stability"


def fmt_pd(p: float) -> str:
    """6 decimals, except when rounding would land ON a policy threshold the value is actually on one side of (e.g. 0.02999996 -> '0.030000')."""
    for t in (TAU_A, TAU_MID, TAU_D):
        if p != t and round(p, 6) == t:
            return f"{p:.8f} ({'<' if p < t else '>'}{t:g})"
    return f"{p:.6f}"


def write_case_level(path: Path, df: pd.DataFrame) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), PARQUET_META_KEY: json.dumps(ARTIFACT_SCOPE, ensure_ascii=False).encode("utf-8")}), path)


def summary_rows(summary: Mapping[str, Any]) -> list[tuple[str, str, Any]]:
    a = summary["roc_auc_raw_validation"]
    return [("A", k, v) for k, v in a.items() if not isinstance(v, dict)] + [("A_seed", s, v) for s, v in a["per_seed"].items()] \
        + [("BC", k, v) for k, v in summary["flips"].items() if isinstance(v, (int, float))]


def make_figures(out: Path, ex: Mapping[str, Any], st: Mapping[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["svg.fonttype"] = "none"                           # keep SVG text searchable (caption check)
    col, mk = {"APPROVE": "#1b7f5c", "REVIEW": "#b8860b", "DECLINE": "#b3261e"}, {"APPROVE": "o", "REVIEW": "s", "DECLINE": "^"}
    meta = {"Title": "D126 Decision Stability", "Description": SCOPE_LINE}

    def caption(fig: Any) -> None:
        fig.text(0.01, 0.012, "\n".join(FIG_CAPTION), fontsize=6.5, color="#444", va="bottom", linespacing=1.35)

    def save(fig: Any, stem: str) -> None:
        for ext in ("png", "svg"):
            fig.savefig(out / f"{stem}.{ext}", dpi=200, metadata=meta)
        plt.close(fig)

    if ex.get("status") == "OK":
        fig, ax = plt.subplots(figsize=(8, 5.4))
        pds = [r["calibrated_pd"] for r in ex["per_seed"]]
        lo, hi = min(pds + ex["thresholds_crossed"]), max(pds + ex["thresholds_crossed"])
        pad = max((hi - lo) * 0.35, 0.002)
        ylo, yhi = max(lo - pad, 0.0), hi + pad
        for t, name in ((TAU_A, "ngưỡng 0,03 (approve | review)"), (TAU_D, "ngưỡng 0,15 (review | decline)")):
            if ylo <= t <= yhi:
                ax.axhline(t, color="#444", ls="--", lw=1.3)
                ax.text(SEEDS[-1] + 0.45, t, name, va="bottom", ha="right", fontsize=9, color="#444")
        for r in ex["per_seed"]:
            ax.scatter(r["seed"], r["calibrated_pd"], s=90, c=col[r["action"]], marker=mk[r["action"]], zorder=3, edgecolor="white")
            ax.annotate(f"{r['calibrated_pd_display']}\n{r['action']}", (r["seed"], r["calibrated_pd"]), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=8)
        ax.plot(SEEDS, pds, color="#999", lw=0.8, zorder=1)
        ax.set_xticks(SEEDS)
        ax.set_xticklabels([f"seed {s}" + ("\n(D126 gốc)" if s == STORED_SEED else "") for s in SEEDS])
        ax.set_ylim(ylo, yhi)
        ax.set_xlim(SEEDS[0] - 0.5, SEEDS[-1] + 0.5)
        ax.set_ylabel("PD đã hiệu chuẩn (Platt của từng seed)")
        ax.set_title(f"Hồ sơ {ex['case_id']}: PD qua 5 seed so với ngưỡng chính sách (VALIDATION)", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        caption(fig)
        fig.text(0.01, 0.105, "Hồ sơ minh họa chọn theo quy tắc khai báo trước; không đại diện toàn VALIDATION.", fontsize=6.5, color="#444")
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        save(fig, "fig1_case_pd_vs_threshold")
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    labels = ["Đổi tầng rủi ro", "Đổi hành động đề xuất"]
    vals = [st["S_risk"] * 100, st["S_action"] * 100]
    bars = ax.bar(labels, vals, color=["#3b5b92", "#b8860b"], width=0.55)
    for b, v, n in zip(bars, vals, (st["risk_flips"], st["action_flips"])):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}%\n({n:,} / {st['n']:,})", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.3 + 1)
    ax.set_ylabel("% hồ sơ VALIDATION không giữ cùng kết quả qua 5 seed")
    ax.set_title("D126: độ nhạy của tầng rủi ro và đề xuất theo random seed", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    caption(fig)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig2_flip_rates")


def render_report(summary: Mapping[str, Any], ex: Mapping[str, Any]) -> str:
    a, f, h, run = summary["roc_auc_raw_validation"], summary["flips"], summary["historical_context_v5_134"], summary["run"]
    L = [f"# D126 Decision Stability qua 5 seed ({DEC_ID})", "", f"**Nhãn:** {LABELS}.", "", f"**Phạm vi:** {SCOPE}", "", f"**Dòng phạm vi (dùng trong mọi artifact):** {SCOPE_LINE}", "",
         "Seed 42 = D126 gốc (R1–R5 PASS, không fit lại); seed 43–46 = 4 fit mới, mỗi seed một Platt fit trên TRAIN_STOP. Mô tả trên VALIDATION, không có ngưỡng chấp nhận theo AUC.", "",
         "## A. ROC-AUC (raw, VALIDATION)", "", "| seed | ROC-AUC |", "|---|---|", *[f"| {s} | {v:.6f} |" for s, v in a["per_seed"].items()],
         "", f"min {a['min']:.6f}; max {a['max']:.6f}; mean {a['mean']:.6f}; SD (ddof=1) {a['sd_ddof1']:.6f}; ΔAUC = {a['delta_auc']:.6f}.", "",
         "## B/C. Đổi tầng và đổi hành động", "", "| chỉ số | số hồ sơ | tỷ lệ |", "|---|---|---|",
         f"| Đổi tầng rủi ro (`I_risk`) | {f['risk_flips']:,} / {f['n']:,} | {f['S_risk'] * 100:.4f}% |",
         f"| Đổi hành động đề xuất (`I_action`) | {f['action_flips']:,} / {f['n']:,} | {f['S_action'] * 100:.4f}% |", "",
         f"Hành động đổi: chỉ vượt 0,03 = {f['action_flip_only_0.03']:,}; chỉ vượt 0,15 = {f['action_flip_only_0.15']:,}; vượt cả hai = {f['action_flip_both_0.03_and_0.15']:,}. "
         f"Đổi tầng nhưng không đổi hành động = {f['risk_flip_without_action_flip']:,} (trong đó chỉ vượt 0,08 = {f['risk_flip_only_0.08']:,}).", "",
         "Chính sách mô phỏng chỉ dựa trên PD (approve < 0,03; decline ≥ 0,15; còn lại review). Web còn có hard-block, DSR và 4-mắt: không nằm trong thực nghiệm. "
         "Tỷ lệ đổi hành động là độ nhạy theo seed, **không** phải tỷ lệ quyết định sai.", "", "## D. Hồ sơ minh họa", ""]
    if ex.get("status") == "OK":
        L += [f"`case_id` {ex['case_id']}; ngưỡng thực sự bị vượt: {ex['thresholds_crossed']}; PD range {ex['pd_range']:.6f}.", "", "| seed | PD hiệu chuẩn | tầng | hành động |", "|---|---|---|---|",
              *[f"| {r['seed']} | {r['calibrated_pd_display']} | {r['tier']} | {r['action']} |" for r in ex["per_seed"]], "", ex["cause"], ""]
        if ex.get("display_note"):
            L += [ex["display_note"], ""]
    else:
        L += [ex["note"], ""]
    L += ["## E. Bối cảnh (không so sánh trực tiếp)", "",
          f"V5-134 (TASK 03D/04): đổi tầng {h.get('risk_flips', 0):,} ({h.get('S_risk', 0) * 100:.4f}%), đổi hành động {h.get('action_flips', 0):,} ({h.get('S_action', 0) * 100:.4f}%); trạng thái: **{h['status']}**. "
          "Số 11,39% trên slide 13 trước đây là số của V5-134, tính lại từ dự đoán TASK 03D lưu sẵn; không phải số của D126.", "",
          "## Vận hành", "", f"Fit mới: {run['new_fits']}; Platt mới: {run['new_platt']}; peak USS {run['peak_uss_gb']} GB (trần {USS_CAP_GB}); thời gian {run['runtime_seconds']} s; `test_rows` = 0.", ""]
    return "\n".join(L)


def write_artifacts(out: Path, df: pd.DataFrame, summary: dict[str, Any], ex: dict[str, Any], st: Mapping[str, Any]) -> None:
    """Every artifact meant to be used on its own carries the scope and labels (AC-8, plan section 11.5)."""
    summary["artifact_scope"] = ARTIFACT_SCOPE
    ex = {**ex, "artifact_scope": ARTIFACT_SCOPE}
    write_case_level(out / "case_level_validation.parquet", df)
    write_json(out / "summary.json", summary)
    stamp = {"scope": SCOPE_LINE, "labels": LABELS}
    pd.DataFrame([(*r, *stamp.values()) for r in summary_rows(summary)], columns=["block", "metric", "value", *stamp]).to_csv(out / "summary.csv", index=False)
    write_json(out / "case_example.json", ex)
    one = pd.json_normalize(ex["per_seed"]) if ex.get("per_seed") else pd.DataFrame([{"status": ex.get("status")}])
    one.assign(**stamp).to_csv(out / "case_example.csv", index=False)
    make_figures(out, ex, st)
    (out / "report.md").write_text(render_report(summary, ex), encoding="utf-8", newline="\n")


def check_artifact_labels(out: Path) -> list[str]:
    """AC-8 / plan 11.5: scope and labels present in each artifact on its own. Returns the problems (empty = ok)."""
    import xml.etree.ElementTree as ET
    import pyarrow.parquet as pq
    from PIL import Image
    bad: list[str] = []

    def need(where: str, text: str, tokens: Sequence[str] = REQUIRED_TOKENS) -> None:
        bad.extend(f"{where}: missing '{t}'" for t in tokens if t not in text)

    try:
        meta = (pq.read_schema(out / "case_level_validation.parquet").metadata or {}).get(PARQUET_META_KEY)
        if meta is None or json.loads(meta) != ARTIFACT_SCOPE:
            bad.append("case_level_validation.parquet: schema metadata missing or different from ARTIFACT_SCOPE")
    except Exception as exc:  # noqa: BLE001
        bad.append(f"case_level_validation.parquet: {exc!r}")
    for name in ("summary.csv", "case_example.csv"):
        try:
            t = pd.read_csv(out / name)
            if not {"scope", "labels"} <= set(t.columns) or t.empty:
                bad.append(f"{name}: columns 'scope'/'labels' missing")
                continue
            for col in ("scope", "labels"):
                if t[col].isna().any():
                    bad.append(f"{name}: empty {col}")
            need(name, str(t["scope"].iloc[0]))
            need(name, str(t["labels"].iloc[0]), ("POST-LOCKBOX EXPLORATORY", "test_rows = 0", "promotion: NONE", "policy_change: NONE"))
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{name}: {exc!r}")
    for name in ("summary.json", "case_example.json"):
        try:
            j = json.loads((out / name).read_text(encoding="utf-8"))
            if j.get("artifact_scope") != ARTIFACT_SCOPE:
                bad.append(f"{name}: artifact_scope missing or different")
            need(name, str(j.get("labels", "")), ("POST-LOCKBOX EXPLORATORY", "test_rows = 0", "promotion: NONE", "policy_change: NONE"))
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{name}: {exc!r}")
    figs = ["fig2_flip_rates"] + (["fig1_case_pd_vs_threshold"] if (out / "fig1_case_pd_vs_threshold.png").exists() else [])
    for stem in figs:
        try:
            with Image.open(out / f"{stem}.png") as im:
                need(f"{stem}.png", str(im.text.get("Description", "")))
            root = ET.parse(out / f"{stem}.svg").getroot()
            text = " ".join("".join(e.itertext()) for e in root.iter() if e.tag.endswith("}text"))
            need(f"{stem}.svg caption", text, CAPTION_TOKENS)
            need(f"{stem}.svg metadata", "".join(root.itertext()), ("POST-LOCKBOX EXPLORATORY",))
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{stem}: {exc!r}")
    try:
        need("report.md", (out / "report.md").read_text(encoding="utf-8"), ("POST-LOCKBOX EXPLORATORY", "không phải tỷ lệ quyết định sai", "test_rows", "promotion: NONE", "policy_change: NONE"))
    except Exception as exc:  # noqa: BLE001
        bad.append(f"report.md: {exc!r}")
    return bad


# ============================================================================== preservation evidence (F1)
PROTECTED_DIRS = ("models/challenger_v5/gold_pit1", "reports/experiments/gold_pit1", "reports/experiments/task03d", "models/challenger_v5/task03d")
BASELINE_COMMIT = "482b15f62fb95181e186bec4cbeb2adcb8bdd88a"   # HEAD before DEC-EXP-020 (C5 of DEC-EXP-019); the experiment commits nothing
SOURCES = ("C4_CANDIDATE", "TASK03D_CANDIDATE", "G0_MANIFEST", "GIT_BASELINE_COMMIT")   # priority: first source holding a pin for a path decides


def in_scope(rel: str) -> bool:
    parts = rel.split("/")
    return (any(rel.startswith(d + "/") for d in PROTECTED_DIRS) or rel == "DATA_LOCK.json"
            or (len(parts) == 3 and parts[:2] == ["docs", "handoffs"] and "gold_pit1" in parts[2])
            or (len(parts) == 3 and parts[:2] == ["models", "challenger_v5"] and "." in parts[2]))


def _dec_section(root: Path, dec: str) -> str:
    m = re.search(rf"^## {dec}\b.*?(?=^## |\Z)", (root / "DECISIONS.md").read_text(encoding="utf-8"), re.S | re.M)
    return m.group(0) if m else ""


def collect_evidence(root: Path) -> tuple[dict[str, tuple[str, str, bool]], dict[str, str]]:
    """path -> (source, sha256, eol_tolerant). Only pins that existed BEFORE this experiment; each source is itself verified against its own pin.
    Nothing here hashes a current file to produce a 'before' value (the git tier hashes the committed blob of BASELINE_COMMIT)."""
    ev: dict[str, tuple[str, str, bool]] = {}
    notes: dict[str, str] = {}

    def add(src: str, items: Mapping[str, str]) -> None:
        for p, s in items.items():
            if in_scope(p):
                ev.setdefault(p, (src, s, False))

    try:                                                              # C4: candidate manifest pinned by gold_pit1_g4_input_pins.json
        rp.load_g4_input_pins(root)
        inv = json.loads((root / rp.CANDIDATE_REL).read_text(encoding="utf-8"))["file_inventory"]
        add("C4_CANDIDATE", {k: v["sha256"] for k, v in inv.items()})
    except Exception as exc:  # noqa: BLE001
        notes["C4_CANDIDATE"] = f"unavailable: {exc!r}"
    try:                                                              # TASK 03D candidate: SHA pinned in DEC-EXP-014
        pinned = re.search(r"cr_task03d_candidate\.json`, SHA-256 `([0-9a-f]{64})`", _dec_section(root, "DEC-EXP-014")).group(1)
        path = root / "docs/handoffs/cr_task03d_candidate.json"
        if sha256_file(path) != pinned:
            raise ValueError("candidate differs from the SHA-256 in DEC-EXP-014")
        add("TASK03D_CANDIDATE", {k: v["sha256"] for k, v in json.loads(path.read_text(encoding="utf-8"))["file_inventory"].items()})
    except Exception as exc:  # noqa: BLE001
        notes["TASK03D_CANDIDATE"] = f"unavailable: {exc!r}"
    try:                                                              # G0 manifest: SHA pinned in DEC-EXP-019 and in the approval record
        pinned = re.search(r"G0 manifest SHA-256: `([0-9a-f]{64})`", _dec_section(root, "DEC-EXP-019")).group(1)
        backup = Path(json.loads((root / rp.APPROVAL_REL).read_text(encoding="utf-8"))["backup_dir"]) / "manifest.json"
        if sha256_file(backup) != pinned:
            raise ValueError("G0 manifest differs from the SHA-256 in DEC-EXP-019")
        add("G0_MANIFEST", {k: v["sha256"] for k, v in json.loads(backup.read_text(encoding="utf-8"))["files"].items() if v.get("exists") and v.get("sha256")})
    except Exception as exc:  # noqa: BLE001
        notes["G0_MANIFEST"] = f"unavailable: {exc!r}"
    return ev, notes


def add_git_baseline(root: Path, evidence: dict[str, tuple[str, str, bool]], files: Sequence[str]) -> None:
    """Last tier, only for paths with no stronger pin: SHA-256 of the blob committed in BASELINE_COMMIT (before the experiment)."""
    import subprocess
    for rel in files:
        if rel in evidence:
            continue
        r = subprocess.run(["git", "-C", str(root), "show", f"{BASELINE_COMMIT}:{rel}"], capture_output=True)
        if r.returncode == 0:
            evidence[rel] = ("GIT_BASELINE_COMMIT", hashlib.sha256(r.stdout).hexdigest(), True)


def verify_preservation(root: Path, evidence: Mapping[str, tuple[str, str, bool]], files: Sequence[str], sha_of: Any = None) -> dict[str, Any]:
    """One verdict per path: MATCH, MISMATCH (content differs from its pin), MISSING (pinned path absent), EVIDENCE_NOT_AVAILABLE (no pre-experiment pin).
    FAIL if any MISMATCH/MISSING; PARTIAL if some EVIDENCE_NOT_AVAILABLE; PASS only when every path is pinned and matches."""
    sha_of = sha_of or (lambda rel: sha256_file(root / rel))
    cur, per = set(files), {}
    for rel in sorted(cur | {p for p in evidence if in_scope(p)}):
        pin = evidence.get(rel)
        if rel not in cur:
            per[rel] = {"verdict": "MISSING", "source": pin[0], "pinned_sha256": pin[1], "current_sha256": None}
        elif pin is None:
            per[rel] = {"verdict": "EVIDENCE_NOT_AVAILABLE", "source": None, "pinned_sha256": None, "current_sha256": sha_of(rel)}
        else:
            now = sha_of(rel)
            ok, note = now == pin[1], None
            if not ok and pin[2]:                                      # git blobs are LF; the working copy may be CRLF (core.autocrlf)
                data = (root / rel).read_bytes()
                if b"\x00" not in data and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == pin[1]:
                    ok, note = True, "eol_normalized"
            per[rel] = {"verdict": "MATCH" if ok else "MISMATCH", "source": pin[0], "pinned_sha256": pin[1], "current_sha256": now, **({"note": note} if note else {})}
    counts: dict[str, int] = {}
    for v in per.values():
        counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
    status = "FAIL" if counts.get("MISMATCH") or counts.get("MISSING") else "PARTIAL" if counts.get("EVIDENCE_NOT_AVAILABLE") else "PASS"
    by_source: dict[str, int] = {}
    for v in per.values():
        if v["verdict"] == "MATCH":
            by_source[v["source"]] = by_source.get(v["source"], 0) + 1
    return {"status": status, "files": len(per), "counts": counts, "matches_by_source": by_source, "per_file": per}


def preservation_report(root: Path) -> dict[str, Any]:
    files = [p.relative_to(root).as_posix() for p in protected_files(root)]
    evidence, notes = collect_evidence(root)
    import subprocess
    tree = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "--name-only", BASELINE_COMMIT], capture_output=True, text=True, encoding="utf-8")
    if tree.returncode:
        raise Blocked(f"baseline commit {BASELINE_COMMIT} is not readable: the expected path set cannot be determined")
    add_git_baseline(root, evidence, sorted({*files, *(p for p in tree.stdout.splitlines() if in_scope(p))}))   # expected set is independent of the filesystem
    rep = verify_preservation(root, evidence, files)
    rep.update(source_notes=notes, baseline_commit=BASELINE_COMMIT, sources=list(SOURCES),
               round1_hash_table="NOT_PERSISTED: the round-1 run kept only the file count (119) in memory/manifest; the pre-run table was not saved and is not reconstructed from current hashes")
    return rep


# ============================================================================== run / verify
def stage_write_models(stg_models: Path, seed: int, model_text: str, cal: Mapping[str, Any], info: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    d = stg_models / f"seed{seed}"
    d.mkdir(parents=True)
    (d / "model.txt").write_text(model_text, encoding="utf-8")
    write_json(d / "calibrator_params.json", {**cal, "fit_dataset": "TRAIN_STOP", "fit_rows": 241_856, "clip": [1e-6, 1 - 1e-6]})
    write_json(d / "training_config.json", {"decision": DEC_ID, "config": FIT_NAME, "profile": PROFILE, "seed": seed, "lightgbm": dict(params), **info, "labels": LABELS})


def run(root: Path, source: Path) -> int:
    t0 = time.monotonic()
    auth, ev = authorize(root, source, verify_only=False)
    out_rep, out_mod = root / REPORT_REL, root / MODEL_REL
    stg_rep, stg_mod = (p.with_name(p.name + ".staging") for p in (out_rep, out_mod))
    for p in (stg_rep, stg_mod):
        auth.assert_output(p)
    stg_rep.mkdir(parents=True)
    stg_mod.mkdir(parents=True)
    before = protected_snapshot(root)
    lock_path = root / rp.LOCK_REL
    v5_params = json.loads((source / "models/challenger_v5/training_config_clean_3way.json").read_text(encoding="utf-8"))["lightgbm"]
    from credit_risk.models.matrix_pit1 import load_verified_pit1_matrices
    with GuardedUss(USS_CAP_GB, stg_rep / "run_status_ABORTED.json") as ram:
        ram.stage = "load"
        ds = load_verified_pit1_matrices(Path(auth.data_root) / "03_gold" / "model_matrices" / "v5_pit1", lock_path, PROFILE, auth)
        ram.stage = "R1-R5"
        r = check_r1_r5(root, ds, ev, v5_params, lock_path)
        params = r["params"]
        raw = {STORED_SEED: r["stored"]["validation"]["raw_pd"].to_numpy(np.float64)}
        cal = {STORED_SEED: r["stored"]["validation"]["calibrated_pd"].to_numpy(np.float64)}
        fits: dict[str, Any] = {}
        for seed in NEW_SEEDS:                                            # sequential, n_jobs=2 (from the D126 config)
            ram.stage = f"fit seed {seed}"
            clf, info = S.fit_model(ds.X_fit, ds.y_fit, ds.X_stop, ds.y_stop, {**params, "random_state": seed})
            raw_stop, raw_val = clf.predict_proba(ds.X_stop)[:, 1], clf.predict_proba(ds.X_val)[:, 1]
            text = clf.booster_.model_to_string()
            par = {"train_stop": serialization_parity(raw_stop, text, ds.X_stop), "validation": serialization_parity(raw_val, text, ds.X_val)}
            platt = S.fit_platt(raw_stop, ds.y_stop)                       # TRAIN_STOP, asserts A > 0
            checks = {"booster_features_equal_profile": clf.booster_.feature_name() == ds.feature_names, "platt_A_positive": platt.params["A"] > 0,
                      "finite_complete": bool(np.isfinite(raw_val).all() and len(raw_val) == 226_794), "parity": all(p["pass"] for p in par.values())}
            if not all(checks.values()):
                raise Blocked(f"seed {seed}: {checks}")
            raw[seed], cal[seed] = raw_val, platt.predict_proba(raw_val)
            stage_write_models(stg_mod, seed, text, platt.params, info, {**params, "random_state": seed})
            fits[str(seed)] = {"fit_info": info, "platt": dict(platt.params), "checks": checks, "serialization_parity": par}
            del clf, raw_stop, raw_val
            gc.collect()
        ram.stage = "evaluate"
        ids, y = ds.case_ids_val.to_numpy(), ds.y_val
        df = build_case_level(ids, y, np.vstack([raw[s] for s in SEEDS]), np.vstack([cal[s] for s in SEEDS]))
        m = metrics_from_case_level(df)
        d126_auc = json.loads((root / "reports/experiments/gold_pit1/metrics.json").read_text(encoding="utf-8"))["evaluation"]["per_model"][FIT_NAME]["validation"]["raw"]["roc_auc"]
        m["flips"]["checks"]["seed42_auc_equals_gold_pit1_report"] = abs(m["roc_auc_raw_validation"]["per_seed"]["42"] - d126_auc) <= 1e-9
        if not all(m["flips"]["checks"].values()):
            raise Blocked(f"independent verification failed: {m['flips']['checks']}")
        P = m.pop("P")
        idx = select_case(P, ids)
        ex = case_example(P, ids, idx)
        summary = {"decision": DEC_ID, "labels": LABELS, "scope": SCOPE, "seeds": list(SEEDS), "stored_seed": STORED_SEED, "policy": "PD-only: approve <0.03; decline >=0.15; review otherwise; tiers cut at 0.03/0.08/0.15 half-open",
                   "roc_auc_raw_validation": m["roc_auc_raw_validation"], "flips": m["flips"], "historical_context_v5_134": historical_context(root),
                   "r1_r5": r["checks"], "environment": env_versions(), "environment_of_stored_d126": r["environment_of_stored_d126"], "fits": fits,
                   "run": {"new_fits": len(NEW_SEEDS), "new_platt": len(NEW_SEEDS), "peak_uss_gb": None, "runtime_seconds": None, "test_rows": 0}}
        ram.stage = "finalize"
        peak = round(ram.gb, 3)
    summary["run"].update(peak_uss_gb=peak, runtime_seconds=round(time.monotonic() - t0, 1))
    if peak >= USS_CAP_GB:
        raise Blocked(f"peak USS {peak} GB >= {USS_CAP_GB} GB")
    write_artifacts(stg_rep, df, summary, ex, m["flips"])
    after = protected_snapshot(root)
    rp.verify_g4_inputs(root, Path(auth.data_root), json.loads(lock_path.read_text(encoding="utf-8")), rp.load_g4_input_pins(root))
    if before != after:
        raise Blocked(f"protected artifacts changed: {sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))[:10]}")
    manifest = {"decision": DEC_ID, "labels": LABELS, "plan_sha256": ev["dec"]["plan_sha256"], "matrix_manifest_sha256": ev["matrix_manifest_sha256"], "lock_fits": ev["lock_fits"],
                "revision": 1, "artifact_scope": ARTIFACT_SCOPE, "protected_files_checked": len(after), "protected_unchanged": True,
                "preservation": preservation_report(root), "peak_uss_gb": peak, "new_fits": len(NEW_SEEDS), "environment": env_versions(),
                "files": {**{f"{REPORT_REL}/{p.name}": sha256_file(p) for p in sorted(stg_rep.iterdir())},
                          **{f"{MODEL_REL}/{p.relative_to(stg_mod).as_posix()}": sha256_file(p) for p in sorted(stg_mod.rglob("*")) if p.is_file()}}}
    write_json(stg_rep / "manifest.json", manifest)
    shutil.move(str(stg_mod), str(out_mod))
    shutil.move(str(stg_rep), str(out_rep))
    print(json.dumps({"status": "DONE", "new_fits": len(NEW_SEEDS), "peak_uss_gb": peak, "S_risk": m["flips"]["S_risk"], "S_action": m["flips"]["S_action"]}, indent=1))
    return 0


def _status_exit(problems: Sequence[str], pres: Mapping[str, Any]) -> tuple[str, int]:
    if problems or pres["status"] == "FAIL":
        return "FAIL", 1
    return ("PASS", 0) if pres["status"] == "PASS" else ("PARTIAL", 3)


def verify_only(root: Path, source: Path) -> int:
    """No fit. Re-verifies the input chain, artifact hashes and labels, per-path preservation of historical artifacts against pre-experiment pins,
    indicators/metrics from the case-level file, and re-scores the 4 stored boosters. Exit 0 PASS, 3 PARTIAL (evidence not available), 1 FAIL."""
    import lightgbm as lgb
    auth, ev = authorize(root, source, verify_only=True)
    out_rep, out_mod = root / REPORT_REL, root / MODEL_REL
    man = json.loads((out_rep / "manifest.json").read_text(encoding="utf-8"))
    problems: list[str] = []
    for rel, sha in man["files"].items():
        p = root / rel
        if not p.is_file() or sha256_file(p) != sha:
            problems.append(f"hash {rel}")
    listed = {p.relative_to(root).as_posix() for p in [*out_rep.iterdir(), *(f for f in out_mod.rglob("*") if f.is_file())] if p.is_file()} - {f"{REPORT_REL}/manifest.json"}
    if listed != set(man["files"]):
        problems.append(f"files not in manifest or listed but absent: {sorted(listed ^ set(man['files']))[:5]}")
    if man.get("artifact_scope") != ARTIFACT_SCOPE or "preservation" not in man:
        problems.append("manifest lacks artifact_scope or the preservation table")
    if man.get("revision") == 2:
        r1 = out_rep / "manifest_round1.json"
        if not r1.is_file() or sha256_file(r1) != man["checksum_trace"]["round1_manifest_sha256"]:
            problems.append("manifest_round1.json differs from the recorded SHA-256")
        trace = {t["path"]: t for t in man["checksum_trace"]["files"]}
        if set(trace) != set(man["files"]) or any(trace[k]["round2_sha256"] != man["files"][k] for k in trace if k in man["files"]):
            problems.append("checksum trace does not cover the manifest files or differs from them")
    problems += check_artifact_labels(out_rep)
    pres = preservation_report(root)
    problems += [f"preservation {k}: {v['verdict']}" for k, v in pres["per_file"].items() if v["verdict"] in ("MISMATCH", "MISSING")]
    summ = json.loads((out_rep / "summary.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(out_rep / "case_level_validation.parquet")
    m = metrics_from_case_level(df)
    for k in ("S_risk", "S_action", "risk_flips", "action_flips"):
        if m["flips"][k] != summ["flips"][k]:
            problems.append(f"recomputed {k}")
    if not all(m["flips"]["checks"].values()):
        problems.append(f"flip checks {m['flips']['checks']}")
    if m["roc_auc_raw_validation"]["per_seed"] != summ["roc_auc_raw_validation"]["per_seed"]:
        problems.append("recomputed AUC")
    ex = json.loads((out_rep / "case_example.json").read_text(encoding="utf-8"))
    idx = select_case(m["P"], df["case_id"].to_numpy())
    if (idx is None and ex["status"] != "NO_ACTION_FLIP_CASE") or (idx is not None and ex.get("case_id") != int(df["case_id"].to_numpy()[idx])):
        problems.append("case example differs from the pre-declared rule")
    if ex.get("status") == "OK" and any(not (v["min_lt_tau"] and v["tau_le_max"]) for t, v in ex["threshold_check"].items() if float(t) in ex["thresholds_crossed"]):
        problems.append("crossed-threshold condition")
    from credit_risk.models.matrix_pit1 import load_verified_pit1_matrices
    with GuardedUss(USS_CAP_GB, out_rep / "verify_ABORTED.json") as ram:
        ds = load_verified_pit1_matrices(Path(auth.data_root) / "03_gold" / "model_matrices" / "v5_pit1", root / rp.LOCK_REL, PROFILE, auth)
        for seed in NEW_SEEDS:
            d = out_mod / f"seed{seed}"
            booster = lgb.Booster(model_str=(d / "model.txt").read_text(encoding="utf-8"))
            c = json.loads((d / "calibrator_params.json").read_text(encoding="utf-8"))
            raw = booster.predict(ds.X_val)
            cal = ProbabilityCalibrator.from_dict({"method": "platt", "A": c["A"], "B": c["B"]}).predict_proba(raw)
            if not (np.array_equal(df["case_id"].to_numpy(), ds.case_ids_val.to_numpy()) and np.max(np.abs(raw - df[f"raw_pd_s{seed}"].to_numpy())) <= 1e-12
                    and np.max(np.abs(cal - df[f"pd_s{seed}"].to_numpy())) <= CAL_TOL and c.get("fit_dataset") == "TRAIN_STOP" and booster.feature_name() == list(ds.feature_names)):
                problems.append(f"re-score seed {seed}")
        peak = round(ram.gb, 3)
    status, code = _status_exit(problems, pres)
    print(json.dumps({"status": status, "problems": problems, "preservation": {k: pres[k] for k in ("status", "files", "counts", "matches_by_source", "source_notes")},
                      "peak_uss_gb": peak, "S_risk": m["flips"]["S_risk"], "S_action": m["flips"]["S_action"], "fits_performed": 0}, indent=1, ensure_ascii=False))
    return code


def apply_round2_fix(root: Path, source: Path) -> int:
    """Round-2 fix (F1, F2): no fit, no matrix change. Re-renders the artifacts from the stored case-level data with scope/labels, keeps every number,
    records round-1 -> round-2 checksums and the per-path preservation table. Round-1 manifest is kept as manifest_round1.json."""
    authorize(root, source, verify_only=True)
    out = root / REPORT_REL
    stg = out.with_name(out.name + ".staging")
    if stg.exists():
        raise Blocked(f"staging exists: {stg}")
    old_manifest_bytes = (out / "manifest.json").read_bytes()
    old = json.loads(old_manifest_bytes)
    if old.get("revision") is not None:
        raise Blocked("round-2 fix already applied")
    for rel, sha in old["files"].items():                                   # round-1 files must be exactly the published round-1 files
        if sha256_file(root / rel) != sha:
            raise Blocked(f"round-1 artifact differs from its manifest: {rel}")
    pres = preservation_report(root)
    if pres["status"] == "FAIL":
        raise Blocked(f"historical artifacts differ from their pre-experiment pins: {[k for k, v in pres['per_file'].items() if v['verdict'] in ('MISMATCH', 'MISSING')][:5]}")
    df = pd.read_parquet(out / "case_level_validation.parquet")
    m = metrics_from_case_level(df)
    old_sum = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    old_ex = json.loads((out / "case_example.json").read_text(encoding="utf-8"))
    if m["flips"]["action_flips"] != old_sum["flips"]["action_flips"] or m["flips"]["risk_flips"] != old_sum["flips"]["risk_flips"] \
            or m["roc_auc_raw_validation"]["per_seed"] != old_sum["roc_auc_raw_validation"]["per_seed"]:
        raise Blocked("stored case-level data no longer reproduces the round-1 summary")
    P = m.pop("P")
    ex = case_example(P, df["case_id"].to_numpy(), select_case(P, df["case_id"].to_numpy()))
    numeric_keys = ("case_id", "pd_min", "pd_max", "pd_range", "pd_median", "thresholds_crossed", "nearest_threshold_to_median", "distance_median_to_nearest_threshold")
    if any(ex[k] != old_ex[k] for k in numeric_keys) or [(r["seed"], r["calibrated_pd"], r["tier"], r["action"]) for r in ex["per_seed"]] != \
            [(r["seed"], r["calibrated_pd"], r["tier"], r["action"]) for r in old_ex["per_seed"]]:
        raise Blocked("illustrative case changed: refusing to continue")
    summary = {**old_sum, "revision": {"round": 2, "findings": ["F1", "F2"], "numbers_changed": False}}
    stg.mkdir()
    write_artifacts(stg, df, summary, ex, summary["flips"])
    again = pd.read_parquet(stg / "case_level_validation.parquet")
    pd.testing.assert_frame_equal(df, again, check_exact=True)                 # data identical, only schema metadata added
    old_csv = pd.read_csv(out / "summary.csv")[["block", "metric", "value"]].astype(str)
    if not old_csv.equals(pd.read_csv(stg / "summary.csv")[["block", "metric", "value"]].astype(str)):
        raise Blocked("summary.csv values changed")
    shutil.copyfile(out / "manifest.json", stg / "manifest_round1.json")
    new_files = {f"{REPORT_REL}/{p.name}": sha256_file(p) for p in sorted(stg.iterdir())}
    model_files = {k: v for k, v in old["files"].items() if k.startswith(MODEL_REL + "/")}
    trace = [{"path": k, "round1_sha256": old["files"].get(k), "round2_sha256": v, "status": "NEW" if k not in old["files"] else "UNCHANGED" if old["files"][k] == v else "CHANGED"}
             for k, v in sorted({**new_files, **model_files}.items())]
    manifest = {**{k: v for k, v in old.items() if k not in ("files", "protected_files_checked", "protected_unchanged")}, "revision": 2, "artifact_scope": ARTIFACT_SCOPE,
                "preservation": pres, "files": {**new_files, **model_files},
                "checksum_trace": {"round1_manifest_sha256": hashlib.sha256(old_manifest_bytes).hexdigest(), "files": trace,
                                   "note": "round1_sha256 = SHA-256 recorded in the round-1 manifest (written by the round-1 run); round2_sha256 = SHA-256 of the round-2 file"}}
    write_json(stg / "manifest.json", manifest)
    bad = check_artifact_labels(stg)
    if bad:
        raise Blocked(f"labels incomplete in staging: {bad[:5]}")
    for p in sorted(stg.iterdir()):
        os.replace(p, out / p.name)
    stg.rmdir()
    print(json.dumps({"status": "ROUND2_APPLIED", "changed": sum(t["status"] == "CHANGED" for t in trace), "new": sum(t["status"] == "NEW" for t in trace),
                      "unchanged": sum(t["status"] == "UNCHANGED" for t in trace), "preservation": {k: pres[k] for k in ("status", "files", "counts", "matches_by_source")}}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-repo", type=Path, default=ROOT)
    ap.add_argument("--verify-only", action="store_true", help="no fit: re-verify hashes, labels, preservation, indicators and re-score the stored boosters")
    ap.add_argument("--apply-round2-fix", action="store_true", help="no fit: F1/F2 fix of the published artifacts (labels, preservation evidence, checksum trace)")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        src = args.source_repo.resolve()
        return verify_only(ROOT, src) if args.verify_only else apply_round2_fix(ROOT, src) if args.apply_round2_fix else run(ROOT, src)
    except Blocked as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
