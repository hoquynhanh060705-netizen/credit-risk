"""Lockbox statistics (SPEC-LOCKBOX-EVAL-V1.1 section 3) and the ONLY label entry point of the Lockbox (M5).

Pre-registered confirmatory family (m = 2, Holm, alpha 0.05):
  Q1  E08 (ens_p2_gnn_tabm) vs V5 Clean + Platt         one-sided paired DeLong, H1: dAUC > 0
  Q2  V5-SR11-7-Clean + Platt vs V5 Clean + Platt       one-sided paired DeLong non-inferiority, H1: dAUC > -0.005
      + business gate: paired stratified bootstrap (2,000) of dPR-AUC, 95% CI lower bound >= -0.005
Nothing here fits a model: the VALIDATION intercept shifts are fitted by the runner and only *applied* here.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from credit_risk.lockbox import contracts as C

ALPHA = 0.05
NI_MARGIN = 0.005
PR_AUC_MARGIN = -0.005
N_BOOT, BOOT_SEED = 2000, 42
MATURE_MIN_ROWS = 10_000
SENSITIVITY_DAYS = 30
CONFIRMATORY: dict[str, tuple[str, str, float]] = {  # name -> (model, reference, non-inferiority margin)
    "Q1": ("e08_ens_p2_gnn_tabm", "v5_clean_platt", 0.0),
    "Q2": ("v5_sr11_7_clean_platt", "v5_clean_platt", NI_MARGIN),
}


# ---------------------------------------------------------------------------------------------------------------------
# paired DeLong (unrounded; benchmark.delong_paired_test rounds se to 6 decimals and is SHA-pinned, so it is not edited)
# ---------------------------------------------------------------------------------------------------------------------
def delong_components(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict[str, float]:
    """AUC_a, AUC_b, AUC_a - AUC_b and its standard error (Sun & Xu 2014), same algorithm as benchmark.delong_paired_test."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    n = len(y) - m
    if m == 0 or n == 0:
        raise ValueError("DeLong test needs both classes")
    preds = np.vstack([np.asarray(score_a, dtype=float)[order], np.asarray(score_b, dtype=float)[order]])
    v01, v10, aucs = np.empty((2, m)), np.empty((2, n)), np.empty(2)
    for k in range(2):
        pos, neg = preds[k, :m], preds[k, m:]
        tx, ty, tz = rankdata(pos), rankdata(neg), rankdata(preds[k])
        aucs[k] = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        v01[k] = (tz[:m] - tx) / n
        v10[k] = 1.0 - (tz[m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "auc_diff": float(aucs[0] - aucs[1]), "se": float(np.sqrt(max(var, 0.0)))}


def one_sided_delong(y: np.ndarray, score_new: np.ndarray, score_ref: np.ndarray, margin: float = 0.0) -> dict[str, float]:
    """H0: dAUC <= -margin vs H1: dAUC > -margin (margin 0 = superiority). p = P(Z > (dAUC + margin) / se)."""
    d = delong_components(y, score_new, score_ref)
    if d["se"] <= 0:
        raise ValueError("DeLong standard error is 0: the two score vectors rank every pair identically")
    z = (d["auc_diff"] + margin) / d["se"]
    return d | {"margin": margin, "z": float(z), "p_one_sided": float(norm.sf(z))}


def holm(p_values: dict[str, float], alpha: float = ALPHA) -> dict[str, dict[str, Any]]:
    """Holm step-down (same rule as ensemble.holm_bonferroni_correction)."""
    from credit_risk.models.ensemble import holm_bonferroni_correction

    return holm_bonferroni_correction(p_values, alpha)


def confirmatory_family(y: np.ndarray, streams: dict[str, np.ndarray]) -> dict[str, Any]:
    tests = {q: one_sided_delong(y, streams[a], streams[b], margin) | {"model": a, "reference": b} for q, (a, b, margin) in CONFIRMATORY.items()}
    adj = holm({q: t["p_one_sided"] for q, t in tests.items()})
    return {q: t | {"p_holm": adj[q]["p_adj"], "reject_h0": adj[q]["reject"]} for q, t in tests.items()} | {"family_size": len(tests), "alpha": ALPHA}


# ---------------------------------------------------------------------------------------------------------------------
# paired stratified bootstrap of PR-AUC (weights instead of re-sorting: one sort per score vector)
# ---------------------------------------------------------------------------------------------------------------------
def _ap_prep(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-np.asarray(s, dtype=float), kind="stable")
    ss = np.asarray(s, dtype=float)[order]
    last_of_tie = np.r_[ss[1:] != ss[:-1], True]  # thresholds = distinct scores, ties close together
    return order, np.asarray(y)[order].astype(float), np.flatnonzero(last_of_tie)


def _weighted_ap(order: np.ndarray, y_sorted: np.ndarray, ends: np.ndarray, w: np.ndarray) -> float:
    """sklearn average_precision_score with sample weights: sum_k (R_k - R_{k-1}) P_k over the distinct thresholds."""
    ws = w[order]
    tp = np.cumsum(ws * y_sorted)[ends]
    fp = np.cumsum(ws * (1.0 - y_sorted))[ends]
    if tp[-1] <= 0:
        return float("nan")
    precision = tp / np.maximum(tp + fp, 1e-300)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def pr_auc_paired_bootstrap(y: np.ndarray, score_new: np.ndarray, score_ref: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    """dPR-AUC = AP(new) - AP(ref) with the same resampled cases for both scores; positives and negatives resampled separately."""
    y = np.asarray(y).astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("bootstrap needs both classes")
    prep_new, prep_ref = _ap_prep(y, score_new), _ap_prep(y, score_ref)
    ones = np.ones(len(y))
    point = _weighted_ap(*prep_new, ones) - _weighted_ap(*prep_ref, ones)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        w = np.zeros(len(y))
        w[pos] = rng.multinomial(len(pos), np.full(len(pos), 1.0 / len(pos)))
        w[neg] = rng.multinomial(len(neg), np.full(len(neg), 1.0 / len(neg)))
        diffs[b] = _weighted_ap(*prep_new, w) - _weighted_ap(*prep_ref, w)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta_pr_auc": float(point), "ci_95_low": float(lo), "ci_95_high": float(hi), "n_boot": n_boot, "seed": seed}


def q2_business_gate(y: np.ndarray, score_sr: np.ndarray, score_v5: np.ndarray, monotonicity_violations: int,
                     n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    boot = pr_auc_paired_bootstrap(y, score_sr, score_v5, n_boot, seed)
    pr_ok = boot["ci_95_low"] >= PR_AUC_MARGIN
    return {"pr_auc": boot, "pr_auc_pass": bool(pr_ok), "monotonicity_violations": int(monotonicity_violations),
            "monotonicity_pass": monotonicity_violations == 0, "pass": bool(pr_ok and monotonicity_violations == 0)}


# ---------------------------------------------------------------------------------------------------------------------
# frozen intercept shift (M6), mature months, sensitivity subset, calibration block
# ---------------------------------------------------------------------------------------------------------------------
def apply_shift(p: np.ndarray, b: float) -> np.ndarray:
    """ProbabilityCalibrator(method='shift') with a frozen b (A = 1): sigmoid(logit(p) + b), clipped to [1e-6, 1 - 1e-6]."""
    from credit_risk.models.calibration import ProbabilityCalibrator

    return ProbabilityCalibrator.from_dict({"method": "shift", "b": float(b)}).predict_proba(p)


def load_val_shifts(repo_root: Path = C.REPO_ROOT) -> dict[str, float]:
    data = json.loads((Path(repo_root) / C.VAL_SHIFTS).read_text(encoding="utf-8"))
    if set(data["shifts"]) != set(C.STREAMS) or data["fit_split"] != "VALIDATION":
        raise ValueError(f"{C.VAL_SHIFTS} must hold one VALIDATION shift per stream")
    return {k: float(v["b"]) for k, v in data["shifts"].items()}


def mature_months(dates: pd.Series | np.ndarray, min_rows: int = MATURE_MIN_ROWS) -> list[str]:
    """Calendar months (YYYY-MM) with at least `min_rows` cases: the monthly / weekly breakdowns use only these."""
    counts = pd.Series(pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m")).value_counts()
    return sorted(counts[counts >= min_rows].index.tolist())


def sensitivity_mask(dates: pd.Series | np.ndarray, days: int = SENSITIVITY_DAYS) -> np.ndarray:
    """date_decision <= max(date_decision) - `days` days (drops the immature tail)."""
    d = pd.to_datetime(pd.Series(dates))
    return (d <= d.max() - pd.Timedelta(days=days)).to_numpy()


def calibration_summary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from credit_risk.models.calibration import evaluate_calibration_metrics

    return {k: float(v) for k, v in asdict(evaluate_calibration_metrics(np.asarray(y), np.asarray(p))).items()}


# ---------------------------------------------------------------------------------------------------------------------
# Phase 5B metric blocks (SPEC 3.3): ranking, weekly stability, thin-file groups, calibration + SLA, grey zone
# ---------------------------------------------------------------------------------------------------------------------
TOP_FRACTION = 0.10
THIN_FILE_GROUPS = ("BOTH", "ONLY_CBA", "ONLY_PREV", "NEITHER", "NO_HISTORY_TOTAL", "NO_GRAPH_NEIGHBORS")


def thin_file_masks(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    reg = meta["regime"].to_numpy()
    return {g: reg == g for g in THIN_FILE_GROUPS[:4]} | {"NO_HISTORY_TOTAL": meta["is_no_history_total"].to_numpy(bool),
                                                          "NO_GRAPH_NEIGHBORS": meta["is_no_graph_neighbors"].to_numpy(bool)}


def top_capture(y: np.ndarray, s: np.ndarray, fraction: float = TOP_FRACTION) -> float:
    """Share of all defaults among the ceil(fraction * n) highest scores (stable order)."""
    y = np.asarray(y)
    top = np.argsort(-np.asarray(s, dtype=float), kind="stable")[: int(np.ceil(fraction * len(y)))]
    return float(y[top].sum() / y.sum()) if y.sum() else float("nan")


def ranking_block(y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y)
    n_pos = int(y.sum())
    out: dict[str, Any] = {"n": len(y), "n_pos": n_pos, "evaluable": 0 < n_pos < len(y)}
    if out["evaluable"]:
        out |= {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)), "top10_capture": top_capture(y, s)}
    return out


def weekly_gini(y: np.ndarray, s: np.ndarray, week: np.ndarray, dates: Any, min_rows: int = MATURE_MIN_ROWS) -> dict[str, Any]:
    """Gini = 2 AUC - 1 per WEEK_NUM on the rows of the mature months; mean, OLS and Theil-Sen slope over the week index (E10 convention)."""
    from sklearn.metrics import roc_auc_score

    from credit_risk.models.e10_skew_fix_and_routing import slope_sensitivity

    months_ok = mature_months(dates, min_rows)
    keep = np.isin(pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m").to_numpy(), months_ok)
    y, s, week = np.asarray(y)[keep], np.asarray(s)[keep], np.asarray(week)[keep]
    weeks, gini = [], []
    for w in np.unique(week):
        m = week == w
        if 0 < y[m].sum() < m.sum():
            weeks.append(int(w))
            gini.append(float(2 * roc_auc_score(y[m], s[m]) - 1))
    slope = slope_sensitivity(np.array(gini))
    return {"mature_months": months_ok, "n_weeks": len(gini), "weeks": weeks, "gini": gini, "mean_gini": float(np.mean(gini)) if gini else None,
            "ols_slope": slope.get("ols_slope"), "theil_sen_slope": slope.get("theil_sen_slope")}


def calibration_block(y: np.ndarray, p: np.ndarray, sla_cut: float) -> dict[str, Any]:
    """LogLoss, Brier, ECE, mean PD vs empirical default rate, and the SLA (auto-approve bad rate <= 2%) at the frozen TRAIN_STOP cut-off."""
    from credit_risk.models.e10_skew_fix_and_routing import sla_audit

    return calibration_summary(y, p) | {"sla_2pct": sla_audit(np.asarray(y), np.asarray(p), sla_cut)}


def grey_zone_block(y: np.ndarray, p: np.ndarray, policy: dict[str, Any]) -> dict[str, Any]:
    """Share and bad rate of each routing zone at the frozen routing_policy_e10.json cut-offs (simulation only)."""
    y, p, out = np.asarray(y), np.asarray(p), {}
    for cap, z in policy["zones_by_capacity"].items():
        lo, hi = z["MAKER_CHECKER_REVIEW"]["pd_ge"], z["MAKER_CHECKER_REVIEW"]["pd_le"]
        if z["AUTO_APPROVE"]["pd_lt"] != lo or z["AUTO_REJECT"]["pd_gt"] != hi:
            raise ValueError(f"routing zones of {cap} do not tile the PD axis")
        zones = {"AUTO_APPROVE": p < lo, "MAKER_CHECKER_REVIEW": (p >= lo) & (p <= hi), "AUTO_REJECT": p > hi}
        out[cap] = {"pd_ge": lo, "pd_le": hi} | {k: {"n": int(m.sum()), "share": float(m.mean()), "bad_rate": float(y[m].mean()) if m.any() else None}
                                                 for k, m in zones.items()}
    return out


def subset_report(y: np.ndarray, streams: dict[str, np.ndarray], meta: pd.DataFrame, sla_cuts: dict[str, dict[str, float]],
                  shifts: dict[str, float], policy: dict[str, Any], monotonicity_violations: int, n_boot: int = N_BOOT,
                  min_rows: int = MATURE_MIN_ROWS) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    dates, week, groups = meta["date_decision"].to_numpy(), meta["WEEK_NUM"].to_numpy(), thin_file_masks(meta)
    out: dict[str, Any] = {
        "rows": len(y), "n_pos": int(y.sum()), "default_rate": float(y.mean()), "date_min": str(min(dates)), "date_max": str(max(dates)),
        "group_sizes": {g: int(m.sum()) for g, m in groups.items()},
        "confirmatory": confirmatory_family(y, streams),
        "q2_business_gate": q2_business_gate(y, streams["v5_sr11_7_clean_platt"], streams["v5_clean_platt"], monotonicity_violations, n_boot),
        "streams": {},
    }
    for s in C.STREAMS:
        p = np.asarray(streams[s], dtype=np.float64)
        out["streams"][s] = {
            "ranking": ranking_block(y, p), "weekly": weekly_gini(y, p, week, dates, min_rows),
            "thin_file": {g: ranking_block(y[m], p[m]) for g, m in groups.items()},
            "calibration_frozen": calibration_block(y, p, sla_cuts[s]["frozen"]),
            "calibration_shift": calibration_block(y, apply_shift(p, shifts[s]), sla_cuts[s]["shift"]) | {"b": shifts[s]},
        }
    src = next(s for s in C.STREAMS if s.endswith(policy["score_source"]))
    out["grey_zone"] = {"stream": src, "capacities": grey_zone_block(y, streams[src], policy)}
    return out


def final_report(y: np.ndarray, streams: dict[str, np.ndarray], meta: pd.DataFrame, sla_cuts: dict[str, dict[str, float]], shifts: dict[str, float],
                 policy: dict[str, Any], monotonicity_violations: int, n_boot: int = N_BOOT, min_rows: int = MATURE_MIN_ROWS) -> dict[str, Any]:
    """Primary (all labelled cases, confirmatory) and Sensitivity (date_decision <= max - 30 days, descriptive) reports."""
    keep = sensitivity_mask(meta["date_decision"])
    args = (sla_cuts, shifts, policy, monotonicity_violations, n_boot, min_rows)
    return {"primary": subset_report(y, streams, meta, *args),
            "sensitivity": subset_report(np.asarray(y)[keep], {k: np.asarray(v)[keep] for k, v in streams.items()}, meta.loc[keep].reset_index(drop=True), *args)
            | {"rule": f"date_decision <= max(date_decision) - {SENSITIVITY_DAYS} days", "role": "descriptive (not part of the Holm family)"}}


# ---------------------------------------------------------------------------------------------------------------------
# the single label entry point (M5)
# ---------------------------------------------------------------------------------------------------------------------
def verify_phase5a_manifest(manifest_path: Path, repo_root: Path = C.REPO_ROOT) -> dict[str, Any]:
    """Every file listed in the Phase 5A manifest still has its SHA-256, and the manifest itself is committed and unmodified in git."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for rel, sha in manifest["files"].items():
        if C.sha256_file(Path(repo_root) / rel) != sha:
            raise C.LockboxPerimeterError(f"{rel} changed after Phase 5A (SHA-256 mismatch)")
    rel_manifest = Path(manifest_path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    git = lambda *a: subprocess.run(["git", *a], cwd=repo_root, capture_output=True, text=True)  # noqa: E731
    if git("ls-files", "--error-unmatch", rel_manifest).returncode != 0 or git("status", "--porcelain", "--", rel_manifest).stdout.strip():
        raise C.LockboxPerimeterError(f"{rel_manifest} must be committed (and clean) before labels are read (Phase 5B)")
    return manifest


def load_lockbox_labels_phase_5b(split_name: str, case_ids: np.ndarray, *, silver_release_id: str, data_root: Path | str,
                                 phase5a_manifest: Path | None = None, decisions_path: Path | None = None,
                                 repo_root: Path = C.REPO_ROOT) -> np.ndarray:
    """Targets of `case_ids` (in that order) from the Silver base table of `split_name`.

    TRAIN_STOP / VALIDATION labels are research data (used here only to fit / check the frozen shifts). For any other split this is the
    one-shot reveal: DEC-FINAL-TEST-001 must be ACCEPTED and the committed Phase 5A manifest must still match every prediction file.
    """
    from credit_risk.silver.reader import read_silver_table
    from credit_risk.silver.storage import SilverStorageResolver

    split = C.authorize_split(split_name, silver_release_id, data_root, decisions_path)
    if split not in C.DRY_RUN_SPLITS:
        if phase5a_manifest is None:
            raise C.LockboxPerimeterError("Phase 5B needs the committed Phase 5A manifest")
        verify_phase5a_manifest(phase5a_manifest, repo_root)
    rel = read_silver_table("base", release_id=silver_release_id, allowed_internal_splits=[split], resolver=SilverStorageResolver(base_dir=data_root))
    labels = rel.project("case_id, target").df().set_index("case_id")["target"]
    ids = np.asarray(case_ids)
    if labels.index.duplicated().any() or not pd.Index(ids).isin(labels.index).all():
        raise RuntimeError(f"{split}: Silver base labels are duplicated or miss some scored cases")
    y = labels.reindex(ids).to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise RuntimeError(f"{split}: targets outside {{0, 1}}")
    return y.astype(np.int32)
