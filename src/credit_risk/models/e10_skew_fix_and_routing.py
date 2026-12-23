"""E10 (SPEC-E10-SKEW-FIX-AND-ROUTING-V1): train-serve embedding skew fix, gated logit stacker and Maker-Checker routing statistics.

Pure NumPy / SciPy / scikit-learn helpers; the runner is `scripts/experiments/run_e10_skew_fix_and_routing.py`. Every number this module produces on
VALIDATION is POST-PROBE / EXPLORATORY (plan section 0). Fitting (stackers, Mondrian calibration, SLA thresholds) uses TRAIN_STOP only.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import beta as beta_dist
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

SPEC_ID = "SPEC-E10-SKEW-FIX-AND-ROUTING-V1"
MODEL_ID = "CR_E10_SKEW_FIX_ROUTING"
# the 11 E08 supervised columns that TRAIN_FIT gets out-of-fold and TRAIN_STOP / VALIDATION get as a 5-fold mean (hetero_gnn_e08.aggregate_sup_outputs)
AVERAGED_SUP_COLS = ["e08_gnn_oof_logit", "e08_gnn_emb_0", "e08_gnn_emb_1", "e08_gnn_emb_2", "e08_gnn_emb_3", "e08_gnn_prev_logit", "e08_gnn_cba_logit",
                     "e08_gnn_cross_logit_diff", "e08_gnn_cross_cos_sim", "e08_gnn_cba_att_max", "e08_gnn_prev_att_max"]
SKEWED_E08_COLS = ["e08_gnn_emb_0", "e08_gnn_emb_1", "e08_gnn_emb_2", "e08_gnn_emb_3", "e08_gnn_cross_cos_sim"]
CLEAN_SUP_COLS = [c for c in AVERAGED_SUP_COLS if c not in SKEWED_E08_COLS]
SKEW_PSI_MIN, SKEW_STD_RATIO_MIN = 1.0, 2.0  # observed: skewed PSI 3.8-8.3 / ratio 2.9-10.1, clean PSI <= 0.11 / ratio 0.98-1.11
REGIMES = ("BOTH", "ONLY_CBA", "ONLY_PREV", "NEITHER")
GATED_C = 0.3
PROB_EPS = 1e-6
MATURE_BEFORE, MATURE_MONTH_MIN_ROWS = "2020-04-01", 10_000  # identical to run_e06_e07_sequence.weekly_setup (H3b mask)
SLA_BAD_RATE = 0.02
POLICY_TOKENS = ("routing_policy_e10", "e10_routing", "e10_skew_fix_and_routing")


# ---------------------------------------------------------------------------------------------------------------------
# AC-E10-01: fail-closed SHA-256 pins
# ---------------------------------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pins(root: Path, pins: dict[str, str]) -> list[dict[str, str]]:
    """Raises RuntimeError on the first missing file or byte-level mismatch; returns the verified inventory."""
    out = []
    for rel, expected in pins.items():
        path = Path(root) / rel
        if not path.is_file():
            raise RuntimeError(f"pinned input missing: {rel}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"{rel}: SHA-256 {actual} != pinned {expected}")
        out.append({"path": rel, "sha256": actual})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# AC-E10-02: label-free skew audit
# ---------------------------------------------------------------------------------------------------------------------
def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population stability index on the non-NaN values, decile edges taken from `ref`."""
    a, b = np.asarray(ref, float), np.asarray(cur, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    pa = np.bincount(np.searchsorted(edges, a), minlength=len(edges) + 1) / len(a) + 1e-4
    pb = np.bincount(np.searchsorted(edges, b), minlength=len(edges) + 1) / len(b) + 1e-4
    return float(((pa - pb) * np.log(pa / pb)).sum())


def skew_audit(tf: pd.DataFrame, ts: pd.DataFrame, va: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for c in cols:
        a, b, v = (np.asarray(d[c], float) for d in (tf, ts, va))
        sd_b = float(np.nanstd(b))
        out[c] = {"psi_tf_ts": psi(a, b), "psi_ts_val": psi(b, v), "std_ratio_tf_ts": float(np.nanstd(a) / sd_b) if sd_b > 0 else float("inf")}
    return out


def select_skewed(audit: dict[str, dict[str, float]]) -> list[str]:
    """A column is skewed when BOTH its TRAIN_FIT->TRAIN_STOP PSI and its std collapse exceed the thresholds (no label is used)."""
    return [c for c, a in audit.items() if a["psi_tf_ts"] > SKEW_PSI_MIN and a["std_ratio_tf_ts"] > SKEW_STD_RATIO_MIN]


# ---------------------------------------------------------------------------------------------------------------------
# AC-E10-03: gated logistic stacker (20 parameters)
# ---------------------------------------------------------------------------------------------------------------------
def safe_logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, np.float64), PROB_EPS, 1.0 - PROB_EPS)
    return np.log(q / (1.0 - q))


def regime_of(k_prev: np.ndarray, k_cba: np.ndarray) -> np.ndarray:
    kp, kc = np.asarray(k_prev) > 0, np.asarray(k_cba) > 0
    return np.select([kp & kc, ~kp & kc, kp & ~kc], ["BOTH", "ONLY_CBA", "ONLY_PREV"], "NEITHER")


def gated_design(p_gbdt: np.ndarray, p_tabm: np.ndarray, p_gnn: np.ndarray, regime: np.ndarray) -> np.ndarray:
    """19 columns: 3 logits + 4 context (3 regime one-hots, BOTH = base; |l_gbdt - l_tabm|) + 12 logit x context interactions."""
    L = np.column_stack([safe_logit(p_gbdt), safe_logit(p_tabm), safe_logit(p_gnn)])
    reg = np.asarray(regime)
    ctx = np.column_stack([(reg == r).astype(np.float64) for r in REGIMES[1:]] + [np.abs(L[:, 0] - L[:, 1])])
    return np.column_stack([L, ctx] + [L[:, [i]] * ctx for i in range(3)])


DESIGN_NAMES = (["l_gbdt", "l_tabm", "l_gnn", "is_only_cba", "is_only_prev", "is_neither", "disagreement"]
                + [f"{l}*{c}" for l in ("l_gbdt", "l_tabm", "l_gnn") for c in ("is_only_cba", "is_only_prev", "is_neither", "disagreement")])


class GatedLRStacker:
    """z-score (TRAIN_STOP statistics) + L2 logistic regression, C = 0.3. Inference is plain NumPy from JSON parameters (no pickle)."""

    def __init__(self, c: float = GATED_C) -> None:
        self.c = c
        self.params: dict[str, Any] = {}

    def fit(self, design: np.ndarray, y: np.ndarray) -> "GatedLRStacker":
        mu, sd = design.mean(0), design.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        lr = LogisticRegression(C=self.c, solver="lbfgs", max_iter=1000).fit((design - mu) / sd, y)  # default penalty = L2
        self.params = {"feature_names": DESIGN_NAMES, "mean": mu.tolist(), "std": sd.tolist(), "coef": lr.coef_[0].tolist(),
                       "intercept": float(lr.intercept_[0]), "C": self.c, "n_params": int(lr.coef_.size + 1)}
        return self

    def predict_proba(self, design: np.ndarray) -> np.ndarray:
        p = self.params
        z = (design - np.asarray(p["mean"])) / np.asarray(p["std"])
        return np.clip(expit(p["intercept"] + z @ np.asarray(p["coef"])), PROB_EPS, 1.0 - PROB_EPS)


# ---------------------------------------------------------------------------------------------------------------------
# AC-E10-04: mature mask, equal-capacity routing, Mondrian conformal, SLA with Clopper-Pearson
# ---------------------------------------------------------------------------------------------------------------------
def mature_mask(dates: Any, min_month_rows: int = MATURE_MONTH_MIN_ROWS) -> np.ndarray:
    dt = pd.to_datetime(pd.Series(np.asarray(dates)))
    month = dt.dt.strftime("%Y-%m")
    return ((dt < pd.Timestamp(MATURE_BEFORE)) & (month.map(month.value_counts()) >= min_month_rows)).to_numpy()


def route_top(signal: np.ndarray, capacity: float) -> np.ndarray:
    """Routes EXACTLY round(capacity * n) cases with the highest signal (stable tie-break), so every router has the same manual workload."""
    s = np.asarray(signal, float)
    k = int(round(capacity * len(s)))
    routed = np.zeros(len(s), bool)
    routed[np.argsort(-s, kind="stable")[:k]] = True
    return routed


def mondrian_min_p(cal_score: np.ndarray, cal_y: np.ndarray, cal_regime: np.ndarray, score: np.ndarray, regime: np.ndarray) -> np.ndarray:
    """Label- and regime-conditional conformal p-values; min(p0, p1) is high when both labels stay plausible (= uncertain)."""
    out = np.full(len(score), np.nan)
    for r in REGIMES:
        m = np.asarray(regime) == r
        if not m.any():
            continue
        c = np.asarray(cal_regime) == r
        pos, neg = np.sort(cal_score[c & (cal_y == 1)]), np.sort(cal_score[c & (cal_y == 0)])
        s = score[m]
        p1 = (np.searchsorted(pos, s, "right") + 1) / (len(pos) + 1)
        p0 = (len(neg) - np.searchsorted(neg, s, "left") + 1) / (len(neg) + 1)
        out[m] = np.minimum(p0, p1)
    return out


def _auc(y: np.ndarray, s: np.ndarray) -> float | None:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def router_metrics(y: np.ndarray, p: np.ndarray, routed: np.ndarray, tau_reject: float) -> dict[str, Any]:
    keep = ~routed
    approve = keep & (p < tau_reject)
    wrong = (p >= tau_reject) != (y == 1)
    return {"routed": int(routed.sum()), "routed_pct": float(routed.mean()), "auto_roc_auc": _auc(y[keep], p[keep]),
            "wrong_decision_rate": float(wrong[keep].mean()), "auto_approve_bad_rate": float(y[approve].mean()) if approve.any() else None,
            "auto_approved_pct": float(approve.mean()), "routed_bad_rate": float(y[routed].mean()) if routed.any() else None}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def sla_threshold(score: np.ndarray, y: np.ndarray, target: float = SLA_BAD_RATE) -> float:
    """Largest PD cut-off whose auto-approved set (score <= cut-off) has an empirical bad rate <= target; -inf when none."""
    o = np.argsort(score, kind="stable")
    s, yy = np.asarray(score)[o], np.asarray(y)[o]
    rate = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    ok = np.flatnonzero(rate <= target)
    return float(s[ok[-1]]) if len(ok) else float("-inf")


def sla_audit(y: np.ndarray, score: np.ndarray, cut: float) -> dict[str, Any]:
    a = score <= cut
    k, n = int(y[a].sum()), int(a.sum())
    lo, hi = clopper_pearson(k, n)
    return {"threshold": cut, "n_approved": n, "approved_pct": float(a.mean()) if len(a) else None, "bad": k, "bad_rate": k / n if n else None,
            "ci95_low": lo, "ci95_high": hi, "violation": bool(n and lo > SLA_BAD_RATE)}


# ---------------------------------------------------------------------------------------------------------------------
# H3c epistemic tests, H4 slope sensitivity
# ---------------------------------------------------------------------------------------------------------------------
def _ll(x: np.ndarray, y: np.ndarray) -> float:
    lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=5000).fit(x, y)  # unpenalised
    return float(log_loss(y, lr.predict_proba(x)[:, 1], labels=[0, 1]) * len(y))


def epistemic_tests(y: np.ndarray, p: np.ndarray, dis: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, Any]:
    dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
    excess = (y - p) ** 2 - p * (1 - p)
    table = []
    for d in range(10):
        m = dec == d
        hi = m & (dis >= np.median(dis[m]))
        lo = m & ~hi
        table.append({"pd_decile": d, "n_hi": int(hi.sum()), "n_lo": int(lo.sum()), "pred_hi": float(p[hi].mean()), "obs_hi": float(y[hi].mean()),
                      "pred_lo": float(p[lo].mean()), "obs_lo": float(y[lo].mean()), "excess_brier_hi": float(excess[hi].mean()), "excess_brier_lo": float(excess[lo].mean())})
    base = np.column_stack([safe_logit(p), pd.get_dummies(dec, drop_first=True).to_numpy(float)])
    z = ((dis - dis.mean()) / (dis.std() or 1.0))[:, None]
    dev = 2.0 * (_ll(base, y) - _ll(np.column_stack([base, z]), y))
    ood = {}
    for g, m in groups.items():
        ood[g] = {"n": int(m.sum()), "auroc_disagreement": _auc(m.astype(int), dis), "pred_mean": float(p[m].mean()) if m.any() else None,
                  "obs_rate": float(y[m].mean()) if m.any() else None}
    return {"decile_table": table, "deciles_hi_excess_gt_lo": int(sum(t["excess_brier_hi"] > t["excess_brier_lo"] for t in table)),
            "lr_deviance": float(dev), "lr_p_value": float(chi2.sf(max(dev, 0.0), 1)), "chi2_1_crit": 3.841, "ood": ood}


def slope_sensitivity(gini: np.ndarray) -> dict[str, Any]:
    g = np.asarray(gini, float)
    if len(g) < 3:
        return {"n_weeks": int(len(g))}
    x = np.arange(len(g), dtype=float)
    loo = [float(np.polyfit(np.delete(x, i), np.delete(g, i), 1)[0]) for i in range(len(g))]
    pairs = [(g[j] - g[i]) / (j - i) for i in range(len(g)) for j in range(i + 1, len(g))]
    return {"n_weeks": int(len(g)), "ols_slope": float(np.polyfit(x, g, 1)[0]), "theil_sen_slope": float(np.median(pairs)),
            "slope_without_week0": float(np.polyfit(x[1:], g[1:], 1)[0]), "lowo_min": min(loo), "lowo_max": max(loo), "week0_gini": float(g[0])}


# ---------------------------------------------------------------------------------------------------------------------
# AC-E10-06: routing policy artifact + G12 isolation
# ---------------------------------------------------------------------------------------------------------------------
def build_routing_policy(score_source: str, tau_reject: float, half_widths: dict[str, float], simulation: Any) -> dict[str, Any]:
    zones = {}
    for cap, d in half_widths.items():
        zones[cap] = {"AUTO_APPROVE": {"pd_lt": max(tau_reject - d, 0.0)}, "MAKER_CHECKER_REVIEW": {"pd_ge": max(tau_reject - d, 0.0), "pd_le": tau_reject + d},
                      "AUTO_REJECT": {"pd_gt": tau_reject + d}}
    return {"status": "SIMULATION_ONLY", "score_source": score_source, "model_id": MODEL_ID, "serving_api_bound": False, "spec_id": SPEC_ID,
            "router": "grey_zone_pd", "tau_reject": tau_reject, "tau_reject_rule": "top-10% PD quantile of the score on TRAIN_STOP",
            "half_width_rule": "label-free |PD - tau_reject| quantile on mature VALIDATION at the stated manual capacity", "zones_by_capacity": zones,
            "simulation": simulation, "note": "POST-PROBE / EXPLORATORY; credit_risk.api must not read this file before a promotion DEC (G12)."}


def find_policy_consumers(api_dir: Path) -> list[str]:
    """G12: any credit_risk.api source that references the E10 routing artifact or module."""
    return sorted(str(p) for p in Path(api_dir).rglob("*.py") if any(t in p.read_text(encoding="utf-8", errors="ignore") for t in POLICY_TOKENS))
