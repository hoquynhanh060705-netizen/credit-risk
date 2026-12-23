"""TASK 04 (SPEC-TASK04-DECISION-THRESHOLD-V4): decision thresholds and cost scenarios on STORED predictions.

Pure functions of (labels, stored scores, assumed cost parameters). Nothing here fits, refits or scores a model.
POST-LOCKBOX EXPLORATORY, authority DEC-EXP-015; no threshold computed here is a policy threshold.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d

from credit_risk.evaluation import fundamentals_diagnostics as F
from credit_risk.evaluation import multimodel_diagnostics as D

APPROVE, REVIEW, DECLINE, EXCLUDED = 0, 1, 2, -1
TIE_TOL = 1e-12
MICRO = 1_000_000  # utilities per unit amount in integer micro-units, so ties and regret are exact


@dataclass(frozen=True)
class Scenario:
    m: float      # margin on a good case
    lgd: float
    rho: float    # share of bad cases a review catches
    phi: float    # share of good cases a review wrongly declines
    kappa: float  # review cost per unit amount


# ================================================================ §6.3 utilities and closed-form thresholds
def utilities(p: np.ndarray, s: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """(U_A, U_R) per unit amount; U_D = 0."""
    p = np.asarray(p, dtype=np.float64)
    ua = (1 - p) * s.m - p * s.lgd
    ur = (1 - p) * (1 - s.phi) * s.m - p * (1 - s.rho) * s.lgd - s.kappa
    return ua, ur


def review_gain(p: np.ndarray, s: Scenario) -> np.ndarray:
    ua, ur = utilities(p, s)
    return ur - np.maximum(ua, 0.0)


def argmax_actions(p: np.ndarray, s: Scenario, tol: float = TIE_TOL) -> np.ndarray:
    """argmax(U_A, U_R, U_D) with the registered tie order D > R > A (§6.0)."""
    ua, ur = utilities(p, s)
    best = np.maximum(np.maximum(ua, ur), 0.0)
    return np.where(0.0 >= best - tol, DECLINE, np.where(ur >= best - tol, REVIEW, APPROVE)).astype(np.int8)


def bayes_thresholds(s: Scenario) -> dict[str, Any]:
    t_star = s.m / (s.m + s.lgd)
    t_ar = (s.phi * s.m + s.kappa) / (s.phi * s.m + s.rho * s.lgd)
    t_rd = ((1 - s.phi) * s.m - s.kappa) / ((1 - s.phi) * s.m + (1 - s.rho) * s.lgd)
    lo, hi = max(t_ar, 0.0), min(t_rd, 1.0)
    return {"t_star": t_star, "t_ar": t_ar, "t_rd": t_rd, "lo": lo, "hi": hi, "reason": "EMPTY_BAND" if lo >= hi else None}


def implied_cost_ratio(t: float) -> float:
    """C_FN / C_FP for which `decline iff p >= t` is the binary Bayes rule."""
    if not 0.0 < t < 1.0:
        raise ValueError(f"threshold must be in (0, 1): {t}")
    return (1 - t) / t


def implied_margin(t: float, lgd: float) -> float:
    return lgd / implied_cost_ratio(t)


def apply_thresholds(p: np.ndarray, tau_a: float, tau_d: float) -> np.ndarray:
    """approve iff p < tau_a; decline iff p >= tau_d; review otherwise (same '<' rule as the serving tiers)."""
    p = np.asarray(p)
    return np.where(p < tau_a, APPROVE, np.where(p >= tau_d, DECLINE, REVIEW)).astype(np.int8)


def three_action_policy(p: np.ndarray, s: Scenario) -> np.ndarray:
    """Unconstrained closed form; an empty review band degenerates to the binary rule at t*."""
    t = bayes_thresholds(s)
    if t["reason"]:
        return apply_thresholds(p, t["t_star"], t["t_star"])
    return apply_thresholds(p, t["lo"], t["hi"])


def check_points(s: Scenario) -> np.ndarray:
    """AC-5(a): 0, 1, every intersection inside [0, 1] and +-1e-9 around it, midpoints between consecutive ones."""
    t = bayes_thresholds(s)
    inside = sorted({x for x in (t["t_star"], t["t_ar"], t["t_rd"]) if 0.0 <= x <= 1.0})
    edges = [0.0, *inside, 1.0]
    pts = set(edges) | {(a + b) / 2 for a, b in zip(edges, edges[1:])}
    pts |= {min(max(x + d, 0.0), 1.0) for x in inside for d in (-1e-9, 1e-9)}
    return np.array(sorted(pts))


# ================================================================ tie groups
@dataclass(frozen=True)
class Groups:
    """Cases collapsed by identical score: `values` ascending, `n` cases and `bad` defaults per value."""

    values: np.ndarray
    n: np.ndarray
    bad: np.ndarray

    @cached_property
    def cn(self) -> np.ndarray:  # cases below boundary k, k = 0..G
        return np.concatenate([[0], np.cumsum(self.n)]).astype(np.int64)

    @cached_property
    def cb(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.bad)]).astype(np.int64)

    @property
    def total(self) -> int:
        return int(self.cn[-1])

    def index(self, tau: float) -> int:
        """Number of groups strictly below tau."""
        return int(np.searchsorted(self.values, tau, side="left"))

    def tau(self, k: int) -> float:
        return float(self.values[k]) if k < len(self.values) else math.inf


def make_groups(p: np.ndarray, y: np.ndarray) -> Groups:
    values, inv = np.unique(np.asarray(p, dtype=np.float64), return_inverse=True)
    n = np.bincount(inv, minlength=len(values)).astype(np.int64)
    bad = np.bincount(inv, weights=np.asarray(y, dtype=np.float64), minlength=len(values)).astype(np.int64)
    return Groups(values, n, bad)


# ================================================================ §6.3 analytic policy under capacity
def capacity_allocate_groups(g: Groups, s: Scenario, capacity: int) -> dict[str, Any]:
    """Review whole tie groups of the band by decreasing review gain until the first group that no longer fits."""
    t = bayes_thresholds(s)
    k_star = g.index(t["t_star"])

    def result(i: int, j: int, reason: str | None, shadow: float | None, next_n: int | None) -> dict[str, Any]:
        return {"i": i, "j": j, "tau_a": g.tau(i), "tau_d": g.tau(j), "n_review": int(g.cn[j] - g.cn[i]), "reason": reason,
                "shadow_price": shadow, "next_group_n": next_n}

    if t["reason"]:
        return result(k_star, k_star, "EMPTY_BAND", None, None)
    lo, hi = g.index(t["lo"]), g.index(t["hi"])
    if g.cn[hi] == g.cn[lo]:
        return result(k_star, k_star, "NO_ELIGIBLE_CASES", None, None)
    values = g.values[lo:hi]
    gain = review_gain(values, s)
    order = np.lexsort((values, -gain))  # gain desc, then smaller p
    cum = np.cumsum(g.n[lo:hi][order])
    taken = int(np.searchsorted(cum, capacity, side="right"))
    next_n = int(g.n[lo:hi][order][taken]) if taken < len(order) else None
    if taken == 0:
        return result(k_star, k_star, "CAPACITY_BELOW_FIRST_GROUP", None, next_n)
    chosen = order[:taken]
    i, j = lo + int(chosen.min()), lo + int(chosen.max()) + 1
    if j - i != taken:
        raise AssertionError("review set is not a contiguous run of tie groups")
    return result(i, j, None, float(gain[order[taken - 1]]), next_n)


def check_capacity_allocation(g: Groups, s: Scenario, capacity: int, a: dict[str, Any]) -> bool:
    """AC-6(b), checked independently of how the allocation was built."""
    t = bayes_thresholds(s)
    i, j = a["i"], a["j"]
    n_review = int(g.cn[j] - g.cn[i])
    eligible = np.zeros(len(g.values), dtype=bool) if t["reason"] else (g.values >= t["lo"]) & (g.values < t["hi"])
    idx = np.flatnonzero(eligible)
    gain = review_gain(g.values[idx], s)
    if n_review != a["n_review"] or n_review > capacity:
        return False
    if n_review:
        inside = (idx >= i) & (idx < j)
        if int(inside.sum()) != j - i:  # every reviewed group is in the band, and groups are whole by construction
            return False
        first = idx[np.lexsort((g.values[idx], -gain))[0]]
        if not i <= first < j:
            return False
        if inside.all():
            return True
        rest = idx[~inside]
        nxt = rest[np.lexsort((g.values[rest], -review_gain(g.values[rest], s)))[0]]
        return bool(n_review + g.n[nxt] > capacity and gain[~inside].max() <= gain[inside].min() + TIE_TOL)
    if a["reason"] == "EMPTY_BAND":
        ok = t["reason"] == "EMPTY_BAND"
    elif a["reason"] == "NO_ELIGIBLE_CASES":
        ok = t["reason"] is None and len(idx) == 0
    elif a["reason"] == "CAPACITY_BELOW_FIRST_GROUP":
        ok = len(idx) > 0 and g.n[idx[np.lexsort((g.values[idx], -gain))[0]]] > capacity
    else:
        ok = False
    k_star = g.index(t["t_star"])  # binary at t*: approve iff p < t*, decline iff p >= t*
    return bool(ok and i == j == k_star and a["tau_a"] == a["tau_d"] == g.tau(k_star) and a["shadow_price"] is None)


# ================================================================ realised utility, hindsight, regret
def _unit_micro(s: Scenario) -> tuple[int, int, int, int]:
    """(approve good, approve bad, review good, review bad) in micro-units."""
    return (round(s.m * MICRO), -round(s.lgd * MICRO), round(((1 - s.phi) * s.m - s.kappa) * MICRO),
            round((-(1 - s.rho) * s.lgd - s.kappa) * MICRO))


def _cumulative(g: Groups, s: Scenario) -> tuple[np.ndarray, np.ndarray]:
    ag, ab, rg, rb = _unit_micro(s)
    good = g.cn - g.cb
    return ag * good + ab * g.cb, rg * good + rb * g.cb


def utility_micro(g: Groups, s: Scenario, i: int, j: int) -> int:
    """Realised utility of: approve groups [0, i), review [i, j), decline the rest."""
    sa, sr = _cumulative(g, s)
    return int(sa[i] + sr[j] - sr[i])


def realized_utility(actions: np.ndarray, y: np.ndarray, s: Scenario, amount: np.ndarray | None = None, c_abs: float | None = None) -> float:
    """Variant N (per unit amount) or, with `amount`, variant W (amount proxy, absolute review cost `c_abs`)."""
    actions, y = np.asarray(actions), np.asarray(y)
    if amount is None:
        ag, ab, rg, rb = _unit_micro(s)
        total = sum(int(((actions == a) & (y == k)).sum()) * u for a, k, u in ((APPROVE, 0, ag), (APPROVE, 1, ab), (REVIEW, 0, rg), (REVIEW, 1, rb)))
        return total / MICRO
    a_ = np.where(actions == EXCLUDED, 0.0, np.asarray(amount, dtype=np.float64))
    approve = np.where(y == 1, -s.lgd, s.m) * a_
    review = np.where(y == 1, -(1 - s.rho) * s.lgd, (1 - s.phi) * s.m) * a_ - float(c_abs)
    return float(np.sum(approve[actions == APPROVE]) + np.sum(review[actions == REVIEW]))


def hindsight_policy(g: Groups, s: Scenario, capacity: int) -> dict[str, Any]:
    """Exact argmax of realised utility over two-threshold policies on p with review count <= capacity (uses y: a bound).

    Ties: smallest review start, then smallest review end. O(n) per scenario via a sliding-window maximum.
    """
    sa, sr = _cumulative(g, s)
    cap = min(int(capacity), g.total)
    h_boundary = (sa - sr).astype(np.float64)  # integers well below 2**53: exact
    h = np.full(g.total + 1, -np.inf)
    h[g.cn] = h_boundary
    window = maximum_filter1d(h, size=cap + 1, origin=cap // 2, mode="constant", cval=-np.inf)  # max over [x - cap, x]
    best_i = window[g.cn]
    total = sr + best_i
    best = total.max()
    pairs = []
    for j in np.flatnonzero(total == best):
        lo = int(np.searchsorted(g.cn, g.cn[j] - cap, side="left"))
        i = lo + int(np.argmax(h_boundary[lo:j + 1] == best_i[j]))
        pairs.append((i, int(j)))
    i, j = min(pairs)
    return {"i": i, "j": j, "tau_a": g.tau(i), "tau_d": g.tau(j), "n_review": int(g.cn[j] - g.cn[i]), "utility_micro": int(best)}


def regret(g: Groups, s: Scenario, capacity: int, i: int, j: int, best_micro: int) -> dict[str, Any]:
    """Regret only for a policy that respects the same capacity; otherwise report the overload instead."""
    n_review = int(g.cn[j] - g.cn[i])
    u = utility_micro(g, s, i, j)
    over = max(0, n_review - int(capacity))
    if over:
        return {"n_review": n_review, "utility": u / MICRO, "overload": over, "regret": None, "regret_per_case": None,
                "regret_relative": None, "reason_code": "INFEASIBLE_OVERLOAD"}
    value = (best_micro - u) / MICRO
    return {"n_review": n_review, "utility": u / MICRO, "overload": 0, "regret": value, "regret_per_case": value / g.total,
            "regret_relative": (best_micro - u) / abs(best_micro) if best_micro else None,
            "reason_code": None if best_micro else "ZERO_REFERENCE"}


# ================================================================ variant W (amount proxy)
def amount_validity(amount: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    a = np.asarray(amount, dtype=np.float64)
    finite = np.isfinite(a)
    counts = {"NULL": int(np.isnan(a).sum()), "NON_FINITE": int(np.isinf(a).sum()), "NON_POSITIVE": int((finite & (a <= 0)).sum())}
    return finite & (a > 0), counts


def capacity_allocate_weighted(p: np.ndarray, amount: np.ndarray, case_id: np.ndarray, s: Scenario, c_abs: float, k: Fraction) -> dict[str, Any]:
    """Variant W: capacity counts cases among valid amounts; per-case money gain a_i * gain(kappa=0) - c; ties p, then case_id."""
    p = np.asarray(p, dtype=np.float64)
    valid, counts = amount_validity(amount)
    n_valid = int(valid.sum())
    capacity = math.floor(k * n_valid)
    a_ = np.where(valid, np.asarray(amount, dtype=np.float64), 0.0)
    free = Scenario(s.m, s.lgd, s.rho, s.phi, 0.0)
    gain = a_ * review_gain(p, free) - c_abs
    eligible = np.flatnonzero(valid & (gain > 0))
    order = eligible[np.lexsort((np.asarray(case_id)[eligible], p[eligible], -gain[eligible]))]
    t_star = bayes_thresholds(s)["t_star"]
    actions = np.where(valid, apply_thresholds(p, t_star, t_star), EXCLUDED).astype(np.int8)
    actions[order[:capacity]] = REVIEW
    return {"actions": actions, "capacity": capacity, "n_review": int(min(capacity, len(order))), "n_valid": n_valid, "invalid_counts": counts}


# ================================================================ §6.2 statistical criteria
def binary_metrics(g: Groups, tau: float) -> dict[str, Any]:
    """Approve iff p < tau; 'positive' = p >= tau."""
    k = g.index(tau)
    approved, bad_approved = int(g.cn[k]), int(g.cb[k])
    pos = int(g.cb[-1])
    neg = g.total - pos
    tp = pos - bad_approved
    fp = neg - (approved - bad_approved)
    tpr = tp / pos if pos else None
    fpr = fp / neg if neg else None
    return {"n": g.total, "n_approved": approved, "bad_approved": bad_approved, "approval_rate": approved / g.total,
            "bad_rate_approved": bad_approved / approved if approved else None, "tpr": tpr, "fpr": fpr,
            "youden_j": None if tpr is None or fpr is None else tpr - fpr, "f1": 2 * tp / (tp + fp + pos) if pos else None}


def select_threshold(g: Groups, criterion: str, param: Fraction | None = None) -> dict[str, Any]:
    """Threshold from T = observed values + {inf}. `tau_apply` is the number to use; `tau` is None when it is not a finite value."""
    pos = int(g.cb[-1])
    neg = g.total - pos
    tp = pos - g.cb
    fp = neg - (g.cn - g.cb)
    extra: dict[str, Any] = {}
    if criterion == "youden":
        k = int(np.argmax(tp * neg - fp * pos))  # exact integers; argmax keeps the smallest tau
    elif criterion == "f1":
        k = int(np.argmax(2 * tp / (tp + fp + pos)))
    elif criterion == "sla":
        feasible = np.flatnonzero((g.cn >= 1) & (g.cb * param.denominator <= param.numerator * g.cn))
        if not len(feasible):
            return {"tau": None, "tau_apply": None, "reason_code": "SLA_INFEASIBLE"}
        k = int(feasible[-1])  # b(t) is not monotone: the largest feasible threshold overall
    elif criterion == "approval_rate":
        rank = math.ceil(param * g.total)  # q = inf{t : F(t) >= r} = p_(ceil(r n)); Fraction avoids float ceil error
        group = int(np.searchsorted(g.cn[1:], rank, side="left"))
        k = group + 1
        extra = {"quantile": float(g.values[group]), "n_tied_at_cutoff": int(g.n[group]), "realized_rate": int(g.cn[k]) / g.total}
    else:
        raise ValueError(f"unknown criterion: {criterion}")
    tau = g.tau(k)
    finite = math.isfinite(tau)
    return {"tau": tau if finite else None, "tau_apply": tau, "reason_code": None if finite else "APPROVE_ALL", **extra}


# ================================================================ §6.6 equal volumes, §6.1 marginal rate
def equal_volume_actions(score: np.ndarray, case_id: np.ndarray, d_cnt: int, r_cnt: int) -> tuple[np.ndarray, int]:
    """Top d_cnt decline, next r_cnt review. Order: score desc, case_id asc, position asc. Returns (actions, cases in split tie groups)."""
    score = np.asarray(score)
    order = np.lexsort((np.arange(len(score)), np.asarray(case_id), -score))
    actions = np.full(len(score), APPROVE, dtype=np.int8)
    actions[order[:d_cnt]] = DECLINE
    actions[order[d_cnt:d_cnt + r_cnt]] = REVIEW
    split = {score[order[b - 1]] for b in (d_cnt, d_cnt + r_cnt) if 0 < b < len(score) and score[order[b - 1]] == score[order[b]]}
    return actions, int(sum((score == v).sum() for v in split))


def marginal_default_rate(y: np.ndarray, p: np.ndarray, t: float, factor: float = 1.1) -> dict[str, Any]:
    m = (p >= t / factor) & (p < t * factor)
    n, k = int(m.sum()), int(np.asarray(y)[m].sum())
    low, high = F.wilson_interval(k, n) if n else (None, None)
    return {"threshold": t, "band_low": t / factor, "band_high": t * factor, "n": n, "defaults": k,
            "default_rate": k / n if n else None, "wilson_low": low, "wilson_high": high, "reason_code": None if n else "EMPTY_BAND"}


# ================================================================ §7.1 / §9.3 guards
LIMITS_BEGIN, LIMITS_END = "<!-- LIMITS:BEGIN -->", "<!-- LIMITS:END -->"
EXTRA_FORBIDDEN = ("tối ưu kinh tế", "economically optimal", "lợi nhuận thực", "tổn thất thực", "EAD thực", "true EAD",
                   "ngưỡng đề xuất áp dụng", "nên áp dụng ngưỡng", "ngưỡng nên dùng", "thay ngưỡng", "PIT-clean", "không rò rỉ")


def check_report(text: str, limits_text: str) -> dict[str, Any]:
    """AC-9: the registered limitations block appears exactly once and verbatim; everything else passes the guard."""
    block = f"{LIMITS_BEGIN}\n{limits_text}\n{LIMITS_END}"
    block_ok = text.count(block) == 1 and text.count(LIMITS_BEGIN) == 1 and text.count(LIMITS_END) == 1
    body = text.replace(block, " ")
    violations = list(D.report_guard(body)["violations"])
    low = re.sub(r"`[^`]*`", " ", body).lower()
    violations += [phrase for phrase in EXTRA_FORBIDDEN if phrase.lower() in low]
    return {"pass": bool(block_ok and not violations), "limits_block_ok": bool(block_ok), "violations": violations}


def guard_path(rel: str) -> str:
    """Set R (TEST, lockbox, quarantine, MLflow, 05_artifacts) is never opened."""
    if D.is_restricted(rel):
        raise PermissionError(f"restricted path (set R): {rel}")
    return rel
