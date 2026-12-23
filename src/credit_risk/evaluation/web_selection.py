"""R05 V2.1 (MODEL_SELECTION_REALIGNMENT_R05.md) steps 1-2: Web prototype model selection on STORED predictions.

Pure functions. Nothing here fits, scores or loads a model, and nothing imports `credit_risk.api`.
POST-LOCKBOX EXPLORATORY, promotion: NONE. Thresholds are those of DEC-EXP-018 (draft terms, executed on Human instruction).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from fractions import Fraction
from itertools import permutations
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from credit_risk.evaluation import multimodel_diagnostics as D
from credit_risk.mlops.stability import DomainStabilityMonitor, compute_psi

M0 = ("B", "B_R", "C")
FAMILIES = ("RANK", "PROB")
ALPHA = 0.05
DELTA = {"RANK": 0.005, "PROB": 0.002, "BUS": 0.001}
PSI_LIMITS = (0.10, 0.25)
TAU_REL = (0.25, 0.40)
LOCKED_PSI_COLUMN = "calibrated_pd"
EXPECTED_ROWS = (241_856, 226_794)  # TRAIN_STOP, VALIDATION
SEED_MAIN, SEED_DOUBLE, SEEDS_SA4 = 20261212, 20261213, (20261214, 20261215, 20261216)
GATES = ("H-DATA-1", "H-DATA-2", "H-DATA-3", "H-RANK-V", "H-PROB", "H-STAB-1", "H-STAB-2", "H-WEB-S")
USS_CAP_GB, WALL_CAP_S = 3.5, 120 * 60
TIE_ORDER = ("T1", "T2", "T3")


# ================================================================ §5.5 error control, §5.3 item 7a
def alpha_levels(alpha: float = ALPHA, k0: int = len(M0), n_families: int = len(FAMILIES)) -> dict[str, float]:
    """Bonferroni over the pre-registered family; K0 is never recomputed from the realised eligible set."""
    pairs = k0 * (k0 - 1)
    return {"N_H": pairs * n_families, "alpha_prime": alpha / (pairs * n_families), "alpha_nh": alpha / pairs}


def bootstrap_b(alpha_prime: Fraction) -> int:
    return max(2000, math.ceil(Fraction(50) / alpha_prime / 1000) * 1000)


def check_budget(seconds: float, uss_gb: float) -> None:
    if seconds > WALL_CAP_S or uss_gb > USS_CAP_GB:
        raise RuntimeError(f"BOOTSTRAP_BUDGET_EXCEEDED: wall {seconds:.0f}s (cap {WALL_CAP_S}), USS {uss_gb:.2f} GB (cap {USS_CAP_GB})")


# ================================================================ §6.1 H-STAB-1
def psi_score(ref: np.ndarray, cur: np.ndarray, num_bins: int = 10) -> tuple[float, list[float]]:
    monitor = DomainStabilityMonitor(num_bins=num_bins)
    monitor.fit(pd.DataFrame({"s": ref}), feature_cols=["s"])
    spec = monitor.specs["s"]
    if spec.feature_type != "numeric":
        raise ValueError(f"score was not binned as numeric: {spec.feature_type}")
    res = monitor.evaluate_slice(pd.DataFrame({"s": cur})).feature_results["s"]
    return float(res.csi_value), [float(e) for e in spec.bin_edges]


def psi_status(value: float) -> str:
    return "PASS" if value < PSI_LIMITS[0] else "WARN" if value < PSI_LIMITS[1] else "FAIL"


def psi_gate(ref: np.ndarray, cur: np.ndarray, column: str, expected: tuple[int, int] = EXPECTED_ROWS, num_bins: int = 10) -> dict[str, Any]:
    if column != LOCKED_PSI_COLUMN:
        raise ValueError(f"PSI_COLUMN_NOT_LOCKED: gate column is {LOCKED_PSI_COLUMN}, got {column}")
    epsilon = inspect.signature(compute_psi).parameters["epsilon"].default
    if epsilon != 1e-4:
        raise ValueError(f"PSI epsilon drifted from the registered 1e-4: {epsilon}")
    base = {"column": column, "quantile_method": "linear", "epsilon": epsilon, "num_bins": num_bins, "n_ref": len(ref), "n_cur": len(cur)}
    if (len(ref), len(cur)) != tuple(expected):
        return {**base, "status": "FAIL", "reason": "ROWCOUNT_MISMATCH", "psi": None, "edges": None, "edges_sha256": None}
    if not (np.isfinite(ref).all() and np.isfinite(cur).all()):
        return {**base, "status": "FAIL", "reason": "PRED_NONFINITE", "psi": None, "edges": None, "edges_sha256": None}
    value, edges = psi_score(ref, cur, num_bins)
    return {**base, "status": psi_status(value), "reason": None, "psi": value, "edges": edges,
            "edges_sha256": hashlib.sha256(json.dumps(edges).encode()).hexdigest()}


def psi_column_sensitive(locked_status: str, raw_status: str) -> bool:
    """Diagnostic only: the gate always follows the locked column."""
    return locked_status != raw_status


# ================================================================ §6.2 H-STAB-2
def monthly_gate(y: np.ndarray, p: np.ndarray, months: np.ndarray, tau: tuple[float, float] = TAU_REL,
                 include_low_n: bool = False) -> dict[str, Any]:
    y, p, months = np.asarray(y), np.asarray(p, dtype=np.float64), np.asarray(months)
    if not np.isfinite(p).all():
        return {"status": "FAIL", "reason": "PRED_NONFINITE", "r_max": None, "g_range": None, "t_star": [], "months": []}
    rows = []
    for m in np.unique(months):
        mask = months == m
        n, bad = int(mask.sum()), int(y[mask].sum())
        rate, mean_pd = bad / n, float(p[mask].mean())
        rows.append({"month": str(m), "n": n, "defaults": bad, "default_rate": rate, "rate_se": math.sqrt(rate * (1 - rate) / n),
                     "mean_pd": mean_pd, "g": mean_pd - rate, "r": (mean_pd - rate) / rate if bad else None,
                     "low_n": n < D.LOW_N_ROWS or bad < D.LOW_N_DEFAULTS})
    used = [r for r in rows if (include_low_n or not r["low_n"]) and r["r"] is not None]
    if not used:
        return {"status": "MISSING", "reason": "EMPTY_T_STAR", "r_max": None, "g_range": None, "t_star": [], "months": rows}
    r_max = max(abs(r["r"]) for r in used)
    status = "PASS" if r_max <= tau[0] else "WARN" if r_max <= tau[1] else "FAIL"
    g = [r["g"] for r in used]
    return {"status": status, "reason": None, "r_max": r_max, "g_range": max(g) - min(g), "t_star": [r["month"] for r in used], "months": rows}


# ================================================================ §5.3 paired month-stratified bootstrap
def month_groups(months: np.ndarray) -> list[np.ndarray]:
    months = np.asarray(months)
    return [np.flatnonzero(months == m) for m in np.unique(months)]


def resample_indices(groups: list[np.ndarray], n: int, rng: np.random.Generator, stratified: bool) -> np.ndarray:
    if not stratified:
        return rng.integers(0, n, size=n)
    return np.concatenate([g[rng.integers(0, len(g), size=len(g))] for g in groups])


def _ece_sorted(p: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    """`multimodel_diagnostics.ece_safe` for p already ascending (equal-count bins, [lo, hi), last bin closed). Tested equal to it."""
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    cuts = np.searchsorted(p, edges[1:-1], side="left")
    cum = np.concatenate([[0.0], np.cumsum(y - p)])
    return float(np.abs(np.diff(cum[np.concatenate([[0], cuts, [len(p)]])])).sum() / len(p))


def bootstrap_draws(y: np.ndarray, scores: Mapping[str, np.ndarray], case_id: np.ndarray, months: np.ndarray, volume: tuple[int, int],
                    volume_metrics: Callable[..., tuple], n_boot: int, seed: int, *, stratified: bool = True, extra: bool = False,
                    progress: Callable[[], None] | None = None) -> dict[str, Any]:
    """One index draw per replicate, shared by all models. ece and Mode R bad_rate; `extra` adds the SA-3 proxies.

    `volume_metrics` is TASK 04's function, called with case weights in `equal_volume_actions` order.
    """
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    d_cnt, r_cnt = volume
    groups = month_groups(months)
    prep = {}
    for k, raw in scores.items():
        raw = np.asarray(raw, dtype=np.float64)
        p = D.clip_prob(raw)
        asc = np.argsort(p, kind="stable")
        desc = np.lexsort((np.arange(n), np.asarray(case_id), -raw))
        item = {"asc": asc, "p_asc": p[asc], "y_asc": y[asc].astype(np.float64), "desc": desc, "y_desc": y[desc]}
        if extra:
            s_desc = raw[desc]
            item["tie_ends"] = np.flatnonzero(np.append(s_desc[1:] != s_desc[:-1], True))
            item["sq"] = (p - y) ** 2
            item["ll"] = -(y * np.log(p) + (1 - y) * np.log1p(-p))
            item["resid"] = y - p
            item["bin"] = np.minimum((p * 10).astype(np.int64), 9)
        prep[k] = item

    def metrics(w: np.ndarray, it: dict[str, np.ndarray]) -> dict[str, float]:
        reps = w[it["asc"]]
        ps, ys = np.repeat(it["p_asc"], reps), np.repeat(it["y_asc"], reps)
        wd = w[it["desc"]]
        cw, cy = np.cumsum(wd), np.cumsum(wd * it["y_desc"])
        out = {"ece": _ece_sorted(ps, ys, 10), "bad_rate": volume_metrics(cw, cy, it["y_desc"], d_cnt, r_cnt)[0]}
        if extra:
            tp, total = cy[it["tie_ends"]], cw[it["tie_ends"]]
            precision = np.divide(tp, total, out=np.zeros(len(tp)), where=total > 0)
            out["ap"] = float(np.sum(np.diff(tp / tp[-1], prepend=0.0) * precision))
            out["brier"] = float(w @ it["sq"] / len(ps))
            out["log_loss"] = float(w @ it["ll"] / len(ps))
            out["ece20"] = _ece_sorted(ps, ys, 20)
            out["ece_uniform"] = float(np.abs(np.bincount(it["bin"], weights=w * it["resid"], minlength=10)).sum() / len(ps))
        return out

    ones = np.ones(n, dtype=np.int64)
    point = {k: metrics(ones, it) for k, it in prep.items()}
    draws = {k: {m: np.full(n_boot, np.nan) for m in point[k]} for k in prep}
    rng, degenerate = np.random.default_rng(seed), 0
    for b in range(n_boot):
        w = np.bincount(resample_indices(groups, n, rng, stratified), minlength=n)
        positives = int(w @ y)
        if positives in (0, n):
            degenerate += 1
            continue
        for k, it in prep.items():
            for m, v in metrics(w, it).items():
                draws[k][m][b] = v
        if progress is not None and (b + 1) % 100 == 0:
            progress()
    if degenerate > 0.01 * n_boot:
        raise RuntimeError(f"degenerate replicates {degenerate}/{n_boot} > 1%")
    return {"B": n_boot, "seed": seed, "stratified": stratified, "degenerate": degenerate, "point": point, "draws": draws}


# ================================================================ §5.3 items 6-7c, §5.4 bounds and classes
def normal_bounds(delta_hat: Any, se: float, alpha: float) -> tuple[Any, Any]:
    z = norm.ppf(1 - alpha)
    return delta_hat - z * se, delta_hat + z * se


def mc_interval(sorted_draws: np.ndarray, q: float) -> tuple[float, float]:
    """95% order-statistic interval of the q-quantile: the Monte Carlo error of a percentile bound."""
    b = len(sorted_draws)
    h = 1.96 * math.sqrt(b * q * (1 - q))
    r1 = min(max(math.floor(b * q - h), 1), b)
    r2 = min(max(math.ceil(b * q + h), 1), b)
    return float(sorted_draws[r1 - 1]), float(sorted_draws[r2 - 1])


def percentile_cell(delta_hat: float, draws: np.ndarray, alpha: float) -> dict[str, Any]:
    x = np.sort(draws[np.isfinite(draws)])
    low, high = np.quantile(x, [alpha, 1 - alpha], method="linear")
    return {"delta_hat": float(delta_hat), "low": float(low), "high": float(high), "mc_low": mc_interval(x, alpha),
            "mc_high": mc_interval(x, 1 - alpha), "alpha": alpha, "B": len(x)}


def delong_cell(delta_hat: float, se: float, alpha: float) -> dict[str, Any]:
    low, high = normal_bounds(delta_hat, se, alpha)
    return {"delta_hat": float(delta_hat), "se": float(se), "low": float(low), "high": float(high),
            "mc_low": (float(low), float(low)), "mc_high": (float(high), float(high)), "alpha": alpha}


def make_bounds(delong: Mapping[tuple[str, str], tuple[float, float]], boot: Mapping[str, Any], alpha_prime: float,
                alpha_nh: float) -> dict[str, dict]:
    """Oriented so that positive = first model better. BUS[(m, j)] holds Delta_BUS(j, m), the evidence that m harms versus j."""
    pt, dr = boot["point"], boot["draws"]
    out: dict[str, dict] = {"RANK": {}, "PROB": {}, "BUS": {}}
    for m in dr:
        for j in dr:
            if m == j:
                continue
            if (m, j) in delong:
                out["RANK"][m, j] = delong_cell(*delong[m, j], alpha_prime)
            out["PROB"][m, j] = percentile_cell(pt[j]["ece"] - pt[m]["ece"], dr[j]["ece"] - dr[m]["ece"], alpha_prime)
            out["BUS"][m, j] = percentile_cell(pt[m]["bad_rate"] - pt[j]["bad_rate"], dr[m]["bad_rate"] - dr[j]["bad_rate"], alpha_nh)
    return out


def classify(low: Any, high: Any, delta: float) -> Any:
    """§5.4. Works on scalars and arrays."""
    return np.where(low >= -delta, "NI", np.where(high < -delta, "INFERIOR", "INCONCLUSIVE"))


def cell_class(cell: Mapping[str, Any] | None, delta: float) -> str:
    if cell is None:
        return "MISSING"
    point = str(classify(cell["low"], cell["high"], delta))
    if any(str(classify(lo, hi, delta)) != point for lo in cell["mc_low"] for hi in cell["mc_high"]):
        return "INCONCLUSIVE_MC"
    return point


def harm_class(cell: Mapping[str, Any] | None, delta: float) -> str:
    """NH-BUS: YES only with evidence that m is worse than j by more than delta."""
    if cell is None:
        return "MISSING"
    point = cell["low"] > delta
    if any((x > delta) != point for x in cell["mc_low"]):
        return "INCONCLUSIVE_MC"
    return "YES" if point else "NO"


def mc_unstable(bounds: Mapping[str, Mapping], delta: Mapping[str, float] = DELTA) -> list[str]:
    cells = [f"PROB:{m}|{j}" for (m, j), c in bounds["PROB"].items() if cell_class(c, delta["PROB"]) == "INCONCLUSIVE_MC"]
    return cells + [f"BUS:{m}|{j}" for (m, j), c in bounds["BUS"].items() if harm_class(c, delta["BUS"]) == "INCONCLUSIVE_MC"]


# ================================================================ §7 selection
def _tie_key(c: Mapping[str, Any], step: str) -> Any:
    if step == "T1":
        return (c["unresolved"], c["tax"])
    if step == "T2":
        return c["n_features"]
    return 0 if c["effort"] == "FEASIBLE_AS_IS" else 1


def select_web(cands: Mapping[str, Mapping[str, Any]], bounds: Mapping[str, Mapping], delta: Mapping[str, float] = DELTA,
               order: Sequence[str] = TIE_ORDER) -> dict[str, Any]:
    """§7.2. A gate that is absent, MISSING or FAIL excludes; a missing or inconclusive cell never helps a candidate."""
    eligible = sorted(m for m, c in cands.items() if all(c["gates"].get(g, "MISSING") in ("PASS", "WARN") for g in GATES))
    warn = {m: [g for g in GATES if cands[m]["gates"][g] == "WARN"] for m in eligible}
    classes = {f: {f"{m}|{j}": cell_class(bounds[f].get((m, j)), delta[f]) for m in eligible for j in eligible if m != j} for f in FAMILIES}
    harm = {f"{m}|{j}": harm_class(bounds["BUS"].get((m, j)), delta["BUS"]) for m in eligible for j in eligible if m != j}
    res: dict[str, Any] = {"outcome": None, "selected": None, "reason": None, "E": eligible, "warn": {m: g for m, g in warn.items() if g},
                           "S": [], "candidates": [], "classes": classes, "harm": harm}

    def done(outcome: str, candidates: Sequence[str] = (), selected: str | None = None, reason: str | None = None) -> dict[str, Any]:
        res.update(outcome=outcome, candidates=list(candidates), selected=selected, reason=reason)
        return res

    if not eligible:
        return done("NONE_NO_ELIGIBLE")
    if len(eligible) == 1:
        return done("SOLE_ELIGIBLE_HUMAN_CONFIRM", eligible)
    others = {m: [j for j in eligible if j != m] for m in eligible}
    res["S"] = [m for m in eligible if all(classes[f][f"{m}|{j}"] == "NI" for f in FAMILIES for j in others[m])
                and all(harm[f"{m}|{j}"] == "NO" for j in others[m])]
    if res["S"]:
        best = res["S"]
        for step in order:
            top = min(_tie_key(cands[m], step) for m in best)
            best = [m for m in best if _tie_key(cands[m], step) == top]
        if len(best) == 1:
            return done("SELECTED", best, best[0])
        return done("HUMAN_TRADEOFF_REQUIRED", best, reason="TIE_AFTER_T3")
    shown_worse = {m for m in eligible if any(classes[f][f"{m}|{j}"] == "INFERIOR" for f in FAMILIES for j in others[m])
                   or any(harm[f"{m}|{j}"] == "YES" for j in others[m])}
    undecided = [m for m in eligible if m not in shown_worse]
    if undecided:
        return done("INSUFFICIENT_EVIDENCE", undecided)

    def dominates(j: str, m: str) -> bool:  # §7.4
        lows = {f: (bounds[f].get((j, m)) or {}).get("low") for f in FAMILIES}
        return all(v is not None and v >= -delta[f] for f, v in lows.items()) and any(lows[f] > delta[f] for f in FAMILIES)

    return done("HUMAN_TRADEOFF_REQUIRED", [m for m in eligible if not any(dominates(j, m) for j in others[m])], reason="NO_CANDIDATE_IN_S")


def label_of(res: Mapping[str, Any]) -> tuple[str, str | None]:
    return res["outcome"], res["selected"]


def permutation_invariant(cands: Mapping[str, Any], bounds: Mapping[str, Mapping], delta: Mapping[str, float] = DELTA) -> bool:
    """SA-8: every ordering, with fresh names that reverse the sort order."""
    base = select_web(cands, bounds, delta)
    for perm in permutations(cands):
        new = {old: f"z{len(perm) - i}" for i, old in enumerate(perm)}
        back = {v: k for k, v in new.items()}
        renamed = {f: {(new[m], new[j]): c for (m, j), c in cells.items()} for f, cells in bounds.items()}
        res = select_web({new[m]: cands[m] for m in perm}, renamed, delta)
        if res["outcome"] != base["outcome"] or back.get(res["selected"]) != base["selected"]:
            return False
        if any(sorted(back[x] for x in res[k]) != sorted(base[k]) for k in ("E", "S", "candidates")):
            return False
    return True


def tipping_interval(evaluate: Callable[[float], Any], breakpoints: Sequence[float], nominal: float) -> tuple[float, float | None]:
    """[low, high) around `nominal` on which `evaluate` is constant; breakpoints are the only places it can change."""
    edges = [0.0, *sorted({b for b in breakpoints if b > 0}), None]
    spans = list(zip(edges[:-1], edges[1:]))
    values = [evaluate((lo + hi) / 2 if hi is not None else lo * 2 + 1e-6) for lo, hi in spans]
    here = next(i for i, (lo, hi) in enumerate(spans) if lo <= nominal and (hi is None or nominal < hi))
    target = evaluate(nominal)
    first = last = here
    while first > 0 and values[first - 1] == target:
        first -= 1
    while last < len(spans) - 1 and values[last + 1] == target:
        last += 1
    return spans[first][0], spans[last][1]


# ================================================================ §8.1 static checks S4, S5
def coverage_check(recon_ids: np.ndarray, recon_values: np.ndarray, expected_ids: np.ndarray) -> dict[str, Any]:
    """T-F4c: every VALIDATION case exactly once, no NaN."""
    recon_ids = np.asarray(recon_ids)
    unique = np.unique(recon_ids)
    missing = int(len(np.setdiff1d(expected_ids, unique)))
    out = {"rows": len(recon_ids), "expected": len(expected_ids), "covered": len(expected_ids) - missing, "missing": missing,
           "extra": int(len(np.setdiff1d(unique, expected_ids))), "duplicates": len(recon_ids) - len(unique),
           "nan": int(np.isnan(np.asarray(recon_values, dtype=np.float64)).sum())}
    return {**out, "pass": not (out["missing"] or out["extra"] or out["duplicates"] or out["nan"])}


def vocab_check(features: Sequence[str], pandas_categorical: Sequence[list], vocab: Mapping[str, list]) -> dict[str, Any]:
    """LightGBM stores categories in feature order; compare them list by list with the V5 vocabulary file."""
    columns = [f for f in features if f in vocab]
    mapped = len(columns) == len(pandas_categorical)
    differing = [c for c, cats in zip(columns, pandas_categorical) if list(cats) != list(vocab[c])] if mapped else columns
    return {"categorical_columns": columns, "n_lists": len(pandas_categorical), "mapped": mapped, "differing": differing,
            "equal": mapped and not differing}
