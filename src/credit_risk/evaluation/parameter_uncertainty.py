"""TASK 03D (SPEC-TASK03D-PARAM-UNCERTAINTY-V3): logistic MLE with Fisher / sandwich errors, overlap certificate, tree-cap arms.

POST-LOCKBOX EXPLORATORY, promotion: NONE. Nothing here selects or serves a model.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit

CHUNK = 100_000
MIN_BINARY_COUNT = 1_000
RANK_TOL = 1e-10
WINSOR = (0.005, 0.995)
GRAD_TOL, DECREMENT_TOL, MAX_ITER, MAX_HALVINGS = 1e-9, 1e-12, 50, 30
THETA_MAX = 30.0
SATURATED_Q, SATURATED_SHARE = 1e-12, 0.001
COND_NOT_IDENTIFIABLE, COND_ILL = 1e12, 1e8
CERT_M_MIN = 1e-10


class Blocked(Exception):
    """A registered gate or resource guard failed: stop, keep every file."""


Check = Callable[[], None] | None


# ================================================================ DEC gate, tree arms
def check_dec(decisions_text: str, dec_id: str, plan_sha: str) -> None:
    m = re.search(rf"^## {re.escape(dec_id)} .*?(?=^## |\Z)", decisions_text, flags=re.M | re.S)
    if not m:
        raise ValueError(f"{dec_id} not found in DECISIONS.md")
    if not re.search(r"^- Status: ACCEPTED\b", m.group(0), flags=re.M):
        raise ValueError(f"{dec_id} status is not ACCEPTED")
    if f"`{plan_sha}`" not in m.group(0):
        raise ValueError(f"{dec_id} does not pin the canonical plan SHA-256 {plan_sha}")


def best_iter_within(losses: Sequence[float], cap: int) -> int:
    """1-based FIRST round reaching the minimum within the first `cap` rounds (LightGBM only accepts strict improvement)."""
    return int(np.argmin(np.asarray(losses, dtype=np.float64)[:cap])) + 1


def guard_callback(uss_gb: Callable[[], float], elapsed_s: Callable[[], float], cap_gb: float, runtime_s: float) -> Callable[[Any], None]:
    """Runs after each boosting round and after early stopping (order 30); reads counters only."""
    def callback(env: Any) -> None:
        if uss_gb() >= cap_gb:
            raise Blocked(f"RAM guard in LightGBM fit: peak USS {uss_gb():.3f} GB >= {cap_gb} GB at round {env.iteration + 1}")
        if elapsed_s() > runtime_s:
            raise Blocked(f"runtime guard in LightGBM fit at round {env.iteration + 1}")

    callback.order = 40
    return callback


# ================================================================ design matrix (§4.4 steps 1-6)
def _column(x: pd.DataFrame, col: dict[str, Any]) -> np.ndarray:
    s = x[col["feature"]]
    if col["kind"] == "level":
        if col["level"] is None:
            return s.isna().to_numpy(np.float64)
        return (s.astype(object) == col["level"]).to_numpy(np.float64)
    v = s.to_numpy(dtype=np.float64, na_value=np.nan)
    if col["kind"] == "missing":
        return np.isnan(v).astype(np.float64)
    v = np.clip(v, col["low"], col["high"])
    v[np.isnan(v)] = col["median"]
    return (v - col["mean"]) / col["sd"]


def transform(x: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """float32 design matrix, column 0 = intercept; applies parameters learned on TRAIN_FIT."""
    out = np.empty((len(x), 1 + len(spec["parts"])), dtype=np.float32)
    out[:, 0] = 1.0
    for j, col in enumerate(spec["parts"], start=1):
        out[:, j] = _column(x, col)
    return out


def _candidates(x: pd.DataFrame, min_count: int, winsor: tuple[float, float], dropped: dict[str, str],
                categorical: dict[str, Any]) -> list[dict[str, Any]]:
    n = len(x)
    parts: list[dict[str, Any]] = []

    def binary(name: str, part: dict[str, Any], ones: int) -> None:
        if ones < min_count or n - ones < min_count:
            dropped[name] = f"rare binary column: {ones} ones, {n - ones} zeros (< {min_count})"
        else:
            parts.append({**part, "name": name})

    for f in x.columns:
        s = x[f]
        if isinstance(s.dtype, pd.CategoricalDtype):
            levels: list[Any] = list(s.cat.categories)
            if not levels:
                dropped[f] = "categorical with an empty vocabulary"
                continue
            counts = {lv: int((s.astype(object) == lv).sum()) for lv in levels}
            if s.isna().any():
                counts[None] = int(s.isna().sum())
            reference = max(counts, key=counts.__getitem__)  # first of the most frequent levels
            categorical[f] = {"reference": reference, "counts": {str(k): v for k, v in counts.items()}}
            for lv, c in counts.items():
                if lv != reference:
                    binary(f"{f}={'<NA>' if lv is None else lv}", {"kind": "level", "feature": f, "level": lv}, c)
            continue
        v = s.to_numpy(dtype=np.float64, na_value=np.nan)
        nan = np.isnan(v)
        if nan.all():
            dropped[f] = "all values missing on TRAIN_FIT"
        else:
            seen = v[~nan]
            low, high = (float(q) for q in np.quantile(seen, winsor))
            median = float(np.median(seen))
            w = np.clip(v, low, high)
            w[nan] = median
            mean, sd = float(w.mean()), float(w.std())
            if np.ptp(w) == 0 or not sd > 0:
                dropped[f] = "zero variance after winsorising"
            else:
                parts.append({"kind": "value", "feature": f, "name": f, "low": low, "high": high, "median": median, "mean": mean, "sd": sd})
        if nan.any():
            binary(f"{f}__missing", {"kind": "missing", "feature": f}, int(nan.sum()))
    return parts


def _rank_keep(X: np.ndarray, chunk: int, check: Check) -> list[int]:
    """Sequential Cholesky of the correlation matrix of columns 1.., in registered order; returns the kept column indices of X."""
    n, p = len(X), X.shape[1] - 1
    total, cross = np.zeros(p), np.zeros((p, p))
    for i in range(0, n, chunk):
        b = X[i:i + chunk, 1:].astype(np.float64)
        total += b.sum(axis=0)
        cross += b.T @ b
        if check:
            check()
    cov = cross - np.outer(total, total) / n
    d = np.sqrt(np.clip(np.diag(cov), 0, None))
    d[d == 0] = np.inf
    corr = cov / np.outer(d, d)
    kept: list[int] = []
    L = np.zeros((p, p))
    for j in range(p):
        k = len(kept)
        row = np.linalg.solve(L[:k, :k], corr[kept, j]) if k else np.zeros(0)
        residual = corr[j, j] - row @ row
        if residual >= RANK_TOL:
            L[k, :k], L[k, k] = row, np.sqrt(residual)
            kept.append(j)
    return [0] + [j + 1 for j in kept]


def fit_design(x_fit: pd.DataFrame, min_count: int = MIN_BINARY_COUNT, winsor: tuple[float, float] = WINSOR, chunk: int = CHUNK,
               check: Check = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Learns every preprocessing parameter from TRAIN_FIT predictors only (no label argument exists)."""
    dropped: dict[str, str] = {}
    categorical: dict[str, Any] = {}
    spec: dict[str, Any] = {"parts": _candidates(x_fit, min_count, winsor, dropped, categorical)}
    X = transform(x_fit, spec)
    keep = _rank_keep(X, chunk, check)
    for j in sorted(set(range(X.shape[1])) - set(keep)):
        dropped[spec["parts"][j - 1]["name"]] = f"linearly dependent on earlier columns (residual variance ratio < {RANK_TOL:g})"
    for i in range(0, len(X), chunk):  # compact in place: no second copy of the matrix
        X[i:i + chunk, :len(keep)] = X[i:i + chunk, keep]
    spec["parts"] = [spec["parts"][j - 1] for j in keep[1:]]
    spec.update(columns=["intercept"] + [c["name"] for c in spec["parts"]], dropped=dropped, categorical=categorical)
    return X[:, :len(keep)], spec


# ================================================================ logistic MLE (§4.4-§4.6); column 0 of X is the intercept
def _blocks(X: np.ndarray, y: np.ndarray, chunk: int, check: Check):
    for i in range(0, len(X), chunk):
        yield i, np.array(X[i:i + chunk], dtype=np.float64), np.asarray(y[i:i + chunk], dtype=np.float64)
        if check:
            check()


def log_likelihood_gain(X: np.ndarray, y: np.ndarray, theta: np.ndarray, step: np.ndarray, chunk: int = CHUNK, check: Check = None) -> float:
    """l(theta + step) - l(theta), summed per row: subtracting two totals cannot resolve the tiny gain of the last Newton steps."""
    total = 0.0
    for _, xb, yb in _blocks(X, y, chunk, check):
        sign = 1 - 2 * yb  # the loss of a row is softplus(u) with u = -(2y - 1) eta, so no y * d has to cancel
        u, h = sign * (xb @ theta), sign * (xb @ step)
        rise = np.logaddexp(0.0, u + h) - np.logaddexp(0.0, u)
        small = np.abs(h) <= 1  # only here: expit(u) * expm1(h) stays above -0.64, so log1p cannot hit -1
        rise[small] = np.log1p(expit(u[small]) * np.expm1(h[small]))
        total -= float(rise.sum())
    return total


def _residual(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.where(y == 1, expit(-eta), -expit(eta))  # y - q without cancellation


def grad_hess(X: np.ndarray, y: np.ndarray, theta: np.ndarray, chunk: int = CHUNK, check: Check = None) -> tuple[float, np.ndarray, np.ndarray]:
    p = X.shape[1]
    ll, g, H = 0.0, np.zeros(p), np.zeros((p, p))
    for _, xb, yb in _blocks(X, y, chunk, check):
        eta = xb @ theta
        ll += float(np.sum(yb * eta - np.logaddexp(0.0, eta)))
        g += xb.T @ _residual(eta, yb)
        xb *= np.sqrt(expit(eta) * expit(-eta))[:, None]
        H += xb.T @ xb
    return ll, g, H


def _spd_solve(H: np.ndarray, g: np.ndarray) -> np.ndarray | None:
    try:
        np.linalg.cholesky(H)
        step = np.linalg.solve(H, g)
    except np.linalg.LinAlgError:
        return None
    return step if np.isfinite(step).all() else None


def _convergence(g: np.ndarray, H: np.ndarray, n: int) -> dict[str, Any]:
    step = _spd_solve(H, g)
    grad = float(np.max(np.abs(g)) / n)
    decrement = None if step is None else float(g @ step / (2 * n))
    return {"grad_inf_over_n": grad, "decrement_over_2n": decrement,
            "converged": bool(decrement is not None and grad <= GRAD_TOL and decrement <= DECREMENT_TOL)}


def logistic_newton(X: np.ndarray, y: np.ndarray, chunk: int = CHUNK, max_iter: int = MAX_ITER, check: Check = None) -> dict[str, Any]:
    """Newton-Raphson with backtracking from (logit of the base rate, 0, ..., 0)."""
    n = len(y)
    theta = np.zeros(X.shape[1])
    rate = float(np.mean(y))
    theta[0] = np.log(rate / (1 - rate))
    iterations = 0
    while True:
        ll, g, H = grad_hess(X, y, theta, chunk, check)
        state = _convergence(g, H, n)
        step = _spd_solve(H, g)
        if state["converged"] or iterations >= max_iter or step is None:
            break
        for halving in range(MAX_HALVINGS + 1):
            trial = step / 2 ** halving
            gain = log_likelihood_gain(X, y, theta, trial, chunk, check)
            if np.isfinite(gain) and gain > 0:
                break
        else:
            break  # no ascent step found
        theta = theta + trial
        iterations += 1
    return {"theta": theta, "iterations": iterations, "log_likelihood": ll, **state}


def fisher_and_sandwich(X: np.ndarray, y: np.ndarray, theta: np.ndarray, chunk: int = CHUNK, check: Check = None) -> dict[str, Any]:
    p = X.shape[1]
    info, meat = np.zeros((p, p)), np.zeros((p, p))
    for _, xb, yb in _blocks(X, y, chunk, check):
        eta = xb @ theta
        w = xb * np.sqrt(expit(eta) * expit(-eta))[:, None]
        info += w.T @ w
        del w
        xb *= _residual(eta, yb)[:, None]
        meat += xb.T @ xb
    cov = np.linalg.inv(info)
    cov = (cov + cov.T) / 2
    return {"information": info, "cov_fisher": cov, "cov_sandwich": cov @ meat @ cov,
            "inversion_residual_max": float(np.max(np.abs(info @ cov - np.eye(p))))}


def scaled_condition_number(info: np.ndarray) -> float:
    d = np.sqrt(np.diag(info))
    if not np.all(d > 0):
        return float("inf")
    eig = np.linalg.eigvalsh(info / np.outer(d, d))
    return float(eig[-1] / eig[0]) if eig[0] > 0 else float("inf")


def overlap_certificate(X: np.ndarray, y: np.ndarray, theta: np.ndarray, chunk: int = CHUNK, check: Check = None) -> dict[str, Any]:
    """§4.6: a strictly positive w with A'w = 0 rules out every kind of separation (Stiemke). Anything else fails closed."""
    fail = {"status": "SEPARATION_NOT_EXCLUDED", "m": None, "b": None, "rho_norm": None}
    p = X.shape[1]
    g, G, x_max = np.zeros(p), np.zeros((p, p)), 0.0
    for _, xb, yb in _blocks(X, y, chunk, check):
        g += xb.T @ _residual(xb @ theta, yb)
        G += xb.T @ xb
        x_max = max(x_max, float(np.sqrt(np.max(np.einsum("ij,ij->i", xb, xb)))))
    v = _spd_solve(G, g)
    if v is None:
        return {**fail, "reason": "G = X'X is not invertible"}
    lam_min = float(np.linalg.eigvalsh(G)[0])
    if not lam_min > 0:
        return {**fail, "reason": "G = X'X is not positive definite"}
    m, rho = float("inf"), np.zeros(p)
    for _, xb, yb in _blocks(X, y, chunk, check):
        sign = 2 * yb - 1
        w = np.abs(_residual(xb @ theta, yb)) - sign * (xb @ v)
        m = min(m, float(w.min()))
        rho += xb.T @ (sign * w)
    rho_norm = float(np.linalg.norm(rho))
    b = x_max * rho_norm / lam_min
    ok = bool(np.isfinite([m, b]).all() and m >= CERT_M_MIN and b <= m / 2)
    m, b, rho_norm = (float(v) if np.isfinite(v) else None for v in (m, b, rho_norm))
    return {"status": "CERTIFIED" if ok else "SEPARATION_NOT_EXCLUDED", "m": m, "b": b, "rho_norm": rho_norm}


def assess(X: np.ndarray, y: np.ndarray, theta: np.ndarray, chunk: int = CHUNK, check: Check = None) -> dict[str, Any]:
    """Identifiability (a)-(e) at `theta`. theta / SE / covariance are returned ONLY when the verdict is IDENTIFIABLE."""
    n = len(y)
    _, g, H = grad_hess(X, y, theta, chunk, check)  # a separate pass at theta-hat
    state = _convergence(g, H, n)
    saturated = 0
    for _, xb, _yb in _blocks(X, y, chunk, check):
        eta = xb @ theta
        saturated += int(np.sum(expit(eta) * expit(-eta) < SATURATED_Q))
    cond = scaled_condition_number(H)
    cert = overlap_certificate(X, y, theta, chunk, check)
    reasons = [name for name, failed in (
        ("a_not_converged", not state["converged"]),
        ("b_coefficient_above_30", bool(np.max(np.abs(theta[1:]), initial=0.0) > THETA_MAX)),
        ("c_saturated_probabilities", saturated / n > SATURATED_SHARE),
        ("d_condition_number", not cond <= COND_NOT_IDENTIFIABLE),
        ("e_SEPARATION_NOT_EXCLUDED", cert["status"] != "CERTIFIED"),
    ) if failed]
    out: dict[str, Any] = {**state, "n": n, "p": int(X.shape[1]), "saturated_share": saturated / n,
                           "condition_number": cond if np.isfinite(cond) else None, "certificate": cert, "reasons": reasons,
                           "flags": ["ILL_CONDITIONED"] if COND_ILL < cond <= COND_NOT_IDENTIFIABLE else []}
    if not reasons:
        cov = fisher_and_sandwich(X, y, theta, chunk, check)
        var_f, var_s = np.diag(cov["cov_fisher"]), np.diag(cov["cov_sandwich"])
        if np.isfinite(theta).all() and np.all(var_f > 0) and np.all(var_s > 0):
            out.update(theta=theta.copy(), se_fisher=np.sqrt(var_f), se_sandwich=np.sqrt(var_s), cov_fisher=cov["cov_fisher"],
                       cov_sandwich=cov["cov_sandwich"], inversion_residual_max=cov["inversion_residual_max"])
        else:
            out["reasons"] = ["non_finite_or_non_positive_variance"]
    out["status"] = "NOT_IDENTIFIABLE" if out["reasons"] else "IDENTIFIABLE"
    return out


def logistic_mle(X: np.ndarray, y: np.ndarray, chunk: int = CHUNK, check: Check = None) -> dict[str, Any]:
    """Fit, then assess. `theta_scoring` is for predictions only and is NOT an MLE claim."""
    fit = logistic_newton(X, y, chunk=chunk, check=check)
    return {**assess(X, y, fit["theta"], chunk, check), "iterations": fit["iterations"], "theta_scoring": fit["theta"]}


# ================================================================ PD bands, tier stability
def delta_logit_band(X: np.ndarray, theta: np.ndarray, cov: np.ndarray, chunk: int = CHUNK, check: Check = None) -> tuple[np.ndarray, np.ndarray]:
    eta, se = np.empty(len(X)), np.empty(len(X))
    for i, xb, _ in _blocks(X, np.zeros(len(X)), chunk, check):
        eta[i:i + len(xb)] = xb @ theta
        se[i:i + len(xb)] = np.sqrt(np.einsum("ij,ij->i", xb @ cov, xb))
    return eta, se


def tier_flip_share(pds: Sequence[np.ndarray], cuts: Sequence[float]) -> float:
    """Share of cases whose tier is not the same in every run (tiers are half-open, as `fundamentals_diagnostics.tier_table`)."""
    codes = np.vstack([np.searchsorted(np.asarray(cuts), p, side="right") for p in pds])
    return float(np.mean(codes.min(axis=0) != codes.max(axis=0)))
