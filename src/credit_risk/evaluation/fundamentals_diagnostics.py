"""TASK 03B (SPEC-TASK03B-DIAGNOSTICS-V3): fundamentals-first evaluation diagnostics on stored predictions.

Pure functions of (labels, stored scores, stored Platt parameters). Nothing here fits, refits or scores a model.
POST-LOCKBOX EXPLORATORY; none of these numbers feeds the API, monitoring or model selection.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

from credit_risk.models.calibration import _safe_logit, _safe_sigmoid, compute_brier_score, compute_log_loss

POLICY_THRESHOLDS: tuple[float, ...] = (0.03, 0.08, 0.15)  # api/policy_guardrails.py + repository tiers; policy, not optimised
TIER_NAMES: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
Z_WILSON = 1.959963984540054
Z_DELTA = 1.96
STATIONARITY_REFERENCE = 1e-6
PD_BAND_SCORES: tuple[float, ...] = (0.01, 0.03, 0.05, 0.08, 0.15, 0.30)
FD_STEP = 1e-5
EIG_RATIO_MIN = 1e-12
INVERSION_TOL = 1e-10


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def confusion_rates(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    """Confusion matrix of `p >= threshold`; a rate with a zero denominator is None."""
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, np.asarray(p) >= threshold, labels=[0, 1]).ravel())
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = None if precision is None or recall is None or precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"threshold": threshold, "n": tn + fp + fn + tp, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": (tp + tn) / (tn + fp + fn + tp), "precision": precision, "recall": recall,
            "specificity": _ratio(tn, tn + fp), "f1": f1}


def tier_table(y: np.ndarray, p: np.ndarray, cuts: Sequence[float] = POLICY_THRESHOLDS) -> list[dict[str, Any]]:
    """Tiers [0, c1), [c1, c2), [c2, c3), [c3, 1] — the same half-open rule as `_classify_risk_and_recommendation`."""
    y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
    codes = np.searchsorted(np.asarray(cuts, dtype=np.float64), p, side="right")
    rows = []
    for k, name in enumerate(TIER_NAMES):
        m = codes == k
        n = int(m.sum())
        rate = float(y[m].mean()) if n else None
        mean_pd = float(p[m].mean()) if n else None
        rows.append({"tier": name, "n": n, "share": n / len(p), "defaults": int(y[m].sum()), "default_rate": rate,
                     "mean_pd": mean_pd, "pd_minus_rate": mean_pd - rate if n else None})
    return rows


def quantile_bins(p: np.ndarray, n_bins: int = 10) -> list[np.ndarray]:
    """Masks of the project's equal-count ECE bins (identical rule to `calibration.compute_expected_calibration_error`)."""
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    out = []
    for i in range(len(edges) - 1):
        low, high = edges[i], edges[i + 1]
        mask = (p >= low) & (p <= high) if i == len(edges) - 2 else (p >= low) & (p < high)
        if mask.any():
            out.append(mask)
    return out


def ece_from_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Unrounded ECE over `quantile_bins` (`compute_ece` is this value rounded to 6 digits)."""
    return float(sum(m.sum() / len(p) * abs(y[m].mean() - p[m].mean()) for m in quantile_bins(p, n_bins)))


def wilson_interval(k: int, n: int, z: float = Z_WILSON) -> tuple[float, float]:
    phat, denom = k / n, 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    rows = []
    for i, m in enumerate(quantile_bins(p, n_bins), start=1):
        n, k = int(m.sum()), int(y[m].sum())
        low, high = wilson_interval(k, n)
        rows.append({"bin": i, "n": n, "defaults": k, "p_min": float(p[m].min()), "p_max": float(p[m].max()),
                     "mean_pd": float(p[m].mean()), "default_rate": k / n, "wilson_low": low, "wilson_high": high})
    return rows


def murphy_decomposition(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Brier = REL - RES + UNC + residual; the residual is the within-bin part left by binning."""
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    base, n = float(y.mean()), len(y)
    bins = quantile_bins(p, n_bins)
    rel = float(sum(m.sum() * (p[m].mean() - y[m].mean()) ** 2 for m in bins) / n)
    res = float(sum(m.sum() * (y[m].mean() - base) ** 2 for m in bins) / n)
    unc = base * (1 - base)
    brier = float(np.mean((p - y) ** 2))
    return {"brier": brier, "reliability": rel, "resolution": res, "uncertainty": unc, "residual": brier - (rel - res + unc),
            "n_bins": len(bins)}


def constant_scores(base_rate: float, q: float) -> tuple[float, float]:
    """Brier and log loss of the constant forecast `q` on data whose default rate is `base_rate`."""
    brier = (1 - base_rate) * q * q + base_rate * (1 - q) ** 2
    loss = -(base_rate * np.log(q) + (1 - base_rate) * np.log1p(-q))
    return float(brier), float(loss)


def reference_baselines(y_eval: np.ndarray, train_stop_rate: float) -> dict[str, float]:
    base = float(np.mean(y_eval))
    oracle_brier, oracle_loss = constant_scores(base, base)
    stop_brier, stop_loss = constant_scores(base, train_stop_rate)
    return {"default_rate": base, "oracle_brier": oracle_brier, "oracle_log_loss": oracle_loss, "train_stop_rate": train_stop_rate,
            "train_stop_constant_brier": stop_brier, "train_stop_constant_log_loss": stop_loss, "random_ap": base,
            "always_zero_accuracy": 1 - base, "always_zero_recall": 0.0}


# ---------------------------------------------------------------- Platt diagnostics at STORED parameters (never refitted)
def platt_logit(s: np.ndarray) -> np.ndarray:
    return _safe_logit(np.asarray(s, dtype=np.float64))


def _grad_over_n(z: np.ndarray, y: np.ndarray, a: float, b: float) -> np.ndarray:
    resid = y - _safe_sigmoid(a * z + b)
    return np.array([np.mean(resid * z), np.mean(resid)])


def _mean_loglik(z: np.ndarray, y: np.ndarray, a: float, b: float) -> float:
    eta = a * z + b
    return float(np.mean(y * eta - np.logaddexp(0.0, eta)))


def platt_gradient(z: np.ndarray, y: np.ndarray, a: float, b: float) -> dict[str, Any]:
    """Gradient of the mean log-likelihood at (a, b): a research diagnostic, not an acceptance gate."""
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)
    grad, again = _grad_over_n(z, y, a, b), _grad_over_n(z, y, a, b)
    fd = np.array([(_mean_loglik(z, y, a + FD_STEP, b) - _mean_loglik(z, y, a - FD_STEP, b)) / (2 * FD_STEP),
                   (_mean_loglik(z, y, a, b + FD_STEP) - _mean_loglik(z, y, a, b - FD_STEP)) / (2 * FD_STEP)])
    norm = float(np.linalg.norm(grad))
    met = bool(norm < STATIONARITY_REFERENCE)
    return {"n": int(len(y)), "A": a, "B": b, "grad_over_n": [float(grad[0]), float(grad[1])], "grad_l2_over_n": norm,
            "stationarity_reference": STATIONARITY_REFERENCE, "stationarity_reference_met": met,
            "diagnostic_status": "STATIONARITY_REFERENCE_MET" if met else "STATIONARITY_REFERENCE_NOT_MET",
            "fd_check": {"h": FD_STEP, "max_abs_diff": float(np.max(np.abs(grad - fd))), "tolerance": 1e-9,
                         "pass": bool(np.max(np.abs(grad - fd)) <= 1e-9)},
            "repeat_bitwise_identical": grad.tobytes() == again.tobytes(), "finite": bool(np.isfinite(grad).all() and np.isfinite(norm))}


def reproduce_reference(grad: dict[str, Any], ref_grad: Sequence[float], ref_norm: float, tol: float = 5e-10) -> dict[str, Any]:
    """Compare with an independently reported gradient; one common sign factor covers an unstated sign convention."""
    g, ref = np.asarray(grad["grad_over_n"]), np.asarray(ref_grad, dtype=np.float64)
    sign = min((1.0, -1.0), key=lambda c: float(np.max(np.abs(g - c * ref))))
    diff = float(np.max(np.abs(g - sign * ref)))
    norm_diff = abs(grad["grad_l2_over_n"] - ref_norm)
    return {"sign_convention": int(sign), "max_abs_diff": diff, "norm_abs_diff": norm_diff, "tolerance": tol,
            "pass": bool(diff <= tol and norm_diff <= tol)}


def platt_fisher(z: np.ndarray, a: float, b: float, band_scores: Sequence[float] = PD_BAND_SCORES) -> dict[str, Any]:
    """Information matrix at (a, b). Curvature SE and delta-method bands only when the matrix is valid."""
    z = np.asarray(z, dtype=np.float64)
    q = _safe_sigmoid(a * z + b)
    w = q * (1 - q)
    info = np.array([[np.sum(w * z * z), np.sum(w * z)], [np.sum(w * z), np.sum(w)]])
    out: dict[str, Any] = {"information": info.tolist(), "se_type": "curvature_at_stored_params", "valid": False}
    if not np.isfinite(info).all():
        out["invalid_reason"] = "non-finite information"
        return out
    eig = np.linalg.eigvalsh(info)
    out["eigenvalues"] = eig.tolist()
    out["condition_number"] = float(eig[-1] / eig[0]) if eig[0] > 0 else None
    if not eig[0] > EIG_RATIO_MIN * eig[-1]:
        out["invalid_reason"] = "not positive definite (relative eigenvalue criterion)"
        return out
    try:
        np.linalg.cholesky(info)
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError as exc:
        out["invalid_reason"] = f"factorisation failed: {exc}"
        return out
    residual = float(np.max(np.abs(info @ cov - np.eye(2))))
    out["inversion_residual_max"] = residual
    symmetric = abs(cov[0, 1] - cov[1, 0]) <= INVERSION_TOL * np.max(np.abs(cov))
    if not (residual <= INVERSION_TOL and symmetric and np.all(np.diag(cov) > 0)):
        out["invalid_reason"] = "inverse fails the residual / symmetry / positive-diagonal check"
        return out
    se = np.sqrt(np.diag(cov))
    bands = []
    for s in band_scores:
        g = np.array([float(platt_logit(np.array([s]))[0]), 1.0])
        eta, se_eta = float(a * g[0] + b), float(np.sqrt(g @ cov @ g))
        low, mid, high = (float(v) for v in _safe_sigmoid(np.array([eta - Z_DELTA * se_eta, eta, eta + Z_DELTA * se_eta])))
        bands.append({"s": s, "pd": mid, "eta": eta, "se_eta": se_eta, "low": low, "high": high})
    out.update(valid=True, se_A=float(se[0]), se_B=float(se[1]), corr=float(cov[0, 1] / (se[0] * se[1])), pd_bands=bands)
    return out


# ---------------------------------------------------------------- paired i.i.d. case bootstrap
def bootstrap_ci(y: np.ndarray, probs: Mapping[str, np.ndarray], months: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    """Percentile 95 % CI of AP, Brier, log loss, ECE and calibration gaps; the same indices for every metric and score type."""
    y = np.asarray(y, dtype=np.int32)
    names, month_code = np.unique(np.asarray(months), return_inverse=True)
    n, n_m = len(y), len(names)

    def metrics(yy: np.ndarray, pp: np.ndarray, mc: np.ndarray) -> dict[str, float]:
        count = np.bincount(mc, minlength=n_m)
        with np.errstate(invalid="ignore", divide="ignore"):
            gaps = (np.bincount(mc, weights=pp, minlength=n_m) - np.bincount(mc, weights=yy, minlength=n_m)) / count
        out = {"ap": float(average_precision_score(yy, pp)), "brier": compute_brier_score(yy, pp), "log_loss": compute_log_loss(yy, pp),
               "ece_10": ece_from_bins(yy, pp), "calibration_gap_all": float(pp.mean() - yy.mean())}
        out.update({f"calibration_gap_{names[i]}": float(gaps[i]) for i in range(n_m)})
        return out

    point = {k: metrics(y, np.asarray(p, dtype=np.float64), month_code) for k, p in probs.items()}
    draws: dict[str, dict[str, list[float]]] = {k: {m: [] for m in point[k]} for k in probs}
    rng = np.random.default_rng(seed)
    degenerate = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n, dtype=np.int32)
        yy = y[idx]
        if yy.min() == yy.max():
            degenerate += 1
            continue
        mc = month_code[idx]
        for k, p in probs.items():
            for m, v in metrics(yy, p[idx], mc).items():
                draws[k][m].append(v)
    month_n = {str(names[i]): int(c) for i, c in enumerate(np.bincount(month_code, minlength=n_m))}
    rows = []
    for k in probs:
        for m, est in point[k].items():
            low, high = np.quantile(np.asarray(draws[k][m]), [0.025, 0.975], method="linear")
            month = m.removeprefix("calibration_gap_")
            low_n = month in month_n and month_n[month] < 10_000
            rows.append({"score_type": k, "metric": m, "estimate": est, "ci_low": float(low), "ci_high": float(high),
                         "flag": "LOW_N" if low_n else ""})
    return {"B": n_boot, "seed": seed, "degenerate": degenerate, "month_rows": month_n, "ci": rows}
