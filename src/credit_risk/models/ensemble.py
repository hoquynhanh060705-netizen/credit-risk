"""Heterogeneous LightGBM + TabM ensemble (Experiment E05, SPEC-E05-ENSEMBLE-V1 Rev 2).

Four strategies, every parameter fitted on TRAIN_STOP only and serialised as plain JSON (no pickle):
    equal_logit  fixed 50/50 log-odds blend + Platt
    prob_blend   convex probability blend (w by bounded Log-Loss minimisation) + Platt
    logit_stack  unregularised logistic regression on [logit(p_gbdt), logit(p_dl)] (beta_1, beta_2 > 0)
    ecdf_rank    inductive ECDF rank blend (101-point deterministic grid on ROC-AUC) + Platt
Outputs are always clipped to [1e-6, 1 - 1e-6].
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, softmax
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from credit_risk.models.calibration import (
    PROB_MAX,
    PROB_MIN,
    ProbabilityCalibrator,
    _safe_logit,
    _safe_sigmoid,
)

SPEC_ID = "SPEC-E05-ENSEMBLE-V1"
METHODS = ("equal_logit", "prob_blend", "logit_stack", "ecdf_rank")
Q_GRID = np.linspace(0.0, 1.0, 1001)  # ECDF knots
W_GRID = np.linspace(0.0, 1.0, 101)  # deterministic rank-weight grid (ROC-AUC is a step function: no scalar optimiser)


def _validated(p_gbdt: np.ndarray, p_dl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(p_gbdt, dtype=np.float64).ravel()
    b = np.asarray(p_dl, dtype=np.float64).ravel()
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: p_gbdt ({len(a)}) vs p_dl ({len(b)}).")
    if len(a) == 0:
        raise ValueError("Input arrays cannot be empty.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Input probabilities must be finite (no NaN/Inf).")
    return a, b


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, PROB_MIN, PROB_MAX)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


class HeterogeneousEnsemble:
    """Fit on (p_gbdt, p_dl, y_true) of TRAIN_STOP; `predict_proba` is purely inductive."""

    def __init__(self, method: Literal["equal_logit", "prob_blend", "logit_stack", "ecdf_rank"]) -> None:
        if method not in METHODS:
            raise ValueError(f"Unsupported ensemble method '{method}'. Choose one of {METHODS}.")
        self.method = method
        self.params: dict[str, Any] = {}
        self.calibrator: ProbabilityCalibrator | None = None
        self.is_fitted = False

    # ---- scoring helpers -------------------------------------------------------------------------------------
    def _rank_scores(self, p_gbdt: np.ndarray, p_dl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = self.params["ecdf_knots"]
        return (np.interp(p_gbdt, k["gbdt"], Q_GRID), np.interp(p_dl, k["dl"], Q_GRID))

    def _pre_calibration(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if self.method == "equal_logit":
            return _safe_sigmoid(0.5 * _safe_logit(a) + 0.5 * _safe_logit(b))
        if self.method == "prob_blend":
            w = self.params["w"]
            return (1.0 - w) * a + w * b
        if self.method == "ecdf_rank":
            ra, rb = self._rank_scores(a, b)
            w = self.params["w_rank"]
            return (1.0 - w) * ra + w * rb
        raise AssertionError(self.method)  # logit_stack has no pre-calibration stage

    # ---- fit / predict ---------------------------------------------------------------------------------------
    def fit(self, p_gbdt: np.ndarray, p_dl: np.ndarray, y_true: np.ndarray) -> HeterogeneousEnsemble:
        a, b = _validated(p_gbdt, p_dl)
        y = np.asarray(y_true, dtype=np.int32).ravel()
        if len(y) != len(a):
            raise ValueError(f"Length mismatch: y_true ({len(y)}) vs scores ({len(a)}).")
        if len(np.unique(y)) < 2:
            raise ValueError("y_true must contain both classes.")

        self.calibrator = None
        if self.method == "equal_logit":
            self.params = {"w": 0.5}
        elif self.method == "prob_blend":
            res = minimize_scalar(lambda w: _log_loss(y, (1.0 - w) * a + w * b), bounds=(0.0, 1.0), method="bounded")
            self.params = {"w": float(np.clip(res.x, 0.0, 1.0))}
        elif self.method == "logit_stack":
            z = np.column_stack([_safe_logit(a), _safe_logit(b)])
            lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000).fit(z, y)  # C=1e9 == calibration.py (no penalty FutureWarning)
            beta1, beta2, intercept = float(lr.coef_[0][0]), float(lr.coef_[0][1]), float(lr.intercept_[0])
            if beta1 <= 0.0 or beta2 <= 0.0:
                raise ValueError(f"Stacking weights must be positive (monotonicity): beta_1={beta1:.6f}, beta_2={beta2:.6f}.")
            self.params = {"beta_gbdt": beta1, "beta_dl": beta2, "intercept": intercept}
        else:  # ecdf_rank
            self.params = {"ecdf_knots": {"gbdt": np.quantile(a, Q_GRID).tolist(), "dl": np.quantile(b, Q_GRID).tolist()}}
            ra, rb = self._rank_scores(a, b)
            aucs = [roc_auc_score(y, (1.0 - w) * ra + w * rb) for w in W_GRID]
            self.params["w_rank"] = float(W_GRID[int(np.argmax(aucs))])  # first maximiser: deterministic
            self.params["train_auc_grid_max"] = float(np.max(aucs))

        if self.method != "logit_stack":
            self.calibrator = ProbabilityCalibrator("platt").fit(self._pre_calibration(a, b), y)  # raises if A <= 0
        self.is_fitted = True
        return self

    def predict_proba(self, p_gbdt: np.ndarray, p_dl: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("HeterogeneousEnsemble must be fitted before predict_proba.")
        a, b = _validated(p_gbdt, p_dl)
        if self.method == "logit_stack":
            p = _safe_sigmoid(self.params["beta_gbdt"] * _safe_logit(a) + self.params["beta_dl"] * _safe_logit(b) + self.params["intercept"])
        else:
            p = self.calibrator.predict_proba(self._pre_calibration(a, b))
        return np.clip(p, PROB_MIN, PROB_MAX)

    # ---- JSON (no pickle) ------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot export an unfitted ensemble.")
        out: dict[str, Any] = {"spec_id": SPEC_ID, "method": self.method, "params": self.params}
        if self.calibrator is not None:
            out["platt"] = self.calibrator.to_dict()
        return json.loads(json.dumps(out))  # deep copy with plain-JSON types

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HeterogeneousEnsemble:
        inst = cls(data["method"])
        inst.params = json.loads(json.dumps(data["params"]))
        if "platt" in data:
            inst.calibrator = ProbabilityCalibrator.from_dict(data["platt"])
        elif inst.method != "logit_stack":
            raise ValueError(f"'{inst.method}' needs a 'platt' block.")
        inst.is_fitted = True
        return inst

    def to_json(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path | str) -> HeterogeneousEnsemble:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Ensemble parameter file not found: {p}")
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


# ---- E03: M >= 2 family ensemble (SPEC-E03-GRAND-ENSEMBLE-V1) --------------------------------------------------------
E03_SPEC_ID = "SPEC-E03-GRAND-ENSEMBLE-V1"
E03_METHODS = ("logit_stack", "prob_blend")


def _nll_grad(params: np.ndarray, z_mat: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Stable NLL = mean(logaddexp(0, z) - y z), z = b0 + Z b, with its analytic gradient (no clipping inside the objective)."""
    z = params[0] + z_mat @ params[1:]
    resid = expit(z) - y
    return float(np.mean(np.logaddexp(0.0, z) - y * z)), np.concatenate([[resid.mean()], z_mat.T @ resid / len(y)])


def fit_logit_betas(z_mat: np.ndarray, y: np.ndarray, nonneg: bool = True) -> tuple[float, np.ndarray]:
    """Logistic regression on log-odds; nonneg=True bounds every beta_k >= 0 (monotonicity guardrail), L-BFGS-B."""
    m = z_mat.shape[1]
    x0 = np.concatenate([[float(np.log(y.mean() / (1.0 - y.mean())))], np.full(m, 1.0 / m)])
    bounds = [(None, None)] + [(0.0 if nonneg else None, None)] * m
    res = minimize(_nll_grad, x0, args=(z_mat, y), jac=True, method="L-BFGS-B", bounds=bounds)
    if not np.isfinite(res.x).all():
        raise ValueError("L-BFGS-B returned non-finite coefficients.")
    return float(res.x[0]), np.asarray(res.x[1:], dtype=np.float64)


class MultiFamilyEnsemble:
    """Non-negative log-odds stacking ("logit_stack") or convex softmax probability blend + Platt ("prob_blend") of M >= 2 models.

    Fitted on TRAIN_STOP only; inference is plain NumPy/SciPy and the parameters are JSON (no pickle). Model order is stored
    in `model_names`, and `predict_proba` re-orders the incoming dict by it, so dict insertion order can never swap the weights.
    """

    def __init__(self, method: Literal["logit_stack", "prob_blend"] = "logit_stack") -> None:
        if method not in E03_METHODS:
            raise ValueError(f"Unsupported method '{method}'. Choose one of {E03_METHODS}.")
        self.method = method
        self.model_names: list[str] = []
        self.params: dict[str, Any] = {}
        self.calibrator: ProbabilityCalibrator | None = None
        self.is_fitted = False

    @staticmethod
    def _matrix(score_dict: dict[str, np.ndarray], names: list[str] | None = None) -> tuple[list[str], np.ndarray]:
        names = list(score_dict) if names is None else names
        cols = [np.asarray(score_dict[k], dtype=np.float64).ravel() for k in names]
        if len({len(c) for c in cols}) != 1 or len(cols[0]) == 0:
            raise ValueError("All score arrays must be non-empty and have the same length.")
        mat = np.column_stack(cols)
        if not np.isfinite(mat).all() or mat.min() < 0.0 or mat.max() > 1.0:
            raise ValueError("Scores must be finite probabilities in [0, 1].")
        return names, mat

    def fit(self, score_dict: dict[str, np.ndarray], y_true: np.ndarray) -> MultiFamilyEnsemble:
        names, p = self._matrix(score_dict)
        if len(names) < 2:
            raise ValueError("At least two models are required.")
        y = np.asarray(y_true).ravel()
        if len(y) != len(p):
            raise ValueError(f"Length mismatch: y_true ({len(y)}) vs scores ({len(p)}).")
        if not np.isin(y, (0, 1)).all() or len(np.unique(y)) < 2:
            raise ValueError("y_true must be binary (0/1) and contain both classes.")
        y = y.astype(np.float64)
        self.model_names, self.calibrator = names, None
        if self.method == "logit_stack":
            b0, betas = fit_logit_betas(_safe_logit(p), y, nonneg=True)
            if betas.sum() <= 0.0:
                raise ValueError("All stacking weights collapsed to 0.")
            self.params = {"intercept": b0, "betas": dict(zip(names, betas.tolist()))}
        else:
            pc = np.clip(p, 1e-12, 1.0 - 1e-12)

            def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
                w = softmax(theta)
                q = np.clip(pc @ w, 1e-12, 1.0 - 1e-12)
                g = (q - y) / (q * (1.0 - q)) / len(y)  # dNLL/dq
                return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log1p(-q))), w * (pc.T @ g - w @ (pc.T @ g))

            res = minimize(fun, np.zeros(len(names)), jac=True, method="L-BFGS-B")
            w = softmax(res.x)
            self.params = {"weights": dict(zip(names, w.tolist()))}
            self.calibrator = ProbabilityCalibrator("platt").fit(np.clip(p @ w, PROB_MIN, PROB_MAX), y.astype(np.int32))
        self.is_fitted = True
        return self

    def predict_proba(self, score_dict: dict[str, np.ndarray]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("MultiFamilyEnsemble must be fitted before predict_proba.")
        if set(score_dict) != set(self.model_names):
            raise KeyError(f"Expected model keys {self.model_names}, got {list(score_dict)}")
        _, p = self._matrix(score_dict, self.model_names)  # fitted order, never the caller's
        if self.method == "logit_stack":
            beta = np.array([self.params["betas"][k] for k in self.model_names])
            out = expit(self.params["intercept"] + _safe_logit(p) @ beta)
        else:
            w = np.array([self.params["weights"][k] for k in self.model_names])
            out = self.calibrator.predict_proba(np.clip(p @ w, PROB_MIN, PROB_MAX))
        return np.clip(out, PROB_MIN, PROB_MAX)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot export an unfitted ensemble.")
        out: dict[str, Any] = {"spec_id": E03_SPEC_ID, "method": self.method, "model_names": self.model_names, "params": self.params}
        if self.calibrator is not None:
            out["platt"] = self.calibrator.to_dict()
        return json.loads(json.dumps(out))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiFamilyEnsemble:
        inst = cls(data["method"])
        inst.model_names, inst.params = list(data["model_names"]), json.loads(json.dumps(data["params"]))
        if inst.method == "prob_blend":
            inst.calibrator = ProbabilityCalibrator.from_dict(data["platt"])
        inst.is_fitted = True
        return inst

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path | str) -> MultiFamilyEnsemble:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---- statistical helpers -------------------------------------------------------------------------------------
def holm_bonferroni_correction(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm step-down: p_adj_(i) = max_{j<=i} min(1, (m - j + 1) * p_(j)); reject iff p_adj < alpha."""
    m = len(p_values)
    out: dict[str, dict[str, Any]] = {}
    running = 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda kv: kv[1]), start=1):
        running = max(running, min(1.0, (m - rank + 1) * float(p)))
        out[name] = {"p_raw": float(p), "p_adj": running, "reject": bool(running < alpha), "rank": rank}
    return {name: out[name] for name in p_values}  # keep caller order


def exact_binomial_sign_test(values_new: np.ndarray, values_ref: np.ndarray) -> dict[str, Any]:
    """Weekly wins/losses/ties (new vs ref) and the exact two-sided binomial p-value (ties dropped)."""
    new, ref = np.asarray(values_new, dtype=float).ravel(), np.asarray(values_ref, dtype=float).ravel()
    if len(new) != len(ref):
        raise ValueError(f"Length mismatch: {len(new)} vs {len(ref)}.")
    wins, losses = int((new > ref).sum()), int((new < ref).sum())
    n_non_ties = wins + losses
    p = float(binomtest(wins, n_non_ties, p=0.5, alternative="two-sided").pvalue) if n_non_ties else 1.0
    return {"n_weeks": len(new), "wins": wins, "losses": losses, "ties": len(new) - n_non_ties, "p_value": p}


def compute_diversity_diagnostics(y_true: np.ndarray, p_gbdt: np.ndarray, p_dl: np.ndarray) -> dict[str, float]:
    """Residual/score/log-odds correlations and the condition number of the log-odds design matrix."""
    a, b = _validated(p_gbdt, p_dl)
    y = np.asarray(y_true, dtype=np.float64).ravel()
    za, zb = _safe_logit(a), _safe_logit(b)
    design = np.column_stack([za, zb])
    standardised = (design - design.mean(axis=0)) / design.std(axis=0)
    return {
        "residual_pearson": float(pearsonr(y - a, y - b)[0]),
        "score_spearman": float(spearmanr(a, b)[0]),
        "score_pearson": float(pearsonr(a, b)[0]),
        "logodds_pearson": float(pearsonr(za, zb)[0]),
        "condition_number": float(np.linalg.cond(np.column_stack([np.ones(len(a)), design]))),
        "condition_number_standardised": float(np.linalg.cond(standardised)),
    }
