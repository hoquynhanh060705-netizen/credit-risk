"""Self-contained Kaggle GPU script for Gold PIT1 Completion Suite (DEC-EXP-023).

Upload `data/processed/gold_pit1_completion/matrix/` as a private Kaggle Dataset,
enable GPU T4, and run:
    !python kaggle_pit1_completion_suite.py

Outputs are written to `/kaggle/working/pit1_completion_output/` (or `--out-dir`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from torch import nn

DEC_ID = "DEC-EXP-023"
LABEL = "POST-LOCKBOX EXPLORATORY"
SPLITS = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION")
STEM = {"TRAIN_FIT": "train_fit", "TRAIN_STOP": "train_stop", "VALIDATION": "validation"}
PROB_MIN, PROB_MAX, LOGIT_CLIP = 1e-6, 1.0 - 1e-6, 1e-7

UNRESOLVED18 = frozenset({
    "bureau_total_debt", "bureau_current_debt", "bureau_active_credits_count", "num_dependents",
    "static_demographic_change_flag", "static_employment_length_change_flag",
    "static_same_email_application_count", "static_same_phone_application_count",
    "static_same_employer_applications_30d", "static_same_employer_applications_7d",
    "static_same_mobile_application_count", "static_home_phone_count",
    "static_same_mobile_person_count", "static_previous_annuity_max",
    "static_historical_principal_debt_max", "ratio_total_debt_to_annual_income",
    "ratio_current_debt_to_total_debt", "ratio_balance_to_current_debt",
})
D03_COLS = frozenset({
    "has_d03_person_records", "applicant_age", "gender", "education_level", "marital_status",
    "income_source_type", "main_monthly_income", "employment_length", "requested_credit_amount",
    "requested_annuity", "debt_service_ratio", "credit_to_income_ratio",
})
D06_COLS = frozenset({
    "person_record_count", "person_main_income_mean", "person_applicant_children_max",
    "person_contact_role_nunique", "person_relationship_415_nunique", "person_education_nunique",
    "person_reference_contact_observed_count", "person_remitter_observed_count",
    "person_main_income_missing_ratio",
})
D07_AVAIL_COLS = frozenset({
    "static_card_type", "static_credit_type", "static_application_process_type", "static_cross_sell_flag",
})
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 400, "learning_rate": 0.04, "num_leaves": 45, "min_child_samples": 200,
    "random_state": 42, "n_jobs": 4, "deterministic": True, "force_col_wise": True,
    "verbosity": -1, "class_weight": None, "colsample_bytree": 0.8825,
    "subsample": 0.7816, "subsample_freq": 1, "reg_alpha": 5.08904, "reg_lambda": 0.81113,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_matrix_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for cand in sorted(Path("/kaggle/input").rglob("matrix_manifest.json")):
        return cand.parent
    raise FileNotFoundError("Could not find matrix_manifest.json under /kaggle/input; pass --matrix-dir")


def define_feature_sets(manifest_columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
    cols124 = tuple(manifest_columns)
    assert len(cols124) == 124 and len(set(cols124)) == 124
    cols106 = tuple(c for c in cols124 if c not in UNRESOLVED18)
    assert len(cols106) == 106
    cols38 = tuple(
        c for c in cols106
        if c in ("has_d01_applprev_records", "d01_applprev_record_count", "pit_applprev_applications_30d")
        or ("d01_applprev_annuity_853A_" in c)
        or ("d01_applprev_credamount_590A_" in c)
        or c in D03_COLS or c in D06_COLS or c in D07_AVAIL_COLS
    )
    assert len(cols38) == 38, f"Expected 38 Clean38 cols, got {len(cols38)}"
    return {"Clean38": cols38, "Comp106": cols106, "Comp124": cols124}


def safe_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return np.log(pc / (1.0 - pc))


def safe_sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def fit_platt(raw_stop: np.ndarray, y_stop: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    z = safe_logit(raw_stop).reshape(-1, 1)
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000).fit(z, y_stop)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if a <= 0:
        raise ValueError(f"Non-positive Platt slope A={a:.6f}")
    return {"A": a, "B": b}, np.clip(safe_sigmoid(a * z.ravel() + b), PROB_MIN, PROB_MAX)


def apply_platt(params: dict[str, float], raw: np.ndarray) -> np.ndarray:
    return np.clip(safe_sigmoid(params["A"] * safe_logit(raw) + params["B"]), PROB_MIN, PROB_MAX)


def compute_ece10(y: np.ndarray, p: np.ndarray) -> float:
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 11)))
    ece = 0.0
    for i in range(len(edges) - 1):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == len(edges) - 2 else p < edges[i + 1])
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def compute_psi(base: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    edges = np.unique(np.quantile(base, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b_cnt = np.histogram(base, bins=edges)[0] / len(base)
    c_cnt = np.histogram(cur, bins=edges)[0] / len(cur)
    b_cnt = np.clip(b_cnt, 1e-6, None)
    c_cnt = np.clip(c_cnt, 1e-6, None)
    return float(np.sum((c_cnt - b_cnt) * np.log(c_cnt / b_cnt)))


def delong_paired(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict[str, float]:
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())
    def _midrank(x: np.ndarray) -> np.ndarray:
        return stats.rankdata(x, method="average")
    def _fast_delong(preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = preds.shape[0]
        tx = np.vstack([_midrank(preds[i, pos]) for i in range(k)])
        ty = np.vstack([_midrank(preds[i, neg]) for i in range(k)])
        tz = np.vstack([_midrank(preds[i]) for i in range(k)])
        aucs = (tz[:, pos].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)
        v01 = (tz[:, pos] - tx) / n
        v10 = 1.0 - (tz[:, neg] - ty) / m
        sx = np.cov(v01)
        sy = np.cov(v10)
        return aucs, sx / m + sy / n
    aucs, cov = _fast_delong(np.vstack([s1, s2]))
    diff = float(aucs[0] - aucs[1])
    var = max(float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]), 1e-18)
    z = diff / math.sqrt(var)
    p = float(2 * stats.norm.sf(abs(z)))
    return {"auc_1": float(aucs[0]), "auc_2": float(aucs[1]), "auc_diff": diff, "z_score": z, "p_value": p}


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        out[k] = {"p_raw": p, "p_adj": adj, "reject": bool(adj < alpha)}
    return out


# ---- TabM-mini + PLE (mirrors src/credit_risk/models/tabm.py) ----------------------------------------------
class TabMPreprocessor:
    def __init__(self, vocab: dict[str, list[str]], n_bins: int = 16) -> None:
        self.vocab = {c: list(v) for c, v in vocab.items()}
        self.cat_cols = list(self.vocab)
        self.n_bins = n_bins
        self.num_cols: list[str] = []
        self.missing_cols: list[str] = []
        self.medians = np.empty(0, dtype=np.float32)
        self.bin_edges = np.empty((0, n_bins + 1), dtype=np.float32)

    def fit(self, df: pd.DataFrame) -> "TabMPreprocessor":
        self.num_cols = [c for c in df.columns if c not in self.vocab]
        x = df[self.num_cols].to_numpy(dtype=np.float32, copy=True)
        nan = np.isnan(x)
        self.missing_cols = [c for c, has in zip(self.num_cols, nan.any(axis=0)) if has]
        x[:, nan.all(axis=0)] = 0.0
        del nan
        self.medians = np.nanmedian(x, axis=0).astype(np.float32)
        edges = np.nanquantile(x, np.linspace(0.0, 1.0, self.n_bins + 1), axis=0).T
        self.bin_edges = np.maximum.accumulate(edges, axis=1).astype(np.float32)
        return self

    @property
    def n_aux(self) -> int:
        return len(self.missing_cols) + sum(len(v) + 1 for v in self.vocab.values())

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x_num = df[self.num_cols].to_numpy(dtype=np.float32, copy=True)
        nan = np.isnan(x_num)
        flags = nan[:, [self.num_cols.index(c) for c in self.missing_cols]]
        np.copyto(x_num, np.broadcast_to(self.medians, x_num.shape), where=nan)
        x_aux = np.zeros((len(df), self.n_aux), dtype=np.float32)
        x_aux[:, : len(self.missing_cols)] = flags
        offset, rows = len(self.missing_cols), np.arange(len(df))
        for col, cats in self.vocab.items():
            codes = pd.Index(cats, dtype=object).get_indexer(df[col].astype(object).to_numpy())
            codes[codes < 0] = len(cats)
            x_aux[rows, offset + codes] = 1.0
            offset += len(cats) + 1
        return x_num, x_aux


class PiecewiseLinearEmbedding(nn.Module):
    def __init__(self, bin_edges: np.ndarray, d_emb: int = 4) -> None:
        super().__init__()
        edges = torch.as_tensor(np.asarray(bin_edges), dtype=torch.float32)
        self.register_buffer("lower", edges[:, :-1].clone())
        self.register_buffer("width", torch.clamp(edges[:, 1:] - edges[:, :-1], min=1e-6))
        n_num, n_bins = self.lower.shape
        bound = 1.0 / np.sqrt(n_bins)
        self.weight = nn.Parameter(torch.empty(n_num, n_bins, d_emb).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_num, d_emb).uniform_(-bound, bound))

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(x_num.device.type, enabled=False):
            x_num = x_num.float()
            ple = torch.clamp((x_num.unsqueeze(-1) - self.lower) / self.width, 0.0, 1.0)
            return F.silu(torch.einsum("bnt,nte->bne", ple, self.weight) + self.bias).flatten(1)


class TabMBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.fc1(self.norm(x))))
        return x + self.drop(self.fc2(h))


class TabMModel(nn.Module):
    def __init__(self, bin_edges: np.ndarray, n_aux: int, k: int = 16, d_emb: int = 4, d_hidden: int = 256,
                 n_blocks: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.k = k
        self.num_emb = PiecewiseLinearEmbedding(bin_edges, d_emb=d_emb)
        in_dim = bin_edges.shape[0] * d_emb + n_aux
        self.adapter = nn.Parameter(torch.randint(0, 2, (k, in_dim), dtype=torch.float32) * 2.0 - 1.0)
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.blocks = nn.ModuleList([TabMBlock(d_hidden, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_hidden)
        self.head_w = nn.Parameter(torch.empty(k, d_hidden).normal_(0.0, 0.02))
        self.head_b = nn.Parameter(torch.zeros(k))

    def forward(self, x_num: torch.Tensor, x_aux: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.num_emb(x_num), x_aux], dim=1)
        x = x.unsqueeze(1) * self.adapter.unsqueeze(0)
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        return torch.einsum("bkd,kd->bk", h, self.head_w) + self.head_b


@torch.no_grad()
def predict_tabm(model: TabMModel, x_num: np.ndarray, x_aux: np.ndarray, device: torch.device, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = np.empty(len(x_num), dtype=np.float64)
    for s in range(0, len(x_num), bs):
        xb = torch.from_numpy(x_num[s:s + bs]).to(device, non_blocking=True)
        ab = torch.from_numpy(x_aux[s:s + bs]).to(device, non_blocking=True)
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(xb, ab)
        out[s:s + bs] = torch.sigmoid(logits.float()).mean(dim=1).cpu().numpy()
    return np.clip(out, PROB_MIN, PROB_MAX)


# ---- Data helpers -------------------------------------------------------------------------------------------
def load_split_df(matrix_dir: Path, split: str, cols: tuple[str, ...], vocab: dict[str, list[str]], ids: np.ndarray) -> pd.DataFrame:
    path = matrix_dir / f"X_{STEM[split]}_pit1_completion.parquet"
    df = pq.read_table(path, columns=["case_id", *cols]).to_pandas()
    assert np.array_equal(df["case_id"].to_numpy(dtype=np.int64), ids)
    df = df.drop(columns=["case_id"])
    for c, cats in vocab.items():
        if c in df.columns:
            df[c] = df[c].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
    return df


def save_preds(path: Path, cid: np.ndarray, y: np.ndarray, raw: np.ndarray, cal: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"case_id": cid, "y_true": y, "raw_pd": raw, "calibrated_pd": cal}).to_parquet(path, index=False)


# ---- Runners ------------------------------------------------------------------------------------------------
def run_lgbm(name: str, cols: tuple[str, ...], seed: int, matrix_dir: Path, vocab: dict, labels: dict, out_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    xf = load_split_df(matrix_dir, "TRAIN_FIT", cols, vocab, labels["TRAIN_FIT"][0])
    xs = load_split_df(matrix_dir, "TRAIN_STOP", cols, vocab, labels["TRAIN_STOP"][0])
    yf, ys = labels["TRAIN_FIT"][1], labels["TRAIN_STOP"][1]
    params = {**LGBM_PARAMS, "random_state": seed}
    m = lgb.LGBMClassifier(**params)
    m.fit(xf, yf, eval_set=[(xs, ys)], eval_metric="binary_logloss", callbacks=[lgb.early_stopping(30, verbose=False)])
    del xf; gc.collect()
    rs = m.predict_proba(xs)[:, 1]
    del xs; gc.collect()
    xv = load_split_df(matrix_dir, "VALIDATION", cols, vocab, labels["VALIDATION"][0])
    rv = m.predict_proba(xv)[:, 1]
    del xv; gc.collect()
    cal_p, cs = fit_platt(rs, ys)
    cv = apply_platt(cal_p, rv)
    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.txt").write_text(m.booster_.model_to_string(), encoding="utf-8")
    (d / "calibrator.json").write_text(json.dumps(cal_p, indent=2), encoding="utf-8")
    save_preds(d / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], ys, rs, cs)
    save_preds(d / "predictions_validation.parquet", labels["VALIDATION"][0], labels["VALIDATION"][1], rv, cv)
    return {"name": name, "seed": seed, "n_features": len(cols), "best_iter": int(m.best_iteration_ or 400), "seconds": round(time.monotonic() - t0, 1)}


def run_lr(cols: tuple[str, ...], matrix_dir: Path, vocab: dict, labels: dict, out_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    xf = load_split_df(matrix_dir, "TRAIN_FIT", cols, vocab, labels["TRAIN_FIT"][0])
    yf = labels["TRAIN_FIT"][1]
    # Winsorize + median impute + standardize + missing flag + one-hot
    parts: list[dict[str, Any]] = []
    n = len(xf)
    for f in xf.columns:
        s = xf[f]
        if isinstance(s.dtype, pd.CategoricalDtype):
            counts = {lv: int((s.astype(object) == lv).sum()) for lv in s.cat.categories}
            if s.isna().any():
                counts[None] = int(s.isna().sum())
            ref = max(counts, key=counts.__getitem__)
            for lv, cnt in counts.items():
                if lv != ref and cnt >= 1000 and n - cnt >= 1000:
                    parts.append({"kind": "level", "feature": f, "level": lv})
        else:
            v = s.to_numpy(dtype=np.float64, na_value=np.nan)
            nan = np.isnan(v)
            if not nan.all():
                low, high = (float(q) for q in np.quantile(v[~nan], (0.005, 0.995)))
                med = float(np.median(v[~nan]))
                w = np.clip(v, low, high)
                w[nan] = med
                sd = float(np.std(w))
                if sd > 0:
                    parts.append({"kind": "num", "feature": f, "low": low, "high": high, "median": med, "mean": float(np.mean(w)), "sd": sd})
                mc = int(nan.sum())
                if mc >= 1000 and n - mc >= 1000:
                    parts.append({"kind": "missing", "feature": f})

    def _xmat(df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), 1 + len(parts)), dtype=np.float32)
        out[:, 0] = 1.0
        for j, p in enumerate(parts, start=1):
            col = df[p["feature"]]
            if p["kind"] == "level":
                out[:, j] = col.isna().to_numpy(np.float32) if p["level"] is None else (col.astype(object) == p["level"]).to_numpy(np.float32)
            elif p["kind"] == "missing":
                out[:, j] = np.isnan(col.to_numpy(dtype=np.float64, na_value=np.nan)).astype(np.float32)
            else:
                v = np.clip(col.to_numpy(dtype=np.float64, na_value=np.nan), p["low"], p["high"])
                v[np.isnan(v)] = p["median"]
                out[:, j] = ((v - p["mean"]) / p["sd"]).astype(np.float32)
        return out

    X_fit = _xmat(xf)
    del xf; gc.collect()
    # Damped Newton-Raphson logistic MLE (chunked)
    theta = np.zeros(X_fit.shape[1], dtype=np.float64)
    theta[0] = math.log(yf.mean() / (1.0 - yf.mean()))
    def _ll(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        ll = 0.0
        g = np.zeros(len(th), dtype=np.float64)
        H = np.zeros((len(th), len(th)), dtype=np.float64)
        for i in range(0, len(X_fit), 100_000):
            xb = X_fit[i:i + 100_000].astype(np.float64)
            yb = yf[i:i + 100_000]
            eta = np.clip(xb @ th, -30.0, 30.0)
            p = expit(eta)
            ll += float(np.sum(yb * eta - np.logaddexp(0.0, eta)))
            g += xb.T @ (yb - p)
            w = p * (1.0 - p)
            H += (xb * w[:, None]).T @ xb
        return ll, g, H

    ll, g, H = _ll(theta)
    it = 0
    for it in range(1, 36):
        if np.linalg.norm(g) / len(yf) < 1e-9:
            break
        step = np.linalg.solve(H + 1e-8 * np.eye(len(theta)), g)
        alpha = 1.0
        while alpha > 1e-6:
            cand = theta + alpha * step
            ll_new, g_new, H_new = _ll(cand)
            if np.isfinite(ll_new) and ll_new >= ll:
                theta, ll, g, H = cand, ll_new, g_new, H_new
                break
            alpha *= 0.5
        if alpha <= 1e-6:
            break
    del X_fit; gc.collect()

    def _score(sp: str) -> np.ndarray:
        df = load_split_df(matrix_dir, sp, cols, vocab, labels[sp][0])
        X = _xmat(df)
        del df; gc.collect()
        return expit(X.astype(np.float64) @ theta)

    rs, rv = _score("TRAIN_STOP"), _score("VALIDATION")
    cal_p, cs = fit_platt(rs, labels["TRAIN_STOP"][1])
    cv = apply_platt(cal_p, rv)
    d = out_dir / "lr_106"
    d.mkdir(parents=True, exist_ok=True)
    (d / "lr_summary.json").write_text(json.dumps({"n_design_cols": len(theta), "iterations": it, "grad_norm_per_row": float(np.linalg.norm(g) / len(yf))}, indent=2), encoding="utf-8")
    save_preds(d / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], labels["TRAIN_STOP"][1], rs, cs)
    save_preds(d / "predictions_validation.parquet", labels["VALIDATION"][0], labels["VALIDATION"][1], rv, cv)
    return {"name": "lr_106", "n_features": len(cols), "n_design_cols": len(theta), "iterations": it, "seconds": round(time.monotonic() - t0, 1)}


def run_tabm_seeds(cols: tuple[str, ...], seeds: list[int], matrix_dir: Path, vocab: dict, labels: dict, out_dir: Path, device: torch.device, epochs: int = 25) -> dict[str, Any]:
    t0 = time.monotonic()
    sub_vocab = {c: v for c, v in vocab.items() if c in cols}
    xf = load_split_df(matrix_dir, "TRAIN_FIT", cols, sub_vocab, labels["TRAIN_FIT"][0])
    pre = TabMPreprocessor(sub_vocab).fit(xf)
    xnf, xaf = pre.transform(xf)
    del xf; gc.collect()
    xs = load_split_df(matrix_dir, "TRAIN_STOP", cols, sub_vocab, labels["TRAIN_STOP"][0])
    xns, xas = pre.transform(xs)
    del xs; gc.collect()
    xv = load_split_df(matrix_dir, "VALIDATION", cols, sub_vocab, labels["VALIDATION"][0])
    xnv, xav = pre.transform(xv)
    del xv; gc.collect()

    yf = labels["TRAIN_FIT"][1].astype(np.float32)
    ys = labels["TRAIN_STOP"][1]
    stop_preds, val_preds = [], []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TabMModel(pre.bin_edges, pre.n_aux, k=16, d_emb=4, d_hidden=256, n_blocks=3, dropout=0.15).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        rng = np.random.default_rng(seed)
        best_auc, no_imp, best_state, best_s = -1.0, 0, None, None
        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(len(yf))
            for s in range(0, len(perm), 1024):
                idx = perm[s:s + 1024]
                xb = torch.from_numpy(xnf[idx]).to(device, non_blocking=True)
                ab = torch.from_numpy(xaf[idx]).to(device, non_blocking=True)
                yb = torch.from_numpy(yf[idx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                    logits = model(xb, ab)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), yb.unsqueeze(1).expand_as(logits))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            s_stop = predict_tabm(model, xns, xas, device)
            auc = float(roc_auc_score(ys, s_stop))
            if auc > best_auc + 1e-6:
                best_auc, no_imp = auc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_s = s_stop
            else:
                no_imp += 1
                if no_imp >= 5:
                    break
        model.load_state_dict(best_state)
        v_pred = predict_tabm(model, xnv, xav, device)
        stop_preds.append(best_s)
        val_preds.append(v_pred)
        print(f"  [tabm seed={seed}] best_stop_auc={best_auc:.6f} val_auc={roc_auc_score(labels['VALIDATION'][1], v_pred):.6f}", flush=True)
        del model, opt, scaler; gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rs_avg = np.mean(stop_preds, axis=0)
    rv_avg = np.mean(val_preds, axis=0)
    cal_p, cs_avg = fit_platt(rs_avg, ys)
    cv_avg = apply_platt(cal_p, rv_avg)
    d = out_dir / "tabm_106"
    d.mkdir(parents=True, exist_ok=True)
    (d / "calibrator.json").write_text(json.dumps(cal_p, indent=2), encoding="utf-8")
    save_preds(d / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], ys, rs_avg, cs_avg)
    save_preds(d / "predictions_validation.parquet", labels["VALIDATION"][0], labels["VALIDATION"][1], rv_avg, cv_avg)
    return {"name": "tabm_106", "seeds": seeds, "seconds": round(time.monotonic() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/pit1_completion_output"))
    ap.add_argument("--tabm-seeds", default="42,43,44")
    ap.add_argument("--tabm-epochs", type=int, default=25)
    ap.add_argument("--lgbm-stability-seeds", default="42,43,44,45,46")
    args = ap.parse_args()

    matrix_dir = find_matrix_dir(args.matrix_dir)
    manifest = json.loads((matrix_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_rows"] == 0, "SAFE-01 violation"
    for fn, meta in manifest["files"].items():
        assert sha256_file(matrix_dir / fn) == meta["sha256"], f"SHA mismatch: {fn}"
    vocab = json.loads((matrix_dir / manifest["categorical_vocabulary_file"]).read_text(encoding="utf-8"))
    fsets = define_feature_sets(manifest["columns"])
    labels = {}
    for sp in SPLITS:
        df = pd.read_parquet(matrix_dir / f"y_{STEM[sp]}_pit1_completion.parquet")
        labels[sp] = (df["case_id"].to_numpy(dtype=np.int64), df["target"].to_numpy(dtype=np.int32), pd.to_datetime(df["date_decision"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] matrix={matrix_dir} device={device}", flush=True)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = [
        run_lgbm("lgbm_38", fsets["Clean38"], 42, matrix_dir, vocab, labels, out_dir),
        run_lgbm("lgbm_106", fsets["Comp106"], 42, matrix_dir, vocab, labels, out_dir),
        run_lgbm("lgbm_124", fsets["Comp124"], 42, matrix_dir, vocab, labels, out_dir),
        run_lr(fsets["Comp106"], matrix_dir, vocab, labels, out_dir),
        run_tabm_seeds(fsets["Comp106"], [int(s) for s in args.tabm_seeds.split(",")], matrix_dir, vocab, labels, out_dir, device, args.tabm_epochs),
    ]

    # 5-seed Decision Stability for lgbm_106
    stab_seeds = [int(s) for s in args.lgbm_stability_seeds.split(",")]
    stab_pds = []
    for s in stab_seeds:
        if s == 42:
            stab_pds.append(pd.read_parquet(out_dir / "lgbm_106" / "predictions_validation.parquet")["calibrated_pd"].to_numpy())
        else:
            run_lgbm(f"lgbm_106_seed{s}", fsets["Comp106"], s, matrix_dir, vocab, labels, out_dir)
            stab_pds.append(pd.read_parquet(out_dir / f"lgbm_106_seed{s}" / "predictions_validation.parquet")["calibrated_pd"].to_numpy())
    cuts4 = np.array([0.03, 0.08, 0.15])
    codes4 = np.vstack([np.searchsorted(cuts4, p, side="right") for p in stab_pds])
    tier_flip = float(np.mean(codes4.min(axis=0) != codes4.max(axis=0)))
    cuts3 = np.array([0.03, 0.15])
    codes3 = np.vstack([np.searchsorted(cuts3, p, side="right") for p in stab_pds])
    action_flip = float(np.mean(codes3.min(axis=0) != codes3.max(axis=0)))

    # Blend lgbm_106 + tabm_106
    ys, yv = labels["TRAIN_STOP"][1], labels["VALIDATION"][1]
    ps_lgbm = pd.read_parquet(out_dir / "lgbm_106" / "predictions_train_stop.parquet")["raw_pd"].to_numpy()
    pv_lgbm = pd.read_parquet(out_dir / "lgbm_106" / "predictions_validation.parquet")["raw_pd"].to_numpy()
    ps_tabm = pd.read_parquet(out_dir / "tabm_106" / "predictions_train_stop.parquet")["raw_pd"].to_numpy()
    pv_tabm = pd.read_parquet(out_dir / "tabm_106" / "predictions_validation.parquet")["raw_pd"].to_numpy()
    ens_lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000).fit(np.column_stack([safe_logit(ps_lgbm), safe_logit(ps_tabm)]), ys)
    b0 = float(ens_lr.intercept_[0])
    b1, b2 = float(ens_lr.coef_[0, 0]), float(ens_lr.coef_[0, 1])
    bs_blend = np.clip(safe_sigmoid(b0 + b1 * safe_logit(ps_lgbm) + b2 * safe_logit(ps_tabm)), PROB_MIN, PROB_MAX)
    bv_blend = np.clip(safe_sigmoid(b0 + b1 * safe_logit(pv_lgbm) + b2 * safe_logit(pv_tabm)), PROB_MIN, PROB_MAX)
    (out_dir / "blend_106").mkdir(parents=True, exist_ok=True)
    save_preds(out_dir / "blend_106" / "predictions_train_stop.parquet", labels["TRAIN_STOP"][0], ys, bs_blend, bs_blend)
    save_preds(out_dir / "blend_106" / "predictions_validation.parquet", labels["VALIDATION"][0], yv, bv_blend, bv_blend)

    # Evaluation
    names = ["lgbm_38", "lgbm_106", "lgbm_124", "lr_106", "tabm_106", "blend_106"]
    raw_v, cal_v, rows = {}, {}, []
    for nm in names:
        df_s = pd.read_parquet(out_dir / nm / "predictions_train_stop.parquet")
        df_v = pd.read_parquet(out_dir / nm / "predictions_validation.parquet")
        rv, cv, cs = df_v["raw_pd"].to_numpy(), df_v["calibrated_pd"].to_numpy(), df_s["calibrated_pd"].to_numpy()
        raw_v[nm], cal_v[nm] = rv, cv
        sl = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500).fit(safe_logit(cv).reshape(-1, 1), yv)
        app = cv < 0.03
        rows.append({
            "model": nm, "val_roc_auc": float(roc_auc_score(yv, rv)), "val_pr_auc": float(average_precision_score(yv, rv)),
            "val_log_loss": float(log_loss(yv, cv)), "val_brier": float(brier_score_loss(yv, cv)),
            "val_ece10": compute_ece10(yv, cv), "cal_slope": float(sl.coef_[0, 0]), "cal_intercept": float(sl.intercept_[0]),
            "psi_stop_to_val": compute_psi(cs, cv), "approved_share_lt_3pct": float(app.mean()),
            "bad_rate_approved_lt_3pct": float(yv[app].mean()) if app.any() else None,
        })

    pairs = {"lgbm_106_vs_38": ("lgbm_106", "lgbm_38"), "lgbm_124_vs_106": ("lgbm_124", "lgbm_106"),
             "lgbm_106_vs_lr_106": ("lgbm_106", "lr_106"), "tabm_106_vs_lgbm_106": ("tabm_106", "lgbm_106"),
             "blend_106_vs_lgbm_106": ("blend_106", "lgbm_106")}
    dl = {k: delong_paired(yv, raw_v[a], raw_v[b]) for k, (a, b) in pairs.items()}
    hm = holm_bonferroni({k: v["p_value"] for k, v in dl.items()})
    delong_out = {k: {**dl[k], **hm[k]} for k in pairs}

    summary = {
        "dec_id": DEC_ID, "label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": runs, "blend_params": {"intercept": b0, "beta_lgbm": b1, "beta_tabm": b2},
        "lgbm_106_5seed_stability": {"seeds": stab_seeds, "tier_flip_share": tier_flip, "action_flip_share": action_flip},
        "metrics": rows, "delong_holm": delong_out,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [f"# {DEC_ID} — Kaggle GPU Final Suite", "", f"**Label:** `{LABEL}` | `test_rows = 0`", "",
          f"**LGBM-106 5-Seed Stability:** tier_flip = `{tier_flip:.4%}`, action_flip = `{action_flip:.4%}`", "",
          "| Model | ROC-AUC | PR-AUC | LogLoss | Brier | ECE10 | Slope | Int | PSI | BadRate(<3%) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        br = f"{r['bad_rate_approved_lt_3pct']:.4%}" if r["bad_rate_approved_lt_3pct"] is not None else "—"
        md.append(f"| `{r['model']}` | {r['val_roc_auc']:.6f} | {r['val_pr_auc']:.6f} | {r['val_log_loss']:.6f} | {r['val_brier']:.6f} | {r['val_ece10']:.6f} | {r['cal_slope']:.4f} | {r['cal_intercept']:+.4f} | {r['psi_stop_to_val']:.4f} | {br} |")
    md += ["", "| Comparison | ΔAUC | z | p_raw | p_adj | Reject |", "|---|---:|---:|---:|---:|---|"]
    for k, v in delong_out.items():
        md.append(f"| `{k}` | {v['auc_diff']:+.6f} | {v['z_score']:+.2f} | {v['p_value']:.3e} | {v['p_adj']:.3e} | {v['reject']} |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
