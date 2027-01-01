"""DEC-EXP-028 `E28-A`: L2-Regularized Logistic Regression on identical 199-feature `E27-D` matrix.

Algorithm-level linear baseline vs `E28-B` (TabM-mini+PLE) and frozen `E27-D` (LightGBM).
Zero DuckDB, Zero Pickle (JSON + NPZ allow_pickle=False). All stats & vocab fitted strictly on `inner_train`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_risk.models.calibration import PROB_MAX, PROB_MIN, _safe_sigmoid


class LinearTabularPreprocessor:
    """Median imputation + MNAR missing indicators + winsorized signed-log1p + z-score + One-Hot vocab."""

    def __init__(self, cat_cols: Sequence[str], num_cols: Sequence[str]) -> None:
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols)
        self.vocab: dict[str, list[str]] = {}
        self.missing_cols: list[str] = []
        self.medians = np.empty(0, dtype=np.float64)
        self.q_lo = np.empty(0, dtype=np.float64)
        self.q_hi = np.empty(0, dtype=np.float64)
        self.means = np.empty(0, dtype=np.float64)
        self.stds = np.empty(0, dtype=np.float64)
        self.fitted = False

    def fit(self, df: pd.DataFrame, *, vocab: Mapping[str, Sequence[str]] | None = None) -> "LinearTabularPreprocessor":
        # Fit fold-specific vocabulary strictly from `df` unless caller explicitly passes inner_train vocab
        if vocab is not None:
            self.vocab = {c: list(vocab[c]) for c in self.cat_cols}
        else:
            self.vocab = {}
            for col in self.cat_cols:
                obs = df[col].dropna().astype(str).map(str.strip)
                self.vocab[col] = sorted({v for v in obs.tolist() if v != ""})

        x = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) for c in self.num_cols]
        )
        nan = np.isnan(x)
        self.missing_cols = [c for c, has in zip(self.num_cols, nan.any(axis=0)) if has]
        all_nan = nan.all(axis=0)
        x[:, all_nan] = 0.0
        med = np.nanmedian(x, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        self.medians = med
        np.copyto(x, np.broadcast_to(med, x.shape), where=nan)

        q005 = np.quantile(x, 0.005, axis=0)
        q995 = np.quantile(x, 0.995, axis=0)
        self.q_lo = q005
        self.q_hi = np.maximum(q995, q005)
        xw = np.clip(x, self.q_lo, self.q_hi)
        xt = np.sign(xw) * np.log1p(np.abs(xw))
        mu = xt.mean(axis=0)
        sd = xt.std(axis=0)
        self.means = mu
        self.stds = np.where(sd > 1e-8, sd, 1.0)
        self.fitted = True
        return self

    @property
    def n_features_out(self) -> int:
        return len(self.num_cols) + len(self.missing_cols) + sum(len(v) + 1 for v in self.vocab.values())

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("LinearTabularPreprocessor must be fitted before transform")
        n = len(df)
        x = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) for c in self.num_cols]
        )
        nan = np.isnan(x)
        miss_idx = [self.num_cols.index(c) for c in self.missing_cols]
        flags = nan[:, miss_idx].astype(np.float32) if miss_idx else np.zeros((n, 0), dtype=np.float32)
        np.copyto(x, np.broadcast_to(self.medians, x.shape), where=nan)
        xw = np.clip(x, self.q_lo, self.q_hi)
        xt = np.sign(xw) * np.log1p(np.abs(xw))
        xz = ((xt - self.means) / self.stds).astype(np.float32)

        n_oh = sum(len(v) + 1 for v in self.vocab.values())
        oh = np.zeros((n, n_oh), dtype=np.float32)
        off, rows = 0, np.arange(n)
        for col in self.cat_cols:
            cats = self.vocab[col]
            raw = df[col].astype(object).to_numpy()
            clean = np.array([str(v).strip() if (v is not None and not (isinstance(v, float) and np.isnan(v))) else "" for v in raw], dtype=object)
            codes = pd.Index(cats, dtype=object).get_indexer(clean)
            codes[codes < 0] = len(cats)
            oh[rows, off + codes] = 1.0
            off += len(cats) + 1
        return np.hstack([xz, flags, oh]).astype(np.float32, copy=False)

    def save(self, dir_path: Path | str) -> None:
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "cat_cols": self.cat_cols,
            "num_cols": self.num_cols,
            "missing_cols": self.missing_cols,
            "vocab": self.vocab,
        }
        (d / "lr_preprocessor_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        np.savez(
            d / "lr_preprocessor_arrays.npz",
            medians=self.medians,
            q_lo=self.q_lo,
            q_hi=self.q_hi,
            means=self.means,
            stds=self.stds,
        )

    @classmethod
    def load(cls, dir_path: Path | str) -> "LinearTabularPreprocessor":
        d = Path(dir_path)
        meta = json.loads((d / "lr_preprocessor_meta.json").read_text(encoding="utf-8"))
        obj = cls(meta["cat_cols"], meta["num_cols"])
        obj.vocab = {c: list(v) for c, v in meta["vocab"].items()}
        obj.missing_cols = list(meta["missing_cols"])
        with np.load(d / "lr_preprocessor_arrays.npz", allow_pickle=False) as arr:
            obj.medians = arr["medians"]
            obj.q_lo = arr["q_lo"]
            obj.q_hi = arr["q_hi"]
            obj.means = arr["means"]
            obj.stds = arr["stds"]
        obj.fitted = True
        return obj


class LinearCreditModel:
    """Zero-pickle L2 Logistic Regression wrapper with exact NumPy inference parity."""

    def __init__(self, c_reg: float = 0.1, max_iter: int = 300, random_state: int = 42) -> None:
        self.c_reg = float(c_reg)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.coef = np.empty(0, dtype=np.float64)
        self.intercept: float = 0.0
        self.fitted = False

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "LinearCreditModel":
        clf = LogisticRegression(
            C=self.c_reg,
            solver="lbfgs",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        clf.fit(x_train, np.asarray(y_train, dtype=np.int32))
        self.coef = np.asarray(clf.coef_[0], dtype=np.float64).copy()
        self.intercept = float(clf.intercept_[0])
        self.fitted = True
        return self

    def predict_logit(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("LinearCreditModel must be fitted before prediction")
        return np.asarray(x, dtype=np.float64) @ self.coef + self.intercept

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.clip(_safe_sigmoid(self.predict_logit(x)), PROB_MIN, PROB_MAX)

    def save(self, dir_path: Path | str) -> None:
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        (d / "lr_model_meta.json").write_text(
            json.dumps(
                {
                    "format": "linear_lr_zero_pickle_v1",
                    "c_reg": self.c_reg,
                    "max_iter": self.max_iter,
                    "random_state": self.random_state,
                    "intercept": self.intercept,
                    "n_params": int(len(self.coef) + 1),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        np.savez(d / "lr_weights.npz", coef=self.coef, intercept=np.array([self.intercept], dtype=np.float64))

    @classmethod
    def load(cls, dir_path: Path | str) -> "LinearCreditModel":
        d = Path(dir_path)
        meta = json.loads((d / "lr_model_meta.json").read_text(encoding="utf-8"))
        obj = cls(c_reg=meta["c_reg"], max_iter=meta["max_iter"], random_state=meta["random_state"])
        with np.load(d / "lr_weights.npz", allow_pickle=False) as arr:
            obj.coef = np.array(arr["coef"], dtype=np.float64, copy=True)
            obj.intercept = float(arr["intercept"][0])
        obj.fitted = True
        return obj
