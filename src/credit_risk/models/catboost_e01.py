"""E01 (SPEC-E01-CATBOOST-V1): CatBoost on the 134 W4 rev1 features with an optional time-decay sample weighting.

Windows note: CatBoost's C++ I/O breaks on non-ASCII absolute paths (this repo lives under `ĐA2`), so models are saved and
loaded through an ASCII *relative* path from a root directory, and `allow_writing_files=False` avoids `catboost_info/`.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

SPEC_ID = "SPEC-E01-CATBOOST-V1"
MISSING_TOKEN = "__MISSING__"
VALUE_PREFIX = "v:"
DAYS_PER_MONTH = 30.0

CATBOOST_PARAMS: dict = {
    "iterations": 2500, "depth": 6, "learning_rate": 0.05, "loss_function": "Logloss", "eval_metric": "AUC",
    "l2_leaf_reg": 3.0, "boosting_type": "Plain", "bootstrap_type": "Bayesian", "bagging_temperature": 1.0,
    "random_strength": 1.0, "border_count": 64, "max_ctr_complexity": 1, "one_hot_max_size": 2, "nan_mode": "Min",
    "counter_calc_method": "SkipTest", "use_best_model": True, "od_type": "Iter", "od_wait": 100,
    "thread_count": 16, "allow_writing_files": False,
}


def prepare_catboost_frame(df: pd.DataFrame, vocab: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """Map the vocabulary columns to 'v:<val>' / '__MISSING__' strings and the rest to float32 (fail-closed on +-Inf).

    Only the TRAIN_FIT vocabulary decides what is "known": NaN, unseen values and empty-vocabulary columns
    (e.g. `housing_type: []`) all become `__MISSING__`, so CatBoost never sees NaN inside `cat_features`.
    """
    cols: dict[str, np.ndarray | pd.Series] = {}
    for col in df.columns:
        if col in vocab:
            mapping = {str(v): VALUE_PREFIX + str(v) for v in vocab[col]}
            cols[col] = df[col].astype(object).map(mapping).fillna(MISSING_TOKEN).astype(str)
        else:
            num = df[col].to_numpy(dtype=np.float32)
            if np.isinf(num).any():
                raise ValueError(f"column {col!r} contains +-Inf")
            cols[col] = num
    return pd.DataFrame(cols, index=df.index)


def make_pool(frame: pd.DataFrame, vocab: Mapping[str, Sequence[str]], y: np.ndarray | None = None,
              weight: np.ndarray | None = None) -> Pool:
    cat = [c for c in frame.columns if c in vocab]
    return Pool(frame, label=y, cat_features=cat, weight=weight)


def compute_time_decay_weights(dates: pd.Series | np.ndarray, half_life_months: float | None) -> np.ndarray:
    """w_i = exp(-lambda * dm_i) / mean(exp(-lambda * dm)), dm_i = (max(dates) - t_i).days / 30, lambda = ln2 / half-life.

    `half_life_months` None or 0 means uniform weights (lambda = 0). mean(w) == 1 so the effective step size is unchanged.
    """
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    if d.isna().any():
        raise ValueError("dates contain missing values")
    if not half_life_months:
        return np.ones(len(d), dtype=np.float64)
    if half_life_months < 0:
        raise ValueError("half_life_months must be positive")
    age_months = (d.max() - d).dt.days.to_numpy(dtype=np.float64) / DAYS_PER_MONTH
    raw = np.exp(-(math.log(2.0) / half_life_months) * age_months)
    return raw / raw.mean()


def kish_effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    return float(w.sum() ** 2 / np.square(w).sum())


def train_catboost_variant(train_pool: Pool, stop_pool: Pool, seed: int, **overrides) -> CatBoostClassifier:
    """Fit with early stopping on `stop_pool` (never weighted). `overrides` e.g. iterations/thread_count for tests."""
    model = CatBoostClassifier(**{**CATBOOST_PARAMS, **overrides, "random_seed": seed})
    model.fit(train_pool, eval_set=stop_pool, verbose=False)
    return model


@contextmanager
def _chdir(root: Path) -> Iterator[None]:
    prev = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(prev)


def _ascii_relative(rel: str | Path) -> str:
    rel = Path(rel)
    if rel.is_absolute() or not str(rel).isascii():
        raise ValueError(f"CatBoost model path must be ASCII and relative, got {rel!s}")
    return rel.as_posix()


def save_catboost_relative(model: CatBoostClassifier, root: Path, rel: str | Path) -> None:
    rel_s = _ascii_relative(rel)
    with _chdir(Path(root)):
        model.save_model(rel_s, format="cbm")


def load_catboost_relative(root: Path, rel: str | Path) -> CatBoostClassifier:
    rel_s = _ascii_relative(rel)
    with _chdir(Path(root)):
        return CatBoostClassifier().load_model(rel_s, format="cbm")
