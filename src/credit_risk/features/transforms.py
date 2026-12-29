"""P1.4C: Shared, Framework-Neutral Feature Transforms for Training & Inference.

Complies strictly with G12 (no imports from `credit_risk.models`, `credit_risk.api`,
`credit_risk.experiments`, or `credit_risk.lockbox`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

EMPLOYMENT_ORDINAL: dict[str, float] = {
    "LESS_ONE": 0.0,
    "MORE_ONE": 1.0,
    "MORE_FIVE": 2.0,
}

CASE_COLS: tuple[str, ...] = (
    "requested_credit_amount",
    "requested_annuity",
    "main_monthly_income",
    "applicant_age",
    "employment_length",
    "debt_service_ratio",
    "credit_to_income_ratio",
    "bureau_total_queries",
)

DEFAULT_SEQ_CAP: int = 20


@dataclass
class RaggedSequenceView:
    """Lightweight CSR ragged sequence container shared across Training & Inference."""

    case_id: np.ndarray
    offsets: np.ndarray
    x: np.ndarray
    cdays: np.ndarray
    t0days: np.ndarray
    raw: np.ndarray

    @property
    def n_ev(self) -> np.ndarray:
        if len(self.offsets) <= 1:
            return np.zeros(0, dtype=np.int64)
        return np.diff(self.offsets)


def cap_last_k(offsets: np.ndarray, k: int = DEFAULT_SEQ_CAP) -> tuple[np.ndarray, np.ndarray]:
    """Keep the `k` LAST (closest to T0) events of every segment.

    Returns `(new_offsets, pos)` where `pos` indexes into the uncapped flat arrays.
    Handles empty offsets (`len(offsets) <= 1`), 0-event segments, and `k >= 0`.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    off = np.asarray(offsets, dtype=np.int64)
    if len(off) <= 1:
        return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    n = np.diff(off)
    if (n < 0).any():
        raise ValueError("offsets must be non-decreasing")
    keep = np.minimum(n, k)
    new = np.concatenate([[0], np.cumsum(keep)]).astype(np.int64)
    if int(new[-1]) == 0:
        return new, np.zeros(0, dtype=np.int64)
    start = off[1:] - keep
    pos = np.repeat(start, keep) + (np.arange(int(new[-1]), dtype=np.int64) - np.repeat(new[:-1], keep))
    return new, pos.astype(np.int64)


def lockbox_case_transform(
    frame: pd.DataFrame,
    *,
    case_cols: Sequence[str] = CASE_COLS,
) -> np.ndarray:
    """Transform the 8 E08 case attributes with NaN preservation and OOD category safety.

    - Known `employment_length` labels map to `{LESS_ONE: 0.0, MORE_ONE: 1.0, MORE_FIVE: 2.0}`.
    - Any unknown, NULL, missing, or unmapped `employment_length` becomes `np.nan` (no crash).
    - Monetary/count fields use `log1p(max(x, 0.0))` preserving `np.nan`.
    - Ratios clip cleanly to `[0, 10]` (`debt_service_ratio`) and `[0, 50]` (`credit_to_income_ratio`).
    """
    missing_cols = [c for c in case_cols if c not in frame.columns]
    if missing_cols:
        raise KeyError(f"Input frame missing required case columns: {missing_cols}")
    if len(frame) == 0:
        return np.empty((0, len(case_cols)), dtype=np.float64)

    numeric_vals: dict[str, np.ndarray] = {}
    for col in case_cols:
        if col == "employment_length":
            continue
        numeric_vals[col] = frame[col].to_numpy(dtype=np.float64, na_value=np.nan)

    emp = frame["employment_length"].astype(object)
    valid_emp = emp.isin(list(EMPLOYMENT_ORDINAL))
    emp_mapped = emp.where(valid_emp, other=np.nan).map(EMPLOYMENT_ORDINAL).to_numpy(dtype=np.float64, na_value=np.nan)

    def _pos_log1p(arr: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(arr, 0.0))

    return np.column_stack(
        [
            _pos_log1p(numeric_vals["requested_credit_amount"]),
            _pos_log1p(numeric_vals["requested_annuity"]),
            _pos_log1p(numeric_vals["main_monthly_income"]),
            numeric_vals["applicant_age"],
            emp_mapped,
            np.clip(numeric_vals["debt_service_ratio"], 0.0, 10.0),
            np.clip(numeric_vals["credit_to_income_ratio"], 0.0, 50.0),
            _pos_log1p(numeric_vals["bureau_total_queries"]),
        ]
    )


def cap_sequences(store: Any, k: int = DEFAULT_SEQ_CAP) -> tuple[Any, np.ndarray]:
    """Keep the `k` most recent events per case.

    Preserves historical `seq_capped = (n_raw >= k).astype(np.float64)` semantics:
    even when `n_raw == k`, `seq_capped` is `1.0` while zero events are dropped.
    When `store` is capped, returns an instance of `type(store)` if constructible with
    `(case_id, offsets, x, cdays, t0days, raw)`, else `RaggedSequenceView`.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    offsets_arr = np.asarray(store.offsets, dtype=np.int64)
    n_raw = np.diff(offsets_arr).astype(np.int64) if len(offsets_arr) > 1 else np.zeros(0, dtype=np.int64)
    capped = (n_raw >= k).astype(np.float64)
    if len(n_raw) == 0 or int(n_raw.max(initial=0)) <= k:
        return store, capped

    new_offsets, pos = cap_last_k(offsets_arr, k)
    args = (store.case_id, new_offsets, store.x[pos], store.cdays[pos], store.t0days, store.raw[pos])
    try:
        return type(store)(*args), capped
    except TypeError:
        return RaggedSequenceView(*args), capped
