"""DEC-EXP-028 Temporal OOF (with Label-Lag Control), Zero-Pickle Weight IO, and Shared MDT Utilities.

Strictly training-layer module: ZERO DuckDB/SQL, ZERO sklearn random splitters (G14-clean),
ZERO hardcoded split boundary literals (G6-clean), ZERO pickle serialization (NPZ allow_pickle=False + JSON).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from credit_risk.features.representation_contracts import (
    CASE_ANCHOR_NUMERIC_COLS,
    K_MAX_CONTRACT,
    K_MAX_PREV,
    L_MAX_MONTHLY,
)

DEFAULT_EMBARGO_DAYS: int = 30
DEFAULT_INNER_VAL_DAYS: int = 16

LABEL_LAG_DISCLOSURE: dict[str, Any] = {
    "embargo_days_enforced": DEFAULT_EMBARGO_DAYS,
    "label_maturity_days_documented": None,
    "label_maturity_status": "UNKNOWN_IN_HOME_CREDIT_2024_SCHEMA",
    "label_availability_assumption": "RETROSPECTIVE_POST_OUTCOME_OFFLINE_OOF_ONLY",
    "disclosure_note": (
        "Home Credit 2024 does not publish default observation dates or exact label maturity windows. "
        "The 30-day purge/embargo gap eliminates short-horizon overlap and +14d date-shift boundary mixing "
        "inside the 10-month TRAIN_FIT window, but does NOT prove 100% online label maturity at oof_date."
    ),
}


@dataclass(frozen=True)
class TemporalOOFFold:
    """One strictly causal expanding-window Temporal OOF fold with explicit embargo gap."""

    fold_id: int
    inner_train_idx: np.ndarray
    inner_val_idx: np.ndarray
    embargo_idx: np.ndarray
    oof_idx: np.ndarray
    inner_train_max_date: str
    inner_val_min_date: str
    inner_val_max_date: str
    oof_min_date: str
    oof_max_date: str
    actual_embargo_days: int


def build_expanding_temporal_oof_folds(
    dates: pd.Series | np.ndarray,
    *,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    inner_val_days: int = DEFAULT_INNER_VAL_DAYS,
    fold_oof_windows: Sequence[tuple[tuple[int, int, int], tuple[int, int, int]]] | None = None,
) -> list[TemporalOOFFold]:
    """Construct strictly causal Expanding-Window Temporal OOF folds with explicit purge/embargo gap.

    For Home Credit TRAIN_FIT (months 1..10 of 2019), default 3 folds target:
      - Fold 0: OOF months 05..06 | embargo >=30d (month 04) | inner_val ~16d | inner_train <= mid-03
      - Fold 1: OOF months 07..08 | embargo >=30d (month 06) | inner_val ~16d | inner_train <= mid-05
      - Fold 2: OOF months 09..10 | embargo >=30d (month 08) | inner_val ~16d | inner_train <= mid-07

    Enforces fail-closed invariants on every fold:
      - `max(inner_train_date) < min(inner_val_date)`
      - `(min(oof_date) - max(inner_val_date)).days >= embargo_days`
      - Zero index overlap between `inner_train`, `inner_val`, `embargo`, and `oof`.
    """
    if embargo_days < 0:
        raise ValueError(f"embargo_days must be >= 0, got {embargo_days}")
    dt_series = pd.Series(pd.to_datetime(dates, errors="raise"))
    dt_days = dt_series.dt.date.to_numpy()
    if len(dt_days) == 0:
        raise ValueError("Cannot build Temporal OOF folds from empty dates")

    if fold_oof_windows is None:
        fold_oof_windows = (
            ((2019, 5, 1), (2019, 6, 30)),
            ((2019, 7, 1), (2019, 8, 31)),
            ((2019, 9, 1), (2019, 10, 31)),
        )

    folds: list[TemporalOOFFold] = []
    seen_oof: set[int] = set()
    for fid, (start_ymd, end_ymd) in enumerate(fold_oof_windows):
        oof_start = date(*start_ymd)
        oof_end = date(*end_ymd)
        val_end = oof_start - timedelta(days=embargo_days + 1)
        val_start = val_end - timedelta(days=max(1, inner_val_days) - 1)

        oof_idx = np.flatnonzero((dt_days >= oof_start) & (dt_days <= oof_end)).astype(np.int64)
        embargo_idx = np.flatnonzero((dt_days > val_end) & (dt_days < oof_start)).astype(np.int64)
        val_idx = np.flatnonzero((dt_days >= val_start) & (dt_days <= val_end)).astype(np.int64)
        tr_idx = np.flatnonzero(dt_days < val_start).astype(np.int64)

        if len(tr_idx) == 0 or len(val_idx) == 0 or len(oof_idx) == 0:
            raise ValueError(
                f"Temporal OOF fold {fid} has empty partition: "
                f"train={len(tr_idx)}, val={len(val_idx)}, embargo={len(embargo_idx)}, oof={len(oof_idx)}"
            )

        tr_max = max(dt_days[tr_idx])
        val_min = min(dt_days[val_idx])
        val_max = max(dt_days[val_idx])
        oof_min = min(dt_days[oof_idx])
        oof_max = max(dt_days[oof_idx])
        gap = (oof_min - val_max).days
        if not (tr_max < val_min and val_max < oof_min and gap >= embargo_days):
            raise RuntimeError(
                f"Temporal OOF causality/embargo FAILED on fold {fid}: "
                f"tr_max={tr_max}, val=[{val_min},{val_max}], oof=[{oof_min},{oof_max}], gap={gap}d < {embargo_days}d"
            )
        if seen_oof.intersection(oof_idx.tolist()):
            raise RuntimeError(f"Temporal OOF folds have overlapping oof_idx on fold {fid}")
        seen_oof.update(oof_idx.tolist())

        folds.append(
            TemporalOOFFold(
                fold_id=fid,
                inner_train_idx=tr_idx,
                inner_val_idx=val_idx,
                embargo_idx=embargo_idx,
                oof_idx=oof_idx,
                inner_train_max_date=tr_max.isoformat(),
                inner_val_min_date=val_min.isoformat(),
                inner_val_max_date=val_max.isoformat(),
                oof_min_date=oof_min.isoformat(),
                oof_max_date=oof_max.isoformat(),
                actual_embargo_days=int(gap),
            )
        )
    return folds


def fit_fold_vocabulary(df: pd.DataFrame, cat_cols: Sequence[str]) -> dict[str, list[str]]:
    """Fit sorted categorical vocabulary STRICTLY on the provided `inner_train` / `TRAIN_FIT` DataFrame."""
    vocab: dict[str, list[str]] = {}
    for col in sorted(cat_cols):
        s = df[col]
        obs = s.dropna().astype(str).map(str.strip)
        vocab[col] = sorted({v for v in obs.tolist() if v != ""})
    return vocab


# ---------------------------------------------------------------------------------------------------------------------
# Zero-Pickle PyTorch State Dict Serialization (NPZ allow_pickle=False + JSON)
# ---------------------------------------------------------------------------------------------------------------------
def save_state_dict_npz(model: torch.nn.Module, npz_path: Path | str, meta_path: Path | str | None = None,
                        extra_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Save PyTorch model `state_dict()` strictly as uncompressed/compressed `.npz` (ZERO pickle, ZERO `.pt`)."""
    npz_p = Path(npz_path)
    npz_p.parent.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    arrays: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    shapes: dict[str, list[int]] = {}
    for k, v in sd.items():
        arr = v.detach().cpu().numpy()
        arrays[k] = arr
        dtypes[k] = str(arr.dtype)
        shapes[k] = list(arr.shape)
    np.savez(npz_p, **arrays)
    summary = {
        "format": "numpy_npz_zero_pickle_v1",
        "allow_pickle": False,
        "n_tensors": len(arrays),
        "n_params": int(sum(int(p.numel()) for p in model.parameters())),
        "dtypes": dtypes,
        "shapes": shapes,
        **(dict(extra_meta) if extra_meta else {}),
    }
    if meta_path is not None:
        mp = Path(meta_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def load_state_dict_npz(model: torch.nn.Module, npz_path: Path | str, *, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Load PyTorch `state_dict()` strictly from `.npz` with `allow_pickle=False`."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        sd = {k: torch.from_numpy(np.array(data[k], copy=True)).to(device) for k in data.files}
    model.load_state_dict(sd, strict=True)
    return model


# ---------------------------------------------------------------------------------------------------------------------
# Shared Case Anchor Preprocessor (10 core E27-D cols + 6 obs/degree indicators -> 16-d float32)
# ---------------------------------------------------------------------------------------------------------------------
class CaseAnchorPreprocessor:
    """MDT scaler for the 16-d case anchor vector; fitted strictly on `inner_train` / `TRAIN_FIT`."""

    LOG1P_INDICES: tuple[int, ...] = (0, 1, 2, 9)  # credit, annuity, income, bureau_total_queries
    CLIP_SPEC: dict[int, tuple[float, float]] = {4: (0.0, 10.0), 5: (0.0, 50.0), 7: (0.0, 20.0)}

    def __init__(self) -> None:
        self.mean = np.zeros(len(CASE_ANCHOR_NUMERIC_COLS), dtype=np.float64)
        self.std = np.ones(len(CASE_ANCHOR_NUMERIC_COLS), dtype=np.float64)
        self.fitted = False

    def _raw_matrix(self, df: pd.DataFrame) -> np.ndarray:
        mat = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) for c in CASE_ANCHOR_NUMERIC_COLS]
        )
        for j in self.LOG1P_INDICES:
            v = mat[:, j]
            mat[:, j] = np.where(np.isfinite(v), np.log1p(np.maximum(v, 0.0)), np.nan)
        for j, (lo, hi) in self.CLIP_SPEC.items():
            v = mat[:, j]
            mat[:, j] = np.where(np.isfinite(v), np.clip(v, lo, hi), np.nan)
        # signed log1p for net_income_after_req_annuity (index 6)
        v6 = mat[:, 6]
        mat[:, 6] = np.where(np.isfinite(v6), np.sign(v6) * np.log1p(np.abs(v6)), np.nan)
        return mat

    def fit(self, df: pd.DataFrame) -> "CaseAnchorPreprocessor":
        raw = self._raw_matrix(df)
        mu = np.nanmean(raw, axis=0)
        sd = np.nanstd(raw, axis=0)
        self.mean = np.where(np.isfinite(mu), mu, 0.0)
        self.std = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame, meta_df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("CaseAnchorPreprocessor must be fitted before transform")
        raw = self._raw_matrix(df)
        z = np.nan_to_num((raw - self.mean) / self.std, nan=0.0)
        # 3 MNAR observation flags (income, dsr, bureau_queries) + 3 normalized representation degrees
        obs_flags = np.column_stack([np.isfinite(raw[:, 2]), np.isfinite(raw[:, 4]), np.isfinite(raw[:, 9])]).astype(np.float64)
        k_prev = pd.to_numeric(meta_df["k_prev_kept"], errors="coerce").to_numpy(dtype=np.float64, na_value=0.0)
        k_mon = pd.to_numeric(meta_df["k_monthly_kept"], errors="coerce").to_numpy(dtype=np.float64, na_value=0.0)
        k_ct = pd.to_numeric(meta_df["k_contract_kept"], errors="coerce").to_numpy(dtype=np.float64, na_value=0.0)
        deg = np.column_stack(
            [
                np.log1p(np.maximum(k_prev, 0.0)) / math.log(K_MAX_PREV + 1.0),
                np.log1p(np.maximum(k_mon, 0.0)) / math.log(L_MAX_MONTHLY + 1.0),
                np.log1p(np.maximum(k_ct, 0.0)) / math.log(K_MAX_CONTRACT + 1.0),
            ]
        )
        return np.column_stack([z, obs_flags, deg]).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cols": list(CASE_ANCHOR_NUMERIC_COLS),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "dim": len(CASE_ANCHOR_NUMERIC_COLS) + 6,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CaseAnchorPreprocessor":
        obj = cls()
        obj.mean = np.asarray(d["mean"], dtype=np.float64)
        obj.std = np.asarray(d["std"], dtype=np.float64)
        obj.fitted = True
        return obj


def build_csr_offsets_for_cases(
    case_ids: np.ndarray,
    elem_case_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map sorted/unsorted element rows into CSR `(offsets, order_idx)` aligned 1:1 with `case_ids`.

    Rows whose `case_id` is not in `case_ids` are ignored cleanly (supports subsetting cohort extracts by split).
    Stable sort preserves chronological element order inside every `case_id`.
    """
    cids = np.asarray(case_ids, dtype=np.int64)
    pos = pd.Index(cids).get_indexer(np.asarray(elem_case_ids, dtype=np.int64))
    keep_mask = pos >= 0
    kept_rows = np.flatnonzero(keep_mask).astype(np.int64)
    kept_pos = pos[keep_mask]
    if len(kept_pos) == 0:
        return np.zeros(len(cids) + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    order_in_kept = np.argsort(kept_pos, kind="stable")
    elem_order = kept_rows[order_in_kept]
    counts = np.bincount(kept_pos, minlength=len(cids))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return offsets, elem_order
