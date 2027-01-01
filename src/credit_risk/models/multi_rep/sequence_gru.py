"""DEC-EXP-028 `E28-C`: Dual-Stream Time-Aware GRU (Sequence Representation).

Consumes strictly Feature Store MIT outputs (ZERO DuckDB/SQL):
  - Stream 1: `seq_applprev_pit_v2` (chronological `< T0+14d`, K<=20)
  - Stream 2: `seq_cba2_active_monthly_pit_v2` (Active Bureau A monthly `< M0`, L<=24, oldest->newest)
  - Anchor:   `case_anchor` (16-d core application features)

All scalers fit strictly on `inner_train` / `TRAIN_FIT`; padding never reaches the recurrence
(`pack_padded_sequence`) or attention weights (`finite_masked_softmax`); missing streams use
learned missing-history embeddings. Outputs ONLY scalar logits (zero averaged latent embeddings).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from credit_risk.models.calibration import PROB_MAX, PROB_MIN
from credit_risk.models.multi_rep.temporal_oof import build_csr_offsets_for_cases

NEG_MASK: float = -1e9

PREV_CONT_COLS: tuple[str, ...] = (
    "days_before_t0_eff",
    "inter_event_days",
    "credamount",
    "annuity",
    "income",
    "tenor",
    "currdebt_pit",
    "actualdpd_pit",
    "maxdpdtol_pit",
)
PREV_LOG1P_MASK: tuple[bool, ...] = (True, True, True, True, True, False, True, True, True)
PREV_FLAG_COLS: tuple[str, ...] = (
    "has_valid_debt_obs",
    "is_approved_pit",
    "is_activated_pit",
    "status_declined",
    "status_closed",
    "status_active",
    "status_tender",
)
D_PREV_IN: int = len(PREV_CONT_COLS) + len(PREV_FLAG_COLS) + 2  # +2 MNAR obs flags (credamount, debt)

MONTHLY_CONT_COLS: tuple[str, ...] = (
    "m_ago",
    "delta_m_prev",
    "n_contracts_reported",
    "dpd_max",
    "dpd_mean",
    "dpd_gt0_share",
    "overdue_sum",
    "overdue_max",
)
MONTHLY_LOG1P_MASK: tuple[bool, ...] = (True, True, True, True, True, False, True, True)
MONTHLY_FLAG_COLS: tuple[str, ...] = ("dpd_gt30_flag",)
D_MONTHLY_IN: int = len(MONTHLY_CONT_COLS) + len(MONTHLY_FLAG_COLS) + 1  # +1 dpd_diff_vs_prev


def finite_masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Finite row softmax: exact 0.0 (never NaN) when an entire sequence is empty/masked."""
    with torch.amp.autocast(scores.device.type, enabled=False):
        s = scores.float().masked_fill(~mask, NEG_MASK)
        w = torch.softmax(s, dim=1) * mask.float()
        return (w / w.sum(dim=1, keepdim=True).clamp(min=1e-12)).to(scores.dtype)


class SequenceStreamPreprocessor:
    """Fits per-feature mean/std strictly on `inner_train` events for both Sequence streams."""

    def __init__(self) -> None:
        self.prev_mean = np.zeros(len(PREV_CONT_COLS), dtype=np.float64)
        self.prev_std = np.ones(len(PREV_CONT_COLS), dtype=np.float64)
        self.mon_mean = np.zeros(len(MONTHLY_CONT_COLS) + 1, dtype=np.float64)  # +1 for dpd_diff
        self.mon_std = np.ones(len(MONTHLY_CONT_COLS) + 1, dtype=np.float64)
        self.fitted = False

    @staticmethod
    def _prev_raw_cont(df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros((0, len(PREV_CONT_COLS)), dtype=np.float64)
        out = np.empty((len(df), len(PREV_CONT_COLS)), dtype=np.float64)
        for j, (col, use_log) in enumerate(zip(PREV_CONT_COLS, PREV_LOG1P_MASK)):
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            out[:, j] = np.where(np.isfinite(v), np.log1p(np.maximum(v, 0.0)), np.nan) if use_log else v
        return out

    @staticmethod
    def _monthly_raw_cont(df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros((0, len(MONTHLY_CONT_COLS) + 1), dtype=np.float64)
        out = np.empty((len(df), len(MONTHLY_CONT_COLS) + 1), dtype=np.float64)
        for j, (col, use_log) in enumerate(zip(MONTHLY_CONT_COLS, MONTHLY_LOG1P_MASK)):
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            out[:, j] = np.where(np.isfinite(v), np.log1p(np.maximum(v, 0.0)), np.nan) if use_log else v
        # dpd_diff_vs_prev inside same case_id (df is ordered oldest->newest per case_id)
        dpd_log = out[:, 3]  # log1p(dpd_max)
        cids = df["case_id"].to_numpy(dtype=np.int64)
        diff = np.zeros(len(df), dtype=np.float64)
        if len(df) > 1:
            same = cids[1:] == cids[:-1]
            raw_d = dpd_log[1:] - dpd_log[:-1]
            diff[1:] = np.where(same & np.isfinite(raw_d), raw_d, 0.0)
        out[:, -1] = diff
        return out

    def fit(self, prev_train_df: pd.DataFrame, monthly_train_df: pd.DataFrame) -> "SequenceStreamPreprocessor":
        p_raw = self._prev_raw_cont(prev_train_df)
        if len(p_raw) > 0:
            mu = np.nanmean(p_raw, axis=0)
            sd = np.nanstd(p_raw, axis=0)
            self.prev_mean = np.where(np.isfinite(mu), mu, 0.0)
            self.prev_std = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        m_raw = self._monthly_raw_cont(monthly_train_df)
        if len(m_raw) > 0:
            mu = np.nanmean(m_raw, axis=0)
            sd = np.nanstd(m_raw, axis=0)
            self.mon_mean = np.where(np.isfinite(mu), mu, 0.0)
            self.mon_std = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        self.fitted = True
        return self

    def transform_prev(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("SequenceStreamPreprocessor not fitted")
        if len(df) == 0:
            return np.zeros((0, D_PREV_IN), dtype=np.float32)
        raw = self._prev_raw_cont(df)
        z = np.nan_to_num((raw - self.prev_mean) / self.prev_std, nan=0.0)
        obs = np.column_stack([np.isfinite(raw[:, 2]), np.isfinite(raw[:, 6])]).astype(np.float64)
        flags = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=0.0) for c in PREV_FLAG_COLS]
        )
        return np.column_stack([z, obs, flags]).astype(np.float32)

    def transform_monthly(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("SequenceStreamPreprocessor not fitted")
        if len(df) == 0:
            return np.zeros((0, D_MONTHLY_IN), dtype=np.float32)
        raw = self._monthly_raw_cont(df)
        z = np.nan_to_num((raw - self.mon_mean) / self.mon_std, nan=0.0)
        flags = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=0.0) for c in MONTHLY_FLAG_COLS]
        )
        return np.column_stack([z, flags]).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prev_mean": self.prev_mean.tolist(),
            "prev_std": self.prev_std.tolist(),
            "mon_mean": self.mon_mean.tolist(),
            "mon_std": self.mon_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SequenceStreamPreprocessor":
        obj = cls()
        obj.prev_mean = np.asarray(d["prev_mean"], dtype=np.float64)
        obj.prev_std = np.asarray(d["prev_std"], dtype=np.float64)
        obj.mon_mean = np.asarray(d["mon_mean"], dtype=np.float64)
        obj.mon_std = np.asarray(d["mon_std"], dtype=np.float64)
        obj.fitted = True
        return obj


@dataclass
class DualSequenceStore:
    """Compact CSR ragged container holding both sequence streams + case_anchor aligned to `case_ids`."""

    case_ids: np.ndarray        # (N,) int64
    case_x: np.ndarray          # (N, 16) float32
    prev_offsets: np.ndarray    # (N+1,) int64
    prev_x: np.ndarray          # (Ep, D_PREV_IN) float32
    mon_offsets: np.ndarray     # (N+1,) int64
    mon_x: np.ndarray           # (Em, D_MONTHLY_IN) float32

    @property
    def prev_len(self) -> np.ndarray:
        return np.diff(self.prev_offsets)

    @property
    def mon_len(self) -> np.ndarray:
        return np.diff(self.mon_offsets)


def build_dual_sequence_store(
    case_ids: np.ndarray,
    case_x: np.ndarray,
    prev_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    prep: SequenceStreamPreprocessor,
) -> DualSequenceStore:
    p_off, p_ord = build_csr_offsets_for_cases(case_ids, prev_df["case_id"].to_numpy(dtype=np.int64))
    p_sub = prev_df.iloc[p_ord].reset_index(drop=True) if len(p_ord) > 0 else prev_df.iloc[:0]
    p_x = prep.transform_prev(p_sub)

    m_off, m_ord = build_csr_offsets_for_cases(case_ids, monthly_df["case_id"].to_numpy(dtype=np.int64))
    m_sub = monthly_df.iloc[m_ord].reset_index(drop=True) if len(m_ord) > 0 else monthly_df.iloc[:0]
    m_x = prep.transform_monthly(m_sub)
    return DualSequenceStore(
        case_ids=np.asarray(case_ids, dtype=np.int64),
        case_x=np.asarray(case_x, dtype=np.float32),
        prev_offsets=p_off,
        prev_x=p_x,
        mon_offsets=m_off,
        mon_x=m_x,
    )


def _pad_ragged_batch(
    offsets: np.ndarray,
    x: np.ndarray,
    idx: np.ndarray,
    d_in: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    start = offsets[idx]
    lengths = offsets[idx + 1] - start
    max_len = max(int(lengths.max()), 1) if len(lengths) > 0 else 1
    steps = np.arange(max_len, dtype=np.int64)
    valid = steps[None, :] < lengths[:, None]
    if len(x) == 0:
        padded = np.zeros((len(idx), max_len, d_in), dtype=np.float32)
    else:
        pos = np.where(valid, start[:, None] + steps[None, :], 0)
        padded = np.asarray(x[pos], dtype=np.float32) * valid[..., None]
    return torch.from_numpy(np.ascontiguousarray(padded, dtype=np.float32)), torch.from_numpy(lengths.astype(np.int64))


def make_dual_seq_batch(store: DualSequenceStore, idx: np.ndarray, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    idx = np.asarray(idx, dtype=np.int64)
    px, pl = _pad_ragged_batch(store.prev_offsets, store.prev_x, idx, D_PREV_IN)
    mx, ml = _pad_ragged_batch(store.mon_offsets, store.mon_x, idx, D_MONTHLY_IN)
    return {
        "case_x": torch.from_numpy(np.ascontiguousarray(store.case_x[idx], dtype=np.float32)).to(device),
        "prev_x": px.to(device),
        "prev_len": pl.to(device),
        "mon_x": mx.to(device),
        "mon_len": ml.to(device),
    }


class _TimeAwareGRUStream(nn.Module):
    """Input projection -> 2-layer GRU (packed, 0 padding bleed) -> Recency Attention Pooling + learned missing token."""

    def __init__(self, d_in: int, hidden: int = 64, num_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.att_score = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1))
        self.missing_token = nn.Parameter(torch.zeros(hidden))
        self.hidden = hidden

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        bsz, max_len, _ = x.shape
        has_seq = lengths > 0
        out_vec = self.missing_token.unsqueeze(0).expand(bsz, self.hidden).clone()
        if not bool(has_seq.any()):
            return out_vec

        act_idx = torch.nonzero(has_seq, as_tuple=False).squeeze(-1)
        x_act = x[act_idx]
        l_act = lengths[act_idx]
        l_max_act = int(l_act.max().item())
        x_act = x_act[:, :l_max_act, :]

        h_in = self.proj(x_act)
        packed = pack_padded_sequence(h_in, l_act.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        seq_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=l_max_act)

        steps = torch.arange(l_max_act, device=x.device).unsqueeze(0)
        mask = steps < l_act.unsqueeze(1)
        att_w = finite_masked_softmax(self.att_score(seq_out).squeeze(-1), mask)
        pooled = torch.einsum("bl,blh->bh", att_w, seq_out * mask.unsqueeze(-1).to(seq_out.dtype))
        last_h = seq_out[torch.arange(len(act_idx), device=x.device), l_act - 1]
        out_vec[act_idx] = 0.5 * (pooled + last_h).to(out_vec.dtype)
        return out_vec


class DualStreamGRUModel(nn.Module):
    """Dual-Stream Time-Aware GRU (`applprev_1` + `cba2` Active monthly) + `case_anchor` fusion."""

    def __init__(self, d_case: int = 16, hidden: int = 64, num_layers: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.case_enc = nn.Sequential(nn.Linear(d_case, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.prev_stream = _TimeAwareGRUStream(D_PREV_IN, hidden=hidden, num_layers=num_layers, dropout=dropout)
        self.mon_stream = _TimeAwareGRUStream(D_MONTHLY_IN, hidden=hidden, num_layers=num_layers, dropout=dropout)
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden + 2, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.joint_head = nn.Linear(hidden, 1)
        self.prev_head = nn.Linear(hidden, 1)
        self.mon_head = nn.Linear(hidden, 1)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h_case = self.case_enc(batch["case_x"])
        h_prev = self.prev_stream(batch["prev_x"], batch["prev_len"])
        h_mon = self.mon_stream(batch["mon_x"], batch["mon_len"])
        flags = torch.stack([(batch["prev_len"] > 0).to(h_case.dtype), (batch["mon_len"] > 0).to(h_case.dtype)], dim=1)
        h_joint = self.fusion(torch.cat([h_case, h_prev, h_mon, flags], dim=1))
        return {
            "logit_joint": self.joint_head(h_joint).squeeze(-1),
            "logit_prev": self.prev_head(h_prev).squeeze(-1),
            "logit_mon": self.mon_head(h_mon).squeeze(-1),
        }


def dual_gru_loss(
    out: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    prev_len: torch.Tensor,
    mon_len: torch.Tensor,
    aux_weight: float = 0.2,
) -> torch.Tensor:
    y_f = y.to(out["logit_joint"].dtype)
    loss = F.binary_cross_entropy_with_logits(out["logit_joint"], y_f, reduction="mean")
    hp = prev_len > 0
    if bool(hp.any()):
        loss = loss + aux_weight * F.binary_cross_entropy_with_logits(out["logit_prev"][hp], y_f[hp], reduction="sum") / float(len(y_f))
    hm = mon_len > 0
    if bool(hm.any()):
        loss = loss + aux_weight * F.binary_cross_entropy_with_logits(out["logit_mon"][hm], y_f[hm], reduction="sum") / float(len(y_f))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss in DualStreamGRUModel")
    return loss


@torch.no_grad()
def predict_dual_gru(
    model: DualStreamGRUModel,
    store: DualSequenceStore,
    idx: np.ndarray | None = None,
    *,
    batch_size: int = 4096,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    target_idx = np.arange(len(store.case_ids), dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    logits = np.empty(len(target_idx), dtype=np.float64)
    for start in range(0, len(target_idx), batch_size):
        b = make_dual_seq_batch(store, target_idx[start:start + batch_size], device=device)
        out = model(b)
        logits[start:start + len(b["case_x"])] = out["logit_joint"].double().cpu().numpy()
    model.train(was_training)
    probs = np.clip(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), PROB_MIN, PROB_MAX)
    return {"logit": logits, "prob": probs}
