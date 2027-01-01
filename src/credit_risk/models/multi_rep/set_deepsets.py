"""DEC-EXP-028 `E28-D`: Permutation-Invariant Attention-DeepSets on Active Credit Bureau Contract Sets.

Consumes strictly Feature Store MIT `set_bureau_contracts_active_pit_v2` (0 Closed RES-G3, ZERO DuckDB/SQL).
Mathematically guarantees exact permutation invariance over contract ordering (`max|Δ| <= 1e-6`),
zero NaN on empty sets (`K = 0`) via finite masked pooling, and per-fold MDT scaling strictly on `inner_train`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from credit_risk.models.calibration import PROB_MAX, PROB_MIN
from credit_risk.models.multi_rep.sequence_gru import NEG_MASK, finite_masked_softmax
from credit_risk.models.multi_rep.temporal_oof import build_csr_offsets_for_cases

CONTRACT_CONT_COLS: tuple[str, ...] = (
    "days_since_start_t0d",
    "days_to_end_t0d",
    "exposure",
    "outstanding_debt",
    "d1_overdue_debt",
    "monthly_instalment",
    "utilization_ratio",
    "d1_dpdmax",
    "d1_num_overdue_instls",
    "d2_pit_months",
    "d2_min_m_ago",
    "d2_max_dpd",
    "d2_max_dpd_6m",
    "d2_max_overdue",
    "d2_dpd_gt0_share",
)
CONTRACT_LOG1P_MASK: tuple[bool, ...] = (
    True, True, True, True, True, True, False, True, True, True, True, True, True, True, False,
)
CONTRACT_FLAG_COLS: tuple[str, ...] = ("is_bureau_b", "has_d1_obs", "has_d2_obs")
D_CONTRACT_IN: int = len(CONTRACT_CONT_COLS) + len(CONTRACT_FLAG_COLS) + 3  # +3 MNAR obs flags


class ContractSetPreprocessor:
    """Fits Active contract feature scaling strictly on `inner_train` / `TRAIN_FIT` elements."""

    def __init__(self) -> None:
        self.mean = np.zeros(len(CONTRACT_CONT_COLS), dtype=np.float64)
        self.std = np.ones(len(CONTRACT_CONT_COLS), dtype=np.float64)
        self.fitted = False

    @staticmethod
    def _raw_cont(df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros((0, len(CONTRACT_CONT_COLS)), dtype=np.float64)
        out = np.empty((len(df), len(CONTRACT_CONT_COLS)), dtype=np.float64)
        for j, (col, use_log) in enumerate(zip(CONTRACT_CONT_COLS, CONTRACT_LOG1P_MASK)):
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            out[:, j] = np.where(np.isfinite(v), np.log1p(np.maximum(v, 0.0)), np.nan) if use_log else v
        return out

    def fit(self, train_contracts_df: pd.DataFrame) -> "ContractSetPreprocessor":
        raw = self._raw_cont(train_contracts_df)
        if len(raw) > 0:
            mu = np.nanmean(raw, axis=0)
            sd = np.nanstd(raw, axis=0)
            self.mean = np.where(np.isfinite(mu), mu, 0.0)
            self.std = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("ContractSetPreprocessor not fitted")
        if len(df) == 0:
            return np.zeros((0, D_CONTRACT_IN), dtype=np.float32)
        raw = self._raw_cont(df)
        z = np.nan_to_num((raw - self.mean) / self.std, nan=0.0)
        obs = np.column_stack([np.isfinite(raw[:, 2]), np.isfinite(raw[:, 3]), np.isfinite(raw[:, 11])]).astype(np.float64)
        flags = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=0.0) for c in CONTRACT_FLAG_COLS]
        )
        return np.column_stack([z, obs, flags]).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "cols": list(CONTRACT_CONT_COLS)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ContractSetPreprocessor":
        obj = cls()
        obj.mean = np.asarray(d["mean"], dtype=np.float64)
        obj.std = np.asarray(d["std"], dtype=np.float64)
        obj.fitted = True
        return obj


@dataclass
class ContractSetStore:
    case_ids: np.ndarray        # (N,) int64
    case_x: np.ndarray          # (N, 16) float32
    offsets: np.ndarray         # (N+1,) int64
    elem_x: np.ndarray          # (E, D_CONTRACT_IN) float32
    elem_uid: np.ndarray        # (E,) int64

    @property
    def set_sizes(self) -> np.ndarray:
        return np.diff(self.offsets)


def build_contract_set_store(
    case_ids: np.ndarray,
    case_x: np.ndarray,
    contracts_df: pd.DataFrame,
    prep: ContractSetPreprocessor,
) -> ContractSetStore:
    off, order = build_csr_offsets_for_cases(case_ids, contracts_df["case_id"].to_numpy(dtype=np.int64))
    sub = contracts_df.iloc[order].reset_index(drop=True) if len(order) > 0 else contracts_df.iloc[:0]
    x = prep.transform(sub)
    uids = sub["contract_uid"].to_numpy(dtype=np.int64) if len(sub) > 0 else np.zeros(0, dtype=np.int64)
    return ContractSetStore(
        case_ids=np.asarray(case_ids, dtype=np.int64),
        case_x=np.asarray(case_x, dtype=np.float32),
        offsets=off,
        elem_x=x,
        elem_uid=uids,
    )


def make_set_batch(store: ContractSetStore, idx: np.ndarray, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    idx = np.asarray(idx, dtype=np.int64)
    start = store.offsets[idx]
    sizes = store.offsets[idx + 1] - start
    k_max = max(int(sizes.max()), 1) if len(sizes) > 0 else 1
    steps = np.arange(k_max, dtype=np.int64)
    valid = steps[None, :] < sizes[:, None]
    if len(store.elem_x) == 0:
        padded = np.zeros((len(idx), k_max, D_CONTRACT_IN), dtype=np.float32)
    else:
        pos = np.where(valid, start[:, None] + steps[None, :], 0)
        padded = np.asarray(store.elem_x[pos], dtype=np.float32) * valid[..., None]
    return {
        "case_x": torch.from_numpy(np.ascontiguousarray(store.case_x[idx], dtype=np.float32)).to(device),
        "set_x": torch.from_numpy(np.ascontiguousarray(padded, dtype=np.float32)).to(device),
        "set_mask": torch.from_numpy(valid).to(device),
        "set_size": torch.from_numpy(sizes.astype(np.int64)).to(device),
    }


def masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = mask.unsqueeze(-1).to(h.dtype)
    mean = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    mx = torch.where(mask.unsqueeze(-1), h, torch.full_like(h, NEG_MASK)).max(dim=1).values * mask.any(dim=1, keepdim=True).to(h.dtype)
    return mean, mx


class AttentionDeepSetsModel(nn.Module):
    """Permutation-Invariant DeepSets + 2-Head PMA Attention Pooling conditioned on `case_anchor`."""

    def __init__(self, d_case: int = 16, d_elem: int = D_CONTRACT_IN, hidden: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.case_enc = nn.Sequential(nn.Linear(d_case, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        # Permutation-equivariant element encoder phi(x_ij, h_case)
        self.phi = nn.Sequential(
            nn.Linear(d_elem + hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        # 2-head seed-attention pooling (PMA)
        self.att_q = nn.Linear(hidden, 2 * hidden)
        self.att_k = nn.Linear(hidden, 2 * hidden, bias=False)
        self.att_v = nn.Linear(hidden, 2 * hidden)
        self.att_a = nn.Parameter(torch.empty(2, hidden).uniform_(-0.1, 0.1))
        self.missing_set_token = nn.Parameter(torch.zeros(4 * hidden))
        self.rho = nn.Sequential(
            nn.Linear(5 * hidden + 2, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.out_head = nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h_case = self.case_enc(batch["case_x"])  # [B, H]
        x_set = batch["set_x"]                   # [B, K, D]
        mask = batch["set_mask"]                 # [B, K] bool
        bsz, k, _ = x_set.shape

        hc_exp = h_case.unsqueeze(1).expand(bsz, k, self.hidden)
        h_elem = self.phi(torch.cat([x_set, hc_exp], dim=-1)) * mask.unsqueeze(-1).to(h_case.dtype)  # [B, K, H]
        mu, mx = masked_mean_max(h_elem, mask)

        # 2-head permutation-invariant attention pooling
        q = self.att_q(h_case).view(bsz, 2, self.hidden).unsqueeze(2)    # [B, 2, 1, H]
        kv_k = self.att_k(h_elem).view(bsz, k, 2, self.hidden).transpose(1, 2)  # [B, 2, K, H]
        kv_v = self.att_v(h_elem).view(bsz, k, 2, self.hidden).transpose(1, 2)  # [B, 2, K, H]
        scores = torch.einsum("bmkh,mh->bmk", torch.tanh(q + kv_k), self.att_a)  # [B, 2, K]
        # Apply finite_masked_softmax per head
        w0 = finite_masked_softmax(scores[:, 0, :], mask)
        w1 = finite_masked_softmax(scores[:, 1, :], mask)
        p0 = torch.einsum("bk,bkh->bh", w0, kv_v[:, 0, :, :] * mask.unsqueeze(-1).to(h_case.dtype))
        p1 = torch.einsum("bk,bkh->bh", w1, kv_v[:, 1, :, :] * mask.unsqueeze(-1).to(h_case.dtype))

        pooled = torch.cat([mu, mx, p0, p1], dim=-1)  # [B, 4H]
        has_set = mask.any(dim=1)
        pooled = torch.where(has_set.unsqueeze(-1), pooled, self.missing_set_token.unsqueeze(0).expand(bsz, -1).to(pooled.dtype))

        set_meta = torch.stack(
            [has_set.to(h_case.dtype), torch.log1p(batch["set_size"].to(h_case.dtype))],
            dim=1,
        )
        z = self.rho(torch.cat([h_case, pooled, set_meta], dim=-1))
        return {"logit_joint": self.out_head(z).squeeze(-1), "att_w0": w0, "att_w1": w1}


@torch.no_grad()
def predict_deepsets(
    model: AttentionDeepSetsModel,
    store: ContractSetStore,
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
        b = make_set_batch(store, target_idx[start:start + batch_size], device=device)
        out = model(b)
        logits[start:start + len(b["case_x"])] = out["logit_joint"].double().cpu().numpy()
    model.train(was_training)
    probs = np.clip(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), PROB_MIN, PROB_MAX)
    return {"logit": logits, "prob": probs}
