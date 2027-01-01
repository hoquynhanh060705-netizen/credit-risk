"""DEC-EXP-028 `E28-E`: Hierarchical 2-Hop Heterogeneous Ego-Graph Neural Network (`HeteroEgoGNN2Hop`).

Valid case-centric schema grounded strictly in real Home Credit foreign keys (0 fake cross-`case_id` edges):
  - Hop 1 (`PaymentMonth -> BureauContract`): Temporal Attention Aggregator over up to 12 Active `< M0` months
    linked strictly by `(case_id, contract_uid)` -> enriches each `BureauContract` node with dynamic trajectory.
  - Hop 2 (`{PrevApp, BureauContract} <-> Case`): 2-round Case-Conditioned HeteroGATv2 with finite masked softmax
    (exact 0.0 weights on isolated nodes, 1.0 sum on non-empty neighborhoods).

Outputs ONLY scalar logits (`logit_joint`, `logit_prev`, `logit_cba`) — strictly prohibits averaging latent
embeddings across folds/seeds (eliminating E10's PSI=3.8-8.3 rotational skew). ZERO DuckDB/SQL, ZERO pickle.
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
from credit_risk.models.multi_rep.sequence_gru import (
    D_PREV_IN,
    SequenceStreamPreprocessor,
    finite_masked_softmax,
)
from credit_risk.models.multi_rep.set_deepsets import (
    ContractSetPreprocessor,
    D_CONTRACT_IN,
    masked_mean_max,
)
from credit_risk.models.multi_rep.temporal_oof import build_csr_offsets_for_cases

PAY_MONTH_CONT_COLS: tuple[str, ...] = ("m_ago", "pmts_dpd", "pmts_overdue")
PAY_MONTH_FLAG_COLS: tuple[str, ...] = ("is_dpd_gt0", "is_overdue_gt0")
D_PAY_IN: int = len(PAY_MONTH_CONT_COLS) + len(PAY_MONTH_FLAG_COLS)  # 5


class PaymentMonthPreprocessor:
    """Fits Depth-2 PaymentMonth scaling strictly on `inner_train` / `TRAIN_FIT` nodes."""

    def __init__(self) -> None:
        self.mean = np.zeros(len(PAY_MONTH_CONT_COLS), dtype=np.float64)
        self.std = np.ones(len(PAY_MONTH_CONT_COLS), dtype=np.float64)
        self.fitted = False

    @staticmethod
    def _raw_cont(df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros((0, len(PAY_MONTH_CONT_COLS)), dtype=np.float64)
        out = np.empty((len(df), len(PAY_MONTH_CONT_COLS)), dtype=np.float64)
        for j, col in enumerate(PAY_MONTH_CONT_COLS):
            v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            out[:, j] = np.where(np.isfinite(v), np.log1p(np.maximum(v, 0.0)), np.nan)
        return out

    def fit(self, train_pay_df: pd.DataFrame) -> "PaymentMonthPreprocessor":
        raw = self._raw_cont(train_pay_df)
        if len(raw) > 0:
            mu = np.nanmean(raw, axis=0)
            sd = np.nanstd(raw, axis=0)
            self.mean = np.where(np.isfinite(mu), mu, 0.0)
            self.std = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("PaymentMonthPreprocessor not fitted")
        if len(df) == 0:
            return np.zeros((0, D_PAY_IN), dtype=np.float32)
        raw = self._raw_cont(df)
        z = np.nan_to_num((raw - self.mean) / self.std, nan=0.0)
        flags = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=0.0) for c in PAY_MONTH_FLAG_COLS]
        )
        return np.column_stack([z, flags]).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PaymentMonthPreprocessor":
        obj = cls()
        obj.mean = np.asarray(d["mean"], dtype=np.float64)
        obj.std = np.asarray(d["std"], dtype=np.float64)
        obj.fitted = True
        return obj


@dataclass
class Hetero2HopGraphStore:
    """Compact 2-level CSR store: Case -> (PrevApp, BureauContract -> PaymentMonth)."""

    case_ids: np.ndarray          # (N,) int64
    case_x: np.ndarray            # (N, 16) float32
    prev_offsets: np.ndarray      # (N+1,) int64
    prev_x: np.ndarray            # (Ep, D_PREV_IN) float32
    ct_offsets: np.ndarray        # (N+1,) int64
    ct_x: np.ndarray              # (Ec, D_CONTRACT_IN) float32
    pay_offsets: np.ndarray       # (Ec+1,) int64  -- indexed per BureauContract node!
    pay_x: np.ndarray             # (Em, D_PAY_IN) float32

    @property
    def k_prev(self) -> np.ndarray:
        return np.diff(self.prev_offsets)

    @property
    def k_ct(self) -> np.ndarray:
        return np.diff(self.ct_offsets)


def build_hetero_2hop_graph_store(
    case_ids: np.ndarray,
    case_x: np.ndarray,
    prev_df: pd.DataFrame,
    contracts_df: pd.DataFrame,
    pay_df: pd.DataFrame,
    *,
    prev_prep: SequenceStreamPreprocessor,
    ct_prep: ContractSetPreprocessor,
    pay_prep: PaymentMonthPreprocessor,
) -> Hetero2HopGraphStore:
    cids = np.asarray(case_ids, dtype=np.int64)
    p_off, p_ord = build_csr_offsets_for_cases(cids, prev_df["case_id"].to_numpy(dtype=np.int64))
    p_sub = prev_df.iloc[p_ord].reset_index(drop=True) if len(p_ord) > 0 else prev_df.iloc[:0]
    p_x = prev_prep.transform_prev(p_sub)

    c_off, c_ord = build_csr_offsets_for_cases(cids, contracts_df["case_id"].to_numpy(dtype=np.int64))
    c_sub = contracts_df.iloc[c_ord].reset_index(drop=True) if len(c_ord) > 0 else contracts_df.iloc[:0]
    c_x = ct_prep.transform(c_sub)

    # Map PaymentMonth rows strictly onto the kept BureauContract nodes via composite (case_id, contract_uid)
    n_ct = len(c_sub)
    if n_ct == 0 or len(pay_df) == 0:
        pay_off = np.zeros(n_ct + 1, dtype=np.int64)
        pay_x = np.zeros((0, D_PAY_IN), dtype=np.float32)
    else:
        ct_index = pd.MultiIndex.from_arrays(
            [c_sub["case_id"].to_numpy(dtype=np.int64), c_sub["contract_uid"].to_numpy(dtype=np.int64)]
        )
        pay_keys = pd.MultiIndex.from_arrays(
            [pay_df["case_id"].to_numpy(dtype=np.int64), pay_df["contract_uid"].to_numpy(dtype=np.int64)]
        )
        ct_pos = ct_index.get_indexer(pay_keys)
        valid_mask = ct_pos >= 0
        kept_rows = np.flatnonzero(valid_mask).astype(np.int64)
        kept_pos = ct_pos[valid_mask]
        if len(kept_pos) == 0:
            pay_off = np.zeros(n_ct + 1, dtype=np.int64)
            pay_x = np.zeros((0, D_PAY_IN), dtype=np.float32)
        else:
            ord_in_kept = np.argsort(kept_pos, kind="stable")
            pay_sub = pay_df.iloc[kept_rows[ord_in_kept]].reset_index(drop=True)
            counts = np.bincount(kept_pos, minlength=n_ct)
            pay_off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
            pay_x = pay_prep.transform(pay_sub)

    return Hetero2HopGraphStore(
        case_ids=cids,
        case_x=np.asarray(case_x, dtype=np.float32),
        prev_offsets=p_off,
        prev_x=p_x,
        ct_offsets=c_off,
        ct_x=c_x,
        pay_offsets=pay_off,
        pay_x=pay_x,
    )


def make_hetero_2hop_batch(
    store: Hetero2HopGraphStore,
    idx: np.ndarray,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    idx = np.asarray(idx, dtype=np.int64)
    bsz = len(idx)

    # 1. PrevApp nodes [B, Kp, D_PREV_IN]
    p_start = store.prev_offsets[idx]
    p_n = store.prev_offsets[idx + 1] - p_start
    kp = max(int(p_n.max()), 1) if bsz > 0 else 1
    p_steps = np.arange(kp, dtype=np.int64)
    p_valid = p_steps[None, :] < p_n[:, None]
    if len(store.prev_x) == 0:
        px = np.zeros((bsz, kp, D_PREV_IN), dtype=np.float32)
    else:
        p_pos = np.where(p_valid, p_start[:, None] + p_steps[None, :], 0)
        px = np.asarray(store.prev_x[p_pos], dtype=np.float32) * p_valid[..., None]

    # 2. BureauContract nodes [B, Kc, D_CONTRACT_IN]
    c_start = store.ct_offsets[idx]
    c_n = store.ct_offsets[idx + 1] - c_start
    kc = max(int(c_n.max()), 1) if bsz > 0 else 1
    c_steps = np.arange(kc, dtype=np.int64)
    c_valid = c_steps[None, :] < c_n[:, None]
    if len(store.ct_x) == 0:
        cx = np.zeros((bsz, kc, D_CONTRACT_IN), dtype=np.float32)
        c_pos = np.zeros((bsz, kc), dtype=np.int64)
    else:
        c_pos = np.where(c_valid, c_start[:, None] + c_steps[None, :], 0)
        cx = np.asarray(store.ct_x[c_pos], dtype=np.float32) * c_valid[..., None]

    # 3. PaymentMonth nodes [B, Kc, Mp, D_PAY_IN] per contract slot
    if len(store.ct_x) == 0 or len(store.pay_x) == 0:
        mp = 1
        pay_x = np.zeros((bsz, kc, mp, D_PAY_IN), dtype=np.float32)
        pay_valid = np.zeros((bsz, kc, mp), dtype=bool)
    else:
        flat_c = c_pos.ravel()
        pm_start = store.pay_offsets[flat_c].reshape(bsz, kc)
        pm_n = (store.pay_offsets[flat_c + 1] - store.pay_offsets[flat_c]).reshape(bsz, kc) * c_valid
        mp = max(int(pm_n.max()), 1)
        m_steps = np.arange(mp, dtype=np.int64)
        pay_valid = (m_steps[None, None, :] < pm_n[:, :, None]) & c_valid[:, :, None]
        pm_pos = np.where(pay_valid, pm_start[:, :, None] + m_steps[None, None, :], 0)
        pay_x = np.asarray(store.pay_x[pm_pos], dtype=np.float32) * pay_valid[..., None]

    return {
        "case_x": torch.from_numpy(np.ascontiguousarray(store.case_x[idx], dtype=np.float32)).to(device),
        "prev_x": torch.from_numpy(np.ascontiguousarray(px, dtype=np.float32)).to(device),
        "prev_mask": torch.from_numpy(p_valid).to(device),
        "k_prev": torch.from_numpy(p_n.astype(np.int64)).to(device),
        "ct_x": torch.from_numpy(np.ascontiguousarray(cx, dtype=np.float32)).to(device),
        "ct_mask": torch.from_numpy(c_valid).to(device),
        "k_ct": torch.from_numpy(c_n.astype(np.int64)).to(device),
        "pay_x": torch.from_numpy(np.ascontiguousarray(pay_x, dtype=np.float32)).to(device),
        "pay_mask": torch.from_numpy(pay_valid).to(device),
    }


def _mlp_enc(d_in: int, h: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout))


class HeteroEgoGNN2Hop(nn.Module):
    """Hierarchical 2-Hop Case-Centric HeteroGNN: PaymentMonth -> BureauContract <-> Case <-> PrevApp."""

    def __init__(self, d_case: int = 16, h: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.h = h
        self.enc_case = _mlp_enc(d_case, h, dropout)
        self.enc_prev = _mlp_enc(D_PREV_IN, h, dropout)
        self.enc_ct = _mlp_enc(D_CONTRACT_IN, h, dropout)
        self.enc_pay = _mlp_enc(D_PAY_IN, h // 2, dropout)

        # Hop 1: PaymentMonth -> BureauContract (Temporal Attention Aggregation)
        self.hop1_att = nn.Sequential(nn.Linear(h // 2, h // 4), nn.Tanh(), nn.Linear(h // 4, 1))
        self.hop1_fuse = _mlp_enc(h + h // 2 + 1, h, dropout)

        # Hop 2 Round 1: Case-conditioned child update + Mean/Max pooling -> h1_case
        self.u_prev = nn.Linear(h, h)
        self.v_prev = nn.Linear(h, h, bias=False)
        self.ln_prev = nn.LayerNorm(h)
        self.u_ct = nn.Linear(h, h)
        self.v_ct = nn.Linear(h, h, bias=False)
        self.ln_ct = nn.LayerNorm(h)
        self.case_upd1 = _mlp_enc(5 * h, h, dropout)

        # Hop 2 Round 2: HeteroGATv2 attention from {PrevApp, BureauContract} -> Case
        self.gat = nn.ModuleDict(
            {
                rel: nn.ModuleDict(
                    {
                        "q": nn.Linear(h, h),
                        "k": nn.Linear(h, h, bias=False),
                        "v": nn.Linear(h, h),
                        "a": nn.Linear(h, 1, bias=False),
                    }
                )
                for rel in ("prev", "ct")
            }
        )
        self.z_update = _mlp_enc(3 * h + 2, h, dropout)
        self.out_head = nn.Linear(h, 1)
        self.prev_head = nn.Linear(h, 1)
        self.ct_head = nn.Linear(h, 1)

    def _gat_agg(self, rel: str, h_case: torch.Tensor, h_child: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.gat[rel]
        e = m["a"](torch.tanh(m["q"](h_case).unsqueeze(1) + m["k"](h_child))).squeeze(-1)
        alpha = finite_masked_softmax(e, mask)
        msg = torch.einsum("bk,bkh->bh", alpha, m["v"](h_child) * mask.unsqueeze(-1).to(h_child.dtype))
        return msg, alpha

    def forward(self, b: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h0_case = self.enc_case(b["case_x"])
        pm, cm, pay_m = b["prev_mask"], b["ct_mask"], b["pay_mask"]
        bsz, kc, mp, _ = b["pay_x"].shape

        # Hop 1: PaymentMonth [B, Kc, Mp, H/2] -> BureauContract [B, Kc, H/2]
        h_pay = self.enc_pay(b["pay_x"]) * pay_m.unsqueeze(-1).to(h0_case.dtype)
        pay_e = self.hop1_att(h_pay).squeeze(-1).reshape(bsz * kc, mp)
        pay_w = finite_masked_softmax(pay_e, pay_m.reshape(bsz * kc, mp)).reshape(bsz, kc, mp)
        m_d2 = torch.einsum("bkm,bkmh->bkh", pay_w, h_pay)
        has_d2 = pay_m.any(dim=2, keepdim=True).to(h0_case.dtype)
        h0_ct_base = self.enc_ct(b["ct_x"])
        h0_ct = self.hop1_fuse(torch.cat([h0_ct_base, m_d2, has_d2], dim=-1)) * cm.unsqueeze(-1).to(h0_case.dtype)

        # Hop 2 Round 1: Case-conditioned messages
        h0_prev = self.enc_prev(b["prev_x"])
        h1_prev = self.ln_prev(F.gelu(self.u_prev(h0_prev) + self.v_prev(h0_case).unsqueeze(1))) * pm.unsqueeze(-1).to(h0_case.dtype)
        h1_ct = self.ln_ct(F.gelu(self.u_ct(h0_ct) + self.v_ct(h0_case).unsqueeze(1))) * cm.unsqueeze(-1).to(h0_case.dtype)

        mu_p, mx_p = masked_mean_max(h1_prev, pm)
        mu_c, mx_c = masked_mean_max(h1_ct, cm)
        h1_case = h0_case + self.case_upd1(torch.cat([h0_case, mu_p, mx_p, mu_c, mx_c], dim=-1))

        # Hop 2 Round 2: HeteroGATv2 attention
        c_prev, alpha_prev = self._gat_agg("prev", h1_case, h1_prev, pm)
        c_ct, alpha_ct = self._gat_agg("ct", h1_case, h1_ct, cm)
        nbr_flags = torch.stack([pm.any(dim=1).to(h0_case.dtype), cm.any(dim=1).to(h0_case.dtype)], dim=1)
        z = h1_case + self.z_update(torch.cat([h1_case, c_prev, c_ct, nbr_flags], dim=-1))

        return {
            "logit_joint": self.out_head(z).squeeze(-1),
            "logit_prev": self.prev_head(c_prev).squeeze(-1),
            "logit_ct": self.ct_head(c_ct).squeeze(-1),
            "alpha_prev": alpha_prev,
            "alpha_ct": alpha_ct,
            "alpha_pay": pay_w,
        }


def hetero_2hop_loss(
    out: Mapping[str, torch.Tensor],
    y: torch.Tensor,
    k_prev: torch.Tensor,
    k_ct: torch.Tensor,
    aux_weight: float = 0.25,
) -> torch.Tensor:
    y_f = y.to(out["logit_joint"].dtype)
    loss = F.binary_cross_entropy_with_logits(out["logit_joint"], y_f, reduction="mean")
    hp = k_prev > 0
    if bool(hp.any()):
        loss = loss + aux_weight * F.binary_cross_entropy_with_logits(out["logit_prev"][hp], y_f[hp], reduction="sum") / float(len(y_f))
    hc = k_ct > 0
    if bool(hc.any()):
        loss = loss + aux_weight * F.binary_cross_entropy_with_logits(out["logit_ct"][hc], y_f[hc], reduction="sum") / float(len(y_f))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss in HeteroEgoGNN2Hop")
    return loss


@torch.no_grad()
def predict_hetero_2hop(
    model: HeteroEgoGNN2Hop,
    store: Hetero2HopGraphStore,
    idx: np.ndarray | None = None,
    *,
    batch_size: int = 2048,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    was_training = model.training
    model.eval()
    target_idx = np.arange(len(store.case_ids), dtype=np.int64) if idx is None else np.asarray(idx, dtype=np.int64)
    logits = np.empty(len(target_idx), dtype=np.float64)
    for start in range(0, len(target_idx), batch_size):
        b = make_hetero_2hop_batch(store, target_idx[start:start + batch_size], device=device)
        out = model(b)
        logits[start:start + len(b["case_x"])] = out["logit_joint"].double().cpu().numpy()
    model.train(was_training)
    probs = np.clip(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))), PROB_MIN, PROB_MAX)
    return {"logit": logits, "prob": probs}
