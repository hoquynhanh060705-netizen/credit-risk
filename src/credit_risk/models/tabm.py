"""E04: TabM-mini + piecewise-linear embeddings (Gorishniy et al., ICLR 2025) for the 134 W4 rev1 features.

- `TabMPreprocessor` fits every statistic (PLE quantile edges, medians, missing-flag columns) on the frame it is
  given -- the caller passes TRAIN_FIT only. Categoricals use the frozen V5 vocabulary (no learning).
- PLE is computed per mini-batch inside `PiecewiseLinearEmbedding.forward()`; only the `[N, n_num]` float32 matrix
  is held in RAM (pre-expanding 828,906 x 125 x 16 would need ~6.6 GB).
- Persistence is JSON + NPZ (no pickle); model weights go through `state_dict`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from credit_risk.models.calibration import PROB_MAX, PROB_MIN

N_BINS = 16
META_FILE = "preprocessor_meta.json"
ARRAYS_FILE = "preprocessor_arrays.npz"


class TabMPreprocessor:
    """Numeric (incl. boolean) columns -> median-imputed float32; aux = [missing flags, one-hot categoricals]."""

    def __init__(self, vocab: dict[str, list[str]], n_bins: int = N_BINS) -> None:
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
        x[:, nan.all(axis=0)] = 0.0  # all-NaN columns -> constant 0 (nan* reductions would return NaN)
        del nan
        med = np.nanmedian(x, axis=0)
        edges = np.nanquantile(x, np.linspace(0.0, 1.0, self.n_bins + 1), axis=0).T
        # constant / repeated edges are allowed: the embedding clamps zero widths to 1e-6
        self.medians = med.astype(np.float32)
        self.bin_edges = np.maximum.accumulate(edges, axis=1).astype(np.float32)
        return self

    @property
    def n_aux(self) -> int:
        return len(self.missing_cols) + sum(len(v) + 1 for v in self.vocab.values())

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self.num_cols:
            raise RuntimeError("TabMPreprocessor is not fitted")
        x_num = df[self.num_cols].to_numpy(dtype=np.float32, copy=True)  # fresh copy, safe to modify
        nan = np.isnan(x_num)
        flags = nan[:, [self.num_cols.index(c) for c in self.missing_cols]]
        np.copyto(x_num, np.broadcast_to(self.medians, x_num.shape), where=nan)

        x_aux = np.zeros((len(df), self.n_aux), dtype=np.float32)
        x_aux[:, : len(self.missing_cols)] = flags
        offset, rows = len(self.missing_cols), np.arange(len(df))
        for col, cats in self.vocab.items():
            # missing and unseen values share the extra last slot
            codes = pd.Index(cats, dtype=object).get_indexer(df[col].astype(object).to_numpy())
            codes[codes < 0] = len(cats)
            x_aux[rows, offset + codes] = 1.0
            offset += len(cats) + 1
        return x_num, x_aux

    def save(self, dir_path: Path | str) -> None:
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        meta = {"n_bins": self.n_bins, "num_cols": self.num_cols, "missing_cols": self.missing_cols,
                "cat_cols": self.cat_cols, "vocab": self.vocab}
        (d / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez(d / ARRAYS_FILE, medians=self.medians, bin_edges=self.bin_edges)

    @classmethod
    def load(cls, dir_path: Path | str) -> "TabMPreprocessor":
        d = Path(dir_path)
        meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
        obj = cls({c: meta["vocab"][c] for c in meta["cat_cols"]}, n_bins=meta["n_bins"])
        obj.num_cols, obj.missing_cols = meta["num_cols"], meta["missing_cols"]
        with np.load(d / ARRAYS_FILE, allow_pickle=False) as arrays:
            obj.medians, obj.bin_edges = arrays["medians"], arrays["bin_edges"]
        return obj


class PiecewiseLinearEmbedding(nn.Module):
    """PLE per mini-batch: [B, n_num] -> [B, n_num, n_bins] in [0, 1] -> per-feature Linear(n_bins, d_emb) + SiLU."""

    def __init__(self, bin_edges: np.ndarray | torch.Tensor, d_emb: int = 4) -> None:
        super().__init__()
        edges = torch.as_tensor(np.asarray(bin_edges), dtype=torch.float32)
        self.register_buffer("lower", edges[:, :-1].clone())
        self.register_buffer("width", torch.clamp(edges[:, 1:] - edges[:, :-1], min=1e-6))
        n_num, n_bins = self.lower.shape
        bound = 1.0 / np.sqrt(n_bins)
        self.weight = nn.Parameter(torch.empty(n_num, n_bins, d_emb).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_num, d_emb).uniform_(-bound, bound))

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # Quantile arithmetic on values up to ~1e9 overflows fp16/bf16: always run PLE in fp32, even under AMP.
        with torch.amp.autocast(x_num.device.type, enabled=False):
            x_num = x_num.float()
            ple = torch.clamp((x_num.unsqueeze(-1) - self.lower) / self.width, 0.0, 1.0)
            emb = torch.einsum("bnt,nte->bne", ple, self.weight) + self.bias
            return F.silu(emb).flatten(1)


class RobustNumericScaling(nn.Module):
    """Ablation input without PLE: (x - median) / IQR from the fitted bin edges, clipped to [-5, 5]."""

    def __init__(self, bin_edges: np.ndarray | torch.Tensor) -> None:
        super().__init__()
        edges = torch.as_tensor(np.asarray(bin_edges), dtype=torch.float32)
        n_bins = edges.shape[1] - 1
        iqr = edges[:, 3 * n_bins // 4] - edges[:, n_bins // 4]
        span = edges[:, -1] - edges[:, 0]
        self.register_buffer("center", edges[:, n_bins // 2].clone())
        self.register_buffer("scale", torch.where(iqr > 1e-6, iqr, torch.where(span > 1e-6, span, torch.ones_like(span))))

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x_num.float() - self.center) / self.scale, -5.0, 5.0)


class TabMModel(nn.Module):
    """TabM-mini: shared MLP over k views made by one multiplicative input adapter R [k, d_in]; k linear heads.

    k == 1 is a plain MLP: no adapter at all. For k > 1 the adapter starts as a Rademacher matrix in {-1, +1}.
    `numeric_embedding`: "ple" (piecewise-linear embeddings) or "none" (robust-scaled raw numerics).
    """

    def __init__(self, bin_edges: np.ndarray, n_aux: int, k: int = 16, d_emb: int = 4, d_hidden: int = 256,
                 n_blocks: int = 3, dropout: float = 0.15, numeric_embedding: str = "ple") -> None:
        super().__init__()
        if numeric_embedding not in ("ple", "none"):
            raise ValueError(f"numeric_embedding must be 'ple' or 'none', got {numeric_embedding!r}")
        self.k = k
        n_num = np.asarray(bin_edges).shape[0]
        if numeric_embedding == "ple":
            self.ple = PiecewiseLinearEmbedding(bin_edges, d_emb)
            d_in = n_num * d_emb + n_aux
        else:
            self.ple = RobustNumericScaling(bin_edges)
            d_in = n_num + n_aux
        self.adapter = nn.Parameter(torch.empty(k, d_in).bernoulli_(0.5).mul_(2).sub_(1)) if k > 1 else None
        blocks, d = [], d_in
        for _ in range(n_blocks):
            blocks += [nn.Linear(d, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = d_hidden
        self.backbone = nn.Sequential(*blocks)
        bound = 1.0 / np.sqrt(d_hidden)
        self.head_weight = nn.Parameter(torch.empty(k, d_hidden).uniform_(-bound, bound))
        self.head_bias = nn.Parameter(torch.zeros(k))

    def forward(self, x_num: torch.Tensor, x_aux: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.ple(x_num), x_aux], dim=1)
        if self.adapter is None:  # k == 1: feed the input straight into the backbone
            h = self.backbone(x).unsqueeze(1)  # [B, 1, d_hidden]
        else:
            h = self.backbone(x.unsqueeze(1) * self.adapter)  # [B, k, d_hidden]
        return torch.einsum("bkd,kd->bk", h, self.head_weight) + self.head_bias


def tabm_bce_loss(logits_bk: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """TabM paper loss: BCE of each of the k heads separately, then the mean over k (not BCE of mean logits)."""
    target = y_true.to(logits_bk.dtype).reshape(-1, 1).expand_as(logits_bk)
    per_head = F.binary_cross_entropy_with_logits(logits_bk, target, reduction="none").mean(dim=0)
    return per_head.mean()


@torch.no_grad()
def predict_proba_tabm(model: TabMModel, x_num: np.ndarray, x_aux: np.ndarray, batch_size: int = 2048,
                       device: str | torch.device = "cpu") -> np.ndarray:
    """Mean of sigmoid over the k heads, clipped to [PROB_MIN, PROB_MAX]."""
    was_training = model.training
    model.eval()
    out = np.empty(len(x_num), dtype=np.float64)
    for start in range(0, len(x_num), batch_size):
        xn = torch.from_numpy(np.ascontiguousarray(x_num[start:start + batch_size])).to(device)
        xa = torch.from_numpy(np.ascontiguousarray(x_aux[start:start + batch_size])).to(device)
        p = torch.sigmoid(model(xn, xa).double()).mean(dim=1)
        out[start:start + len(xn)] = p.cpu().numpy()
    model.train(was_training)
    return np.clip(out, PROB_MIN, PROB_MAX)
