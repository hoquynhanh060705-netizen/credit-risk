"""E06 (supervised 5-fold OOF GRU) and E07 (self-supervised CoLES) on the PIT-clean `applprev_1` history (SPEC-E06-E07-SEQUENCE-V2.1).

Events are kept *ragged* (flat event matrix + offsets) and padded per batch, so RAM stays ~330 MB instead of a dense
[N, 20, 16] tensor. Every date comparison uses COALESCE in SQL so that NULL payment dates behave identically in SQL and Python.
Nothing here reads the TEST split, labels never enter E07, and no pickle is produced (state_dicts + JSON only).
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SPEC_ID = "SPEC-E06-E07-SEQUENCE-V2.1"
D, CAP = 16, 20
FEATURE_NAMES = [
    "log_days_before_t0", "log_inter_event_days", "log_credamount", "log_annuity", "log_income", "tenor_z", "log_currdebt_pit",
    "log_actualdpd_pit", "has_valid_debt_obs", "is_approved_pit", "is_activated_pit", "status_declined", "status_closed_pit",
    "status_closure_unverified", "status_active_pit", "status_tender",
]
CONTINUOUS = FEATURE_NAMES[:8]
E06_COLS = ["e06_gru_oof_logit", "e06_gru_traj_delta", "e06_gru_seq_std"]
E07_COLS = [f"e07_coles_emb_{i}" for i in range(8)] + ["e07_coles_split_cos_sim"]
STATIC16_COLS = [
    "seq_n_events", "seq_capped", "seq_decline_rate", "seq_last_is_declined", "seq_closed_pit_rate", "seq_active_pit_rate",
    "seq_closure_unverified_rate", "seq_tender_rate", "seq_last_days_before_t0", "seq_first_days_before_t0", "seq_mean_inter_event_days",
    "seq_last_credamount", "seq_last_annuity", "seq_last_income", "seq_sum_currdebt_pit", "seq_max_actualdpd_pit",
]
RAW_COLS = ["credamount", "annuity", "income", "currdebt_pit", "actualdpd_pit"]  # unscaled side columns kept for static16

# ---------------------------------------------------------------------------------------------------------------------
# 1. PIT event extraction (read-only DuckDB)
# ---------------------------------------------------------------------------------------------------------------------
_EVENT_SQL = """
WITH ev AS (
  SELECT a.case_id, a.num_group1, CAST(c.date_decision AS DATE) AS t0,
         TRY_CAST(a.creationdate_885D AS DATE) AS cdate, TRY_CAST(a.approvaldate_319D AS DATE) AS appr,
         TRY_CAST(a.dateactivated_425D AS DATE) AS act, TRY_CAST(a.dtlastpmtallstes_3545839D AS DATE) AS d1,
         TRY_CAST(a.dtlastpmt_581D AS DATE) AS d2, a.status_219L AS st, a.credamount_590A AS credamount, a.annuity_853A AS annuity,
         a.mainoccupationinc_437A AS income, a.tenor_203L AS tenor, a.currdebt_94A AS currdebt, a.actualdpd_943P AS dpd
  FROM {src} a JOIN cases c ON a.case_id = c.case_id
  WHERE TRY_CAST(a.creationdate_885D AS DATE) < CAST(c.date_decision AS DATE)
), f AS (
  SELECT *, (COALESCE(d1 >= t0, FALSE) OR COALESCE(d2 >= t0, FALSE)) AS post_t0,
         COALESCE(act < t0, FALSE) AS is_act, COALESCE(appr < t0, FALSE) AS is_appr,
         COALESCE(st = 'D', FALSE) AS declined, COALESCE(st = 'K', FALSE) AS is_k, COALESCE(st = 'A', FALSE) AS is_a,
         COALESCE(st = 'T', FALSE) AS tender
  FROM ev
), g AS (
  SELECT *, (is_k AND NOT post_t0 AND (d1 IS NOT NULL OR d2 IS NOT NULL)) AS closed,
         (is_k AND NOT post_t0 AND d1 IS NULL AND d2 IS NULL) AS unverified,
         (is_act AND (is_a OR (is_k AND post_t0))) AS active
  FROM f
), h AS (
  SELECT *, (currdebt IS NOT NULL AND NOT post_t0 AND NOT unverified AND (closed OR is_act)) AS has_debt FROM g
)
SELECT case_id, num_group1,
       CAST(date_diff('day', DATE '1970-01-01', cdate) AS INTEGER) AS cdays, CAST(date_diff('day', DATE '1970-01-01', t0) AS INTEGER) AS t0days,
       CAST(has_debt AS FLOAT) AS has_valid_debt_obs, CAST(is_appr AS FLOAT) AS is_approved_pit, CAST(is_act AS FLOAT) AS is_activated_pit,
       CAST(declined AS FLOAT) AS status_declined, CAST(closed AS FLOAT) AS status_closed_pit,
       CAST(unverified AS FLOAT) AS status_closure_unverified, CAST(active AS FLOAT) AS status_active_pit, CAST(tender AS FLOAT) AS status_tender,
       CAST(credamount AS FLOAT) AS credamount, CAST(annuity AS FLOAT) AS annuity, CAST(income AS FLOAT) AS income, CAST(tenor AS FLOAT) AS tenor,
       CAST(CASE WHEN has_debt THEN currdebt END AS FLOAT) AS currdebt_pit, CAST(CASE WHEN has_debt THEN dpd END AS FLOAT) AS actualdpd_pit
FROM h ORDER BY case_id, cdays, num_group1
"""


def query_pit_events(con: Any, src: str, cases: pd.DataFrame) -> pd.DataFrame:
    """Raw PIT-clean events (no z-scoring) ordered by (case_id, creation date, num_group1). `cases` = case_id + date_decision."""
    con.register("cases", cases[["case_id", "date_decision"]].astype({"date_decision": str}))
    try:
        return con.execute(_EVENT_SQL.format(src=src)).df()
    finally:
        con.unregister("cases")


@dataclass
class RaggedSequences:
    case_id: np.ndarray  # (N,) same order as y_{split}_v2.parquet
    offsets: np.ndarray  # (N+1,) int64
    x: np.ndarray  # (E, 16) float32, z-scored model input
    cdays: np.ndarray  # (E,) int32 creation date as epoch days (used to recompute inter-event days)
    t0days: np.ndarray  # (N,) int32
    raw: np.ndarray  # (E, 5) float32, RAW_COLS (currdebt/dpd already PIT-masked to 0)

    @property
    def n_ev(self) -> np.ndarray:
        return np.diff(self.offsets)


def _unscaled_continuous(ev: dict[str, np.ndarray]) -> np.ndarray:
    """The 8 continuous inputs before z-scoring. NaN = 'no observation' (imputed to 0.0 after the z-score)."""
    n = len(ev["cdays"])
    pos = lambda v: np.log1p(np.maximum(v.astype(np.float64), 0.0))  # noqa: E731
    cols = np.full((n, 8), np.nan)
    cols[:, 0] = pos(ev["t0days"] - ev["cdays"])
    if n > 1:
        same = ev["case_id"][1:] == ev["case_id"][:-1]
        cols[1:, 1] = np.where(same, pos(np.diff(ev["cdays"])), np.nan)  # t = 0 stays NaN -> 0.0
    for j, key in ((2, "credamount"), (3, "annuity"), (4, "income"), (5, "tenor")):
        cols[:, j] = pos(ev[key]) if key != "tenor" else ev[key]
    valid = ev["has_valid_debt_obs"] == 1.0
    cols[:, 6] = np.where(valid, pos(ev["currdebt_pit"]), np.nan)
    cols[:, 7] = np.where(valid, pos(ev["actualdpd_pit"]), np.nan)
    return cols


def fit_sequence_preprocessor(events: pd.DataFrame) -> dict[str, Any]:
    """Mean/std of the continuous inputs fitted on TRAIN_FIT events only (valid observations only)."""
    cols = _unscaled_continuous({k: events[k].to_numpy() for k in events.columns})
    feats = {}
    for j, name in enumerate(CONTINUOUS):
        mean, std = float(np.nanmean(cols[:, j])), float(np.nanstd(cols[:, j]))
        feats[name] = {"mean": mean, "std": std if std > 0 else 1.0, "n_obs": int(np.isfinite(cols[:, j]).sum())}
    return {"spec_id": SPEC_ID, "d": D, "cap": CAP, "fit_split": "train_fit", "features": feats}


def _event_matrix(ev: dict[str, np.ndarray], meta: dict[str, Any]) -> np.ndarray:
    cols = _unscaled_continuous(ev)
    x = np.zeros((len(cols), D), dtype=np.float32)
    for j, name in enumerate(CONTINUOUS):
        m = meta["features"][name]
        x[:, j] = np.nan_to_num((cols[:, j] - m["mean"]) / m["std"], nan=0.0)
    for j, name in enumerate(FEATURE_NAMES[8:], start=8):
        x[:, j] = ev[name]
    return x


def build_ragged(events: pd.DataFrame, case_ids: np.ndarray, t0days: np.ndarray, meta: dict[str, Any]) -> RaggedSequences:
    """Group `events` (sorted by case, date) into the order of `case_ids`; cases without events get an empty segment."""
    case_ids = np.asarray(case_ids)
    pos = pd.Index(case_ids).get_indexer(events["case_id"].to_numpy())
    if (pos < 0).any():
        raise ValueError("events contain a case_id that is not part of the requested split")
    ev = {k: events[k].to_numpy()[np.argsort(pos, kind="stable")] for k in events.columns}  # stable: keeps chronological order
    offsets = np.concatenate([[0], np.cumsum(np.bincount(pos, minlength=len(case_ids)))]).astype(np.int64)
    raw = np.column_stack([ev[k] for k in RAW_COLS]).astype(np.float32) if len(pos) else np.zeros((0, len(RAW_COLS)), np.float32)
    raw[:, 3:] = np.nan_to_num(raw[:, 3:], nan=0.0)
    return RaggedSequences(case_ids, offsets, _event_matrix(ev, meta), ev["cdays"].astype(np.int32), np.asarray(t0days, dtype=np.int32), raw)


def extract_pit_applprev_sequences(con: Any, src: str, cases_by_split: dict[str, pd.DataFrame]) -> tuple[dict[str, RaggedSequences], dict[str, Any], int]:
    """One read-only query for every split, z-score statistics from TRAIN_FIT, ragged stores per split.

    Returns (stores, preprocessor meta, number of events with creationdate >= T0 -- must be 0).
    """
    allc = pd.concat([df.assign(split=s) for s, df in cases_by_split.items()], ignore_index=True)
    events = query_pit_events(con, src, allc)
    split_of = pd.Series(allc["split"].to_numpy(), index=allc["case_id"].to_numpy())
    ev_split = split_of.reindex(events["case_id"].to_numpy()).to_numpy()
    violations = int((events["cdays"] >= events["t0days"]).sum())
    meta = fit_sequence_preprocessor(events[ev_split == "train_fit"])
    stores = {}
    for s, df in cases_by_split.items():
        t0 = (pd.to_datetime(df["date_decision"]).to_numpy().astype("datetime64[D]").astype(np.int64)).astype(np.int32)
        stores[s] = build_ragged(events[ev_split == s], df["case_id"].to_numpy(), t0, meta)
    return stores, meta, violations


def save_meta(meta: dict[str, Any], path: Path | str) -> None:
    Path(path).write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def load_meta(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------------------
# 2. static16 de-confounding features (from the same PIT-clean tensor)
# ---------------------------------------------------------------------------------------------------------------------
def extract_static16_features(store: RaggedSequences) -> pd.DataFrame:
    n, off = store.n_ev, store.offsets
    has, last, first = n >= 1, np.maximum(off[1:] - 1, 0), np.minimum(off[:-1], max(len(store.x) - 1, 0))
    nan = np.full(len(n), np.nan)
    if len(store.x) == 0:
        return pd.DataFrame({"case_id": store.case_id, **{c: (n.astype(float) if c == "seq_n_events" else np.zeros(len(n)) if c == "seq_capped" else nan) for c in STATIC16_COLS}})

    def seg_sum(v: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(v.astype(np.float64))])
        return c[off[1:]] - c[off[:-1]]

    def rate(col: int) -> np.ndarray:
        return np.where(has, seg_sum(store.x[:, col]) / np.maximum(n, 1), np.nan)

    cd = store.cdays.astype(np.float64)
    seg_max = np.full(len(n), np.nan)
    if has.any():
        starts = off[:-1][has]
        seg_max[has] = np.maximum.reduceat(store.raw[:, 4], starts)
    out = {
        "seq_n_events": n.astype(np.float64), "seq_capped": (n == CAP).astype(np.float64), "seq_decline_rate": rate(11),
        "seq_last_is_declined": np.where(has, store.x[last, 11], np.nan), "seq_closed_pit_rate": rate(12), "seq_active_pit_rate": rate(14),
        "seq_closure_unverified_rate": rate(13), "seq_tender_rate": rate(15),
        "seq_last_days_before_t0": np.where(has, store.t0days - cd[last], np.nan),
        "seq_first_days_before_t0": np.where(has, store.t0days - cd[first], np.nan),
        "seq_mean_inter_event_days": np.where(n >= 2, (cd[last] - cd[first]) / np.maximum(n - 1, 1), np.nan),
        "seq_last_credamount": np.where(has, store.raw[last, 0], np.nan), "seq_last_annuity": np.where(has, store.raw[last, 1], np.nan),
        "seq_last_income": np.where(has, store.raw[last, 2], np.nan), "seq_sum_currdebt_pit": np.where(has, seg_sum(store.raw[:, 3]), np.nan),
        "seq_max_actualdpd_pit": seg_max,
    }
    return pd.DataFrame({"case_id": store.case_id, **{c: out[c] for c in STATIC16_COLS}})


# ---------------------------------------------------------------------------------------------------------------------
# 3. Shared network pieces and batching
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class SeqConfig:
    epochs: int = 8
    batch_size: int = 2048
    coles_batch_size: int = 4096
    lr: float = 2e-3
    weight_decay: float = 1e-4
    n_folds: int = 5
    inner_val_frac: float = 0.2
    tau: float = 0.10
    keep_prob: float = 0.6  # probability of keeping an event other than the pinned pair (a, b) in a CoLES view
    seed: int = 42
    infer_batch_size: int = 8192
    extra: dict = field(default_factory=dict)


def _backbone(hidden: int = 64, dropout: float = 0.1) -> tuple[nn.Module, nn.Module]:
    step = nn.Sequential(nn.Linear(D, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
    return step, nn.GRU(input_size=hidden, hidden_size=hidden, num_layers=1, batch_first=True)


def packed_outputs(step: nn.Module, gru: nn.Module, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """GRU outputs [B, Lmax, H] through a packed sequence: padding never reaches the recurrence; padded steps return 0."""
    if bool((lengths == x.shape[1]).all()):  # no padding in the batch: identical maths, no packing overhead
        return gru(step(x))[0]
    packed = pack_padded_sequence(step(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
    out, _ = pad_packed_sequence(gru(packed)[0], batch_first=True, total_length=x.shape[1])
    return out


def gather_last(seq: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """seq[b, lengths[b] - 1]: the state at the true last step, never a padded one."""
    return seq[torch.arange(seq.shape[0]), lengths - 1]


class SupervisedSequenceGRU(nn.Module):
    """Linear(16,64)+LayerNorm+SiLU(+Dropout) -> GRU(64,64) -> Linear(64,1) applied at every step (~26k parameters)."""

    def __init__(self, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.step_proj, self.gru = _backbone(hidden, dropout)
        self.risk_head = nn.Linear(hidden, 1)

    def step_scores(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.risk_head(packed_outputs(self.step_proj, self.gru, x, lengths)).squeeze(-1)  # [B, Lmax] log-odds s_t

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return gather_last(self.step_scores(x, lengths), lengths)


def make_batch(store: RaggedSequences, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad the events of `idx` (all with n_ev >= 1) to the longest sequence of the batch."""
    n = store.n_ev[idx]
    steps = np.arange(int(n.max()))
    valid = steps[None, :] < n[:, None]
    pos = np.where(valid, store.offsets[idx][:, None] + steps[None, :], 0)
    return (torch.from_numpy(np.asarray(store.x[pos] * valid[..., None])), torch.from_numpy(n.astype(np.int64)),
            torch.from_numpy(np.asarray(store.cdays[pos] * valid, dtype=np.float32)))


def _length_bucketed_batches(n: np.ndarray, idx: np.ndarray, bs: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Random mini-batches that each contain a single sequence length (no padding, no packing); batch order is shuffled."""
    perm, out = rng.permutation(idx), []
    for length in np.unique(n[perm]):
        part = perm[n[perm] == length]
        out += [part[i:i + bs] for i in range(0, len(part), bs)]
    return [out[i] for i in rng.permutation(len(out))]


# ---------------------------------------------------------------------------------------------------------------------
# 4. E06: supervised 5-fold OOF GRU
# ---------------------------------------------------------------------------------------------------------------------
def make_fold_splits(y_active: np.ndarray, n_folds: int, seed: int, inner_val_frac: float = 0.2) -> list[dict[str, np.ndarray]]:
    """Per fold: held-out 1/k plus a stratified inner_train / inner_val split of the other (k-1)/k. Indices refer to y_active."""
    folds = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (train, held) in enumerate(skf.split(np.zeros(len(y_active)), y_active)):
        inner_train, inner_val = train_test_split(train, test_size=inner_val_frac, stratify=y_active[train], random_state=seed + k)
        folds.append({"inner_train": np.sort(inner_train), "inner_val": np.sort(inner_val), "heldout": np.sort(held)})
    return folds


@torch.no_grad()
def predict_trajectory(model: SupervisedSequenceGRU, store: RaggedSequences, idx: np.ndarray, bs: int = 8192) -> dict[str, np.ndarray]:
    """Last-step log-odds, delta (last - first) and population std of s_t, per case in `idx` order (all n_ev >= 1)."""
    model.eval()
    n_all, out = store.n_ev, {k: np.empty(len(idx)) for k in ("last", "delta", "std")}
    order = np.argsort(n_all[idx], kind="stable")
    for s in range(0, len(idx), bs):
        sel = order[s:s + bs]
        x, ln, _ = make_batch(store, idx[sel])
        sc = model.step_scores(x, ln)
        mask = torch.arange(sc.shape[1])[None, :] < ln[:, None]
        mean = (sc * mask).sum(1) / ln
        out["last"][sel] = gather_last(sc, ln).numpy()
        out["delta"][sel] = (gather_last(sc, ln) - sc[:, 0]).numpy()
        out["std"][sel] = torch.sqrt((((sc - mean[:, None]) * mask) ** 2).sum(1) / ln).numpy()
    return out


def train_fold_model(store: RaggedSequences, y: np.ndarray, inner_train: np.ndarray, inner_val: np.ndarray, cfg: SeqConfig,
                     seed: int) -> tuple[SupervisedSequenceGRU, dict[str, Any]]:
    """BCE at the last step on inner_train; the epoch with the best inner_val ROC-AUC is kept. The held-out fold is never passed in."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SupervisedSequenceGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n, yt = store.n_ev, torch.from_numpy(y.astype(np.float32))
    best, hist = {"auc": -1.0, "epoch": 0, "state": None}, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for b in _length_bucketed_batches(n, inner_train, cfg.batch_size, rng):
            x, ln, _ = make_batch(store, b)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x, ln), yt[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        auc = float(roc_auc_score(y[inner_val], predict_trajectory(model, store, inner_val, cfg.infer_batch_size)["last"]))
        hist.append({"epoch": epoch, "train_loss": total / len(inner_train), "inner_val_auc": auc})
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": epoch, "state": deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "best_inner_val_auc": best["auc"], "history": hist}


_STORE_FIELDS = ("case_id", "offsets", "x", "cdays", "t0days", "raw")


def share_stores(stores: dict[str, RaggedSequences], directory: Path | str) -> None:
    """Write the ragged arrays once as .npy so that worker processes can memory-map them (no per-process copies)."""
    for split, st in stores.items():
        for f in _STORE_FIELDS:
            np.save(Path(directory) / f"{split}__{f}.npy", getattr(st, f))


def load_shared_stores(directory: Path | str) -> dict[str, RaggedSequences]:
    splits = sorted({p.name.split("__")[0] for p in Path(directory).glob("*__case_id.npy")})
    return {s: RaggedSequences(**{f: np.load(Path(directory) / f"{s}__{f}.npy", mmap_mode="r") for f in _STORE_FIELDS}) for s in splits}


def _e06_fold_compute(stores: dict[str, RaggedSequences], y_fit: np.ndarray, inner_train: np.ndarray, inner_val: np.ndarray, held: np.ndarray,
                      cfg: SeqConfig, seed: int, trainer: Callable[..., tuple[nn.Module, dict]]) -> dict[str, Any]:
    """Train one fold on (inner_train, inner_val) only, then score the held-out fold and every non-fit split."""
    fit = stores["train_fit"]
    model, info = trainer(fit, y_fit, inner_train, inner_val, cfg, seed)
    others = {s: predict_trajectory(model, st, np.flatnonzero(st.n_ev >= 1), cfg.infer_batch_size) for s, st in stores.items() if s != "train_fit"}
    return {"info": info, "state": getattr(model, "state_dict", dict)(), "held": predict_trajectory(model, fit, held, cfg.infer_batch_size), "others": others}


def e06_fold_job(shared_dir: str, y_fit: np.ndarray, inner_train: np.ndarray, inner_val: np.ndarray, held: np.ndarray, cfg: SeqConfig, seed: int,
                 threads: int) -> dict[str, Any]:
    """Process-pool entry point (must stay importable at module level for Windows spawn)."""
    torch.set_num_threads(threads)
    return _e06_fold_compute(load_shared_stores(shared_dir), y_fit, inner_train, inner_val, held, cfg, seed, train_fold_model)


def run_e06_oof_pipeline(stores: dict[str, RaggedSequences], y_fit: np.ndarray, cfg: SeqConfig,
                         trainer: Callable[..., tuple[nn.Module, dict]] = train_fold_model, executor: Any = None, shared_dir: str | None = None,
                         threads: int = 2) -> dict[str, Any]:
    """5-fold OOF inside TRAIN_FIT (active cases only). TRAIN_STOP / VALIDATION get the mean of the per-fold statistics.

    Only TRAIN_FIT features/labels are used for fitting; the TRAIN_STOP/VALIDATION stores are only scored. With `executor` (a
    ProcessPoolExecutor) and `shared_dir` (see share_stores) the 5 folds run as parallel processes.
    Returns {frames: {split: DataFrame[case_id + E06_COLS]}, folds: diagnostics, states, fold_splits}.
    """
    fit = stores["train_fit"]
    active = np.flatnonzero(fit.n_ev >= 1)
    splits = make_fold_splits(y_fit[active], cfg.n_folds, cfg.seed, cfg.inner_val_frac)
    idx = [tuple(active[fs[n]] for n in ("inner_train", "inner_val", "heldout")) for fs in splits]
    if executor is not None:
        futures = [executor.submit(e06_fold_job, shared_dir, y_fit, *ix, cfg, cfg.seed + k, threads) for k, ix in enumerate(idx)]
        results = [f.result() for f in futures]
    else:
        results = [_e06_fold_compute(stores, y_fit, *ix, cfg, cfg.seed + k, trainer) for k, ix in enumerate(idx)]
    keys = ("last", "delta", "std")
    oof = {k: np.full(len(fit.case_id), np.nan) for k in keys}
    acc = {s: {k: np.zeros(int((st.n_ev >= 1).sum())) for k in keys} for s, st in stores.items() if s != "train_fit"}
    diag, states = [], []
    for k, (res, (inner_train, inner_val, held)) in enumerate(zip(results, idx)):
        for key in keys:
            oof[key][held] = res["held"][key]
            for s, d in acc.items():
                d[key] += res["others"][s][key] / cfg.n_folds
        held_auc = float(roc_auc_score(y_fit[held], res["held"]["last"])) if len(np.unique(y_fit[held])) == 2 else float("nan")
        info = res["info"]
        diag.append({"fold": k, "n_inner_train": len(inner_train), "n_inner_val": len(inner_val), "n_heldout": len(held),
                     "heldout_auc_report_only": held_auc, **{a: b for a, b in info.items() if a != "history"}, "history": info.get("history", [])})
        states.append(res["state"])
    frames = {"train_fit": e06_frame(fit.case_id, fit.n_ev, oof["last"], oof["delta"], oof["std"])}
    for s, d in acc.items():
        full = {k: np.full(len(stores[s].case_id), np.nan) for k in keys}
        for k in keys:
            full[k][stores[s].n_ev >= 1] = d[k]
        frames[s] = e06_frame(stores[s].case_id, stores[s].n_ev, full["last"], full["delta"], full["std"])
    return {"frames": frames, "folds": diag, "states": states, "fold_splits": splits}


def e06_frame(case_id: np.ndarray, n_ev: np.ndarray, last: np.ndarray, delta: np.ndarray, std: np.ndarray) -> pd.DataFrame:
    """MNAR contract: n_ev == 0 -> NaN in all three columns."""
    df = pd.DataFrame({"case_id": case_id, E06_COLS[0]: last, E06_COLS[1]: delta, E06_COLS[2]: std})
    df.loc[np.asarray(n_ev) == 0, E06_COLS] = np.nan
    return df


# ---------------------------------------------------------------------------------------------------------------------
# 5. E07: CoLES self-supervised encoder (never sees a label)
# ---------------------------------------------------------------------------------------------------------------------
class CoLESSequenceEncoder(nn.Module):
    """Same backbone as the GRU + Linear(64,32)+SiLU+Linear(32,8) projection head, L2-normalised output."""

    def __init__(self, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.step_proj, self.gru = _backbone(hidden, dropout)
        self.proj_head = nn.Sequential(nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 8))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        u = self.proj_head(gather_last(packed_outputs(self.step_proj, self.gru, x, lengths), lengths))
        return u / (u.norm(dim=1, keepdim=True) + 1e-8)


def make_coles_views(lengths: torch.Tensor, keep_prob: float, gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Non-degenerate split-subsequence pairs for every row with L >= 2. Returns (mask1, mask2, a, b), masks [B, Lmax].

    L = 2: view 1 = {e1}, view 2 = {e0}.  L >= 3: random a != b; b in view 1 and a not in view 1; a in view 2 and b not in view 2,
    so the two index sets can never coincide.
    """
    B, Lmax = len(lengths), int(lengths.max())
    pos = torch.arange(Lmax)[None, :]
    valid = pos < lengths[:, None]
    a = torch.floor(torch.rand(B, generator=gen) * lengths).long().clamp(max=Lmax - 1)
    b = (a + 1 + torch.floor(torch.rand(B, generator=gen) * (lengths - 1)).long()) % lengths
    two = lengths == 2
    a, b = torch.where(two, torch.zeros_like(a), a), torch.where(two, torch.ones_like(b), b)
    rows = torch.arange(B)
    m1 = (torch.rand(B, Lmax, generator=gen) < keep_prob) & valid
    m2 = (torch.rand(B, Lmax, generator=gen) < keep_prob) & valid
    m1[rows, b], m1[rows, a] = True, False
    m2[rows, a], m2[rows, b] = True, False
    return m1, m2, a, b


def select_subsequence(x: torch.Tensor, cdays: torch.Tensor, mask: torch.Tensor, inter: dict[str, float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the masked events (original order) and RECOMPUTE feature 1 from the creation dates of the kept events (0.0 at the first)."""
    lens = mask.sum(1)
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)  # kept events first, order preserved
    k = int(lens.max())
    idx = order[:, :k]
    xs = torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[2])).clone()
    cs = torch.gather(cdays, 1, idx)
    valid = torch.arange(k)[None, :] < lens[:, None]
    f1 = torch.zeros(len(lens), k)
    if k > 1:
        f1[:, 1:] = (torch.log1p(torch.clamp(cs[:, 1:] - cs[:, :-1], min=0.0)) - inter["mean"]) / inter["std"]
    xs[:, :, 1] = f1 * valid
    return xs * valid[..., None], lens


def coles_infonce(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    s = z1 @ z2.T / tau
    t = torch.arange(len(z1))
    return 0.5 * (F.cross_entropy(s, t) + F.cross_entropy(s.T, t))


@torch.no_grad()
def encode_store(model: CoLESSequenceEncoder, store: RaggedSequences, meta: dict[str, Any], bs: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """(8-d embedding of the full sequence for n_ev >= 1, split cosine for n_ev >= 2); NaN elsewhere. Halves: [0, L//2) and [L//2, L)."""
    model.eval()
    inter = meta["features"]["log_inter_event_days"]
    emb, cos = np.full((len(store.case_id), 8), np.nan), np.full(len(store.case_id), np.nan)
    idx = np.flatnonzero(store.n_ev >= 1)
    idx = idx[np.argsort(store.n_ev[idx], kind="stable")]
    for s in range(0, len(idx), bs):
        sel = idx[s:s + bs]
        x, ln, cd = make_batch(store, sel)
        emb[sel] = model(x, ln).numpy()
        two = ln >= 2
        if two.any():
            xx, ll, cc = x[two], ln[two], cd[two]
            pos = torch.arange(xx.shape[1])[None, :]
            valid = pos < ll[:, None]
            first = (pos < (ll // 2)[:, None]) & valid
            xa, la = select_subsequence(xx, cc, first, inter)
            xb, lb = select_subsequence(xx, cc, (~first) & valid, inter)
            cos[sel[two.numpy()]] = (model(xa, la) * model(xb, lb)).sum(1).numpy()
    return emb, cos


def e07_frame(case_id: np.ndarray, n_ev: np.ndarray, emb: np.ndarray, cos: np.ndarray) -> pd.DataFrame:
    """MNAR contract: n_ev == 0 -> NaN in all nine columns; the split cosine also needs n_ev >= 2."""
    df = pd.DataFrame(emb, columns=E07_COLS[:8])
    df.insert(0, "case_id", case_id)
    df[E07_COLS[8]] = cos
    n = np.asarray(n_ev)
    df.loc[n == 0, E07_COLS] = np.nan
    df.loc[n < 2, E07_COLS[8]] = np.nan
    return df


def run_e07_coles_pipeline(stores: dict[str, RaggedSequences], meta: dict[str, Any], cfg: SeqConfig) -> dict[str, Any]:
    """One encoder on TRAIN_FIT cases with L >= 2. The signature has no label argument: E07 is label-free by construction."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    fit, inter = stores["train_fit"], meta["features"]["log_inter_event_days"]
    idx = np.flatnonzero(fit.n_ev >= 2)
    model = CoLESSequenceEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, nb = 0.0, 0
        perm = rng.permutation(idx)
        for s in range(0, len(perm), cfg.coles_batch_size):
            b = perm[s:s + cfg.coles_batch_size]
            if len(b) < 2:
                continue
            x, ln, cd = make_batch(fit, b)
            m1, m2, _, _ = make_coles_views(ln, cfg.keep_prob, gen)
            (x1, l1), (x2, l2) = select_subsequence(x, cd, m1, inter), select_subsequence(x, cd, m2, inter)
            opt.zero_grad(set_to_none=True)
            loss = coles_infonce(model(x1, l1), model(x2, l2), cfg.tau)
            loss.backward()
            opt.step()
            total, nb = total + loss.item(), nb + 1
        hist.append({"epoch": epoch, "loss": total / max(nb, 1)})
    frames, max_norm_err = {}, 0.0
    for s, st in stores.items():
        emb, cos = encode_store(model, st, meta, cfg.infer_batch_size)
        ok = np.isfinite(emb).all(1)
        if ok.any():
            max_norm_err = max(max_norm_err, float(np.abs(np.linalg.norm(emb[ok], axis=1) - 1.0).max()))
        frames[s] = e07_frame(st.case_id, st.n_ev, emb, cos)
    return {"frames": frames, "history": hist, "state": model.state_dict(), "n_train_cases": len(idx), "max_l2_norm_error": max_norm_err}


def e07_job(shared_dir: str, meta: dict[str, Any], cfg: SeqConfig, threads: int) -> dict[str, Any]:
    """Process-pool entry point for E07 (memory-mapped stores, no labels are ever loaded)."""
    torch.set_num_threads(threads)
    return run_e07_coles_pipeline(load_shared_stores(shared_dir), meta, cfg)
