"""Lockbox scorer (SPEC-LOCKBOX-EVAL-V1.1 section 1.3): one split, four memory-isolated phase subprocesses, zero fitting, zero labels.

    score_split(split_name, silver_release_id=..., data_root=..., work_dir=...)

Phase 1  Silver -> blind scaffold (case_id, date_decision) from the split map -> Gold W4 d01..d09 (< T0) -> 134 columns, frozen vocabulary.
Phase 2  V5 Clean + Platt (134) and V5-SR11-7-Clean + Platt (129); LightGBM always loaded with `model_str` (L7).
Phase 3  P2 depth-2 (28), E06 GRU 5-fold mean (4, capped to 20 events), E08 static (8) + 5-fold GNN (11) with the locked scalers (L6), TabM 3 seeds.
Phase 4  P2/E09, E08, E10 static and E10 gated stacks from their locked JSON parameters.

Every phase runs in its own Python process (`python -m credit_risk.lockbox.pipeline --phase N --context ctx.json`), writes its outputs into the
work folder and exits, so its peak private memory (USS) is measured alone. No label column ever enters a frame or a file (M5).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from credit_risk.lockbox import contracts as C

SCAFFOLD_FILE = "lockbox_blind_scaffold.parquet"
X_FILE = "x_w4.parquet"
GOLD_GROUPS = ("d01_applprev", "d02_bureau_summary", "d03_profile", "d04_bureau_b", "d05_bureau_a", "d06_person", "d07_static_app",
               "d08_cashflow_liquidity", "d09_financial_ratios")
SEQ_CAP = 20  # E06 / E08 keep at most the 20 most recent applprev events before T0
TABM_SEEDS = (42, 43, 44)
TABM_KW = {"k": 16, "numeric_embedding": "ple", "d_emb": 4, "d_hidden": 256, "n_blocks": 3, "dropout": 0.15}  # run_e04_tabm VARIANTS / MODEL_KW
GB = 1024**3


@dataclass
class LockboxContext:
    split_name: str
    silver_release_id: str
    data_root: str
    work_dir: str
    torch_threads: int = 6  # the E06 / E08 worker setting (bit-level parity of the GRU / GNN outputs)

    def path(self, *parts: str) -> Path:
        return Path(self.work_dir).joinpath(*parts)

    @property
    def gold_override(self) -> frozenset[str] | None:
        from credit_risk.gold.contracts import ALLOWED_GOLD_SPLITS

        return None if self.split_name in ALLOWED_GOLD_SPLITS else frozenset({self.split_name})


# ---------------------------------------------------------------------------------------------------------------------
# small shared helpers (unit-tested)
# ---------------------------------------------------------------------------------------------------------------------
def remove_tree(path: Path, attempts: int = 10) -> None:
    """rmtree that clears the Windows read-only attribute (os.rmdir refuses it) and retries transient locks (indexer / antivirus)."""
    def clear_readonly(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, stat.S_IWRITE)
        func(p)

    for attempt in range(attempts):
        try:
            shutil.rmtree(path, onexc=clear_readonly)
            return
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)


def write_blind(df: pd.DataFrame, path: Path) -> None:
    C.assert_blind(df, str(path))
    df.to_parquet(path, index=False)


def read_blind(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=columns)
    C.assert_blind(df, str(path))
    return df


def lockbox_case_transform(frame: pd.DataFrame) -> np.ndarray:
    """`hetero_gnn_e08.case_transform`, but an employment_length outside the 3 known labels becomes NaN instead of raising (OOD patch)."""
    from credit_risk.models import hetero_gnn_e08 as G

    f = frame.copy()
    emp = f["employment_length"].astype(object)
    f["employment_length"] = emp.where(emp.isin(list(G.EMPLOYMENT_ORDINAL)), other=np.nan)
    return G.case_transform(f)


def cap_sequences(store: Any, k: int = SEQ_CAP) -> tuple[Any, np.ndarray]:
    """Keep the k most recent events per case (OOD patch for n > 20). Returns (capped store, seq_capped = n_raw >= k)."""
    from credit_risk.models import hetero_gnn_e08 as G
    from credit_risk.models import sequence_e06_e07 as S

    n_raw = store.n_ev.copy()
    capped = (n_raw >= k).astype(np.float64)
    if n_raw.max(initial=0) <= k:  # nothing to cut (always the case on TRAIN / VALIDATION)
        return store, capped
    offsets, pos = G.cap_last_k(store.offsets, k)
    return S.RaggedSequences(store.case_id, offsets, store.x[pos], store.cdays[pos], store.t0days, store.raw[pos]), capped


def load_vocab() -> dict[str, list[str]]:
    return json.loads((C.REPO_ROOT / C.V5 / "categorical_vocabulary_v2.json").read_text(encoding="utf-8"))


def load_x(ctx: LockboxContext) -> pd.DataFrame:
    """case_id + the 134 W4 columns, categoricals re-typed with the frozen vocabulary (Parquet does not keep unused categories)."""
    x = read_blind(ctx.path(X_FILE))
    for col, cats in load_vocab().items():
        x[col] = x[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
    return x


def booster(rel: str) -> Any:
    import lightgbm as lgb

    return lgb.Booster(model_str=(C.REPO_ROOT / rel).read_text(encoding="utf-8"))  # never model_file= (L7: non-ASCII paths)


def _json(rel: str) -> Any:
    return json.loads((C.REPO_ROOT / rel).read_text(encoding="utf-8"))


def _silver(ctx: LockboxContext) -> Any:
    from credit_risk.silver.storage import SilverStorageResolver

    return SilverStorageResolver(base_dir=ctx.data_root)


def _stream(ctx: LockboxContext, name: str, scores: np.ndarray, scaffold: pd.DataFrame) -> None:
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(scaffold) or not np.isfinite(scores).all():
        raise RuntimeError(f"stream {name}: {len(scores)} scores for {len(scaffold)} cases or non-finite values")
    ctx.path("streams").mkdir(exist_ok=True)
    write_blind(pd.DataFrame({"case_id": scaffold["case_id"].to_numpy(), "date_decision": scaffold["date_decision"].to_numpy(), "y_score": scores}),
                ctx.path("streams", f"{name}.parquet"))


# ---------------------------------------------------------------------------------------------------------------------
# Phase 1: Silver -> blind scaffold -> Gold W4 (134)
# ---------------------------------------------------------------------------------------------------------------------
def phase1(ctx: LockboxContext) -> dict[str, Any]:
    from credit_risk.gold import feature_wave1 as W1
    from credit_risk.gold import feature_wave2 as W2
    from credit_risk.gold import feature_wave3 as W3
    from credit_risk.gold import feature_wave4 as W4
    from credit_risk.gold.scaffold import read_silver_for_gold, resolve_silver_split_map_path
    from credit_risk.gold.storage import gold_connect
    from credit_risk.models.dataset import get_feature_metadata, validate_feature_matrix_contract
    from credit_risk.models.matrix_builder import encode_features

    split, rel, sres, override = ctx.split_name, ctx.silver_release_id, _silver(ctx), ctx.gold_override
    gold_dir = ctx.path("gold")
    gold_dir.mkdir(parents=True, exist_ok=True)
    scaffold_path = ctx.path(SCAFFOLD_FILE)
    con = gold_connect()
    try:
        base = read_silver_for_gold("base", rel, [split], sres, con=con, allowed_splits_override=override)
        base.create_view("_lockbox_base")
        map_sql = resolve_silver_split_map_path(rel, sres).resolve().as_posix()
        outside = con.execute(f"SELECT COUNT(*) FROM _lockbox_base b LEFT JOIN read_parquet('{map_sql}') m ON b.case_id = m.case_id "
                              f"WHERE m.internal_subsplit IS DISTINCT FROM '{split}'").fetchone()[0]
        if outside != 0:
            raise C.LockboxPerimeterError(f"{outside} Silver base rows outside split {split}")
        con.execute(f"""COPY (SELECT CAST(b.case_id AS BIGINT) AS case_id, CAST(b.date_decision AS VARCHAR) AS date_decision
                     FROM _lockbox_base b JOIN read_parquet('{map_sql}') m ON b.case_id = m.case_id
                     WHERE m.internal_subsplit = '{split}' ORDER BY b.case_id) TO '{scaffold_path.resolve().as_posix()}' (FORMAT PARQUET)""")
        con.execute("DROP VIEW IF EXISTS _lockbox_base")
        scaffold = read_blind(scaffold_path)
        if len(scaffold) == 0 or scaffold["case_id"].duplicated().any() or list(scaffold.columns) != ["case_id", "date_decision"]:
            raise RuntimeError(f"blind scaffold for {split} is empty, duplicated or has unexpected columns {list(scaffold.columns)}")

        out = {g: gold_dir / f"{g}.parquet" for g in GOLD_GROUPS}
        kw = {"scaffold_parquet_path": scaffold_path, "silver_release_id": rel, "subsplit": split, "silver_resolver": sres, "con": con,
              "allowed_splits_override": override}
        W1.build_d01_applprev_table(output_parquet_path=out["d01_applprev"], **kw)
        W2.build_d03_profile_table(output_parquet_path=out["d03_profile"], **kw)
        W2.build_d02_bureau_summary_table(output_parquet_path=out["d02_bureau_summary"], **kw)
        W3.build_d04_bureau_b_table(output_parquet_path=out["d04_bureau_b"], **kw)
        W3.build_d05_bureau_a_table(output_parquet_path=out["d05_bureau_a"], **kw)
        W3.build_d06_person_table(output_parquet_path=out["d06_person"], **kw)
        W3.build_d07_static_app_table(output_parquet_path=out["d07_static_app"], **kw)
        W4.build_d08_cashflow_liquidity_table(output_parquet_path=out["d08_cashflow_liquidity"], **kw)
        W4.build_d09_financial_ratios_table(scaffold_parquet_path=scaffold_path, d02_path=out["d02_bureau_summary"], d03_path=out["d03_profile"],
                                            d05_path=out["d05_bureau_a"], d08_path=out["d08_cashflow_liquidity"],
                                            output_parquet_path=out["d09_financial_ratios"], con=con)
        for g, p in out.items():
            C.assert_blind(pq.read_schema(p).names, g)
        # same join as models.dataset.load_gold_split, minus the label table
        joins = " ".join(f"LEFT JOIN read_parquet('{out[g].resolve().as_posix()}') {g} ON s.case_id = {g}.case_id" for g in GOLD_GROUPS)
        cols = ", ".join(f"{g}.* EXCLUDE (case_id)" for g in GOLD_GROUPS)
        df = con.execute(f"SELECT s.case_id, {cols} FROM read_parquet('{scaffold_path.resolve().as_posix()}') s {joins} ORDER BY s.case_id ASC").fetchdf()
    finally:
        con.close()
    if len(df) != len(scaffold) or not df["case_id"].is_unique or not np.array_equal(df["case_id"].to_numpy(), scaffold["case_id"].to_numpy()):
        raise RuntimeError("Gold join is not 1:1 with the blind scaffold")
    meta = get_feature_metadata(wave=4)
    missing = [c for c in meta.all_feature_columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"Gold W4 join lacks {len(missing)} predictors, e.g. {missing[:5]}")
    x_enc = encode_features(df[meta.all_feature_columns], load_vocab(), meta.numeric_columns, meta.boolean_columns)
    x_out = pd.concat([df["case_id"].astype("int64"), x_enc[meta.all_feature_columns]], axis=1)
    validate_feature_matrix_contract(x_out, expected_rows=len(scaffold), wave=4)
    write_blind(x_out, ctx.path(X_FILE))
    return {"rows": len(scaffold), "outside_count": int(outside), "n_features": len(meta.all_feature_columns)}


# ---------------------------------------------------------------------------------------------------------------------
# Phase 2: V5 Clean + Platt, V5-SR11-7-Clean + Platt
# ---------------------------------------------------------------------------------------------------------------------
def sr11_7_model() -> tuple[Any, list[str], Any]:
    """V5-SR11-7-Clean booster, its 129 features and its Platt map (all from pinned files)."""
    from credit_risk.models.calibration import ProbabilityCalibrator

    sr = booster(C.V5 + "sr11_7_clean/model.txt")
    features = _json(C.V5 + "sr11_7_clean/feature_list.json")
    if sr.feature_name() != features:
        raise RuntimeError("V5-SR11-7-Clean booster features differ from its feature_list.json")
    platt = ProbabilityCalibrator.from_dict({k: v for k, v in _json(C.V5 + "sr11_7_clean/calibrator_params.json").items() if k in ("method", "A", "B")})
    return sr, features, platt


def phase2(ctx: LockboxContext) -> dict[str, Any]:
    from credit_risk.models.calibration import ProbabilityCalibrator

    scaffold, x = read_blind(ctx.path(SCAFFOLD_FILE)), load_x(ctx)
    v5 = booster(C.V5 + "model.txt")
    raw_v5 = v5.predict(x[v5.feature_name()])
    platt_v5 = ProbabilityCalibrator.from_dict(_json(C.V5 + "calibrated/calibrator_params.json")["calibrators"]["platt"])
    sr, sr_features, platt_sr = sr11_7_model()
    raw_sr = sr.predict(x[sr_features])
    if not (platt_v5.params["A"] > 0 and platt_sr.params["A"] > 0):
        raise RuntimeError("a Platt slope A is not positive")
    _stream(ctx, "v5_clean_platt", platt_v5.predict_proba(raw_v5), scaffold)
    _stream(ctx, "v5_sr11_7_clean_platt", platt_sr.predict_proba(raw_sr), scaffold)
    ctx.path("features").mkdir(exist_ok=True)
    write_blind(pd.DataFrame({"case_id": scaffold["case_id"].to_numpy(), "v5_clean_raw": raw_v5, "v5_sr11_7_clean_raw": raw_sr}),
                ctx.path("features", "v5_raw.parquet"))
    return {"rows": len(scaffold)}


# ---------------------------------------------------------------------------------------------------------------------
# Phase 3: P2 depth-2, E06 GRU, E08 static + GNN, E04 TabM
# ---------------------------------------------------------------------------------------------------------------------
def _cba_graph(nodes: pd.DataFrame, case_id: np.ndarray, scaler: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`hetero_gnn_e08.assemble_cba_graph` for one split, with the locked TRAIN_FIT scaler instead of a fresh fit."""
    from credit_risk.models import hetero_gnn_e08 as G

    index = pd.Index(case_id)
    pos = index.get_indexer(nodes["case_id"].to_numpy())
    if (pos < 0).any():
        raise ValueError("a cba node belongs to a case_id outside the scaffold")
    counts = np.bincount(pos, minlength=len(case_id)).astype(np.int64)
    if counts.max(initial=0) > G.K_MAX:
        raise ValueError("a case has more than K_MAX capped nodes")
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    x = np.zeros((int(offsets[-1]), G.D_CBA), np.float32)
    raw = nodes[[f"x{i}" for i in range(G.D_CBA)]].to_numpy(np.float32)
    x[offsets[pos] + nodes["rn"].to_numpy(np.int64) - 1] = raw
    obs = np.isfinite(x[:, :G.N_CBA_CONT]).astype(np.uint8)
    x[:, :G.N_CBA_CONT] = G.apply_cba_scaler(x[:, :G.N_CBA_CONT], scaler)
    return offsets, x, obs


def phase3(ctx: LockboxContext) -> dict[str, Any]:
    import torch

    from credit_risk.models import bureau_depth2_p2_e09 as D
    from credit_risk.models import hetero_gnn_e08 as G
    from credit_risk.models import sequence_e06_e07 as S
    from credit_risk.models.tabm import TabMModel, TabMPreprocessor, predict_proba_tabm
    from credit_risk.silver.reader import read_silver_table

    torch.set_num_threads(ctx.torch_threads)
    split, sres = ctx.split_name, _silver(ctx)
    scaffold = read_blind(ctx.path(SCAFFOLD_FILE))
    case_id = scaffold["case_id"].to_numpy()
    feat = ctx.path("features")
    feat.mkdir(exist_ok=True)

    # ---- DuckDB only: P2 depth-2, applprev PIT events, bureau-A contract nodes (same reads as the research runners + the split filter) ----
    spill = ctx.path("spill")
    con = D.make_connection(spill)
    try:
        def view(table: str, name: str, value_mode: str | None = None) -> None:
            kw = {"value_mode": value_mode} if value_mode else {}
            read_silver_table(table, release_id=ctx.silver_release_id, con=con, allowed_internal_splits=[split], resolver=sres, **kw).create_view(name)

        view("credit_bureau_a_2", "p2_a", "raw_exact")
        view("credit_bureau_b_2", "p2_b", "raw_exact")
        p2, p2_diag = D.extract_depth2(con, "p2_a", "p2_b", scaffold, n_partitions=8)
        view("applprev_1", "applprev_src")
        events = S.query_pit_events(con, "applprev_src", scaffold)
        view("credit_bureau_a_1", "cba1_src")
        view("credit_bureau_a_2", "cba2_src", "raw_exact")
        chunks: list[pd.DataFrame] = []
        static, cba_audit = G.extract_cba(con, "cba1_src", "cba2_src", scaffold, 8, sink=lambda k, df: chunks.append(df))
    finally:
        con.close()
        gc.collect()
        shutil.rmtree(spill, ignore_errors=True)
    if not (np.array_equal(p2["case_id"].to_numpy(), case_id) and np.array_equal(static["case_id"].to_numpy(), case_id)):
        raise RuntimeError("P2 / E08 static outputs are not 1:1 with the scaffold")
    pit_violations = int((events["cdays"] >= events["t0days"]).sum())
    if pit_violations:
        raise RuntimeError(f"{pit_violations} applprev events on/after T0")
    write_blind(p2, feat / "p2_depth2.parquet")
    write_blind(p2_diag, feat / "p2_diag.parquet")

    # ---- E06: frozen preprocessor, capped store, 5-fold mean of the GRU trajectory statistics ----
    meta = S.load_meta(C.REPO_ROOT / C.V5 / "sequence/sequence_preprocessor_meta.json")
    t0 = pd.to_datetime(scaffold["date_decision"]).to_numpy().astype("datetime64[D]").astype(np.int64).astype(np.int32)
    store_raw = S.build_ragged(events, case_id, t0, meta)
    del events
    n_ev_gt_cap = int((store_raw.n_ev > SEQ_CAP).sum())
    store, seq_capped = cap_sequences(store_raw)
    active = np.flatnonzero(store.n_ev >= 1)
    keys = ("last", "delta", "std")
    acc = {k: np.zeros(len(active)) for k in keys}
    for k in range(5):
        model = S.SupervisedSequenceGRU()
        model.load_state_dict(torch.load(C.REPO_ROOT / C.V5 / f"sequence/e06_gru_fold{k}.pt", map_location="cpu", weights_only=True))
        res = S.predict_trajectory(model, store, active, 8192)
        for key in keys:
            acc[key] += res[key] / 5
    full = {k: np.full(len(case_id), np.nan) for k in keys}
    for k in keys:
        full[k][active] = acc[k]
    e06 = S.e06_frame(case_id, store.n_ev, full["last"], full["delta"], full["std"]).assign(seq_capped=seq_capped)
    write_blind(e06, feat / "e06.parquet")

    # ---- E08: prev graph (same capped store), cba CSR with the locked scaler, case matrix, 5-fold GNN mean ----
    scalers = C.load_e08_scalers()
    prev = G.build_prev_graph({split: store_raw}, (split,), G.K_MAX)
    k_prev = np.diff(prev["offsets"])
    k_cba = np.minimum(static["total_nodes"].to_numpy(), G.K_MAX)
    off_cba, x_cba, obs_cba = _cba_graph(pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["case_id", "rn"] + [f"x{i}" for i in range(G.D_CBA)]),
                                         case_id, scalers["cba_scaler"])
    del chunks
    if not np.array_equal(np.diff(off_cba), k_cba):
        raise RuntimeError("cba node counts differ from min(total_nodes, 20)")
    x = load_x(ctx)
    raw_case = lockbox_case_transform(x[G.CASE_COLS])
    graph = G.RaggedHeteroGraph(case_id, G.build_case_matrix(raw_case, scalers["case_scaler"], k_prev, k_cba), prev["offsets"], prev["x"], prev["obs"],
                                off_cba, x_cba, obs_cba)
    agg: dict[str, np.ndarray] = {}
    for k in range(5):
        model = G.HeteroEgoGNN()
        model.load_state_dict(torch.load(C.REPO_ROOT / C.V5 / f"hetero_gnn/e08_sup_fold{k}.pt", map_location="cpu", weights_only=True))
        out = G.predict_outputs(model, graph, np.arange(len(case_id)), 8192)
        for key, v in out.items():  # hetero_gnn_e08.aggregate_sup_outputs: float64 accumulator of float32 / n_folds
            agg.setdefault(key, np.zeros(v.shape, np.float64))
            agg[key] += v / 5
    sup = G.sup_frame(case_id, k_prev, k_cba, {k: v.astype(np.float32) for k, v in agg.items()}, static["e08_cba_capped"].to_numpy())
    write_blind(static[["case_id"] + G.E08_STATIC_COLS + ["total_nodes"]], feat / "e08_static.parquet")
    write_blind(sup, feat / "e08_sup.parquet")
    write_blind(pd.DataFrame({"case_id": case_id, "k_prev": k_prev, "k_cba": k_cba}), feat / "e08_diag.parquet")
    del graph, x_cba, obs_cba, prev, store, store_raw
    gc.collect()

    # ---- E04 TabM: frozen preprocessor, 3 seeds (mean of the probabilities, as in run_e03 / run_e10) ----
    pre = TabMPreprocessor.load(C.REPO_ROOT / C.V5 / "tabm")
    xn, xa = pre.transform(x.drop(columns=["case_id"]))
    del x
    probs = {}
    for seed in TABM_SEEDS:
        model = TabMModel(pre.bin_edges, pre.n_aux, **TABM_KW)
        model.load_state_dict(torch.load(C.REPO_ROOT / C.V5 / f"tabm/tabm_model_tabm_mini_ple_seed{seed}.pt", map_location="cpu", weights_only=True))
        probs[f"tabm_seed{seed}"] = predict_proba_tabm(model, xn, xa, batch_size=2048, device="cpu")
    tabm = pd.DataFrame({"case_id": case_id, **probs})
    tabm["tabm_3seed_avg"] = np.column_stack([probs[f"tabm_seed{s}"] for s in TABM_SEEDS]).mean(axis=1)
    write_blind(tabm, feat / "tabm.parquet")
    return {"rows": len(case_id), "applprev_active": int(len(active)), "n_ev_gt_cap": n_ev_gt_cap, "seq_capped_cases": int(seq_capped.sum()),
            "cba_nodes": int(off_cba[-1]), "cba_audit": {k: int(v) for k, v in cba_audit.items()}}


# ---------------------------------------------------------------------------------------------------------------------
# Phase 4: the four stacks (no fitting: locked JSON parameters only)
# ---------------------------------------------------------------------------------------------------------------------
def phase4(ctx: LockboxContext) -> dict[str, Any]:
    from scipy.special import expit

    from credit_risk.models import e10_skew_fix_and_routing as E
    from credit_risk.models.ensemble import MultiFamilyEnsemble

    scaffold, x = read_blind(ctx.path(SCAFFOLD_FILE)), load_x(ctx)
    case_id = scaffold["case_id"].to_numpy()
    extra = [read_blind(ctx.path("features", f)) for f in ("p2_depth2.parquet", "e06.parquet", "e08_static.parquet", "e08_sup.parquet")]
    for e in extra:
        if not np.array_equal(e["case_id"].to_numpy(), case_id):
            raise RuntimeError("a feature table is not 1:1 with the scaffold")
    extra_df = pd.concat([e.drop(columns="case_id") for e in extra], axis=1)
    extra_df = extra_df.loc[:, ~extra_df.columns.duplicated()]  # e08_cba_capped: from the static table, as run_e08 (no_static_cols)

    def score(rel: str) -> np.ndarray:
        b = booster(rel)
        cols = b.feature_name()
        frame = x.drop(columns="case_id")
        add = [c for c in cols if c not in frame.columns]
        frame = pd.concat([frame, pd.DataFrame({c: extra_df[c].to_numpy(dtype=np.float32) for c in add})], axis=1)  # research recipe: extras as float32
        return b.predict(frame[cols])

    p_seq, p_e08, p_e10 = (score(C.V5 + r) for r in ("depth2/model_lgbm_p2_seq.txt", "hetero_gnn/model_lgbm_p2_e08_full.txt", "e10_routing/model_lgbm_e10_no_emb.txt"))
    tabm = read_blind(ctx.path("features", "tabm.parquet"))["tabm_3seed_avg"].to_numpy(np.float64)
    gnn = expit(extra_df["e08_gnn_oof_logit"].to_numpy(np.float64))
    diag = read_blind(ctx.path("features", "e08_diag.parquet"))
    ens = {name: MultiFamilyEnsemble.from_dict(_json(C.V5 + rel)[key]) for name, rel, key in (
        ("p2", "depth2/selected_p2_model.json", "ens_p2_tabm"), ("e08", "hetero_gnn/selected_e08_model.json", "ens_p2_gnn_tabm"),
        ("e10", "e10_routing/selected_e10_model.json", "ens_e10_static"))}
    gated = E.GatedLRStacker()
    gated.params = {k: v for k, v in _json(C.V5 + "e10_routing/gated_lr_e10.json").items() if k in ("feature_names", "mean", "std", "coef", "intercept", "C", "n_params")}
    regime = E.regime_of(diag["k_prev"].to_numpy(), diag["k_cba"].to_numpy())
    _stream(ctx, "p2_e09_ens_p2_tabm", ens["p2"].predict_proba({"gbdt": p_seq, "tabm": tabm}), scaffold)
    _stream(ctx, "e08_ens_p2_gnn_tabm", ens["e08"].predict_proba({"gbdt": p_e08, "tabm": tabm, "gnn": gnn}), scaffold)
    _stream(ctx, "e10_ens_e10_static", ens["e10"].predict_proba({"gbdt": p_e10, "tabm": tabm, "gnn": gnn}), scaffold)
    _stream(ctx, "e10_ens_e10_gated_lr", gated.predict_proba(E.gated_design(p_e10, tabm, gnn, regime)), scaffold)
    write_blind(pd.DataFrame({"case_id": case_id, "lgbm_p2_seq": p_seq, "lgbm_p2_e08_full": p_e08, "lgbm_e10_no_emb": p_e10}),
                ctx.path("features", "lgbm_members.parquet"))
    return {"rows": len(case_id)}


PHASES = {1: phase1, 2: phase2, 3: phase3, 4: phase4}


# ---------------------------------------------------------------------------------------------------------------------
# Phase 5A helpers on a finished work folder (label-free)
# ---------------------------------------------------------------------------------------------------------------------
def load_context(work_dir: Path | str) -> LockboxContext:
    return LockboxContext(**json.loads((Path(work_dir) / "context.json").read_text(encoding="utf-8")))


def blind_metadata(work_dir: Path | str) -> pd.DataFrame:
    """Per scored case: WEEK_NUM from the Silver base (only `case_id, WEEK_NUM` are projected, never the label), the E10 regime and the
    two thin-file flags (NO_HISTORY_TOTAL as in run_e08 / run_e10, NO_GRAPH_NEIGHBORS = k_prev == k_cba == 0)."""
    from credit_risk.models import e10_skew_fix_and_routing as E
    from credit_risk.silver.reader import read_silver_table

    ctx = load_context(work_dir)
    scaffold = read_blind(ctx.path(SCAFFOLD_FILE))
    ids = scaffold["case_id"].to_numpy()
    rel = read_silver_table("base", release_id=ctx.silver_release_id, allowed_internal_splits=[ctx.split_name], resolver=_silver(ctx))
    week = rel.project("case_id, WEEK_NUM").df()
    C.assert_blind(week, "Silver base projection")
    if week["case_id"].duplicated().any() or not pd.Index(ids).isin(week["case_id"]).all():
        raise RuntimeError("Silver base WEEK_NUM is duplicated or misses scored cases")
    diag = read_blind(ctx.path("features", "e08_diag.parquet"))
    p2d = read_blind(ctx.path("features", "p2_diag.parquet"), columns=["case_id", "diag_cba2_coverage_state", "diag_cbb2_coverage_state"])
    if not (np.array_equal(diag["case_id"].to_numpy(), ids) and np.array_equal(p2d["case_id"].to_numpy(), ids)):
        raise RuntimeError("E08 / P2 diagnostics are not 1:1 with the scaffold")
    k_prev, k_cba = diag["k_prev"].to_numpy(np.int64), diag["k_cba"].to_numpy(np.int64)
    meta = pd.DataFrame({"case_id": ids, "date_decision": scaffold["date_decision"].to_numpy(),
                         "WEEK_NUM": week.set_index("case_id")["WEEK_NUM"].reindex(ids).to_numpy(np.int64), "k_prev": k_prev, "k_cba": k_cba,
                         "regime": E.regime_of(k_prev, k_cba),
                         "is_no_history_total": ((p2d["diag_cba2_coverage_state"] < 2) & (p2d["diag_cbb2_coverage_state"] < 2)).to_numpy(),
                         "is_no_graph_neighbors": (k_prev == 0) & (k_cba == 0)})
    C.assert_blind(meta, "blind metadata")
    if list(meta.columns) != C.BLIND_METADATA_COLUMNS:
        raise RuntimeError(f"blind metadata columns {list(meta.columns)}")
    return meta


def monotonicity_x(work_dir: Path | str) -> dict[str, Any]:
    """SPEC 3.1 Q2 gate, label-free: the DEC-EXP-009 audit (9 '+1' features, +1 / +10 / +100 / up to the TRAIN_FIT P99, non-null rows,
    raw and calibrated PD) of V5-SR11-7-Clean on the fixed seed-42 sample of 5,000 rows of the scored X."""
    from credit_risk.models import v5_sr11_7_clean as M

    if C.sha256_file(C.REPO_ROOT / C.SR_AUDIT) != C.SR_AUDIT_SHA256:
        raise ValueError(f"{C.SR_AUDIT}: SHA-256 differs from the approved SR11-7 candidate manifest")
    p99 = _json(C.SR_AUDIT)["p99_reference_train_fit"]
    if set(p99) != set(M.MONOTONE_PLUS_ONE):
        raise ValueError("P99 reference does not cover exactly the 9 monotone features")
    sr, features, platt = sr11_7_model()
    x = load_x(load_context(work_dir))
    sample = x.iloc[M.sample_rows(len(x))].reset_index(drop=True)[features]
    del x
    audit = M.monotonicity_audit(lambda f: sr.predict(f), platt, sample, p99)
    return audit | {"violations": audit["violations_raw"] + audit["violations_calibrated"], "sample_rows": len(sample), "sample_seed": M.SAMPLE_SEED,
                    "perturbations": [f"+{d:g}" for d in M.PERTURB_DELTAS] + ["p99_train_fit"], "p99_reference": p99, "p99_source": C.SR_AUDIT,
                    "labels_read": 0}


# ---------------------------------------------------------------------------------------------------------------------
# orchestration: one subprocess per phase, USS sampled from the parent
# ---------------------------------------------------------------------------------------------------------------------
def _run_phase(ctx_path: Path, phase: int, work: Path) -> dict[str, Any]:
    import psutil

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(C.REPO_ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["PYTHONIOENCODING"] = "utf-8"
    log = work / f"phase{phase}.log"
    t0 = time.monotonic()
    with open(log, "w", encoding="utf-8") as fh:
        proc = psutil.Popen([sys.executable, "-m", "credit_risk.lockbox.pipeline", "--phase", str(phase), "--context", str(ctx_path)],
                            cwd=str(C.REPO_ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
        peak = 0
        while proc.poll() is None:
            try:
                peak = max(peak, sum(p.memory_full_info().uss for p in [proc] + proc.children(recursive=True)))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            time.sleep(0.25)
    seconds = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Lockbox phase {phase} failed (exit {proc.returncode}); see {log}:\n" + log.read_text(encoding="utf-8")[-4000:])
    result = json.loads((work / f"phase{phase}_result.json").read_text(encoding="utf-8"))
    return {"peak_uss_gb": round(peak / GB, 3), "seconds": round(seconds, 1), **result}


def score_split(split_name: str, *, silver_release_id: str, data_root: Path | str, work_dir: Path | str, blind: bool = True,
                decisions_path: Path | None = None, torch_threads: int = 6) -> dict[str, Any]:
    """Score one split through the 4 isolated phases; returns the stream files and per-phase peak USS. The scorer is blind by construction."""
    if not blind:
        raise C.LockboxPerimeterError("the Lockbox scorer has no labelled mode")
    split = C.authorize_split(split_name, silver_release_id, data_root, decisions_path)
    C.verify_pins(C.ARTIFACT_PINS)
    C.load_e08_scalers()
    work = Path(work_dir)
    if work.exists() and any(work.iterdir()):
        if not (work / "context.json").is_file():  # never wipe a folder that is not an earlier Lockbox work folder
            raise C.LockboxPerimeterError(f"refusing to reuse non-empty folder {work} (no context.json)")
        remove_tree(work)
    work.mkdir(parents=True, exist_ok=True)
    ctx = LockboxContext(split, silver_release_id, str(Path(data_root).resolve()), str(work.resolve()), torch_threads)
    ctx_path = work / "context.json"
    ctx_path.write_text(json.dumps(asdict(ctx), indent=2), encoding="utf-8")
    phases = {}
    for n in PHASES:
        phases[n] = _run_phase(ctx_path, n, work)
    streams = {s: str(work / "streams" / f"{s}.parquet") for s in C.STREAMS}
    for s, p in streams.items():
        C.assert_blind(pd.read_parquet(p).columns, s)
    result = {"split": split, "work_dir": str(work), "phases": phases, "streams": streams}
    (work / "score_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _phase_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="internal: run one Lockbox phase in this process")
    parser.add_argument("--phase", type=int, choices=sorted(PHASES), required=True)
    parser.add_argument("--context", type=Path, required=True)
    args = parser.parse_args(argv)
    ctx = LockboxContext(**json.loads(args.context.read_text(encoding="utf-8")))
    from credit_risk.gold.pit_scanner import get_peak_working_set_bytes

    t0 = time.monotonic()
    info = PHASES[args.phase](ctx)
    info |= {"phase_seconds": round(time.monotonic() - t0, 1), "peak_working_set_gb": round(get_peak_working_set_bytes() / GB, 3)}
    ctx.path(f"phase{args.phase}_result.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_phase_main())
