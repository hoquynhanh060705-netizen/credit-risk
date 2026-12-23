"""E08 (SPEC-E08-HETERO-GNN-V2.1): heterogeneous ego-graph GNN (case + applprev + cba_contract) + the pre-registered LightGBM ladder and 3-family ensemble.

    .venv\\Scripts\\python.exe scripts/experiments/run_e08_hetero_gnn.py --smoke-test   # 8,000 rows/split, 2 folds, 1 epoch, 20 trees, < 60 s
    .venv\\Scripts\\python.exe scripts/experiments/run_e08_hetero_gnn.py                # full, < 1,500 s

Three memory-isolated phases in ONE process: (1) DuckDB only (applprev PIT events + credit_bureau_a_1 x credit_bureau_a_2 contract nodes, 8 hash passes,
1.5 GB, 2 threads) -> npy cache + static / diagnostics parquet, DuckDB closed and collected; (2) PyTorch only (DuckDB connect is blocked): 5-fold nested OOF
supervised GNN + label-free masked-attribute encoder in worker processes on memory-mapped arrays, cache deleted afterwards; (3) LightGBM ladder through
`e67.lgbm_fit` (V5 Clean recipe, early stopping on TRAIN_STOP Log-Loss) + logit stack. Fit/selection use TRAIN_FIT/TRAIN_STOP only; VALIDATION is a
confirmatory audit; TEST and the quarantined holdout are never read (SAFE-01). No .pkl is written.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

import run_e03_grand_ensemble as e03  # noqa: E402  (16 pinned inputs, TabM seeds)
import run_e05_ensemble as e05  # noqa: E402  (sha256, metrics)
import run_e06_e07_sequence as e67  # noqa: E402  (verify_locks, load_x, lgbm_fit, permute_within_active, stability_analysis, RamMonitor)
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models import hetero_gnn_e08 as G  # noqa: E402
from credit_risk.models.calibration import compute_log_loss  # noqa: E402
from credit_risk.models.ensemble import MultiFamilyEnsemble, holm_bonferroni_correction  # noqa: E402
from credit_risk.silver.reader import read_silver_table  # noqa: E402

S = e67.S
OUT, SMOKE_OUT, SEQ, P2D = "models/challenger_v5/hetero_gnn", ".tmp/e08_smoke", "models/challenger_v5/sequence/", "models/challenger_v5/depth2/"
SPLITS, SMOKE_ROWS, GB = e67.SPLITS, e67.SMOKE_ROWS, e67.GB
PLAN, PLAN_SHA256 = "docs/plans/plan_e08_hetero_gnn.md", "63566c29ef3df6cec4e5795a31d9e88d7651c9ea37b5ec65b4777ac46fdb5462"
SEQ_LOCK, P2_LOCK = "docs/handoffs/cr_e06_e07_sequence_candidate.json", "docs/handoffs/cr_p2_e09_bureau_depth2_candidate.json"
V5_CONFIG = "models/challenger_v5/training_config_clean_3way.json"
# 1 V5_CONFIG_PIN + 5 SEQ_LOCK + 10 P2_LOCK (plan section 2); the 16 e03.PINNED come from e67.verify_locks
E08_PINS = {
    V5_CONFIG: "81c5d077f5b599d589e3c54ae3a2bf61469b3d1a268b813570834bf26947b89c",
    SEQ + "features_train_fit_e06_e07.parquet": "8af1f8d91f01e14277d8692b822501ea96a3bb226780226214e2340ee8a03b7a",
    SEQ + "features_train_stop_e06_e07.parquet": "9006ba2888e989cce449b1a000ff6b9d38c30df242218748bda37da97b36512f",
    SEQ + "features_validation_e06_e07.parquet": "14a4c1691aa5dca018e3f5fe8c4aace60464256495e894da69c154becd4b4a8e",
    SEQ + "predictions_validation_lgbm_e06.parquet": "27422c4b26b3d090ca3ecee99b989d46c0b75b4e533716ad4b2a29567fee2248",
    SEQ + "predictions_validation_ens_seq_tabm.parquet": "5146767729650eb0a32327126b4a6d438c766997874ce1cdb7c9cb4a2eaa4b96",
    P2D + "features_train_fit_p2_depth2.parquet": "5f864a742732990efa2ba67f3274490af9caa097bda736a98b30ed6bb732a3a5",
    P2D + "features_train_stop_p2_depth2.parquet": "e160c2f880cd7e5240804e66848bdcc3a522dccc960f809e22f9b20f8c700131",
    P2D + "features_validation_p2_depth2.parquet": "b532f1488c7c9fb923402aecd9cdc3a0f7ba0d8114cbce74bd29664b26ded88a",
    P2D + "diagnostics_train_fit_p2_depth2.parquet": "12c2ecac7327e6a300c7388d2ec2a893cbf3bbff46c37a85d87b483447e515fd",
    P2D + "diagnostics_train_stop_p2_depth2.parquet": "5e79e7ef69ffbc4000ed0b0fd576c10b4cf241af060439f33409c040296d08d9",
    P2D + "diagnostics_validation_p2_depth2.parquet": "ba24ce3c6ab6f68a15c361e9d786bee9632fc3947e7d147c25ce1851e44f083a",
    P2D + "predictions_train_stop_lgbm_p2_seq.parquet": "1a21ec4ffc3932c39c9d6207afa1e813267ebdab5ef367b2deb11b5945b0ef27",
    P2D + "predictions_validation_lgbm_p2_seq.parquet": "b676d11b4d2fc5ad4c9c129793d9e6c037cc23f3e113db5af554f2e613005e39",
    P2D + "predictions_train_stop_ens_p2_tabm.parquet": "a4a86d2a91536da1de1e24cfc91f4c85179f3ff862100a2dff92fea67b47890b",
    P2D + "predictions_validation_ens_p2_tabm.parquet": "af02f1addde8e913302ae5e8c33282b1513af6b35bbe5eb8ba194ca2e39a7256",
}
EXPECTED_ROWS = {"train_fit": 828_906, "train_stop": 241_856, "validation": 226_794}
EXPECTED_FEATURES = {"lgbm_p2_graph_static": 174, "lgbm_p2_e08_sup": 178, "lgbm_p2_e08_ssl": 177, "lgbm_p2_e08_full": 185}
CANDIDATES = tuple(EXPECTED_FEATURES)
E06_SEQ_COLS = ["e06_gru_oof_logit", "e06_gru_traj_delta", "e06_gru_seq_std", "seq_capped"]
NH_GATE = {"M*_e08": -0.015, "ens_p2_gnn_tabm": -0.005}  # pre-registered no-history tolerances: M* vs v5_clean, the ensemble vs ens_p2_tabm
CODE_FILES = ["src/credit_risk/models/hetero_gnn_e08.py", "tests/unit/test_hetero_gnn_e08.py", "scripts/experiments/run_e08_hetero_gnn.py", PLAN]
E06_AUDIT = "reports/experiments/e06_e07_sequence_audit.json"
assert E06_SEQ_COLS == S.E06_COLS + ["seq_capped"]


def fail(msg: str) -> None:
    raise SystemExit(f"E08 FAIL-CLOSED: {msg}")


def jdump(obj: Any, path: Path) -> None:
    def conv(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not JSON serialisable: {type(o)}")
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv, sort_keys=False), encoding="utf-8")


class NoDuckDB:
    """Phase 2 must not open DuckDB: `duckdb.connect` raises (and counts) for the duration of the block."""

    def __enter__(self) -> "NoDuckDB":
        self.calls, self._orig = 0, duckdb.connect

        def blocked(*a: Any, **k: Any) -> None:
            self.calls += 1
            raise RuntimeError("DuckDB is forbidden in phase 2")
        duckdb.connect = blocked
        return self

    def __exit__(self, *exc: Any) -> None:
        duckdb.connect = self._orig


def remove_cache(cache: Path) -> bool:
    """Delete every cache file (fail-closed: no file may survive into phase 3), then the empty directory.

    Windows releases memory-map handles a moment after the arrays are collected, so file deletion is retried. Removing the now EMPTY directory can be
    refused intermittently by an external scanner / sync client (WinError 5, observed under the OneDrive-synced Desktop); that is retried here and once more
    at the end of the run, and reported as `cache_dir_removed` instead of failing a run whose data has already been released.
    """
    for _ in range(40):
        gc.collect()
        left = [p for p in cache.rglob("*") if p.is_file()] if cache.exists() else []
        for p in left:
            try:
                p.unlink()
            except OSError:
                pass
        if not (cache.exists() and any(q.is_file() for q in cache.rglob("*"))):
            break
        time.sleep(0.5)
    else:
        fail(f"could not delete the graph cache files in {cache}: {[q.name for q in cache.rglob('*') if q.is_file()]}")
    return retry_rmdir(cache, 2)


def retry_rmdir(cache: Path, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while True:
        try:
            shutil.rmtree(cache)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if time.monotonic() >= end:
                return False
            time.sleep(0.5)


def pool_release() -> None:
    """Hand freed Arrow / Python heap pages back to the OS (the Arrow pool keeps them otherwise) and collect garbage."""
    gc.collect()
    pa.default_memory_pool().release_unused()


class Phase:
    """Peak private memory (USS, main + workers) of one phase, with a per-step breakdown (`mark`) so that the bottleneck is visible."""

    def __init__(self, ram: Any) -> None:
        self.ram, self.steps, self.max, self.started = ram, {}, 0.0, time.monotonic()
        ram.peak = 0

    def _now(self) -> float:
        uss = e67.RamMonitor._mem(e67.psutil.Process()) if e67.psutil else 0
        return max(self.ram.peak, uss) / GB

    def mark(self, label: str) -> None:
        cur = self._now()
        self.steps[label] = round(cur, 3)
        self.max = max(self.max, cur)
        self.ram.peak = 0

    def end(self) -> tuple[float, float]:
        self.max = max(self.max, self._now())
        return self.max, time.monotonic() - self.started


def verify_e08_locks(args: argparse.Namespace) -> dict[str, Any]:
    """AC-E08-02: e67.verify_locks (SAFE-01, DATA_LOCK, matrix sweep, 16 e03.PINNED) + V5_CONFIG_PIN + 5 SEQ_LOCK + 10 P2_LOCK = 32 pinned inputs."""
    prov = e67.verify_locks(args)
    pins = [{"path": p["path"], "sha256": p["sha256"], "group": "e03.PINNED"} for p in prov["pinned_inputs"]]
    inventories = {"SEQ_LOCK": e67.rj(SEQ_LOCK)["file_inventory"], "P2_LOCK": e67.rj(P2_LOCK)["file_inventory"]}
    for rel, expected in E08_PINS.items():
        actual = e05.sha256(REPO_ROOT / rel)
        if actual != expected:
            fail(f"{rel}: SHA-256 {actual} != pinned {expected}")
        group = "V5_CONFIG_PIN" if rel == V5_CONFIG else ("SEQ_LOCK" if rel.startswith(SEQ) else "P2_LOCK")
        if group != "V5_CONFIG_PIN" and inventories[group].get(rel, {}).get("sha256") != expected:
            fail(f"{rel}: pin differs from the {group} candidate manifest")
        pins.append({"path": rel, "sha256": actual, "group": group})
    if len(pins) != 32 or len({p["path"] for p in pins}) != 32:
        fail(f"expected 32 distinct pinned inputs, got {len(pins)}")
    plan_sha = e05.sha256(REPO_ROOT / PLAN)
    if plan_sha != PLAN_SHA256:
        fail(f"{PLAN} SHA-256 {plan_sha} differs from the approved spec {PLAN_SHA256}")
    prov["pinned_all"], prov["plan_sha256"] = pins, plan_sha
    return prov


def extract_applprev(con: Any, case_df: dict[str, pd.DataFrame]) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Same result as `S.extract_pit_applprev_sequences`, but one split at a time (TRAIN_FIT first: it fits the preprocessor) and with DuckDB held to 600 MB
    for this stage, so that the pandas event tables of all splits never coexist with a full DuckDB buffer pool (phase-1 budget: 1.8 GB on ONE connection).
    """
    con.execute("SET memory_limit = '600MB'")
    stores, meta, violations = {}, None, 0
    try:
        for s in SPLITS:  # SPLITS[0] == "train_fit"
            ev = S.query_pit_events(con, "applprev_src", case_df[s])
            violations += int((ev["cdays"] >= ev["t0days"]).sum())
            if meta is None:
                meta = S.fit_sequence_preprocessor(ev)
            t0 = pd.to_datetime(case_df[s]["date_decision"]).to_numpy().astype("datetime64[D]").astype(np.int64).astype(np.int32)
            stores[s] = S.build_ragged(ev, case_df[s]["case_id"].to_numpy(), t0, meta)
            del ev
            gc.collect()
    finally:
        con.execute("SET memory_limit = '1500MB'")
    return stores, meta, violations


# ---------------------------------------------------------------------------------------------------------------------
# phase 1: DuckDB only
# ---------------------------------------------------------------------------------------------------------------------
def phase1(ram: Any, smoke: bool, cid: dict[str, np.ndarray], dates: dict[str, np.ndarray], cache: Path, out_dir: Path) -> dict[str, Any]:
    ph = Phase(ram)
    sizes = {s: len(cid[s]) for s in SPLITS}
    case_df = {s: pd.DataFrame({"case_id": cid[s], "date_decision": dates[s]}) for s in SPLITS}
    scaffold = pd.concat([case_df[s] for s in SPLITS], ignore_index=True)
    if scaffold["case_id"].duplicated().any():
        fail("a case_id appears in more than one scaffold split")
    if not smoke and sizes != EXPECTED_ROWS:
        fail(f"scaffold sizes {sizes} differ from {EXPECTED_ROWS}")
    spill = REPO_ROOT / ".tmp" / f"e08_spill_{os.getpid()}"
    con = G.make_connection(spill)  # the ONE DuckDB connection of the run
    try:
        # --- applprev_1: PIT events (< T0), E06 preprocessor fitted on TRAIN_FIT, capped to the 20 most recent events ---
        read_silver_table("applprev_1", release_id=e67.SILVER_RELEASE, con=con).create_view("applprev_src")
        stores, meta, violations = extract_applprev(con, case_df)
        inv = {s: {"closed_and_unverified": int(((st.x[:, 12] == 1) & (st.x[:, 13] == 1)).sum()), "unverified_with_debt": int(((st.x[:, 13] == 1) & (st.x[:, 8] == 1)).sum()),
                   "active_not_activated": int(((st.x[:, 14] == 1) & (st.x[:, 10] == 0)).sum())} for s, st in stores.items()}
        prev_stats = {s: {"cases": len(st.n_ev), "active": int((st.n_ev >= 1).sum()), "events": int(st.n_ev.sum()), "n_ev_gt_20": int((st.n_ev > G.K_MAX).sum())} for s, st in stores.items()}
        prev = G.build_prev_graph(stores, SPLITS, G.K_MAX)
        S.save_meta(meta, out_dir / "sequence_preprocessor_meta_e08.json")
        for name, arr in (("offsets_prev", prev["offsets"]), ("x_prev", prev["x"]), ("obs_prev", prev["obs"]), ("n_ev_raw", prev["n_ev_raw"])):
            np.save(cache / f"{name}.npy", arr)
        k_prev = np.diff(prev["offsets"])
        del stores, prev
        gc.collect()
        ph.mark("applprev")
        print(f"  applprev: PIT violations {violations}, events/active {prev_stats}", flush=True)

        # --- bureau A contract nodes: D1 FULL OUTER JOIN D2, 8 hash passes ---
        read_silver_table("credit_bureau_a_1", release_id=e67.SILVER_RELEASE, con=con).create_view("cba1_src")
        read_silver_table("credit_bureau_a_2", release_id=e67.SILVER_RELEASE, con=con, value_mode="raw_exact").create_view("cba2_src")
        t_cba = time.monotonic()
        chunk_rows: list[int] = []
        static, audit = G.extract_cba(con, "cba1_src", "cba2_src", scaffold, 8, sink=lambda k, df: chunk_rows.append(G.write_node_chunk(cache, k, df)))
        print(f"  cba extraction (8 hash passes) {time.monotonic() - t_cba:.1f}s, nodes {sum(chunk_rows):,}, audit {audit}", flush=True)
        ph.mark("cba_extraction")
        audit_ind = G.count_e08_pit_violations(con, "cba1_src", "cba2_src", scaffold)
        # 1 pass vs 8 passes on the first VALIDATION cases (bit-exact equivalence of the hash partitioning)
        probe = scaffold.iloc[sizes["train_fit"] + sizes["train_stop"]:][:SMOKE_ROWS]
        probe_nodes: list[pd.DataFrame] = []
        s1, _ = G.extract_cba(con, "cba1_src", "cba2_src", probe, 1, sink=lambda k, df: probe_nodes.append(df))
        ref = static.set_index("case_id").loc[probe["case_id"].to_numpy()]
        x_cols = [f"x{i}" for i in range(G.D_CBA)]
        n1 = pd.concat(probe_nodes).sort_values(["case_id", "rn"]).reset_index(drop=True)
        pid = set(probe["case_id"].to_numpy())
        got = []
        for k in range(8):
            c, r, x = (np.load(cache / f"cba_{k}_{n}.npy") for n in ("case", "rn", "x"))
            m = np.isin(c, list(pid))
            got.append(pd.DataFrame(x[m], columns=x_cols).assign(case_id=c[m], rn=r[m].astype(np.int64)))
        n8 = pd.concat(got).sort_values(["case_id", "rn"]).reset_index(drop=True)
        equivalent = bool(np.array_equal(s1["case_id"].to_numpy(), probe["case_id"].to_numpy())
                          and np.allclose(s1[G.E08_STATIC_COLS].to_numpy(np.float64), ref[G.E08_STATIC_COLS].to_numpy(np.float64), rtol=1e-5, atol=1e-6, equal_nan=True)
                          and len(n1) == len(n8) and np.array_equal(n1["case_id"].to_numpy(), n8["case_id"].to_numpy()) and np.array_equal(n1["rn"].to_numpy(), n8["rn"].to_numpy())
                          and np.allclose(n1[x_cols].to_numpy(np.float64), n8[x_cols].to_numpy(np.float64), rtol=1e-5, atol=1e-6, equal_nan=True))
        uss_now = e67.RamMonitor._mem(e67.psutil.Process()) if e67.psutil else 0  # sample before closing it
        ph.mark("audit_and_probe")
    finally:
        con.close()
        del con
        gc.collect()
        shutil.rmtree(spill, ignore_errors=True)
    pool_release()
    ph.max = max(ph.max, uss_now / GB)  # DuckDB lives in this process: it was sampled before the connection was closed
    peak_gb, seconds = ph.end()
    k_cba = np.minimum(static["total_nodes"].to_numpy(), G.K_MAX)
    n_ev_raw = np.load(cache / "n_ev_raw.npy")
    start, static_split, diag_split = 0, {}, {}
    for s in SPLITS:
        sl = slice(start, start + sizes[s])
        start += sizes[s]
        st = static.iloc[sl].reset_index(drop=True)
        if not np.array_equal(st["case_id"].to_numpy(), cid[s]):
            fail(f"{s}: static output is not 1:1 with the scaffold")
        st[["case_id"] + G.E08_STATIC_COLS].to_parquet(out_dir / f"features_{s}_e08_static.parquet", index=False)
        dg = pd.DataFrame({"case_id": cid[s], "e08_k_prev": k_prev[sl].astype(np.int16), "e08_k_cba": k_cba[sl].astype(np.int16), "e08_n_prev_raw_events": n_ev_raw[sl].astype(np.int32),
                           "e08_n_cba_pit_nodes": st["total_nodes"].to_numpy().astype(np.int32)})
        dg.to_parquet(out_dir / f"diagnostics_{s}_e08_hetero_gnn.parquet", index=False)
        static_split[s], diag_split[s] = st, dg
    shape_ok = all(bool(st[G.STATIC_SHAPE].notna().all().all() and (st.loc[st["total_nodes"] == 0, G.STATIC_SHAPE] == 0.0).all().all()
                        and st.loc[st["total_nodes"] == 0, G.E08_STATIC_COLS[2:]].isna().all().all()
                        and np.array_equal(st["e08_cba_capped"].to_numpy() == 1.0, st["total_nodes"].to_numpy() >= G.K_MAX)) for st in static_split.values())
    return {"audit": audit, "audit_independent": audit_ind, "equivalent_1_vs_8": equivalent, "applprev_violations": violations, "applprev_invariants": inv, "applprev_stats": prev_stats,
            "peak_gb": peak_gb, "step_peaks_gb": ph.steps, "seconds": round(seconds, 1), "shape_nan_contract_ok": shape_ok, "static_summary": {s: {"cases": len(d), "with_cba_nodes": int((d["total_nodes"] > 0).sum()),
            "capped": int((d["e08_cba_capped"] == 1).sum()), "nodes_total": int(d["total_nodes"].sum())} for s, d in static_split.items()}, "preprocessor_meta": meta}


# ---------------------------------------------------------------------------------------------------------------------
# phase 2: PyTorch only
# ---------------------------------------------------------------------------------------------------------------------
def read_case_cols(path: Path, smoke: bool) -> pd.DataFrame:
    cols = ["case_id"] + G.CASE_COLS
    if smoke:
        return next(pq.ParquetFile(path).iter_batches(batch_size=SMOKE_ROWS, columns=cols)).to_pandas().iloc[:SMOKE_ROWS]
    return pq.read_table(path, columns=cols).to_pandas()


def phase2(ram: Any, args: argparse.Namespace, smoke: bool, cid: dict[str, np.ndarray], y: dict[str, np.ndarray], cache: Path, out_dir: Path) -> dict[str, Any]:
    ph = Phase(ram)
    sizes = {s: len(cid[s]) for s in SPLITS}
    n_fit, n_all = sizes["train_fit"], sum(sizes.values())
    case_id = np.concatenate([cid[s] for s in SPLITS])
    cfg = G.GnnConfig(epochs=1, ssl_epochs=1, n_folds=2, batch_size=512) if smoke else G.GnnConfig(epochs=args.sup_epochs, ssl_epochs=args.ssl_epochs, verbose=True)
    with NoDuckDB() as guard:
        # --- graph arrays: merge the hash-pass chunks (scaler fitted on TRAIN_FIT nodes), case matrix (scaler fitted on TRAIN_FIT) ---
        asm = G.assemble_cba_graph(cache, 8, case_id, n_fit, cache)
        for k in range(8):
            for n in ("case", "rn", "x"):
                (cache / f"cba_{k}_{n}.npy").unlink()
        offsets_prev, n_ev_raw = np.load(cache / "offsets_prev.npy"), np.load(cache / "n_ev_raw.npy")
        k_prev, k_cba = np.diff(offsets_prev), asm["k_cba"]
        raw = {}
        for s in SPLITS:
            frame = read_case_cols(args.matrix_dir / f"X_{s}_v2.parquet", smoke)
            if not np.array_equal(frame["case_id"].to_numpy(), cid[s]):
                fail(f"{s}: X and the scaffold case_id differ")
            raw[s] = G.case_transform(frame)
        case_scaler = G.fit_case_scaler(raw["train_fit"])
        case_x = np.concatenate([G.build_case_matrix(raw[s], case_scaler, k_prev[a:b], k_cba[a:b]) for s, (a, b) in zip(SPLITS, _bounds(sizes))])
        np.save(cache / "case_id.npy", case_id)
        np.save(cache / "case_x.npy", case_x)
        del raw, case_x, frame
        gc.collect()
        graph = G.load_graph(cache)
        # --- N1: folds reproduce the E06 folds on the active cases (checked against the pinned E06 table and the E06 audit) ---
        y_fit = y["train_fit"]
        folds = G.build_e08_fold_splits(y_fit, n_ev_raw[:n_fit], cfg.n_folds, cfg.seed, cfg.inner_val_frac)
        e06 = pd.read_parquet(REPO_ROOT / SEQ / "features_train_fit_e06_e07.parquet", columns=["case_id", "e06_gru_oof_logit"]).iloc[:n_fit if smoke else None]
        active = n_ev_raw[:n_fit] >= 1
        fold_checks = {"e06_case_id_match": bool(np.array_equal(e06["case_id"].to_numpy(), cid["train_fit"])), "active_equals_e06_notna": bool(np.array_equal(e06["e06_gru_oof_logit"].notna().to_numpy(), active)),
                       "n_active": int(active.sum()), "n_inactive": int((~active).sum()), "heldout_partition_exact": bool(np.array_equal(np.sort(np.concatenate([f["heldout"] for f in folds])), np.arange(n_fit)))}
        if not smoke:
            ref = e67.rj(E06_AUDIT)["e06"]["folds"]
            fold_checks["e06_audit_counts_match"] = bool(all((int(active[f["inner_train"]].sum()), int(active[f["inner_val"]].sum()), int(active[f["heldout"]].sum())) ==
                                                           (r["n_inner_train"], r["n_inner_val"], r["n_heldout"]) for f, r in zip(folds, ref)))
            fold_checks["plan_counts_638455_190451"] = bool((fold_checks["n_active"], fold_checks["n_inactive"]) == (638_455, 190_451))
        del e06
        # --- training: 1 label-free SSL job + the OOF folds, 2 worker processes on memory-mapped arrays ---
        threads = 2 if smoke else args.threads
        other_idx = np.arange(n_fit, n_all)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            f_ssl = pool.submit(G.ssl_job, str(cache), np.arange(n_fit), np.arange(n_all), cfg, threads)
            f_sup = [pool.submit(G.sup_fold_job, str(cache), y_fit, f["inner_train"], f["inner_val"], f["heldout"], other_idx, cfg, cfg.seed + k, threads) for k, f in enumerate(folds)]
            sup, ssl = [f.result() for f in f_sup], f_ssl.result()
        print(f"  GNN folds done: best epochs {[r['info']['best_epoch'] for r in sup]}, inner-val AUC {[round(r['info']['best_inner_val_auc'], 4) for r in sup]}", flush=True)
        agg = G.aggregate_sup_outputs(folds, sup, n_fit, n_all)
        capped = np.concatenate([pd.read_parquet(out_dir / f"features_{s}_e08_static.parquet", columns=["e08_cba_capped"])["e08_cba_capped"].to_numpy() for s in SPLITS])
        sup_df, ssl_df = G.sup_frame(case_id, k_prev, k_cba, agg, capped), G.ssl_frame(case_id, k_prev, k_cba, ssl["out"], capped)
        gnn_df = pd.concat([sup_df, ssl_df.drop(columns=["case_id", "e08_cba_capped"])], axis=1)[["case_id"] + G.E08_GNN_COLS]
        for s, (a, b) in zip(SPLITS, _bounds(sizes)):
            gnn_df.iloc[a:b].reset_index(drop=True).to_parquet(out_dir / f"features_{s}_e08_hetero_gnn.parquet", index=False)
        for k, r in enumerate(sup):
            torch.save(r["state"], out_dir / f"e08_sup_fold{k}.pt")
        torch.save(ssl["state"], out_dir / "e08_ssl_encoder.pt")
        # --- property graph of one VALIDATION case with >= 3 neighbours of both types (fold-0 model) ---
        v0 = n_fit + sizes["train_stop"]
        both = np.flatnonzero((k_prev[v0:] >= 3) & (k_cba[v0:] >= 3))
        pick = int(case_id[v0 + (both[0] if len(both) else int(np.argmax(k_prev[v0:] + k_cba[v0:])))])
        model0 = G.HeteroEgoGNN()
        model0.load_state_dict(sup[0]["state"])
        pg = G.export_case_property_graph(graph, model0, pick)
        jdump(pg, out_dir / "sample_case_property_graph.json")
        att_sums = {t: sum(r["properties"]["gat_attention_weight"] for r in pg["relationships"] if r["type"] == t) for t in {r["type"] for r in pg["relationships"]}}
        # --- AC-E08-03 contract on the exported tables ---
        kp, kc = k_prev, k_cba
        masks = {"e08_gnn_prev_logit": kp == 0, "e08_gnn_cba_logit": kc == 0, "e08_gnn_cross_logit_diff": (kp == 0) | (kc == 0), "e08_gnn_cross_cos_sim": (kp == 0) | (kc == 0),
                 "e08_gnn_cba_att_max": kc < 2, "e08_gnn_prev_att_max": kp < 2, "e08_ssl_cba_recon_mse": kc == 0, "e08_ssl_prev_recon_mse": kp == 0}
        ssl_mse = ("e08_ssl_cba_recon_mse", "e08_ssl_prev_recon_mse")  # may also be NaN where no attribute happened to be masked
        nan_ok = all(bool(gnn_df.loc[m, c].isna().all() and (c in ssl_mse or gnn_df.loc[~m, c].notna().all())) for c, m in masks.items())
        finite_ok = bool(gnn_df[["e08_gnn_oof_logit"] + [f"e08_gnn_emb_{i}" for i in range(4)] + [f"e08_ssl_emb_{i}" for i in range(8)] + ["e08_cba_capped"]].notna().all().all())
        vals = gnn_df[G.E08_GNN_COLS].to_numpy(np.float64)
        inf_free = bool((np.isfinite(vals) | np.isnan(vals)).all())
        grid = {"n_cols": len(G.E08_GNN_COLS), "oof_logit_finite_all_rows": finite_ok, "nan_contract_ok": bool(nan_ok), "no_inf": inf_free}
        info = {"folds": [{k: v for k, v in r["info"].items() if k != "history"} | {"fold": i, "n_inner_train": len(f["inner_train"]), "n_inner_val": len(f["inner_val"]), "n_heldout": len(f["heldout"])}
                          for i, (r, f) in enumerate(zip(sup, folds))], "histories": [r["info"]["history"] for r in sup], "ssl_history": ssl["history"]}
        del graph, sup, ssl, agg, sup_df, ssl_df, model0
        gc.collect()
    pool_release()
    cache_dir_removed = remove_cache(cache)  # every cache file goes before LightGBM loads its matrices
    gc.collect()
    peak_gb, seconds = ph.end()
    return {"peak_gb": peak_gb, "step_peaks_gb": ph.steps, "seconds": round(seconds, 1), "duckdb_connect_calls": guard.calls, "fold_checks": fold_checks, "contract": grid, "info": info, "property_graph": {
        "case_id": pick, "nodes": len(pg["nodes"]), "relationships": len(pg["relationships"]), "attention_sums": att_sums}, "cba_scaler": asm["scaler"], "case_scaler": case_scaler,
        "cba_nodes": asm["n_nodes"], "cache_dir_removed_in_phase2": cache_dir_removed, "k_prev": k_prev, "k_cba": k_cba, "config": cfg.__dict__}


def _bounds(sizes: dict[str, int]) -> list[tuple[int, int]]:
    out, a = [], 0
    for s in SPLITS:
        out.append((a, a + sizes[s]))
        a += sizes[s]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# phase 3: LightGBM ladder, ensemble, statistics
# ---------------------------------------------------------------------------------------------------------------------
def subgroup_report(y: np.ndarray, scores: dict[str, np.ndarray], groups: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g, m in groups.items():
        yy = y[m]
        info: dict[str, Any] = {"n": int(m.sum()), "n_pos": int(yy.sum()), "evaluable": bool(0 < yy.sum() < len(yy)), "models": {}}
        if info["evaluable"]:
            info["models"] = {k: {"roc_auc": float(roc_auc_score(yy, s[m])), "pr_auc": float(average_precision_score(yy, s[m]))} for k, s in scores.items()}
        out[g] = info
    return out


def guardrail(sub: dict[str, Any], m_star: str) -> dict[str, Any]:
    """dAUC(M*_e08 - v5_clean) >= -0.015 and dAUC(ens_p2_gnn_tabm - ens_p2_tabm) >= -0.005 on every no-history / no-neighbour group (fail-closed)."""
    res: dict[str, Any] = {}
    for gname, g in sub.items():
        for label, a, b in (("M*_e08", m_star, "v5_clean"), ("ens_p2_gnn_tabm", "ens_p2_gnn_tabm", "ens_p2_tabm")):
            if not g["evaluable"]:
                res[f"{gname}/{label}"] = {"delta_auc": None, "threshold": NH_GATE[label], "passed": False, "note": "NOT_EVALUABLE"}
                continue
            d = g["models"][a]["roc_auc"] - g["models"][b]["roc_auc"]
            res[f"{gname}/{label}"] = {"model": a, "reference": b, "delta_auc": float(d), "threshold": NH_GATE[label], "passed": bool(d >= NH_GATE[label])}
    return res


def h3b(weekly: dict[str, Any], name: str, ref: str) -> dict[str, Any]:
    ci = weekly["bootstrap"].get(name, {}).get(ref)
    stab = weekly["block"]["models"].get(name, {}).get("stability") if weekly.get("block") else None
    if not ci or stab is None:
        return {"model": name, "reference": ref, "status": "NOT_EVALUATED (no bootstrap)"}
    return {"model": name, "reference": ref, "ci_95_low": ci["ci_95_low"], "ci_95_high": ci["ci_95_high"], "composite_stability": stab, "protocol_win (ci_95_low > 0)": bool(ci["ci_95_low"] > 0)}


def phase3(ram: Any, args: argparse.Namespace, smoke: bool, cid: dict[str, np.ndarray], dates: dict[str, np.ndarray], y: dict[str, np.ndarray], vocab: dict[str, list[str]],
           out_dir: Path, k_prev: np.ndarray, k_cba: np.ndarray) -> dict[str, Any]:
    ph = Phase(ram)
    sizes = {s: len(cid[s]) for s in SPLITS}
    n_jobs = 2 if smoke else args.lgbm_jobs
    x = {s: e67.load_x(s, args, vocab, cid[s]) for s in SPLITS}
    ph.mark("load_x")
    for s in SPLITS:  # the static and the GNN tables must carry the very same e08_cba_capped
        cap = [pd.read_parquet(out_dir / f"features_{s}_{n}.parquet", columns=["case_id", "e08_cba_capped"]) for n in ("e08_static", "e08_hetero_gnn")]
        if not (np.array_equal(cap[0]["case_id"].to_numpy(), cid[s]) and np.array_equal(cap[0].to_numpy(), cap[1].to_numpy())):
            fail(f"{s}: E08 static / GNN tables are not 1:1 with the scaffold or differ on e08_cba_capped")
    n_act = {s: (k_prev[a:b] + k_cba[a:b]) for s, (a, b) in zip(SPLITS, _bounds(sizes))}
    no_static_cols = [c for c in G.E08_SUP_COLS if c != "e08_cba_capped"]  # e08_cba_capped is already in the static 8
    parts_of = {"lgbm_p2_graph_static": [("e08_static", G.E08_STATIC_COLS)], "lgbm_p2_e08_sup": [("e08_hetero_gnn", G.E08_SUP_COLS)],
                "lgbm_p2_e08_ssl": [("e08_hetero_gnn", G.E08_SSL_COLS)], "lgbm_p2_e08_full": [("e08_static", G.E08_STATIC_COLS), ("e08_hetero_gnn", no_static_cols)]}

    def build_extra(name: str) -> dict[str, pd.DataFrame]:
        """28 P2 + 4 E06 + the E08 columns of one variant, read from parquet on demand (no table is kept alive between fits: phase-3 RAM budget)."""
        out: dict[str, pd.DataFrame] = {}
        for s in SPLITS:
            n = sizes[s]
            tables = [(f"P2 {s}", pd.read_parquet(REPO_ROOT / P2D / f"features_{s}_p2_depth2.parquet")),
                      (f"E06 {s}", pd.read_parquet(REPO_ROOT / SEQ / f"features_{s}_e06_e07.parquet", columns=["case_id"] + E06_SEQ_COLS))]
            tables += [(f"{kind} {s}", pd.read_parquet(out_dir / f"features_{s}_{kind}.parquet", columns=["case_id"] + cols)) for kind, cols in parts_of[name]]
            frames = []
            for label, df in tables:
                df = df.iloc[:n].reset_index(drop=True) if smoke else df
                if not np.array_equal(df["case_id"].to_numpy(), cid[s]):
                    fail(f"{label}: features are not 1:1 with the scaffold")
                frames.append(df if not frames else df.drop(columns="case_id"))
            out[s] = pd.concat(frames, axis=1)  # case_id + 28 + 4 + E08 columns appended to the 134 -> 166 + E08
        return out

    models, feature_sets = {}, {}

    def fit_variant(name: str, extra: dict[str, pd.DataFrame]) -> list[str]:
        """Append the variant's columns to the 134-column frames split by split (freeing `extra` as it goes), then call `e67.lgbm_fit` unchanged with an
        empty extra: the fitted frame (column order, values) is exactly what `lgbm_fit` builds itself, without ever holding `extra` and its copy together."""
        cols = [c for c in extra["train_fit"].columns if c != "case_id"]
        if any(c.startswith(("diag_", "e08_k_", "e08_n_")) for c in cols):
            fail(f"{name}: a diagnostic column reached the predictors")
        empty = {}
        for sp in SPLITS:
            frame = extra.pop(sp)
            for c in cols:
                x[sp][c] = frame[c].to_numpy(dtype=np.float32)
            empty[sp] = frame[["case_id"]]
            del frame
        gc.collect()
        try:
            models[name] = e67.lgbm_fit(name, x, empty, y, n_jobs, smoke, out_dir)
        finally:
            for sp in SPLITS:
                x[sp].drop(columns=cols, inplace=True)
            gc.collect()
        return cols

    for name in parts_of:
        extra = build_extra(name)
        feature_sets[name] = fit_variant(name, extra)
        del extra
        ph.mark(name)
        print(f"  {name}: {models[name]['n_features']} features, {models[name]['best_iteration']} trees, {models[name]['seconds']}s", flush=True)
    if any(models[m]["n_features"] != EXPECTED_FEATURES[m] for m in CANDIDATES):
        fail(f"feature counts {[models[m]['n_features'] for m in CANDIDATES]} differ from {list(EXPECTED_FEATURES.values())}")

    # --- M*_e08: lowest TRAIN_STOP Log-Loss (unrounded; tie within 1e-12 -> highest TRAIN_STOP ROC-AUC); VALIDATION never used ---
    ll = {m: compute_log_loss(y["train_stop"], models[m]["scores"]["train_stop"]) for m in CANDIDATES}
    auc_ts = {m: float(roc_auc_score(y["train_stop"], models[m]["scores"]["train_stop"])) for m in CANDIDATES}
    ll_min = min(ll.values())
    m_star = max([m for m in CANDIDATES if ll[m] - ll_min <= 1e-12], key=lambda m: auc_ts[m])
    # --- permutation control: same columns as M*_e08, E08 block permuted jointly among cases that have graph neighbours (seed 42 + split index) ---
    extra = build_extra(m_star)
    e08_cols = [c for c in extra["train_fit"].columns if c.startswith("e08_")]
    perm_nan_ok = True
    for i, sp in enumerate(SPLITS):  # permute only the E08 block, in place (no second 83-column frame)
        part = extra[sp][e08_cols]
        permuted = e67.permute_within_active(part, e08_cols, n_act[sp], 42 + i)
        out_of_group = n_act[sp] == 0  # rows without any graph neighbour keep their values; every column keeps its NaN count
        perm_nan_ok &= bool(np.array_equal(permuted.loc[out_of_group].to_numpy(), part.loc[out_of_group].to_numpy(), equal_nan=True) and (permuted.isna().sum() == part.isna().sum()).all())
        extra[sp][e08_cols] = permuted[e08_cols].to_numpy()
        del part, permuted
    fit_variant("lgbm_p2_e08_permuted", extra)
    del extra, x
    gc.collect()
    ph.mark("lgbm_p2_e08_permuted")
    pool_release()
    # --- reference vectors (locked) ---
    n_stop, n_val = sizes["train_stop"], sizes["validation"]
    v5 = {sp: pd.read_parquet(REPO_ROOT / e67.V5 / f"predictions_{sp}_clean_3way.parquet") for sp in ("train_stop", "validation")}
    p2p = {(m, sp): pd.read_parquet(REPO_ROOT / P2D / f"predictions_{sp}_{m}.parquet") for m in ("lgbm_p2_seq", "ens_p2_tabm") for sp in ("train_stop", "validation")}
    for sp in ("train_stop", "validation"):
        if not np.array_equal(v5[sp]["case_id"].to_numpy()[:sizes[sp]], cid[sp]):
            fail(f"v5_clean/{sp}: case_id not 1:1")
        for m in ("lgbm_p2_seq", "ens_p2_tabm"):
            df = p2p[(m, sp)]
            if not (np.array_equal(df["case_id"].to_numpy()[:sizes[sp]], cid[sp]) and np.array_equal(df["y_true"].to_numpy()[:sizes[sp]].astype(np.int32), y[sp])):
                fail(f"{m}/{sp}: locked vector is not 1:1 with the scaffold")
    seeds = [int(s) for s in e67.rj(e03.TABM + "selected_variant.json")["runs"]]
    tabm = {sp: np.column_stack([pd.read_parquet(REPO_ROOT / e03.TABM / f"predictions_{sp}_tabm_mini_ple_seed{s}.parquet")["y_score"].to_numpy()[:sizes[sp]] for s in seeds]).mean(axis=1)
            for sp in ("train_stop", "validation")}
    sc = {"train_stop": {"v5_clean": v5["train_stop"]["y_score"].to_numpy()[:n_stop]}, "validation": {"v5_clean": v5["validation"]["y_score"].to_numpy()[:n_val]}}
    for sp in ("train_stop", "validation"):
        for m in ("lgbm_p2_seq", "ens_p2_tabm"):
            sc[sp][m] = p2p[(m, sp)]["y_score"].to_numpy()[:sizes[sp]]
        for m in CANDIDATES:
            sc[sp][m] = models[m]["scores"][sp]
    feature_sets["lgbm_p2_e08_permuted"] = feature_sets[m_star]
    for sp in ("train_stop", "validation"):
        sc[sp]["lgbm_p2_e08_permuted"] = models["lgbm_p2_e08_permuted"]["scores"][sp]
    n_perm_ok = models["lgbm_p2_e08_permuted"]["n_features"] == models[m_star]["n_features"] and models[m_star]["n_features"] in (174, 177, 178, 185)
    print(f"  M*_e08 = {m_star}; permuted control {models['lgbm_p2_e08_permuted']['n_features']} features", flush=True)

    # --- 3-family logit stack, weights fitted on TRAIN_STOP only ---
    gnn_prob = {sp: expit(pd.read_parquet(out_dir / f"features_{sp}_e08_hetero_gnn.parquet", columns=["e08_gnn_oof_logit"])["e08_gnn_oof_logit"].to_numpy(np.float64)[:sizes[sp]]) for sp in ("train_stop", "validation")}
    ens = MultiFamilyEnsemble("logit_stack").fit({"gbdt": sc["train_stop"][m_star], "tabm": tabm["train_stop"], "gnn": gnn_prob["train_stop"]}, y["train_stop"])
    for sp in ("train_stop", "validation"):
        sc[sp]["ens_p2_gnn_tabm"] = ens.predict_proba({"gbdt": sc[sp][m_star], "tabm": tabm[sp], "gnn": gnn_prob[sp]})
    all_models = ("v5_clean", "lgbm_p2_seq", "ens_p2_tabm") + CANDIDATES + ("lgbm_p2_e08_permuted", "ens_p2_gnn_tabm")
    metrics = {m: {sp: e05.metrics(y[sp], sc[sp][m]) for sp in ("train_stop", "validation")} for m in all_models}
    metrics["tabm_3seed_avg"] = {sp: e05.metrics(y[sp], tabm[sp]) for sp in ("train_stop", "validation")}
    metrics["e08_gnn_oof_logit"] = {sp: e05.metrics(y[sp], gnn_prob[sp]) for sp in ("train_stop", "validation")}
    v5_parity = abs(metrics["v5_clean"]["validation"]["roc_auc"] - e67.V5_VAL_AUC) < 5e-7
    p2_parity = abs(metrics["lgbm_p2_seq"]["validation"]["roc_auc"] - 0.813698) < 5e-7 and abs(metrics["ens_p2_tabm"]["validation"]["roc_auc"] - 0.814891) < 5e-7
    if not smoke and not (v5_parity and p2_parity):
        fail("locked reference vectors do not reproduce v5_clean 0.775809 / lgbm_p2_seq 0.813698 / ens_p2_tabm 0.814891")
    print(f"[4/7] ladder + stack trained; betas {ens.params['betas']}", flush=True)

    # --- 6 paired DeLong tests, one Holm family (m = 6) ---
    yv, sv, dl = y["validation"], sc["validation"], benchmark.delong_paired_test
    pairs = {"pair1_Hstatic_graph_static_vs_lgbm_p2_seq": ("lgbm_p2_graph_static", "lgbm_p2_seq"), "pair2_H1total_e08_sup_vs_lgbm_p2_seq": ("lgbm_p2_e08_sup", "lgbm_p2_seq"),
             "pair3_H1deconfound_e08_full_vs_graph_static": ("lgbm_p2_e08_full", "lgbm_p2_graph_static"), "pair4_H2_sup_vs_ssl_two_sided": ("lgbm_p2_e08_sup", "lgbm_p2_e08_ssl"),
             "pair5_Hnoise_mstar_vs_permuted": (m_star, "lgbm_p2_e08_permuted"), "pair6_H3a_ens_gnn_vs_ens_p2_tabm": ("ens_p2_gnn_tabm", "ens_p2_tabm")}
    delong = {k: dl(yv, sv[a], sv[b]) | {"model": a, "reference": b} for k, (a, b) in pairs.items()}
    holm = holm_bonferroni_correction({k: v["p_value"] for k, v in delong.items()})

    def sup_(k: str) -> str:
        return "SUPPORTED" if delong[k]["auc_diff"] > 0 and holm[k]["p_adj"] < 0.05 else "NOT SUPPORTED"
    p4 = "tương đương thống kê (p_adj >= 0.05)" if holm["pair4_H2_sup_vs_ssl_two_sided"]["p_adj"] >= 0.05 else ("lgbm_p2_e08_sup vượt trội (đúng kỳ vọng)" if delong["pair4_H2_sup_vs_ssl_two_sided"]["auc_diff"] > 0 else "lgbm_p2_e08_ssl vượt trội (trái kỳ vọng)")
    decisions = {"H_static_d1_d2_join (pair1)": sup_("pair1_Hstatic_graph_static_vs_lgbm_p2_seq"), "H1_total_hetero_gnn_sup (pair2)": sup_("pair2_H1total_e08_sup_vs_lgbm_p2_seq"),
                 "H1_deconfound_message_passing_over_static (pair3)": sup_("pair3_H1deconfound_e08_full_vs_graph_static"), "H2_sup_vs_ssl (pair4, two-sided)": p4,
                 f"H_noise_{m_star}_vs_permuted (pair5)": sup_("pair5_Hnoise_mstar_vs_permuted"), "H3a_record_vs_ens_p2_tabm_0.814891 (pair6)": sup_("pair6_H3a_ens_gnn_vs_ens_p2_tabm")}
    print(f"[5/7] DeLong p_adj: {[(k.split('_')[0], round(v['p_adj'], 4)) for k, v in holm.items()]}", flush=True)

    # --- 13-week stability (H3b) + no-history / no-neighbour guardrails ---
    wk_scores = {m: sv[m] for m in ("v5_clean", "lgbm_p2_seq", "ens_p2_tabm") + CANDIDATES + ("ens_p2_gnn_tabm",)}
    wk_refs = {m_star: ["v5_clean", "lgbm_p2_seq"], "ens_p2_gnn_tabm": ["ens_p2_tabm", "v5_clean"], "lgbm_p2_seq": ["v5_clean"], "ens_p2_tabm": ["v5_clean"]}
    ph.mark("ensemble_delong")
    pool_release()
    weekly = e67.stability_analysis(yv, dates["validation"], wk_scores, wk_refs, args.bootstrap_iters)
    ph.mark("weekly_bootstrap")
    stability = {"H3b_primary_ens_p2_gnn_tabm_vs_ens_p2_tabm": h3b(weekly, "ens_p2_gnn_tabm", "ens_p2_tabm"), "H3b_ens_p2_gnn_tabm_vs_v5_clean": h3b(weekly, "ens_p2_gnn_tabm", "v5_clean"),
                 "secondary_m_star_vs_lgbm_p2_seq": h3b(weekly, m_star, "lgbm_p2_seq")}
    v0 = sizes["train_fit"] + sizes["train_stop"]
    d_val, kp_v, kc_v = pd.read_parquet(REPO_ROOT / P2D / "diagnostics_validation_p2_depth2.parquet").iloc[:sizes["validation"]], k_prev[v0:], k_cba[v0:]
    no_hist = ((d_val["diag_cba2_coverage_state"] < 2) & (d_val["diag_cbb2_coverage_state"] < 2)).to_numpy()
    groups = {"NO_HISTORY_TOTAL": no_hist, "NO_GRAPH_NEIGHBORS": (kp_v == 0) & (kc_v == 0)}
    sub = subgroup_report(yv, {k: sv[k] for k in all_models}, groups)
    gate = guardrail(sub, m_star)
    for k, g in gate.items():
        decisions[f"no_history_guardrail {k}"] = "SATISFIED" if g["passed"] else "NOT SATISFIED"
    print(f"[6/7] stability {weekly['n_weeks']} weeks, bootstrap {args.bootstrap_iters}; NO_HISTORY n={sub['NO_HISTORY_TOTAL']['n']}, NO_GRAPH n={sub['NO_GRAPH_NEIGHBORS']['n']}", flush=True)
    peak_gb, seconds = ph.end()
    pred_files: dict[str, str] = {}
    for m in CANDIDATES + ("lgbm_p2_e08_permuted", "ens_p2_gnn_tabm"):
        for sp in ("train_stop", "validation"):
            fn = f"predictions_{sp}_{m}.parquet"
            pd.DataFrame({"case_id": cid[sp], "date_decision": dates[sp], "y_true": y[sp], "y_score": sc[sp][m]}).to_parquet(out_dir / fn, index=False)
            pred_files[fn] = e05.sha256(out_dir / fn)
    return {"models": {m: {k: v for k, v in models[m].items() if k != "scores"} for m in models}, "feature_sets": feature_sets, "metrics": metrics, "m_star": m_star, "m_star_rule": {"train_stop_log_loss": ll, "train_stop_roc_auc": auc_ts},
            "ens": ens.to_dict(), "delong": delong, "holm": holm, "decisions": decisions, "weekly": weekly, "stability": stability, "subgroups": sub, "gate": gate, "pred_files": pred_files,
            "peak_gb": peak_gb, "step_peaks_gb": ph.steps, "seconds": round(seconds, 1), "v5_parity": v5_parity, "p2_parity": p2_parity, "perm_nan_ok": perm_nan_ok, "n_perm_ok": bool(n_perm_ok),
            "n_no_history": int(no_hist.sum())}


# ---------------------------------------------------------------------------------------------------------------------
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--matrix-dir", type=Path, default=REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1")
    p.add_argument("--bootstrap-iters", type=int, default=None, help="default 1000 (0 with --smoke-test)")
    p.add_argument("--sup-epochs", type=int, default=8)
    p.add_argument("--ssl-epochs", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=6, help="torch threads per phase-2 worker")
    p.add_argument("--lgbm-jobs", type=int, default=8)
    args = p.parse_args()
    if args.bootstrap_iters is None:
        args.bootstrap_iters = 0 if args.smoke_test else 1000
    t0 = time.monotonic()
    out_dir = REPO_ROOT / (SMOKE_OUT if args.smoke_test else OUT)
    report_dir = out_dir if args.smoke_test else REPO_ROOT / "reports" / "experiments"
    for d in (out_dir, report_dir, REPO_ROOT / ".tmp"):
        d.mkdir(parents=True, exist_ok=True)
    with e67.RamMonitor() as ram:
        return run(args, args.smoke_test, t0, out_dir, report_dir, ram)


def run(args: argparse.Namespace, smoke: bool, t0: float, out_dir: Path, report_dir: Path, ram: Any) -> int:
    prov = verify_e08_locks(args)
    pre_peak = ram.peak / GB
    mdir = args.matrix_dir
    ys = {s: e67.read_split(mdir / f"y_{s}_v2.parquet", smoke) for s in SPLITS}  # the 3 locked scaffolds: the only case_id source
    y = {s: d["target"].to_numpy().astype(np.int32) for s, d in ys.items()}
    cid = {s: d["case_id"].to_numpy() for s, d in ys.items()}
    dates = {s: d["date_decision"].astype(str).to_numpy() for s, d in ys.items()}
    vocab = json.loads((mdir / prov["vocabulary_file"]).read_text(encoding="utf-8"))
    print(f"[1/7] locks verified (SAFE-01, {len(prov['pinned_all'])}/32 pins, spec SHA ok, mode={'smoke' if smoke else 'full'}, rows {[len(v) for v in y.values()]})", flush=True)
    for stale in (REPO_ROOT / ".tmp").glob("e08_graph_cache_*"):  # empty directories that the OneDrive-synced `.tmp` refused to delete in an earlier run
        if stale.is_dir() and not any(q.is_file() for q in stale.rglob("*")):
            shutil.rmtree(stale, ignore_errors=True)
    cache = REPO_ROOT / ".tmp" / f"e08_graph_cache_{os.getpid()}"
    cache.mkdir(parents=True)
    p1 = phase1(ram, smoke, cid, dates, cache, out_dir)
    print(f"[2/7] phase 1 (DuckDB) {p1['seconds']}s, peak {p1['peak_gb']:.2f} GB, PIT audit {p1['audit']}, 1-vs-8 equivalent {p1['equivalent_1_vs_8']}", flush=True)
    p2 = phase2(ram, args, smoke, cid, y, cache, out_dir)
    print(f"[3/7] phase 2 (GNN) {p2['seconds']}s, peak {p2['peak_gb']:.2f} GB, fold checks {p2['fold_checks']}, contract {p2['contract']}", flush=True)
    p3 = phase3(ram, args, smoke, cid, dates, y, vocab, out_dir, p2["k_prev"], p2["k_cba"])
    runtime = time.monotonic() - t0
    peaks = {"phase0_locks": pre_peak, "phase1_duckdb": p1["peak_gb"], "phase2_gnn": p2["peak_gb"], "phase3_lightgbm": p3["peak_gb"]}
    overall = max(peaks.values())
    totals = {s: len(y[s]) for s in SPLITS}
    a, ai = p1["audit"], p1["audit_independent"]
    n_bad = (p1["applprev_violations"] + a["closed_nodes_with_post_t0_repayment"] + a["nodes_with_start_ge_t0"] + a["nodes_d2_not_before_t0"] + ai["d2_act_violations"] + ai["d2_cls_violations"]
             + sum(sum(v.values()) for v in p1["applprev_invariants"].values()))
    fc, ct, w = p2["fold_checks"], p2["contract"], p3["weekly"]
    cache_files_left = cache.exists() and any(q.is_file() for q in cache.rglob("*"))
    cache_dir_removed = retry_rmdir(cache, 2)  # last attempt at the (empty) directory, after every handle of the run has been released
    ac: dict[str, bool | None] = {
        "AC-E08-01 slot-level PIT < T0 (0 violations applprev / D1 / D2, closed nodes with dateofrealrepmt >= t0 == 0)": bool(n_bad == 0 and a["closed_nodes_with_post_t0_repayment"] == 0 and a["nodes_total"] > 0),
        "AC-E08-02 1:1 with the 3 scaffolds, test_rows = 0, 32/32 SHA-256 pins": bool(prov["test_rows"] == 0 and len(prov["pinned_all"]) == 32 and (smoke or (totals == EXPECTED_ROWS and sum(totals.values()) == 1_297_556))),
        "AC-E08-03 slot separation, finite backward, MNAR NaN contract, valid property-graph JSON (attention sums = 1)": bool(p1["shape_nan_contract_ok"] and ct["oof_logit_finite_all_rows"] and ct["nan_contract_ok"] and ct["no_inf"]
                                                                                                          and all(abs(v - 1.0) < 1e-5 for v in p2["property_graph"]["attention_sums"].values()) and p2["property_graph"]["nodes"] > 1),
        "AC-E08-04 build_e08_fold_splits == E06 folds on active_e06, e67.lgbm_fit (V5 recipe), permuted n_features == n_features(M*_e08)": bool(fc["e06_case_id_match"] and fc["active_equals_e06_notna"] and fc["heldout_partition_exact"]
                                                                                                                       and fc.get("e06_audit_counts_match", True) and fc.get("plan_counts_638455_190451", True) and p3["n_perm_ok"] and p3["perm_nan_ok"]),
        "AC-E08-05 M*_e08 by TRAIN_STOP Log-Loss, 6 DeLong pairs in 1 Holm family, 13 weeks + 1,000 bootstrap, no-history guardrails reported" + (" (smoke: weeks/bootstrap skipped)" if smoke else ""):
            bool((smoke or (p3["v5_parity"] and p3["p2_parity"])) and len(p3["holm"]) == 6 and (smoke or (w["n_weeks"] == 13 and args.bootstrap_iters == 1000)) and "NO_HISTORY_TOTAL" in p3["subgroups"]),
        "AC-E08-06 phase RAM (DuckDB < 1.8 | GNN < 2.6 | LightGBM < 3.5 | overall < 3.5 GB), 0 DuckDB in phase 2, runtime (smoke < 60 s | full < 1,500 s), 0 .pkl, 1 + 1 + 1 phases": bool(
            p1["peak_gb"] < 1.8 and p2["peak_gb"] < 2.6 and p3["peak_gb"] < 3.5 and overall < 3.5 and p2["duckdb_connect_calls"] == 0 and runtime < (60 if smoke else 1500)
            and not list(out_dir.glob("*.pkl")) and not cache_files_left),
        "AC-E08-07 unit tests + fast_check + fast_verify": None,  # evidenced by pytest / scripts/fast_check.py / scripts/fast_verify.py
        "AC-E08-08 candidate manifest with SHA-256 inventory, actor_records and contribution_history": None if smoke else True}
    selected = {"spec_id": G.SPEC_ID, "mode": "smoke" if smoke else "full", "m_star_e08": p3["m_star"], "selection_rule": "lowest unrounded TRAIN_STOP Log-Loss among graph_static/sup/ssl/full (tie 1e-12 -> highest TRAIN_STOP ROC-AUC); VALIDATION never used",
                "ens_p2_gnn_tabm": p3["ens"], "decisions": p3["decisions"], "prediction_files": p3["pred_files"], "inputs": {p["path"]: p["sha256"] for p in prov["pinned_all"]},
                "promotion": "NONE: serving pointer unchanged pending independent acceptance", "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    jdump(selected, out_dir / "selected_e08_model.json")
    report = {"spec_id": G.SPEC_ID, "mode": selected["mode"], "timestamp_utc": selected["timestamp_utc"], "plan_sha256": prov["plan_sha256"],
              "provenance": {k: v for k, v in prov.items() if k not in ("manifest", "pinned_inputs", "pinned_all")} | {"rows": totals, "n_pinned": len(prov["pinned_all"])},
              "phase1": {k: v for k, v in p1.items() if k != "preprocessor_meta"}, "phase2": {k: v for k, v in p2.items() if k not in ("k_prev", "k_cba")},
              "phase3": {k: v for k, v in p3.items() if k not in ("weekly", "pred_files")}, "weekly_stability": w, "artifacts_sha256": p3["pred_files"],
              "resources": {"runtime_seconds": round(runtime, 1), "peak_ram_gb_by_phase": {k: round(v, 3) for k, v in peaks.items()}, "overall_peak_gb": round(overall, 3), "cache_files_left": cache_files_left, "cache_dir_removed_at_end": cache_dir_removed, "main_peak_working_set_gb": round(ram.main_peak_gb(), 3),
                            "peak_ram_scope": "sum of private memory (USS) of main + workers, 1 s sampling" if e67.psutil else "main process only"}, "acceptance": ac}
    jdump(report, report_dir / "e08_hetero_gnn_audit.json")
    (report_dir / "e08_hetero_gnn_audit.md").write_text(render_markdown(report), encoding="utf-8")
    if not smoke:
        write_manifest(report, prov, out_dir)
    for k, ok in ac.items():
        print(f"  {'PASS' if ok else ('SKIP' if ok is None else 'FAIL')}  {k}")
    print(f"[7/7] decisions: {json.dumps(p3['decisions'], ensure_ascii=False)}")
    print(f"      done in {runtime:.1f}s; peak RAM by phase {report['resources']['peak_ram_gb_by_phase']} -> {report_dir / 'e08_hetero_gnn_audit.md'}")
    return 0 if all(v is not False for v in ac.values()) else 1


def write_manifest(report: dict[str, Any], prov: dict[str, Any], out_dir: Path) -> None:
    files = CODE_FILES + ["reports/experiments/e08_hetero_gnn_audit.md", "reports/experiments/e08_hetero_gnn_audit.json"]
    files += sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in out_dir.iterdir() if p.is_file() and p.suffix in (".txt", ".json", ".parquet", ".pt"))
    inventory = {f: {"sha256": e05.sha256(REPO_ROOT / f), "size_bytes": (REPO_ROOT / f).stat().st_size} for f in files}
    mt, p3 = report["phase3"]["metrics"], report["phase3"]
    manifest = {"candidate_id": "CR_E08_HETERO_GNN_CANDIDATE_" + datetime.now(timezone.utc).strftime("%Y%m%d"), "task": "TASK-EXP-E08-HETERO-GNN", "spec_id": G.SPEC_ID, "spec_sha256": prov["plan_sha256"],
                "round": "round1", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "governance": {"protocol": "docs/REVIEW_RULES.md", "governance_contract": "docs/multi_agent_governance.md",
                               "roles": {"coder": "claude-code", "reviewer": "codex", "orchestrator": "credit-risk-orchestrator"},
                               "actor_records": {"coder": {"actor_id": "claude-code", "role": "Coder (Data & ML Specialist)", "session_context": "claude-code-cli-main",
                                                           "responsibilities": f"Authoring the E08 module, 9 unit tests and the 3-phase runner; full run {report['resources']['runtime_seconds']}s, overall peak {report['resources']['overall_peak_gb']} GB",
                                                           "authored_files": CODE_FILES[:3]},
                                                 "reviewer": {"actor_id": "codex", "role": "Independent Reviewer (engineering-reviewer)", "session_context": "external-fresh-context-read-only",
                                                              "independence_attestation": "PENDING: no independent review has been performed on this candidate; the reviewer must operate read-only with zero code authorship.",
                                                              "prohibited_actions_verified": "PENDING"},
                                                 "orchestrator": {"actor_id": "credit-risk-orchestrator", "role": "Coordinator", "session_id": "manual-handoff (Human copy-paste)",
                                                                  "responsibilities": "Specification (plan_e08_hetero_gnn.md), task handoff, manifest metadata integration"}},
                               "contribution_history": [{"stage": "spec_design", "actor": "credit-risk-orchestrator", "action": "Plan formulation (plan_e08_hetero_gnn.md)", "verdict": "PROPOSED"},
                                                        {"stage": "spec_review_r1_r2", "actor": "claude (spec reviewer, manual handoff)", "action": "Round 1 BLOCKERs B1..B5; Round 2 delta: B1..B4 RESOLVED, N1/N2 raised and fixed in V2.1",
                                                         "verdict": "SPEC-E08-HETERO-GNN-V2.1 approved for implementation (per plan header)"},
                                                        {"stage": "implementation", "actor": "claude-code", "action": f"Implementation, 9/9 unit tests, 3 mutation checks, smoke + full run ({report['resources']['runtime_seconds']}s)",
                                                         "verdict": "CANDIDATE_READY (see acceptance_criteria for the per-AC status)"},
                                                        {"stage": "audit_round1", "actor": "codex", "action": "Independent verification (not yet performed)", "verdict": "PENDING"}]},
                "file_inventory": inventory, "pinned_inputs": {p["path"]: {"sha256": p["sha256"], "group": p["group"]} for p in prov["pinned_all"]},
                "results_summary": {"runtime_seconds_full": report["resources"]["runtime_seconds"], "peak_ram_gb_by_phase": report["resources"]["peak_ram_gb_by_phase"], "overall_peak_gb": report["resources"]["overall_peak_gb"],
                                    "m_star_e08": p3["m_star"], "validation_roc_auc": {k: v["validation"]["roc_auc"] for k, v in mt.items()}, "decisions": p3["decisions"],
                                    "holm_p_adj": {k: v["p_adj"] for k, v in p3["holm"].items()}},
                "acceptance_criteria": {k.split(" ")[0]: ("PASS" if v else ("pytest / script evidence required" if v is None else "FAIL")) for k, v in report["acceptance"].items()},
                "pkl_files": 0, "review_verdict": None}
    jdump(manifest, REPO_ROOT / "docs" / "handoffs" / "cr_e08_hetero_gnn_candidate.json")


def render_markdown(r: dict[str, Any]) -> str:
    f = lambda x: f"{x:.6f}"  # noqa: E731
    p1, p2, p3, wk, rs = r["phase1"], r["phase2"], r["phase3"], r["weekly_stability"], r["resources"]
    mt = p3["metrics"]
    L = [f"# E08 — Heterogeneous GNN (case + applprev + cba_contract) (`{r['spec_id']}`)", "",
         f"- Chế độ: **{r['mode']}** | `{r['timestamp_utc']}` | spec SHA-256 `{r['plan_sha256'][:16]}…` | `test_rows = {r['provenance']['test_rows']}` (SAFE-01) | {r['provenance']['n_pinned']}/32 tệp ghim khớp",
         f"- Chạy **{rs['runtime_seconds']} s**; peak RAM (USS) theo pha: `{json.dumps(rs['peak_ram_gb_by_phase'])}` → toàn trình **{rs['overall_peak_gb']} GB** (working-set tiến trình chính {rs['main_peak_working_set_gb']} GB)", "",
         "## 1. Pha 1 — DuckDB: nút applprev / cba_contract, PIT (AC-E08-01)", "", f"Thời gian {p1['seconds']} s, peak {p1['peak_gb']:.3f} GB. Kiểm toán PIT cấp nút: `{json.dumps(p1['audit'])}`. Kiểm toán độc lập quan hệ thô: `{json.dumps(p1['audit_independent'])}`. "
         f"applprev: `creationdate >= T0` = **{p1['applprev_violations']}**. Tương đương 1 lượt vs 8 lượt: **{p1['equivalent_1_vs_8']}**.", "",
         "| Split | Hồ sơ | Có nút cba | Chạm trần 20 | Tổng nút PIT |", "| --- | ---: | ---: | ---: | ---: |"]
    L += [f"| {s} | {v['cases']:,} | {v['with_cba_nodes']:,} | {v['capped']:,} | {v['nodes_total']:,} |" for s, v in p1["static_summary"].items()]
    L += ["", "## 2. Pha 2 — HeteroEgoGNN (AC-E08-03/04)", "", f"Thời gian {p2['seconds']} s, peak {p2['peak_gb']:.3f} GB, kết nối DuckDB mở trong pha 2: **{p2['duckdb_connect_calls']}**. Cấu hình: `{json.dumps(p2['config'])}`. "
          f"Kiểm tra fold (khớp E06): `{json.dumps(p2['fold_checks'])}`. Hợp đồng bảng xuất: `{json.dumps(p2['contract'])}`. Property graph mẫu: `{json.dumps(p2['property_graph'])}`.", "",
          "| Fold | inner-train | inner-val | held-out | epoch chọn | inner-val AUC |", "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    L += [f"| {x['fold']} | {x['n_inner_train']:,} | {x['n_inner_val']:,} | {x['n_heldout']:,} | {x['best_epoch']} | {x['best_inner_val_auc']:.4f} |" for x in p2["info"]["folds"]]
    L += ["", "SSL (MSE che 25%) theo epoch: " + ", ".join(f"{h['loss']:.4f}" for h in p2["info"]["ssl_history"]), "",
          "## 3. Pha 3 — thang LightGBM (`e67.lgbm_fit`, siêu tham số V5 Clean) (AC-E08-04/05)", "", f"Thời gian {p3['seconds']} s, peak {p3['peak_gb']:.3f} GB.", "",
          "| Mô hình | #biến | #cây | TS AUC | TS LogLoss | VAL AUC | VAL PR-AUC | VAL LogLoss | VAL Brier | VAL ECE |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n, m in mt.items():
        t, v = m.get("train_stop"), m["validation"]
        info = p3["models"].get(n, {})
        L.append(f"| {n}{' ✔ (M*_e08)' if n == p3['m_star'] else ''} | {info.get('n_features', '—')} | {info.get('best_iteration', '—')} | {f(t['roc_auc']) if t else '—'} | {f(t['log_loss']) if t else '—'} | "
                 f"{f(v['roc_auc'])} | {f(v['pr_auc'])} | {f(v['log_loss'])} | {f(v['brier'])} | {f(v['ece'])} |")
    L += ["", f"M*_e08 = **{p3['m_star']}** (TRAIN_STOP Log-Loss thấp nhất, không làm tròn). `ens_p2_gnn_tabm` = `logit_stack` β≥0 (khớp trên TRAIN_STOP): `{json.dumps(p3['ens']['params'])}`", "",
          "## 4. DeLong ghép cặp + Holm–Bonferroni (1 họ, m = 6, VALIDATION)", "", "| Cặp | ΔAUC | z | p thô | p hiệu chỉnh | Bác bỏ H0 |", "| --- | ---: | ---: | ---: | ---: | :---: |"]
    L += [f"| {k} | {p3['delong'][k]['auc_diff']:+.6f} | {p3['delong'][k]['z_score']:+.2f} | {h['p_raw']:.3g} | {h['p_adj']:.3g} | {'có' if h['reject'] else 'không'} |" for k, h in p3["holm"].items()]
    L += ["", "**Kết luận theo luật quyết định khóa trước:**", ""] + [f"- {k}: **{v}**" for k, v in p3["decisions"].items()]
    L += ["", "## 5. Ổn định theo tuần — H3b (tách biệt với H3a)", "", f"{wk['n_weeks']} tuần trưởng thành. Composite = `mean(gini) + 88*min(0, slope) - 0.5*std(resid)`.", ""]
    if wk["n_weeks"]:
        L += ["| Mô hình | Mean Gini | Slope | Composite Stability |", "| --- | ---: | ---: | ---: |"]
        L += [f"| {n} | {m['mean_gini']:.4f} | {m['slope']:+.6f} | {m['stability']:.4f} |" for n, m in wk["block"]["models"].items()]
        L += ["", "| Mô hình | so với | Thắng (tuần) | Sign p | ΔStability bootstrap mean [95% CI] |", "| --- | --- | ---: | ---: | --- |"]
        for model, rs_ in wk["sign"].items():
            for ref, sg in rs_.items():
                b = wk["bootstrap"].get(model, {}).get(ref)
                L.append(f"| {model} | {ref} | {sg['wins']}/{sg['n_weeks']} | {sg['p_value']:.3g} | " + (f"{b['mean_diff']:+.4f} [{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}]" if b else "—") + " |")
        L += ["", "```json", json.dumps(p3["stability"], indent=2, ensure_ascii=False), "```"]
    else:
        L.append("(Không có tuần trưởng thành trong lát cắt smoke.)")
    L += ["", "## 6. Nhóm không lịch sử / không hàng xóm đồ thị", "", "| Nhóm | n | n_pos | Mô hình | ROC-AUC | PR-AUC |", "| --- | ---: | ---: | --- | ---: | ---: |"]
    for g, info in p3["subgroups"].items():
        for mdl, v in info["models"].items():
            L.append(f"| {g} | {info['n']:,} | {info['n_pos']:,} | {mdl} | {v['roc_auc']:.6f} | {v['pr_auc']:.6f} |")
        if not info["models"]:
            L.append(f"| {g} | {info['n']:,} | {info['n_pos']:,} | (không đánh giá được) | — | — |")
    L += ["", "| Cổng | ΔAUC | Ngưỡng | Kết quả |", "| --- | ---: | ---: | :---: |"]
    L += [f"| {k} | {('%+.6f' % g['delta_auc']) if g['delta_auc'] is not None else 'n/a'} | {g['threshold']} | {'PASS' if g['passed'] else 'FAIL'} |" for k, g in p3["gate"].items()]
    L += ["", "## 7. Tiêu chí nghiệm thu", "", "| Tiêu chí | Kết quả |", "| --- | :---: |"]
    L += [f"| {k} | {'PASS' if v else ('pytest / script' if v is None else 'FAIL')} |" for k, v in r["acceptance"].items()]
    L += ["", "## 8. Khai báo hậu kiểm", "", "`TEST` và bản ghi cách ly nội bộ không được đọc (SAFE-01): chỉ 3 scaffold đã khóa. `TRAIN_STOP` dùng cho early-stopping, chọn M*_e08 và fit `ens_p2_gnn_tabm`; `VALIDATION` chỉ để kiểm toán. "
          "Chưa có bằng chứng PIT production (chỉ structural PIT). Không đề xuất thay V5 Clean trên API serving; quyết định thuộc hội đồng sau nghiệm thu độc lập.", "", "## 9. Artifacts (SHA-256 predictions)", ""]
    L += [f"- `{k}`: `{v}`" for k, v in r["artifacts_sha256"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
