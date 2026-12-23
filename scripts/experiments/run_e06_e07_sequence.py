"""E06 (supervised OOF GRU) + E07 (self-supervised CoLES) on PIT-clean applprev_1 sequences (SPEC-E06-E07-SEQUENCE-V2.1).

    .venv\\Scripts\\python.exe scripts/experiments/run_e06_e07_sequence.py --smoke-test   # 8,000 rows/split, 2 folds, 1 epoch, 20 trees, < 60 s
    .venv\\Scripts\\python.exe scripts/experiments/run_e06_e07_sequence.py                # full, < 1,500 s

Six LightGBM models share the V5 Clean hyper-parameters (early stopping on TRAIN_STOP Log-Loss, patience 30): v5_clean is read from the
locked predictions, the others are trained here. Fit/selection use TRAIN_FIT/TRAIN_STOP only; VALIDATION is a confirmatory audit and TEST is
never read (SAFE-01). The 5 OOF folds and the CoLES encoder run as parallel processes on memory-mapped ragged stores. No .pkl is written.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
sys.path.append(str(Path(__file__).resolve().parent))

import run_e03_grand_ensemble as e03  # noqa: E402  (16 pinned inputs, SHA helpers)
import run_e05_ensemble as e05  # noqa: E402  (metrics)
from credit_risk.gold.pit_scanner import get_peak_working_set_bytes  # noqa: E402
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models import sequence_e06_e07 as S  # noqa: E402
from credit_risk.models.ensemble import MultiFamilyEnsemble, exact_binomial_sign_test, holm_bonferroni_correction  # noqa: E402
from credit_risk.silver.reader import read_silver_table  # noqa: E402

try:
    import psutil
except ImportError:  # peak RAM then covers the main process only
    psutil = None

V5, OUT, SMOKE_OUT = "models/challenger_v5/", "models/challenger_v5/sequence", ".tmp/e06_e07_smoke"
SPLITS = ("train_fit", "train_stop", "validation")
SMOKE_ROWS, GB = 8_000, 1024**3
SILVER_RELEASE = "SREL_20261110_train_v2"
V5_VAL_AUC = 0.775809
MODELS = ("lgbm_static16", "lgbm_e06", "lgbm_e07", "lgbm_e06_e07", "lgbm_e06_permuted")
EXPECTED_FEATURES = {"lgbm_static16": 150, "lgbm_e06": 138, "lgbm_e07": 144, "lgbm_e06_e07": 147, "lgbm_e06_permuted": 138}
CODE_FILES = ["src/credit_risk/models/sequence_e06_e07.py", "tests/unit/test_sequence_e06_e07.py", "scripts/experiments/run_e06_e07_sequence.py",
              "docs/plans/plan_e06_e07_sequence_learning.md"]


def fail(msg: str) -> None:
    raise SystemExit(f"E06/E07 FAIL-CLOSED: {msg}")


def rj(rel: str) -> Any:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


class RamMonitor:
    """Peak of the summed private memory (USS) of the main + worker processes, sampled every second.

    USS excludes the memory-mapped ragged stores that all workers share, so shared pages are not counted once per process.
    Falls back to RSS, then to the main-process peak working set (always reported separately as `main_peak_gb`).
    """

    def __init__(self) -> None:
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _mem(p: Any) -> int:
        try:
            return p.memory_full_info().uss
        except Exception:
            return p.memory_info().rss

    def _run(self) -> None:
        me = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, sum(self._mem(p) for p in [me] + me.children(recursive=True)))
            except Exception:  # a child may exit between listing and reading
                pass
            self._stop.wait(1.0)

    def __enter__(self) -> "RamMonitor":
        if psutil:
            self._t.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()

    def peak_gb(self) -> float:
        return max(self.peak, get_peak_working_set_bytes()) / GB

    def main_peak_gb(self) -> float:
        return get_peak_working_set_bytes() / GB


# ---------------------------------------------------------------------------------------------------------------------
# verification + data
# ---------------------------------------------------------------------------------------------------------------------
def verify_locks(args: argparse.Namespace) -> dict[str, Any]:
    """AC-E0607-01: SAFE-01, DATA_LOCK (gold + silver manifests), matrix SHA sweep (full), 16 pinned inputs."""
    lock_all = rj("DATA_LOCK.json")
    lock = lock_all["gold_rev1"]
    mdir = args.matrix_dir
    manifest = json.loads((mdir / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        fail(f"SAFE-01: matrix_manifest test_rows={manifest.get('test_rows')} != 0")
    if manifest["gold_release_id"] != lock["release_id"] or manifest["gold_manifest_sha256"] != lock["manifest_sha256"]:
        fail("matrix_manifest does not match DATA_LOCK.json gold_rev1")
    if lock_all["silver"]["release_id"] != SILVER_RELEASE or lock_all["bronze"].get("test_shards_count") != 0:
        fail("DATA_LOCK silver release / bronze TEST shard count differ from the locked values")
    for key, section in (("gold_rev1", lock), ("silver", lock_all["silver"])):
        manifest_file = (REPO_ROOT / section["manifest_path"]).resolve()
        if e05.sha256(manifest_file) != section["manifest_sha256"]:
            fail(f"{key} manifest SHA-256 differs from DATA_LOCK.json")
    if not args.smoke_test:
        for name, meta in manifest["files"].items():
            if e05.sha256(mdir / name) != meta["sha256"]:
                fail(f"matrix file {name} SHA-256 differs from matrix_manifest.json")
    pins = []
    for rel, pin in e03.PINNED.items():
        actual = e05.sha256(REPO_ROOT / rel)
        if actual != pin:
            fail(f"{rel}: SHA-256 {actual} != pinned {pin}")
        pins.append({"path": rel, "sha256": actual})
    return {"data_lock_release": lock["release_id"], "silver_release": SILVER_RELEASE, "test_rows": 0, "sha256_swept": not args.smoke_test,
            "pinned_inputs": pins, "vocabulary_file": manifest["categorical_vocabulary_file"], "manifest": manifest}


def read_split(path: Path, smoke: bool) -> pd.DataFrame:
    if smoke:
        return next(pq.ParquetFile(path).iter_batches(batch_size=SMOKE_ROWS)).to_pandas().iloc[:SMOKE_ROWS]
    return pd.read_parquet(path)


def load_x(split: str, args: argparse.Namespace, vocab: dict[str, list[str]], case_id: np.ndarray) -> pd.DataFrame:
    """134 W4 rev1 predictors: float32 numerics (NaN kept) + the 9 categoricals with the TRAIN_FIT vocabulary (as V5 does).

    Numerics are cast to float32 inside Arrow, before they reach pandas, so the float64 matrix never exists in RAM.
    """
    path = args.matrix_dir / f"X_{split}_v2.parquet"
    if args.smoke_test:
        table = pa.Table.from_pandas(read_split(path, True), preserve_index=False)
    else:
        table = pq.read_table(path)
    if not np.array_equal(table["case_id"].to_numpy(), case_id):
        fail(f"{split}: X and y case_id differ")
    table = table.drop_columns(["case_id"])
    if table.num_columns != 134:
        fail(f"{split}: expected 134 predictors, got {table.num_columns}")
    table = pa.table({n: (table[n] if n in vocab else table[n].cast(pa.float32())) for n in table.column_names})
    x = table.to_pandas(self_destruct=True)
    del table
    for col in vocab:
        x[col] = x[col].astype(object).astype(pd.CategoricalDtype(categories=vocab[col], ordered=False))
    return x


# ---------------------------------------------------------------------------------------------------------------------
# LightGBM (V5 Clean recipe)
# ---------------------------------------------------------------------------------------------------------------------
def lgbm_fit(name: str, x: dict[str, pd.DataFrame], extra: dict[str, pd.DataFrame], y: dict[str, np.ndarray], n_jobs: int, smoke: bool, out_dir: Path) -> dict[str, Any]:
    """V5 hyper-parameters verbatim (only n_jobs / smoke tree budget differ); early stopping on TRAIN_STOP Log-Loss, patience 30.

    The sequence columns are appended to the 134-column frames in place (column order = base + extras, exactly like a concat) and dropped
    again afterwards, so no second copy of the 134-column matrix is ever held in RAM.
    """
    cfg = dict(rj(V5 + "training_config_clean_3way.json")["lightgbm"])
    cfg["n_jobs"] = n_jobs
    if smoke:
        cfg["n_estimators"] = 20
    cols = [c for c in extra["train_fit"].columns if c != "case_id"]
    for sp in SPLITS:
        for c in cols:
            x[sp][c] = extra[sp][c].to_numpy(dtype=np.float32)
    try:
        t0 = time.monotonic()
        clf = lgb.LGBMClassifier(**cfg)
        clf.fit(x["train_fit"], y["train_fit"], eval_set=[(x["train_stop"], y["train_stop"])], eval_names=["train_stop"], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False), lgb.log_evaluation(period=0)])
        (out_dir / f"model_{name}.txt").write_text(clf.booster_.model_to_string(), encoding="utf-8")  # UTF-8 safe, no pickle
        return {"scores": {"train_stop": clf.predict_proba(x["train_stop"])[:, 1], "validation": clf.predict_proba(x["validation"])[:, 1]},
                "best_iteration": int(clf.best_iteration_ or cfg["n_estimators"]), "n_features": int(x["train_fit"].shape[1]),
                "seconds": round(time.monotonic() - t0, 1), "importance_top5": sorted(zip(clf.booster_.feature_importance("gain"), x["train_fit"].columns), reverse=True)[:5]}
    finally:
        for sp in SPLITS:
            x[sp].drop(columns=cols, inplace=True)
        del clf
        gc.collect()


def permute_within_active(frame: pd.DataFrame, cols: list[str], n_ev: np.ndarray, seed: int) -> pd.DataFrame:
    """Jointly shuffle the E06 columns among active cases only (n_ev >= 1); the NaN rows of the n_ev == 0 cases stay where they are."""
    out = frame.copy()
    act = np.flatnonzero(n_ev >= 1)
    out.loc[out.index[act], cols] = frame.loc[frame.index[np.random.default_rng(seed).permutation(act)], cols].to_numpy()
    return out


# ---------------------------------------------------------------------------------------------------------------------
# temporal stability: weekly Gini on the 13 mature weeks, sign tests and ONE shared bootstrap for all models
# ---------------------------------------------------------------------------------------------------------------------
def weekly_setup(dates: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    dt = pd.to_datetime(pd.Series(dates))
    week = ((dt - dt.min()).dt.days // 7).to_numpy()
    month = dt.dt.strftime("%Y-%m")
    mature = ((dt < pd.Timestamp("2020-04-01")).to_numpy()) & (month.map(month.value_counts()).to_numpy() >= 10_000)
    weeks = [int(w) for w in sorted(np.unique(week[mature])) if len(np.unique(y[mature & (week == w)])) == 2]
    return {"week": week, "mature": mature, "weeks": weeks}


def _boot_chunk(seed_state: Any, n_iter: int, y_w: list[np.ndarray], s_w: dict[str, list[np.ndarray]]) -> np.ndarray:
    """n_iter bootstrap replicates; the SAME resample of every week is scored for every model. Returns [n_iter, n_models] stability."""
    rng = np.random.default_rng(seed_state)
    names = list(s_w)
    out = np.empty((n_iter, len(names)))
    for i in range(n_iter):
        gini = {k: [] for k in names}
        for w, yy in enumerate(y_w):
            pick = rng.integers(0, len(yy), len(yy))
            for k in names:
                gini[k].append(2 * benchmark._fast_auc(yy[pick], s_w[k][w][pick]) - 1)
        out[i] = [benchmark._stability(np.array(gini[k])) for k in names]
    return out


def stability_analysis(y: np.ndarray, dates: np.ndarray, scores: dict[str, np.ndarray], refs: dict[str, list[str]], n_boot: int, seed: int = 42) -> dict[str, Any]:
    """Mean Gini / slope / composite stability, exact two-sided sign tests and bootstrap CIs of dS = S(model) - S(ref) for each (model, ref)."""
    ws = weekly_setup(dates, y)
    week, mature, weeks = ws["week"], ws["mature"], ws["weeks"]
    block = benchmark._weekly_stability_block(y, scores, week, mature) if weeks else {"n_weeks": 0, "models": {}}
    out: dict[str, Any] = {"n_weeks": len(weeks), "weeks": weeks, "block": block, "sign": {}, "bootstrap": {}}
    if not weeks:
        return out
    gini = {k: benchmark._weekly_gini(y[mature], sc[mature], week[mature], weeks) for k, sc in scores.items()}
    for model, rs in refs.items():
        out["sign"][model] = {r: exact_binomial_sign_test(gini[model], gini[r]) for r in rs}
    if n_boot > 0:
        groups = [np.flatnonzero(mature & (week == w)) for w in weeks]
        y_w = [y[g] for g in groups]
        s_w = {k: [sc[g] for g in groups] for k, sc in scores.items()}
        names, n_chunks = list(scores), 8
        seeds = np.random.SeedSequence(seed).spawn(n_chunks)
        sizes = [n_boot // n_chunks + (1 if i < n_boot % n_chunks else 0) for i in range(n_chunks)]
        with ProcessPoolExecutor(max_workers=n_chunks, mp_context=get_context("spawn")) as pool:
            parts = [f.result() for f in [pool.submit(_boot_chunk, sd, n, y_w, s_w) for sd, n in zip(seeds, sizes) if n > 0]]
        st = np.vstack(parts)
        col = {k: i for i, k in enumerate(names)}
        for model, rs in refs.items():
            out["bootstrap"][model] = {}
            for r in rs:
                d = st[:, col[model]] - st[:, col[r]]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                out["bootstrap"][model][r] = {"iterations": n_boot, "seed": seed, "mean_diff": float(np.nanmean(d)), "ci_95_low": float(lo), "ci_95_high": float(hi)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--matrix-dir", type=Path, default=REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1")
    p.add_argument("--bootstrap-iters", type=int, default=None, help="default 1000 (0 with --smoke-test)")
    args = p.parse_args()
    smoke = args.smoke_test
    if args.bootstrap_iters is None:
        args.bootstrap_iters = 0 if smoke else 1000
    t0 = time.monotonic()
    out_dir = REPO_ROOT / (SMOKE_OUT if smoke else OUT)
    report_dir = out_dir if smoke else REPO_ROOT / "reports" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / ".tmp").mkdir(exist_ok=True)
    with RamMonitor() as ram:
        return run(args, smoke, t0, out_dir, report_dir, ram)


def run(args: argparse.Namespace, smoke: bool, t0: float, out_dir: Path, report_dir: Path, ram: RamMonitor) -> int:
    prov = verify_locks(args)
    mdir = args.matrix_dir
    ys = {s: read_split(mdir / f"y_{s}_v2.parquet", smoke) for s in SPLITS}
    y = {s: d["target"].to_numpy().astype(np.int32) for s, d in ys.items()}
    cid = {s: d["case_id"].to_numpy() for s, d in ys.items()}
    dates = {s: d["date_decision"].astype(str).to_numpy() for s, d in ys.items()}
    vocab = json.loads((mdir / prov["vocabulary_file"]).read_text(encoding="utf-8"))
    print(f"[1/7] locks verified (SAFE-01, {len(prov['pinned_inputs'])} pins, mode={'smoke' if smoke else 'full'}, rows {[len(v) for v in y.values()]})", flush=True)

    # ---- PIT-clean sequences (read-only DuckDB on the locked silver release) ----
    con = duckdb.connect()
    read_silver_table("applprev_1", release_id=SILVER_RELEASE, con=con).create_view("applprev_src")
    stores, meta, violations = S.extract_pit_applprev_sequences(con, "applprev_src", {s: ys[s][["case_id", "date_decision"]] for s in SPLITS})
    con.close()
    S.save_meta(meta, out_dir / "sequence_preprocessor_meta.json")
    static16 = {s: S.extract_static16_features(stores[s]) for s in SPLITS}
    n_ev = {s: stores[s].n_ev for s in SPLITS}
    inv = {s: {"closed_and_unverified": int(((stores[s].x[:, 12] == 1) & (stores[s].x[:, 13] == 1)).sum()),
               "unverified_with_debt": int(((stores[s].x[:, 13] == 1) & (stores[s].x[:, 8] == 1)).sum()),
               "active_not_activated": int(((stores[s].x[:, 14] == 1) & (stores[s].x[:, 10] == 0)).sum())} for s in SPLITS}
    print(f"[2/7] sequences: events {[int(n.sum()) for n in n_ev.values()]}, active {[int((n >= 1).sum()) for n in n_ev.values()]}, PIT violations {violations}", flush=True)

    # ---- E06 folds + E07 encoder as parallel processes; lgbm_static16 trains in the main process meanwhile ----
    cfg = S.SeqConfig(epochs=1, n_folds=2, batch_size=512, coles_batch_size=1024) if smoke else S.SeqConfig()
    models: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / ".tmp") as shared:
        S.share_stores(stores, shared)
        # The workers memory-map the arrays from disk, and the E06 pipeline in the main process only needs case_id / sequence lengths:
        # drop the event matrices from the main process (~450 MB) before the 134-column matrices are loaded.
        stores = {s: S.RaggedSequences(st.case_id, st.offsets, np.empty((0, S.D), np.float32), np.empty(0, np.int32), st.t0days,
                                       np.empty((0, len(S.RAW_COLS)), np.float32)) for s, st in stores.items()}
        gc.collect()
        x = {s: load_x(s, args, vocab, cid[s]) for s in SPLITS}
        # At most 2 concurrent workers keep the summed private memory (USS) under the 3.5 GB ceiling (6 workers measured 5.04 GB).
        # The pool queues CoLES first and then the 5 folds; a worker that finishes picks the next job, so both stay busy.
        max_proc_workers = 2 if not smoke else 2
        worker_threads = 2 if smoke else 6  # 2 workers x 6 torch threads + 2 LightGBM threads in the main process <= 16 logical cores
        with ProcessPoolExecutor(max_workers=max_proc_workers, mp_context=get_context("spawn")) as pool, ThreadPoolExecutor(max_workers=1) as th:
            f07 = pool.submit(S.e07_job, shared, meta, cfg, worker_threads)
            f06 = th.submit(S.run_e06_oof_pipeline, stores, y["train_fit"], cfg, S.train_fold_model, pool, shared, worker_threads)
            models["lgbm_static16"] = lgbm_fit("lgbm_static16", x, static16, y, 2, smoke, out_dir)
            print(f"  lgbm_static16 done in {models['lgbm_static16']['seconds']}s (while sequence workers run)", flush=True)
            e06, e07 = f06.result(), f07.result()
    gc.collect()  # release worker results / memory-mapped views before the four remaining LightGBM fits
    for k, st in enumerate(e06["states"]):
        torch.save(st, out_dir / f"e06_gru_fold{k}.pt")
    torch.save(e07["state"], out_dir / "e07_coles_encoder.pt")
    print(f"[3/7] E06 folds done (best epochs {[f.get('best_epoch') for f in e06['folds']]}, held-out AUC {[round(f['heldout_auc_report_only'], 4) for f in e06['folds']]}); "
          f"E07 trained on {e07['n_train_cases']:,} cases, max |norm-1| = {e07['max_l2_norm_error']:.1e}", flush=True)

    # ---- features parquet + the four remaining LightGBM models ----
    f06, f07_ = e06["frames"], e07["frames"]
    extras = {s: pd.concat([f06[s], f07_[s].drop(columns="case_id"), static16[s][["seq_capped"]]], axis=1) for s in SPLITS}
    for s in SPLITS:
        if not (np.array_equal(f06[s]["case_id"].to_numpy(), cid[s]) and np.array_equal(f07_[s]["case_id"].to_numpy(), cid[s])):
            fail(f"{s}: E06/E07 case_id not 1:1 with y")
        extras[s].to_parquet(out_dir / f"features_{s}_e06_e07.parquet", index=False)
        static16[s].to_parquet(out_dir / f"features_{s}_static16.parquet", index=False)
    seqcap = {s: static16[s][["seq_capped"]] for s in SPLITS}
    # built one at a time (and freed after its fit) so that four variant tables are never alive together
    variants = {"lgbm_e06": lambda: {s: pd.concat([f06[s], seqcap[s]], axis=1) for s in SPLITS},
                "lgbm_e07": lambda: {s: pd.concat([f07_[s], seqcap[s]], axis=1) for s in SPLITS},
                "lgbm_e06_e07": lambda: extras,
                "lgbm_e06_permuted": lambda: {s: pd.concat([permute_within_active(f06[s], S.E06_COLS, n_ev[s], 42 + i), seqcap[s]], axis=1) for i, s in enumerate(SPLITS)}}
    perm_nan_ok = True
    for name, build in variants.items():
        extra = build()
        if name == "lgbm_e06_permuted":  # the control must keep the MNAR NaN pattern of the real E06 columns
            perm_nan_ok = all(bool(extra[s].loc[n_ev[s] == 0, S.E06_COLS].isna().all().all()) and bool(extra[s].loc[n_ev[s] >= 1, S.E06_COLS].notna().all().all()) for s in SPLITS)
        models[name] = lgbm_fit(name, x, extra, y, 16, smoke, out_dir)
        del extra
        gc.collect()
        print(f"  {name}: {models[name]['n_features']} features, {models[name]['best_iteration']} trees, {models[name]['seconds']}s", flush=True)
    if any(models[m]["n_features"] != EXPECTED_FEATURES[m] for m in MODELS):
        fail(f"feature counts {[models[m]['n_features'] for m in MODELS]} differ from {list(EXPECTED_FEATURES.values())}")
    del x

    # ---- reference scores (locked predictions) and the ensemble with TabM ----
    v5 = {sp: pd.read_parquet(REPO_ROOT / V5 / f"predictions_{sp}_clean_3way.parquet") for sp in ("train_stop", "validation")}
    n_stop, n_val = len(y["train_stop"]), len(y["validation"])
    refs = {"v5_clean": {"train_stop": v5["train_stop"]["y_score"].to_numpy()[:n_stop], "validation": v5["validation"]["y_score"].to_numpy()[:n_val]}}
    for sp in ("train_stop", "validation"):
        if not np.array_equal(v5[sp]["case_id"].to_numpy()[:len(y[sp])], cid[sp]):
            fail(f"v5_clean/{sp}: case_id not 1:1")
    seeds = [int(s) for s in rj(e03.TABM + "selected_variant.json")["runs"]]
    tabm = {sp: np.column_stack([pd.read_parquet(REPO_ROOT / e03.TABM / f"predictions_{sp}_tabm_mini_ple_seed{s}.parquet")["y_score"].to_numpy()[:len(y[sp])] for s in seeds]).mean(axis=1)
            for sp in ("train_stop", "validation")}
    e05_val = pd.read_parquet(REPO_ROOT / e03.E05_VAL)["y_score"].to_numpy()[:n_val]
    sc = {"train_stop": {"v5_clean": refs["v5_clean"]["train_stop"]}, "validation": {"v5_clean": refs["v5_clean"]["validation"], "e05_logit_stack": e05_val}}
    for m in MODELS:
        for sp in ("train_stop", "validation"):
            sc[sp][m] = models[m]["scores"][sp]
    metrics = {m: {sp: e05.metrics(y[sp], sc[sp][m]) for sp in ("train_stop", "validation")} for m in ("v5_clean",) + MODELS}
    metrics["e05_logit_stack"] = {"validation": e05.metrics(y["validation"], e05_val)}
    metrics["tabm_3seed_avg"] = {sp: e05.metrics(y[sp], tabm[sp]) for sp in ("train_stop", "validation")}
    v5_parity = abs(metrics["v5_clean"]["validation"]["roc_auc"] - V5_VAL_AUC) < 5e-7
    if not smoke and not v5_parity:
        fail(f"v5_clean VALIDATION AUC {metrics['v5_clean']['validation']['roc_auc']} != locked {V5_VAL_AUC}")

    candidates = ("lgbm_static16", "lgbm_e06", "lgbm_e07", "lgbm_e06_e07")  # M* excludes the baseline and the permutation control
    m_star = max(candidates, key=lambda m: (metrics[m]["train_stop"]["roc_auc"], -metrics[m]["train_stop"]["log_loss"]))
    ens = MultiFamilyEnsemble("logit_stack").fit({"gbdt": sc["train_stop"][m_star], "tabm": tabm["train_stop"]}, y["train_stop"])
    sc["train_stop"]["ens_seq_tabm"] = ens.predict_proba({"gbdt": sc["train_stop"][m_star], "tabm": tabm["train_stop"]})
    sc["validation"]["ens_seq_tabm"] = ens.predict_proba({"gbdt": sc["validation"][m_star], "tabm": tabm["validation"]})
    metrics["ens_seq_tabm"] = {sp: e05.metrics(y[sp], sc[sp]["ens_seq_tabm"]) for sp in ("train_stop", "validation")}
    print(f"[4/7] six models trained; M* (TRAIN_STOP ROC-AUC among static16/e06/e07/e06_e07) = {m_star}; ens_seq_tabm betas {ens.params['betas']}", flush=True)

    # ---- two DeLong families (VALIDATION) + Holm-Bonferroni ----
    yv, sv, dl = y["validation"], sc["validation"], benchmark.delong_paired_test
    fam1 = {"pair1_e06_vs_static16": dl(yv, sv["lgbm_e06"], sv["lgbm_static16"]), "pair2_e07_vs_static16": dl(yv, sv["lgbm_e07"], sv["lgbm_static16"]),
            "pair3_e06_e07_vs_static16": dl(yv, sv["lgbm_e06_e07"], sv["lgbm_static16"])}
    fam2 = {"pair4_e07_vs_e06": dl(yv, sv["lgbm_e07"], sv["lgbm_e06"]), "pair5_e06_vs_e06_permuted": dl(yv, sv["lgbm_e06"], sv["lgbm_e06_permuted"]),
            "pair6_ens_seq_tabm_vs_e05": dl(yv, sv["ens_seq_tabm"], sv["e05_logit_stack"])}
    holm = {"family_1": holm_bonferroni_correction({k: v["p_value"] for k, v in fam1.items()}), "family_2": holm_bonferroni_correction({k: v["p_value"] for k, v in fam2.items()})}
    dl_all, hp = fam1 | fam2, holm["family_1"] | holm["family_2"]

    def d(k: str) -> float:
        return dl_all[k]["auc_diff"]

    def pa(k: str) -> float:
        return hp[k]["p_adj"]
    decisions = {
        "H1_supervised_sequence_superiority (pair1)": "SUPPORTED" if d("pair1_e06_vs_static16") > 0 and pa("pair1_e06_vs_static16") < 0.05 else "NOT SUPPORTED: không đủ bằng chứng thống kê cho đóng góp của GRU ngoài các chỉ số tĩnh",
        "H2_self_supervised_utility (pair2)": "SUPPORTED" if d("pair2_e07_vs_static16") > 0 and pa("pair2_e07_vs_static16") < 0.05 else "NOT SUPPORTED",
        "synergy (pair3)": "SUPPORTED" if d("pair3_e06_e07_vs_static16") > max(d("pair1_e06_vs_static16"), d("pair2_e07_vs_static16")) and pa("pair3_e06_e07_vs_static16") < 0.05 else "NOT SUPPORTED",
        "pair4_e07_vs_e06 (two-sided)": ("e07 vượt trội" if d("pair4_e07_vs_e06") > 0 else "e06 vượt trội") if pa("pair4_e07_vs_e06") < 0.05 else "tương đương thống kê (p_adj >= 0.05)",
        "pair5_e06_vs_permuted": "tín hiệu E06 không do ngẫu nhiên colsample (REJECT H0)" if d("pair5_e06_vs_e06_permuted") > 0 and pa("pair5_e06_vs_e06_permuted") < 0.01 else "KHÔNG bác bỏ được giả thuyết nhiễu colsample",
        "H3_ensemble_ceiling (pair6)": "SUPPORTED" if d("pair6_ens_seq_tabm_vs_e05") > 0 and pa("pair6_ens_seq_tabm_vs_e05") < 0.05 else "NOT SUPPORTED",
    }
    print(f"[5/7] DeLong: {[(k, round(v['p_adj'], 4)) for k, v in hp.items()]}", flush=True)

    # ---- 13-week stability ----
    wk_scores = {"v5_clean": sv["v5_clean"], "e05_logit_stack": sv["e05_logit_stack"], **{m: sv[m] for m in MODELS}, "ens_seq_tabm": sv["ens_seq_tabm"]}
    wk_refs = {m: ["v5_clean", "lgbm_static16"] for m in ("lgbm_e06", "lgbm_e07", "lgbm_e06_e07")} | {"lgbm_static16": ["v5_clean"], "ens_seq_tabm": ["e05_logit_stack", "v5_clean"]}
    weekly = stability_analysis(yv, dates["validation"], wk_scores, wk_refs, args.bootstrap_iters)
    ci = weekly["bootstrap"].get("lgbm_e07", {}).get("v5_clean")
    if ci:
        decisions["H_E07_stability (CI95 lower bound of dS vs v5_clean > 0)"] = "SUPPORTED" if ci["ci_95_low"] > 0 else "NOT SUPPORTED"
        decisions["E07 non-inferiority (CI95 lower bound > -0.01)"] = "SATISFIED" if ci["ci_95_low"] > -0.01 else "NOT SATISFIED"
    print(f"[6/7] stability: {weekly['n_weeks']} mature weeks, bootstrap {args.bootstrap_iters}", flush=True)

    # ---- artifacts ----
    pred_files: dict[str, str] = {}
    for m in MODELS + ("ens_seq_tabm",):
        for sp, split in (("train_stop", "train_stop"), ("validation", "validation")):
            fn = f"predictions_{sp}_{m}.parquet"
            pd.DataFrame({"case_id": cid[split], "date_decision": dates[split], "y_true": y[split], "y_score": sc[sp][m]}).to_parquet(out_dir / fn, index=False)
            pred_files[fn] = e05.sha256(out_dir / fn)
    selected = {"spec_id": S.SPEC_ID, "mode": "smoke" if smoke else "full", "m_star": m_star,
                "selection_rule": "highest TRAIN_STOP ROC-AUC (tie-break Log-Loss) among lgbm_static16/e06/e07/e06_e07; VALIDATION never used for selection",
                "ens_seq_tabm": ens.to_dict(), "decisions": decisions, "prediction_files": pred_files,
                "inputs": {k["path"]: k["sha256"] for k in prov["pinned_inputs"]}, "promotion": "NONE: serving pointer unchanged pending Codex acceptance",
                "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "selected_sequence_model.json").write_text(json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8")

    runtime, peak_gb = time.monotonic() - t0, ram.peak_gb()
    zero_nan_ok = all(bool(f06[s].loc[n_ev[s] == 0, S.E06_COLS].isna().all().all() and f07_[s].loc[n_ev[s] == 0, S.E07_COLS].isna().all().all()) for s in SPLITS)
    capped_ok = all(np.array_equal(static16[s]["seq_capped"].to_numpy() == 1.0, n_ev[s] == S.CAP) for s in SPLITS)
    ac: dict[str, bool | None] = {
        "AC-E0607-01 SAFE-01, DATA_LOCK/silver/matrix SHA, 0 events >= T0, PIT status invariants": bool(violations == 0 and all(v == 0 for i in inv.values() for v in i.values())),
        "AC-E0607-02 1:1 case_id, n_ev=0 -> NaN on all e06/e07 columns, seq_capped == (n_ev == 20)": bool(zero_nan_ok and capped_ok),
        "AC-E0607-03 5-fold OOF in TRAIN_FIT with nested inner-val, 3 columns only": bool(len(e06["folds"]) == cfg.n_folds and all(f["n_inner_val"] > 0 and f["n_heldout"] > 0 for f in e06["folds"])),
        "AC-E0607-04 CoLES label-free, distinct views, ||z||_2 = 1 (<= 1e-5)": bool(e07["max_l2_norm_error"] <= 1e-5),
        "AC-E0607-05 v5_clean AUC bit-exact, 6 models, 6 DeLong pairs in 2 Holm families, decision rules applied" + (" (smoke: parity skipped)" if smoke else ""):
            bool((v5_parity or smoke) and perm_nan_ok and len(holm["family_1"]) == 3 and len(holm["family_2"]) == 3),
        "AC-E0607-06 13 mature weeks, sign tests, slope, bootstrap 1,000 (seed 42), ens_seq_tabm vs e05": None if smoke else bool(weekly["n_weeks"] == 13 and args.bootstrap_iters == 1000),
        "AC-E0607-07 runtime (smoke < 60 s | full < 1,500 s), peak RAM < 3.5 GB, no .pkl": bool(runtime < (60 if smoke else 1500) and peak_gb < 3.5 and not list(out_dir.glob("*.pkl"))),
        "AC-E0607-08 unit tests": None,  # evidenced by pytest (tests/unit/test_sequence_e06_e07.py)
    }
    report = {"spec_id": S.SPEC_ID, "mode": selected["mode"], "timestamp_utc": selected["timestamp_utc"],
              "provenance": {k: v for k, v in prov.items() if k != "manifest"} | {"rows": {s: len(y[s]) for s in SPLITS}},
              "sequence_stats": {s: {"cases": len(n_ev[s]), "active": int((n_ev[s] >= 1).sum()), "events": int(n_ev[s].sum()), "n_ev_eq_1": int((n_ev[s] == 1).sum()),
                                     "n_ev_ge_2": int((n_ev[s] >= 2).sum()), "capped_n_ev_eq_20": int((n_ev[s] == S.CAP).sum()), "pit_invariants": inv[s]} for s in SPLITS},
              "pit_violations_creationdate_ge_t0": violations, "preprocessor_meta": meta,
              "e06": {"folds": [{k: v for k, v in f.items() if k != "history"} for f in e06["folds"]], "histories": [f["history"] for f in e06["folds"]]},
              "e07": {"history": e07["history"], "n_train_cases": e07["n_train_cases"], "max_l2_norm_error": e07["max_l2_norm_error"]},
              "models": {m: {k: v for k, v in models[m].items() if k != "scores"} for m in MODELS}, "metrics": metrics, "m_star": m_star,
              "ens_seq_tabm_params": ens.to_dict(), "delong": {"family_1": {k: v for k, v in fam1.items()}, "family_2": {k: v for k, v in fam2.items()}}, "holm": holm,
              "decisions": decisions, "weekly_stability": weekly, "artifacts_sha256": pred_files, "resources": {"runtime_seconds": round(runtime, 1), "peak_ram_gb": round(peak_gb, 3),
              "main_peak_gb": round(ram.main_peak_gb(), 3), "peak_ram_scope": "sum of private memory (USS) of main + workers" if psutil else "main process only"}, "acceptance": ac}
    (report_dir / "e06_e07_sequence_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (report_dir / "e06_e07_sequence_audit.md").write_text(render_markdown(report), encoding="utf-8")
    if not smoke:
        write_manifest(report, out_dir)
    for k, ok in ac.items():
        print(f"  {'PASS' if ok else ('SKIP' if ok is None else 'FAIL')}  {k}")
    print(f"[7/7] done in {runtime:.1f}s, peak RAM {peak_gb:.2f} GB -> {report_dir / 'e06_e07_sequence_audit.md'}")
    return 0 if all(v is not False for v in ac.values()) else 1


def write_manifest(report: dict[str, Any], out_dir: Path) -> None:
    files = CODE_FILES + ["reports/experiments/e06_e07_sequence_audit.md", "reports/experiments/e06_e07_sequence_audit.json"]
    files += sorted(str(p.relative_to(REPO_ROOT)).replace("\\", "/") for p in out_dir.iterdir() if p.is_file() and p.suffix in (".txt", ".json", ".parquet", ".pt"))
    inventory = {f: {"sha256": e05.sha256(REPO_ROOT / f), "size_bytes": (REPO_ROOT / f).stat().st_size} for f in files}
    mt = report["metrics"]
    manifest = {"candidate_id": "CR_E06_E07_SEQUENCE_CANDIDATE_20261121", "task": "TASK-EXP-E06-E07-SEQUENCE-LEARNING", "spec_id": S.SPEC_ID, "round": "round1",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "governance": {"protocol": "docs/REVIEW_RULES.md", "roles": {"coder": "claude-code", "reviewer": "codex", "orchestrator": "credit-risk-orchestrator"}},
                "file_inventory": inventory,
                "results_summary": {"runtime_seconds_full": report["resources"]["runtime_seconds"], "peak_ram_gb": report["resources"]["peak_ram_gb"], "m_star": report["m_star"],
                                    "validation_roc_auc": {k: v["validation"]["roc_auc"] for k, v in mt.items()}, "decisions": report["decisions"],
                                    "holm_p_adj": {k: v["p_adj"] for k, v in (report["holm"]["family_1"] | report["holm"]["family_2"]).items()}},
                "acceptance_criteria": {k.split(" ")[0]: ("PASS" if v else ("pytest evidence required" if v is None else "FAIL")) for k, v in report["acceptance"].items()},
                "review_verdict": None}
    (REPO_ROOT / "docs" / "handoffs" / "cr_e06_e07_sequence_candidate.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def render_markdown(r: dict[str, Any]) -> str:
    f = lambda x: f"{x:.6f}"  # noqa: E731
    mt, wk, ps = r["metrics"], r["weekly_stability"], r["provenance"]
    L = [f"# E06 + E07 — Sequence Learning on PIT-clean `applprev_1` (`{r['spec_id']}`)", "",
         f"- Chế độ: **{r['mode']}** | `{r['timestamp_utc']}` | Gold `{ps['data_lock_release']}` | Silver `{ps['silver_release']}` | `test_rows = {ps['test_rows']}` (SAFE-01), quét SHA-256 ma trận: {ps['sha256_swept']}",
         f"- Chạy **{r['resources']['runtime_seconds']} s**, peak RAM **{r['resources']['peak_ram_gb']} GB** ({r['resources']['peak_ram_scope']}); tiến trình chính riêng: {r['resources']['main_peak_gb']} GB", "",
         "## 1. Chuỗi PIT `< T0` (AC-E0607-01/02)", "", f"Số sự kiện có `creationdate >= T0`: **{r['pit_violations_creationdate_ge_t0']}**.", "",
         "| Split | Hồ sơ | Active (n_ev>=1) | Sự kiện | n_ev=1 | n_ev>=2 | n_ev=20 (`seq_capped`) |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    L += [f"| {s} | {v['cases']:,} | {v['active']:,} | {v['events']:,} | {v['n_ev_eq_1']:,} | {v['n_ev_ge_2']:,} | {v['capped_n_ev_eq_20']:,} |" for s, v in r["sequence_stats"].items()]
    L += ["", "> Lưu ý: kế hoạch nêu 21,794 hồ sơ `TRAIN_FIT` chạm trần; số đó đếm đơn cũ **trước** lọc PIT. Sau lọc `creationdate < T0`, hồ sơ có `n_ev == 20` ít hơn (bảng trên); cờ `seq_capped` định nghĩa theo `n_ev == 20` đúng như AC-E0607-02.", "",
          "## 2. E06 — 5-fold OOF GRU (AC-E0607-03)", "", "| Fold | inner-train | inner-val | held-out | epoch chọn (theo inner-val AUC) | inner-val AUC | held-out AUC (chỉ báo cáo) |", "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    L += [f"| {x['fold']} | {x['n_inner_train']:,} | {x['n_inner_val']:,} | {x['n_heldout']:,} | {x.get('best_epoch')} | {x.get('best_inner_val_auc', float('nan')):.4f} | {x['heldout_auc_report_only']:.4f} |" for x in r["e06"]["folds"]]
    L += ["", f"## 3. E07 — CoLES (AC-E0607-04)", "", f"Huấn luyện trên {r['e07']['n_train_cases']:,} hồ sơ `L>=2` của TRAIN_FIT, không dùng nhãn. InfoNCE theo epoch: " + ", ".join(f"{h['loss']:.3f}" for h in r["e07"]["history"]) +
          f". Sai số chuẩn L2 lớn nhất: `{r['e07']['max_l2_norm_error']:.2e}`.", "",
          "## 4. Mô hình LightGBM (cùng siêu tham số V5 Clean)", "", "| Mô hình | #biến | #cây | TS AUC | TS LogLoss | VAL AUC | VAL PR-AUC | VAL LogLoss | VAL Brier | VAL ECE |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n, m in mt.items():
        t, v = m.get("train_stop"), m["validation"]
        info = r["models"].get(n, {})
        L.append(f"| {n}{' ✔ (M*)' if n == r['m_star'] else ''} | {info.get('n_features', '—')} | {info.get('best_iteration', '—')} | {f(t['roc_auc']) if t else '—'} | {f(t['log_loss']) if t else '—'} | "
                 f"{f(v['roc_auc'])} | {f(v['pr_auc'])} | {f(v['log_loss'])} | {f(v['brier'])} | {f(v['ece'])} |")
    L += ["", f"M* = **{r['m_star']}** (TRAIN_STOP ROC-AUC cao nhất trong static16/e06/e07/e06_e07). `ens_seq_tabm` = `logit_stack` β≥0: " + json.dumps(r["ens_seq_tabm_params"]["params"]), "",
          "## 5. Paired DeLong + Holm–Bonferroni (VALIDATION, AC-E0607-05)", ""]
    for fam, title in (("family_1", "Họ 1 — Cấu trúc chuỗi vs tổng hợp tĩnh"), ("family_2", "Họ 2 — Đối đầu, kiểm soát nhiễu, phá trần")):
        L += [f"**{title}**", "", "| Cặp | ΔAUC | z | p thô | p hiệu chỉnh | Bác bỏ H0 |", "| --- | ---: | ---: | ---: | ---: | :---: |"]
        for k, h in r["holm"][fam].items():
            x = r["delong"][fam][k]
            L.append(f"| {k} | {x['auc_diff']:+.6f} | {x['z_score']:+.2f} | {h['p_raw']:.3g} | {h['p_adj']:.3g} | {'có' if h['reject'] else 'không'} |")
        L.append("")
    L += ["**Kết luận theo luật quyết định khóa trước:**", ""] + [f"- {k}: **{v}**" for k, v in r["decisions"].items()]
    L += ["", "## 6. Ổn định theo tuần (AC-E0607-06)", "", f"{wk['n_weeks']} tuần trưởng thành. Composite = `mean(gini) + 88*min(0, slope) - 0.5*std(resid)`.", ""]
    if wk["n_weeks"]:
        L += ["| Mô hình | Mean Gini | Slope | Composite Stability |", "| --- | ---: | ---: | ---: |"]
        L += [f"| {n} | {m['mean_gini']:.4f} | {m['slope']:+.6f} | {m['stability']:.4f} |" for n, m in wk["block"]["models"].items()]
        L += ["", "| Mô hình | so với | Thắng (tuần) | Sign p | ΔStability bootstrap mean [95% CI] |", "| --- | --- | ---: | ---: | --- |"]
        for model, rs in wk["sign"].items():
            for ref, sg in rs.items():
                b = wk["bootstrap"].get(model, {}).get(ref)
                L.append(f"| {model} | {ref} | {sg['wins']}/{sg['n_weeks']} | {sg['p_value']:.3g} | " + (f"{b['mean_diff']:+.4f} [{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}]" if b else "—") + " |")
    else:
        L.append("(Không có tuần trưởng thành trong lát cắt smoke.)")
    L += ["", "## 7. Tiêu chí nghiệm thu", "", "| Tiêu chí | Kết quả |", "| --- | :---: |"]
    L += [f"| {k} | {'PASS' if v else ('pytest / bỏ qua' if v is None else 'FAIL')} |" for k, v in r["acceptance"].items()]
    L += ["", "## 8. Khai báo hậu kiểm", "", "`TEST` không được đọc (SAFE-01). `TRAIN_STOP` được dùng cho early-stopping của mọi LightGBM, chọn M* và fit `ens_seq_tabm`; `VALIDATION` chỉ để kiểm toán. "
          "Mọi kết luận theo luật quyết định tiền đăng ký của `SPEC-E06-E07-SEQUENCE-V2.1`; không đề xuất thay V5 Clean trên API serving, quyết định thuộc hội đồng sau nghiệm thu độc lập của Codex.", "",
          "## 9. Artifacts (SHA-256 predictions)", ""] + [f"- `{k}`: `{v}`" for k, v in r["artifacts_sha256"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
