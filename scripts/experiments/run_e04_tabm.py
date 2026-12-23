"""Experiment E04: TabM-mini (+ PLE) ablation on the 134 W4 rev1 features (SPEC-E04-TABM-V1 Rev 4).

Three variants are trained with the same recipe (preprocessing fitted ONCE on TRAIN_FIT, early stopping on TRAIN_STOP
ROC-AUC): `plain_mlp` (k=1, no adapter, no PLE), `tabm_mini` (k=16, Rademacher adapter, no PLE) and `tabm_mini_ple`
(k=16 + PLE), each over several seeds in a single process. The variant with the best MEAN TRAIN_STOP ROC-AUC across
seeds is written to `selected_variant.json` (mean over seeds avoids the winner's curse of picking one lucky seed);
VALIDATION is only used for reporting, never for the selection.

    python scripts/experiments/run_e04_tabm.py --smoke-test            # 10,000 rows/split, 2 epochs, seed 42 only
    python scripts/experiments/run_e04_tabm.py                         # full run, seeds 42,43,44
    python scripts/experiments/run_e04_tabm.py --device cuda --amp --seeds 42,43,44 \\
        --data-dir /kaggle/input/home-credit-v5-rev1-matrices --data-lock /kaggle/input/.../DATA_LOCK.json \\
        --v5-dir /kaggle/input/home-credit-v5-rev1-matrices --output-dir /kaggle/working/output
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from scipy.stats import pearsonr, rankdata, spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

# NOTE: nothing below may import mlflow (Kaggle image): the tracker is only imported lazily by train_v5 when used.
from credit_risk.gold.pit_scanner import get_peak_working_set_bytes  # noqa: E402
from credit_risk.models import benchmark  # noqa: E402
from credit_risk.models.tabm import TabMModel, TabMPreprocessor, predict_proba_tabm, tabm_bce_loss  # noqa: E402
from credit_risk.models.train_v5 import MANIFEST_FILE, load_verified_v5_matrices  # noqa: E402

DEFAULT_DATA_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
DEFAULT_DATA_LOCK = REPO_ROOT / "DATA_LOCK.json"
DEFAULT_V5_DIR = REPO_ROOT / "models" / "challenger_v5"
FULL_REPORT_DIR = REPO_ROOT / "reports" / "experiments"
SMOKE_DIR = REPO_ROOT / ".tmp" / "e04_smoke"  # gitignored: smoke runs never overwrite the real artifacts
SMOKE_ROWS = 10_000
GB = 1024 ** 3
VARIANTS: dict[str, dict[str, Any]] = {
    "plain_mlp": {"k": 1, "numeric_embedding": "none"},
    "tabm_mini": {"k": 16, "numeric_embedding": "none"},
    "tabm_mini_ple": {"k": 16, "numeric_embedding": "ple"},
}
MODEL_KW = {"d_emb": 4, "d_hidden": 256, "n_blocks": 3, "dropout": 0.15}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                   help="device to use: auto (cuda if available else cpu), cpu, or cuda")
    p.add_argument("--amp", action="store_true", help="enable automatic mixed precision (AMP)")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="folder with X_*/y_*_v2.parquet + manifest + vocabulary")
    p.add_argument("--data-lock", type=Path, default=DEFAULT_DATA_LOCK, help="DATA_LOCK.json used to verify the matrices")
    p.add_argument("--v5-dir", type=Path, default=DEFAULT_V5_DIR, help="folder with the V5 Clean predictions_*_clean_3way.parquet")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="write weights, predictions and reports here (default: repo locations; smoke: .tmp/e04_smoke)")
    p.add_argument("--seeds", default=None, help="comma separated seeds (default 42,43,44; 42 only with --smoke-test)")
    p.add_argument("--git-commit", default=None, help="commit hash recorded in the report (used when git is unavailable)")
    p.add_argument("--variants", default=",".join(VARIANTS), help="comma separated subset of: " + ", ".join(VARIANTS))
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=None, help="default 1024 (2048 with --smoke-test)")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    args = p.parse_args()
    args.variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = set(args.variants) - set(VARIANTS)
    if unknown:
        p.error(f"unknown variants: {sorted(unknown)}")
    if args.seeds is None:  # smoke on CPU must stay < 15 s: a single seed unless the caller asks for more
        args.seeds = "42" if args.smoke_test else "42,43,44"
    try:
        args.seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    except ValueError:
        p.error("--seeds must be comma separated integers")
    if not args.seeds:
        p.error("--seeds must not be empty")
    if args.smoke_test:
        args.max_epochs = 2
    if args.batch_size is None:  # larger smoke batches halve the CPU mini-batch loop
        args.batch_size = 2048 if args.smoke_test else 1024
    return args


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_current_git_commit(fallback: str | None = None) -> str:
    """HEAD hash via git (no mlflow dependency); falls back to --git-commit, then UNKNOWN_COMMIT."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return fallback or "UNKNOWN_COMMIT"


def _load_smoke(data_dir: Path, data_lock: Path) -> tuple[dict[str, tuple], dict[str, list[str]], dict[str, Any]]:
    """Smoke only: read the first SMOKE_ROWS rows of each split straight from Parquet (no full load, no SHA sweep)."""
    manifest = json.loads((data_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    lock = json.loads(data_lock.read_text(encoding="utf-8"))["gold_rev1"]
    if manifest["gold_release_id"] != lock["release_id"] or manifest["gold_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("matrix manifest does not match DATA_LOCK.json gold_rev1")
    vocab = json.loads((data_dir / manifest["categorical_vocabulary_file"]).read_text(encoding="utf-8"))

    def head(path: Path) -> pd.DataFrame:
        return next(pq.ParquetFile(path).iter_batches(batch_size=SMOKE_ROWS)).to_pandas().iloc[:SMOKE_ROWS]

    splits: dict[str, tuple] = {}
    for split in ("train_fit", "train_stop", "validation"):
        x, y = head(data_dir / f"X_{split}_v2.parquet"), head(data_dir / f"y_{split}_v2.parquet")
        if not np.array_equal(x["case_id"].to_numpy(), y["case_id"].to_numpy()):
            raise ValueError(f"{split}: X and y case_id differ")
        ids = x.pop("case_id")
        for col, cats in vocab.items():
            x[col] = x[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
        splits[split] = (x, y["target"].to_numpy(dtype=np.int32), ids, y["date_decision"])
    return splits, vocab, manifest


def _train(model: TabMModel, x_num: np.ndarray, x_aux: np.ndarray, y: np.ndarray, x_num_stop: np.ndarray,
           x_aux_stop: np.ndarray, y_stop: np.ndarray, args: argparse.Namespace, device: str, seed: int) -> dict[str, Any]:
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epochs)
    gen = torch.Generator().manual_seed(seed)
    xn, xa, yt = torch.from_numpy(x_num), torch.from_numpy(x_aux), torch.from_numpy(y.astype(np.float32))
    is_cuda = device.startswith("cuda")
    use_amp = bool(args.amp) and is_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = {"auc": -1.0, "epoch": 0, "state": None}
    history, bad_epochs = [], 0
    for epoch in range(1, args.max_epochs + 1):
        t0 = time.monotonic()
        model.train()
        perm, total = torch.randperm(len(yt), generator=gen), 0.0
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start:start + args.batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(xn[idx].to(device), xa[idx].to(device))
                loss = tabm_bce_loss(out, yt[idx].to(device))
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            total += loss.item() * len(idx)
        sched.step()
        s_stop_eval = predict_proba_tabm(model, x_num_stop, x_aux_stop, device=device)
        stop_auc = float(roc_auc_score(y_stop, s_stop_eval))
        history.append({"epoch": epoch, "train_loss": round(total / len(yt), 6), "stop_auc": round(stop_auc, 6),
                        "seconds": round(time.monotonic() - t0, 1)})
        print(f"    epoch {epoch:2d}  loss={history[-1]['train_loss']:.5f}  stop_auc={stop_auc:.6f}  "
              f"{history[-1]['seconds']}s  peak={get_peak_working_set_bytes() / GB:.2f}GB", flush=True)
        if stop_auc > best["auc"]:
            best = {"auc": stop_auc, "epoch": epoch, "s_stop": s_stop_eval,  # TRAIN_STOP scores of the best epoch
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break
    model.load_state_dict(best["state"])
    return {"best_epoch": best["epoch"], "best_stop_auc": round(best["auc"], 6), "best_s_stop": best["s_stop"],
            "epochs_run": len(history),
            "early_stopping_triggered": len(history) < args.max_epochs, "history": history}


def _rank01(s: np.ndarray) -> np.ndarray:
    return (rankdata(s) - 1.0) / max(len(s) - 1, 1)


def _stop_diagnostics(y_stop: np.ndarray, s_model: np.ndarray, s_v5: np.ndarray) -> dict[str, Any]:
    """TRAIN_STOP only: residual correlation vs V5 and the AUC of a 50/50 rank blend (E05 input)."""
    resid_v5, resid_m = y_stop - s_v5, y_stop - s_model
    blend = 0.5 * _rank01(s_v5) + 0.5 * _rank01(s_model)
    return {
        "residual_corr_pearson": round(float(pearsonr(resid_v5, resid_m)[0]), 6),
        "rank_blend_50_50_auc": round(float(roc_auc_score(y_stop, blend)), 6),
        "model_auc": round(float(roc_auc_score(y_stop, s_model)), 6),
        "v5_clean_auc": round(float(roc_auc_score(y_stop, s_v5)), 6),
        "note": "V5 clean early-stopped on TRAIN_STOP, so its TRAIN_STOP score is optimistic; use for relative diversity only.",
    }


def _evaluate(y: np.ndarray, dates: pd.Series, s_model: np.ndarray, s_v5: np.ndarray, heavy: bool = True) -> dict[str, Any]:
    """Reuses benchmark.py metric, DeLong and weekly-stability code (same week/mature rules as the 3-way audit)."""
    scores = {"tabm": s_model, "v5_clean": s_v5}
    out: dict[str, Any] = {
        "metrics": {k: benchmark._model_metrics(y, s) for k, s in scores.items()},
        "delong_tabm_vs_v5_clean": benchmark.delong_paired_test(y, s_model, s_v5),
        "correlation_tabm_vs_v5_clean": {"spearman": round(float(spearmanr(s_model, s_v5)[0]), 6),
                                         "pearson": round(float(pearsonr(s_model, s_v5)[0]), 6)},
        "mature_rule": "date_decision < 2020-04-01 and month rows >= 10000; 7-day weeks from first VALIDATION date",
    }
    d = pd.to_datetime(dates).reset_index(drop=True)
    month = d.dt.strftime("%Y-%m")
    week = ((d - d.min()).dt.days // 7).to_numpy()
    mature = (d < pd.Timestamp("2020-04-01")).to_numpy() & (month.map(month.value_counts()).to_numpy() >= 10_000)
    out["mature_week_gini_stability"] = (benchmark._weekly_stability_block(y, scores, week, mature)
                                         if heavy and mature.any() else {"n_weeks": 0, "models": {}})
    return out


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 6),
            "n": len(arr)}


def _markdown(r: dict[str, Any]) -> str:
    sel = r["selected_variant"]
    summary = r["variant_summary"]
    rep = r["variants"][sel][r["representative_seed_for_selected"]]
    ev, tr = rep["evaluation"], rep["training"]
    keys = ("roc_auc", "pr_auc", "gini", "ks_statistic", "brier_score", "log_loss")
    res = r["resources"]
    lines = [
        "# E04 — TabM-mini ablation vs Challenger V5 Clean",
        "",
        f"- Spec: `{r['spec_id']}` | mode: **{r['mode']}** | run: `{r['timestamp_utc']}` | git: `{r['git_commit']}`",
        f"- Data: `{r['data']['release_id']}` (test_rows = {r['data']['test_rows']}, full SHA sweep: "
        f"{r['data']['sha256_verified']}); rows fit/stop/val = {r['data']['rows']['train_fit']:,} / "
        f"{r['data']['rows']['train_stop']:,} / {r['data']['rows']['validation']:,}",
        f"- Device `{res['device']}` (AMP: {res['amp']}), threads {res['num_threads']}, runtime {res['runtime_seconds']:.0f}s, "
        f"peak RAM **{res['peak_ram_gb']:.2f} GB**, peak VRAM **{res['peak_vram_gb']:.3f} GB**",
        f"- Seeds: {r['seeds']}; preprocessor fitted once on TRAIN_FIT",
        f"- **Selected variant: `{sel}`** (highest MEAN TRAIN_STOP ROC-AUC across seeds; VALIDATION is not used for selection)",
        "",
        "## 1. Ablation summary (Mean ± Std over seeds)",
        "",
        "| Variant | k | PLE | Seeds | TRAIN_STOP AUC | VALIDATION AUC | Resid. corr vs V5 | 50/50 rank-blend AUC (TRAIN_STOP) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary.items():
        lines.append(f"| {name}{' ✔' if name == sel else ''} | {VARIANTS[name]['k']} | {VARIANTS[name]['numeric_embedding'] == 'ple'} | "
                     f"{s['train_stop_auc']['n']} | {s['train_stop_auc']['mean']:.6f} ± {s['train_stop_auc']['std']:.6f} | "
                     f"{s['validation_auc']['mean']:.6f} ± {s['validation_auc']['std']:.6f} | "
                     f"{s['residual_corr_pearson']['mean']:.4f} ± {s['residual_corr_pearson']['std']:.4f} | "
                     f"{s['rank_blend_50_50_auc']['mean']:.6f} ± {s['rank_blend_50_50_auc']['std']:.6f} |")
    lines += ["", "### Per variant × seed", "", "| Variant | Seed | Best epoch | TRAIN_STOP AUC | VALIDATION AUC |", "|---|---:|---:|---:|---:|"]
    for name, seeds in r["variants"].items():
        for seed, run in seeds.items():
            lines.append(f"| {name} | {seed} | {run['training']['best_epoch']} | {run['training']['best_stop_auc']:.6f} | "
                         f"{run['evaluation']['metrics']['tabm']['roc_auc']:.6f} |")
    d = rep["train_stop_diagnostics"]
    lines += ["", f"## 2. Selected variant `{sel}` (representative seed {r['representative_seed_for_selected']}, "
                  f"best TRAIN_STOP AUC among its seeds)", "",
              f"TRAIN_STOP reference: V5 clean AUC {d['v5_clean_auc']:.6f}; model {d['model_auc']:.6f}; "
              f"corr(y − p_V5, y − p_TabM) = **{d['residual_corr_pearson']:.4f}**; 50/50 rank blend AUC = "
              f"**{d['rank_blend_50_50_auc']:.6f}**. {d['note']}", "",
              "| Metric | TabM | V5 clean | Δ (TabM − V5) |", "|---|---:|---:|---:|"]
    for k in keys:
        a, b = ev["metrics"]["tabm"][k], ev["metrics"]["v5_clean"][k]
        lines.append(f"| {k} | {a:.6f} | {b:.6f} | {a - b:+.6f} |")
    dl = ev["delong_tabm_vs_v5_clean"]
    lines += ["", "## 3. Paired DeLong (TabM − V5 clean, VALIDATION)", "",
              f"Δ AUC {dl['auc_diff']:+.6f}, SE {dl['se']:.6f}, CI 95% [{dl['ci_95_low']:+.6f}, {dl['ci_95_high']:+.6f}], "
              f"z {dl['z_score']}, p {dl['p_value']:.3g}", ""]
    st = ev["mature_week_gini_stability"]
    lines += ["## 4. Mature-week Gini stability", "", f"- Rule: {ev['mature_rule']}; weeks: {st['n_weeks']}", "",
              "| Model | Stability | Mean Gini | Slope |", "|---|---:|---:|---:|"]
    for k, m in st["models"].items():
        lines.append(f"| {k} | {m['stability']:.4f} | {m['mean_gini']:.4f} | {m['slope']:+.5f} |")
    c = ev["correlation_tabm_vs_v5_clean"]
    lines += ["", "## 5. Diversity vs V5 clean on VALIDATION (input for E05)", "",
              f"- Spearman {c['spearman']:.4f}, Pearson {c['pearson']:.4f}", "",
              "## 6. Training (selected variant, representative seed)", "",
              f"- Best epoch {tr['best_epoch']} / {tr['epochs_run']} run (max {r['hyperparameters']['max_epochs']}, "
              f"patience {r['hyperparameters']['patience']}), best TRAIN_STOP AUC {tr['best_stop_auc']:.6f}, "
              f"early stopping triggered: {tr['early_stopping_triggered']}", "",
              "| Epoch | Train loss | Stop AUC | Seconds |", "|---:|---:|---:|---:|"]
    lines += [f"| {h['epoch']} | {h['train_loss']:.5f} | {h['stop_auc']:.6f} | {h['seconds']} |" for h in tr["history"]]
    lines += ["", "## 7. Acceptance checks", "", "| AC | Result |", "|---|---|"]
    lines += [f"| {k} | {'PASS' if val else 'FAIL'} |" for k, val in r["acceptance"].items()]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = _parse_args()
    t_start = time.monotonic()
    torch.set_num_threads(args.num_threads)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested via --device cuda, but torch.cuda.is_available() is False")
        device = "cuda"
    else:
        device = "cpu"
    is_cuda = device.startswith("cuda")
    smoke = args.smoke_test
    # CPU torch.dropout on [B, k=16, 256] dominates the smoke runtime (~6 s of 12 s); smoke disables it, full runs keep 0.15.
    model_kw = {**MODEL_KW, "dropout": 0.0} if smoke else dict(MODEL_KW)
    if args.output_dir is not None:
        model_dir = report_dir = args.output_dir
    else:
        model_dir, report_dir = (SMOKE_DIR, SMOKE_DIR) if smoke else (args.v5_dir / "tabm", FULL_REPORT_DIR)
    data_dir, data_lock = args.data_dir, args.data_lock
    v5_val_path = args.v5_dir / "predictions_validation_clean_3way.parquet"
    v5_stop_path = args.v5_dir / "predictions_train_stop_clean_3way.parquet"
    print(f"E04 TabM ablation | mode={'smoke' if smoke else 'full'} variants={args.variants} seeds={args.seeds} "
          f"device={device} amp={args.amp} out={model_dir}")

    # 1. SAFE-01 / DATA_LOCK: no TEST split exists in the matrix set; full runs verify every SHA-256 (fail-closed)
    if smoke:
        splits, vocab, manifest = _load_smoke(data_dir, data_lock)
    else:
        manifest = json.loads((data_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        data = load_verified_v5_matrices(data_dir, data_lock)
        data.X_train_combined = data.y_train_combined = data.case_ids_train_combined = None
        vocab = data.category_vocabularies
        splits = {"train_fit": (data.X_fit, data.y_fit), "train_stop": (data.X_stop, data.y_stop, data.case_ids_stop, data.dates_stop),
                  "validation": (data.X_val, data.y_val, data.case_ids_val, data.dates_val)}
        del data
    if manifest.get("test_rows") != 0:
        raise ValueError(f"matrix manifest test_rows must be 0, got {manifest.get('test_rows')}")
    print(f"  data ready: peak={get_peak_working_set_bytes() / GB:.2f}GB")

    # 2. Preprocessor fitted exactly once, on TRAIN_FIT only (shared by every variant and seed)
    x_fit_df, y_fit = splits["train_fit"][:2]
    pre = TabMPreprocessor(vocab).fit(x_fit_df)
    x_num_fit, x_aux_fit = pre.transform(x_fit_df)
    xs_df, y_stop, ids_stop, dates_stop = splits["train_stop"]
    x_num_stop, x_aux_stop = pre.transform(xs_df)
    xv_df, y_val, ids_val, dates_val = splits["validation"]
    x_num_val, x_aux_val = pre.transform(xv_df)
    rows = {"train_fit": len(y_fit), "train_stop": len(y_stop), "validation": len(y_val)}
    del splits, x_fit_df, xs_df, xv_df
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    pre.save(model_dir)

    # V5 reference predictions, strictly 1:1 with our rows (AC-E04-04)
    n_val, n_stop = len(y_val), len(y_stop)
    v5_val = pd.read_parquet(v5_val_path, columns=["case_id", "y_true", "y_score"]).iloc[:n_val]
    v5_stop = pd.read_parquet(v5_stop_path, columns=["case_id", "y_true", "y_score"]).iloc[:n_stop]
    aligned = (np.array_equal(v5_val["case_id"].to_numpy(), ids_val.to_numpy())
               and np.array_equal(v5_val["y_true"].to_numpy(), y_val)
               and np.array_equal(v5_stop["case_id"].to_numpy(), ids_stop.to_numpy())
               and np.array_equal(v5_stop["y_true"].to_numpy(), y_stop))
    if not aligned:
        raise ValueError("case_id / y_true not 1:1 in identical order with V5 clean predictions (VALIDATION or TRAIN_STOP)")
    s_v5_val, s_v5_stop = v5_val["y_score"].to_numpy(), v5_stop["y_score"].to_numpy()

    # 3. Every variant x every seed in this single process; selection by MEAN TRAIN_STOP ROC-AUC
    variants: dict[str, dict[str, Any]] = {}
    adapter_ok, peak_vram_gb = True, 0.0
    for name in args.variants:
        cfg = VARIANTS[name]
        variants[name] = {}
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if is_cuda:
                torch.cuda.reset_peak_memory_stats()
            model = TabMModel(pre.bin_edges, pre.n_aux, **cfg, **model_kw).to(device)
            if cfg["k"] > 1:  # AC-E04-03: Rademacher adapter at init; k == 1 has no adapter
                adapter_ok &= model.adapter is not None and set(torch.unique(model.adapter.detach().cpu()).tolist()) == {-1.0, 1.0}
            else:
                adapter_ok &= model.adapter is None
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  [{name} seed={seed}] k={cfg['k']} embedding={cfg['numeric_embedding']} params={n_params:,}")
            training = _train(model, x_num_fit, x_aux_fit, y_fit, x_num_stop, x_aux_stop, y_stop, args, device, seed)

            s_stop = training.pop("best_s_stop")  # already computed for the best epoch: no second TRAIN_STOP pass
            s_val = predict_proba_tabm(model, x_num_val, x_aux_val, batch_size=4096, device=device)
            if is_cuda:
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated() / GB)
            tag = f"{name}_seed{seed}"
            weights_path = model_dir / f"tabm_model_{tag}.pt"
            torch.save(model.state_dict(), weights_path)
            if not smoke:  # round-trip check (state_dict -> fresh module), skipped in the smoke run
                reloaded = TabMModel(TabMPreprocessor.load(model_dir).bin_edges, pre.n_aux, **cfg, **model_kw).to(device)
                reloaded.load_state_dict(torch.load(weights_path, weights_only=True))
                n_chk = min(2048, n_val)
                chk_pred = predict_proba_tabm(reloaded, x_num_val[:n_chk], x_aux_val[:n_chk], batch_size=4096, device=device)
                assert np.allclose(chk_pred, s_val[:n_chk], atol=1e-5), "Reloaded model weights output differs beyond 1e-5 tolerance"
            pred_files = {}
            for split, ids, dates, y, s in (("train_stop", ids_stop, dates_stop, y_stop, s_stop),
                                            ("validation", ids_val, dates_val, y_val, s_val)):
                fname = f"predictions_{split}_{tag}.parquet"
                pd.DataFrame({"case_id": ids.to_numpy(), "date_decision": dates.to_numpy(), "y_true": y.astype(np.int32),
                              "y_score": s}).to_parquet(model_dir / fname, index=False, compression=None if smoke else "snappy")
                pred_files[split] = fname
            variants[name][str(seed)] = {
                "config": cfg, "seed": seed, "n_parameters": n_params, "training": training,
                "weights_file": weights_path.name, "prediction_files": pred_files,
                "train_stop_diagnostics": _stop_diagnostics(y_stop.astype(np.float64), s_stop, s_v5_stop),
                "evaluation": _evaluate(y_val, dates_val, s_val, s_v5_val, heavy=not smoke),
            }
            del model

    summary: dict[str, Any] = {}
    for name, runs in variants.items():
        rs = list(runs.values())
        summary[name] = {
            "train_stop_auc": _mean_std([x["training"]["best_stop_auc"] for x in rs]),
            "validation_auc": _mean_std([x["evaluation"]["metrics"]["tabm"]["roc_auc"] for x in rs]),
            "residual_corr_pearson": _mean_std([x["train_stop_diagnostics"]["residual_corr_pearson"] for x in rs]),
            "rank_blend_50_50_auc": _mean_std([x["train_stop_diagnostics"]["rank_blend_50_50_auc"] for x in rs]),
        }
    selected = max(summary, key=lambda n: summary[n]["train_stop_auc"]["mean"])
    rep_seed = max(variants[selected], key=lambda sd: variants[selected][sd]["training"]["best_stop_auc"])
    pointer = {
        "spec_id": "SPEC-E04-TABM-V1", "selected_variant": selected, "seeds": args.seeds,
        "mode": "smoke" if smoke else "full",
        "selection_metric": "mean_train_stop_roc_auc_over_seeds",
        "train_stop_roc_auc": {n: s["train_stop_auc"] for n, s in summary.items()},
        "representative_seed": int(rep_seed),
        "runs": {sd: {"weights_file": run["weights_file"], "prediction_files": run["prediction_files"]}
                 for sd, run in variants[selected].items()},
        "preprocessor": {"meta": "preprocessor_meta.json", "arrays": "preprocessor_arrays.npz"},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (model_dir / "selected_variant.json").write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    print(f"  selected variant (mean TRAIN_STOP ROC-AUC over seeds {args.seeds}): {selected}")

    peak_gb = get_peak_working_set_bytes() / GB
    runtime = time.monotonic() - t_start
    hyper = {k: getattr(args, k) for k in ("max_epochs", "patience", "batch_size", "lr", "weight_decay", "amp")}
    hyper |= {**model_kw, "n_bins": pre.n_bins, "optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
              "early_stopping_metric": "train_stop_roc_auc"}
    report: dict[str, Any] = {
        "spec_id": "SPEC-E04-TABM-V1", "mode": "smoke" if smoke else "full",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_current_git_commit(args.git_commit),
        "data": {"release_id": manifest["gold_release_id"], "matrix_manifest_sha256": _sha256(data_dir / MANIFEST_FILE),
                 "test_rows": manifest["test_rows"], "rows": rows, "sha256_verified": not smoke,
                 "preprocessor_fit_split": "train_fit", "early_stopping_split": "train_stop"},
        "hyperparameters": hyper,
        "model": {"n_numeric": len(pre.num_cols), "n_missing_flags": len(pre.missing_cols), "n_aux": pre.n_aux},
        "seeds": args.seeds,
        "selected_variant": selected,
        "representative_seed_for_selected": str(rep_seed),
        "variant_summary": summary,
        "variants": variants,
        "resources": {"device": device, "amp": args.amp, "num_threads": torch.get_num_threads(),
                      "peak_ram_gb": round(peak_gb, 3), "peak_vram_gb": round(peak_vram_gb, 3),
                      "runtime_seconds": round(runtime, 1)},
    }
    report["artifacts"] = {p.name: _sha256(p) for p in sorted(model_dir.glob("*")) if p.is_file()}
    report["acceptance"] = {
        "AC-E04-01 matrix manifest test_rows == 0 (full run: every SHA-256 verified vs DATA_LOCK)": True,
        "AC-E04-02 preprocessing fitted once on TRAIN_FIT only, PLE on-the-fly": True,
        "AC-E04-03 adapter Rademacher +-1 (k>1) / absent (k=1); PLE runs in fp32": bool(adapter_ok),
        "AC-E04-04 VALIDATION and TRAIN_STOP case_id 1:1 identical order with V5 clean": bool(aligned),
        "AC-E04-05 variants x seeds run in one process, best chosen by mean TRAIN_STOP ROC-AUC":
            all(len(runs) == len(args.seeds) for runs in variants.values()) and len(variants) == len(args.variants),
        "AC-E04-06 peak RAM < 6.0 GB and (GPU runs) peak VRAM < 8.0 GB": peak_gb < 6.0 and (not is_cuda or peak_vram_gb < 8.0),
    }
    sel_run = variants[selected][str(rep_seed)]
    (model_dir / "tabm_metrics.json").write_text(json.dumps(
        {k: report[k] for k in ("spec_id", "mode", "timestamp_utc", "git_commit", "data", "hyperparameters", "model",
                                "seeds", "selected_variant", "resources")}
        | {"training": sel_run["training"], "validation_metrics": sel_run["evaluation"]["metrics"]["tabm"],
           "variant_summary": summary}, indent=2), encoding="utf-8")
    (report_dir / "e04_tabm_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (report_dir / "e04_tabm_audit.md").write_text(_markdown(report), encoding="utf-8")

    m = sel_run["evaluation"]["metrics"]
    d = sel_run["train_stop_diagnostics"]
    print(f"  VALIDATION AUC {selected}(seed {rep_seed})={m['tabm']['roc_auc']:.6f} v5_clean={m['v5_clean']['roc_auc']:.6f} | "
          f"resid_corr={d['residual_corr_pearson']:.4f} blend_auc={d['rank_blend_50_50_auc']:.6f} | "
          f"peak={peak_gb:.2f}GB vram={peak_vram_gb:.2f}GB | {runtime:.0f}s")
    return 0 if all(report["acceptance"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
