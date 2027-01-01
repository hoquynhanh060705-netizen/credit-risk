"""DEC-EXP-028: Automated Kaggle GPU (T4/P100) Runner for Multi-Representation Credit Risk Modeling.

Supports:
  - Per-model checkpointing & `--resume` (`models/<ID>/checkpoint_done.json` + `resource_benchmark.json`).
  - Strictly causal 3-fold Expanding-Window Temporal OOF (`embargo_days=30` + explicit Label-Lag disclosure).
  - Per-fold `inner_train`-only preprocessing (scalers, PLE edges, medians, AND categorical vocabularies).
  - 3-Level Fairness Reporting (Algorithm-level, Representation-level, Pipeline-level) + 7-pair DeLong+Holm.
  - 100% Zero-Pickle artifacts (`.npz` allow_pickle=False + JSON + parquet; 0 `.pkl`, 0 `.pt`/`.pth`).
  - Auto-handles Kaggle's auto-extraction of `credit_risk_src.zip` cleanly.

Governance: `POST-LOCKBOX EXPLORATORY` | `pit_certification: NONE` | `promotion: NONE` | `test_rows: 0`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import platform
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

DEC_ID = "DEC-EXP-028"
EXPERIMENT_LABEL = "POST-LOCKBOX EXPLORATORY"
ALL_STAGE_MODELS = ("E27-D-OOF", "E28-A", "E28-B", "E28-C", "E28-D", "E28-E", "E28-F")
PROB_MIN, PROB_MAX = 1e-6, 1.0 - 1e-6
GB = 1024 ** 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_repo_package(e28_dir: Path, work_dir: Path) -> str:
    """Support zip, Kaggle auto-extracted `credit_risk/` directory, or local repo `src/`."""
    zip_path = e28_dir / "credit_risk_src.zip"
    if zip_path.is_file():
        extract_dir = work_dir / "_repo_src"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        if str(extract_dir) not in sys.path:
            sys.path.insert(0, str(extract_dir))
        return f"zip:{zip_path.name}"
    extracted = sorted(e28_dir.rglob("credit_risk/__init__.py"))
    if extracted:
        parent = extracted[0].parent.parent
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
        return f"extracted:{parent}"
    local_src = Path(__file__).resolve().parents[2] / "src"
    if local_src.is_dir():
        if str(local_src) not in sys.path:
            sys.path.insert(0, str(local_src))
        return f"local:{local_src}"
    raise FileNotFoundError("Could not locate credit_risk package (zip, extracted dir, or local src/).")


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ece10(y: np.ndarray, p: np.ndarray) -> float:
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 11)))
    ece = 0.0
    for i in range(len(edges) - 1):
        m = (p >= edges[i]) & (p <= edges[i + 1] if i == len(edges) - 2 else p < edges[i + 1])
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def compute_ks(y: np.ndarray, p: np.ndarray) -> float:
    return float(stats.ks_2samp(p[y == 1], p[y == 0]).statistic)


def compute_psi_numeric(base: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    b_fin = base[np.isfinite(base)]
    c_fin = cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(b_fin, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b_cnt = np.append(np.histogram(b_fin, bins=edges)[0].astype(np.float64), float(np.sum(~np.isfinite(base))))
    c_cnt = np.append(np.histogram(c_fin, bins=edges)[0].astype(np.float64), float(np.sum(~np.isfinite(cur))))
    p = np.maximum(b_cnt / max(1.0, b_cnt.sum()), 1e-4)
    p /= p.sum()
    q = np.maximum(c_cnt / max(1.0, c_cnt.sum()), 1e-4)
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def delong_paired(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict[str, float]:
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return {"auc_1": float("nan"), "auc_2": float("nan"), "auc_diff": 0.0, "z_score": 0.0, "p_value": 1.0}
    preds = np.vstack([s1, s2])
    tx = np.vstack([stats.rankdata(preds[i, pos], method="average") for i in range(2)])
    ty = np.vstack([stats.rankdata(preds[i, neg], method="average") for i in range(2)])
    tz = np.vstack([stats.rankdata(preds[i], method="average") for i in range(2)])
    aucs = (tz[:, pos].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)
    v01 = (tz[:, pos] - tx) / n
    v10 = 1.0 - (tz[:, neg] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = float(aucs[0] - aucs[1])
    var = max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 1e-18)
    z = diff / math.sqrt(var)
    return {
        "auc_1": round(float(aucs[0]), 6),
        "auc_2": round(float(aucs[1]), 6),
        "auc_diff": round(diff, 6),
        "z_score": round(z, 4),
        "p_value": float(2.0 * stats.norm.sf(abs(z))),
    }


def holm_bonferroni(pvals: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        out[k] = {"p_raw": p, "p_adj": adj, "reject_alpha_0_05": bool(adj < alpha)}
    return out


def compute_src_tree_sha256(pkg_dir: Path) -> str:
    """Deterministic SHA-256 over all `.py` files under a `credit_risk/` directory."""
    entries: list[list[str]] = []
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(pkg_dir.parent).as_posix()
        entries.append([rel, sha256_file(p)])
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_dataset_manifest(ds_dir: Path, *, allow_extracted_zip: bool = True) -> dict[str, Any]:
    m = json.loads((ds_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if m.get("test_rows") != 0:
        raise PermissionError(f"SAFE-01 violation in {ds_dir}: test_rows={m.get('test_rows')}")
    for fname, meta in m["files"].items():
        fp = ds_dir / fname
        if fname == "credit_risk_src.zip" and allow_extracted_zip and not fp.is_file():
            inits = sorted(ds_dir.rglob("credit_risk/__init__.py"))
            if inits:
                exp_tree_sha = m.get("hashes", {}).get("src_tree_sha256")
                if exp_tree_sha is not None:
                    actual_tree_sha = compute_src_tree_sha256(inits[0].parent)
                    if actual_tree_sha != exp_tree_sha:
                        raise ValueError(
                            f"Extracted credit_risk/ source tree SHA-256 mismatch in {ds_dir}: "
                            f"expected={exp_tree_sha}, actual={actual_tree_sha}"
                        )
                continue
        if not fp.is_file() or sha256_file(fp) != meta["sha256"]:
            raise ValueError(f"SHA-256 verification failed for {ds_dir / fname}")
    return m


def evaluate_predictions(
    y_val: np.ndarray,
    cal_val: np.ndarray,
    cal_stop: np.ndarray,
    val_meta: pd.DataFrame,
    *,
    matched_n: int,
    comparison_level: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    order = np.argsort(cal_val, kind="mergesort")
    m_cnt = min(matched_n, len(y_val))
    m_bad = int(y_val[order[:m_cnt]].sum())

    no_hist = (
        (val_meta["k_prev_kept"].to_numpy() == 0)
        & (val_meta["k_monthly_kept"].to_numpy() == 0)
        & (val_meta["k_contract_kept"].to_numpy() == 0)
    )
    no_graph = (val_meta["k_prev_kept"].to_numpy() == 0) & (val_meta["k_contract_kept"].to_numpy() == 0)

    def _sub_auc(mask: np.ndarray) -> float | None:
        if int(mask.sum()) == 0 or len(np.unique(y_val[mask])) < 2:
            return None
        return round(float(roc_auc_score(y_val[mask], cal_val[mask])), 6)

    out = {
        "comparison_level": comparison_level,
        "val_roc_auc": round(float(roc_auc_score(y_val, cal_val)), 6),
        "val_ap_pr_auc": round(float(average_precision_score(y_val, cal_val)), 6),
        "val_ks": round(compute_ks(y_val, cal_val), 6),
        "val_ece10": round(compute_ece10(y_val, cal_val), 6),
        "val_brier": round(float(brier_score_loss(y_val, cal_val)), 6),
        "val_logloss": round(float(log_loss(y_val, cal_val)), 6),
        "score_psi_stop_to_val": round(compute_psi_numeric(cal_stop, cal_val), 6),
        "matched_coverage_134828": {
            "n": m_cnt,
            "bad_rate": round(m_bad / m_cnt, 6),
            "wilson95": wilson_ci(m_bad, m_cnt),
            "cutoff_pd": round(float(cal_val[order[m_cnt - 1]]), 6),
        },
        "subgroups": {
            "no_history_total_n": int(no_hist.sum()),
            "no_history_total_auc": _sub_auc(no_hist),
            "no_graph_neighbors_n": int(no_graph.sum()),
            "no_graph_neighbors_auc": _sub_auc(no_graph),
        },
        "whatif_monotonic_guarantee": "NOT_GUARANTEED_RESEARCH_MODEL",
    }
    if extra:
        out.update(extra)
    return out


def build_e27_d_oof_lgb_params(monotone_vec: Sequence[int], *, fast_smoke: bool = False) -> dict[str, Any]:
    """Exact LightGBM hyperparameters matching frozen `E27-D` (`monotone_constraints_method='basic'`)."""
    return {
        "n_estimators": 30 if fast_smoke else 400,
        "learning_rate": 0.04,
        "num_leaves": 15 if fast_smoke else 45,
        "min_child_samples": 10 if fast_smoke else 200,
        "random_state": 42,
        "n_jobs": 2,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "colsample_bytree": 0.8825,
        "subsample": 0.7816,
        "subsample_freq": 1,
        "reg_alpha": 0.1 if fast_smoke else 5.08904,
        "reg_lambda": 0.81113,
        "monotone_constraints": list(monotone_vec),
        "monotone_constraints_method": "basic",
    }


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _compute_config_signature(
    model_id: str,
    *,
    fast_smoke: bool,
    embargo_days: int,
    seeds: Sequence[int],
    e27_hashes: Mapping[str, Any],
    e28_hashes: Mapping[str, Any],
    runner_sha: str,
) -> str:
    payload = {
        "model_id": model_id,
        "fast_smoke": bool(fast_smoke),
        "embargo_days": int(embargo_days),
        "seeds": [int(s) for s in seeds],
        "e27_hashes": dict(e27_hashes),
        "e28_hashes": dict(e28_hashes),
        "runner_sha256": runner_sha,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _checkpoint_ok(model_dir: Path, expected_config_sig: str) -> bool:
    cp = model_dir / "checkpoint_done.json"
    if not cp.is_file():
        return False
    try:
        meta = json.loads(cp.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(meta, dict) or meta.get("config_signature") != expected_config_sig:
        return False
    files = meta.get("files")
    if not isinstance(files, dict) or not files:
        return False
    for fname, expected_sha in files.items():
        fp = model_dir / fname
        if not fp.is_file() or sha256_file(fp) != expected_sha:
            return False
    return True


def _write_checkpoint(
    model_dir: Path,
    benchmark: Mapping[str, Any],
    config_signature: str,
    extra: Mapping[str, Any] | None = None,
) -> None:
    # Write resource_benchmark.json FIRST atomically so its fresh SHA-256 is captured in checkpoint_done.json
    _atomic_write_text(model_dir / "resource_benchmark.json", json.dumps(dict(benchmark), indent=2) + "\n")
    files = {
        fp.relative_to(model_dir).as_posix(): sha256_file(fp)
        for fp in sorted(model_dir.rglob("*"))
        if fp.is_file() and fp.name != "checkpoint_done.json" and not fp.name.endswith(".tmp")
    }
    payload = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_signature": config_signature,
        "benchmark": dict(benchmark),
        "files": files,
        **(dict(extra) if extra else {}),
    }
    _atomic_write_text(model_dir / "checkpoint_done.json", json.dumps(payload, indent=2) + "\n")


def _fit_torch_loop(
    model: torch.nn.Module,
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_train_all: np.ndarray,
    y_val_all: np.ndarray,
    make_batch_fn: Any,
    loss_fn: Any,
    predict_val_fn: Any,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
    use_amp: bool,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    set_all_seeds(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    rng = np.random.default_rng(seed)

    best_loss = float("inf")
    best_epoch = 0
    best_sd = copy.deepcopy(model.state_dict())
    stale = 0
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_idx)
        tr_loss_sum, tr_n = 0.0, 0
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s:s + batch_size]
            batch = make_batch_fn(b_idx, device)
            yb = torch.from_numpy(y_train_all[b_idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                loss = loss_fn(model, batch, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss_sum += float(loss.item()) * len(b_idx)
            tr_n += len(b_idx)
        sched.step()

        val_probs = predict_val_fn(model, val_idx, device)
        val_ll = float(log_loss(y_val_all[val_idx], np.clip(val_probs, PROB_MIN, PROB_MAX)))
        val_auc = float(roc_auc_score(y_val_all[val_idx], val_probs)) if len(np.unique(y_val_all[val_idx])) > 1 else float("nan")
        history.append({"epoch": ep, "train_loss": round(tr_loss_sum / max(1, tr_n), 6), "val_logloss": round(val_ll, 6), "val_auc": round(val_auc, 6)})
        if val_ll < best_loss - 1e-6:
            best_loss = val_ll
            best_epoch = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_sd)
    return model, {"best_epoch": best_epoch, "best_val_logloss": round(best_loss, 6), "epochs_run": len(history), "history": history}


def main() -> int:
    parser = argparse.ArgumentParser(description="DEC-EXP-028 Multi-Representation Kaggle GPU Runner")
    parser.add_argument("--e27-dataset-dir", type=Path, required=True)
    parser.add_argument("--e28-dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", type=str, default=",".join(ALL_STAGE_MODELS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--tabm-seeds", type=str, default="42,43,44")
    parser.add_argument("--neural-seeds", type=str, default="42")
    parser.add_argument("--embargo-days", type=int, default=30)
    parser.add_argument("--fast-smoke", action="store_true", help="Ultra-fast small-epoch mode for unit smoke tests only")
    args = parser.parse_args()

    t_global = time.monotonic()
    e27_dir = args.e27_dataset_dir.resolve()
    e28_dir = args.e28_dataset_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bootstrap_repo_package(e28_dir, out_dir)

    from credit_risk.features.pit_v2_contract import (  # noqa: E402
        E27_D_COLUMNS,
        E27_D_CONTRACTS,
        MATCHED_COVERAGE_APPROVED_COUNT,
        get_e27_monotone_constraints,
    )
    from credit_risk.features.representation_contracts import (  # noqa: E402
        PREREGISTERED_E28_DELONG_PAIRS,
    )
    from credit_risk.models.calibration import ProbabilityCalibrator, _safe_logit  # noqa: E402
    from credit_risk.models.ensemble import MultiFamilyEnsemble  # noqa: E402
    from credit_risk.models.multi_rep import (  # noqa: E402
        AttentionDeepSetsModel,
        CaseAnchorPreprocessor,
        ContractSetPreprocessor,
        DualStreamGRUModel,
        HeteroEgoGNN2Hop,
        LABEL_LAG_DISCLOSURE,
        LinearCreditModel,
        LinearTabularPreprocessor,
        PaymentMonthPreprocessor,
        SequenceStreamPreprocessor,
        build_contract_set_store,
        build_dual_sequence_store,
        build_expanding_temporal_oof_folds,
        build_hetero_2hop_graph_store,
        dual_gru_loss,
        fit_fold_vocabulary,
        hetero_2hop_loss,
        make_dual_seq_batch,
        make_hetero_2hop_batch,
        make_set_batch,
        predict_deepsets,
        predict_dual_gru,
        predict_hetero_2hop,
        save_state_dict_npz,
    )
    from credit_risk.models.tabm import TabMModel, TabMPreprocessor, predict_proba_tabm, tabm_bce_loss  # noqa: E402

    dev = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    use_amp = dev.type == "cuda"
    proc = psutil.Process()

    def _bench_snapshot(t_start: float, n_params: int = 0) -> dict[str, Any]:
        vram_gb = float(torch.cuda.max_memory_allocated(dev) / GB) if dev.type == "cuda" else 0.0
        return {
            "runtime_sec": round(time.monotonic() - t_start, 2),
            "peak_ram_gb": round(proc.memory_info().rss / GB, 3),
            "peak_vram_gb": round(vram_gb, 3),
            "device": str(dev),
            "n_params": int(n_params),
        }

    # 1. Fail-closed manifest verification of BOTH datasets
    e27_manifest = verify_dataset_manifest(e27_dir, allow_extracted_zip=True)
    e28_manifest = verify_dataset_manifest(e28_dir, allow_extracted_zip=True)
    runner_sha = sha256_file(Path(__file__))
    selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    tabm_seeds = [int(s) for s in args.tabm_seeds.split(",") if s.strip()]
    neural_seeds = [int(s) for s in args.neural_seeds.split(",") if s.strip()]
    if args.fast_smoke:
        tabm_seeds = [42]
        neural_seeds = [42]

    def _sig(mid: str, seeds: Sequence[int]) -> str:
        return _compute_config_signature(
            mid,
            fast_smoke=args.fast_smoke,
            embargo_days=args.embargo_days,
            seeds=seeds,
            e27_hashes=e27_manifest.get("hashes", {}),
            e28_hashes=e28_manifest.get("hashes", {}),
            runner_sha=runner_sha,
        )

    # 2. Load Tabular E27-D (199 cols) & targets + rep_case_meta
    cat_cols = sorted(c.name for c in E27_D_CONTRACTS if c.dtype == "category")
    num_cols = [c for c in E27_D_COLUMNS if c not in set(cat_cols)]
    tab_load_cols = ["case_id", *E27_D_COLUMNS]

    x_fit = pd.read_parquet(e27_dir / "X_train_fit_exp027.parquet", columns=tab_load_cols)
    y_fit_df = pd.read_parquet(e27_dir / "y_train_fit_exp027.parquet")
    x_stop = pd.read_parquet(e27_dir / "X_train_stop_exp027.parquet", columns=tab_load_cols)
    y_stop_df = pd.read_parquet(e27_dir / "y_train_stop_exp027.parquet")
    x_val = pd.read_parquet(e27_dir / "X_validation_exp027.parquet", columns=tab_load_cols)
    y_val_df = pd.read_parquet(e27_dir / "y_validation_exp027.parquet")

    fit_ids = y_fit_df["case_id"].to_numpy(dtype=np.int64)
    stop_ids = y_stop_df["case_id"].to_numpy(dtype=np.int64)
    val_ids = y_val_df["case_id"].to_numpy(dtype=np.int64)
    y_fit = y_fit_df["target"].to_numpy(dtype=np.int32)
    y_stop = y_stop_df["target"].to_numpy(dtype=np.int32)
    y_val = y_val_df["target"].to_numpy(dtype=np.int32)

    meta_all = pd.read_parquet(e28_dir / "rep_case_meta_pit_v2.parquet").set_index("case_id")
    fit_meta = meta_all.loc[fit_ids].reset_index()
    stop_meta = meta_all.loc[stop_ids].reset_index()
    val_meta = meta_all.loc[val_ids].reset_index()
    del meta_all

    # 3. Build strictly causal 3-fold Expanding-Window Temporal OOF with 30-day embargo
    folds = build_expanding_temporal_oof_folds(y_fit_df["date_decision"], embargo_days=args.embargo_days)
    oof_union_idx = np.sort(np.concatenate([f.oof_idx for f in folds]))
    oof_union_ids = fit_ids[oof_union_idx]
    y_oof_union = y_fit[oof_union_idx]

    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    fold_summary = [
        {
            "fold_id": f.fold_id,
            "inner_train_n": int(len(f.inner_train_idx)),
            "inner_val_n": int(len(f.inner_val_idx)),
            "embargo_n": int(len(f.embargo_idx)),
            "oof_n": int(len(f.oof_idx)),
            "inner_train_max_date": f.inner_train_max_date,
            "inner_val_range": [f.inner_val_min_date, f.inner_val_max_date],
            "oof_range": [f.oof_min_date, f.oof_max_date],
            "actual_embargo_days": f.actual_embargo_days,
        }
        for f in folds
    ]
    (out_dir / "temporal_oof_spec.json").write_text(
        json.dumps({"label_lag_disclosure": {**LABEL_LAG_DISCLOSURE, "embargo_days_enforced": args.embargo_days}, "folds": fold_summary}, indent=2) + "\n",
        encoding="utf-8",
    )

    def _save_preds(m_dir: Path, stem: str, cids: np.ndarray, raw_p: np.ndarray, cal_p: np.ndarray) -> None:
        pq.write_table(
            pa.Table.from_pydict({"case_id": cids.astype(np.int64), "raw_pd": raw_p.astype(np.float64), "calibrated_pd": cal_p.astype(np.float64)}),
            m_dir / f"predictions_{stem}.parquet",
            compression="zstd",
        )

    def _calibrate_stop(raw_stop: np.ndarray, raw_val: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        cal = ProbabilityCalibrator("platt").fit(raw_stop, y_stop)
        return cal.to_dict(), cal.predict_proba(raw_stop), cal.predict_proba(raw_val)

    # -----------------------------------------------------------------------------------------------------------------
    # Stage A: E27-D-OOF (3-fold Temporal OOF LightGBM ONLY to provide leak-free OOF logits for E28-F;
    # frozen E27-D on TRAIN_STOP/VALIDATION is NEVER retrained! Uses identical 8 monotone constraints as frozen E27-D.)
    # -----------------------------------------------------------------------------------------------------------------
    if "E27-D-OOF" in selected_models:
        m_dir = models_dir / "E27-D-OOF"
        sig_a = _sig("E27-D-OOF", [42])
        if not (args.resume and _checkpoint_ok(m_dir, sig_a)):
            t_m = time.monotonic()
            m_dir.mkdir(parents=True, exist_ok=True)
            oof_raw = np.full(len(y_fit), np.nan, dtype=np.float64)
            monotone_vec = list(get_e27_monotone_constraints(E27_D_COLUMNS))
            lgb_params = build_e27_d_oof_lgb_params(monotone_vec, fast_smoke=args.fast_smoke)
            for f in folds:
                # Per-fold vocabulary strictly fitted on inner_train
                f_vocab = fit_fold_vocabulary(x_fit.iloc[f.inner_train_idx], cat_cols)

                def _prep_lgb(df_sub: pd.DataFrame) -> pd.DataFrame:
                    d = {}
                    for col in E27_D_COLUMNS:
                        if col in f_vocab:
                            d[col] = df_sub[col].astype(object).astype(pd.CategoricalDtype(categories=f_vocab[col]))
                        else:
                            d[col] = df_sub[col]
                    return pd.DataFrame(d, index=df_sub.index)

                clf = lgb.LGBMClassifier(**lgb_params)
                clf.fit(
                    _prep_lgb(x_fit.iloc[f.inner_train_idx]),
                    y_fit[f.inner_train_idx],
                    eval_set=[(_prep_lgb(x_fit.iloc[f.inner_val_idx]), y_fit[f.inner_val_idx])],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                oof_raw[f.oof_idx] = np.clip(clf.booster_.predict(_prep_lgb(x_fit.iloc[f.oof_idx])), PROB_MIN, PROB_MAX)
            _save_preds(m_dir, "oof", oof_union_ids, oof_raw[oof_union_idx], oof_raw[oof_union_idx])
            _write_checkpoint(m_dir, _bench_snapshot(t_m), sig_a, {"monotone_nonzeros": int(sum(1 for x in monotone_vec if x != 0))})
            print("[E27-D-OOF] DONE (3-fold causal Temporal OOF with 8/8 monotone constraints).", flush=True)

    # -----------------------------------------------------------------------------------------------------------------
    # Stage B: E28-A — Logistic Regression on identical 199 E27-D matrix
    # -----------------------------------------------------------------------------------------------------------------
    if "E28-A" in selected_models:
        m_dir = models_dir / "E28-A"
        sig_lr = _sig("E28-A", [42])
        if not (args.resume and _checkpoint_ok(m_dir, sig_lr)):
            t_m = time.monotonic()
            m_dir.mkdir(parents=True, exist_ok=True)
            c_grid = (0.1,) if args.fast_smoke else (0.01, 0.1, 1.0)
            best_c, best_oof_ll = 0.1, float("inf")
            best_oof_raw = np.full(len(y_fit), np.nan, dtype=np.float64)
            for c_val in c_grid:
                oof_cand = np.full(len(y_fit), np.nan, dtype=np.float64)
                for f in folds:
                    # Strictly per-fold inner_train preprocessing + vocab
                    prep = LinearTabularPreprocessor(cat_cols, num_cols).fit(x_fit.iloc[f.inner_train_idx])
                    lr = LinearCreditModel(c_reg=c_val, max_iter=100 if args.fast_smoke else 300, random_state=42)
                    lr.fit(prep.transform(x_fit.iloc[f.inner_train_idx]), y_fit[f.inner_train_idx])
                    oof_cand[f.oof_idx] = lr.predict_proba(prep.transform(x_fit.iloc[f.oof_idx]))
                ll = float(log_loss(y_oof_union, oof_cand[oof_union_idx]))
                if ll < best_oof_ll:
                    best_oof_ll, best_c, best_oof_raw = ll, c_val, oof_cand

            # Full TRAIN_FIT model
            prep_full = LinearTabularPreprocessor(cat_cols, num_cols).fit(x_fit)
            lr_full = LinearCreditModel(c_reg=best_c, max_iter=100 if args.fast_smoke else 300, random_state=42)
            lr_full.fit(prep_full.transform(x_fit), y_fit)
            raw_stop = lr_full.predict_proba(prep_full.transform(x_stop))
            raw_val = lr_full.predict_proba(prep_full.transform(x_val))
            cal_dict, cal_stop, cal_val = _calibrate_stop(raw_stop, raw_val)

            prep_full.save(m_dir / "artifacts")
            lr_full.save(m_dir / "artifacts")
            (m_dir / "calibrator.json").write_text(json.dumps(cal_dict, indent=2) + "\n", encoding="utf-8")
            _save_preds(m_dir, "oof", oof_union_ids, best_oof_raw[oof_union_idx], best_oof_raw[oof_union_idx])
            _save_preds(m_dir, "train_stop", stop_ids, raw_stop, cal_stop)
            _save_preds(m_dir, "validation", val_ids, raw_val, cal_val)
            _write_checkpoint(
                m_dir,
                _bench_snapshot(t_m, n_params=len(lr_full.coef) + 1),
                sig_lr,
                {"selected_c": best_c, "c_grid": list(c_grid), "c_selection_criterion": "temporal_oof_logloss"},
            )
            print(f"[E28-A] DONE (C={best_c}, VAL AUC={roc_auc_score(y_val, cal_val):.6f}).", flush=True)

    # -----------------------------------------------------------------------------------------------------------------
    # Stage C: E28-B — TabM-mini + PLE on identical 199 E27-D matrix (3 seeds full + 3-fold Temporal OOF)
    # -----------------------------------------------------------------------------------------------------------------
    if "E28-B" in selected_models:
        m_dir = models_dir / "E28-B"
        sig_b = _sig("E28-B", tabm_seeds)
        if not (args.resume and _checkpoint_ok(m_dir, sig_b)):
            t_m = time.monotonic()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            m_dir.mkdir(parents=True, exist_ok=True)
            tabm_ep = 3 if args.fast_smoke else 25
            tabm_pat = 2 if args.fast_smoke else 5
            tabm_bs = 64 if args.fast_smoke else 2048
            tabm_k = 4 if args.fast_smoke else 16
            tabm_h = 32 if args.fast_smoke else 256

            # 3-fold Temporal OOF (per-fold TabMPreprocessor + per-fold vocab strictly on inner_train!)
            oof_raw = np.full(len(y_fit), np.nan, dtype=np.float64)
            for f in folds:
                f_vocab = fit_fold_vocabulary(x_fit.iloc[f.inner_train_idx], cat_cols)
                prep_f = TabMPreprocessor(f_vocab, n_bins=16).fit(x_fit.iloc[f.inner_train_idx][list(E27_D_COLUMNS)])
                xn_tr, xa_tr = prep_f.transform(x_fit.iloc[f.inner_train_idx][list(E27_D_COLUMNS)])
                xn_va, xa_va = prep_f.transform(x_fit.iloc[f.inner_val_idx][list(E27_D_COLUMNS)])
                xn_oo, xa_oo = prep_f.transform(x_fit.iloc[f.oof_idx][list(E27_D_COLUMNS)])
                y_f_tr, y_f_va = y_fit[f.inner_train_idx], y_fit[f.inner_val_idx]

                set_all_seeds(42 + f.fold_id)
                model_f = TabMModel(prep_f.bin_edges, prep_f.n_aux, k=tabm_k, d_emb=4, d_hidden=tabm_h, n_blocks=3, dropout=0.15)
                model_f, _ = _fit_torch_loop(
                    model_f,
                    train_idx=np.arange(len(y_f_tr), dtype=np.int64),
                    val_idx=np.arange(len(y_f_va), dtype=np.int64),
                    y_train_all=y_f_tr,
                    y_val_all=y_f_va,
                    make_batch_fn=lambda b_i, d: (
                        torch.from_numpy(np.ascontiguousarray(xn_tr[b_i])).to(d),
                        torch.from_numpy(np.ascontiguousarray(xa_tr[b_i])).to(d),
                    ),
                    loss_fn=lambda mod, b, yb: tabm_bce_loss(mod(b[0], b[1]), yb),
                    predict_val_fn=lambda mod, _vi, d: predict_proba_tabm(mod, xn_va, xa_va, batch_size=tabm_bs * 2, device=d),
                    epochs=tabm_ep,
                    patience=tabm_pat,
                    batch_size=tabm_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=42 + f.fold_id,
                    use_amp=use_amp,
                )
                oof_raw[f.oof_idx] = predict_proba_tabm(model_f, xn_oo, xa_oo, batch_size=tabm_bs * 2, device=dev)
                del model_f, xn_tr, xa_tr, xn_va, xa_va, xn_oo, xa_oo
                gc.collect()

            # Full TRAIN_FIT models (multiple seeds)
            full_vocab = fit_fold_vocabulary(x_fit, cat_cols)
            prep_full = TabMPreprocessor(full_vocab, n_bins=16).fit(x_fit[list(E27_D_COLUMNS)])
            prep_full.save(m_dir / "preprocessor")
            xn_fit, xa_fit = prep_full.transform(x_fit[list(E27_D_COLUMNS)])
            xn_st, xa_st = prep_full.transform(x_stop[list(E27_D_COLUMNS)])
            xn_vl, xa_vl = prep_full.transform(x_val[list(E27_D_COLUMNS)])

            seed_stops, seed_vals, seed_meta = [], [], []
            n_params_tabm = 0
            for sd in tabm_seeds:
                set_all_seeds(sd)
                model_s = TabMModel(prep_full.bin_edges, prep_full.n_aux, k=tabm_k, d_emb=4, d_hidden=tabm_h, n_blocks=3, dropout=0.15)
                model_s, hist_s = _fit_torch_loop(
                    model_s,
                    train_idx=np.arange(len(y_fit), dtype=np.int64),
                    val_idx=np.arange(len(y_stop), dtype=np.int64),
                    y_train_all=y_fit,
                    y_val_all=y_stop,
                    make_batch_fn=lambda b_i, d: (
                        torch.from_numpy(np.ascontiguousarray(xn_fit[b_i])).to(d),
                        torch.from_numpy(np.ascontiguousarray(xa_fit[b_i])).to(d),
                    ),
                    loss_fn=lambda mod, b, yb: tabm_bce_loss(mod(b[0], b[1]), yb),
                    predict_val_fn=lambda mod, _vi, d: predict_proba_tabm(mod, xn_st, xa_st, batch_size=tabm_bs * 2, device=d),
                    epochs=tabm_ep,
                    patience=tabm_pat,
                    batch_size=tabm_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=sd,
                    use_amp=use_amp,
                )
                p_st = predict_proba_tabm(model_s, xn_st, xa_st, batch_size=tabm_bs * 2, device=dev)
                p_vl = predict_proba_tabm(model_s, xn_vl, xa_vl, batch_size=tabm_bs * 2, device=dev)
                seed_stops.append(p_st)
                seed_vals.append(p_vl)
                w_meta = save_state_dict_npz(
                    model_s,
                    m_dir / f"weights_seed{sd}.npz",
                    m_dir / f"model_meta_seed{sd}.json",
                    extra_meta={"arch": "TabMModel", "k": tabm_k, "d_emb": 4, "d_hidden": tabm_h, "n_blocks": 3, "dropout": 0.15, "seed": sd},
                )
                n_params_tabm = w_meta["n_params"]
                _save_preds(m_dir, f"validation_seed{sd}", val_ids, p_vl, p_vl)
                seed_meta.append({"seed": sd, "val_auc": round(float(roc_auc_score(y_val, p_vl)), 6), "best_epoch": hist_s["best_epoch"]})
                del model_s
                gc.collect()

            raw_stop = np.mean(seed_stops, axis=0)
            raw_val = np.mean(seed_vals, axis=0)
            cal_dict, cal_stop, cal_val = _calibrate_stop(raw_stop, raw_val)
            (m_dir / "calibrator.json").write_text(json.dumps(cal_dict, indent=2) + "\n", encoding="utf-8")
            (m_dir / "seeds_summary.json").write_text(json.dumps(seed_meta, indent=2) + "\n", encoding="utf-8")
            _save_preds(m_dir, "oof", oof_union_ids, oof_raw[oof_union_idx], oof_raw[oof_union_idx])
            _save_preds(m_dir, "train_stop", stop_ids, raw_stop, cal_stop)
            _save_preds(m_dir, "validation", val_ids, raw_val, cal_val)
            _write_checkpoint(m_dir, _bench_snapshot(t_m, n_params=n_params_tabm), sig_b, {"seeds": tabm_seeds})
            del xn_fit, xa_fit, xn_st, xa_st, xn_vl, xa_vl
            gc.collect()
            print(f"[E28-B] DONE (seeds={tabm_seeds}, VAL AUC={roc_auc_score(y_val, cal_val):.6f}).", flush=True)

    # Lazy-load representation MIT parquets ONLY if E28-C/D/E requested
    need_prev = any(m in selected_models for m in ("E28-C", "E28-E"))
    need_mon = "E28-C" in selected_models
    need_ct = any(m in selected_models for m in ("E28-D", "E28-E"))
    need_pay = "E28-E" in selected_models
    prev_all_df = pd.read_parquet(e28_dir / "seq_applprev_pit_v2.parquet") if need_prev else None
    mon_all_df = pd.read_parquet(e28_dir / "seq_cba2_active_monthly_pit_v2.parquet") if need_mon else None
    ct_all_df = pd.read_parquet(e28_dir / "set_bureau_contracts_active_pit_v2.parquet") if need_ct else None
    pay_all_df = pd.read_parquet(e28_dir / "graph_payment_months_active_pit_v2.parquet") if need_pay else None

    def _filter_by_ids(df: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
        return df[df["case_id"].isin(set(ids.tolist()))].reset_index(drop=True)

    # -----------------------------------------------------------------------------------------------------------------
    # Stage D: E28-C — Dual-Stream Time-Aware GRU
    # -----------------------------------------------------------------------------------------------------------------
    if "E28-C" in selected_models:
        m_dir = models_dir / "E28-C"
        sig_c = _sig("E28-C", neural_seeds)
        if not (args.resume and _checkpoint_ok(m_dir, sig_c)):
            assert prev_all_df is not None and mon_all_df is not None
            t_m = time.monotonic()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            m_dir.mkdir(parents=True, exist_ok=True)
            gru_ep = 3 if args.fast_smoke else 12
            gru_pat = 2 if args.fast_smoke else 4
            gru_bs = 64 if args.fast_smoke else 2048
            gru_h = 32 if args.fast_smoke else 64

            oof_raw = np.full(len(y_fit), np.nan, dtype=np.float64)
            for f in folds:
                tr_ids = fit_ids[f.inner_train_idx]
                ca_f = CaseAnchorPreprocessor().fit(x_fit.iloc[f.inner_train_idx])
                sp_f = SequenceStreamPreprocessor().fit(_filter_by_ids(prev_all_df, tr_ids), _filter_by_ids(mon_all_df, tr_ids))
                st_tr = build_dual_sequence_store(tr_ids, ca_f.transform(x_fit.iloc[f.inner_train_idx], fit_meta.iloc[f.inner_train_idx]), prev_all_df, mon_all_df, sp_f)
                st_va = build_dual_sequence_store(fit_ids[f.inner_val_idx], ca_f.transform(x_fit.iloc[f.inner_val_idx], fit_meta.iloc[f.inner_val_idx]), prev_all_df, mon_all_df, sp_f)
                st_oo = build_dual_sequence_store(fit_ids[f.oof_idx], ca_f.transform(x_fit.iloc[f.oof_idx], fit_meta.iloc[f.oof_idx]), prev_all_df, mon_all_df, sp_f)

                set_all_seeds(42 + f.fold_id)
                mod_f = DualStreamGRUModel(d_case=16, hidden=gru_h, num_layers=2, dropout=0.15)
                mod_f, _ = _fit_torch_loop(
                    mod_f,
                    train_idx=np.arange(len(f.inner_train_idx), dtype=np.int64),
                    val_idx=np.arange(len(f.inner_val_idx), dtype=np.int64),
                    y_train_all=y_fit[f.inner_train_idx],
                    y_val_all=y_fit[f.inner_val_idx],
                    make_batch_fn=lambda b_i, d: make_dual_seq_batch(st_tr, b_i, device=d),
                    loss_fn=lambda mod, b, yb: dual_gru_loss(mod(b), yb, b["prev_len"], b["mon_len"]),
                    predict_val_fn=lambda mod, vi, d: predict_dual_gru(mod, st_va, vi, batch_size=gru_bs * 2, device=d)["prob"],
                    epochs=gru_ep,
                    patience=gru_pat,
                    batch_size=gru_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=42 + f.fold_id,
                    use_amp=use_amp,
                )
                oof_raw[f.oof_idx] = predict_dual_gru(mod_f, st_oo, batch_size=gru_bs * 2, device=dev)["prob"]
                del mod_f, st_tr, st_va, st_oo
                gc.collect()

            ca_full = CaseAnchorPreprocessor().fit(x_fit)
            sp_full = SequenceStreamPreprocessor().fit(_filter_by_ids(prev_all_df, fit_ids), _filter_by_ids(mon_all_df, fit_ids))
            (m_dir / "preprocessor.json").write_text(
                json.dumps({"case_anchor": ca_full.to_dict(), "sequence": sp_full.to_dict()}, indent=2) + "\n", encoding="utf-8"
            )
            st_fit = build_dual_sequence_store(fit_ids, ca_full.transform(x_fit, fit_meta), prev_all_df, mon_all_df, sp_full)
            st_stop = build_dual_sequence_store(stop_ids, ca_full.transform(x_stop, stop_meta), prev_all_df, mon_all_df, sp_full)
            st_val = build_dual_sequence_store(val_ids, ca_full.transform(x_val, val_meta), prev_all_df, mon_all_df, sp_full)

            seed_stops, seed_vals = [], []
            n_params_gru = 0
            for sd in neural_seeds:
                set_all_seeds(sd)
                mod_s = DualStreamGRUModel(d_case=16, hidden=gru_h, num_layers=2, dropout=0.15)
                mod_s, _ = _fit_torch_loop(
                    mod_s,
                    train_idx=np.arange(len(y_fit), dtype=np.int64),
                    val_idx=np.arange(len(y_stop), dtype=np.int64),
                    y_train_all=y_fit,
                    y_val_all=y_stop,
                    make_batch_fn=lambda b_i, d: make_dual_seq_batch(st_fit, b_i, device=d),
                    loss_fn=lambda mod, b, yb: dual_gru_loss(mod(b), yb, b["prev_len"], b["mon_len"]),
                    predict_val_fn=lambda mod, vi, d: predict_dual_gru(mod, st_stop, vi, batch_size=gru_bs * 2, device=d)["prob"],
                    epochs=gru_ep,
                    patience=gru_pat,
                    batch_size=gru_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=sd,
                    use_amp=use_amp,
                )
                seed_stops.append(predict_dual_gru(mod_s, st_stop, batch_size=gru_bs * 2, device=dev)["prob"])
                seed_vals.append(predict_dual_gru(mod_s, st_val, batch_size=gru_bs * 2, device=dev)["prob"])
                wm = save_state_dict_npz(
                    mod_s, m_dir / f"weights_seed{sd}.npz", m_dir / f"model_meta_seed{sd}.json",
                    extra_meta={"arch": "DualStreamGRUModel", "d_case": 16, "hidden": gru_h, "num_layers": 2, "dropout": 0.15, "seed": sd},
                )
                n_params_gru = wm["n_params"]
                del mod_s
                gc.collect()

            raw_stop, raw_val = np.mean(seed_stops, axis=0), np.mean(seed_vals, axis=0)
            cal_dict, cal_stop, cal_val = _calibrate_stop(raw_stop, raw_val)
            (m_dir / "calibrator.json").write_text(json.dumps(cal_dict, indent=2) + "\n", encoding="utf-8")
            _save_preds(m_dir, "oof", oof_union_ids, oof_raw[oof_union_idx], oof_raw[oof_union_idx])
            _save_preds(m_dir, "train_stop", stop_ids, raw_stop, cal_stop)
            _save_preds(m_dir, "validation", val_ids, raw_val, cal_val)
            _write_checkpoint(m_dir, _bench_snapshot(t_m, n_params=n_params_gru), sig_c, {"seeds": neural_seeds})
            del st_fit, st_stop, st_val
            gc.collect()
            print(f"[E28-C] DONE (Dual-Stream GRU, VAL AUC={roc_auc_score(y_val, cal_val):.6f}).", flush=True)

    # -----------------------------------------------------------------------------------------------------------------
    # Stage E: E28-D — Permutation-Invariant Attention-DeepSets
    # -----------------------------------------------------------------------------------------------------------------
    if "E28-D" in selected_models:
        m_dir = models_dir / "E28-D"
        sig_d = _sig("E28-D", neural_seeds)
        if not (args.resume and _checkpoint_ok(m_dir, sig_d)):
            assert ct_all_df is not None
            t_m = time.monotonic()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            m_dir.mkdir(parents=True, exist_ok=True)
            ds_ep = 3 if args.fast_smoke else 12
            ds_pat = 2 if args.fast_smoke else 4
            ds_bs = 64 if args.fast_smoke else 2048
            ds_h = 32 if args.fast_smoke else 64

            oof_raw = np.full(len(y_fit), np.nan, dtype=np.float64)
            for f in folds:
                tr_ids = fit_ids[f.inner_train_idx]
                ca_f = CaseAnchorPreprocessor().fit(x_fit.iloc[f.inner_train_idx])
                cp_f = ContractSetPreprocessor().fit(_filter_by_ids(ct_all_df, tr_ids))
                st_tr = build_contract_set_store(tr_ids, ca_f.transform(x_fit.iloc[f.inner_train_idx], fit_meta.iloc[f.inner_train_idx]), ct_all_df, cp_f)
                st_va = build_contract_set_store(fit_ids[f.inner_val_idx], ca_f.transform(x_fit.iloc[f.inner_val_idx], fit_meta.iloc[f.inner_val_idx]), ct_all_df, cp_f)
                st_oo = build_contract_set_store(fit_ids[f.oof_idx], ca_f.transform(x_fit.iloc[f.oof_idx], fit_meta.iloc[f.oof_idx]), ct_all_df, cp_f)

                set_all_seeds(42 + f.fold_id)
                mod_f = AttentionDeepSetsModel(d_case=16, hidden=ds_h, dropout=0.15)
                mod_f, _ = _fit_torch_loop(
                    mod_f,
                    train_idx=np.arange(len(f.inner_train_idx), dtype=np.int64),
                    val_idx=np.arange(len(f.inner_val_idx), dtype=np.int64),
                    y_train_all=y_fit[f.inner_train_idx],
                    y_val_all=y_fit[f.inner_val_idx],
                    make_batch_fn=lambda b_i, d: make_set_batch(st_tr, b_i, device=d),
                    loss_fn=lambda mod, b, yb: F.binary_cross_entropy_with_logits(mod(b)["logit_joint"], yb.to(b["case_x"].dtype)),
                    predict_val_fn=lambda mod, vi, d: predict_deepsets(mod, st_va, vi, batch_size=ds_bs * 2, device=d)["prob"],
                    epochs=ds_ep,
                    patience=ds_pat,
                    batch_size=ds_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=42 + f.fold_id,
                    use_amp=use_amp,
                )
                oof_raw[f.oof_idx] = predict_deepsets(mod_f, st_oo, batch_size=ds_bs * 2, device=dev)["prob"]
                del mod_f, st_tr, st_va, st_oo
                gc.collect()

            ca_full = CaseAnchorPreprocessor().fit(x_fit)
            cp_full = ContractSetPreprocessor().fit(_filter_by_ids(ct_all_df, fit_ids))
            (m_dir / "preprocessor.json").write_text(
                json.dumps({"case_anchor": ca_full.to_dict(), "contracts": cp_full.to_dict()}, indent=2) + "\n", encoding="utf-8"
            )
            st_fit = build_contract_set_store(fit_ids, ca_full.transform(x_fit, fit_meta), ct_all_df, cp_full)
            st_stop = build_contract_set_store(stop_ids, ca_full.transform(x_stop, stop_meta), ct_all_df, cp_full)
            st_val = build_contract_set_store(val_ids, ca_full.transform(x_val, val_meta), ct_all_df, cp_full)

            seed_stops, seed_vals = [], []
            n_params_ds = 0
            for sd in neural_seeds:
                set_all_seeds(sd)
                mod_s = AttentionDeepSetsModel(d_case=16, hidden=ds_h, dropout=0.15)
                mod_s, _ = _fit_torch_loop(
                    mod_s,
                    train_idx=np.arange(len(y_fit), dtype=np.int64),
                    val_idx=np.arange(len(y_stop), dtype=np.int64),
                    y_train_all=y_fit,
                    y_val_all=y_stop,
                    make_batch_fn=lambda b_i, d: make_set_batch(st_fit, b_i, device=d),
                    loss_fn=lambda mod, b, yb: F.binary_cross_entropy_with_logits(mod(b)["logit_joint"], yb.to(b["case_x"].dtype)),
                    predict_val_fn=lambda mod, vi, d: predict_deepsets(mod, st_stop, vi, batch_size=ds_bs * 2, device=d)["prob"],
                    epochs=ds_ep,
                    patience=ds_pat,
                    batch_size=ds_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=sd,
                    use_amp=use_amp,
                )
                seed_stops.append(predict_deepsets(mod_s, st_stop, batch_size=ds_bs * 2, device=dev)["prob"])
                seed_vals.append(predict_deepsets(mod_s, st_val, batch_size=ds_bs * 2, device=dev)["prob"])
                wm = save_state_dict_npz(
                    mod_s, m_dir / f"weights_seed{sd}.npz", m_dir / f"model_meta_seed{sd}.json",
                    extra_meta={"arch": "AttentionDeepSetsModel", "d_case": 16, "hidden": ds_h, "dropout": 0.15, "seed": sd},
                )
                n_params_ds = wm["n_params"]
                del mod_s
                gc.collect()

            raw_stop, raw_val = np.mean(seed_stops, axis=0), np.mean(seed_vals, axis=0)
            cal_dict, cal_stop, cal_val = _calibrate_stop(raw_stop, raw_val)
            (m_dir / "calibrator.json").write_text(json.dumps(cal_dict, indent=2) + "\n", encoding="utf-8")
            _save_preds(m_dir, "oof", oof_union_ids, oof_raw[oof_union_idx], oof_raw[oof_union_idx])
            _save_preds(m_dir, "train_stop", stop_ids, raw_stop, cal_stop)
            _save_preds(m_dir, "validation", val_ids, raw_val, cal_val)
            _write_checkpoint(m_dir, _bench_snapshot(t_m, n_params=n_params_ds), sig_d, {"seeds": neural_seeds})
            del st_fit, st_stop, st_val
            gc.collect()
            print(f"[E28-D] DONE (Attention-DeepSets, VAL AUC={roc_auc_score(y_val, cal_val):.6f}).", flush=True)

    # -----------------------------------------------------------------------------------------------------------------
    # Stage F: E28-E — Hierarchical 2-Hop HeteroEgoGNN
    # -----------------------------------------------------------------------------------------------------------------
    if "E28-E" in selected_models:
        m_dir = models_dir / "E28-E"
        sig_e = _sig("E28-E", neural_seeds)
        if not (args.resume and _checkpoint_ok(m_dir, sig_e)):
            assert prev_all_df is not None and ct_all_df is not None and pay_all_df is not None
            t_m = time.monotonic()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            m_dir.mkdir(parents=True, exist_ok=True)
            gnn_ep = 3 if args.fast_smoke else 12
            gnn_pat = 2 if args.fast_smoke else 4
            gnn_bs = 64 if args.fast_smoke else 1024
            gnn_h = 32 if args.fast_smoke else 64
            empty_mon = pd.DataFrame(columns=["case_id"])

            oof_raw = np.full(len(y_fit), np.nan, dtype=np.float64)
            for f in folds:
                tr_ids = fit_ids[f.inner_train_idx]
                ca_f = CaseAnchorPreprocessor().fit(x_fit.iloc[f.inner_train_idx])
                sp_f = SequenceStreamPreprocessor().fit(_filter_by_ids(prev_all_df, tr_ids), empty_mon)
                cp_f = ContractSetPreprocessor().fit(_filter_by_ids(ct_all_df, tr_ids))
                pp_f = PaymentMonthPreprocessor().fit(_filter_by_ids(pay_all_df, tr_ids))

                g_tr = build_hetero_2hop_graph_store(tr_ids, ca_f.transform(x_fit.iloc[f.inner_train_idx], fit_meta.iloc[f.inner_train_idx]), prev_all_df, ct_all_df, pay_all_df, prev_prep=sp_f, ct_prep=cp_f, pay_prep=pp_f)
                g_va = build_hetero_2hop_graph_store(fit_ids[f.inner_val_idx], ca_f.transform(x_fit.iloc[f.inner_val_idx], fit_meta.iloc[f.inner_val_idx]), prev_all_df, ct_all_df, pay_all_df, prev_prep=sp_f, ct_prep=cp_f, pay_prep=pp_f)
                g_oo = build_hetero_2hop_graph_store(fit_ids[f.oof_idx], ca_f.transform(x_fit.iloc[f.oof_idx], fit_meta.iloc[f.oof_idx]), prev_all_df, ct_all_df, pay_all_df, prev_prep=sp_f, ct_prep=cp_f, pay_prep=pp_f)

                set_all_seeds(42 + f.fold_id)
                mod_f = HeteroEgoGNN2Hop(d_case=16, h=gnn_h, dropout=0.15)
                mod_f, _ = _fit_torch_loop(
                    mod_f,
                    train_idx=np.arange(len(f.inner_train_idx), dtype=np.int64),
                    val_idx=np.arange(len(f.inner_val_idx), dtype=np.int64),
                    y_train_all=y_fit[f.inner_train_idx],
                    y_val_all=y_fit[f.inner_val_idx],
                    make_batch_fn=lambda b_i, d: make_hetero_2hop_batch(g_tr, b_i, device=d),
                    loss_fn=lambda mod, b, yb: hetero_2hop_loss(mod(b), yb, b["k_prev"], b["k_ct"]),
                    predict_val_fn=lambda mod, vi, d: predict_hetero_2hop(mod, g_va, vi, batch_size=gnn_bs * 2, device=d)["prob"],
                    epochs=gnn_ep,
                    patience=gnn_pat,
                    batch_size=gnn_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=42 + f.fold_id,
                    use_amp=use_amp,
                )
                oof_raw[f.oof_idx] = predict_hetero_2hop(mod_f, g_oo, batch_size=gnn_bs * 2, device=dev)["prob"]
                del mod_f, g_tr, g_va, g_oo
                gc.collect()

            ca_full = CaseAnchorPreprocessor().fit(x_fit)
            sp_full = SequenceStreamPreprocessor().fit(_filter_by_ids(prev_all_df, fit_ids), empty_mon)
            cp_full = ContractSetPreprocessor().fit(_filter_by_ids(ct_all_df, fit_ids))
            pp_full = PaymentMonthPreprocessor().fit(_filter_by_ids(pay_all_df, fit_ids))
            (m_dir / "preprocessor.json").write_text(
                json.dumps(
                    {
                        "case_anchor": ca_full.to_dict(),
                        "sequence_prev": sp_full.to_dict(),
                        "contracts": cp_full.to_dict(),
                        "payment_months": pp_full.to_dict(),
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            g_fit = build_hetero_2hop_graph_store(fit_ids, ca_full.transform(x_fit, fit_meta), prev_all_df, ct_all_df, pay_all_df, prev_prep=sp_full, ct_prep=cp_full, pay_prep=pp_full)
            g_stop = build_hetero_2hop_graph_store(stop_ids, ca_full.transform(x_stop, stop_meta), prev_all_df, ct_all_df, pay_all_df, prev_prep=sp_full, ct_prep=cp_full, pay_prep=pp_full)
            g_val = build_hetero_2hop_graph_store(val_ids, ca_full.transform(x_val, val_meta), prev_all_df, ct_all_df, pay_all_df, prev_prep=sp_full, ct_prep=cp_full, pay_prep=pp_full)

            seed_stops, seed_vals = [], []
            n_params_gnn = 0
            for sd in neural_seeds:
                set_all_seeds(sd)
                mod_s = HeteroEgoGNN2Hop(d_case=16, h=gnn_h, dropout=0.15)
                mod_s, _ = _fit_torch_loop(
                    mod_s,
                    train_idx=np.arange(len(y_fit), dtype=np.int64),
                    val_idx=np.arange(len(y_stop), dtype=np.int64),
                    y_train_all=y_fit,
                    y_val_all=y_stop,
                    make_batch_fn=lambda b_i, d: make_hetero_2hop_batch(g_fit, b_i, device=d),
                    loss_fn=lambda mod, b, yb: hetero_2hop_loss(mod(b), yb, b["k_prev"], b["k_ct"]),
                    predict_val_fn=lambda mod, vi, d: predict_hetero_2hop(mod, g_stop, vi, batch_size=gnn_bs * 2, device=d)["prob"],
                    epochs=gnn_ep,
                    patience=gnn_pat,
                    batch_size=gnn_bs,
                    lr=2e-3,
                    weight_decay=1e-4,
                    device=dev,
                    seed=sd,
                    use_amp=use_amp,
                )
                seed_stops.append(predict_hetero_2hop(mod_s, g_stop, batch_size=gnn_bs * 2, device=dev)["prob"])
                seed_vals.append(predict_hetero_2hop(mod_s, g_val, batch_size=gnn_bs * 2, device=dev)["prob"])
                wm = save_state_dict_npz(
                    mod_s, m_dir / f"weights_seed{sd}.npz", m_dir / f"model_meta_seed{sd}.json",
                    extra_meta={"arch": "HeteroEgoGNN2Hop", "d_case": 16, "h": gnn_h, "dropout": 0.15, "seed": sd},
                )
                n_params_gnn = wm["n_params"]
                del mod_s
                gc.collect()

            raw_stop, raw_val = np.mean(seed_stops, axis=0), np.mean(seed_vals, axis=0)
            cal_dict, cal_stop, cal_val = _calibrate_stop(raw_stop, raw_val)
            (m_dir / "calibrator.json").write_text(json.dumps(cal_dict, indent=2) + "\n", encoding="utf-8")
            _save_preds(m_dir, "oof", oof_union_ids, oof_raw[oof_union_idx], oof_raw[oof_union_idx])
            _save_preds(m_dir, "train_stop", stop_ids, raw_stop, cal_stop)
            _save_preds(m_dir, "validation", val_ids, raw_val, cal_val)
            _write_checkpoint(m_dir, _bench_snapshot(t_m, n_params=n_params_gnn), sig_e, {"seeds": neural_seeds})
            del g_fit, g_stop, g_val
            gc.collect()
            print(f"[E28-E] DONE (2-Hop HeteroEgoGNN, VAL AUC={roc_auc_score(y_val, cal_val):.6f}).", flush=True)

    # -----------------------------------------------------------------------------------------------------------------
    # Stage G: E28-F — Strict Temporal OOF Logit Stacking, 3-Level Report & Paired DeLong + Holm (m = 7)
    # -----------------------------------------------------------------------------------------------------------------
    if "E28-F" in selected_models:
        t_m = time.monotonic()

        def _load_p(path: Path, exp_ids: np.ndarray, col: str = "calibrated_pd") -> np.ndarray:
            df = pd.read_parquet(path)
            if not np.array_equal(df["case_id"].to_numpy(dtype=np.int64), exp_ids):
                df = df.set_index("case_id").loc[exp_ids].reset_index()
            return np.clip(df[col].to_numpy(dtype=np.float64), PROB_MIN, PROB_MAX)

        # Frozen baselines (NEVER retrained): use raw_pd for stacking parity with E27-D-OOF; calibrated_pd for standalone report
        stop_preds: dict[str, np.ndarray] = {
            "E27-D": _load_p(e28_dir / "ref_e27_d_predictions_train_stop.parquet", stop_ids, "raw_pd"),
            "E27-D-RES": _load_p(e28_dir / "ref_e27_d_res_predictions_train_stop.parquet", stop_ids, "calibrated_pd"),
        }
        val_preds: dict[str, np.ndarray] = {
            "E27-D": _load_p(e28_dir / "ref_e27_d_predictions_validation.parquet", val_ids, "raw_pd"),
            "E27-D-RES": _load_p(e28_dir / "ref_e27_d_res_predictions_validation.parquet", val_ids, "calibrated_pd"),
        }
        e27_d_cal_stop = _load_p(e28_dir / "ref_e27_d_predictions_train_stop.parquet", stop_ids, "calibrated_pd")
        e27_d_cal_val = _load_p(e28_dir / "ref_e27_d_predictions_validation.parquet", val_ids, "calibrated_pd")
        oof_preds: dict[str, np.ndarray] = {
            "E27-D": _load_p(models_dir / "E27-D-OOF" / "predictions_oof.parquet", oof_union_ids, "raw_pd"),
        }

        for mid in ("E28-A", "E28-B", "E28-C", "E28-D", "E28-E"):
            md = models_dir / mid
            if (md / "predictions_validation.parquet").is_file():
                oof_preds[mid] = _load_p(md / "predictions_oof.parquet", oof_union_ids, "raw_pd")
                stop_preds[mid] = _load_p(md / "predictions_train_stop.parquet", stop_ids, "raw_pd")
                val_preds[mid] = _load_p(md / "predictions_validation.parquet", val_ids, "raw_pd")

        # AC-E28-06: Verify OOF -> TRAIN_STOP scalar logit distribution shift (eliminates E10 skew!)
        oof_to_stop_psi = {
            k: round(compute_psi_numeric(_safe_logit(oof_preds[k]), _safe_logit(stop_preds[k])), 6)
            for k in oof_preds
            if k in stop_preds
        }

        # Fit strictly on Temporal OOF (`549,154` rows, 0 touch of TRAIN_STOP/VALIDATION for betas!)
        # + 2-parameter Platt recalibration on TRAIN_STOP for prior shift adjustment
        def _fit_and_score_stack(name: str, members: Sequence[str], out_subdir: Path) -> dict[str, Any]:
            ens = MultiFamilyEnsemble(method="logit_stack").fit({k: oof_preds[k] for k in members}, y_oof_union)
            p_st_raw = ens.predict_proba({k: stop_preds[k] for k in members})
            p_vl_raw = ens.predict_proba({k: val_preds[k] for k in members})
            cal_d, p_st_cal, p_vl_cal = _calibrate_stop(p_st_raw, p_vl_raw)
            out_subdir.mkdir(parents=True, exist_ok=True)
            ens.to_json(out_subdir / "ensemble_params.json")
            (out_subdir / "calibrator.json").write_text(json.dumps(cal_d, indent=2) + "\n", encoding="utf-8")
            _save_preds(out_subdir, "train_stop", stop_ids, p_st_raw, p_st_cal)
            _save_preds(out_subdir, "validation", val_ids, p_vl_raw, p_vl_cal)
            stop_preds[name] = p_st_cal
            val_preds[name] = p_vl_cal
            return {"members": list(members), "oof_stack_params": ens.to_dict(), "stop_platt": cal_d}

        ens_dir = models_dir / "E28-F"
        ens_meta: dict[str, Any] = {}
        for pair_name, extra_m in (("E28-F-TabOnly", "E28-B"), ("E27-D+E28-C", "E28-C"), ("E27-D+E28-D", "E28-D"), ("E27-D+E28-E", "E28-E")):
            if extra_m in oof_preds:
                ens_meta[pair_name] = _fit_and_score_stack(pair_name, ["E27-D", extra_m], ens_dir / pair_name)

        full_members = [m for m in ("E27-D", "E28-A", "E28-B", "E28-C", "E28-D", "E28-E") if m in oof_preds]
        ens_meta["E28-F"] = _fit_and_score_stack("E28-F", full_members, ens_dir)

        # Sensitivity control: TRAIN_STOP-fitted stack (explicitly labeled as optimistic reference only)
        ts_ctrl = MultiFamilyEnsemble(method="logit_stack").fit({k: stop_preds[k] for k in full_members}, y_stop)
        ens_meta["E28-F-TrainStopControl"] = {
            "members": full_members,
            "val_roc_auc": round(float(roc_auc_score(y_val, ts_ctrl.predict_proba({k: val_preds[k] for k in full_members}))), 6),
            "params": ts_ctrl.to_dict(),
            "note": "Optimistic control fitted on TRAIN_STOP (early-stopping split); NOT used for primary selection.",
        }

        # Build calibrated metrics across all models (use calibrated_pd for standalone models!)
        level_map = {
            "E27-D": "baseline_application_199",
            "E27-D-RES": "reference_research_253",
            "E28-A": "algorithm_level",
            "E28-B": "algorithm_level",
            "E28-C": "representation_level_standalone",
            "E28-D": "representation_level_standalone",
            "E28-E": "representation_level_standalone",
            "E27-D+E28-C": "representation_level_incremental",
            "E27-D+E28-D": "representation_level_incremental",
            "E27-D+E28-E": "representation_level_incremental",
            "E28-F-TabOnly": "pipeline_level",
            "E28-F": "pipeline_level",
        }
        all_models_metrics: dict[str, Any] = {}
        eval_val_map: dict[str, np.ndarray] = {}
        for k in level_map:
            if k not in val_preds:
                continue
            if k == "E27-D":
                p_st, p_vl = e27_d_cal_stop, e27_d_cal_val
            elif k in ("E28-A", "E28-B", "E28-C", "E28-D", "E28-E"):
                p_st = _load_p(models_dir / k / "predictions_train_stop.parquet", stop_ids, "calibrated_pd")
                p_vl = _load_p(models_dir / k / "predictions_validation.parquet", val_ids, "calibrated_pd")
            else:
                p_st, p_vl = stop_preds[k], val_preds[k]
            eval_val_map[k] = p_vl
            all_models_metrics[k] = evaluate_predictions(
                y_val,
                p_vl,
                p_st,
                val_meta,
                matched_n=MATCHED_COVERAGE_APPROVED_COUNT,
                comparison_level=level_map[k],
            )

        # Pre-registered Paired DeLong + Holm-Bonferroni (m = 7)
        delong_raw: dict[str, Any] = {}
        pvals: dict[str, float] = {}
        for pname, m1, m2, lvl in PREREGISTERED_E28_DELONG_PAIRS:
            if m1 in eval_val_map and m2 in eval_val_map:
                res = delong_paired(y_val, eval_val_map[m1], eval_val_map[m2])
                res["comparison_level"] = lvl
                delong_raw[pname] = res
                pvals[pname] = res["p_value"]
            else:
                delong_raw[pname] = {"status": "MISSING_MODEL_CONSERVATIVE_P1", "models": [m1, m2], "comparison_level": lvl, "p_value": 1.0}
                pvals[pname] = 1.0
        holm = holm_bonferroni(pvals, alpha=0.05)

        ablation_report = {
            "dec_id": DEC_ID,
            "experiment_label": EXPERIMENT_LABEL,
            "pit_certification": "NONE",
            "promotion": "NONE",
            "application_candidate_unchanged": "E27-D (199)",
            "test_rows": 0,
            "label_lag_disclosure": {**LABEL_LAG_DISCLOSURE, "embargo_days_enforced": args.embargo_days},
            "e28_a_c_selection_disclosure": {
                "grid": [0.1] if args.fast_smoke else [0.01, 0.1, 1.0],
                "criterion": "temporal_oof_logloss",
                "note": "E28-A C chosen from 3-point grid using temporal OOF logloss; minor exploratory selection optimism disclosed.",
            },
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "lightgbm": lgb.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "device": str(dev),
                "total_runtime_sec": round(time.monotonic() - t_global, 2),
            },
            "oof_to_train_stop_logit_psi": oof_to_stop_psi,
            "comparisons": {
                "algorithm_level": {k: all_models_metrics[k] for k in ("E27-D", "E28-A", "E28-B") if k in all_models_metrics},
                "representation_level": {
                    k: all_models_metrics[k]
                    for k in ("E28-C", "E28-D", "E28-E", "E27-D+E28-C", "E27-D+E28-D", "E27-D+E28-E")
                    if k in all_models_metrics
                },
                "pipeline_level": {
                    k: all_models_metrics[k] for k in ("E27-D", "E27-D-RES", "E28-F-TabOnly", "E28-F") if k in all_models_metrics
                },
            },
            "models": all_models_metrics,
            "ensembles": ens_meta,
            "delong_paired": delong_raw,
            "holm_bonferroni": holm,
        }
        (out_dir / "ablation_metrics.json").write_text(json.dumps(ablation_report, indent=2) + "\n", encoding="utf-8")
        sig_f = _sig("E28-F", [*tabm_seeds, *neural_seeds])
        _write_checkpoint(ens_dir, _bench_snapshot(t_m), sig_f, {"members": full_members})
        print(f"[E28-F] DONE (Full Multi-Rep Stack VAL AUC={all_models_metrics['E28-F']['val_roc_auc']:.6f}).", flush=True)

    # Final artifact_manifest.json with strict Zero-Pickle guard (0 .pkl / .pt / .pth)
    files_meta: dict[str, dict[str, Any]] = {}
    for fp in sorted(out_dir.rglob("*")):
        if not fp.is_file() or fp.name == "artifact_manifest.json" or "_repo_src" in fp.parts:
            continue
        if fp.suffix.lower() in (".pkl", ".pickle", ".pt", ".pth", ".joblib"):
            raise RuntimeError(f"Forbidden pickle/torch binary generated: {fp}")
        rel = fp.relative_to(out_dir).as_posix()
        files_meta[rel] = {"sha256": sha256_file(fp), "bytes": fp.stat().st_size}
    manifest = {
        "schema_version": "DEC-EXP-028-outputs-v1",
        "dec_id": DEC_ID,
        "test_rows": 0,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "e27_dataset_hashes": e27_manifest.get("hashes", {}),
        "e28_dataset_hashes": e28_manifest.get("hashes", {}),
        "files": files_meta,
    }
    (out_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PASS] DEC-EXP-028 Kaggle GPU Runner completed in {time.monotonic() - t_global:.1f}s ({len(files_meta)} files, 0 pickle).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
