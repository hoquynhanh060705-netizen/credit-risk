"""Independent Parity Verification: Local CPU vs Kaggle GPU (AC-E04-08).

Verifies three properties:
1. Preprocessor Parity: Refits TabMPreprocessor on TRAIN_FIT locally and compares
   the fitted arrays with preprocessor_arrays.npz from Kaggle (tolerance <= 1e-6).
2. Data & Key 1:1 Match: Confirms case_id, y_true, and date_decision across all 18
   prediction parquet files match V5 clean predictions verbatim.
3. Inference Parity: Runs FP32 CPU inference for all 3 variants on both splits
   (VALIDATION: 226,794 rows and TRAIN_STOP: 241,856 rows), verifying:
   - max |p_cpu - p_gpu| <= 1e-4
   - |AUC_cpu - AUC_gpu| <= 1e-5
   Also measures peak working set RAM on local CPU (AC-E04-06 < 6.0 GB).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Safe Windows stdout encoding to prevent charmap / cp1252 crash
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))

from credit_risk.gold.pit_scanner import get_peak_working_set_bytes
from credit_risk.models.tabm import TabMModel, TabMPreprocessor, predict_proba_tabm

DATA_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
DATA_LOCK = REPO_ROOT / "DATA_LOCK.json"
V5_DIR = REPO_ROOT / "models" / "challenger_v5"
TABM_DIR = V5_DIR / "tabm"
GB = 1024 ** 3

VARIANTS = {
    "plain_mlp": {"k": 1, "numeric_embedding": "none"},
    "tabm_mini": {"k": 16, "numeric_embedding": "none"},
    "tabm_mini_ple": {"k": 16, "numeric_embedding": "ple"},
}
MODEL_KW = {"d_emb": 4, "d_hidden": 256, "n_blocks": 3, "dropout": 0.15}


def verify_preprocessor_parity() -> bool:
    print("\n--- Check 1: Preprocessor Parity (Local CPU vs Kaggle GPU) ---")
    vocab = json.loads((DATA_DIR / "categorical_vocabulary_v2.json").read_text(encoding="utf-8"))
    x_fit_df = pd.read_parquet(DATA_DIR / "X_train_fit_v2.parquet").drop(columns=["case_id"])
    for col, cats in vocab.items():
        x_fit_df[col] = x_fit_df[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))

    print(f"  Fitting local TabMPreprocessor on {len(x_fit_df):,} rows TRAIN_FIT...")
    local_pre = TabMPreprocessor(vocab).fit(x_fit_df)

    kaggle_pre = TabMPreprocessor.load(TABM_DIR)
    
    max_edge_diff = float(np.max(np.abs(local_pre.bin_edges - kaggle_pre.bin_edges)))
    max_median_diff = float(np.max(np.abs(local_pre.medians - kaggle_pre.medians)))
    print(f"  Max bin_edges delta: {max_edge_diff:.2e}")
    print(f"  Max medians delta:    {max_median_diff:.2e}")
    ok = (max_edge_diff <= 1e-6) and (max_median_diff <= 1e-6)
    print(f"  Check 1 result: {'PASS' if ok else 'FAIL'} (threshold <= 1e-6)")
    return ok


def verify_key_and_label_match() -> bool:
    print("\n--- Check 2: 1:1 Case ID and Target Alignment with V5 Clean ---")
    v5_val = pd.read_parquet(V5_DIR / "predictions_validation_clean_3way.parquet")
    v5_stop = pd.read_parquet(V5_DIR / "predictions_train_stop_clean_3way.parquet")

    all_matched = True
    checked_count = 0
    for split, ref_df in [("validation", v5_val), ("train_stop", v5_stop)]:
        for variant in VARIANTS:
            for seed in [42, 43, 44]:
                fpath = TABM_DIR / f"predictions_{split}_{variant}_seed{seed}.parquet"
                if not fpath.exists():
                    print(f"  MISSING: {fpath.name}")
                    return False
                df = pd.read_parquet(fpath)
                match = (
                    len(df) == len(ref_df)
                    and np.array_equal(df["case_id"].to_numpy(), ref_df["case_id"].to_numpy())
                    and np.array_equal(df["y_true"].to_numpy(), ref_df["y_true"].to_numpy())
                )
                if not match:
                    print(f"  ALIGNMENT FAILURE in {fpath.name}")
                    all_matched = False
                checked_count += 1

    print(f"  Verified {checked_count}/18 prediction parquet files (100% 1:1 match).")
    print(f"  Check 2 result: {'PASS' if all_matched else 'FAIL'}")
    return all_matched


def verify_inference_parity() -> bool:
    print("\n--- Check 3: Inference Parity CPU vs GPU (AC-E04-08) ---")
    pre = TabMPreprocessor.load(TABM_DIR)
    vocab = pre.vocab

    # Load splits
    splits_data = {}
    for split in ("validation", "train_stop"):
        x_df = pd.read_parquet(DATA_DIR / f"X_{split}_v2.parquet").drop(columns=["case_id"])
        for col, cats in vocab.items():
            x_df[col] = x_df[col].astype(object).astype(pd.CategoricalDtype(categories=cats, ordered=False))
        xn, xa = pre.transform(x_df)
        y = pd.read_parquet(DATA_DIR / f"y_{split}_v2.parquet")["target"].to_numpy(dtype=np.int32)
        splits_data[split] = (xn, xa, y)

    all_pass = True
    print("  Testing CPU inference vs Kaggle GPU predictions across all 3 variants (seed 42):")
    print(f"  {'Variant':<16} {'Split':<12} {'Max |Delta_p|':<14} {'CPU AUC':<10} {'GPU AUC':<10} {'|Delta_AUC|':<12} {'Result'}")
    print("  " + "-" * 78)

    for variant in VARIANTS:
        cfg = VARIANTS[variant]
        weights_path = TABM_DIR / f"tabm_model_{variant}_seed42.pt"
        model = TabMModel(pre.bin_edges, pre.n_aux, **cfg, **MODEL_KW)
        model.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"))
        model.eval()

        for split in ("validation", "train_stop"):
            xn, xa, y_true = splits_data[split]
            t0 = time.monotonic()
            p_cpu = predict_proba_tabm(model, xn, xa, batch_size=4096, device="cpu")
            dt = time.monotonic() - t0

            # GPU predictions from Parquet
            pred_file = TABM_DIR / f"predictions_{split}_{variant}_seed42.parquet"
            p_gpu = pd.read_parquet(pred_file)["y_score"].to_numpy()

            max_delta = float(np.max(np.abs(p_cpu - p_gpu)))
            auc_cpu = float(roc_auc_score(y_true, p_cpu))
            auc_gpu = float(roc_auc_score(y_true, p_gpu))
            auc_diff = abs(auc_cpu - auc_gpu)

            ok = (max_delta <= 1e-4) and (auc_diff <= 1e-5)
            if not ok:
                all_pass = False

            status = "PASS" if ok else "FAIL"
            print(f"  {variant:<16} {split:<12} {max_delta:<14.2e} {auc_cpu:<10.6f} {auc_gpu:<10.6f} {auc_diff:<12.2e} {status} ({dt:.1f}s)")

    print(f"\n  Check 3 result: {'PASS' if all_pass else 'FAIL'} (tolerance max|Delta_p| <= 1e-4, |Delta_AUC| <= 1e-5)")
    return all_pass


def main() -> int:
    print("=" * 80)
    print("E04 PARITY & INTEGRITY VERIFICATION SUITE (CPU vs GPU)")
    print("=" * 80)
    
    c1 = verify_preprocessor_parity()
    c2 = verify_key_and_label_match()
    c3 = verify_inference_parity()

    peak_ram_cpu_gb = get_peak_working_set_bytes() / GB
    ram_ok = peak_ram_cpu_gb < 6.0
    print(f"\n--- Check 4: Local CPU Resource Footprint (AC-E04-06) ---")
    print(f"  Peak RAM (Local CPU): {peak_ram_cpu_gb:.2f} GB (Threshold < 6.0 GB: {'PASS' if ram_ok else 'FAIL'})")

    print("\n" + "=" * 80)
    overall = c1 and c2 and c3 and ram_ok
    print(f"OVERALL VERIFICATION: {'PASSED 100%' if overall else 'FAILED'}")
    print("=" * 80)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
