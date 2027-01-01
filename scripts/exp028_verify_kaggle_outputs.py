"""DEC-EXP-028 Stage 3 Local Verifier: Zero-Pickle, SHA-256, GPU->CPU Parity, OOF PSI, DeLong+Holm & USS Gate.

Verifies Kaggle GPU outputs on Windows 16 GB local CPU without retraining or TEST access:
  - AC-E28-01: `test_rows == 0`, `0` `.pkl`/`.pt`/`.pth`/`.joblib` files, `100%` SHA-256 manifest verification.
  - AC-E28-06: Independently verifies `PSI(OOF -> TRAIN_STOP) < 0.10` on all stack input logits.
  - AC-E28-07: Independently recomputes VALIDATION ROC-AUC & 7-pair DeLong + Holm-Bonferroni (`m = 7`).
  - AC-E28-08: Loads `.npz` (`allow_pickle=False`) weights on local CPU and verifies cross-platform parity:
               `E28-A` & `E28-F` `max|Δp| <= 1e-12`; `E28-B/C/D/E` `max|Δp| <= 5e-4`, `|ΔAUC| <= 5e-5`.
  - AC-E28-09: Peak USS `< 2.50 GB` on Windows 16 GB local machine.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import psutil
import pyarrow.dataset as pds
from scipy import stats
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from credit_risk.features.pit_v2_contract import E27_D_COLUMNS  # noqa: E402
from credit_risk.features.representation_contracts import (  # noqa: E402
    DEC_ID_EXP028,
    PREREGISTERED_E28_DELONG_PAIRS,
)
from credit_risk.models.calibration import PROB_MAX, PROB_MIN, ProbabilityCalibrator, _safe_logit  # noqa: E402
from credit_risk.models.ensemble import MultiFamilyEnsemble  # noqa: E402
from credit_risk.models.multi_rep import (  # noqa: E402
    AttentionDeepSetsModel,
    CaseAnchorPreprocessor,
    ContractSetPreprocessor,
    DualStreamGRUModel,
    HeteroEgoGNN2Hop,
    LinearCreditModel,
    LinearTabularPreprocessor,
    PaymentMonthPreprocessor,
    SequenceStreamPreprocessor,
    build_contract_set_store,
    build_dual_sequence_store,
    build_hetero_2hop_graph_store,
    load_state_dict_npz,
    predict_deepsets,
    predict_dual_gru,
    predict_hetero_2hop,
)
from credit_risk.models.tabm import TabMModel, TabMPreprocessor, predict_proba_tabm  # noqa: E402

GB = 1024 ** 3
USS_CAP_GB = 2.50
LINEAR_PARITY_TOL = 1e-12
NEURAL_PARITY_PROB_TOL = 5e-4
NEURAL_PARITY_AUC_TOL = 5e-5
METRIC_REPRO_TOL = 1e-5
OOF_PSI_CAP = 0.10
REQUIRED_E28_MODELS: tuple[str, ...] = ("E28-A", "E28-B", "E28-C", "E28-D", "E28-E", "E28-F")


def _within_tol(a: float, b: Any, tol: float = METRIC_REPRO_TOL) -> bool:
    """NaN-safe numerical tolerance check (missing/None/NaN/Inf always returns False)."""
    if b is None:
        return False
    try:
        bv = float(b)
    except (TypeError, ValueError):
        return False
    return math.isfinite(a) and math.isfinite(bv) and abs(a - bv) <= tol


def _delong_paired_local(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict[str, float]:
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


def _holm_bonferroni_local(pvals: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        out[k] = {"p_raw": p, "p_adj": adj, "reject_alpha_0_05": bool(adj < alpha)}
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _psi_numeric(base: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    b_fin, c_fin = base[np.isfinite(base)], cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(b_fin, np.linspace(0.0, 1.0, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b_cnt = np.append(np.histogram(b_fin, bins=edges)[0].astype(np.float64), float(np.sum(~np.isfinite(base))))
    c_cnt = np.append(np.histogram(c_fin, bins=edges)[0].astype(np.float64), float(np.sum(~np.isfinite(cur))))
    p = np.maximum(b_cnt / max(1.0, b_cnt.sum()), 1e-4)
    p /= p.sum()
    q = np.maximum(c_cnt / max(1.0, c_cnt.sum()), 1e-4)
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def verify_e28_kaggle_outputs(
    kaggle_out_dir: Path,
    e27_dataset_dir: Path,
    e28_dataset_dir: Path,
    report_out_path: Path | None = None,
    *,
    neural_parity_sample_n: int = 5000,
    oof_psi_cap: float = OOF_PSI_CAP,
) -> dict[str, Any]:
    t0 = time.monotonic()
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss / GB
    peak_uss = proc.memory_full_info().uss / GB

    def _track() -> None:
        nonlocal peak_rss, peak_uss
        peak_rss = max(peak_rss, proc.memory_info().rss / GB)
        peak_uss = max(peak_uss, proc.memory_full_info().uss / GB)

    # AC-E28-01: Zero pickle / zero .pt / 100% SHA-256 verification
    bad_files = [
        str(p)
        for p in kaggle_out_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pkl", ".pickle", ".pt", ".pth", ".joblib")
    ]
    if bad_files:
        raise RuntimeError(f"Forbidden pickle/torch binary files found: {bad_files}")

    manifest = json.loads((kaggle_out_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        raise PermissionError(f"SAFE-01 violation: artifact_manifest test_rows={manifest.get('test_rows')}")
    for rel, meta in manifest["files"].items():
        fp = kaggle_out_dir / rel
        if not fp.is_file() or sha256_file(fp) != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on output file: {rel}")

    # Load VALIDATION inputs for independent CPU parity
    x_val = pd.read_parquet(e27_dataset_dir / "X_validation_exp027.parquet", columns=["case_id", *E27_D_COLUMNS])
    y_val_df = pd.read_parquet(e27_dataset_dir / "y_validation_exp027.parquet")
    val_ids = y_val_df["case_id"].to_numpy(dtype=np.int64)
    y_val = y_val_df["target"].to_numpy(dtype=np.int32)
    val_meta = pd.read_parquet(e28_dataset_dir / "rep_case_meta_pit_v2.parquet").set_index("case_id").loc[val_ids].reset_index()

    rng = np.random.default_rng(20270102)
    sample_idx = np.sort(rng.choice(len(val_ids), size=min(neural_parity_sample_n, len(val_ids)), replace=False))
    sub_ids = val_ids[sample_idx]
    sub_x_val = x_val.iloc[sample_idx].reset_index(drop=True)
    sub_meta = val_meta.iloc[sample_idx].reset_index(drop=True)
    sub_y = y_val[sample_idx]
    _track()

    models_dir = kaggle_out_dir / "models"
    parity_checks: dict[str, Any] = {}
    all_passed = True

    # 1. E28-A Linear LR full VALIDATION CPU parity
    if (models_dir / "E28-A" / "artifacts" / "lr_weights.npz").is_file():
        m_dir = models_dir / "E28-A"
        prep = LinearTabularPreprocessor.load(m_dir / "artifacts")
        lr = LinearCreditModel.load(m_dir / "artifacts")
        cal = ProbabilityCalibrator.from_dict(json.loads((m_dir / "calibrator.json").read_text(encoding="utf-8")))
        raw_loc = lr.predict_proba(prep.transform(x_val))
        cal_loc = cal.predict_proba(raw_loc)
        k_df = pd.read_parquet(m_dir / "predictions_validation.parquet")
        max_raw = float(np.max(np.abs(raw_loc - k_df["raw_pd"].to_numpy(dtype=np.float64))))
        max_cal = float(np.max(np.abs(cal_loc - k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        ok = max_raw <= LINEAR_PARITY_TOL and max_cal <= LINEAR_PARITY_TOL
        all_passed = all_passed and ok
        parity_checks["E28-A"] = {"passed": ok, "max_abs_raw_diff": max_raw, "max_abs_cal_diff": max_cal}
        _track()

    del x_val, val_meta
    gc.collect()

    # 2. E28-B TabM-mini + PLE CPU parity on sample
    if (models_dir / "E28-B" / "preprocessor" / "preprocessor_meta.json").is_file():
        m_dir = models_dir / "E28-B"
        prep = TabMPreprocessor.load(m_dir / "preprocessor")
        xn, xa = prep.transform(sub_x_val[list(E27_D_COLUMNS)])
        cal = ProbabilityCalibrator.from_dict(json.loads((m_dir / "calibrator.json").read_text(encoding="utf-8")))
        w_files = sorted(m_dir.glob("weights_seed*.npz"))
        seed_raws = []
        for wf in w_files:
            sd_str = wf.stem.replace("weights_seed", "")
            meta = json.loads((m_dir / f"model_meta_seed{sd_str}.json").read_text(encoding="utf-8"))
            mod = TabMModel(prep.bin_edges, prep.n_aux, k=meta["k"], d_emb=meta["d_emb"], d_hidden=meta["d_hidden"], n_blocks=meta["n_blocks"], dropout=meta["dropout"])
            load_state_dict_npz(mod, wf, device="cpu")
            seed_raws.append(predict_proba_tabm(mod, xn, xa, batch_size=2048, device="cpu"))
        raw_loc = np.mean(seed_raws, axis=0)
        cal_loc = cal.predict_proba(raw_loc)
        k_df = pd.read_parquet(m_dir / "predictions_validation.parquet").iloc[sample_idx]
        max_diff = float(np.max(np.abs(cal_loc - k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        auc_diff = abs(float(roc_auc_score(sub_y, cal_loc)) - float(roc_auc_score(sub_y, k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        ok = max_diff <= NEURAL_PARITY_PROB_TOL and auc_diff <= NEURAL_PARITY_AUC_TOL
        all_passed = all_passed and ok
        parity_checks["E28-B"] = {"passed": ok, "sample_n": len(sub_ids), "max_abs_cal_diff": max_diff, "abs_auc_diff": auc_diff}
        _track()

    # Load ONLY the sampled case_ids via PyArrow predicate pushdown (keeps Peak USS << 2.50 GB on 16 GB Windows)
    sub_ids_list = sub_ids.tolist()
    id_filter = pds.field("case_id").isin(sub_ids_list)
    prev_sub = pds.dataset(e28_dataset_dir / "seq_applprev_pit_v2.parquet", format="parquet").to_table(filter=id_filter).to_pandas()
    mon_sub = pds.dataset(e28_dataset_dir / "seq_cba2_active_monthly_pit_v2.parquet", format="parquet").to_table(filter=id_filter).to_pandas()
    ct_sub = pds.dataset(e28_dataset_dir / "set_bureau_contracts_active_pit_v2.parquet", format="parquet").to_table(filter=id_filter).to_pandas()
    pay_sub = pds.dataset(e28_dataset_dir / "graph_payment_months_active_pit_v2.parquet", format="parquet").to_table(filter=id_filter).to_pandas()
    _track()

    # 3. E28-C Dual-Stream GRU CPU parity
    if (models_dir / "E28-C" / "preprocessor.json").is_file():
        m_dir = models_dir / "E28-C"
        p_cfg = json.loads((m_dir / "preprocessor.json").read_text(encoding="utf-8"))
        ca = CaseAnchorPreprocessor.from_dict(p_cfg["case_anchor"])
        sp = SequenceStreamPreprocessor.from_dict(p_cfg["sequence"])
        st = build_dual_sequence_store(sub_ids, ca.transform(sub_x_val, sub_meta), prev_sub, mon_sub, sp)
        cal = ProbabilityCalibrator.from_dict(json.loads((m_dir / "calibrator.json").read_text(encoding="utf-8")))
        seed_raws = []
        for wf in sorted(m_dir.glob("weights_seed*.npz")):
            sd_str = wf.stem.replace("weights_seed", "")
            meta = json.loads((m_dir / f"model_meta_seed{sd_str}.json").read_text(encoding="utf-8"))
            mod = DualStreamGRUModel(d_case=meta["d_case"], hidden=meta["hidden"], num_layers=meta["num_layers"], dropout=meta["dropout"])
            load_state_dict_npz(mod, wf, device="cpu")
            seed_raws.append(predict_dual_gru(mod, st, batch_size=2048, device="cpu")["prob"])
        cal_loc = cal.predict_proba(np.mean(seed_raws, axis=0))
        k_df = pd.read_parquet(m_dir / "predictions_validation.parquet").iloc[sample_idx]
        max_diff = float(np.max(np.abs(cal_loc - k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        auc_diff = abs(float(roc_auc_score(sub_y, cal_loc)) - float(roc_auc_score(sub_y, k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        ok = max_diff <= NEURAL_PARITY_PROB_TOL and auc_diff <= NEURAL_PARITY_AUC_TOL
        all_passed = all_passed and ok
        parity_checks["E28-C"] = {"passed": ok, "sample_n": len(sub_ids), "max_abs_cal_diff": max_diff, "abs_auc_diff": auc_diff}

    # 4. E28-D Attention-DeepSets CPU parity
    if (models_dir / "E28-D" / "preprocessor.json").is_file():
        m_dir = models_dir / "E28-D"
        p_cfg = json.loads((m_dir / "preprocessor.json").read_text(encoding="utf-8"))
        ca = CaseAnchorPreprocessor.from_dict(p_cfg["case_anchor"])
        cp = ContractSetPreprocessor.from_dict(p_cfg["contracts"])
        st = build_contract_set_store(sub_ids, ca.transform(sub_x_val, sub_meta), ct_sub, cp)
        cal = ProbabilityCalibrator.from_dict(json.loads((m_dir / "calibrator.json").read_text(encoding="utf-8")))
        seed_raws = []
        for wf in sorted(m_dir.glob("weights_seed*.npz")):
            sd_str = wf.stem.replace("weights_seed", "")
            meta = json.loads((m_dir / f"model_meta_seed{sd_str}.json").read_text(encoding="utf-8"))
            mod = AttentionDeepSetsModel(d_case=meta["d_case"], hidden=meta["hidden"], dropout=meta["dropout"])
            load_state_dict_npz(mod, wf, device="cpu")
            seed_raws.append(predict_deepsets(mod, st, batch_size=2048, device="cpu")["prob"])
        cal_loc = cal.predict_proba(np.mean(seed_raws, axis=0))
        k_df = pd.read_parquet(m_dir / "predictions_validation.parquet").iloc[sample_idx]
        max_diff = float(np.max(np.abs(cal_loc - k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        auc_diff = abs(float(roc_auc_score(sub_y, cal_loc)) - float(roc_auc_score(sub_y, k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        ok = max_diff <= NEURAL_PARITY_PROB_TOL and auc_diff <= NEURAL_PARITY_AUC_TOL
        all_passed = all_passed and ok
        parity_checks["E28-D"] = {"passed": ok, "sample_n": len(sub_ids), "max_abs_cal_diff": max_diff, "abs_auc_diff": auc_diff}

    # 5. E28-E 2-Hop HeteroEgoGNN CPU parity
    if (models_dir / "E28-E" / "preprocessor.json").is_file():
        m_dir = models_dir / "E28-E"
        p_cfg = json.loads((m_dir / "preprocessor.json").read_text(encoding="utf-8"))
        ca = CaseAnchorPreprocessor.from_dict(p_cfg["case_anchor"])
        sp = SequenceStreamPreprocessor.from_dict(p_cfg["sequence_prev"])
        cp = ContractSetPreprocessor.from_dict(p_cfg["contracts"])
        pp = PaymentMonthPreprocessor.from_dict(p_cfg["payment_months"])
        st = build_hetero_2hop_graph_store(sub_ids, ca.transform(sub_x_val, sub_meta), prev_sub, ct_sub, pay_sub, prev_prep=sp, ct_prep=cp, pay_prep=pp)
        cal = ProbabilityCalibrator.from_dict(json.loads((m_dir / "calibrator.json").read_text(encoding="utf-8")))
        seed_raws = []
        for wf in sorted(m_dir.glob("weights_seed*.npz")):
            sd_str = wf.stem.replace("weights_seed", "")
            meta = json.loads((m_dir / f"model_meta_seed{sd_str}.json").read_text(encoding="utf-8"))
            mod = HeteroEgoGNN2Hop(d_case=meta["d_case"], h=meta["h"], dropout=meta["dropout"])
            load_state_dict_npz(mod, wf, device="cpu")
            seed_raws.append(predict_hetero_2hop(mod, st, batch_size=1024, device="cpu")["prob"])
        cal_loc = cal.predict_proba(np.mean(seed_raws, axis=0))
        k_df = pd.read_parquet(m_dir / "predictions_validation.parquet").iloc[sample_idx]
        max_diff = float(np.max(np.abs(cal_loc - k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        auc_diff = abs(float(roc_auc_score(sub_y, cal_loc)) - float(roc_auc_score(sub_y, k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        ok = max_diff <= NEURAL_PARITY_PROB_TOL and auc_diff <= NEURAL_PARITY_AUC_TOL
        all_passed = all_passed and ok
        parity_checks["E28-E"] = {"passed": ok, "sample_n": len(sub_ids), "max_abs_cal_diff": max_diff, "abs_auc_diff": auc_diff}

    # 6. E28-F Ensemble full VALIDATION exact parity & AC-E28-06 OOF->STOP PSI check
    oof_psi_local: dict[str, float] = {}
    oof_psi_ok = True
    if (models_dir / "E28-F" / "ensemble_params.json").is_file():
        ens = MultiFamilyEnsemble.from_json(models_dir / "E28-F" / "ensemble_params.json")
        cal = ProbabilityCalibrator.from_dict(json.loads((models_dir / "E28-F" / "calibrator.json").read_text(encoding="utf-8")))
        score_dict: dict[str, np.ndarray] = {}
        for mname in ens.model_names:
            if mname == "E27-D":
                df_v = pd.read_parquet(e28_dataset_dir / "ref_e27_d_predictions_validation.parquet")
                df_s = pd.read_parquet(e28_dataset_dir / "ref_e27_d_predictions_train_stop.parquet")
                df_o = pd.read_parquet(models_dir / "E27-D-OOF" / "predictions_oof.parquet")
                score_dict[mname] = np.clip(df_v["raw_pd"].to_numpy(dtype=np.float64), PROB_MIN, PROB_MAX)
                psi_v = _psi_numeric(_safe_logit(df_o["raw_pd"].to_numpy(dtype=np.float64)), _safe_logit(df_s["raw_pd"].to_numpy(dtype=np.float64)))
            else:
                df_v = pd.read_parquet(models_dir / mname / "predictions_validation.parquet")
                df_s = pd.read_parquet(models_dir / mname / "predictions_train_stop.parquet")
                df_o = pd.read_parquet(models_dir / mname / "predictions_oof.parquet")
                score_dict[mname] = np.clip(df_v["raw_pd"].to_numpy(dtype=np.float64), PROB_MIN, PROB_MAX)
                psi_v = _psi_numeric(_safe_logit(df_o["raw_pd"].to_numpy(dtype=np.float64)), _safe_logit(df_s["raw_pd"].to_numpy(dtype=np.float64)))
            oof_psi_local[mname] = round(psi_v, 6)
            if psi_v >= oof_psi_cap:
                oof_psi_ok = False
        raw_loc = ens.predict_proba(score_dict)
        cal_loc = cal.predict_proba(raw_loc)
        k_df = pd.read_parquet(models_dir / "E28-F" / "predictions_validation.parquet")
        max_cal = float(np.max(np.abs(cal_loc - k_df["calibrated_pd"].to_numpy(dtype=np.float64))))
        ok = max_cal <= LINEAR_PARITY_TOL
        all_passed = all_passed and ok
        parity_checks["E28-F"] = {"passed": ok, "max_abs_cal_diff": max_cal, "members": ens.model_names}

    # 7. Fail-closed completeness check (M3): ALL 6 E28 models + E27-D-OOF must be present & parity-checked
    missing_models = [m for m in REQUIRED_E28_MODELS if m not in parity_checks]
    if not (models_dir / "E27-D-OOF" / "predictions_oof.parquet").is_file():
        missing_models.append("E27-D-OOF")
    required_models_ok = len(missing_models) == 0

    # 8. Independent full-VALIDATION ROC-AUC & 7-pair DeLong + Holm-Bonferroni (m = 7) recomputation (M3)
    ablation = json.loads((kaggle_out_dir / "ablation_metrics.json").read_text(encoding="utf-8"))
    val_case_ids = y_val_df["case_id"].to_numpy(dtype=np.int64)

    def _load_val_cal(path: Path) -> np.ndarray | None:
        if not path.is_file():
            return None
        df = pd.read_parquet(path)
        if not np.array_equal(df["case_id"].to_numpy(dtype=np.int64), val_case_ids):
            df = df.set_index("case_id").loc[val_case_ids].reset_index()
        return np.clip(df["calibrated_pd"].to_numpy(dtype=np.float64), PROB_MIN, PROB_MAX)

    pred_paths: dict[str, Path] = {
        "E27-D": e28_dataset_dir / "ref_e27_d_predictions_validation.parquet",
        "E27-D-RES": e28_dataset_dir / "ref_e27_d_res_predictions_validation.parquet",
        "E28-A": models_dir / "E28-A" / "predictions_validation.parquet",
        "E28-B": models_dir / "E28-B" / "predictions_validation.parquet",
        "E28-C": models_dir / "E28-C" / "predictions_validation.parquet",
        "E28-D": models_dir / "E28-D" / "predictions_validation.parquet",
        "E28-E": models_dir / "E28-E" / "predictions_validation.parquet",
        "E28-F": models_dir / "E28-F" / "predictions_validation.parquet",
        "E28-F-TabOnly": models_dir / "E28-F" / "E28-F-TabOnly" / "predictions_validation.parquet",
        "E27-D+E28-C": models_dir / "E28-F" / "E27-D+E28-C" / "predictions_validation.parquet",
        "E27-D+E28-D": models_dir / "E28-F" / "E27-D+E28-D" / "predictions_validation.parquet",
        "E27-D+E28-E": models_dir / "E28-F" / "E27-D+E28-E" / "predictions_validation.parquet",
    }
    local_val_scores: dict[str, np.ndarray] = {}
    for k, p in pred_paths.items():
        arr = _load_val_cal(p)
        if arr is not None:
            local_val_scores[k] = arr

    auc_repro_mismatches: dict[str, Any] = {}
    reported_models = ablation.get("models", {})
    for k in pred_paths:
        if k not in local_val_scores or k not in reported_models:
            auc_repro_mismatches[k] = {"error": "missing_parquet_or_reported_metric"}
            continue
        loc_auc = round(float(roc_auc_score(y_val, local_val_scores[k])), 6)
        rep_auc = reported_models[k].get("val_roc_auc")
        if not _within_tol(loc_auc, rep_auc, METRIC_REPRO_TOL):
            auc_repro_mismatches[k] = {"local_auc": loc_auc, "reported_auc": rep_auc}
    auc_repro_ok = len(auc_repro_mismatches) == 0

    delong_repro_mismatches: dict[str, Any] = {}
    local_pvals: dict[str, float] = {}
    rep_delong = ablation.get("delong_paired", {})
    for pname, m1, m2, _lvl in PREREGISTERED_E28_DELONG_PAIRS:
        if m1 not in local_val_scores or m2 not in local_val_scores:
            delong_repro_mismatches[pname] = {"error": f"missing_pair_models:{m1},{m2}"}
            continue
        loc_dl = _delong_paired_local(y_val, local_val_scores[m1], local_val_scores[m2])
        local_pvals[pname] = loc_dl["p_value"]
        rep_dl = rep_delong.get(pname)
        if not isinstance(rep_dl, dict) or rep_dl.get("status") == "MISSING_MODEL_CONSERVATIVE_P1":
            delong_repro_mismatches[pname] = {"error": "missing_or_placeholder_delong_entry"}
            continue
        if not (
            _within_tol(loc_dl["auc_diff"], rep_dl.get("auc_diff"), METRIC_REPRO_TOL)
            and _within_tol(loc_dl["p_value"], rep_dl.get("p_value"), METRIC_REPRO_TOL)
        ):
            delong_repro_mismatches[pname] = {"local": loc_dl, "reported": rep_dl}

    rep_holm = ablation.get("holm_bonferroni", {})
    holm_repro_mismatches: dict[str, Any] = {}
    if len(local_pvals) == len(PREREGISTERED_E28_DELONG_PAIRS):
        loc_holm = _holm_bonferroni_local(local_pvals, alpha=0.05)
        for pname, lh in loc_holm.items():
            rh = rep_holm.get(pname)
            if not isinstance(rh, dict):
                holm_repro_mismatches[pname] = {"error": "missing_holm_entry"}
                continue
            if not (
                _within_tol(lh["p_adj"], rh.get("p_adj"), METRIC_REPRO_TOL)
                and bool(lh["reject_alpha_0_05"]) == bool(rh.get("reject_alpha_0_05"))
            ):
                holm_repro_mismatches[pname] = {"local": lh, "reported": rh}
    else:
        holm_repro_mismatches["_family"] = {"error": f"incomplete_delong_pairs:{len(local_pvals)}/7"}

    holm_ok = (
        len(rep_holm) == len(PREREGISTERED_E28_DELONG_PAIRS)
        and len(delong_repro_mismatches) == 0
        and len(holm_repro_mismatches) == 0
    )
    gc.collect()
    _track()
    uss_ok = peak_uss < USS_CAP_GB
    all_passed = all_passed and required_models_ok and auc_repro_ok and holm_ok and oof_psi_ok and uss_ok

    report = {
        "dec_id": DEC_ID_EXP028,
        "test_rows": 0,
        "all_passed": all_passed,
        "required_models_ok": required_models_ok,
        "missing_models": missing_models,
        "auc_repro_ok": auc_repro_ok,
        "auc_repro_mismatches": auc_repro_mismatches,
        "uss_gate_ok": uss_ok,
        "holm_m7_ok": holm_ok,
        "delong_repro_mismatches": delong_repro_mismatches,
        "holm_repro_mismatches": holm_repro_mismatches,
        "oof_psi_gate_ok": oof_psi_ok,
        "oof_psi_cap": oof_psi_cap,
        "oof_to_stop_logit_psi_local": oof_psi_local,
        "peak_rss_gb": round(peak_rss, 3),
        "peak_uss_gb": round(peak_uss, 3),
        "runtime_sec": round(time.monotonic() - t0, 2),
        "parity_checks": parity_checks,
    }
    if report_out_path is not None:
        report_out_path.parent.mkdir(parents=True, exist_ok=True)
        report_out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="DEC-EXP-028 Independent Local Verifier")
    parser.add_argument("--kaggle-out-dir", type=Path, required=True)
    parser.add_argument("--e27-dataset-dir", type=Path, default=REPO_ROOT / "data" / "kaggle_packages" / "dec_exp_027_pit_v2")
    parser.add_argument("--e28-dataset-dir", type=Path, default=REPO_ROOT / "data" / "kaggle_packages" / "dec_exp_028_multi_rep")
    parser.add_argument("--report-out", type=Path, default=REPO_ROOT / "reports" / "experiments" / "dec028_multi_rep" / "local_verification_report.json")
    args = parser.parse_args()
    rep = verify_e28_kaggle_outputs(args.kaggle_out_dir, args.e27_dataset_dir, args.e28_dataset_dir, args.report_out)
    print(json.dumps(rep, indent=2))
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
