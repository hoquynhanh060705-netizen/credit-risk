"""Experiment E02: Probability Calibration for Challenger V5 Clean.

Fits 3 probability calibrators (Platt, Intercept-only Shift, Isotonic Regression)
strictly on TRAIN_STOP (241,856 rows, 2019 data) and evaluates them on
VALIDATION (226,794 rows, 2020 data).

Outputs audited benchmark report, JSON calibration parameters, and calibrated
predictions while strictly preserving SAFE-01 data boundaries.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Restrict threading
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Ensure src is on path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from credit_risk.gold.pit_scanner import get_peak_working_set_bytes
from credit_risk.models import benchmark
from credit_risk.models.calibration import (
    ProbabilityCalibrator,
    compute_monthly_calibration_summary,
    evaluate_calibration_metrics,
)

MODEL_DIR = REPO_ROOT / "models" / "challenger_v5"
DATA_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
OUT_CAL_DIR = MODEL_DIR / "calibrated"
REPORT_DIR = REPO_ROOT / "reports" / "experiments"


def run_e02_experiment() -> dict[str, Any]:
    start_time = time.monotonic()

    print("=================================================================")
    print(" Running Experiment E02: Probability Calibration for V5 Clean")
    print("=================================================================")

    # 1. Load V5 Clean model via UTF-8 string to prevent Windows Unicode path issues
    model_txt_path = MODEL_DIR / "model_clean_3way.txt"
    if not model_txt_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_txt_path}")
    print(f"Loading booster from {model_txt_path.name}...")
    model_str = model_txt_path.read_text(encoding="utf-8")
    booster = lgb.Booster(model_str=model_str)

    # 2. Score TRAIN_STOP (241,856 rows)
    x_stop_path = DATA_DIR / "X_train_stop_v2.parquet"
    y_stop_path = DATA_DIR / "y_train_stop_v2.parquet"
    print(f"Loading and scoring TRAIN_STOP ({x_stop_path.name})...")
    x_stop = pd.read_parquet(x_stop_path)
    if "case_id" in x_stop.columns:
        x_stop = x_stop.drop(columns=["case_id"])
    y_stop = pd.read_parquet(y_stop_path)["target"].to_numpy(dtype=np.int32)

    # Restore categorical columns from frozen vocabulary
    vocab_file = DATA_DIR / "categorical_vocabulary_v2.json"
    if vocab_file.is_file():
        vocab = json.loads(vocab_file.read_text(encoding="utf-8"))
        for col, categories in vocab.items():
            if col in x_stop.columns:
                x_stop[col] = x_stop[col].astype(pd.CategoricalDtype(categories=categories, ordered=False))

    # Score in batch
    s_stop = booster.predict(x_stop)
    del x_stop
    import gc
    gc.collect()

    print(f"TRAIN_STOP scored: {len(s_stop)} rows. Peak working set so far: {get_peak_working_set_bytes() / 1024**2:.1f} MB.")

    # 3. Load VALIDATION predictions
    val_preds_path = MODEL_DIR / "predictions_validation_clean_3way.parquet"
    print(f"Loading VALIDATION predictions from {val_preds_path.name}...")
    df_val = pd.read_parquet(val_preds_path)
    s_val = df_val["y_score"].to_numpy(dtype=np.float64)
    y_val = df_val["y_true"].to_numpy(dtype=np.int32)
    dates_val = df_val["date_decision"]
    case_ids_val = df_val["case_id"]

    # Calculate base rates
    stop_default_rate = float(np.mean(y_stop))
    val_default_rate = float(np.mean(y_val))
    print(f"Empirical Default Rates: TRAIN_STOP (2019) = {stop_default_rate * 100:.2f}%, "
          f"VALIDATION (2020) = {val_default_rate * 100:.2f}% "
          f"(Macro Shift: +{(val_default_rate - stop_default_rate)/stop_default_rate * 100:.1f}%)")

    # 4. Fit 3 Calibrators strictly on TRAIN_STOP
    print("\nFitting Calibrators on TRAIN_STOP...")
    calibrators: dict[str, ProbabilityCalibrator] = {}

    # Method 1: Platt Scaling (Full Logistic)
    cal_platt = ProbabilityCalibrator(method="platt").fit(s_stop, y_stop)
    calibrators["platt"] = cal_platt
    print(f"  Platt fitted: A={cal_platt.params['A']:.4f}, B={cal_platt.params['B']:.4f}")

    # Method 2: Intercept-only Shift (fixed A = 1.0)
    cal_shift = ProbabilityCalibrator(method="shift").fit(s_stop, y_stop)
    calibrators["shift"] = cal_shift
    print(f"  Intercept Shift fitted: b={cal_shift.params['b']:+.4f}")

    # Method 3: Isotonic Regression
    cal_iso = ProbabilityCalibrator(method="isotonic").fit(s_stop, y_stop)
    calibrators["isotonic"] = cal_iso
    print(f"  Isotonic fitted: {len(cal_iso.params['x_thresholds'])} thresholds")

    # 5. Predict calibrated probabilities on VALIDATION
    print("\nEvaluating on VALIDATION (226,794 rows)...")
    val_probs: dict[str, np.ndarray] = {
        "uncalibrated": s_val,
        "platt": cal_platt.predict_proba(s_val),
        "shift": cal_shift.predict_proba(s_val),
        "isotonic": cal_iso.predict_proba(s_val),
    }

    # 6. Compute metrics
    metrics_summary: dict[str, Any] = {}
    for name, probs in val_probs.items():
        m = evaluate_calibration_metrics(y_val, probs)
        metrics_summary[name] = {
            "roc_auc": m.roc_auc,
            "brier_score": m.brier_score,
            "log_loss": m.log_loss,
            "ece_quantile_10": m.expected_calibration_error,
            "mean_pd": m.mean_predicted_pd,
            "empirical_default_rate": m.empirical_default_rate,
            "overall_gap_pct": m.overall_gap_pct,
        }

    # Weekly Gini stability on mature weeks using benchmark module
    dates = pd.to_datetime(dates_val)
    week = ((dates - dates.min()).dt.days // 7).to_numpy()
    month_counts = dates.dt.strftime("%Y-%m").map(dates.dt.strftime("%Y-%m").value_counts())
    mature = ((dates < pd.Timestamp("2020-04-01")).to_numpy()) & (month_counts >= 10000).to_numpy()

    stability_block = benchmark._weekly_stability_block(y_val, val_probs, week, mature)
    for name in val_probs:
        metrics_summary[name]["weekly_gini_stability_mature"] = stability_block["models"][name]["stability"]
        metrics_summary[name]["weekly_gini_mean_mature"] = stability_block["models"][name]["mean_gini"]

    # Monthly breakdown
    monthly_breakdown = compute_monthly_calibration_summary(y_val, val_probs, dates_val)

    # 7. Check Acceptance Criteria
    auc_uncal = metrics_summary["uncalibrated"]["roc_auc"]
    brier_uncal = metrics_summary["uncalibrated"]["brier_score"]
    logloss_uncal = metrics_summary["uncalibrated"]["log_loss"]

    # Calculate average gap on mature months (2020-01 to 2020-03)
    mature_gaps: dict[str, float] = {}
    for name in val_probs:
        mature_entries = [m["models"][name]["gap_pct"] for m in monthly_breakdown if m["month"] < "2020-04"]
        mature_gaps[name] = float(np.mean([abs(g) for g in mature_entries]))

    raw_auc = {name: float(roc_auc_score(y_val, probs)) for name, probs in val_probs.items()}  # unrounded
    weeks_mature = stability_block["weeks"]
    weekly_g = {name: benchmark._weekly_gini(y_val[mature], probs[mature], week[mature], weeks_mature)
                for name, probs in val_probs.items()}
    gini_w_delta = {n: float(np.max(np.abs(weekly_g[n] - weekly_g["uncalibrated"]))) for n in ("platt", "shift", "isotonic")}
    stab_unrounded = {n: float(benchmark._stability(g)) for n, g in weekly_g.items()}
    iso_stab_delta = stab_unrounded["isotonic"] - stab_unrounded["uncalibrated"]

    ac_results = {
        "AC-E02-01A_platt_auc_invariance": bool(abs(raw_auc["platt"] - raw_auc["uncalibrated"]) <= 1e-6),
        "AC-E02-01A_shift_auc_invariance": bool(abs(raw_auc["shift"] - raw_auc["uncalibrated"]) <= 1e-6),
        "AC-E02-01B_isotonic_auc_cost_le_5e-4": bool(abs(raw_auc["isotonic"] - raw_auc["uncalibrated"]) <= 5e-4),
        "AC-E02-02_brier_reduction_platt": bool(metrics_summary["platt"]["brier_score"] < brier_uncal),
        "AC-E02-02_brier_reduction_shift": bool(metrics_summary["shift"]["brier_score"] < brier_uncal),
        "AC-E02-02_brier_reduction_isotonic": bool(metrics_summary["isotonic"]["brier_score"] < brier_uncal),
        "AC-E02-03_logloss_reduction_platt": bool(metrics_summary["platt"]["log_loss"] < logloss_uncal),
        "AC-E02-03_logloss_reduction_shift": bool(metrics_summary["shift"]["log_loss"] < logloss_uncal),
        "AC-E02-03_logloss_reduction_isotonic": bool(metrics_summary["isotonic"]["log_loss"] < logloss_uncal),
        "AC-E02-04_mature_gap_reduction_ge_4pct": bool(
            (mature_gaps["uncalibrated"] - mature_gaps["platt"]) >= 4.0
        ),
        "AC-E02-05A_platt_weekly_gini_preserved_le_1e-9": bool(gini_w_delta["platt"] <= 1e-9),
        "AC-E02-05A_shift_weekly_gini_preserved_le_1e-9": bool(gini_w_delta["shift"] <= 1e-9),
        "AC-E02-05B_isotonic_stability_within_v5_bootstrap_ci": bool(-0.0649 <= iso_stab_delta <= 0.0354),
    }

    wall_clock = time.monotonic() - start_time
    peak_ram = get_peak_working_set_bytes() / (1024 * 1024)  # true process peak, not end-of-run RSS
    ac_results["AC-E02-05_performance_le_30s"] = bool(wall_clock < 30.0)
    ac_results["AC-E02-05_ram_le_1500mb"] = bool(peak_ram < 1500.0)

    # 8. Save Artifacts
    OUT_CAL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Calibrator JSON parameters
    cal_params_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "baseline_model": "challenger_v5_clean_3way",
        "fit_dataset": "TRAIN_STOP (2019-11 to 2019-12)",
        "fit_rows": len(s_stop),
        "calibrators": {name: cal.to_dict() for name, cal in calibrators.items()},
        "recommended_calibrator": "platt",
    }
    cal_params_path = OUT_CAL_DIR / "calibrator_params.json"
    cal_params_path.write_text(json.dumps(cal_params_payload, indent=2), encoding="utf-8")

    # Calibrated predictions Parquet
    df_out = pd.DataFrame({
        "case_id": case_ids_val.values,
        "date_decision": dates_val.values,
        "y_true": y_val,
        "y_score_uncalibrated": s_val,
        "y_prob_platt": val_probs["platt"],
        "y_prob_shift": val_probs["shift"],
        "y_prob_isotonic": val_probs["isotonic"],
    })
    preds_out_path = OUT_CAL_DIR / "predictions_validation_calibrated.parquet"
    df_out.to_parquet(preds_out_path, index=False, compression="zstd")

    # Audit JSON report
    audit_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "E02_PROBABILITY_CALIBRATION",
        "spec_id": "SPEC-E02-PROBABILITY-CALIBRATION-V1",
        "wall_clock_seconds": round(wall_clock, 2),
        "peak_ram_mb": round(peak_ram, 1),
        "acceptance_criteria": ac_results,
        "overall_metrics": metrics_summary,
        "mature_months_mean_abs_gap_pct": mature_gaps,
        "unrounded_roc_auc": raw_auc,
        "max_abs_weekly_gini_delta_vs_uncalibrated": gini_w_delta,
        "isotonic_stability_delta_vs_uncalibrated": iso_stab_delta,
        "calibrator_params_summary": {"platt": {k: v for k, v in calibrators["platt"].params.items()},
                                      "shift": {k: v for k, v in calibrators["shift"].params.items()}},
        "base_rates": {"train_stop": stop_default_rate, "validation": val_default_rate},
        "monthly_breakdown": monthly_breakdown,
    }
    audit_json_path = REPORT_DIR / "e02_calibration_audit.json"
    audit_json_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    # Markdown audit report
    md_content = _generate_audit_markdown(audit_payload)
    audit_md_path = REPORT_DIR / "e02_calibration_audit.md"
    audit_md_path.write_text(md_content, encoding="utf-8")

    print("\n-----------------------------------------------------------------")
    print(f" Experiment E02 Completed in {wall_clock:.2f}s! Peak RAM: {peak_ram:.1f} MB.")
    print(f" Artifacts written to:")
    print(f"   • {cal_params_path}")
    print(f"   • {preds_out_path}")
    print(f"   • {audit_md_path}")
    print("-----------------------------------------------------------------")

    return audit_payload


def _generate_audit_markdown(payload: dict[str, Any]) -> str:
    m = payload["overall_metrics"]
    ac = payload["acceptance_criteria"]
    mb = payload["monthly_breakdown"]

    ac_rows = "\n".join([f"| `{k}` | **{'PASS' if v else 'FAIL'}** |" for k, v in ac.items()])

    month_rows = []
    for entry in mb:
        mo = entry["month"]
        rows = entry["rows"]
        rate = entry["actual_default_rate"]
        u = entry["models"]["uncalibrated"]
        p = entry["models"]["platt"]
        s = entry["models"]["shift"]
        iso = entry["models"]["isotonic"]
        month_rows.append(
            f"| {mo} | {rows:,} | {rate*100:.2f}% | "
            f"{u['mean_pd']*100:.2f}% ({u['gap_pct']:+.1f}%) | "
            f"{p['mean_pd']*100:.2f}% ({p['gap_pct']:+.1f}%) | "
            f"{s['mean_pd']*100:.2f}% ({s['gap_pct']:+.1f}%) | "
            f"{iso['mean_pd']*100:.2f}% ({iso['gap_pct']:+.1f}%) |"
        )
    months_table = "\n".join(month_rows)

    ub, pb = m["uncalibrated"], m["platt"]
    gaps = payload["mature_months_mean_abs_gap_pct"]
    pl = payload["calibrator_params_summary"]["platt"]
    rates = payload["base_rates"]
    verdict = (
        f"- Tỷ lệ vỡ nợ nền: TRAIN_STOP {rates['train_stop']*100:.2f}% so với VALIDATION {rates['validation']*100:.2f}% "
        f"(trôi dạt vĩ mô {(rates['validation']/rates['train_stop']-1)*100:+.1f}%): bộ hiệu chuẩn fit trên 2019 không thể đóng hết khoảng cách 2020.\n"
        f"- **Platt** (A={pl['A']:.4f}, B={pl['B']:.4f}): Brier {ub['brier_score']:.6f} → {pb['brier_score']:.6f}, "
        f"Log-Loss {ub['log_loss']:.6f} → {pb['log_loss']:.6f}, độ lệch tháng chín trung bình {gaps['uncalibrated']:.1f}% → {gaps['platt']:.1f}% "
        f"(giảm {gaps['uncalibrated']-gaps['platt']:.1f} điểm %). ΔROC-AUC = {payload['unrounded_roc_auc']['platt']-payload['unrounded_roc_auc']['uncalibrated']:+.2e}, "
        f"max |ΔGini tuần| = {payload['max_abs_weekly_gini_delta_vs_uncalibrated']['platt']:.2e}.\n"
        f"- **Isotonic**: Log-Loss {m['isotonic']['log_loss']:.6f}, ΔROC-AUC = {payload['unrounded_roc_auc']['isotonic']-payload['unrounded_roc_auc']['uncalibrated']:+.6f}, "
        f"Δstability = {payload['isotonic_stability_delta_vs_uncalibrated']:+.4f}.\n"
        f"- Số tiêu chí đạt: {sum(ac.values())}/{len(ac)}. Không áp dụng cho V5 Parity (đã dùng TRAIN_STOP để huấn luyện); tháng 2020-04 chỉ để theo dõi."
    )

    return f"""# Báo Cáo Kiểm Toán Thí Nghiệm E02: Hiệu Chuẩn Xác Suất Mô Hình V5 Clean

- **Mã thí nghiệm:** `E02_PROBABILITY_CALIBRATION` (Thuộc [docs/plans/plan_model_expansion_research_e01_e08.md](../../docs/plans/plan_model_expansion_research_e01_e08.md))
- **Mã đặc tả:** `SPEC-E02-PROBABILITY-CALIBRATION-V1` (Revision 2)
- **Thời điểm chạy:** `{payload['timestamp']}`
- **Thời gian thực thi:** `{payload['wall_clock_seconds']} giây` | **Bộ nhớ RAM đỉnh:** `{payload['peak_ram_mb']} MB`

---

## 1. Kết Quả Nghiệm Thu (Acceptance Criteria Summary)

| Tiêu chí | Kết quả nghiệm thu |
| :--- | :---: |
{ac_rows}

---

## 2. Bảng Đối So Sánh 3 Phương Pháp Hiệu Chuẩn (Trên 226,794 hồ sơ VALIDATION)

| Chỉ số đánh giá | Chưa hiệu chuẩn (V5 Clean) | Platt Scaling (Full Logistic) | Intercept Shift (CCI 2026) | Isotonic Regression |
| :--- | :---:| :---:| :---:| :---:|
| **ROC-AUC** | {m['uncalibrated']['roc_auc']:.6f} | **{m['platt']['roc_auc']:.6f}** ($\\Delta=0.0$) | **{m['shift']['roc_auc']:.6f}** ($\\Delta=0.0$) | {m['isotonic']['roc_auc']:.6f} ($\\Delta={m['isotonic']['roc_auc']-m['uncalibrated']['roc_auc']:+.6f}$) |
| **Brier Score** (thấp hơn là tốt) | {m['uncalibrated']['brier_score']:.6f} | **{m['platt']['brier_score']:.6f}** | {m['shift']['brier_score']:.6f} | {m['isotonic']['brier_score']:.6f} |
| **Log-Loss** (thấp hơn là tốt) | {m['uncalibrated']['log_loss']:.6f} | **{m['platt']['log_loss']:.6f}** | {m['shift']['log_loss']:.6f} | **{m['isotonic']['log_loss']:.6f}** |
| **Expected Calibration Error (ECE)** | {m['uncalibrated']['ece_quantile_10']:.6f} | **{m['platt']['ece_quantile_10']:.6f}** | {m['shift']['ece_quantile_10']:.6f} | {m['isotonic']['ece_quantile_10']:.6f} |
| **Weekly Gini Stability (Tuần chín)** | {m['uncalibrated']['weekly_gini_stability_mature']:.4f} | **{m['platt']['weekly_gini_stability_mature']:.4f}** | **{m['shift']['weekly_gini_stability_mature']:.4f}** | {m['isotonic']['weekly_gini_stability_mature']:.4f} |
| **Độ lệch trung bình tháng chín** | {payload['mature_months_mean_abs_gap_pct']['uncalibrated']:.1f}% | **{payload['mature_months_mean_abs_gap_pct']['platt']:.1f}%** (Giảm {payload['mature_months_mean_abs_gap_pct']['uncalibrated']-payload['mature_months_mean_abs_gap_pct']['platt']:.1f}%) | {payload['mature_months_mean_abs_gap_pct']['shift']:.1f}% | {payload['mature_months_mean_abs_gap_pct']['isotonic']:.1f}% |

---

## 3. Phân Tích Độ Lệch Xác Suất Theo Tháng (Monthly Calibration Dynamics)

| Tháng | Số hồ sơ | Tỷ lệ vỡ nợ thực tế | Chưa hiệu chuẩn | Platt Scaling | Intercept Shift | Isotonic Regression |
| :---: | ---: | ---: | :---: | :---: | :---: | :---: |
{months_table}

---

## 4. Kết Luận (số liệu tính từ lần chạy này)

{verdict}
"""


if __name__ == "__main__":
    run_e02_experiment()
