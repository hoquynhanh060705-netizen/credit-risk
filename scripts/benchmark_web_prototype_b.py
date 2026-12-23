"""Champion A vs WEB_PROTOTYPE_MODEL = B on VALIDATION, from saved predictions only (no scoring, no TEST).

Writes reports/benchmarks/web_prototype_b_audit.{json,md}, the report GET /api/v1/models/benchmark reads.
Scores are the uncalibrated ones, as in the earlier V5 audit. Run scripts/build_web_prototype_b_serving.py first.

    .venv\\Scripts\\python.exe scripts/benchmark_web_prototype_b.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from credit_risk.mlops.stability import DomainStabilityMonitor, StabilityThresholds  # noqa: E402
from credit_risk.models.benchmark import (  # noqa: E402
    CHAMPION_PREDICTIONS_PATH,
    _model_metrics,
    _sha256_file,
    delong_paired_test,
)

CHAMPION = REPO_ROOT / CHAMPION_PREDICTIONS_PATH
SERVING = REPO_ROOT / "models" / "web_prototype_b" / "predictions_validation_serving.parquet"
MODEL = REPO_ROOT / "models" / "challenger_v5" / "pit_remediation" / "B" / "model.txt"
OUT = REPO_ROOT / "reports" / "benchmarks" / "web_prototype_b_audit"
EXPECTED_AUC = 0.772942  # reports/experiments/web_prototype_selection/report.md §4
N_VALIDATION = 226_794


def main() -> int:
    serving = pd.read_parquet(SERVING, columns=["case_id", "date_decision", "y_true", "y_score"]).sort_values("case_id")
    champion = pd.read_parquet(CHAMPION, columns=["model", "case_id", "y_true", "y_score"])
    champion = champion[champion["model"] == "lightgbm"].sort_values("case_id")
    if not (len(serving) == len(champion) == N_VALIDATION
            and np.array_equal(serving["case_id"].to_numpy(), champion["case_id"].to_numpy())
            and np.array_equal(serving["y_true"].to_numpy(), champion["y_true"].to_numpy())):
        raise SystemExit("FAIL: champion and serving predictions are not aligned 1:1 on VALIDATION")

    y = serving["y_true"].to_numpy()
    s_champ, s_new = champion["y_score"].to_numpy(), serving["y_score"].to_numpy()
    metrics = {"champion_a": _model_metrics(y, s_champ), "serving": _model_metrics(y, s_new), "parity": None}
    if abs(metrics["serving"]["roc_auc"] - EXPECTED_AUC) > 1e-6:
        raise SystemExit(f"FAIL: serving ROC-AUC {metrics['serving']['roc_auc']} != selection report {EXPECTED_AUC}")

    monitor = DomainStabilityMonitor(thresholds=StabilityThresholds(), num_bins=10)
    monitor.fit(pd.DataFrame({"risk_score": s_champ}), feature_cols=["risk_score"])
    psi = monitor.evaluate_slice(pd.DataFrame({"risk_score": s_new}), slice_label="serving").feature_results["risk_score"]

    month = pd.to_datetime(serving["date_decision"]).dt.strftime("%Y-%m").to_numpy()
    monthly = []
    for mo in sorted(set(month)):
        idx = month == mo
        monthly.append({"month": mo, "rows": int(idx.sum()), "defaults": int(y[idx].sum()),
                        "auc_champion_a": round(float(roc_auc_score(y[idx], s_champ[idx])), 4),
                        "auc_serving": round(float(roc_auc_score(y[idx], s_new[idx])), 4)})

    booster = lgb.Booster(model_str=MODEL.read_text(encoding="utf-8"))  # tree structure only, nothing is scored
    top = pd.DataFrame({"feature": booster.feature_name(), "split_count": booster.feature_importance("split"),
                        "gain": booster.feature_importance("gain")}).sort_values("gain", ascending=False).head(15)

    report = {
        "model_label": "WEB_PROTOTYPE_MODEL=B",
        "protocol": "clean_3way",
        "validation_cases": N_VALIDATION,
        "champion_filter": "model = 'lightgbm'",
        "n_features": booster.num_feature(),
        "metrics": metrics,
        "score_psi": {"champion_a_vs_serving": {"psi": round(float(psi.csi_value), 4), "status": psi.status}},
        "delong_tests": {"serving_vs_champion_a": delong_paired_test(y, s_new, s_champ)},
        "monthly_auc": monthly,
        "top_features": top.to_dict(orient="records"),
        "sha256": {"champion_a_predictions": _sha256_file(CHAMPION), "serving_predictions": _sha256_file(SERVING),
                   "serving_model_txt": _sha256_file(MODEL)},
        "note": "POST-LOCKBOX EXPLORATORY, promotion: NONE. No sample-parity variant exists for this model (parity = null).",
    }
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    keys = ("roc_auc", "pr_auc", "gini", "ks_statistic", "brier_score", "log_loss")
    lines = ["# Champion A vs web prototype model B (VALIDATION)", "", report["note"], "",
             "| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, label in (("champion_a", "Champion A"), ("serving", "B (PIT-remediated)")):
        lines.append(f"| {label} | " + " | ".join(f"{metrics[name][k]:.6f}" for k in keys) + " |")
    lines += ["", f"Score PSI (Champion A -> B): {psi.csi_value:.4f} ({psi.status})", "",
              "| month | rows | defaults | AUC Champion A | AUC B |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {m['month']} | {m['rows']} | {m['defaults']} | {m['auc_champion_a']} | {m['auc_serving']} |" for m in monthly]
    OUT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
