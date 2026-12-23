"""G1.5: 3-way benchmark (Champion A vs Challenger V4 vs Challenger V5) on the 226,794 VALIDATION cases.

Usage (repo root):  .\\.venv\\Scripts\\python.exe scripts/benchmark_challenger_v5.py
Writes reports/benchmarks/challenger_v5_3way_audit.{json,md}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from credit_risk.models.benchmark import CHAMPION_PREDICTIONS_PATH, evaluate_3way_benchmark  # noqa: E402


def main() -> int:
    lock = json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))
    release_dir = (REPO_ROOT / lock["gold_rev1"]["manifest_path"]).resolve().parent
    y_val = release_dir.parents[3] / "03_gold" / "model_matrices" / "v5_rev1" / "y_validation_v2.parquet"
    report = evaluate_3way_benchmark(
        champion_path=REPO_ROOT / CHAMPION_PREDICTIONS_PATH,
        v4_dir=REPO_ROOT / "models" / "challenger_v2",  # current V4 serving model
        v5_dir=REPO_ROOT / "models" / "challenger_v5",
        y_val_path=y_val,
        output_dir=REPO_ROOT / "reports" / "benchmarks",
    )
    keys = ("roc_auc", "pr_auc", "gini", "ks_statistic", "brier_score", "log_loss")
    print(f"validation cases: {report['validation_cases']:,}")
    print("| model | " + " | ".join(keys) + " |")
    for name, m in report["metrics"].items():
        print(f"| {name} | " + " | ".join(f"{m[k]:.6f}" for k in keys) + " |")
    print("PSI:", {k: f"{v['psi']:.4f} ({v['status']})" for k, v in report["score_psi"].items()})
    print("flags:", report["training_flags"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
