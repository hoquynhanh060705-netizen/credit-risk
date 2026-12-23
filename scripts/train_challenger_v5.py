"""G1.5: train Challenger V5 (Protocol A clean_3way + Protocol B sample_parity) on the verified V5 matrices.

Usage (repo root):  .\\.venv\\Scripts\\python.exe scripts/train_challenger_v5.py
Registers MLflow aliases Challenger_V5_candidate / Challenger_V5_Parity_candidate only (never `Challenger`).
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

from credit_risk.gold.pit_scanner import get_peak_working_set_bytes  # noqa: E402
from credit_risk.models.train_v5 import DEFAULT_OUTPUT_DIR, train_challenger_v5  # noqa: E402

RAM_GATE_BYTES = 6 * 1024**3


def main() -> int:
    lock_path = REPO_ROOT / "DATA_LOCK.json"
    rev1 = json.loads(lock_path.read_text(encoding="utf-8")).get("gold_rev1")
    if not rev1:
        print("ERROR: DATA_LOCK.json has no gold_rev1", file=sys.stderr)
        return 1
    release_dir = (REPO_ROOT / rev1["manifest_path"]).resolve().parent
    matrix_dir = release_dir.parents[3] / "03_gold" / "model_matrices" / "v5_rev1"

    results = train_challenger_v5(matrix_dir, lock_path, output_dir=DEFAULT_OUTPUT_DIR)
    for proto, res in results.items():
        m = res.validation_metrics
        print(f"[{proto}] best_iteration={res.best_iteration} early_stopping_triggered={res.early_stopping_triggered} "
              f"roc_auc={m['roc_auc']:.6f} pr_auc={m['pr_auc']:.6f} gini={m['gini']:.6f} ks={m['ks_statistic']:.6f}")
    peak = get_peak_working_set_bytes()
    print(f"peak working set: {peak / 1024**3:.2f} GB ({'PASS' if peak < RAM_GATE_BYTES else 'FAIL'} < 6 GB)")
    return 0 if peak < RAM_GATE_BYTES else 1


if __name__ == "__main__":
    raise SystemExit(main())
