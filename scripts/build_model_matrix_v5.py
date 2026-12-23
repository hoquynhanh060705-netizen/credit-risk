"""G1.4: build the V5 model matrices (X/y Parquet) from the `gold_rev1` release pinned in DATA_LOCK.json.

Usage (repo root):  .\\.venv\\Scripts\\python.exe scripts/build_model_matrix_v5.py
Outputs go to <data_root>/03_gold/model_matrices/v5_rev1/; vocabulary + matrix manifest are mirrored to
models/challenger_v5/.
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
from credit_risk.models.matrix_builder import build_model_matrix_v5  # noqa: E402


def main() -> int:
    lock_path = REPO_ROOT / "DATA_LOCK.json"
    if not lock_path.exists():
        print("ERROR: DATA_LOCK.json not found", file=sys.stderr)
        return 1
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    rev1 = lock.get("gold_rev1")
    if not rev1:
        print("ERROR: DATA_LOCK.json has no gold_rev1 key; run materialize_gold_w4_rev1.py first", file=sys.stderr)
        return 1
    manifest = (REPO_ROOT / rev1["manifest_path"]).resolve()
    release_dir = manifest.parent
    data_root = release_dir.parents[3]  # <data_root>/03_gold/foundation/releases/<id>
    output_dir = data_root / "03_gold" / "model_matrices" / "v5_rev1"

    result = build_model_matrix_v5(
        gold_release_dir=release_dir,
        expected_release_id=rev1["release_id"],
        expected_manifest_sha256=rev1["manifest_sha256"],
        output_dir=output_dir,
        vocab_mirror_path=REPO_ROOT / "models" / "challenger_v5",
    )
    peak = get_peak_working_set_bytes()
    print(f"release {result['gold_release_id']}: rows {result['rows']}, test_rows {result['test_rows']}, "
          f"features {result['feature_count']}, vocab_sha256 {result['vocab_sha256'][:16]}...")
    print(f"files: {sorted(result['files'])}")
    print(f"peak working set: {peak / 1024**3:.2f} GB ({'PASS' if peak < 6 * 1024**3 else 'FAIL'} < 6 GB)")
    return 0 if peak < 6 * 1024**3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
