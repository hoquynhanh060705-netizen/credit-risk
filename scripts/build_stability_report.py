"""Real CSI for a model's feature list (default: V5, 134 features): TRAIN_FIT (2019-01..10) reference vs VALIDATION by month (2020-01..04).

SPEC-UI-CLEANUP-POLISH-V1 §1.1 (B1, option a). Reads only the locked v5_rev1 model matrices (train_fit + validation);
TEST / QUARANTINED_INTERNAL_TEST is never opened (test_rows = 0). Output is deterministic so --check can compare bytes.

    .venv\\Scripts\\python.exe scripts/build_stability_report.py          # write models/challenger_v5/stability_report_train_vs_val.json
    .venv\\Scripts\\python.exe scripts/build_stability_report.py --check  # exit 1 if the committed file differs from a fresh build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

from credit_risk.mlops.stability import DomainStabilityMonitor, StabilityReport  # noqa: E402

MATRIX_DIR = REPO_ROOT.parent / "credit-risk-data" / "03_gold" / "model_matrices" / "v5_rev1"
FEATURE_LIST = REPO_ROOT / "models" / "challenger_v5" / "feature_list.json"
OUTPUT = REPO_ROOT / "models" / "challenger_v5" / "stability_report_train_vs_val.json"

# Reference numbers from CLAUDE.md §3; a mismatch means the wrong split was read.
SPLITS = {
    "TRAIN_FIT": ("train_fit", 828_906, "2019-01-01", "2019-10-31"),
    "VALIDATION": ("validation", 226_794, "2020-01-01", "2020-04-09"),
}
MONTHS = ["2020-01", "2020-02", "2020-03", "2020-04"]
NUM_BINS = 10
TOP_K = 10


def fail(msg: str) -> None:
    raise SystemExit(f"FAIL: {msg}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split(split: str, manifest: dict, features: list[str]) -> tuple[pd.DataFrame, dict]:
    stem, rows, lo, hi = SPLITS[split]
    sources = {}
    for name in (f"X_{stem}_v2.parquet", f"y_{stem}_v2.parquet"):
        actual = sha256(MATRIX_DIR / name)
        if actual != manifest["files"][name]["sha256"]:
            fail(f"{name} sha256 {actual} != matrix_manifest pin")
        sources[name] = actual
    x = pd.read_parquet(MATRIX_DIR / f"X_{stem}_v2.parquet", columns=["case_id", *features])
    y = pd.read_parquet(MATRIX_DIR / f"y_{stem}_v2.parquet", columns=["case_id", "date_decision"])  # target never read
    if len(x) != rows or len(y) != rows or not x["case_id"].equals(y["case_id"]):
        fail(f"{split}: expected {rows} aligned rows, got X={len(x)} y={len(y)}")
    dates = pd.to_datetime(y["date_decision"])
    if dates.isna().any() or dates.min() < pd.Timestamp(lo) or dates.max() > pd.Timestamp(hi):
        fail(f"{split}: date_decision outside {lo}..{hi} ({dates.min()}..{dates.max()})")
    x["date_decision"] = dates.values
    return x, sources


def summarize(report: StabilityReport, rows: int) -> dict:
    return {
        "rows": rows,
        "total_features": report.total_features,
        "stable_count": report.stable_count,
        "warning_count": report.warning_count,
        "critical_count": report.critical_count,
        "mean_csi": report.mean_csi,
        "max_csi": report.max_csi,
    }


def build(feature_list: Path = FEATURE_LIST) -> dict:
    manifest = json.loads((MATRIX_DIR / "matrix_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("test_rows") != 0:
        fail("matrix_manifest test_rows != 0")
    features = json.loads(feature_list.read_text(encoding="utf-8"))
    if not features or len(features) != len(set(features)):  # a name absent from the matrix fails in read_parquet
        fail(f"{feature_list} is empty or has duplicate features")

    ref, ref_src = load_split("TRAIN_FIT", manifest, features)
    val, val_src = load_split("VALIDATION", manifest, features)

    monitor = DomainStabilityMonitor(num_bins=NUM_BINS).fit(ref[features], feature_cols=features)
    del ref
    overall = monitor.evaluate_slice(val[features], slice_label="VALIDATION_2020-01..04")
    month = val["date_decision"].dt.strftime("%Y-%m")
    if sorted(month.unique()) != MONTHS:
        fail(f"VALIDATION months {sorted(month.unique())} != {MONTHS}")
    trend = []
    for m in MONTHS:
        part = val.loc[month == m, features]
        r = monitor.evaluate_slice(part, slice_label=m)
        trend.append({"period": m, **summarize(r, len(part))})

    return {
        "spec": "SPEC-UI-CLEANUP-POLISH-V1",
        "slice_label": "TRAIN_FIT (2019-01..10) → VALIDATION (2020-01..04)",
        "reference_split": "TRAIN_FIT",
        "reference_period": "2019-01..2019-10",
        "evaluation_split": "VALIDATION",
        "evaluation_period": "2020-01..2020-04",
        "test_rows": 0,
        "num_bins": NUM_BINS,
        "thresholds": {"warning": monitor.thresholds.warning, "critical": monitor.thresholds.critical},
        "status": monitor.thresholds.classify(overall.mean_csi),  # same convention as the old live slice
        **summarize(overall, len(val)),
        "top_drifting_features": [
            {
                "feature": f.feature_name,
                "csi": f.csi_value,
                "status": f.status,
                "missing_rate": f.target_missing_rate,
                "baseline_missing_rate": f.baseline_missing_rate,
            }
            for f in sorted(overall.feature_results.values(), key=lambda f: (-f.csi_value, f.feature_name))[:TOP_K]
        ],
        "temporal_trend": trend,
        "sources": {**ref_src, **val_src, "feature_list.json": sha256(feature_list)},
    }


def render(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="do not write; exit 1 if the committed file is stale")
    p.add_argument("--feature-list", type=Path, default=FEATURE_LIST)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    output = args.output.resolve()
    text = render(build(args.feature_list.resolve()))
    if args.check:
        if not output.exists() or output.read_text(encoding="utf-8") != text:
            print(f"STALE: {output} differs from a fresh build")
            return 1
        print(f"OK: {output} is up to date")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8", newline="\n")
    r = json.loads(text)
    print(f"wrote {output}: {r['total_features']} features, mean_csi={r['mean_csi']}, "
          f"max_csi={r['max_csi']}, status={r['status']}, months={[t['period'] for t in r['temporal_trend']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
