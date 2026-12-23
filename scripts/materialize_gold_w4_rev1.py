"""G1.4: materialize GREL_20261118_foundation_w{2,3,4}_rev1 (strict PIT) in three isolated subprocesses.

Usage (repo root, clean git tree for src/credit_risk/{silver,gold}):
    .\\.venv\\Scripts\\python.exe scripts/materialize_gold_w4_rev1.py
Each wave runs in its own process so its peak working set is measured alone (gate < 6 GB). After w4_rev1 the
orchestrator checks PIT classification (FUTURE_RISK == 0), D03 non-null rates, then adds `gold_rev1` to DATA_LOCK.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

WAVES = {"w2": "GREL_20261118_foundation_w2_rev1", "w3": "GREL_20261118_foundation_w3_rev1",
         "w4": "GREL_20261118_foundation_w4_rev1"}
RAM_GATE_BYTES = 6 * 1024**3
D03_MIN_NONNULL = {"marital_status": 0.45, "num_dependents": 0.015}  # gating columns
# housing_type is measured and printed but not gated: housetype_905L exists only from 2020-04-10 (internal TEST).
D03_REPORT_ONLY = {"housing_type": "expected: housetype_905L only populated in the quarantined internal holdout"}
PEAK_TAG = "PEAK_WORKING_SET_BYTES="


def _lock() -> dict:
    return json.loads((REPO_ROOT / "DATA_LOCK.json").read_text(encoding="utf-8"))


def _data_root(lock: dict) -> Path:
    manifest = (REPO_ROOT / lock["silver"]["manifest_path"]).resolve()
    return next(p.parent for p in manifest.parents if p.name == "06_metadata")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run_worker(wave: str) -> int:
    from credit_risk.gold.feature_wave2 import publish_gold_wave2_release
    from credit_risk.gold.feature_wave3 import publish_gold_wave3_release
    from credit_risk.gold.feature_wave4 import publish_gold_wave4_release
    from credit_risk.gold.pit_scanner import get_peak_working_set_bytes
    from credit_risk.gold.storage import GoldStorageResolver
    from credit_risk.silver.storage import SilverStorageResolver

    lock = _lock()
    data_root = _data_root(lock)
    silver_id = lock["silver"]["release_id"]
    gold, silver = GoldStorageResolver(data_root=data_root), SilverStorageResolver(base_dir=data_root)
    if wave == "w2":
        publish_gold_wave2_release(WAVES["w2"], silver_id, gold, silver)
    elif wave == "w3":
        publish_gold_wave3_release(WAVES["w3"], silver_id, WAVES["w2"], gold, silver)
    else:
        publish_gold_wave4_release(WAVES["w4"], silver_id, WAVES["w3"], gold, silver)
    print(f"{PEAK_TAG}{get_peak_working_set_bytes()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=sorted(WAVES), help="internal: run one wave in this process")
    parser.add_argument("--finalize-existing", action="store_true",
                        help="skip the w2/w3/w4 subprocesses when w4_rev1 is already committed; run post-checks + lock")
    args = parser.parse_args()
    if args.worker:
        return run_worker(args.worker)

    dirty = _git("status", "--porcelain", "src/credit_risk/silver", "src/credit_risk/gold")
    if dirty:
        print("ERROR: uncommitted changes in src/credit_risk/silver or gold (Gold records Silver provenance):",
              file=sys.stderr)
        print(dirty, file=sys.stderr)
        return 2
    head = _git("rev-parse", "HEAD")
    print(f"git HEAD: {head}")

    lock = _lock()
    data_root = _data_root(lock)
    releases_dir = data_root / "03_gold" / "foundation" / "releases"
    peaks: dict[str, int] = {}
    if args.finalize_existing:
        marker = releases_dir / WAVES["w4"] / "_SUCCESS_GOLD_FOUNDATION"
        if not marker.exists():
            print(f"ERROR: --finalize-existing needs a committed {WAVES['w4']} (missing {marker.name})", file=sys.stderr)
            return 3
        print(f"--finalize-existing: reusing committed {WAVES['w4']}; peak RAM not re-measured")
    for wave in (() if args.finalize_existing else ("w2", "w3", "w4")):
        if (releases_dir / WAVES[wave]).exists():
            print(f"ERROR: {WAVES[wave]} already exists; releases are immutable (remove/rename it deliberately).",
                  file=sys.stderr)
            return 3
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", wave],
                              cwd=REPO_ROOT, capture_output=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            print(f"ERROR: wave {wave} failed:\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 4
        peak = next(int(l[len(PEAK_TAG):]) for l in proc.stdout.splitlines() if l.startswith(PEAK_TAG))
        peaks[wave] = peak
        print(f"[{wave}] {WAVES[wave]} published; peak working set {peak / 1024**3:.2f} GB "
              f"({'PASS' if peak < RAM_GATE_BYTES else 'FAIL'})", flush=True)
    if any(p >= RAM_GATE_BYTES for p in peaks.values()):
        print("ERROR: RAM gate (< 6 GB per wave) failed", file=sys.stderr)
        return 5

    # ---- post-checks on w4_rev1 ----
    from credit_risk.gold.storage import verify_gold_manifest_artifacts
    verified = verify_gold_manifest_artifacts(releases_dir / WAVES["w4"])  # fail-closed on any payload tampering
    print(f"manifest artifacts verified (SHA-256): {verified['artifacts_verified']}")
    import duckdb
    import pyarrow.parquet as pq
    from credit_risk.gold.pit_scanner import classify_gold_w4_features_pit, summarize_classification

    release = releases_dir / WAVES["w4"]
    classified = classify_gold_w4_features_pit(release / "feature_tables")
    summary = summarize_classification(classified)
    bad = sum(v for k, v in summary.items() if k in ("UNKNOWN", "FUTURE_RISK"))
    print(f"PIT classification: {len(classified)} features {summary}; FUTURE_RISK/UNKNOWN = {bad}")
    if bad or len(classified) != 134:
        print("ERROR: PIT classification gate failed", file=sys.stderr)
        return 6

    d03 = (release / "feature_tables" / "d03_profile" / "train_fit.parquet").resolve().as_posix()
    con = duckdb.connect()
    rates = {c: float(con.execute(f"SELECT AVG(CASE WHEN {c} IS NOT NULL THEN 1.0 ELSE 0.0 END) "
                                  f"FROM read_parquet('{d03}')").fetchone()[0]) for c in (*D03_MIN_NONNULL, *D03_REPORT_ONLY)}
    for c, r in rates.items():
        note = f"(min {D03_MIN_NONNULL[c]:.1%})" if c in D03_MIN_NONNULL else f"({D03_REPORT_ONLY[c]})"
        print(f"D03 non-null on train_fit: {c}={r:.2%} {note}")
    if any(rates[c] < m for c, m in D03_MIN_NONNULL.items()):
        print("ERROR: D03 non-null gate failed (DATA_LOCK not updated)", file=sys.stderr)
        return 7

    counts_file = release / "diagnostics" / "wave3_wave4_pit_filter_counts.json"
    if not counts_file.exists():
        print("ERROR: wave3_wave4_pit_filter_counts.json missing", file=sys.stderr)
        return 8

    manifest = release / "gold_release_manifest.json"
    scaffold_rows = {
        s.upper(): pq.ParquetFile(release / "scaffolds" / f"{s}_scaffold.parquet").metadata.num_rows
        for s in ("train_fit", "train_stop", "validation")
    }
    rel_manifest = Path("..") / "credit-risk-data" / "03_gold" / "foundation" / "releases" / WAVES["w4"] / manifest.name
    lock["gold_rev1"] = {
        "release_id": WAVES["w4"],
        "manifest_path": rel_manifest.as_posix(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "total_features": len(classified),
        "split_scaffold_rows": scaffold_rows,
    }
    (REPO_ROOT / "DATA_LOCK.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DATA_LOCK.json: gold_rev1 written")

    report = {"git_head": head, "peak_working_set_bytes": peaks, "d03_non_null_train_fit": rates,
              "pit_classification": summary, "pit_filter_counts": json.loads(counts_file.read_text(encoding="utf-8")),
              "scaffold_rows": scaffold_rows}
    out = REPO_ROOT / "reports" / "audits" / "gold_w4_rev1_materialize_20261118.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
