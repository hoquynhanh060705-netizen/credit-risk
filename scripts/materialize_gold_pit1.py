"""G2: materialize GREL_<id>_foundation_pit1 from the committed parent w4_rev1 (PLAN SPEC-GOLD-PIT1-V1 V3, T3).

    .\\.venv\\Scripts\\python.exe scripts/materialize_gold_pit1.py --source-repo <main repo> --release-id GREL_<YYYYMMDD>_foundation_pit1

The execution gate runs first (DEC-EXP-019 ACCEPTED, G0 baseline, contract pin). The publisher runs in this fresh process, so its peak
(USS) is the peak of the whole stage. After publishing: manifest SHA-256 of every payload, parent untouched, scaffold rows, byte copies,
kept-column equality, reconstruction equal to the TASK 02C pin. DATA_LOCK.json is never written; the lock is docs/handoffs/gold_pit1_lock.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.append(str(ROOT / "scripts" / "experiments"))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="replace")

ROWS = {"TRAIN_FIT": 828_906, "TRAIN_STOP": 241_856, "VALIDATION": 226_794}  # CLAUDE.md section 3
PEAK_CAP_GB = 3.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-repo", type=Path, required=True)
    ap.add_argument("--release-id", required=True)
    args = ap.parse_args()

    from credit_risk.gold import feature_contract as fc
    from credit_risk.gold import release_pit1 as rp
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src/credit_risk/silver", "src/credit_risk/gold"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:  # the manifest records the commit that produced it
        print(f"ERROR: uncommitted changes in src/credit_risk/gold or silver:\n{dirty}", file=sys.stderr)
        return 2
    auth = rp.require_pit1_authorization(args.source_repo, "G2", args.release_id)

    import pandas as pd
    import pyarrow.parquet as pq
    from credit_risk.gold.contracts import GOLD_SUBSPLITS, SUBSPLIT_TO_STEM
    from credit_risk.gold.storage import GoldStorageResolver, compute_file_sha256, verify_gold_manifest_artifacts
    from credit_risk.silver.storage import SilverStorageResolver
    from run_v5_sr11_7_clean import PeakUss

    gold, silver = GoldStorageResolver(data_root=auth.data_root), SilverStorageResolver(base_dir=auth.data_root)
    with PeakUss() as ram:
        manifest = rp.publish_gold_pit1_release(args.release_id, rp.PARENT_RELEASE_ID, rp.SILVER_RELEASE_ID, gold, silver, auth)
    release, parent = gold.get_release_dir(args.release_id), gold.get_release_dir(rp.PARENT_RELEASE_ID)
    parent_manifest = json.loads((parent / "gold_release_manifest.json").read_text(encoding="utf-8"))

    verified = verify_gold_manifest_artifacts(release)
    pinned = json.loads((args.source_repo / "DATA_LOCK.json").read_text(encoding="utf-8"))["gold_rev1"]["manifest_sha256"]
    checks = {"payload_sha256_verified": verified["artifacts_verified"], "parent_manifest_unchanged": compute_file_sha256(parent / "gold_release_manifest.json") == pinned,
              "physical_columns": rp.gate_contract_columns(release / "feature_tables"), "peak_uss_gb": round(ram.gb, 3), "test_rows": manifest["test_rows"]}
    rows = {s: manifest["artifacts"][f"scaffolds/{SUBSPLIT_TO_STEM[s]}_scaffold.parquet"]["rows"] for s in GOLD_SUBSPLITS}
    checks["scaffold_rows_ok"] = rows == ROWS
    copied = [g for g in rp.FEATURE_GROUPS if g not in rp.REWRITTEN_GROUPS]
    checks["byte_copies_equal_parent"] = all(
        manifest["artifacts"][k]["sha256"] == parent_manifest["artifacts"][k]["sha256"]
        for k in manifest["artifacts"] if any(k.startswith(f"feature_tables/{g}/") for g in copied))
    kept_ok, recon_ok, by_group = True, True, rp.physical_columns_by_group()
    pit02c = args.source_repo / "models" / "challenger_v5" / "pit_remediation"
    for sub in GOLD_SUBSPLITS:
        for group in rp.REWRITTEN_GROUPS:
            cols = ["case_id"] + [c for c in by_group[group] if c != fc.RECON]
            name = f"{SUBSPLIT_TO_STEM[sub]}.parquet"
            kept_ok &= pq.read_table(parent / "feature_tables" / group / name, columns=cols).equals(
                pq.read_table(release / "feature_tables" / group / name, columns=cols))
        new = pq.read_table(release / "feature_tables" / "d07_static_app" / f"{SUBSPLIT_TO_STEM[sub]}.parquet", columns=["case_id", fc.RECON]).to_pandas()
        old = pd.read_parquet(pit02c / f"features_{SUBSPLIT_TO_STEM[sub]}_pit_recon.parquet")
        merged = new.merge(old, on="case_id", how="outer", suffixes=("", "_02c"), validate="one_to_one", indicator=True)
        recon_ok &= bool((merged["_merge"] == "both").all() and (merged[fc.RECON].astype("int64") == merged[f"{fc.RECON}_02c"].astype("int64")).all())
    checks.update(kept_columns_equal_parent=bool(kept_ok), reconstruction_equals_task02c=bool(recon_ok), peak_under_cap=ram.gb < PEAK_CAP_GB)
    print(json.dumps(checks, indent=1))
    failed = [k for k, v in checks.items() if v is False]
    if failed:
        print(f"ERROR: acceptance checks failed: {failed} (release kept for inspection; nothing was deleted)", file=sys.stderr)
        return 3
    rp.update_lock(ROOT, "release", {"release_id": args.release_id, "manifest_sha256": compute_file_sha256(release / "gold_release_manifest.json"),
                                     "scaffold_rows": rows, "path": str(release)})
    rp.record_created(ROOT, "external_dirs", [str(release)])
    rp.record_created(ROOT, "worktree_files", ["docs/handoffs/gold_pit1_lock.json"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
