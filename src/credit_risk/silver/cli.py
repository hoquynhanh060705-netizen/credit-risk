"""Silver Layer Decision Support Pipeline CLI."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Sequence

from credit_risk.silver.lifecycle import SilverLifecycleManager
from credit_risk.silver.pipeline import SilverPipeline
from credit_risk.silver.storage import SilverStorageResolver
from credit_risk.silver.verification import verify_silver_release_publication

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        prog="silver-cli",
        description="Silver Layer Decision Support Pipeline CLI (Home Credit 2024)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available subcommands")

    # 1. run-wave
    p_wave = subparsers.add_parser("run-wave", help="Run a single Silver Wave (WAVE_1, WAVE_2, WAVE_3)")
    p_wave.add_argument("--release-id", required=True, help="Target Silver release identifier")
    p_wave.add_argument("--wave", required=True, choices=["WAVE_1", "WAVE_2", "WAVE_3"], help="Wave name")
    p_wave.add_argument("--bronze-dir", required=True, type=Path, help="Directory containing Bronze source Parquet files")
    p_wave.add_argument("--memory-limit", default="2GB", help="DuckDB memory limit (default: 2GB)")
    p_wave.add_argument("--threads", type=int, default=2, help="DuckDB max worker threads (default: 2)")

    # 2. run-all
    p_all = subparsers.add_parser("run-all", help="Sequentially run all 3 waves and publish full release")
    p_all.add_argument("--release-id", required=True, help="Target Silver release identifier")
    p_all.add_argument("--bronze-dir", required=True, type=Path, help="Directory containing Bronze source Parquet files")
    p_all.add_argument("--memory-limit", default="2GB", help="DuckDB memory limit (default: 2GB)")
    p_all.add_argument("--threads", type=int, default=2, help="DuckDB max worker threads (default: 2)")

    # 3. verify
    p_verify = subparsers.add_parser("verify", help="Verify publication integrity of a Silver release")
    p_verify.add_argument("--release-id", required=True, help="Target Silver release identifier")
    p_verify.add_argument("--require-lineage", action="store_true", help="Require verified Bronze lineage and batch manifest gates")

    # 4. status
    p_status = subparsers.add_parser("status", help="Inspect status and manifest of a Silver release")
    p_status.add_argument("--release-id", required=True, help="Target Silver release identifier")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    resolver = SilverStorageResolver()

    if args.command == "run-wave":
        pipeline = SilverPipeline(
            resolver=resolver,
            memory_limit=args.memory_limit,
            threads=args.threads,
        )
        print(f"=== Starting Silver {args.wave} execution for release '{args.release_id}' ===")
        res = pipeline.run_wave(
            release_id=args.release_id,
            wave_name=args.wave,
            bronze_dir=args.bronze_dir,
        )
        print(f"Status: {res.status}")
        print(f"Batch ID: {res.batch_id}")
        print(f"Tables Processed: {res.tables_processed}")
        print(f"Total Source Rows: {res.total_source_rows:,}")
        print(f"Accepted Rows: {res.accepted_rows:,}")
        print(f"Quarantined Rows: {res.quarantined_rows:,}")
        print(f"Conservation Passed: {res.is_conserved}")
        print(f"Gate 07 Passed: {res.gate_07_passed}")
        return 0

    elif args.command == "run-all":
        pipeline = SilverPipeline(
            resolver=resolver,
            memory_limit=args.memory_limit,
            threads=args.threads,
        )
        print(f"=== Starting End-to-End Silver Pipeline for release '{args.release_id}' ===")
        full_res = pipeline.run_all_waves(
            release_id=args.release_id,
            bronze_dir=args.bronze_dir,
        )
        print(f"Release Status: {full_res.release_status.value}")
        print(f"Waves Completed: {len(full_res.wave_results)}")
        print(f"Total Source Rows: {full_res.total_source_rows:,}")
        print(f"Total Accepted Rows: {full_res.total_accepted_rows:,}")
        print(f"Total Quarantined Rows: {full_res.total_quarantined_rows:,}")
        print(f"All Conserved: {full_res.all_conserved}")
        print(f"All Gate 07 Passed: {full_res.all_gate_07_passed}")
        return 0

    elif args.command == "verify":
        print(f"=== Verifying Silver Release '{args.release_id}' ===")
        res = verify_silver_release_publication(args.release_id, resolver=resolver, require_lineage=args.require_lineage)
        print(f"Valid: {res.is_valid}")
        print(f"Status: {res.release_status.value if res.release_status else 'UNKNOWN'}")
        print(f"Committed Tables: {res.committed_tables_count}/17")
        print(f"Full Marker Present: {res.has_full_marker}")
        print(f"Active Pointer Match: {res.is_active}")
        print(f"Split Map Present: {res.has_split_map}")
        print(f"Bronze Provenance Valid: {res.has_bronze_provenance}")
        print(f"Quality Gates Valid: {res.has_valid_gates}")
        print(f"Split Cardinalities Valid: {res.has_valid_split_cardinalities}")
        print(f"Split Membership Valid: {res.has_verified_split_membership}")
        if res.errors:
            print(f"Errors ({len(res.errors)}):")
            for err in res.errors:
                print(f"  - {err}")
            return 1
        return 0

    elif args.command == "status":
        lcm = SilverLifecycleManager(resolver)
        try:
            rel = lcm.load_release_manifest(args.release_id)
            print(f"=== Status for Silver Release '{args.release_id}' ===")
            print(f"Status: {rel.status.value}")
            print(f"Manifest Version: {rel.manifest_version}")
            print(f"Committed Tables ({len(rel.committed_tables)}): {rel.committed_tables}")
            print(f"Pending Tables ({len(rel.pending_tables)}): {rel.pending_tables}")
            active_id = lcm.get_active_release_id()
            print(f"Active Release: {active_id} (Is active: {active_id == args.release_id})")
            return 0
        except Exception as exc:
            print(f"Error loading release manifest: {exc}")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
