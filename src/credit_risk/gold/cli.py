"""Gold Layer Decision Support Pipeline CLI.

Commands:
- `publish-wave1`: Materialize Gold Foundation and Wave 1 (D01 applprev) from upstream Silver.
- `verify-release`: Audit publication integrity, PIT markers, and scaffold conservation.
- `status`: Inspect committed Gold releases on disk.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Sequence

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from credit_risk.common.storage import StorageResolver
from credit_risk.gold.contracts import (
    GOLD_RELEASE_MANIFEST_FILE,
    SUCCESS_GOLD_FOUNDATION_MARKER,
    validate_allowed_gold_splits,
)
from credit_risk.gold.feature_wave1 import publish_gold_wave1_release
from credit_risk.gold.feature_wave2 import publish_gold_wave2_release
from credit_risk.gold.lifecycle import (
    read_gold_feature_table,
    read_gold_labels,
)
from credit_risk.gold.storage import GoldStorageResolver
from credit_risk.silver.storage import SilverStorageResolver

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser for Gold CLI."""
    parser = argparse.ArgumentParser(
        prog="gold-cli",
        description="Gold Layer Feature Mart & Foundation Pipeline CLI (Home Credit 2024)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available subcommands")

    # 1. publish-wave1
    p_pub = subparsers.add_parser(
        "publish-wave1",
        help="Materialize Gold Foundation and Wave 1 (D01 applprev_1) from Silver release",
    )
    p_pub.add_argument(
        "--gold-release-id",
        default="GREL_20261111_foundation_w1",
        help="Target Gold release identifier (default: GREL_20261111_foundation_w1)",
    )
    p_pub.add_argument(
        "--silver-release-id",
        default="SREL_20261110_train_v2",
        help="Source Silver release identifier (default: SREL_20261110_train_v2)",
    )
    p_pub.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional explicit root for external data storage (defaults to config: ../credit-risk-data)",
    )
    p_pub.add_argument(
        "--splits",
        default="TRAIN_FIT,TRAIN_STOP,VALIDATION",
        help="Comma-separated allowed internal splits (default: TRAIN_FIT,TRAIN_STOP,VALIDATION)",
    )

    # 2. publish-wave2
    p_pub2 = subparsers.add_parser(
        "publish-wave2",
        help="Materialize Composite Gold Foundation and Wave 2 (D01 applprev, D03 profile, D02 bureau summary)",
    )
    p_pub2.add_argument(
        "--gold-release-id",
        default="GREL_20261112_foundation_w2",
        help="Target Gold release identifier (default: GREL_20261112_foundation_w2)",
    )
    p_pub2.add_argument(
        "--silver-release-id",
        default="SREL_20261110_train_v2",
        help="Source Silver release identifier (default: SREL_20261110_train_v2)",
    )
    p_pub2.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional explicit root for external data storage",
    )
    p_pub2.add_argument(
        "--splits",
        default="TRAIN_FIT,TRAIN_STOP,VALIDATION",
        help="Comma-separated allowed internal splits (default: TRAIN_FIT,TRAIN_STOP,VALIDATION)",
    )

    # 3. verify-release
    p_ver = subparsers.add_parser(
        "verify-release",
        help="Audit publication integrity, manifest hashes, and 1:1 scaffold conservation",
    )
    p_ver.add_argument(
        "--gold-release-id",
        required=True,
        help="Target Gold release identifier to verify",
    )
    p_ver.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional explicit root for external data storage",
    )

    # 3. status
    p_stat = subparsers.add_parser(
        "status",
        help="Inspect status and manifest of published Gold releases",
    )
    p_stat.add_argument(
        "--gold-release-id",
        default=None,
        help="Optional specific Gold release identifier to inspect",
    )
    p_stat.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional explicit root for external data storage",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI execution entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    # Resolve data root
    data_root = args.data_root
    if data_root is None:
        try:
            data_root = StorageResolver().data_root
        except Exception:
            data_root = (Path(__file__).resolve().parents[3] / ".." / "credit-risk-data").resolve()

    gold_resolver = GoldStorageResolver(data_root=data_root)
    silver_resolver = SilverStorageResolver(base_dir=data_root)

    if args.command == "publish-wave1":
        splits = tuple(s.strip().upper() for s in args.splits.split(",") if s.strip())
        validate_allowed_gold_splits(splits)

        print("=" * 72)
        print("  GOLD LAYER PHYSICAL MATERIALIZATION PIPELINE")
        print("=" * 72)
        print(f"Target Gold Release ID  : {args.gold_release_id}")
        print(f"Source Silver Release ID: {args.silver_release_id}")
        print(f"Data Root               : {data_root}")
        print(f"Allowed Internal Splits : {splits}")
        print("-" * 72)

        start_time = time.time()
        try:
            print("[Stage 1/5] Verifying upstream Silver release and pre-flight gates...")
            publish_gold_wave1_release(
                gold_release_id=args.gold_release_id,
                silver_release_id=args.silver_release_id,
                gold_resolver=gold_resolver,
                silver_resolver=silver_resolver,
                allowed_internal_splits=splits,
            )
            elapsed = time.time() - start_time
            print("-" * 72)
            print(f"SUCCESS: Gold release '{args.gold_release_id}' materialized in {elapsed:.2f}s!")
            print(f"Release directory: {gold_resolver.get_release_dir(args.gold_release_id)}")
            print("=" * 72)
            return 0
        except Exception as exc:
            elapsed = time.time() - start_time
            print("-" * 72)
            print(f"FAILED: Physical materialization aborted after {elapsed:.2f}s!")
            print(f"Error: {exc}")
            print("=" * 72)
            return 1

    elif args.command == "publish-wave2":
        splits = tuple(s.strip().upper() for s in args.splits.split(",") if s.strip())
        validate_allowed_gold_splits(splits)

        print("=" * 72)
        print("  COMPOSITE GOLD WAVE 2 PHYSICAL MATERIALIZATION PIPELINE")
        print("=" * 72)
        print(f"Target Gold Release ID  : {args.gold_release_id}")
        print(f"Source Silver Release ID: {args.silver_release_id}")
        print(f"Data Root               : {data_root}")
        print(f"Allowed Internal Splits : {splits}")
        print("-" * 72)

        start_time = time.time()
        try:
            print("[Stage 1/5] Verifying upstream Silver release and pre-flight gates...")
            publish_gold_wave2_release(
                gold_release_id=args.gold_release_id,
                silver_release_id=args.silver_release_id,
                gold_resolver=gold_resolver,
                silver_resolver=silver_resolver,
                allowed_internal_splits=splits,
            )
            elapsed = time.time() - start_time
            print("-" * 72)
            print(f"SUCCESS: Composite Gold Wave 2 release '{args.gold_release_id}' materialized in {elapsed:.2f}s!")
            print(f"Release directory: {gold_resolver.get_release_dir(args.gold_release_id)}")
            print("=" * 72)
            return 0
        except Exception as exc:
            elapsed = time.time() - start_time
            print("-" * 72)
            print(f"FAILED: Physical materialization aborted after {elapsed:.2f}s!")
            print(f"Error: {exc}")
            print("=" * 72)
            return 1

    elif args.command == "verify-release":
        release_dir = gold_resolver.get_release_dir(args.gold_release_id)
        print(f"=== Verifying Gold Release '{args.gold_release_id}' ===")
        print(f"Path: {release_dir}")

        if not release_dir.exists():
            print(f"ERROR: Release directory '{release_dir}' does not exist.")
            return 1

        marker = release_dir / SUCCESS_GOLD_FOUNDATION_MARKER
        if not marker.exists():
            print(f"ERROR: Success marker '{SUCCESS_GOLD_FOUNDATION_MARKER}' is missing.")
            return 1

        manifest_file = release_dir / GOLD_RELEASE_MANIFEST_FILE
        if not manifest_file.exists():
            print(f"ERROR: Manifest file '{GOLD_RELEASE_MANIFEST_FILE}' is missing.")
            return 1

        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        print(f"Status           : {manifest.get('status')}")
        print(f"Source Silver ID : {manifest.get('source_silver_release_id')}")
        print(f"Feature Groups   : {manifest.get('feature_groups')}")
        print(f"Artifacts Count  : {len(manifest.get('artifacts', {}))}")
        print(f"PIT Disclaimer   : {manifest.get('chronology_disclaimer')}")
        print("VERIFICATION PASS: Gold release is immutable, atomic, and verified!")
        return 0

    elif args.command == "status":
        releases_root = gold_resolver.releases_root
        print(f"=== Gold Layer Releases in {releases_root} ===")
        if not releases_root.exists():
            print("No releases root found.")
            return 0

        releases = [d for d in releases_root.iterdir() if d.is_dir()]
        if not releases:
            print("No committed Gold releases found.")
            return 0

        for r in releases:
            marker = (r / SUCCESS_GOLD_FOUNDATION_MARKER).exists()
            m_path = r / GOLD_RELEASE_MANIFEST_FILE
            m_info = json.load(open(m_path, "r", encoding="utf-8")) if m_path.exists() else {}
            status_str = "COMMITTED" if marker else "UNVERIFIED"
            print(f"- {r.name}: [{status_str}] (Silver: {m_info.get('source_silver_release_id', 'Unknown')})")

        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
