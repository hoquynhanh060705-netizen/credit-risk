"""CLI script to execute safe, idempotent data storage migration."""

import sys
import json
import argparse
import logging
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure src is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from credit_risk.common.migration import MigrationEngine
from credit_risk.common.storage import get_data_root

logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("migration")


def main():
    parser = argparse.ArgumentParser(description="Credit Risk Safe Data Storage Migration Engine")
    parser.add_argument(
        "--mapping",
        type=str,
        default=str(PROJECT_ROOT / "scratch" / "migration_plan_mapping.json"),
        help="Path to migration mapping JSON file",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(get_data_root()),
        help="Path to target data storage root",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Perform preflight checks without copying files",
    )
    args = parser.parse_args()

    mapping_path = Path(args.mapping)
    if not mapping_path.exists():
        logger.error("Mapping file not found at: %s", mapping_path)
        sys.exit(1)

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    logger.info("Loaded mapping with %d entries from %s", len(mapping), mapping_path)
    logger.info("Target Data Root: %s", args.data_root)

    engine = MigrationEngine(
        mapping=mapping,
        data_root=args.data_root,
        dry_run=args.dry_run,
    )

    try:
        report = engine.execute()
        logger.info("Migration finished with status: %s", report["status"])
        if report.get("dry_run"):
            logger.info("Dry run summary: %d pending, %d already identical", report["pending_copy_count"], report["skipped_identical_count"])
        else:
            logger.info(
                "Execution summary: %d copied (%d bytes), %d skipped identical, %d verified",
                report["copied_count"],
                report["copied_bytes"],
                report["skipped_identical_count"],
                report["verified_count"],
            )
            logger.info("Journal written to: %s", report.get("journal_path"))
    except Exception as exc:
        logger.error("Migration failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
