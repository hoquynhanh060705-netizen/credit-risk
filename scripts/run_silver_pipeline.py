"""Script to execute Silver Stage 2 Waves on real Kaggle train data."""
import argparse
from datetime import datetime
import logging
import os
from pathlib import Path
import sys
import time

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure DATA_ROOT is set
data_root = Path("C:/Users/Quynh Anh/Desktop/ĐA2/credit-risk-data").resolve()
os.environ["CREDIT_RISK_DATA_ROOT"] = str(data_root)

# Set python path directly to repository src
main_src = (Path(__file__).resolve().parent.parent / "src").resolve()
sys.path.insert(0, str(main_src))

from credit_risk.silver.pipeline import SilverPipeline
from credit_risk.silver.storage import SilverStorageResolver
from credit_risk.silver.verification import verify_silver_release_publication

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("silver_runner")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Silver Waves")
    parser.add_argument("--wave", choices=["WAVE_1", "WAVE_2", "WAVE_3", "ALL"], default="WAVE_1", help="Wave to run")
    parser.add_argument("--release-id", default="SREL_20261110_train_v2", help="Release ID")
    parser.add_argument("--bronze-batch-id", default="BRONZE_20261109T134717Z_ab017eac", help="Committed Bronze batch ID")
    parser.add_argument("--memory-limit", default="2GB", help="DuckDB memory limit")
    parser.add_argument("--threads", type=int, default=2, help="DuckDB threads")
    args = parser.parse_args()

    bronze_dir = data_root / "01_bronze" / "home_credit_2024"
    if not bronze_dir.exists():
        logger.error(f"Bronze directory not found at: {bronze_dir}")
        return 1

    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(
        resolver=resolver,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )

    t0 = time.time()
    if args.wave == "ALL":
        logger.info(f"=== Starting ALL 3 Waves for release '{args.release_id}' ===")
        res = pipeline.run_all_waves(
            release_id=args.release_id,
            bronze_dir=bronze_dir,
            bronze_batch_id=args.bronze_batch_id,
        )
        elapsed = time.time() - t0
        logger.info(f"Completed ALL waves in {elapsed:.1f}s")
        logger.info(f"Release Status: {res.release_status.value}")
        logger.info(f"Total Source Rows: {res.total_source_rows:,}")
        logger.info(f"Total Accepted Rows: {res.total_accepted_rows:,}")
        logger.info(f"Total Quarantined Rows: {res.total_quarantined_rows:,}")
        logger.info(f"All Conserved: {res.all_conserved}")
        logger.info(f"All Gate 07 Passed: {res.all_gate_07_passed}")
    else:
        logger.info(f"=== Starting {args.wave} for release '{args.release_id}' ===")
        res = pipeline.run_wave(
            release_id=args.release_id,
            wave_name=args.wave,
            bronze_dir=bronze_dir,
            bronze_batch_id=args.bronze_batch_id,
        )
        elapsed = time.time() - t0
        logger.info(f"Completed {args.wave} in {elapsed:.1f}s")
        logger.info(f"Status: {res.status}")
        logger.info(f"Batch ID: {res.batch_id}")
        logger.info(f"Tables: {res.tables_processed}")
        logger.info(f"Total Source Rows: {res.total_source_rows:,}")
        logger.info(f"Accepted Rows: {res.accepted_rows:,}")
        logger.info(f"Quarantined Rows: {res.quarantined_rows:,}")
        logger.info(f"Conservation Passed: {res.is_conserved}")
        logger.info(f"Gate 07 Passed: {res.gate_07_passed}")

    # Publication verification audit fail-closed
    audit = verify_silver_release_publication(args.release_id, resolver=resolver, require_lineage=True)
    logger.info(f"Publication Verification is_valid: {audit.is_valid}")
    if not audit.is_valid or audit.errors:
        for err in audit.errors:
            logger.error(f"  Audit failure: {err}")
        logger.error(f"Release '{args.release_id}' failed publication verification audit! Aborting with exit code 1.")
        return 1

    logger.info(f"Release '{args.release_id}' passed publication verification audit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
