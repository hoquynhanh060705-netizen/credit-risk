"""CLI entrypoint for Bronze Ingestion Pipeline."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

import psutil

from credit_risk.common.storage import get_resolver
from credit_risk.ingestion.pipeline import BronzeIngestionPipeline

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("bronze_ingestion")


class MemorySampler:
    """Samples process memory periodically to capture true peak RSS (M05)."""

    def __init__(self, interval_sec: float = 0.01) -> None:
        self.interval = interval_sec
        self.proc = psutil.Process(os.getpid())
        self.peak_rss = self.proc.memory_info().rss
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                rss = self.proc.memory_info().rss
                if rss > self.peak_rss:
                    self.peak_rss = rss
            except Exception:
                pass
            time.sleep(self.interval)

    def stop(self) -> int:
        self._stop_event.set()
        self._thread.join(timeout=0.5)
        try:
            rss = self.proc.memory_info().rss
            if rss > self.peak_rss:
                self.peak_rss = rss
        except Exception:
            pass
        return self.peak_rss


def format_bytes(bytes_count: int | float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if bytes_count < 1024.0:
            return f"{bytes_count:.2f} {unit}"
        bytes_count /= 1024.0
    return f"{bytes_count:.2f} PB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Home Credit 2024 Bronze Ingestion CLI (Streaming, out-of-core, idempotent)"
    )
    parser.add_argument("--landing-dir", type=Path, help="Override landing layer directory")
    parser.add_argument("--bronze-dir", type=Path, help="Override bronze layer directory")
    parser.add_argument("--metadata-dir", type=Path, help="Override metadata manifests directory")
    parser.add_argument("--batch-id", type=str, help="Explicit batch ID")
    parser.add_argument("--table", "--source", type=str, dest="table", help="Filter ingestion to specific table/file")
    parser.add_argument("--dry-run", action="store_true", help="Perform preflight check without copying files")
    parser.add_argument("--retry", type=str, help="Retry a previously failed or partial batch ID")
    parser.add_argument("--inspect", "--status", type=str, dest="inspect", help="Inspect status of a batch ID")
    parser.add_argument("--list-batches", action="store_true", help="List all recorded bronze ingestion batches")
    parser.add_argument("--force", action="store_true", help="Force overwrite even if identical")
    parser.add_argument("--benchmark", action="store_true", help="Measure and report resource utilization (RSS, throughput, runtime)")

    args = parser.parse_args(argv)

    resolver = get_resolver()
    pipeline = BronzeIngestionPipeline(
        resolver=resolver,
        landing_dir=args.landing_dir,
        bronze_dir=args.bronze_dir,
        metadata_dir=args.metadata_dir,
    )

    if args.list_batches:
        batches = pipeline.list_batches()
        print(json.dumps(batches, indent=2))
        return 0

    if args.inspect:
        try:
            info = pipeline.inspect_batch(args.inspect)
            print(json.dumps(info, indent=2))
            return 0
        except FileNotFoundError as exc:
            logger.error(str(exc))
            return 1

    process = psutil.Process(os.getpid())
    sampler = MemorySampler(interval_sec=0.01)
    rss_before = process.memory_info().rss
    t0 = time.perf_counter()
    if args.benchmark:
        sampler.start()

    if args.retry:
        logger.info(f"Retrying batch '{args.retry}' (dry_run={args.dry_run})...")
        result = pipeline.retry_batch(args.retry, dry_run=args.dry_run)
    else:
        logger.info(
            f"Starting ingestion (table_filter={args.table}, dry_run={args.dry_run}, batch_id={args.batch_id})..."
        )
        result = pipeline.ingest_batch(
            batch_id=args.batch_id,
            table_filter=args.table,
            dry_run=args.dry_run,
            force=args.force,
        )

    t1 = time.perf_counter()
    peak_rss = sampler.stop() if args.benchmark else process.memory_info().rss
    rss_after = process.memory_info().rss
    duration = max(t1 - t0, 0.001)
    total_bytes = result.total_bytes
    throughput_mb_s = (total_bytes / (1024 * 1024)) / duration

    summary = {
        "batch_id": result.batch_id,
        "status": result.status,
        "total_files": result.total_files,
        "ingested_count": result.ingested_count,
        "skipped_count": result.skipped_count,
        "failed_count": result.failed_count,
        "total_bytes": result.total_bytes,
        "total_bytes_formatted": format_bytes(result.total_bytes),
        "total_rows": result.total_rows,
        "manifest_path": result.manifest_path,
        "success_marker": result.success_marker_path,
    }

    if args.benchmark:
        summary["benchmark"] = {
            "duration_seconds": round(duration, 3),
            "peak_rss_mb": round(peak_rss / (1024 * 1024), 2),
            "rss_delta_mb": round((rss_after - rss_before) / (1024 * 1024), 2),
            "throughput_mb_s": round(throughput_mb_s, 2),
        }

    print(json.dumps(summary, indent=2))
    return 0 if result.status in ("SUCCESS", "DRY_RUN") else 1


if __name__ == "__main__":
    sys.exit(main())
