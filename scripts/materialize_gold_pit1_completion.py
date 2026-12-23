"""Build only the approved Gold PIT1 completion data release and matrix."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import psutil

from credit_risk.gold.pit1_completion import publish


def main() -> None:
    process = psutil.Process()
    peak = {"uss": 0, "rss": 0}
    stop = threading.Event()

    def monitor() -> None:
        while not stop.is_set():
            memory = process.memory_full_info()
            for key in peak:
                peak[key] = max(peak[key], getattr(memory, key))
            if max(peak.values()) >= 3_350_000_000:
                print(f"ABORTED_RESOURCE_LIMIT {peak}", flush=True)
                os._exit(70)
            stop.wait(0.1)

    worker = threading.Thread(target=monitor, daemon=True)
    started = time.monotonic()
    worker.start()
    try:
        output = publish(Path(__file__).resolve().parent.parent)
    finally:
        stop.set()
        worker.join()
        print(f"elapsed={time.monotonic() - started:.2f}s peak_bytes={peak}", flush=True)
    print(f"COMMITTED {output.name}", flush=True)


if __name__ == "__main__":
    main()
