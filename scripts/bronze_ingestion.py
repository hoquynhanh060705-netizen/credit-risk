#!/usr/bin/env python
"""Executable script for Bronze Ingestion CLI."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from credit_risk.ingestion.cli import main

if __name__ == "__main__":
    sys.exit(main())
