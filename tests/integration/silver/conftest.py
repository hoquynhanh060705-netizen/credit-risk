"""Shared Pytest fixtures for Silver Layer Integration Tests."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Generator
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.storage import SilverStorageResolver


@pytest.fixture
def silver_base_dir() -> Generator[Path, None, None]:
    """Creates an isolated base directory mimicking the credit-risk-data root for integration runs."""
    td = tempfile.TemporaryDirectory(prefix="cr_silver_int_", ignore_cleanup_errors=True)
    try:
        base = Path(td.name).resolve() / "cdata"
        base.mkdir(parents=True, exist_ok=True)
        yield base
    finally:
        import gc
        gc.collect()
        td.cleanup()


@pytest.fixture
def silver_resolver(silver_base_dir: Path) -> SilverStorageResolver:
    """Instantiates a SilverStorageResolver bound to the isolated temporary directory."""
    return SilverStorageResolver(base_dir=silver_base_dir)


@pytest.fixture
def duckdb_con() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    """Provides a managed DuckDB in-memory connection with guaranteed closure."""
    con = duckdb.connect()
    try:
        yield con
    finally:
        con.close()
