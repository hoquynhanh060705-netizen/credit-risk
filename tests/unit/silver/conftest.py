"""Shared Pytest fixtures for Silver Layer Unit Tests.

Follows strict isolation rules: uses managed temporary directories, closes all DuckDB connections,
and enforces UTF-8 string handling for Windows environments.
"""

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
    """Creates an isolated base directory mimicking the credit-risk-data root.

    Uses tempfile.TemporaryDirectory for bulletproof Windows NTFS isolation,
    avoiding permission issues with stale or locked pytest-of-* directories.
    """
    with tempfile.TemporaryDirectory(prefix="cr_silver_") as td:
        base = Path(td).resolve() / "cdata"
        base.mkdir(parents=True, exist_ok=True)
        yield base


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


@pytest.fixture
def parquet_factory():
    """Factory helper to quickly write synthetic Parquet files with arbitrary data."""
    def _create_parquet(file_path: Path, data: dict[str, list], schema: pa.Schema | None = None) -> Path:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pydict(data, schema=schema)
        pq.write_table(table, file_path)
        return file_path

    return _create_parquet
