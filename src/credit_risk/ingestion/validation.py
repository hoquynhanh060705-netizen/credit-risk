"""Validation utilities for Bronze ingestion."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import pyarrow.parquet as pq

from credit_risk.ingestion.discovery import SourceFileInfo


def compute_file_sha256(path: Path | str, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute SHA256 digest of a file in streaming chunks (memory efficient)."""
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_schema_fingerprint(schema_pairs: Sequence[tuple[str, str]]) -> str:
    """Compute deterministic SHA256 fingerprint for a schema."""
    canonical = sorted([(name, str(dtype)) for name, dtype in schema_pairs])
    raw = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ParquetValidationResult:
    """Outcome of validating a Parquet file's metadata and schema."""

    is_valid: bool
    num_rows: int
    num_columns: int
    schema_list: list[tuple[str, str]]
    schema_fingerprint: str
    error: str | None = None


def validate_parquet_file(
    path: Path | str | Any,
    expected_info: SourceFileInfo | None = None,
    verify_data_pages: bool = False,
    expected_schema: Sequence[tuple[str, str]] | dict[str, str] | None = None,
) -> ParquetValidationResult:
    """Validate a Parquet file without loading its entire contents into Pandas/RAM.

    Checks:
    - File exists and is non-empty (or file-like stream is readable).
    - Parquet footer can be parsed.
    - Number of rows >= 0, number of columns > 0.
    - Column names are valid (non-empty, unique).
    - Required structural keys exist for the declared depth.
    - If train_base, 'target' and 'date_decision' must exist.
    - If verify_data_pages=True, streams record batches to detect corrupted data pages.
    - If expected_schema is provided, checks required columns and data types.
    """
    if hasattr(path, "read"):
        file_obj = path
    else:
        p = Path(path)
        if not p.is_file():
            return ParquetValidationResult(
                is_valid=False,
                num_rows=0,
                num_columns=0,
                schema_list=[],
                schema_fingerprint="",
                error=f"File not found: {p}",
            )

        if p.stat().st_size == 0:
            return ParquetValidationResult(
                is_valid=False,
                num_rows=0,
                num_columns=0,
                schema_list=[],
                schema_fingerprint="",
                error=f"File is empty (0 bytes): {p}",
            )
        file_obj = p

    try:
        pf = pq.ParquetFile(file_obj)
        meta = pf.metadata
        num_rows = meta.num_rows
        num_columns = meta.num_columns
        schema_arrow = pf.schema_arrow
    except Exception as exc:
        return ParquetValidationResult(
            is_valid=False,
            num_rows=0,
            num_columns=0,
            schema_list=[],
            schema_fingerprint="",
            error=f"Failed to read Parquet footer: {type(exc).__name__}: {exc}",
        )

    col_names = schema_arrow.names
    if len(col_names) == 0 or num_columns == 0:
        return ParquetValidationResult(
            is_valid=False,
            num_rows=num_rows,
            num_columns=0,
            schema_list=[],
            schema_fingerprint="",
            error="Parquet schema has no columns",
        )

    if len(col_names) != len(set(col_names)):
        return ParquetValidationResult(
            is_valid=False,
            num_rows=num_rows,
            num_columns=num_columns,
            schema_list=[],
            schema_fingerprint="",
            error="Duplicate column names found in Parquet schema",
        )

    schema_pairs = [(field.name, str(field.type)) for field in schema_arrow]
    fingerprint = compute_schema_fingerprint(schema_pairs)

    if expected_info is not None:
        col_set = set(col_names)
        col_types = {field.name: str(field.type).lower() for field in schema_arrow}

        # Depth check: check required keys
        for key in expected_info.required_keys:
            if key not in col_set:
                return ParquetValidationResult(
                    is_valid=False,
                    num_rows=num_rows,
                    num_columns=num_columns,
                    schema_list=schema_pairs,
                    schema_fingerprint=fingerprint,
                    error=f"Required depth-{expected_info.depth} key '{key}' missing from schema",
                )

        # Schema contract: case_id must be integer
        if "case_id" in col_types:
            t = col_types["case_id"]
            if not (t.startswith("int") or t.startswith("uint")):
                return ParquetValidationResult(
                    is_valid=False,
                    num_rows=num_rows,
                    num_columns=num_columns,
                    schema_list=schema_pairs,
                    schema_fingerprint=fingerprint,
                    error=f"Schema violation: 'case_id' must be integer type, got {col_types['case_id']}",
                )

        # Base table contracts
        if expected_info.table_name == "base":
            if "date_decision" not in col_set:
                return ParquetValidationResult(
                    is_valid=False,
                    num_rows=num_rows,
                    num_columns=num_columns,
                    schema_list=schema_pairs,
                    schema_fingerprint=fingerprint,
                    error="Schema violation: 'date_decision' is required for base table",
                )

            # Labeled base check
            if expected_info.split == "train":
                if "target" not in col_set:
                    return ParquetValidationResult(
                        is_valid=False,
                        num_rows=num_rows,
                        num_columns=num_columns,
                        schema_list=schema_pairs,
                        schema_fingerprint=fingerprint,
                        error="Required labeled 'target' column missing from train_base",
                    )
                t = col_types["target"]
                if not (t.startswith("int") or t.startswith("uint")):
                    return ParquetValidationResult(
                        is_valid=False,
                        num_rows=num_rows,
                        num_columns=num_columns,
                        schema_list=schema_pairs,
                        schema_fingerprint=fingerprint,
                        error=f"Schema violation: 'target' must be integer type, got {col_types['target']}",
                    )

    if expected_schema is not None:
        expected_dict = dict(expected_schema) if not isinstance(expected_schema, dict) else expected_schema
        actual_dict = dict(schema_pairs)
        for col_name, expected_dtype in expected_dict.items():
            if col_name not in actual_dict:
                return ParquetValidationResult(
                    is_valid=False,
                    num_rows=num_rows,
                    num_columns=num_columns,
                    schema_list=schema_pairs,
                    schema_fingerprint=fingerprint,
                    error=f"Required column '{col_name}' missing from schema",
                )
            actual_dtype = actual_dict[col_name]
            if actual_dtype != expected_dtype:
                return ParquetValidationResult(
                    is_valid=False,
                    num_rows=num_rows,
                    num_columns=num_columns,
                    schema_list=schema_pairs,
                    schema_fingerprint=fingerprint,
                    error=f"Column '{col_name}' type mismatch: expected {expected_dtype}, got {actual_dtype}",
                )

    if verify_data_pages:
        try:
            actual_rows = 0
            for batch in pf.iter_batches(batch_size=65536):
                actual_rows += batch.num_rows
            if actual_rows != num_rows:
                return ParquetValidationResult(
                    is_valid=False,
                    num_rows=actual_rows,
                    num_columns=num_columns,
                    schema_list=schema_pairs,
                    schema_fingerprint=fingerprint,
                    error=f"Row count mismatch: footer says {num_rows}, data pages have {actual_rows}",
                )
        except Exception as exc:
            return ParquetValidationResult(
                is_valid=False,
                num_rows=num_rows,
                num_columns=num_columns,
                schema_list=schema_pairs,
                schema_fingerprint=fingerprint,
                error=f"Parquet data page corruption: {type(exc).__name__}: {exc}",
            )

    return ParquetValidationResult(
        is_valid=True,
        num_rows=num_rows,
        num_columns=num_columns,
        schema_list=schema_pairs,
        schema_fingerprint=fingerprint,
        error=None,
    )
