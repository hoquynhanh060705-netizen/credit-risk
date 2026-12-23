"""Structural Point-in-Time (PIT) Temporal Filter via `date_decision` (SPEC-GOLD-FOUNDATION-V1).

Enforces AC-04 / G_GATE_03:
- `pit_date_columns` must be explicitly declared and non-empty for any PIT-filtered table.
- Rows with event_date >= scaffold.date_decision (`POST_DECISION`, same-day T0 included: strict past) AND rows with NULL or
  unparseable event_date (`MISSING_OR_INVALID_DATE`) are strictly excluded from event-dated
  aggregations (or trigger fail-closed exceptions in strict PITMode) and counted separately
  in `diagnostics/gold_pit_audit_summary.parquet`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
import uuid

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.gold.contracts import (
    InvalidEventDateError,
    InvalidScaffoldDateError,
    PITMode,
    PostDecisionLeakageError,
    assert_safe_01_path,
)


@dataclass(frozen=True)
class PITAuditRecord:
    """Audit record for a structural PIT filter execution on one table and subsplit."""

    feature_group_name: str
    source_table_name: str
    subsplit: str
    pit_date_columns: list[str]
    pit_mode: str
    total_input_rows: int
    retained_valid_pit_rows: int
    filtered_post_decision_rows: int
    filtered_null_or_unparseable_date_rows: int


def apply_structural_pit_filter(
    child_rel: duckdb.DuckDBPyRelation,
    scaffold_parquet_path: Path | str,
    pit_date_columns: Sequence[str] | None,
    con: duckdb.DuckDBPyConnection,
    feature_group_name: str = "default_group",
    source_table_name: str = "unknown_table",
    subsplit: str = "TRAIN_FIT",
    pit_mode: PITMode | str = PITMode.FILTER_INVALID_AND_POST_DECISION,
) -> tuple[duckdb.DuckDBPyRelation, PITAuditRecord]:
    """Filter child relation against scaffold.date_decision (T0) and return (filtered_rel, audit_record).

    AC-04 Enforcement:
    1. Rejects empty or None `pit_date_columns` with `ValueError`.
    2. Validates `scaffold.date_decision` has zero NULL or unparseable dates (`InvalidScaffoldDateError`).
    3. Classifies every child row matching the scaffold into:
       - `POST_DECISION`: at least one column in `pit_date_columns` parses to DATE >= T0 (same-day is excluded).
       - `MISSING_OR_INVALID_DATE`: not `POST_DECISION`, and at least one column in `pit_date_columns`
         is NULL or fails `TRY_CAST(col AS DATE)`.
       - `VALID_STRICT_PAST`: all columns in `pit_date_columns` parse to valid DATE < T0.
    4. Excludes both `POST_DECISION` and `MISSING_OR_INVALID_DATE` from the returned relation
       (or raises `PostDecisionLeakageError` / `InvalidEventDateError` according to `pit_mode`).
    """
    assert_safe_01_path(scaffold_parquet_path)
    if (
        pit_date_columns is None
        or isinstance(pit_date_columns, (str, bytes))
        or len(pit_date_columns) == 0
    ):
        raise ValueError(
            "AC-04 Violation: pit_date_columns must be a non-empty sequence of column names."
        )

    clean_cols: list[str] = []
    for col in pit_date_columns:
        if not isinstance(col, str) or not col.strip() or not col.strip().isidentifier():
            raise ValueError(f"AC-04 Violation: Invalid pit_date_column identifier '{col}'.")
        c_str = col.strip()
        if c_str not in clean_cols:
            clean_cols.append(c_str)

    if isinstance(pit_mode, PITMode):
        norm_mode = pit_mode
    elif isinstance(pit_mode, str):
        norm_mode = PITMode(pit_mode.strip().lower())
    else:
        raise ValueError(f"Invalid pit_mode: {pit_mode}")

    scaf_path = Path(scaffold_parquet_path)
    if not scaf_path.exists():
        raise FileNotFoundError(f"Scaffold parquet not found: '{scaf_path}'")
    scaf_sql = str(scaf_path.resolve()).replace("\\", "/")

    # 1. Verify scaffold date_decision integrity
    bad_scaf_dates = con.execute(
        f"""
        SELECT COUNT(*)
        FROM read_parquet('{scaf_sql}')
        WHERE date_decision IS NULL OR TRY_CAST(CAST(date_decision AS VARCHAR) AS DATE) IS NULL
        """
    ).fetchone()[0]
    if int(bad_scaf_dates) > 0:
        raise InvalidScaffoldDateError(
            f"AC-04 Violation: Scaffold '{scaf_path}' contains {bad_scaf_dates} NULL or unparseable date_decision row(s)."
        )

    # 2. Verify all declared pit_date_columns exist on child_rel
    actual_child_cols = set(child_rel.columns)
    missing_cols = [c for c in clean_cols if c not in actual_child_cols]
    if missing_cols:
        raise ValueError(
            f"AC-04 Violation: Declared pit_date_columns {missing_cols} not found in source table '{source_table_name}' "
            f"(available columns: {sorted(actual_child_cols)})."
        )
    if "case_id" not in actual_child_cols:
        raise ValueError(f"Source table '{source_table_name}' missing 'case_id' column.")

    token = uuid.uuid4().hex[:10]
    child_view = f"_tmp_pit_child_{token}"
    child_rel.create_view(child_view, replace=True)

    # Build SQL expressions for post-decision (>= T0, strict past) and missing/invalid date
    post_conds: list[str] = []
    invalid_conds: list[str] = []
    valid_conds: list[str] = []
    for c in clean_cols:
        cast_expr = f"TRY_CAST(CAST(c.\"{c}\" AS VARCHAR) AS DATE)"
        t0_expr = "TRY_CAST(CAST(s.date_decision AS VARCHAR) AS DATE)"
        post_conds.append(f"({cast_expr} IS NOT NULL AND {cast_expr} >= {t0_expr})")
        invalid_conds.append(f"(c.\"{c}\" IS NULL OR {cast_expr} IS NULL)")
        valid_conds.append(f"(c.\"{c}\" IS NOT NULL AND {cast_expr} IS NOT NULL AND {cast_expr} < {t0_expr})")

    is_post_sql = " OR ".join(post_conds)
    is_invalid_sql = " OR ".join(invalid_conds)
    is_valid_sql = " AND ".join(valid_conds)

    counts_row = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COALESCE(SUM(CASE WHEN ({is_post_sql}) THEN 1 ELSE 0 END), 0) AS post_rows,
            COALESCE(SUM(CASE WHEN NOT ({is_post_sql}) AND ({is_invalid_sql}) THEN 1 ELSE 0 END), 0) AS invalid_rows,
            COALESCE(SUM(CASE WHEN ({is_valid_sql}) THEN 1 ELSE 0 END), 0) AS valid_rows
        FROM {child_view} c
        INNER JOIN read_parquet('{scaf_sql}') s
            ON c.case_id = s.case_id
        """
    ).fetchone()

    total_rows = int(counts_row[0])
    post_rows = int(counts_row[1])
    invalid_rows = int(counts_row[2])
    valid_rows = int(counts_row[3])

    if total_rows != post_rows + invalid_rows + valid_rows:
        con.execute(f"DROP VIEW IF EXISTS {child_view}")
        raise RuntimeError(
            f"PIT classification conservation error: total={total_rows} != "
            f"post={post_rows} + invalid={invalid_rows} + valid={valid_rows}"
        )

    if norm_mode in (PITMode.FAIL_ON_POST_DECISION, PITMode.FAIL_ON_ANY_INVALID_PIT):
        if post_rows > 0:
            con.execute(f"DROP VIEW IF EXISTS {child_view}")
            raise PostDecisionLeakageError(
                f"AC-04 Violation: Detected {post_rows} post-decision row(s) (>= date_decision) "
                f"in '{source_table_name}' for subsplit '{subsplit}' under mode '{norm_mode.value}'."
            )
    if norm_mode == PITMode.FAIL_ON_ANY_INVALID_PIT and invalid_rows > 0:
        con.execute(f"DROP VIEW IF EXISTS {child_view}")
        raise InvalidEventDateError(
            f"AC-04 Violation: Detected {invalid_rows} NULL or unparseable event date row(s) "
            f"in '{source_table_name}' for subsplit '{subsplit}' under mode '{norm_mode.value}'."
        )

    # Materialize filtered child rows into an in-memory DuckDB table so the temporary view can be dropped cleanly
    filtered_tbl_name = f"_pit_filtered_{token}"
    con.execute(
        f"""
        CREATE TEMP TABLE {filtered_tbl_name} AS
        SELECT c.*
        FROM {child_view} c
        INNER JOIN read_parquet('{scaf_sql}') s
            ON c.case_id = s.case_id
        WHERE {is_valid_sql}
        """
    )
    con.execute(f"DROP VIEW IF EXISTS {child_view}")

    filtered_rel = con.sql(f"SELECT * FROM {filtered_tbl_name}")
    audit_record = PITAuditRecord(
        feature_group_name=feature_group_name,
        source_table_name=source_table_name,
        subsplit=subsplit,
        pit_date_columns=clean_cols,
        pit_mode=norm_mode.value,
        total_input_rows=total_rows,
        retained_valid_pit_rows=valid_rows,
        filtered_post_decision_rows=post_rows,
        filtered_null_or_unparseable_date_rows=invalid_rows,
    )
    return filtered_rel, audit_record


def write_pit_audit_summary(
    records: Sequence[PITAuditRecord],
    output_path: Path | str,
) -> Path:
    """Persist PITAuditRecord list to `diagnostics/gold_pit_audit_summary.parquet` (AC-04)."""
    out = Path(output_path)
    assert_safe_01_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            pa.field("feature_group_name", pa.string()),
            pa.field("source_table_name", pa.string()),
            pa.field("subsplit", pa.string()),
            pa.field("pit_date_columns", pa.list_(pa.string())),
            pa.field("pit_mode", pa.string()),
            pa.field("total_input_rows", pa.int64()),
            pa.field("retained_valid_pit_rows", pa.int64()),
            pa.field("filtered_post_decision_rows", pa.int64()),
            pa.field("filtered_null_or_unparseable_date_rows", pa.int64()),
        ]
    )
    rows = [asdict(r) for r in records]
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out)
    return out
