"""Gold 1:1 Case-Level Feature Aggregator with 4-State MNAR Semantics (SPEC-GOLD-FOUNDATION-V1).

Enforces:
- AC-03 / G_GATE_01: Rejects any input/output containing `target` or `target_amount` and verifies
  the physical Parquet footer on disk.
- AC-05 / G_GATE_04: Preserves 1:1 bi-directional `case_id` equality with the split scaffold and
  distinguishes all 4 mathematical states without `COALESCE(..., 0)` corruption:
  1. `NO_RECORD` (absent in child table or all child rows filtered out by PIT):
     `has_<tbl>_records = FALSE`, `<tbl>_record_count = 0`, `<tbl>_<col>_nonnull_count = 0`,
     `sum/avg/min/max = NULL`.
  2. `ALL_NULL` (present in child table, all values of `<col>` are NULL / NaN / ±Inf):
     `has_<tbl>_records = TRUE`, `<tbl>_record_count >= 1`, `<tbl>_<col>_nonnull_count = 0`,
     `sum/avg/min/max = NULL`.
  3. `ALL_ZERO` (present in child table, all finite values of `<col>` equal 0.0):
     `has_<tbl>_records = TRUE`, `<tbl>_<col>_nonnull_count >= 1`,
     `sum = 0.0`, `avg = 0.0`, `min = 0.0`, `max = 0.0`.
  4. `MIXED_FINITE` (present in child table with 0.0 and non-zero finite values):
     `<tbl>_<col>_nonnull_count` counts all finite values (including 0.0), and
     `sum/avg/min/max` return exact mathematical results.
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
    FORBIDDEN_GOLD_FEATURE_COLUMNS,
    ForbiddenGoldLabelColumnError,
    GoldFeatureGroupSpec,
    ScaffoldCardinalityMismatchError,
    assert_no_forbidden_label_columns_in_parquet,
    assert_safe_01_path,
)


@dataclass(frozen=True)
class MNARCoverageRecord:
    """Diagnostic summary of MNAR and 4-state distribution for a Gold feature column."""

    feature_group_name: str
    source_table_name: str
    subsplit: str
    column_name: str
    total_scaffold_cases: int
    no_record_cases: int
    all_null_cases: int
    all_zero_cases: int
    nonzero_or_mixed_finite_cases: int


def aggregate_child_to_gold_scaffold(
    spec: GoldFeatureGroupSpec,
    child_rel: duckdb.DuckDBPyRelation,
    scaffold_parquet_path: Path | str,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    subsplit: str = "TRAIN_FIT",
) -> list[MNARCoverageRecord]:
    """Aggregate child relation onto 1:1 split scaffold and verify physical output invariants (AC-03 & AC-05)."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)

    scaf_path = Path(scaffold_parquet_path)
    out_path = Path(output_parquet_path)
    if not scaf_path.exists():
        raise FileNotFoundError(f"Scaffold file not found: '{scaf_path}'")

    # AC-03: Reject child relation if it carries forbidden label columns
    child_cols_lower = {c.lower() for c in child_rel.columns}
    forbidden_in_child = sorted(
        child_cols_lower.intersection(FORBIDDEN_GOLD_FEATURE_COLUMNS)
    )
    if forbidden_in_child:
        raise ForbiddenGoldLabelColumnError(
            f"AC-03 Violation: Child relation for '{spec.source_table_name}' contains "
            f"forbidden label column(s): {forbidden_in_child}."
        )

    actual_cols = set(child_rel.columns)
    if "case_id" not in actual_cols:
        raise ValueError(
            f"Child relation for '{spec.source_table_name}' missing required 'case_id' column."
        )
    missing_num_cols = [c for c in spec.numeric_columns if c not in actual_cols]
    if missing_num_cols:
        raise ValueError(
            f"Numeric columns {missing_num_cols} not found in '{spec.source_table_name}'."
        )

    tbl = spec.prefix
    if not tbl.isidentifier():
        raise ValueError(f"Invalid column prefix '{tbl}'.")

    token = uuid.uuid4().hex[:10]
    child_view = f"_tmp_agg_child_{token}"
    child_rel.create_view(child_view, replace=True)

    try:
        agg_exprs: list[str] = ["COUNT(*) AS _child_record_count"]
        select_exprs: list[str] = [
            "CAST(s.case_id AS BIGINT) AS case_id",
            f"CASE WHEN COALESCE(a._child_record_count, 0) > 0 THEN TRUE ELSE FALSE END AS has_{tbl}_records",
            f"CAST(COALESCE(a._child_record_count, 0) AS BIGINT) AS {tbl}_record_count",
        ]

        for col in spec.numeric_columns:
            if not col.isidentifier():
                raise ValueError(f"Invalid numeric column identifier '{col}'.")
            finite_expr = (
                f"CASE WHEN c.\"{col}\" IS NULL "
                f"OR COALESCE(isnan(CAST(c.\"{col}\" AS DOUBLE)), FALSE) "
                f"OR COALESCE(isinf(CAST(c.\"{col}\" AS DOUBLE)), FALSE) "
                f"THEN NULL ELSE CAST(c.\"{col}\" AS DOUBLE) END"
            )
            agg_exprs.extend(
                [
                    f"COUNT({finite_expr}) AS \"{tbl}_{col}_nonnull_count\"",
                    f"SUM({finite_expr}) AS \"{tbl}_{col}_sum\"",
                    f"AVG({finite_expr}) AS \"{tbl}_{col}_avg\"",
                    f"MIN({finite_expr}) AS \"{tbl}_{col}_min\"",
                    f"MAX({finite_expr}) AS \"{tbl}_{col}_max\"",
                ]
            )
            select_exprs.extend(
                [
                    f"CAST(COALESCE(a.\"{tbl}_{col}_nonnull_count\", 0) AS BIGINT) AS \"{tbl}_{col}_nonnull_count\"",
                    f"CAST(a.\"{tbl}_{col}_sum\" AS DOUBLE) AS \"{tbl}_{col}_sum\"",
                    f"CAST(a.\"{tbl}_{col}_avg\" AS DOUBLE) AS \"{tbl}_{col}_avg\"",
                    f"CAST(a.\"{tbl}_{col}_min\" AS DOUBLE) AS \"{tbl}_{col}_min\"",
                    f"CAST(a.\"{tbl}_{col}_max\" AS DOUBLE) AS \"{tbl}_{col}_max\"",
                ]
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        scaf_sql = str(scaf_path.resolve()).replace("\\", "/")
        out_sql = str(out_path.resolve()).replace("\\", "/")

        con.execute(
            f"""
            COPY (
                WITH child_agg AS (
                    SELECT
                        c.case_id,
                        {', '.join(agg_exprs)}
                    FROM {child_view} c
                    WHERE c.case_id IS NOT NULL
                    GROUP BY c.case_id
                )
                SELECT
                    {', '.join(select_exprs)}
                FROM read_parquet('{scaf_sql}') s
                LEFT JOIN child_agg a
                    ON s.case_id = a.case_id
                ORDER BY s.case_id
            ) TO '{out_sql}' (FORMAT PARQUET)
            """
        )
    finally:
        con.execute(f"DROP VIEW IF EXISTS {child_view}")

    # AC-03: Verify physical Parquet footer has 0 forbidden label columns
    assert_no_forbidden_label_columns_in_parquet(out_path)

    # AC-05 / AC-02: Verify 1:1 bi-directional case_id set equality with scaffold
    scaf_cids = {
        int(r[0])
        for r in con.execute(
            f"SELECT case_id FROM read_parquet('{scaf_sql}')"
        ).fetchall()
    }
    out_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(case_id) AS nonnull_rows,
            COUNT(DISTINCT case_id) AS distinct_rows
        FROM read_parquet('{out_sql}')
        """
    ).fetchone()
    if (
        int(out_stats[0]) != int(out_stats[1])
        or int(out_stats[0]) != int(out_stats[2])
        or int(out_stats[0]) != len(scaf_cids)
    ):
        raise ScaffoldCardinalityMismatchError(
            f"AC-05 Violation: Feature table '{out_path}' failed 1:1 cardinality check "
            f"(stats={out_stats}, expected={len(scaf_cids)})."
        )
    out_cids = {
        int(r[0])
        for r in con.execute(
            f"SELECT case_id FROM read_parquet('{out_sql}')"
        ).fetchall()
    }
    if out_cids != scaf_cids:
        raise ScaffoldCardinalityMismatchError(
            f"AC-05 Violation: Feature table '{out_path}' case_id set does not equal scaffold case_id set."
        )

    # Compute 4-state MNAR coverage diagnostics for each numeric column
    coverage_records: list[MNARCoverageRecord] = []
    for col in spec.numeric_columns:
        has_rec_col = f"has_{tbl}_records"
        nn_col = f"{tbl}_{col}_nonnull_count"
        min_col = f"{tbl}_{col}_min"
        max_col = f"{tbl}_{col}_max"

        diag_row = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_cases,
                COALESCE(SUM(CASE WHEN NOT "{has_rec_col}" THEN 1 ELSE 0 END), 0) AS no_record_cases,
                COALESCE(SUM(CASE WHEN "{has_rec_col}" AND "{nn_col}" = 0 THEN 1 ELSE 0 END), 0) AS all_null_cases,
                COALESCE(SUM(CASE WHEN "{has_rec_col}" AND "{nn_col}" > 0 AND "{min_col}" = 0.0 AND "{max_col}" = 0.0 THEN 1 ELSE 0 END), 0) AS all_zero_cases,
                COALESCE(SUM(CASE WHEN "{has_rec_col}" AND "{nn_col}" > 0 AND NOT ("{min_col}" = 0.0 AND "{max_col}" = 0.0) THEN 1 ELSE 0 END), 0) AS nonzero_or_mixed_cases
            FROM read_parquet('{out_sql}')
            """
        ).fetchone()

        coverage_records.append(
            MNARCoverageRecord(
                feature_group_name=spec.feature_group_name,
                source_table_name=tbl,
                subsplit=subsplit,
                column_name=col,
                total_scaffold_cases=int(diag_row[0]),
                no_record_cases=int(diag_row[1]),
                all_null_cases=int(diag_row[2]),
                all_zero_cases=int(diag_row[3]),
                nonzero_or_mixed_finite_cases=int(diag_row[4]),
            )
        )

    return coverage_records


def write_mnar_coverage_summary(
    records: Sequence[MNARCoverageRecord],
    output_path: Path | str,
) -> Path:
    """Persist MNARCoverageRecord list to `diagnostics/gold_mnar_coverage_summary.parquet` (AC-05)."""
    out = Path(output_path)
    assert_safe_01_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            pa.field("feature_group_name", pa.string()),
            pa.field("source_table_name", pa.string()),
            pa.field("subsplit", pa.string()),
            pa.field("column_name", pa.string()),
            pa.field("total_scaffold_cases", pa.int64()),
            pa.field("no_record_cases", pa.int64()),
            pa.field("all_null_cases", pa.int64()),
            pa.field("all_zero_cases", pa.int64()),
            pa.field("nonzero_or_mixed_finite_cases", pa.int64()),
        ]
    )
    rows = [asdict(r) for r in records]
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out)
    return out
