"""Silver Data Quality Validation and Bit-Exact Verification (Milestone 3).

Implements multi-flag DQ tagging, exact IEEE-754 preservation checks,
S_GATE_07 bit-exact round-trip verification, and two-tier anomaly ledgers
per SPEC-SILVER-C2-V3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
import sys
from typing import Any, Mapping, Sequence

import duckdb

# Preserve native DuckDB connection execute reference without global mutation (R01 / R2-01)
_orig_duckdb_execute = duckdb.DuckDBPyConnection.execute

from credit_risk.silver.contracts import (
    DQFlag,
    DQStatus,
    TableContract,
    get_table_contract,
)
from credit_risk.silver.storage import SilverStorageResolver

logger = logging.getLogger(__name__)


def is_date_column(col: str) -> bool:
    """Return True if column represents a date in Home Credit data contract.

    Home Credit convention: 'date_decision' or columns ending with suffix '_<digits>D' or '_D'.
    Avoids false positives from generic substrings like 'date' in 'candidate' or 'mandate'.
    """
    return col == "date_decision" or bool(re.search(r"_[0-9]+D$", col)) or col.endswith("_D")



# =====================================================================
# Dataclasses
# =====================================================================

@dataclass(frozen=True)
class ColumnAnomalySummary:
    """Summary statistics of column-level anomalies."""

    table_name: str
    column_name: str
    dtype: str
    total_rows: int
    null_count: int
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int
    unparseable_date_count: int
    _silver_source_shard: str = ""


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of Data Quality validation and bit-exact verification for a table."""

    table_name: str
    total_source_rows: int
    accepted_rows: int
    quarantined_rows: int
    gate_02_passed: bool
    gate_03_passed: bool
    gate_04_passed: bool
    gate_05_passed: bool
    gate_05_applicable: bool
    gate_07_passed: bool
    gate_07_mismatches: int
    gate_evidence: dict[str, Any] = field(default_factory=dict)
    column_summaries: tuple[ColumnAnomalySummary, ...] = field(default_factory=tuple)
    anomaly_ledger_row_count: int = 0
    warnings_count: int = 0
    clean_rows: int = 0

    @property
    def is_conserved(self) -> bool:
        """True if accepted + quarantined exactly equals total source rows."""
        return (self.accepted_rows + self.quarantined_rows) == self.total_source_rows


# =====================================================================
# SQL Generators for DQ Tagging
# =====================================================================

def build_row_dq_expressions(
    contract: TableContract,
    base_case_ids_table: str | None = None,
    parent_keys_table: str | None = None,
    existing_cols: set[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Build SQL expression snippets for checking each DQ condition.

    Returns:
        (flag_expressions, anomaly_col_exprs, anomaly_type_exprs)
    """
    if existing_cols is None:
        existing_cols = set(contract.schema.keys())

    flag_cases: list[str] = []
    anomaly_cols: list[str] = []
    anomaly_types: list[str] = []

    # 1. Mandatory key NULL check -> QUARANTINE_NULL_MANDATORY_KEY
    active_req_keys = [k for k in contract.required_keys if k in existing_cols]
    if active_req_keys:
        null_key_conds = [f'("{k}" IS NULL)' for k in active_req_keys]
        combined_null_cond = " OR ".join(null_key_conds)
        flag_cases.append(
            f"CASE WHEN ({combined_null_cond}) THEN '{DQFlag.QUARANTINE_NULL_MANDATORY_KEY}' ELSE NULL END"
        )
        anomaly_cols.append(
            f"CASE WHEN ({combined_null_cond}) THEN '{','.join(active_req_keys)}' ELSE NULL END"
        )
        anomaly_types.append(
            f"CASE WHEN ({combined_null_cond}) THEN '{DQFlag.QUARANTINE_NULL_MANDATORY_KEY}' ELSE NULL END"
        )

    # 2. Orphan case_id check -> QUARANTINE_ORPHAN_BASE_CASE
    pk_col = contract.primary_key[0]
    if base_case_ids_table and not contract.is_root_anchor and pk_col in existing_cols:
        flag_cases.append(
            f"CASE WHEN (\"{pk_col}\" IS NOT NULL AND _is_orphan_base_case = 1) "
            f"THEN '{DQFlag.QUARANTINE_ORPHAN_BASE_CASE}' ELSE NULL END"
        )
        anomaly_cols.append(
            f"CASE WHEN (\"{pk_col}\" IS NOT NULL AND _is_orphan_base_case = 1) "
            f"THEN '{pk_col}' ELSE NULL END"
        )
        anomaly_types.append(
            f"CASE WHEN (\"{pk_col}\" IS NOT NULL AND _is_orphan_base_case = 1) "
            f"THEN '{DQFlag.QUARANTINE_ORPHAN_BASE_CASE}' ELSE NULL END"
        )

    # 3. Orphan parent group check for Depth 2 -> WARN_ORPHAN_PARENT_GROUP or INFO_PARENT_CHECK_DEFERRED (Finding R-M3-04)
    if contract.depth == 2:
        if parent_keys_table:
            flag_cases.append(
                f"CASE WHEN (_is_orphan_parent_group = 1) "
                f"THEN '{DQFlag.WARN_ORPHAN_PARENT_GROUP}' ELSE NULL END"
            )
            anomaly_cols.append(
                f"CASE WHEN (_is_orphan_parent_group = 1) "
                f"THEN 'case_id,num_group1' ELSE NULL END"
            )
            anomaly_types.append(
                f"CASE WHEN (_is_orphan_parent_group = 1) "
                f"THEN '{DQFlag.WARN_ORPHAN_PARENT_GROUP}' ELSE NULL END"
            )
        else:
            # Standalone Depth 2 execution without parent key index: mark deferred check
            flag_cases.append(
                f"CASE WHEN (case_id IS NOT NULL AND num_group1 IS NOT NULL) "
                f"THEN '{DQFlag.INFO_PARENT_CHECK_DEFERRED}' ELSE NULL END"
            )
            anomaly_cols.append(
                f"CASE WHEN (case_id IS NOT NULL AND num_group1 IS NOT NULL) "
                f"THEN 'case_id,num_group1' ELSE NULL END"
            )
            anomaly_types.append(
                f"CASE WHEN (case_id IS NOT NULL AND num_group1 IS NOT NULL) "
                f"THEN '{DQFlag.INFO_PARENT_CHECK_DEFERRED}' ELSE NULL END"
            )

    # 4. Non-finite float check (IEEE-754 NaN or Inf) on DOUBLE columns
    double_cols = [
        col for col, dtype in contract.schema.items()
        if dtype.upper() == "DOUBLE" and col in existing_cols
    ]
    if double_cols:
        nonfinite_checks = [
            f"(COALESCE(isnan(\"{col}\"), FALSE) OR COALESCE(isinf(\"{col}\"), FALSE))"
            for col in double_cols
        ]
        combined_nonfinite = " OR ".join(nonfinite_checks)
        flag_cases.append(
            f"CASE WHEN ({combined_nonfinite}) THEN '{DQFlag.WARN_NONFINITE_FLOAT}' ELSE NULL END"
        )
        # Detailed columns with non-finite values (Finding C11: Specific anomaly types IEEE_NAN, POS_INF, NEG_INF)
        for col in double_cols:
            anomaly_cols.append(
                f"CASE WHEN (COALESCE(isnan(\"{col}\"), FALSE) OR COALESCE(isinf(\"{col}\"), FALSE)) "
                f"THEN '{col}' ELSE NULL END"
            )
            anomaly_types.append(
                f"CASE "
                f"WHEN COALESCE(isnan(\"{col}\"), FALSE) THEN 'IEEE_NAN' "
                f"WHEN COALESCE(isinf(\"{col}\"), FALSE) AND \"{col}\" > 0 THEN 'POS_INF' "
                f"WHEN COALESCE(isinf(\"{col}\"), FALSE) AND \"{col}\" < 0 THEN 'NEG_INF' "
                f"ELSE NULL END"
            )

    # 5. Unparseable date string check (e.g. date_decision, *_D columns)
    date_cols = [
        col for col, dtype in contract.schema.items()
        if dtype.upper() == "VARCHAR" and is_date_column(col) and col in existing_cols
    ]
    if date_cols:
        for col in date_cols:
            unparseable_check = (
                f"(\"{col}\" IS NOT NULL AND length(trim(\"{col}\")) > 0 "
                f"AND TRY_CAST(\"{col}\" AS DATE) IS NULL)"
            )
            flag_cases.append(
                f"CASE WHEN ({unparseable_check}) THEN '{DQFlag.WARN_UNPARSEABLE_DATE_STRING}' ELSE NULL END"
            )
            anomaly_cols.append(
                f"CASE WHEN ({unparseable_check}) THEN '{col}' ELSE NULL END"
            )
            anomaly_types.append(
                f"CASE WHEN ({unparseable_check}) THEN '{DQFlag.WARN_UNPARSEABLE_DATE_STRING}' ELSE NULL END"
            )

    # 6. Duplicate row / Key collision checks (Finding R-M3-01: row-level indicators)
    cand_key_cols = list(contract.candidate_keys[0])
    flag_cases.append(
        f"CASE WHEN (COALESCE(_is_exact_dup, 0) = 1) THEN '{DQFlag.WARN_EXACT_DUPLICATE_ROW}' ELSE NULL END"
    )
    anomaly_cols.append(
        f"CASE WHEN (COALESCE(_is_exact_dup, 0) = 1) THEN 'ROW' ELSE NULL END"
    )
    anomaly_types.append(
        f"CASE WHEN (COALESCE(_is_exact_dup, 0) = 1) THEN '{DQFlag.WARN_EXACT_DUPLICATE_ROW}' ELSE NULL END"
    )

    flag_cases.append(
        f"CASE WHEN (COALESCE(_is_key_collision, 0) = 1) THEN '{DQFlag.WARN_KEY_COLLISION_DIFF_VALUES}' ELSE NULL END"
    )
    anomaly_cols.append(
        f"CASE WHEN (COALESCE(_is_key_collision, 0) = 1) THEN '{','.join(cand_key_cols)}' ELSE NULL END"
    )
    anomaly_types.append(
        f"CASE WHEN (COALESCE(_is_key_collision, 0) = 1) THEN '{DQFlag.WARN_KEY_COLLISION_DIFF_VALUES}' ELSE NULL END"
    )

    return flag_cases, anomaly_cols, anomaly_types


# =====================================================================
# S_GATE_07 Bit-Exact Round-Trip Verification
# =====================================================================

def verify_gate_07_roundtrip(
    con: duckdb.DuckDBPyConnection,
    source_table_or_view: str,
    silver_table_or_view: str,
    contract: TableContract,
) -> tuple[bool, int]:
    """Verify 100% bit-exact value preservation between Bronze source and Silver table.

    Performs:
    1. Row count equality check: count(source) == count(silver)
    2. 1-to-1 INNER JOIN on (_silver_source_shard, _silver_file_row_number).
       For DOUBLE columns: checks (b.col IS DISTINCT FROM s.col) OR
                           (isnan(b.col) != isnan(s.col)) OR
                           (isinf(b.col) != isinf(s.col))
                           with NULL-safe COALESCE.
       For non-float columns: checks (b.col IS DISTINCT FROM s.col).

    Returns:
        (passed: bool, mismatch_count: int)
    """
    # Finding T-M3-01 & C03: Check row count equality and distinct physical row identity
    src_count = con.execute(f"SELECT COUNT(*) FROM {source_table_or_view}").fetchone()[0]
    tgt_count = con.execute(f"SELECT COUNT(*) FROM {silver_table_or_view}").fetchone()[0]
    if src_count != tgt_count:
        row_diff = abs(src_count - tgt_count)
        logger.error(
            f"S_GATE_07 count mismatch on '{contract.table_name}': "
            f"source={src_count} vs silver={tgt_count} (diff={row_diff})"
        )
        return False, row_diff

    src_dup = con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT 1 FROM {source_table_or_view}
            GROUP BY _silver_source_shard, _silver_file_row_number
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    tgt_dup = con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT 1 FROM {silver_table_or_view}
            GROUP BY _silver_source_shard, _silver_file_row_number
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    if src_dup > 0 or tgt_dup > 0:
        diff = max(src_dup, tgt_dup, 1)
        logger.error(
            f"S_GATE_07 duplicate lineage identity on '{contract.table_name}': "
            f"source duplicate keys={src_dup}, target duplicate keys={tgt_dup}"
        )
        return False, diff

    col_tuples = con.execute(f"PRAGMA table_info('{source_table_or_view}')").fetchall()
    src_cols_info = {row[1]: row[2].upper() for row in col_tuples}
    tgt_col_tuples = con.execute(f"PRAGMA table_info('{silver_table_or_view}')").fetchall()
    tgt_cols = {row[1] for row in tgt_col_tuples}

    diff_checks: list[str] = []

    expected_src_cols = {
        c
        for c in src_cols_info
        if not c.startswith("_silver_")
        and not c.startswith("_anomaly_")
        and c not in ("filename", "file_row_number")
    }
    missing_cols = sorted(expected_src_cols - tgt_cols)
    if missing_cols:
        logger.error(
            f"S_GATE_07 missing source columns on '{contract.table_name}': {missing_cols}"
        )
        return False, len(missing_cols)

    # Check all expected source columns present in target
    check_cols = {c: src_cols_info[c] for c in sorted(expected_src_cols)}

    for col, dtype in check_cols.items():
        if dtype == "DOUBLE" or dtype == "FLOAT":
            expr = (
                f"COALESCE("
                f'(b."{col}" IS DISTINCT FROM s."{col}") '
                f'OR (COALESCE(isnan(b."{col}"), FALSE) != COALESCE(isnan(s."{col}"), FALSE)) '
                f'OR (COALESCE(isinf(b."{col}"), FALSE) != COALESCE(isinf(s."{col}"), FALSE)) '
                f'OR (b."{col}" = 0.0 AND s."{col}" = 0.0 AND (1.0 / b."{col}") IS DISTINCT FROM (1.0 / s."{col}")), '
                f"FALSE)"
            )
        else:
            expr = f'(b."{col}" IS DISTINCT FROM s."{col}")'
        diff_checks.append(f"({expr})")

    combined_diff = " OR \n        ".join(diff_checks) if diff_checks else "FALSE"

    # Line-by-line verification partitioned by physical source shard (C03) to guarantee out-of-core bounded memory
    shards_res = con.execute(f"SELECT DISTINCT _silver_source_shard FROM {source_table_or_view} ORDER BY 1").fetchall()
    shards = [r[0] for r in shards_res]

    total_mismatches = 0
    for shard in shards:
        escaped_shard = str(shard).replace("'", "''")
        mismatch_sql = f"""
        SELECT COUNT(*) AS mismatch_count
        FROM (SELECT * FROM {source_table_or_view} WHERE _silver_source_shard = '{escaped_shard}') b
        FULL OUTER JOIN (SELECT * FROM {silver_table_or_view} WHERE _silver_source_shard = '{escaped_shard}') s
          ON b._silver_file_row_number = s._silver_file_row_number
        WHERE b._silver_source_shard IS NULL 
           OR s._silver_source_shard IS NULL
           OR ({combined_diff})
        """
        res = con.execute(mismatch_sql).fetchone()
        shard_mismatch = res[0] if res else 0
        if shard_mismatch > 0:
            total_mismatches += shard_mismatch

    return (total_mismatches == 0), total_mismatches


# =====================================================================
# Column Anomaly Summary Collector
# =====================================================================

def collect_column_anomaly_summary(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    source_table_or_view: str,
    contract: TableContract,
) -> list[ColumnAnomalySummary]:
    """Calculate exact anomaly counts for each column in the table, grouped by shard."""
    col_tuples = con.execute(f"PRAGMA table_info('{source_table_or_view}')").fetchall()
    existing_cols = {row[1] for row in col_tuples}

    has_shard = "_silver_source_shard" in existing_cols
    select_items: list[str] = []
    if has_shard:
        select_items.append("_silver_source_shard")
    select_items.append("COUNT(*) AS total_rows")

    checked_cols = [col for col in contract.schema.keys() if col in existing_cols]

    for col in checked_cols:
        dtype = contract.schema[col]
        # NULL count
        select_items.append(f'COUNT(CASE WHEN "{col}" IS NULL THEN 1 END) AS "{col}__null"')

        # Float anomalies
        if dtype.upper() == "DOUBLE":
            select_items.append(f'COUNT(CASE WHEN COALESCE(isnan("{col}"), FALSE) THEN 1 END) AS "{col}__nan"')
            select_items.append(f'COUNT(CASE WHEN COALESCE(isinf("{col}"), FALSE) AND "{col}" > 0 THEN 1 END) AS "{col}__pos_inf"')
            select_items.append(f'COUNT(CASE WHEN COALESCE(isinf("{col}"), FALSE) AND "{col}" < 0 THEN 1 END) AS "{col}__neg_inf"')
        else:
            select_items.append(f'0 AS "{col}__nan"')
            select_items.append(f'0 AS "{col}__pos_inf"')
            select_items.append(f'0 AS "{col}__neg_inf"')

        # Date anomalies
        if dtype.upper() == "VARCHAR" and is_date_column(col):
            select_items.append(
                f'COUNT(CASE WHEN "{col}" IS NOT NULL AND length(trim("{col}")) > 0 '
                f'AND TRY_CAST("{col}" AS DATE) IS NULL THEN 1 END) AS "{col}__unparseable_date"'
            )
        else:
            select_items.append(f'0 AS "{col}__unparseable_date"')

    group_clause = "GROUP BY _silver_source_shard" if has_shard else ""
    sql = f"SELECT \n  " + ",\n  ".join(select_items) + f"\nFROM {source_table_or_view} {group_clause}"
    rows = con.execute(sql).fetchall()
    if not rows:
        return []

    summaries: list[ColumnAnomalySummary] = []

    for row in rows:
        shard_val = row[0] if has_shard else ""
        total_rows = row[1] if has_shard else row[0]
        base_offset = 2 if has_shard else 1

        for idx, col in enumerate(checked_cols):
            offset = base_offset + (idx * 5)
            null_c = row[offset]
            nan_c = row[offset + 1]
            pos_inf_c = row[offset + 2]
            neg_inf_c = row[offset + 3]
            unp_date_c = row[offset + 4]

            summaries.append(
                ColumnAnomalySummary(
                    table_name=table_name,
                    column_name=col,
                    dtype=contract.schema[col],
                    total_rows=total_rows,
                    null_count=null_c,
                    nan_count=nan_c,
                    pos_inf_count=pos_inf_c,
                    neg_inf_count=neg_inf_c,
                    unparseable_date_count=unp_date_c,
                    _silver_source_shard=shard_val,
                )
            )

    return summaries