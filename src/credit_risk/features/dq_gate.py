"""Pre-Materialization Source DQ Gate (P1.1): TRY_CAST, grain uniqueness, bi-directional anti-join & quarantine parity."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Mapping, Sequence

import duckdb

from credit_risk.silver.contracts import TableContract, get_table_contract


@dataclass(frozen=True)
class SourceDQReport:
    """Structured Data Quality & Quarantine Gate report for one source relation."""

    table_name: str
    grain: tuple[str, ...]
    total_rows: int
    schema_valid: bool
    missing_columns: list[str]
    extra_columns: list[str]
    dtype_mismatches: dict[str, tuple[str, str]]
    try_cast_errors: dict[str, int]
    nonfinite_counts: dict[str, int]
    null_mandatory_key_rows: int
    duplicate_key_groups: int
    duplicate_extra_rows: int
    orphan_rows_in_source: int
    base_cases_without_record: int
    quarantined_rows_computed: int
    passed: bool
    raw_nonfinite_counts_before_safe_null: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def run_source_dq_gate(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    relation_name: str,
    *,
    try_cast_errors: Mapping[str, int] | None = None,
    raw_nonfinite_counts_before_safe_null: Mapping[str, int] | None = None,
    base_relation_name: str | None = None,
    require_1_to_1_with_base: bool = False,
    allow_duplicate_grain: bool = False,
) -> SourceDQReport:
    """Execute full DQ Gate on a DuckDB relation/view against the table's Silver contract."""
    contract: TableContract = get_table_contract(table_name)
    actual_schema = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {relation_name}").fetchall()}

    missing = [c for c in contract.schema if c not in actual_schema]
    extra = [c for c in actual_schema if c not in contract.schema]
    dtype_mismatches = {
        c: (exp, actual_schema[c])
        for c, exp in contract.schema.items()
        if c in actual_schema and actual_schema[c].upper() != exp.upper()
    }
    schema_valid = not (missing or dtype_mismatches)

    total_rows = int(con.execute(f"SELECT COUNT(*) FROM {relation_name}").fetchone()[0])

    # Non-finite values on DOUBLE columns (after/outside SAFE_NULL)
    dbl_cols = [c for c, t in contract.schema.items() if t.upper() == "DOUBLE" and c in actual_schema]
    if dbl_cols:
        nf_expr = ", ".join(f'COUNT(*) FILTER (WHERE "{c}" IS NOT NULL AND NOT isfinite("{c}"))' for c in dbl_cols)
        nf_vals = con.execute(f"SELECT {nf_expr} FROM {relation_name}").fetchone()
        nonfinite_counts = {c: int(v) for c, v in zip(dbl_cols, nf_vals) if v > 0}
    else:
        nonfinite_counts = {}

    # Mandatory key NULL count
    req_keys = [k for k in contract.required_keys if k in actual_schema]
    if req_keys:
        null_cond = " OR ".join(f'"{k}" IS NULL' for k in req_keys)
        null_key_rows = int(con.execute(f"SELECT COUNT(*) FROM {relation_name} WHERE {null_cond}").fetchone()[0])
    else:
        null_key_rows = 0

    # Unique key check by grain
    pk = tuple(contract.primary_key)
    if all(k in actual_schema for k in pk):
        pk_cols = ", ".join(f'"{k}"' for k in pk)
        not_null_pk = " AND ".join(f'"{k}" IS NOT NULL' for k in pk)
        dup_groups, dup_extra = con.execute(
            f"SELECT COUNT(*), COALESCE(SUM(cnt - 1), 0) "
            f"FROM (SELECT {pk_cols}, COUNT(*) AS cnt FROM {relation_name} WHERE {not_null_pk} GROUP BY {pk_cols} HAVING COUNT(*) > 1)"
        ).fetchone()
        duplicate_key_groups = int(dup_groups)
        duplicate_extra_rows = int(dup_extra)
    else:
        duplicate_key_groups = 0
        duplicate_extra_rows = 0

    # Bi-directional anti-join against base (case_id)
    if base_relation_name is not None and "case_id" in actual_schema:
        orphan_rows = int(
            con.execute(
                f"SELECT COUNT(*) FROM {relation_name} s ANTI JOIN {base_relation_name} b ON s.case_id = b.case_id"
            ).fetchone()[0]
        )
        base_missing = int(
            con.execute(
                f"SELECT COUNT(*) FROM {base_relation_name} b ANTI JOIN {relation_name} s ON b.case_id = s.case_id"
            ).fetchone()[0]
        )
    else:
        orphan_rows = 0
        base_missing = 0

    # Computed quarantine rows under Silver contract (NULL mandatory key OR orphan base case_id)
    if base_relation_name is not None and req_keys:
        null_cond = " OR ".join(f's."{k}" IS NULL' for k in req_keys)
        quarantined_rows = int(
            con.execute(
                f"SELECT COUNT(*) FROM {relation_name} s "
                f"LEFT JOIN (SELECT DISTINCT case_id FROM {base_relation_name}) b ON s.case_id = b.case_id "
                f"WHERE ({null_cond}) OR (b.case_id IS NULL)"
            ).fetchone()[0]
        )
    else:
        quarantined_rows = null_key_rows

    cast_errors = dict(try_cast_errors or {})
    has_cast_error = any(v > 0 for v in cast_errors.values())
    passed = (
        schema_valid
        and not has_cast_error
        and not nonfinite_counts
        and null_key_rows == 0
        and orphan_rows == 0
        and (allow_duplicate_grain or duplicate_extra_rows == 0)
        and (not require_1_to_1_with_base or base_missing == 0)
    )

    return SourceDQReport(
        table_name=contract.table_name,
        grain=pk,
        total_rows=total_rows,
        schema_valid=schema_valid,
        missing_columns=missing,
        extra_columns=extra,
        dtype_mismatches=dtype_mismatches,
        try_cast_errors=cast_errors,
        nonfinite_counts=nonfinite_counts,
        null_mandatory_key_rows=null_key_rows,
        duplicate_key_groups=duplicate_key_groups,
        duplicate_extra_rows=duplicate_extra_rows,
        orphan_rows_in_source=orphan_rows,
        base_cases_without_record=base_missing,
        quarantined_rows_computed=quarantined_rows,
        passed=passed,
        raw_nonfinite_counts_before_safe_null=dict(raw_nonfinite_counts_before_safe_null or {}),
    )
