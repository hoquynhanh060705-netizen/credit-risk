"""Silver Routing and Disjoint Quarantine Engine (Milestone 3).

Appends physical row identity (_silver_source_shard, _silver_file_row_number),
evaluates multi-flag DQ rules, routes records into disjoint accepted and
quarantined partitions, writes anomaly ledgers, and enforces S_GATE_07 bit-exact verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.silver.contracts import (
    ContractGateViolationError,
    DQFlag,
    DQStatus,
    TableContract,
    get_table_contract,
    validate_contract_schema,
)
from credit_risk.silver.storage import SilverStorageResolver
from credit_risk.silver.validation import (
    ColumnAnomalySummary,
    ValidationResult,
    build_row_dq_expressions,
    collect_column_anomaly_summary,
    verify_gate_07_roundtrip,
)

logger = logging.getLogger(__name__)


class RoutingInvariantViolationError(RuntimeError):
    """Raised when record conservation or disjoint partition equations fail."""


class BitExactVerificationError(RuntimeError):
    """Raised when S_GATE_07 bit-exact round-trip verification detects mismatches."""


class SilverTableRouter:
    """Orchestrates source ingestion, DQ tagging, disjoint routing, and ledger creation."""

    def __init__(self, resolver: SilverStorageResolver) -> None:
        self.resolver = resolver

    def process_table(
        self,
        table_name: str,
        source_parquet_paths: Sequence[str | Path],
        release_id: str,
        batch_id: str,
        con: duckdb.DuckDBPyConnection | None = None,
        base_case_ids_table: str | None = None,
        parent_keys_table: str | None = None,
        is_staging: bool = True,
    ) -> ValidationResult:
        """Process a single Silver table through the Stage 1 routing engine.

        Args:
            table_name: Logical name of the table (e.g. 'base', 'static_0').
            source_parquet_paths: Sequence of source Parquet file paths.
            release_id: Current silver release ID.
            batch_id: Current silver batch ID.
            con: Optional DuckDB connection. If None, an in-memory connection is created.
            base_case_ids_table: DuckDB table name containing valid base case_ids for orphan checks.
            parent_keys_table: DuckDB table name containing Depth 1 parent keys for Depth 2 checks.
            is_staging: True if writing to staging directory (recommended), False for direct.

        Returns:
            ValidationResult with full DQ and conservation statistics.
        """
        if not source_parquet_paths:
            raise ValueError(f"No source parquet paths provided for table '{table_name}'.")

        # Finding T-M3-04 & C16: Defense-in-depth enforcement of SAFE-01 (Reject holdout test partition & wildcards)
        forbidden_holdout = f"{'test'}.{'parquet'}"
        for p in source_parquet_paths:
            p_str = str(p)
            if any(ch in p_str for ch in ("*", "?", "[", "]")):
                raise PermissionError(f"SAFE-01 Violation: Wildcard glob pattern '{p_str}' is strictly forbidden.")
            p_name = Path(p).name.lower()
            if p_name == forbidden_holdout or p_name == "test":
                raise PermissionError(
                    f"SAFE-01 Violation: Direct access to holdout test partition is strictly forbidden: {p}"
                )

        # Finding C07: Batch immutability guard
        try:
            from credit_risk.silver.lifecycle import (
                BatchNotFoundError,
                BatchStatus,
                ImmutableBatchError,
                SilverLifecycleManager,
            )
            mgr = SilverLifecycleManager(resolver=self.resolver)
            try:
                batch_manifest = mgr.load_batch_manifest(release_id, batch_id)
                if batch_manifest.status == BatchStatus.COMMITTED:
                    raise ImmutableBatchError(
                        f"ImmutableBatchError: Batch '{batch_id}' in release '{release_id}' is COMMITTED and immutable. Overwrites or staging recreation forbidden."
                    )
            except BatchNotFoundError:
                pass
            batch_dir = self.resolver.get_batch_dir(release_id, batch_id)
            if (batch_dir / "_SUCCESS_WAVE").exists():
                raise ImmutableBatchError(
                    f"ImmutableBatchError: Batch '{batch_id}' contains _SUCCESS_WAVE marker and is immutable."
                )
        except ImmutableBatchError:
            raise

        contract = get_table_contract(table_name)
        accepted_dir = self.resolver.get_table_dir(
            release_id=release_id,
            table_name=table_name,
            batch_id=batch_id,
            is_staging=is_staging,
        )
        quarantine_dir = self.resolver.get_quarantine_dir(
            release_id=release_id,
            table_name=table_name,
            batch_id=batch_id,
            is_staging=is_staging,
        )
        anomaly_ledger_file = self.resolver.get_anomaly_ledger_path(
            release_id=release_id,
            table_name=table_name,
            batch_id=batch_id,
            is_staging=is_staging,
        )

        if not is_staging:
            if any(accepted_dir.glob("*.parquet")):
                raise RuntimeError(
                    f"ImmutableBatchError: Direct write to committed table directory for '{table_name}' in batch '{batch_id}' is forbidden."
                )

        # Ensure target directories exist
        accepted_dir.mkdir(parents=True, exist_ok=True)
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        anomaly_ledger_file.parent.mkdir(parents=True, exist_ok=True)

        close_con = False
        if con is None:
            con = duckdb.connect()
            close_con = True

        try:
            # Pre-flight S_GATE_02 schema consistency check across all individual source shards
            for p in source_parquet_paths:
                # Finding C14 / R2-01: Pre-flight physical Arrow key width check before DuckDB widening
                arrow_schema = pq.read_schema(str(p))
                for k in contract.candidate_keys[0]:
                    if k in arrow_schema.names:
                        f_type = arrow_schema.field(k).type
                        if f_type in (pa.int32(), pa.uint32(), pa.int16(), pa.int8(), pa.uint64()):
                            raise ContractGateViolationError(
                                f"Table '{table_name}' key '{k}' has narrow or invalid integer type '{f_type}'."
                            )
                p_esc = str(Path(p).resolve()).replace("\\", "/")
                try:
                    shard_rel = con.execute(f"SELECT * FROM read_parquet('{p_esc}') LIMIT 0")
                    shard_schema_res = validate_contract_schema(table_name, shard_rel, split="train")
                    if not shard_schema_res.is_valid:
                        raise ContractGateViolationError(
                            f"Pre-flight schema violation for shard '{Path(p).name}' of table '{table_name}': {'; '.join(shard_schema_res.errors)}"
                        )
                except Exception as exc:
                    if isinstance(exc, ContractGateViolationError):
                        raise
                    raise ContractGateViolationError(f"Cannot read schema for shard '{Path(p).name}': {exc}")

            # 1. Format file paths and disambiguate shard identifiers for physical identity (C03)
            escaped_paths = [str(Path(p).resolve()).replace("\\", "/") for p in source_parquet_paths]
            basenames = [Path(p).name for p in source_parquet_paths]
            shard_map: dict[str, str] = {}
            if len(basenames) == len(set(basenames)):
                for p, norm in zip(source_parquet_paths, escaped_paths):
                    shard_map[norm] = Path(p).name
            else:
                try:
                    common = os.path.commonpath([str(Path(p).resolve()) for p in source_parquet_paths])
                except Exception:
                    common = ""
                for p, norm in zip(source_parquet_paths, escaped_paths):
                    if common and norm != str(Path(common).resolve()).replace("\\", "/"):
                        rel = os.path.relpath(norm, common).replace("\\", "_").replace("/", "_")
                        shard_map[norm] = rel if rel.endswith(".parquet") else f"{rel}.parquet"
                    else:
                        shard_map[norm] = f"{Path(p).parent.name}_{Path(p).name}"

            path_list_sql = "[" + ", ".join(f"'{p}'" for p in escaped_paths) + "]"
            shard_map_rows = ", ".join(f"('{k}', '{v}')" for k, v in shard_map.items())

            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE _shard_mapping(full_path VARCHAR, shard_name VARCHAR);
                INSERT INTO _shard_mapping VALUES {shard_map_rows};
            """)

            # 2. Ingest source with physical identity columns
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE _raw_source AS
                SELECT 
                    s.*,
                    COALESCE(m.shard_name, regexp_extract(s.filename, '([^/\\\\]+\\.parquet)$', 1)) AS _silver_source_shard,
                    s.file_row_number AS _silver_file_row_number
                FROM read_parquet({path_list_sql}, filename=true, file_row_number=true) s
                LEFT JOIN _shard_mapping m ON replace(s.filename, '\\\\', '/') = m.full_path
            """)

            source_count_res = con.execute("SELECT COUNT(*) FROM _raw_source").fetchone()
            total_source_rows = source_count_res[0] if source_count_res else 0

            # Finding C01: Standalone schema validation against table contract
            schema_res = validate_contract_schema(table_name, con.table('_raw_source'), split="train")
            if not schema_res.is_valid:
                raise ContractGateViolationError(
                    f"Contract gate violations for table '{table_name}': {'; '.join(schema_res.errors)}"
                )

            gate_02_passed = len(schema_res.type_mismatches) == 0
            gate_03_passed = (len(schema_res.missing_keys) == 0) and (len(schema_res.missing_columns) == 0)

            # S_GATE_04: Forbidden target on non-base AND valid target on train_base
            forbidden_ok = len(schema_res.forbidden_columns) == 0
            target_value_ok = True
            bad_target_count = 0
            if contract.table_name == "base":
                raw_col_names = {row[1] for row in con.execute("PRAGMA table_info('_raw_source')").fetchall()}
                if "target" not in raw_col_names:
                    target_value_ok = False
                    bad_target_count = -1
                    raise ContractGateViolationError("Base table missing required 'target' column in train split.")
                else:
                    bad_target = con.execute("""
                        SELECT COUNT(*) FROM _raw_source 
                        WHERE target IS NULL OR target NOT IN (0, 1)
                    """).fetchone()[0]
                    bad_target_count = bad_target
                    if bad_target > 0:
                        target_value_ok = False
                        raise ContractGateViolationError(
                            f"Base table contains {bad_target} invalid target values (must be 0 or 1, non-NULL)."
                        )
            gate_04_passed = forbidden_ok and target_value_ok

            # Finding C02: Hard gates on Depth 0 tables (base, static_0, static_cb_0)
            null_pk_count = 0
            dup_pk = 0
            bad_temporal_count = 0
            if contract.depth == 0:
                gate_05_applicable = True
                pk_col = contract.primary_key[0]
                null_pk_count = con.execute(f"""
                    SELECT COUNT(*) FROM _raw_source WHERE "{pk_col}" IS NULL
                """).fetchone()[0]
                if null_pk_count > 0:
                    raise ContractGateViolationError(
                        f"Depth 0 table '{table_name}' contains {null_pk_count} NULL '{pk_col}' primary key values."
                    )

                # dup_pk computed for all three Depth 0 tables (base, static_0, static_cb_0)
                dup_pk = con.execute(f"""
                    SELECT COUNT(*) - COUNT(DISTINCT "{pk_col}") FROM _raw_source
                """).fetchone()[0]
                if dup_pk > 0:
                    raise ContractGateViolationError(
                        f"Depth 0 table '{table_name}' contains {dup_pk} duplicate primary key '{pk_col}' values."
                    )

                if contract.table_name == "base":
                    bad_date_count = con.execute("""
                        SELECT COUNT(*) FROM _raw_source 
                        WHERE date_decision IS NULL 
                           OR try_strptime(CAST(date_decision AS VARCHAR), '%Y-%m-%d') IS NULL
                    """).fetchone()[0]
                    if bad_date_count > 0:
                        raise ContractGateViolationError(
                            f"Base table contains {bad_date_count} NULL or unparseable date_decision values."
                        )

                    bad_month_week = con.execute("""
                        SELECT COUNT(*) FROM _raw_source 
                        WHERE MONTH IS NULL OR WEEK_NUM IS NULL
                    """).fetchone()[0]
                    if bad_month_week > 0:
                        raise ContractGateViolationError(
                            f"Base table contains {bad_month_week} NULL MONTH or WEEK_NUM values."
                        )
                    bad_temporal_count = bad_date_count + bad_month_week

                gate_05_passed = (null_pk_count == 0) and (dup_pk == 0) and (bad_temporal_count == 0)
            else:
                gate_05_applicable = False
                gate_05_passed = True

            gate_evidence = {
                "S_GATE_02": {"type_mismatches": schema_res.type_mismatches, "passed": gate_02_passed},
                "S_GATE_03": {"missing_keys": schema_res.missing_keys, "missing_columns": schema_res.missing_columns, "passed": gate_03_passed},
                "S_GATE_04": {
                    "forbidden_columns": schema_res.forbidden_columns,
                    "forbidden_ok": forbidden_ok,
                    "is_base": contract.table_name == "base",
                    "target_value_ok": target_value_ok,
                    "bad_target_count": bad_target_count,
                    "passed": gate_04_passed,
                },
                "S_GATE_05": {
                    "applicable": gate_05_applicable,
                    "null_pk_count": null_pk_count,
                    "dup_pk": dup_pk,
                    "bad_temporal_count": bad_temporal_count,
                    "passed": gate_05_passed,
                },
            }

            # 3. Detect duplicate candidate keys and classify exact dup vs key collision
            # Finding R-M3-01 & R-M3-02: Compact candidate filtering and row-level sibling classification
            cand_key_cols = list(contract.candidate_keys[0])
            cand_key_cols_sql = ", ".join(f'"{c}"' for c in cand_key_cols)
            cand_key_not_null = " AND ".join(f'"{c}" IS NOT NULL' for c in cand_key_cols)

            # Find duplicate candidate keys
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE _dup_keys AS
                SELECT {cand_key_cols_sql}, COUNT(*) AS _grp_count
                FROM _raw_source
                WHERE {cand_key_not_null}
                GROUP BY {cand_key_cols_sql}
                HAVING COUNT(*) > 1
            """)

            has_dup_keys = con.execute("SELECT COUNT(*) FROM _dup_keys").fetchone()[0] > 0
            join_dup_on = " AND ".join(f's."{c}" = d."{c}"' for c in cand_key_cols)

            if has_dup_keys:
                # Filter _raw_source to ONLY candidate rows with duplicates (Finding R-M3-02: Avoid OOM/spill on full source)
                con.execute(f"""
                    CREATE OR REPLACE TEMP TABLE _dup_candidates AS
                    SELECT s.*
                    FROM _raw_source s
                    JOIN _dup_keys d ON {join_dup_on}
                """)

                # Finding C01, SPEC 4.5 & R2-02: Compare exact values across ALL payload columns natively
                src_cols = [row[1] for row in con.execute("PRAGMA table_info('_raw_source')").fetchall()]
                system_metadata_cols = {"_silver_source_shard", "_silver_file_row_number", "filename", "file_row_number"}
                all_payload_cols = [c for c in src_cols if c not in cand_key_cols and c not in system_metadata_cols and not c.startswith("_silver_")]
                cand_key_partition = ", ".join(f'"{c}"' for c in cand_key_cols)
                if all_payload_cols:
                    payload_partition = ", ".join(f'"{c}"' for c in all_payload_cols)
                    con.execute(f"""
                        CREATE OR REPLACE TEMP TABLE _dup_row_classification AS
                        SELECT 
                            _silver_source_shard,
                            _silver_file_row_number,
                            CASE 
                                WHEN COUNT(*) OVER (PARTITION BY {cand_key_partition}) > COUNT(*) OVER (PARTITION BY {cand_key_partition}, {payload_partition}) 
                                THEN 1 ELSE 0 
                            END AS _has_diff_sibling,
                            CASE 
                                WHEN COUNT(*) OVER (PARTITION BY {cand_key_partition}, {payload_partition}) > 1 
                                THEN 1 ELSE 0 
                            END AS _has_exact_sibling
                        FROM _dup_candidates
                    """)
                else:
                    # No payload columns exist: all duplicate candidate keys are exact duplicate rows
                    con.execute("""
                        CREATE OR REPLACE TEMP TABLE _dup_row_classification AS
                        SELECT 
                            _silver_source_shard,
                            _silver_file_row_number,
                            0 AS _has_diff_sibling,
                            1 AS _has_exact_sibling
                        FROM _dup_candidates
                    """)
            else:
                con.execute("""
                    CREATE OR REPLACE TEMP TABLE _dup_row_classification AS
                    SELECT 
                        _silver_source_shard,
                        _silver_file_row_number,
                        0::INTEGER AS _has_diff_sibling,
                        0::INTEGER AS _has_exact_sibling
                    FROM _raw_source WHERE 1 = 0
                """)

            # Finding C02 / R2-01: Reject duplicate primary keys on Depth 0 unconditionally
            if contract.depth == 0 and has_dup_keys:
                dup_count = con.execute("SELECT COUNT(*) FROM _dup_keys").fetchone()[0]
                raise ContractGateViolationError(
                    f"Depth 0 table '{table_name}' contains {dup_count} duplicate primary key values (Depth 0 strictly enforces 1:1 uniqueness)."
                )

            # 4. Compute helper indicators (_is_exact_dup, _is_key_collision, _is_orphan_base_case, _is_orphan_parent_group)
            orphan_base_expr = "0 AS _is_orphan_base_case"
            if base_case_ids_table and not contract.is_root_anchor:
                orphan_base_expr = (
                    f"CASE WHEN (s.\"{contract.primary_key[0]}\" IS NOT NULL "
                    f"AND b.\"{contract.primary_key[0]}\" IS NULL) THEN 1 ELSE 0 END AS _is_orphan_base_case"
                )

            orphan_parent_expr = "0 AS _is_orphan_parent_group"
            if parent_keys_table and contract.depth == 2:
                # Finding C12: Parent warning requires base membership (if orphan base case, root quarantine applies)
                base_check = f"AND b.\"{contract.primary_key[0]}\" IS NOT NULL " if base_case_ids_table else ""
                orphan_parent_expr = (
                    f"CASE WHEN (s.case_id IS NOT NULL AND s.num_group1 IS NOT NULL {base_check}"
                    f"AND p.case_id IS NULL) THEN 1 ELSE 0 END AS _is_orphan_parent_group"
                )

            base_join_sql = ""
            if base_case_ids_table and not contract.is_root_anchor:
                base_join_sql = f'LEFT JOIN {base_case_ids_table} b ON s."{contract.primary_key[0]}" = b."{contract.primary_key[0]}"'

            parent_join_sql = ""
            if parent_keys_table and contract.depth == 2:
                parent_join_sql = f"LEFT JOIN {parent_keys_table} p ON s.case_id = p.case_id AND s.num_group1 = p.num_group1"

            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE _annotated_source AS
                SELECT 
                    s.*,
                    COALESCE(drc._has_exact_sibling, 0) AS _is_exact_dup,
                    COALESCE(drc._has_diff_sibling, 0) AS _is_key_collision,
                    {orphan_base_expr},
                    {orphan_parent_expr}
                FROM _raw_source s
                LEFT JOIN _dup_row_classification drc 
                  ON s._silver_source_shard = drc._silver_source_shard 
                 AND s._silver_file_row_number = drc._silver_file_row_number
                {base_join_sql}
                {parent_join_sql}
            """)

            # 5. Build multi-flag DQ expressions and assemble final annotated dataset
            src_cols = {row[1] for row in con.execute("PRAGMA table_info('_raw_source')").fetchall()}
            flag_cases, anom_col_cases, anom_type_cases = build_row_dq_expressions(
                contract=contract,
                base_case_ids_table=base_case_ids_table,
                parent_keys_table=parent_keys_table,
                existing_cols=src_cols,
            )

            # Finding T-M3-03 & C15: Deduplicate and sort flags alphabetically
            flags_array_sql = f"list_sort(list_distinct(list_filter([ {', '.join(flag_cases)} ], x -> x IS NOT NULL)))"
            # Finding C11: Keep 1:1 index alignment between anomaly columns and specific anomaly types
            anom_cols_array_sql = f"list_filter([ {', '.join(anom_col_cases)} ], x -> x IS NOT NULL)"
            anom_types_array_sql = f"list_filter([ {', '.join(anom_type_cases)} ], x -> x IS NOT NULL)"

            # Detect which double columns exist in table
            double_cols = [col for col, dtype in contract.schema.items() if dtype.upper() == "DOUBLE" and col in src_cols]
            if double_cols:
                nonfinite_sums = [
                    f"CASE WHEN (COALESCE(isnan(\"{col}\"), FALSE) OR COALESCE(isinf(\"{col}\"), FALSE)) THEN 1 ELSE 0 END"
                    for col in double_cols
                ]
                nonfinite_count_sql = " + ".join(nonfinite_sums)
            else:
                nonfinite_count_sql = "0"

            # Finding C01: Projection of all valid source columns (preserving business columns like target_amount) plus metadata
            internal_system_cols = {"_silver_source_shard", "_silver_file_row_number", "filename", "file_row_number", "_is_exact_dup", "_is_key_collision", "_is_orphan_base_case", "_is_orphan_parent_group"}
            raw_source_cols = [row[1] for row in con.execute("PRAGMA table_info('_raw_source')").fetchall() if row[1] not in internal_system_cols]
            schema_cols_sql = ", ".join(f'"{col}"' for col in raw_source_cols)

            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE _silver_evaluated AS
                WITH flagged AS (
                    SELECT 
                        {schema_cols_sql},
                        _silver_source_shard,
                        _silver_file_row_number,
                        {flags_array_sql} AS _silver_dq_flags,
                        {anom_cols_array_sql} AS _anomaly_columns,
                        {anom_types_array_sql} AS _anomaly_types,
                        ({nonfinite_count_sql}) AS _silver_nonfinite_count
                    FROM _annotated_source
                )
                SELECT 
                    {schema_cols_sql},
                    _silver_source_shard,
                    _silver_file_row_number,
                    CASE 
                        WHEN list_has_any(_silver_dq_flags, [
                            '{DQFlag.QUARANTINE_NULL_MANDATORY_KEY}',
                            '{DQFlag.QUARANTINE_ORPHAN_BASE_CASE}'
                        ]) THEN '{DQStatus.QUARANTINED.value}'
                        WHEN len(list_filter(_silver_dq_flags, x -> x LIKE 'WARN_%')) > 0 THEN '{DQStatus.WARNING.value}'
                        ELSE '{DQStatus.VALID.value}'
                    END AS _silver_dq_status,
                    _silver_dq_flags,
                    _silver_nonfinite_count,
                    _anomaly_columns,
                    _anomaly_types
                FROM flagged
            """)

            # 6. Count and Route into Accepted vs Quarantined
            counts = con.execute("""
                SELECT 
                    COUNT(CASE WHEN _silver_dq_status IN ('VALID', 'WARNING') THEN 1 END) AS accepted_count,
                    COUNT(CASE WHEN _silver_dq_status = 'QUARANTINED' THEN 1 END) AS quarantined_count,
                    COUNT(CASE WHEN _silver_dq_status = 'WARNING' THEN 1 END) AS warning_count,
                    COUNT(CASE WHEN _silver_dq_status = 'VALID' THEN 1 END) AS valid_count
                FROM _silver_evaluated
            """).fetchone()

            accepted_count = counts[0] if counts else 0
            quarantined_count = counts[1] if counts else 0
            warning_count = counts[2] if counts else 0
            valid_count = counts[3] if counts else 0

            # 7. Check Conservation & Disjoint Invariants
            if (accepted_count + quarantined_count) != total_source_rows:
                raise RoutingInvariantViolationError(
                    f"Record conservation failed for table '{table_name}': "
                    f"source={total_source_rows} != accepted={accepted_count} + quarantined={quarantined_count}"
                )

            # Verify Disjoint Set: accepted ∩ quarantined == ∅
            overlap_check = con.execute("""
                SELECT COUNT(*) FROM (
                    SELECT _silver_source_shard, _silver_file_row_number 
                    FROM _silver_evaluated WHERE _silver_dq_status IN ('VALID', 'WARNING')
                    INTERSECT
                    SELECT _silver_source_shard, _silver_file_row_number 
                    FROM _silver_evaluated WHERE _silver_dq_status = 'QUARANTINED'
                )
            """).fetchone()[0]

            if overlap_check != 0:
                raise RoutingInvariantViolationError(
                    f"Disjoint set invariant failed for table '{table_name}': {overlap_check} overlapping rows!"
                )

            # 8. Export Accepted and Quarantined Parquet files per shard
            shards = [r[0] for r in con.execute("SELECT DISTINCT _silver_source_shard FROM _silver_evaluated").fetchall()]
            all_silver_cols_sql = f"{schema_cols_sql}, _silver_source_shard, _silver_file_row_number, _silver_dq_status, _silver_dq_flags, _silver_nonfinite_count"

            for shard in shards:
                shard_out_name = shard if shard.endswith(".parquet") else f"{shard}.parquet"
                
                # Export accepted partition
                accepted_shard_path = (accepted_dir / shard_out_name).as_posix()
                con.execute(f"""
                    COPY (
                        SELECT {all_silver_cols_sql}
                        FROM _silver_evaluated
                        WHERE _silver_source_shard = '{shard}'
                          AND _silver_dq_status IN ('VALID', 'WARNING')
                    ) TO '{accepted_shard_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """)

                # Export quarantined partition
                quarantine_shard_path = (quarantine_dir / shard_out_name).as_posix()
                con.execute(f"""
                    COPY (
                        SELECT {all_silver_cols_sql}
                        FROM _silver_evaluated
                        WHERE _silver_source_shard = '{shard}'
                          AND _silver_dq_status = 'QUARANTINED'
                    ) TO '{quarantine_shard_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """)

            # 9. Export Anomaly Ledger for all rows with anomalies (_silver_dq_status != 'VALID')
            # Finding R-M3-05 & C11: Include table_name, num_group1, num_group2
            ledger_path = anomaly_ledger_file.as_posix()
            group1_expr = '"num_group1"' if "num_group1" in src_cols else "CAST(NULL AS BIGINT) AS num_group1"
            group2_expr = '"num_group2"' if "num_group2" in src_cols else "CAST(NULL AS BIGINT) AS num_group2"

            con.execute(f"""
                COPY (
                    SELECT 
                        '{release_id}' AS silver_release_id,
                        '{batch_id}' AS silver_batch_id,
                        '{table_name}' AS table_name,
                        _silver_source_shard,
                        _silver_file_row_number,
                        "{contract.primary_key[0]}" AS case_id,
                        {group1_expr},
                        {group2_expr},
                        _silver_dq_status,
                        _silver_dq_flags,
                        _anomaly_columns AS anomaly_columns,
                        _anomaly_types AS anomaly_types
                    FROM _silver_evaluated
                    WHERE _silver_dq_status != 'VALID'
                ) TO '{ledger_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """)

            ledger_row_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{ledger_path}')").fetchone()[0]

            # 10. Collect and write Column Anomaly Summary
            # Finding R-M3-05 & C11: Include silver_release_id, silver_batch_id, and per-shard grain
            col_summaries = collect_column_anomaly_summary(
                con=con,
                table_name=table_name,
                source_table_or_view="_raw_source",
                contract=contract,
            )

            col_summary_file = self.resolver.get_column_anomaly_summary_path(
                release_id=release_id,
                batch_id=batch_id,
                is_staging=is_staging,
            )
            col_summary_file.parent.mkdir(parents=True, exist_ok=True)

            summary_rows = [
                {
                    "silver_release_id": release_id,
                    "silver_batch_id": batch_id,
                    "table_name": s.table_name,
                    "_silver_source_shard": s._silver_source_shard,
                    "column_name": s.column_name,
                    "physical_dtype": s.dtype,
                    "dtype": s.dtype,
                    "total_rows": s.total_rows,
                    "sql_null_count": s.null_count,
                    "null_count": s.null_count,
                    "ieee_nan_count": s.nan_count,
                    "nan_count": s.nan_count,
                    "pos_inf_count": s.pos_inf_count,
                    "neg_inf_count": s.neg_inf_count,
                    "unparseable_date_count": s.unparseable_date_count,
                }
                for s in col_summaries
            ]
            # Finding T-M3-02: Fix Windows NTFS file locking by staging via temp tables before write
            if summary_rows:
                arrow_table = pa.Table.from_pylist(summary_rows)
                con.register("_arrow_summary", arrow_table)
                con.execute("CREATE OR REPLACE TEMP TABLE _cur_summary AS SELECT * FROM _arrow_summary")
                con.unregister("_arrow_summary")

                if col_summary_file.exists():
                    con.execute(f"""
                        CREATE OR REPLACE TEMP TABLE _existing_summary AS
                        SELECT * FROM read_parquet('{col_summary_file.as_posix()}')
                        WHERE table_name != '{table_name}'
                    """)
                    con.execute("""
                        CREATE OR REPLACE TEMP TABLE _combined_summary AS
                        SELECT * FROM _existing_summary
                        UNION ALL
                        SELECT * FROM _cur_summary
                    """)
                    con.execute(f"""
                        COPY _combined_summary TO '{col_summary_file.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
                    """)
                else:
                    con.execute(f"""
                        COPY _cur_summary TO '{col_summary_file.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
                    """)

            # 11. Run S_GATE_07 Bit-Exact Round-Trip Verification
            # Finding R-M3-06: Read directly from written Parquet files on disk to verify physical persistence
            disk_files: list[str] = []
            for shard in shards:
                shard_out_name = shard if shard.endswith(".parquet") else f"{shard}.parquet"
                acc_p = accepted_dir / shard_out_name
                if acc_p.exists():
                    disk_files.append(str(acc_p.resolve()).replace("\\", "/"))
                quar_p = quarantine_dir / shard_out_name
                if quar_p.exists():
                    disk_files.append(str(quar_p.resolve()).replace("\\", "/"))

            if disk_files:
                disk_paths_sql = "[" + ", ".join(f"'{p}'" for p in disk_files) + "]"
                con.execute(f"""
                    CREATE OR REPLACE TEMP VIEW _disk_roundtrip AS
                    SELECT * FROM read_parquet({disk_paths_sql})
                """)
                roundtrip_view = "_disk_roundtrip"
            else:
                roundtrip_view = "_silver_evaluated"

            gate_07_passed, gate_07_mismatches = verify_gate_07_roundtrip(
                con=con,
                source_table_or_view="_raw_source",
                silver_table_or_view=roundtrip_view,
                contract=contract,
            )

            if not gate_07_passed:
                raise BitExactVerificationError(
                    f"S_GATE_07 bit-exact verification failed for table '{table_name}': "
                    f"{gate_07_mismatches} mismatched rows detected!"
                )

            # 12. Write Key Index if applicable for inter-wave foreign key checks
            key_index_dir = self.resolver.get_diagnostics_dir(release_id, batch_id, is_staging=is_staging) / "key_index"
            key_index_dir.mkdir(parents=True, exist_ok=True)

            if contract.is_root_anchor:
                # Base table: write case_id index as base_keys.parquet and base_case_ids.parquet (Finding R-M3-03)
                base_keys_path = (key_index_dir / "base_keys.parquet").as_posix()
                base_case_ids_path = (key_index_dir / "base_case_ids.parquet").as_posix()
                base_keys_query = f"""
                    COPY (
                        SELECT DISTINCT "{contract.primary_key[0]}"
                        FROM _silver_evaluated
                        WHERE _silver_dq_status IN ('VALID', 'WARNING')
                          AND "{contract.primary_key[0]}" IS NOT NULL
                    ) TO '{{target_path}}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
                con.execute(base_keys_query.format(target_path=base_keys_path))
                con.execute(base_keys_query.format(target_path=base_case_ids_path))
            elif contract.depth == 1:
                # Depth 1 table: write (case_id, num_group1) index
                d1_key_index_path = (key_index_dir / f"{table_name}_keys.parquet").as_posix()
                con.execute(f"""
                    COPY (
                        SELECT DISTINCT case_id, num_group1
                        FROM _silver_evaluated
                        WHERE _silver_dq_status IN ('VALID', 'WARNING')
                          AND case_id IS NOT NULL AND num_group1 IS NOT NULL
                    ) TO '{d1_key_index_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """)

            # 13. Reclaim DuckDB buffer manager memory by dropping temporary tables
            import gc
            con.execute("""
                DROP TABLE IF EXISTS _raw_source;
                DROP TABLE IF EXISTS _silver_annotated;
                DROP TABLE IF EXISTS _silver_evaluated;
                DROP TABLE IF EXISTS _cur_accepted;
                DROP TABLE IF EXISTS _cur_quarantined;
                DROP TABLE IF EXISTS _cur_ledger;
                DROP TABLE IF EXISTS _dup_candidates;
                DROP TABLE IF EXISTS _dup_row_classification;
                DROP TABLE IF EXISTS _dup_keys;
                DROP VIEW IF EXISTS _disk_roundtrip;
            """)
            gc.collect()

            return ValidationResult(
                table_name=table_name,
                total_source_rows=total_source_rows,
                accepted_rows=accepted_count,
                quarantined_rows=quarantined_count,
                gate_02_passed=gate_02_passed,
                gate_03_passed=gate_03_passed,
                gate_04_passed=gate_04_passed,
                gate_05_passed=gate_05_passed,
                gate_05_applicable=gate_05_applicable,
                gate_07_passed=gate_07_passed,
                gate_07_mismatches=gate_07_mismatches,
                gate_evidence=gate_evidence,
                column_summaries=tuple(col_summaries),
                anomaly_ledger_row_count=ledger_row_count,
                warnings_count=warning_count,
                clean_rows=valid_count,
            )

        finally:
            if close_con:
                con.close()
