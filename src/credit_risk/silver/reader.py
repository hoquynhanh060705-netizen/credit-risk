"""Silver Read API and Safe Normalized Views (Milestone 4).

Provides high-performance, non-destructive access to Silver datasets:
- Standardized read modes: accepted_records, quarantined_records, all_records.
- Safe Normalized Views: automatically transforms IEEE-754 NaN/±Inf to SQL NULL
  on-the-fly without modifying underlying physical Parquet bytes.
- Row-level filtering via exclude_dq_flags.
- Semi-join filtering via allowed_internal_splits.
- DuckDB view registration helper: register_silver_views.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import Any, Sequence

import duckdb

from credit_risk.silver.contracts import (
    SYSTEM_METADATA_COLUMNS,
    DQFlag,
    ReadMode,
    TableContract,
    ValueMode,
    get_table_contract,
)
from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    IncompleteSilverReleaseError,
    ReleaseNotFoundError,
    SilverLifecycleManager,
)
from credit_risk.silver.storage import (
    ReleaseManifestNotFoundError,
    SilverStorageResolver,
    TableNotCommittedError,
)

logger = logging.getLogger(__name__)


def read_silver_table(
    table_name: str,
    read_mode: str | ReadMode = ReadMode.ACCEPTED_RECORDS,
    release_id: str | None = None,
    batch_id: str | None = None,
    value_mode: str | ValueMode = ValueMode.SAFE_NULL,
    exclude_dq_flags: Sequence[str] | None = None,
    allowed_internal_splits: Sequence[str] | None = None,
    is_staging: bool = False,
    require_full_release: bool = True,
    resolver: SilverStorageResolver | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> duckdb.DuckDBPyRelation:
    """Reads a Silver table as a DuckDB relation with standardized routing and safe projection.

    Args:
        table_name: Logical name of the table (one of ALL_17_TABLES).
        read_mode: 'accepted_records' (default), 'quarantined_records', or 'all_records'.
        release_id: Target Silver release ID. If None, active release pointer is resolved.
        batch_id: Explicit batch ID. If None, resolved via release manifest table_to_batch_map.
        value_mode: 'safe_null' (default, projects NaN/Inf as NULL) or 'raw_exact' (verbatim).
        exclude_dq_flags: Optional sequence of DQFlag codes to filter out (e.g. ['WARN_EXACT_DUPLICATE_ROW']).
        allowed_internal_splits: Optional internal splits to retain (e.g. ['TRAIN'], ['VALIDATION']).
        is_staging: True if reading from staging directory before commit, False for committed.
        resolver: Optional SilverStorageResolver instance.
        con: Optional DuckDB connection. If None, default in-memory connection is used.

    Returns:
        duckdb.DuckDBPyRelation representing the queried dataset.
    """
    if table_name not in ALL_17_TABLES:
        raise ValueError(
            f"Unknown table '{table_name}'. Expected one of {ALL_17_TABLES}."
        )

    # 1. Normalize read_mode
    if isinstance(read_mode, ReadMode):
        norm_read_mode = read_mode.value
    elif isinstance(read_mode, str):
        norm_read_mode = read_mode.lower()
    else:
        raise ValueError(f"Invalid read_mode type: {type(read_mode)}")

    valid_read_modes = {m.value for m in ReadMode}
    if norm_read_mode not in valid_read_modes:
        raise ValueError(
            f"Unknown read_mode '{read_mode}'. Expected one of {sorted(valid_read_modes)}."
        )

    # 2. Normalize value_mode
    if isinstance(value_mode, ValueMode):
        norm_value_mode = value_mode.value
    elif isinstance(value_mode, str):
        norm_value_mode = value_mode.lower()
    else:
        raise ValueError(f"Invalid value_mode type: {type(value_mode)}")

    valid_value_modes = {v.value for v in ValueMode}
    if norm_value_mode not in valid_value_modes:
        raise ValueError(
            f"Unknown value_mode '{value_mode}'. Expected one of {sorted(valid_value_modes)}."
        )

    # 3. Setup resolver and lifecycle manager
    res = resolver or SilverStorageResolver()
    lcm = SilverLifecycleManager(res)

    effective_release_id = release_id or lcm.get_active_release_id() or res.default_release_id
    if not effective_release_id:
        raise ReleaseNotFoundError(
            "No release_id provided, no active release found, and no default release configured."
        )

    if not is_staging:
        if require_full_release:
            lcm.assert_release_complete(effective_release_id)
            rel_paths = res.get_release_paths(effective_release_id)
            if not rel_paths.full_marker_file.exists():
                raise IncompleteSilverReleaseError(
                    f"Release '{effective_release_id}' is missing required full-release marker "
                    f"'{rel_paths.full_marker_file.name}'."
                )
        manifest_batch_id = lcm.get_table_batch_id(effective_release_id, table_name)
        if batch_id is not None and batch_id != manifest_batch_id:
            raise TableNotCommittedError(
                f"Explicit batch_id '{batch_id}' does not match committed batch '{manifest_batch_id}' "
                f"for table '{table_name}' in release '{effective_release_id}'."
            )
        effective_batch_id = manifest_batch_id
    else:
        effective_batch_id = batch_id

    # 4. Resolve physical Parquet files according to read_mode
    paths_to_read: list[Path] = []
    forbidden_holdout = f"{'test'}.{'parquet'}"

    if norm_read_mode in (ReadMode.ACCEPTED_RECORDS.value, ReadMode.ALL_RECORDS.value):
        table_dir = res.get_table_dir(
            release_id=effective_release_id,
            table_name=table_name,
            batch_id=effective_batch_id,
            is_staging=is_staging,
        )
        if table_dir.exists():
            for p in sorted(table_dir.glob("*.parquet")):
                if forbidden_holdout in p.name.lower():
                    raise PermissionError(f"SAFE-01 Violation: Direct access to holdout test partition: {p}")
                paths_to_read.append(p)

    if norm_read_mode in (ReadMode.QUARANTINED_RECORDS.value, ReadMode.ALL_RECORDS.value):
        quar_dir = res.get_quarantine_dir(
            release_id=effective_release_id,
            table_name=table_name,
            batch_id=effective_batch_id,
            is_staging=is_staging,
        )
        if quar_dir.exists():
            for p in sorted(quar_dir.glob("*.parquet")):
                if forbidden_holdout in p.name.lower():
                    raise PermissionError(f"SAFE-01 Violation: Direct access to holdout test partition: {p}")
                paths_to_read.append(p)

    contract = get_table_contract(table_name)
    active_con = con or duckdb.connect()

    # 5. Reconcile physical payload presence and row count against committed batch manifest
    expected_rows: int | None = None
    if not is_staging and effective_batch_id is not None:
        batch_manifest = lcm.load_batch_manifest(effective_release_id, effective_batch_id)
        rc = batch_manifest.row_counts.get(table_name)
        if isinstance(rc, dict):
            if norm_read_mode == ReadMode.ACCEPTED_RECORDS.value and "accepted" in rc:
                expected_rows = int(rc["accepted"])
            elif norm_read_mode == ReadMode.QUARANTINED_RECORDS.value and "quarantined" in rc:
                expected_rows = int(rc["quarantined"])
            elif (
                norm_read_mode == ReadMode.ALL_RECORDS.value
                and "accepted" in rc
                and "quarantined" in rc
            ):
                expected_rows = int(rc["accepted"]) + int(rc["quarantined"])

    if not paths_to_read:
        if expected_rows is not None and expected_rows > 0:
            raise FileNotFoundError(
                f"Missing committed payload for '{table_name}' in release '{effective_release_id}', "
                f"batch '{effective_batch_id}' (manifest expects {expected_rows} rows for mode '{norm_read_mode}')."
            )
        if expected_rows is None and not getattr(contract, "allows_no_record", False):
            raise FileNotFoundError(
                f"Missing committed payload for '{table_name}' in release '{effective_release_id}', batch '{effective_batch_id}'."
            )
        # Build empty dummy table conforming to contract schema + system metadata
        schema_cols_def: list[str] = []
        for col_name, dtype in contract.schema.items():
            schema_cols_def.append(f"CAST(NULL AS {dtype}) AS \"{col_name}\"")
        for col_name, dtype in SYSTEM_METADATA_COLUMNS.items():
            schema_cols_def.append(f"CAST(NULL AS {dtype}) AS \"{col_name}\"")
        empty_sql = f"SELECT {', '.join(schema_cols_def)} WHERE 1 = 0"
        return active_con.sql(empty_sql)

    if expected_rows is not None:
        import pyarrow.parquet as pq

        disk_rows = sum(pq.read_metadata(p).num_rows for p in paths_to_read)
        if disk_rows != expected_rows:
            raise IncompleteSilverReleaseError(
                f"Physical row count mismatch for '{table_name}' in release '{effective_release_id}', "
                f"batch '{effective_batch_id}' (mode '{norm_read_mode}'): disk={disk_rows} != manifest={expected_rows}."
            )

    # 6. Read Parquet files via DuckDB
    escaped_paths = [str(p.resolve()).replace("\\", "/") for p in paths_to_read]
    paths_list_sql = "[" + ", ".join(f"'{p}'" for p in escaped_paths) + "]"

    # Discover columns present in the underlying parquet files
    sample_info = active_con.execute(f"DESCRIBE SELECT * FROM read_parquet('{escaped_paths[0]}')").fetchall()
    actual_cols = {row[0] for row in sample_info}

    # 7. Build projection list (Safe Normalized View vs Raw Exact)
    projection_exprs: list[str] = []
    for col_name, dtype in contract.schema.items():
        if col_name in actual_cols:
            if norm_value_mode == ValueMode.SAFE_NULL.value and dtype.upper() == "DOUBLE":
                # Safe projection: convert NaN and ±Inf to SQL NULL
                projection_exprs.append(
                    f"CASE WHEN (COALESCE(isnan(\"{col_name}\"), FALSE) OR COALESCE(isinf(\"{col_name}\"), FALSE)) "
                    f"THEN NULL ELSE \"{col_name}\" END AS \"{col_name}\""
                )
            else:
                projection_exprs.append(f'"{col_name}"')

    # Append available system metadata columns
    for meta_col in SYSTEM_METADATA_COLUMNS.keys():
        if meta_col in actual_cols:
            projection_exprs.append(f'"{meta_col}"')

    # Finding C01 & R02: Append any additional valid business columns (e.g. target_amount), obeying safe_null
    col_types = {row[0]: row[1].upper() for row in sample_info}
    known_cols = set(contract.schema.keys()) | set(SYSTEM_METADATA_COLUMNS.keys())
    for col_name in actual_cols:
        if col_name not in known_cols:
            col_type = col_types.get(col_name, "")
            if norm_value_mode == ValueMode.SAFE_NULL.value and ("DOUBLE" in col_type or "FLOAT" in col_type):
                projection_exprs.append(
                    f"CASE WHEN (COALESCE(isnan(\"{col_name}\"), FALSE) OR COALESCE(isinf(\"{col_name}\"), FALSE)) "
                    f"THEN NULL ELSE \"{col_name}\" END AS \"{col_name}\""
                )
            else:
                projection_exprs.append(f'"{col_name}"')

    base_select_sql = f"SELECT {', '.join(projection_exprs)} FROM read_parquet({paths_list_sql})"

    # 8. Apply DQ Flag exclusions if specified (Finding T-M4-02 & R-M4-04: Normalize and validate flag codes)
    where_clauses: list[str] = []
    if exclude_dq_flags:
        flags_strs = [f.value if hasattr(f, "value") else str(f) for f in exclude_dq_flags]
        for f in flags_strs:
            if not f.isidentifier():
                raise ValueError(
                    f"Invalid DQ flag code '{f}': Flag names must be valid alphanumeric identifiers without special characters."
                )
            if f not in DQFlag.ALL_FLAGS:
                logger.warning(f"Unrecognized flag '{f}' in exclude_dq_flags. Standard flags: {DQFlag.ALL_FLAGS}")
        if flags_strs:
            flags_literal = ", ".join(f"'{f}'" for f in flags_strs)
            where_clauses.append(f"NOT list_has_any(_silver_dq_flags, [{flags_literal}])")

    # 9. Apply internal split filtering if specified (Finding T-M4-01 & R-M4-01, R-M4-03)
    if allowed_internal_splits:
        split_map_path = res.get_pinned_case_split_map_path(
            release_id=effective_release_id,
            batch_id=effective_batch_id,
            is_staging=is_staging,
        )
        if not split_map_path.exists():
            # Also check release-level diagnostics
            split_map_path = res.get_diagnostics_dir(effective_release_id) / "pinned_case_split_map.parquet"

        if not split_map_path.exists():
            raise FileNotFoundError(
                f"Data Leakage Guard: Split map required for allowed_internal_splits {allowed_internal_splits} "
                f"was not found at '{split_map_path}'. Refusing to return unfiltered data."
            )

        # Finding C13 & R-M4-03: Validate split names against strict alphanumeric pattern to prevent SQL injection
        norm_splits: list[str] = []
        for s in allowed_internal_splits:
            s_str = str(s).strip().upper()
            if not re.match(r"^[A-Z0-9_]+$", s_str):
                raise ValueError(
                    f"Invalid split name '{s}': Split names must be alphanumeric identifiers without special characters."
                )
            norm_splits.append(s_str)

        splits_literal = ", ".join(f"'{s}'" for s in norm_splits)
        split_map_sql = str(split_map_path.resolve()).replace("\\", "/")
        where_clauses.append(
            f"case_id IN ("
            f"  SELECT case_id FROM read_parquet('{split_map_sql}') "
            f"  WHERE list_has_any([internal_split, internal_subsplit], [{splits_literal}])"
            f")"
        )

    full_query = base_select_sql
    if where_clauses:
        full_query = f"{base_select_sql} WHERE {' AND '.join(where_clauses)}"

    return active_con.sql(full_query)


def register_silver_views(
    con: duckdb.DuckDBPyConnection,
    release_id: str | None = None,
    read_mode: str | ReadMode = ReadMode.ACCEPTED_RECORDS,
    value_mode: str | ValueMode = ValueMode.SAFE_NULL,
    tables: Sequence[str] | None = None,
    resolver: SilverStorageResolver | None = None,
    view_prefix: str = "silver_",
    is_staging: bool = False,
    require_full_release: bool = True,
) -> list[str]:
    """Registers DuckDB SQL views for Silver tables in the specified connection.

    Args:
        con: Active DuckDB connection in which views will be created.
        release_id: Silver release ID. If None, active release pointer is used.
        read_mode: 'accepted_records' (default), 'quarantined_records', or 'all_records'.
        value_mode: 'safe_null' (default) or 'raw_exact'.
        tables: Sequence of table names to register. Defaults to all 17 tables.
        resolver: Optional SilverStorageResolver instance.
        view_prefix: Prefix for view names (default: 'silver_').
        is_staging: True if staging, False for committed storage.

    Returns:
        List of registered view names.
    """
    target_tables = list(tables) if tables is not None else list(ALL_17_TABLES)
    registered_views: list[str] = []

    norm_val_mode = value_mode.value if isinstance(value_mode, ValueMode) else str(value_mode).lower()

    for tbl in target_tables:
        try:
            rel = read_silver_table(
                table_name=tbl,
                read_mode=read_mode,
                release_id=release_id,
                value_mode=value_mode,
                is_staging=is_staging,
                require_full_release=require_full_release,
                resolver=resolver,
                con=con,
            )
        except (TableNotCommittedError, ReleaseManifestNotFoundError, FileNotFoundError) as exc:
            logger.debug(f"Skipping view registration for uncommitted table '{tbl}': {exc}")
            continue

        # Primary view name: e.g. silver_clean_base or silver_raw_base
        mode_tag = "clean" if norm_val_mode == ValueMode.SAFE_NULL.value else "raw"
        typed_view_name = f"{view_prefix}{mode_tag}_{tbl}"
        rel.create_view(typed_view_name, replace=True)
        registered_views.append(typed_view_name)

        # Standard canonical alias: e.g. silver_base (points to safe_null by default)
        canonical_view_name = f"{view_prefix}{tbl}"
        rel.create_view(canonical_view_name, replace=True)
        registered_views.append(canonical_view_name)

    return registered_views


class SilverReader:
    """High-level object-oriented interface for querying the Silver data layer."""

    def __init__(
        self,
        resolver: SilverStorageResolver | None = None,
        release_id: str | None = None,
        con: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        self.resolver = resolver or SilverStorageResolver()
        self.release_id = release_id or self.resolver.default_release_id
        self.con = con or duckdb.connect()

    def read_table(
        self,
        table_name: str,
        read_mode: str | ReadMode = ReadMode.ACCEPTED_RECORDS,
        value_mode: str | ValueMode = ValueMode.SAFE_NULL,
        exclude_dq_flags: Sequence[str] | None = None,
        allowed_internal_splits: Sequence[str] | None = None,
        batch_id: str | None = None,
        is_staging: bool = False,
        require_full_release: bool = True,
    ) -> duckdb.DuckDBPyRelation:
        """Reads a Silver table through this reader's connection and resolver."""
        return read_silver_table(
            table_name=table_name,
            read_mode=read_mode,
            release_id=self.release_id,
            batch_id=batch_id,
            value_mode=value_mode,
            exclude_dq_flags=exclude_dq_flags,
            allowed_internal_splits=allowed_internal_splits,
            is_staging=is_staging,
            require_full_release=require_full_release,
            resolver=self.resolver,
            con=self.con,
        )

    def register_views(
        self,
        read_mode: str | ReadMode = ReadMode.ACCEPTED_RECORDS,
        value_mode: str | ValueMode = ValueMode.SAFE_NULL,
        tables: Sequence[str] | None = None,
        view_prefix: str = "silver_",
        is_staging: bool = False,
        require_full_release: bool = True,
    ) -> list[str]:
        """Registers views in this reader's connection."""
        return register_silver_views(
            con=self.con,
            release_id=self.release_id,
            read_mode=read_mode,
            value_mode=value_mode,
            tables=tables,
            resolver=self.resolver,
            view_prefix=view_prefix,
            is_staging=is_staging,
            require_full_release=require_full_release,
        )
