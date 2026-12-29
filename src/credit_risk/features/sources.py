"""Canonical Source Views: fail-closed Bronze Parquet readers with TRY_CAST, SAFE_NULL, and split perimeter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import duckdb

from credit_risk.ingestion.discovery import EXPECTED_TRAIN_PARTITIONS_V1
from credit_risk.silver.contracts import TableContract, get_table_contract

ALLOWED_FEATURE_SPLITS: frozenset[str] = frozenset({"TRAIN_FIT", "TRAIN_STOP", "VALIDATION"})
QUARANTINED_TEST_TOKEN: str = "QUARANTINED_" + "INTERNAL_TEST"
PINNED_SPLIT_MAP_SHA256: str = "174cdc5a15b2927ebc493428653d7bab433e94aeea4010c7cc0793907f1506c5"
PINNED_AUTHORIZED_COHORT_COUNTS: dict[str, int] = {
    "TRAIN_FIT": 828906,
    "TRAIN_STOP": 241856,
    "VALIDATION": 226794,
}
DEFAULT_DUCKDB_CONFIG: dict[str, object] = {
    "memory_limit": "1500MB",
    "threads": 2,
    "preserve_insertion_order": False,
    "max_temp_directory_size": "20GB",
}


def sql_quote(value: str | Path) -> str:
    """Escape a filesystem path or string literal for DuckDB SQL."""
    return "'" + str(value).replace("\\", "/").replace("'", "''") + "'"


def assert_no_test_perimeter(path_or_token: str | Path) -> None:
    """Fail closed if a path or split token references holdout test data (SAFE-01)."""
    text = str(path_or_token).strip()
    lower = text.lower()
    if (
        "test_" in Path(text).name.lower()
        or Path(text).name.lower() == "test.parquet"
        or "quarantined_internal" in lower
        or lower == "test"
    ):
        raise PermissionError(f"SAFE-01 Violation: Forbidden access to holdout test scope '{text}'.")


def validate_allowed_splits(splits: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and normalize requested internal subsplits (TRAIN_FIT / TRAIN_STOP / VALIDATION only)."""
    if splits is None:
        return tuple(sorted(ALLOWED_FEATURE_SPLITS))
    if isinstance(splits, (str, bytes)) or len(splits) == 0:
        raise ValueError("allowed_splits must be a non-empty sequence of split names.")
    normalized: list[str] = []
    for raw in splits:
        token = str(raw).strip().upper()
        assert_no_test_perimeter(token)
        if token not in ALLOWED_FEATURE_SPLITS:
            raise ValueError(f"Invalid split '{raw}'. Allowed: {sorted(ALLOWED_FEATURE_SPLITS)}")
        if token not in normalized:
            normalized.append(token)
    return tuple(normalized)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bronze_source_shards(
    table_name: str,
    *,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    verify_hashes: bool = True,
) -> list[Path]:
    """Resolve and SHA-256-verify raw TRAIN Parquet shards for `table_name` from DATA_LOCK.json."""
    contract = get_table_contract(table_name)
    if contract.table_name not in EXPECTED_TRAIN_PARTITIONS_V1:
        raise KeyError(f"No Bronze partition mapping for table '{contract.table_name}'.")

    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
    lock_file = Path(data_lock_path)
    if not lock_file.is_absolute():
        lock_file = (root / lock_file).resolve()
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    bronze_lock = lock.get("bronze")
    if not bronze_lock:
        raise ValueError(f"Missing 'bronze' entry in {lock_file}")

    manifest_path = Path(bronze_lock["manifest_path"])
    if not manifest_path.is_absolute():
        manifest_path = (root / manifest_path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bronze manifest not found: {manifest_path}")
    if verify_hashes and _sha256_file(manifest_path) != bronze_lock["manifest_sha256"]:
        raise ValueError("Bronze manifest SHA-256 differs from DATA_LOCK.json")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_by_name = {
        Path(meta["bronze_path"]).name: meta for meta in manifest.get("files", {}).values()
    }
    bronze_dir = root.parent / "credit-risk-data" / "01_bronze" / "home_credit_2024"

    shards: list[Path] = []
    for filename in EXPECTED_TRAIN_PARTITIONS_V1[contract.table_name]:
        assert_no_test_perimeter(filename)
        shard_path = bronze_dir / filename
        if not shard_path.is_file():
            raise FileNotFoundError(f"Bronze shard missing: {shard_path}")
        meta = files_by_name.get(filename)
        if meta is None:
            raise ValueError(f"Bronze shard '{filename}' is not pinned in {manifest_path}")
        if verify_hashes and _sha256_file(shard_path) != meta["sha256"]:
            raise ValueError(f"Bronze shard SHA-256 mismatch: {shard_path}")
        shards.append(shard_path)
    return shards


def detect_try_cast_errors(
    con: duckdb.DuckDBPyConnection,
    shard_paths: Sequence[str | Path],
    schema: Mapping[str, str],
) -> dict[str, int]:
    """Detect and count per-column TRY_CAST failures on raw Parquet BEFORE normalization."""
    if not shard_paths:
        raise ValueError("shard_paths cannot be empty.")
    for p in shard_paths:
        assert_no_test_perimeter(p)
    src = f"read_parquet([{', '.join(sql_quote(p) for p in shard_paths)}])"
    raw_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
    missing = [col for col in schema if col not in raw_cols]
    if missing:
        raise ValueError(f"Raw Parquet missing contract columns: {missing}")

    exprs = [
        f'COUNT(*) FILTER (WHERE "{col}" IS NOT NULL AND TRY_CAST("{col}" AS {dtype}) IS NULL) AS "{col}"'
        for col, dtype in schema.items()
    ]
    counts = con.execute(f"SELECT {', '.join(exprs)} FROM {src}").fetchone()
    return {col: int(cnt) for col, cnt in zip(schema.keys(), counts)}


def detect_nonfinite_values(
    con: duckdb.DuckDBPyConnection,
    shard_paths: Sequence[str | Path],
    schema: Mapping[str, str],
    *,
    split_map_view: str | None = None,
) -> dict[str, int]:
    """Count non-finite values (NaN, +Inf, -Inf) on raw DOUBLE columns BEFORE SAFE_NULL (within perimeter if given)."""
    if not shard_paths:
        raise ValueError("shard_paths cannot be empty.")
    for p in shard_paths:
        assert_no_test_perimeter(p)
    dbl_cols = [col for col, dtype in schema.items() if dtype.upper() == "DOUBLE"]
    if not dbl_cols:
        return {}
    src = f"read_parquet([{', '.join(sql_quote(p) for p in shard_paths)}])"
    raw_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
    missing = [col for col in dbl_cols if col not in raw_cols]
    if missing:
        raise ValueError(f"Raw Parquet missing contract DOUBLE columns: {missing}")
    exprs = [
        f'COUNT(*) FILTER (WHERE TRY_CAST(r."{col}" AS DOUBLE) IS NOT NULL AND NOT isfinite(TRY_CAST(r."{col}" AS DOUBLE))) AS "{col}"'
        for col in dbl_cols
    ]
    join_sql = f" INNER JOIN {split_map_view} sm ON r.case_id = sm.case_id" if split_map_view else ""
    counts = con.execute(f"SELECT {', '.join(exprs)} FROM {src} r{join_sql}").fetchone()
    return {col: int(cnt) for col, cnt in zip(dbl_cols, counts) if int(cnt) > 0}


def canonical_view_sql(
    shard_paths: Sequence[str | Path],
    schema: Mapping[str, str],
    *,
    safe_null: bool = True,
    use_try_cast: bool = True,
) -> str:
    """Build DuckDB SQL projecting raw shards to the exact contract types (with optional SAFE_NULL)."""
    if not shard_paths:
        raise ValueError("shard_paths cannot be empty.")
    for p in shard_paths:
        assert_no_test_perimeter(p)
    cast_fn = "TRY_CAST" if use_try_cast else "CAST"
    cols: list[str] = []
    for name, dtype in schema.items():
        expr = f'{cast_fn}("{name}" AS {dtype})'
        if safe_null and dtype.upper() == "DOUBLE":
            expr = f"CASE WHEN isfinite({expr}) THEN {expr} END"
        cols.append(f'{expr} AS "{name}"')
    files_sql = ", ".join(sql_quote(p) for p in shard_paths)
    return f"SELECT {', '.join(cols)} FROM read_parquet([{files_sql}])"


def verify_split_map(
    con: duckdb.DuckDBPyConnection,
    split_map_path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_cohort_counts: Mapping[str, int] | None = None,
    require_sha256: bool = False,
    allowed_splits: Sequence[str] | None = None,
) -> dict[str, object]:
    """Fail-closed verification of pinned split_map: SHA-256, non-null unique case_id, and cohort counts."""
    path = Path(split_map_path)
    assert_no_test_perimeter(path)
    if not path.is_file():
        raise FileNotFoundError(f"split_map parquet not found: {path}")

    actual_sha256 = _sha256_file(path)
    if require_sha256 and not expected_sha256:
        raise ValueError("split_map SHA-256 verification required, but expected_sha256 was not provided.")
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(f"split_map SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}")

    pq_sql = sql_quote(path)
    cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet({pq_sql})").fetchall()}
    missing = [c for c in ("case_id", "internal_subsplit") if c not in cols]
    if missing:
        raise ValueError(f"split_map missing required columns {missing}: {path}")

    total_rows, null_cases, distinct_cases = con.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE case_id IS NULL), COUNT(DISTINCT case_id) FROM read_parquet({pq_sql})"
    ).fetchone()
    if int(total_rows) == 0:
        raise ValueError(f"split_map is empty: {path}")
    if int(null_cases) > 0:
        raise ValueError(f"split_map contains {int(null_cases)} NULL case_id rows: {path}")
    if int(distinct_cases) != int(total_rows):
        raise ValueError(
            f"split_map has duplicate case_id entries ({int(total_rows) - int(distinct_cases)} duplicates): {path}"
        )

    grouped = con.execute(
        f"SELECT UPPER(CAST(internal_subsplit AS VARCHAR)) AS sub, COUNT(*) "
        f"FROM read_parquet({pq_sql}) GROUP BY 1"
    ).fetchall()
    observed_counts = {str(sub): int(cnt) for sub, cnt in grouped}
    known_tokens = ALLOWED_FEATURE_SPLITS | {QUARANTINED_TEST_TOKEN}
    unknown_tokens = sorted(set(observed_counts) - known_tokens)
    if unknown_tokens:
        raise ValueError(f"split_map contains unknown internal_subsplit values {unknown_tokens}: {path}")

    normalized_splits = validate_allowed_splits(allowed_splits)
    if expected_cohort_counts is not None:
        for split_name in normalized_splits:
            if split_name not in expected_cohort_counts:
                raise ValueError(f"expected_cohort_counts missing requested split '{split_name}'")
            exp_cnt = int(expected_cohort_counts[split_name])
            obs_cnt = int(observed_counts.get(split_name, 0))
            if obs_cnt != exp_cnt:
                raise ValueError(
                    f"split_map cohort count mismatch for '{split_name}': expected {exp_cnt}, got {obs_cnt}"
                )

    return {
        "path": str(path),
        "sha256": actual_sha256,
        "total_cases": int(total_rows),
        "cohort_counts": observed_counts,
    }


def load_authorized_split_map(
    con: duckdb.DuckDBPyConnection,
    split_map_path: str | Path,
    allowed_splits: Sequence[str] | None = None,
    view_name: str = "_p1_allowed_split_map",
    *,
    expected_sha256: str | None = None,
    expected_cohort_counts: Mapping[str, int] | None = None,
    require_sha256: bool = False,
) -> str:
    """Verify split_map integrity and register TEMP VIEW of authorized cohorts (excluding holdout TEST)."""
    verify_split_map(
        con,
        split_map_path,
        expected_sha256=expected_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_sha256=require_sha256,
        allowed_splits=allowed_splits,
    )
    path = Path(split_map_path)
    splits = validate_allowed_splits(allowed_splits)
    in_list = ", ".join(sql_quote(s) for s in splits)
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {view_name} AS "
        f"SELECT CAST(case_id AS BIGINT) AS case_id, CAST(internal_subsplit AS VARCHAR) AS internal_subsplit "
        f"FROM read_parquet({sql_quote(path)}) "
        f"WHERE UPPER(CAST(internal_subsplit AS VARCHAR)) IN ({in_list})"
    )
    return view_name


def _select_contract_subschema(contract: TableContract, columns: Sequence[str] | None) -> dict[str, str]:
    if columns is None:
        return dict(contract.schema)
    requested: list[str] = []
    for k in contract.required_keys:
        if k in contract.schema and k not in requested:
            requested.append(k)
    if "case_id" in contract.schema and "case_id" not in requested:
        requested.append("case_id")
    for c in columns:
        if c not in contract.schema:
            raise ValueError(f"Requested column '{c}' is not in contract schema for '{contract.table_name}'.")
        if c not in requested:
            requested.append(c)
    return {c: contract.schema[c] for c in requested}


def _create_source_view_internal(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    *,
    view_name: str,
    shard_paths: Sequence[str | Path] | None,
    split_map_path: str | Path | None,
    expected_split_map_sha256: str | None,
    expected_cohort_counts: Mapping[str, int] | None,
    require_split_map_sha256: bool,
    allowed_splits: Sequence[str] | None,
    safe_null: bool,
    strict_cast: bool,
    exclude_quarantined: bool,
    data_lock_path: Path | str,
    repo_root: Path | None,
    verify_hashes: bool,
    measure_raw_nonfinite: bool,
    columns: Sequence[str] | None = None,
) -> tuple[str, dict[str, int], dict[str, int]]:
    contract: TableContract = get_table_contract(table_name)
    active_schema = _select_contract_subschema(contract, columns)
    resolved_shards = (
        [Path(p) for p in shard_paths]
        if shard_paths is not None
        else verify_bronze_source_shards(
            contract.table_name, data_lock_path=data_lock_path, repo_root=repo_root, verify_hashes=verify_hashes
        )
    )
    try_cast_errors = detect_try_cast_errors(con, resolved_shards, active_schema)
    failing_cols = {c: n for c, n in try_cast_errors.items() if n > 0}
    if strict_cast and failing_cols:
        raise ValueError(f"TRY_CAST failed on {contract.table_name} before normalization: {failing_cols}")

    sm_view: str | None = None
    join_sql = ""
    if split_map_path is not None:
        sm_view = load_authorized_split_map(
            con,
            split_map_path,
            allowed_splits=allowed_splits,
            expected_sha256=expected_split_map_sha256,
            expected_cohort_counts=expected_cohort_counts,
            require_sha256=require_split_map_sha256,
        )
        join_sql = f" INNER JOIN {sm_view} sm ON src.case_id = sm.case_id"
    elif allowed_splits is not None:
        raise ValueError("allowed_splits requires split_map_path to enforce cohort perimeter.")

    raw_nonfinite = (
        detect_nonfinite_values(con, resolved_shards, active_schema, split_map_view=sm_view)
        if measure_raw_nonfinite
        else {}
    )

    raw_view = f"_raw_{view_name}"
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {raw_view} AS " + canonical_view_sql(resolved_shards, active_schema, safe_null=safe_null)
    )

    where_clauses: list[str] = []
    if exclude_quarantined and contract.required_keys:
        where_clauses.extend(f'src."{k}" IS NOT NULL' for k in contract.required_keys)

    where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    con.execute(f"CREATE OR REPLACE TEMP VIEW {view_name} AS SELECT src.* FROM {raw_view} src{join_sql}{where_sql}")
    return view_name, try_cast_errors, raw_nonfinite


def build_feature_source_view(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    *,
    split_map_path: str | Path,
    expected_split_map_sha256: str = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    allowed_splits: Sequence[str] | None = None,
    view_name: str | None = None,
    columns: Sequence[str] | None = None,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
) -> tuple[str, dict[str, int]]:
    """Strict Feature Pipeline consumer entrypoint: verified DATA_LOCK + verified split_map + SAFE_NULL + clean grain."""
    if split_map_path is None:
        raise ValueError("Consumer feature source reader requires a verified split_map_path.")
    contract = get_table_contract(table_name)
    target = view_name or f"v_feat_{contract.table_name}"
    created, cast_errs, _ = _create_source_view_internal(
        con,
        contract.table_name,
        view_name=target,
        shard_paths=None,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=True,
        allowed_splits=allowed_splits,
        safe_null=True,
        strict_cast=True,
        exclude_quarantined=True,
        data_lock_path=data_lock_path,
        repo_root=repo_root,
        verify_hashes=True,
        measure_raw_nonfinite=False,
        columns=columns,
    )
    return created, cast_errs


def inspect_raw_source_view(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    *,
    view_name: str | None = None,
    shard_paths: Sequence[str | Path] | None = None,
    split_map_path: str | Path | None = None,
    expected_split_map_sha256: str | None = None,
    expected_cohort_counts: Mapping[str, int] | None = None,
    allowed_splits: Sequence[str] | None = None,
    safe_null: bool = True,
    strict_cast: bool = False,
    exclude_quarantined: bool = False,
    columns: Sequence[str] | None = None,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    verify_hashes: bool = True,
) -> tuple[str, dict[str, int], dict[str, int]]:
    """Source audit/inspection entrypoint returning (view_name, try_cast_errors, raw_nonfinite_counts_before_safe_null)."""
    contract = get_table_contract(table_name)
    target = view_name or f"v_inspect_{contract.table_name}"
    return _create_source_view_internal(
        con,
        contract.table_name,
        view_name=target,
        shard_paths=shard_paths,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=expected_split_map_sha256 is not None,
        allowed_splits=allowed_splits,
        safe_null=safe_null,
        strict_cast=strict_cast,
        exclude_quarantined=exclude_quarantined,
        data_lock_path=data_lock_path,
        repo_root=repo_root,
        verify_hashes=verify_hashes,
        measure_raw_nonfinite=True,
        columns=columns,
    )


def build_canonical_source_view(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    *,
    view_name: str | None = None,
    shard_paths: Sequence[str | Path] | None = None,
    split_map_path: str | Path | None = None,
    expected_split_map_sha256: str | None = None,
    expected_cohort_counts: Mapping[str, int] | None = None,
    allowed_splits: Sequence[str] | None = None,
    safe_null: bool = True,
    strict_cast: bool = True,
    exclude_quarantined: bool = True,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    verify_hashes: bool = True,
) -> tuple[str, dict[str, int]]:
    """Create a DuckDB TEMP VIEW for `table_name` with TRY_CAST validation, SAFE_NULL, and split perimeter."""
    contract = get_table_contract(table_name)
    target = view_name or f"v_src_{contract.table_name}"
    created, cast_errs, _ = _create_source_view_internal(
        con,
        contract.table_name,
        view_name=target,
        shard_paths=shard_paths,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=expected_split_map_sha256 is not None,
        allowed_splits=allowed_splits,
        safe_null=safe_null,
        strict_cast=strict_cast,
        exclude_quarantined=exclude_quarantined,
        data_lock_path=data_lock_path,
        repo_root=repo_root,
        verify_hashes=verify_hashes,
        measure_raw_nonfinite=False,
    )
    return created, cast_errs
