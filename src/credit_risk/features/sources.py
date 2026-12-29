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


def load_authorized_split_map(
    con: duckdb.DuckDBPyConnection,
    split_map_path: str | Path,
    allowed_splits: Sequence[str] | None = None,
    view_name: str = "_p1_allowed_split_map",
) -> str:
    """Register a TEMP VIEW of authorized (case_id, internal_subsplit) rows, strictly excluding holdout TEST."""
    path = Path(split_map_path)
    assert_no_test_perimeter(path)
    if not path.is_file():
        raise FileNotFoundError(f"split_map parquet not found: {path}")
    splits = validate_allowed_splits(allowed_splits)
    in_list = ", ".join(sql_quote(s) for s in splits)
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {view_name} AS "
        f"SELECT CAST(case_id AS BIGINT) AS case_id, CAST(internal_subsplit AS VARCHAR) AS internal_subsplit "
        f"FROM read_parquet({sql_quote(path)}) "
        f"WHERE UPPER(CAST(internal_subsplit AS VARCHAR)) IN ({in_list})"
    )
    return view_name


def build_canonical_source_view(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    *,
    view_name: str | None = None,
    shard_paths: Sequence[str | Path] | None = None,
    split_map_path: str | Path | None = None,
    allowed_splits: Sequence[str] | None = None,
    safe_null: bool = True,
    strict_cast: bool = True,
    exclude_quarantined: bool = True,
    data_lock_path: Path | str = "DATA_LOCK.json",
    repo_root: Path | None = None,
    verify_hashes: bool = True,
) -> tuple[str, dict[str, int]]:
    """Create a DuckDB TEMP VIEW for `table_name` with TRY_CAST validation, SAFE_NULL, and split perimeter.

    Returns (view_name, try_cast_errors_by_col).
    """
    contract: TableContract = get_table_contract(table_name)
    resolved_shards = (
        [Path(p) for p in shard_paths]
        if shard_paths is not None
        else verify_bronze_source_shards(
            contract.table_name, data_lock_path=data_lock_path, repo_root=repo_root, verify_hashes=verify_hashes
        )
    )
    try_cast_errors = detect_try_cast_errors(con, resolved_shards, contract.schema)
    failing_cols = {c: n for c, n in try_cast_errors.items() if n > 0}
    if strict_cast and failing_cols:
        raise ValueError(f"TRY_CAST failed on {contract.table_name} before normalization: {failing_cols}")

    target_view = view_name or f"v_src_{contract.table_name}"
    raw_view = f"_raw_{target_view}"
    con.execute(f"CREATE OR REPLACE TEMP VIEW {raw_view} AS " + canonical_view_sql(resolved_shards, contract.schema, safe_null=safe_null))

    where_clauses: list[str] = []
    if exclude_quarantined and contract.required_keys:
        where_clauses.extend(f'src."{k}" IS NOT NULL' for k in contract.required_keys)

    join_sql = ""
    if split_map_path is not None:
        sm_view = load_authorized_split_map(con, split_map_path, allowed_splits=allowed_splits)
        join_sql = f" INNER JOIN {sm_view} sm ON src.case_id = sm.case_id"
    elif allowed_splits is not None:
        raise ValueError("allowed_splits requires split_map_path to enforce cohort perimeter.")

    where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    con.execute(f"CREATE OR REPLACE TEMP VIEW {target_view} AS SELECT src.* FROM {raw_view} src{join_sql}{where_sql}")
    return target_view, try_cast_errors
