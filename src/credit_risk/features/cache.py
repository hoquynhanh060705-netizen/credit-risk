"""P1.3C: Selective Cached Split Matrices with TRAIN_FIT-only Vocabulary & 5-Hash Cache Invalidation."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.features.builders import (
    CohortBuildContext,
    compute_pit_policy_hash,
    compute_tabular_formula_hash,
    open_authorized_source,
)
from credit_risk.features.manifest import (
    atomic_publish_directory,
    compute_file_sha256,
    verify_cohort_manifest,
)
from credit_risk.features.registry import FeatureProfileSpec, get_feature_profile
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    assert_no_test_perimeter,
    sql_quote,
)
from credit_risk.features.views import create_profile_feature_view
from credit_risk.gold.contracts import assert_no_forbidden_label_columns_in_parquet

SELECTIVE_CACHE_PROFILES: frozenset[str] = frozenset({"pit1_comp_124", "comp_106"})
SPLIT_TO_STEM: dict[str, str] = {
    "TRAIN_FIT": "train_fit",
    "TRAIN_STOP": "train_stop",
    "VALIDATION": "validation",
}


def compute_vocab_sha256(vocab: Mapping[str, Sequence[str]]) -> str:
    normalized = {k: list(v) for k, v in sorted(vocab.items())}
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def compute_cache_key(
    *,
    source_lock_sha256: str,
    split_map_sha256: str,
    profile: FeatureProfileSpec,
    pit_policy_hash: str,
    formula_hash: str,
    vocab_sha256: str,
) -> str:
    """Compute the 5-hash invalidation key covering source, profile, PIT policy, formula, and vocabulary."""
    payload = {
        "source_lock_sha256": source_lock_sha256,
        "split_map_sha256": split_map_sha256,
        "profile_name": profile.profile_name,
        "profile_columns_sha256": profile.columns_sha256,
        "profile_lineage_sha256": profile.lineage_sha256,
        "pit_policy_hash": pit_policy_hash,
        "formula_hash": formula_hash,
        "vocab_sha256": vocab_sha256,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def fit_split_vocabulary(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    categorical_columns: Sequence[str],
) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    """Fit sorted non-empty string vocabulary ONLY on TRAIN_FIT and capture cardinality & missing stats."""
    vocab: dict[str, list[str]] = {}
    stats: dict[str, dict[str, Any]] = {}
    for col in sorted(categorical_columns):
        rows = con.execute(
            f'SELECT DISTINCT CAST("{col}" AS VARCHAR) FROM {view_name} '
            f'WHERE "{col}" IS NOT NULL AND trim(CAST("{col}" AS VARCHAR)) <> \'\' '
            f"ORDER BY 1"
        ).fetchall()
        cats = [str(r[0]) for r in rows]
        n_missing = int(
            con.execute(
                f'SELECT COUNT(*) FROM {view_name} WHERE "{col}" IS NULL OR trim(CAST("{col}" AS VARCHAR)) = \'\''
            ).fetchone()[0]
        )
        index_dtype = "int8" if len(cats) <= 127 else ("int16" if len(cats) <= 32767 else "int32")
        vocab[col] = cats
        stats[col] = {
            "train_fit_cardinality": len(cats),
            "train_fit_missing_count": n_missing,
            "dictionary_index_type": index_dtype,
        }
    return vocab, stats


def audit_split_categories(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    vocab: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, Any]]:
    """Inspect missing count and unseen/unknown categories on TRAIN_STOP or VALIDATION against TRAIN_FIT vocab."""
    out: dict[str, dict[str, Any]] = {}
    for col, known in vocab.items():
        known_set = set(known)
        rows = con.execute(
            f'SELECT DISTINCT CAST("{col}" AS VARCHAR) FROM {view_name} '
            f'WHERE "{col}" IS NOT NULL AND trim(CAST("{col}" AS VARCHAR)) <> \'\''
        ).fetchall()
        observed = {str(r[0]) for r in rows}
        unknown = sorted(observed - known_set)
        n_missing = int(
            con.execute(
                f'SELECT COUNT(*) FROM {view_name} WHERE "{col}" IS NULL OR trim(CAST("{col}" AS VARCHAR)) = \'\''
            ).fetchone()[0]
        )
        n_unknown_rows = 0
        if unknown:
            unk_sql = ", ".join(sql_quote(u) for u in unknown)
            n_unknown_rows = int(
                con.execute(
                    f'SELECT COUNT(*) FROM {view_name} WHERE CAST("{col}" AS VARCHAR) IN ({unk_sql})'
                ).fetchone()[0]
            )
        out[col] = {
            "observed_cardinality": len(observed),
            "missing_count": n_missing,
            "unknown_categories": unknown,
            "unknown_row_count": n_unknown_rows,
        }
    return out


def _arrow_dict_type(cardinality: int) -> pa.DictionaryType:
    if cardinality <= 127:
        return pa.dictionary(pa.int8(), pa.string())
    if cardinality <= 32767:
        return pa.dictionary(pa.int16(), pa.string())
    return pa.dictionary(pa.int32(), pa.string())


def _encode_arrow_chunk(
    table: pa.Table,
    profile: FeatureProfileSpec,
    vocab: Mapping[str, Sequence[str]],
) -> pa.Table:
    """Encode case_id(int64), bool, float32, and dynamic dictionary-encoded categorical columns."""
    arrays: list[pa.Array] = [table["case_id"].cast(pa.int64())]
    fields: list[pa.Field] = [pa.field("case_id", pa.int64())]
    for col in profile.columns:
        arr = table[col.name]
        if col.dtype == "bool":
            arrays.append(arr.cast(pa.bool_()))
            fields.append(pa.field(col.name, pa.bool_()))
        elif col.dtype == "category":
            cats = list(vocab[col.name])
            dict_type = _arrow_dict_type(len(cats))
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            # Map known categories -> integer dictionary indices; NULL/empty/unseen -> None
            raw_list = arr.to_pylist()
            indices = [cat_to_idx.get(v) if (v is not None and str(v).strip() != "") else None for v in raw_list]
            idx_pa_type = dict_type.index_type
            dict_arr = pa.DictionaryArray.from_arrays(
                pa.array(indices, type=idx_pa_type),
                pa.array(cats, type=pa.string()),
            )
            arrays.append(dict_arr)
            fields.append(pa.field(col.name, dict_type))
        else:
            arrays.append(arr.cast(pa.float32()))
            fields.append(pa.field(col.name, pa.float32()))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields))


def _resolve_live_source_lock_sha256(
    data_lock_path: Path | str,
    expected_source_lock_sha256: str | None,
    repo_root: Path | None,
) -> str:
    if expected_source_lock_sha256 is not None:
        return expected_source_lock_sha256
    lock_p = Path(data_lock_path)
    if not lock_p.is_absolute():
        root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
        lock_p = (root / lock_p).resolve()
    if not lock_p.is_file():
        raise FileNotFoundError(f"Cache invalidated: DATA_LOCK file not found: {lock_p}")
    return compute_file_sha256(lock_p)


def build_cached_split_matrices(
    con: duckdb.DuckDBPyConnection,
    *,
    profile_name: str,
    cohort_dir: Path,
    split_map_path: Path,
    output_root: Path,
    data_lock_path: Path | str = "DATA_LOCK.json",
    expected_source_lock_sha256: str | None = None,
    repo_root: Path | None = None,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
    shard_overrides: Mapping[str, Sequence[Path | str]] | None = None,
    force_rebuild: bool = False,
) -> Path:
    """Materialize Cached Split Matrices (`X_<split>.parquet` + `y_<split>.parquet`) for pit1_comp_124 or comp_106."""
    if profile_name not in SELECTIVE_CACHE_PROFILES:
        raise ValueError(
            f"Selective matrix caching only permitted for {sorted(SELECTIVE_CACHE_PROFILES)}; got '{profile_name}'."
        )
    profile = get_feature_profile(profile_name)
    live_source_lock_sha = _resolve_live_source_lock_sha256(data_lock_path, expected_source_lock_sha256, repo_root)
    c_manifest = verify_cohort_manifest(
        cohort_dir,
        expected_source_lock_sha256=live_source_lock_sha,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_pit_policy_hash=compute_pit_policy_hash(),
        expected_tabular_formula_hash=compute_tabular_formula_hash(),
    )
    hashes = c_manifest["hashes"]
    cat_cols = [c.name for c in profile.columns if c.dtype == "category"]

    # 1. Fit TRAIN_FIT-only vocabulary first to lock vocab_sha256 and deterministic 5-hash cache key
    v_fit = create_profile_feature_view(
        con,
        profile_name=profile_name,
        cohort_dir=cohort_dir,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        require_split_map_sha256=require_split_map_sha256,
        allowed_splits=("TRAIN_FIT",),
        view_name=f"_cache_fit_{profile_name}",
        verify_cohort=False,
    )
    vocab, train_fit_cat_stats = fit_split_vocabulary(con, v_fit, cat_cols)
    v_sha = compute_vocab_sha256(vocab)
    cache_key = compute_cache_key(
        source_lock_sha256=live_source_lock_sha,
        split_map_sha256=hashes["split_map_sha256"],
        profile=profile,
        pit_policy_hash=hashes["pit_policy_hash"],
        formula_hash=hashes["tabular_formula_hash"],
        vocab_sha256=v_sha,
    )

    target_dir = Path(output_root) / f"{profile_name}_{cache_key[:12]}"
    assert_no_test_perimeter(target_dir)
    if target_dir.exists() and not force_rebuild:
        try:
            verify_cached_matrix(
                target_dir,
                profile_name=profile_name,
                cohort_dir=cohort_dir,
                split_map_path=split_map_path,
                data_lock_path=data_lock_path,
                expected_source_lock_sha256=live_source_lock_sha,
                repo_root=repo_root,
                expected_split_map_sha256=expected_split_map_sha256,
                expected_cohort_counts=expected_cohort_counts,
                require_split_map_sha256=require_split_map_sha256,
            )
            return target_dir
        except Exception:
            pass

    # 2. Load authorized label view from base (TRAIN_FIT / TRAIN_STOP / VALIDATION only, never cohort feature tables)
    ctx = CohortBuildContext(
        split_map_path=Path(split_map_path),
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        data_lock_path=data_lock_path,
        repo_root=repo_root,
        shard_overrides=shard_overrides,
    )
    v_base_labels, _ = open_authorized_source(
        con,
        "base",
        ctx,
        view_name=f"_cache_base_lbl_{uuid.uuid4().hex[:6]}",
        columns=("case_id", "date_decision", "target"),
        run_dq_check=False,
    )

    staging_dir = Path(output_root) / f".staging_{profile_name}_{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        cat_audit_by_split: dict[str, Any] = {"train_fit": train_fit_cat_stats}
        files_meta: dict[str, dict[str, Any]] = {}
        row_counts: dict[str, int] = {}

        vocab_path = staging_dir / "categorical_vocabulary.json"
        vocab_path.write_text(json.dumps(vocab, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")

        for subsplit, stem in SPLIT_TO_STEM.items():
            v_split = (
                v_fit
                if subsplit == "TRAIN_FIT"
                else create_profile_feature_view(
                    con,
                    profile_name=profile_name,
                    cohort_dir=cohort_dir,
                    split_map_path=split_map_path,
                    expected_split_map_sha256=expected_split_map_sha256,
                    expected_cohort_counts=expected_cohort_counts,
                    require_split_map_sha256=require_split_map_sha256,
                    allowed_splits=(subsplit,),
                    view_name=f"_cache_{stem}_{profile_name}",
                    verify_cohort=False,
                )
            )
            if subsplit != "TRAIN_FIT":
                cat_audit_by_split[stem] = audit_split_categories(con, v_split, vocab)

            x_path = staging_dir / f"X_{stem}.parquet"
            reader = con.execute(f"SELECT * FROM {v_split} ORDER BY case_id").to_arrow_reader(65536)
            writer: pq.ParquetWriter | None = None
            n_rows = 0
            try:
                for batch in reader:
                    tbl = _encode_arrow_chunk(pa.Table.from_batches([batch]), profile, vocab)
                    if writer is None:
                        writer = pq.ParquetWriter(x_path, tbl.schema, compression="zstd")
                    writer.write_table(tbl)
                    n_rows += tbl.num_rows
            finally:
                if writer is not None:
                    writer.close()

            assert_no_forbidden_label_columns_in_parquet(x_path)

            y_path = staging_dir / f"y_{stem}.parquet"
            con.execute(
                f"COPY ("
                f"SELECT CAST(x.case_id AS BIGINT) AS case_id, CAST(b.target AS INTEGER) AS target, "
                f"TRY_CAST(CAST(b.date_decision AS VARCHAR) AS DATE) AS date_decision "
                f"FROM {v_split} x JOIN {v_base_labels} b ON x.case_id = b.case_id "
                f"ORDER BY x.case_id"
                f") TO {sql_quote(y_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            y_rows = pq.ParquetFile(y_path).metadata.num_rows
            if y_rows != n_rows:
                raise RuntimeError(f"{stem}: X rows ({n_rows}) != y rows ({y_rows})")
            null_y = int(
                con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_quote(y_path)}) WHERE target IS NULL").fetchone()[0]
            )
            if null_y > 0:
                raise ValueError(f"{stem}: found {null_y} NULL target rows in y_{stem}.parquet")

            row_counts[stem] = int(n_rows)
            for fp in (x_path, y_path):
                files_meta[fp.name] = {
                    "sha256": compute_file_sha256(fp),
                    "rows": int(n_rows),
                    "size_bytes": fp.stat().st_size,
                }
            gc.collect()

        manifest = {
            "schema_version": "P1.3-matrix-cache-v1",
            "profile_name": profile.profile_name,
            "profile_version": profile.version,
            "cache_key": cache_key,
            "test_rows": 0,
            "columns": list(profile.column_names),
            "dtypes": profile.dtypes_by_name,
            "rows": row_counts,
            "hashes": {
                "source_lock_sha256": hashes["source_lock_sha256"],
                "split_map_sha256": hashes["split_map_sha256"],
                "cohort_payload_digest_sha256": hashes["payload_digest_sha256"],
                "profile_columns_sha256": profile.columns_sha256,
                "profile_lineage_sha256": profile.lineage_sha256,
                "pit_policy_hash": hashes["pit_policy_hash"],
                "formula_hash": hashes["tabular_formula_hash"],
                "categorical_vocabulary_sha256": v_sha,
            },
            "categorical_vocabulary_file": "categorical_vocabulary.json",
            "categorical_audit": cat_audit_by_split,
            "files": files_meta,
        }
        (staging_dir / "matrix_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return atomic_publish_directory(staging_dir, target_dir, allow_replace=force_rebuild or target_dir.exists())
    except Exception:
        import shutil
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def verify_cached_matrix(
    cache_dir: Path,
    *,
    profile_name: str,
    cohort_dir: Path,
    split_map_path: Path,
    data_lock_path: Path | str = "DATA_LOCK.json",
    expected_source_lock_sha256: str | None = None,
    repo_root: Path | None = None,
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    require_split_map_sha256: bool = True,
) -> dict[str, Any]:
    """Fail-closed cache invalidation check across live DATA_LOCK, profile, PIT policy, formula, vocab, and files."""
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "matrix_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cache invalidated: missing matrix_manifest.json in {cache_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_rows", -1) != 0:
        raise ValueError(f"SAFE-01 Violation: cached matrix has test_rows={manifest.get('test_rows')}")

    profile = get_feature_profile(profile_name)
    live_source_lock_sha = _resolve_live_source_lock_sha256(data_lock_path, expected_source_lock_sha256, repo_root)
    actual_pit_hash = compute_pit_policy_hash()
    actual_formula_hash = compute_tabular_formula_hash()
    c_manifest = verify_cohort_manifest(
        cohort_dir,
        expected_source_lock_sha256=live_source_lock_sha,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_pit_policy_hash=actual_pit_hash,
        expected_tabular_formula_hash=actual_formula_hash,
    )
    c_hashes = c_manifest["hashes"]
    m_hashes = manifest.get("hashes", {})

    vocab_path = cache_dir / manifest["categorical_vocabulary_file"]
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Cache invalidated: missing {vocab_path}")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    actual_vocab_sha = compute_vocab_sha256(vocab)

    expected_pairs = (
        ("source_lock_sha256", live_source_lock_sha),
        ("split_map_sha256", c_hashes["split_map_sha256"]),
        ("cohort_payload_digest_sha256", c_hashes["payload_digest_sha256"]),
        ("profile_columns_sha256", profile.columns_sha256),
        ("profile_lineage_sha256", profile.lineage_sha256),
        ("pit_policy_hash", actual_pit_hash),
        ("formula_hash", actual_formula_hash),
        ("categorical_vocabulary_sha256", actual_vocab_sha),
    )
    for k, exp in expected_pairs:
        if m_hashes.get(k) != exp:
            raise ValueError(f"Cache invalidated: '{k}' mismatch (cached={m_hashes.get(k)}, current={exp})")

    expected_key = compute_cache_key(
        source_lock_sha256=live_source_lock_sha,
        split_map_sha256=c_hashes["split_map_sha256"],
        profile=profile,
        pit_policy_hash=actual_pit_hash,
        formula_hash=actual_formula_hash,
        vocab_sha256=actual_vocab_sha,
    )
    if manifest.get("cache_key") != expected_key:
        raise ValueError(f"Cache invalidated: cache_key mismatch (cached={manifest.get('cache_key')}, expected={expected_key})")

    for fname, meta in manifest.get("files", {}).items():
        fp = cache_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Cache invalidated: missing cached payload '{fp}'")
        if fname.startswith("X_"):
            assert_no_forbidden_label_columns_in_parquet(fp)
        if compute_file_sha256(fp) != meta.get("sha256"):
            raise ValueError(f"Cache invalidated: SHA-256 mismatch on '{fp}'")
    return manifest
