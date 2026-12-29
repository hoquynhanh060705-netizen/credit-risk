"""P1.3D: Atomic Release Staging, Cohort/Matrix Manifest Verification, and Rollback Helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence
import uuid

import duckdb
import pyarrow.parquet as pq

from credit_risk.features.sources import assert_no_test_perimeter, sql_quote
from credit_risk.gold.contracts import assert_no_forbidden_label_columns_in_parquet


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_publish_directory(staging_dir: Path, target_dir: Path, *, allow_replace: bool = False) -> Path:
    """Publish a staged directory atomically; supports safe replacement via temporary backup rollback."""
    staging_dir = Path(staging_dir)
    target_dir = Path(target_dir)
    assert_no_test_perimeter(staging_dir)
    assert_no_test_perimeter(target_dir)
    if not staging_dir.is_dir():
        raise FileNotFoundError(f"Staging directory does not exist: {staging_dir}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        staging_dir.rename(target_dir)
        return target_dir
    if not allow_replace:
        raise FileExistsError(f"Target release directory already exists (immutable): {target_dir}")

    backup_dir = target_dir.with_name(f".rollback_{target_dir.name}_{uuid.uuid4().hex[:8]}")
    target_dir.rename(backup_dir)
    try:
        staging_dir.rename(target_dir)
    except Exception:
        if not target_dir.exists() and backup_dir.exists():
            backup_dir.rename(target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    return target_dir


def rollback_release_pointer(pointer_path: Path, previous_release_dir: Path) -> Path:
    """Restore a release pointer file to a prior verified cohort release."""
    previous_release_dir = Path(previous_release_dir)
    verify_cohort_manifest(previous_release_dir)
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "active_release_id": previous_release_dir.name,
        "active_release_path": str(previous_release_dir.resolve()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    pointer_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return pointer_path


def write_cohort_manifest(
    cohort_dir: Path,
    *,
    release_id: str,
    source_lock_sha256: str,
    split_map_sha256: str,
    pit_policy_hash: str,
    tabular_formula_hash: str,
    p2_formula_hash: str | None,
    included_groups: Sequence[str],
    expected_rows: int,
    diagnostics: Mapping[str, Any],
) -> Path:
    """Compute file SHA-256 inventory and persist `cohort_manifest.json`."""
    cohort_dir = Path(cohort_dir)
    assert_no_test_perimeter(cohort_dir)
    files_meta: dict[str, dict[str, Any]] = {}
    for grp in included_groups:
        fp = cohort_dir / f"{grp}.parquet"
        if not fp.is_file():
            raise FileNotFoundError(f"Expected cohort parquet missing: {fp}")
        assert_no_forbidden_label_columns_in_parquet(fp)
        nrows = pq.ParquetFile(fp).metadata.num_rows
        if nrows != expected_rows:
            raise ValueError(f"{fp.name}: row count {nrows} != expected {expected_rows}")
        files_meta[fp.name] = {
            "sha256": compute_file_sha256(fp),
            "rows": int(nrows),
            "size_bytes": fp.stat().st_size,
        }

    file_hashes_digest = hashlib.sha256(
        json.dumps({k: v["sha256"] for k, v in sorted(files_meta.items())}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = {
        "schema_version": "P1.3-cohort-v1",
        "release_id": release_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_rows": 0,
        "expected_rows": int(expected_rows),
        "included_groups": list(included_groups),
        "deferred_groups": ["e08_static"],
        "hashes": {
            "source_lock_sha256": source_lock_sha256,
            "split_map_sha256": split_map_sha256,
            "pit_policy_hash": pit_policy_hash,
            "tabular_formula_hash": tabular_formula_hash,
            "p2_formula_hash": p2_formula_hash,
            "payload_digest_sha256": file_hashes_digest,
        },
        "files": files_meta,
    }
    diag_path = cohort_dir / "cohort_diagnostics.json"
    diag_path.write_text(json.dumps(diagnostics, indent=2, default=str) + "\n", encoding="utf-8")
    manifest_path = cohort_dir / "cohort_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def verify_cohort_manifest(
    cohort_dir: Path,
    *,
    expected_source_lock_sha256: str | None = None,
    expected_split_map_sha256: str | None = None,
    expected_pit_policy_hash: str | None = None,
    expected_tabular_formula_hash: str | None = None,
    expected_p2_formula_hash: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of cohort release files, SHA-256 checksums, zero-label, and lineage hashes."""
    cohort_dir = Path(cohort_dir)
    assert_no_test_perimeter(cohort_dir)
    manifest_path = cohort_dir / "cohort_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"cohort_manifest.json not found in {cohort_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_rows", -1) != 0:
        raise ValueError(f"SAFE-01 Violation: cohort manifest test_rows={manifest.get('test_rows')}")
    hashes = manifest.get("hashes", {})
    checks = (
        ("source_lock_sha256", expected_source_lock_sha256),
        ("split_map_sha256", expected_split_map_sha256),
        ("pit_policy_hash", expected_pit_policy_hash),
        ("tabular_formula_hash", expected_tabular_formula_hash),
        ("p2_formula_hash", expected_p2_formula_hash),
    )
    for key, exp in checks:
        if exp is not None and hashes.get(key) != exp:
            raise ValueError(f"Cohort lineage mismatch on '{key}': expected {exp}, got {hashes.get(key)}")

    for fname, meta in manifest.get("files", {}).items():
        fp = cohort_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing cohort file listed in manifest: {fp}")
        assert_no_forbidden_label_columns_in_parquet(fp)
        actual_sha = compute_file_sha256(fp)
        if actual_sha != meta.get("sha256"):
            raise ValueError(f"SHA-256 mismatch on '{fp}': expected {meta.get('sha256')}, got {actual_sha}")
    return manifest


def write_extract_manifest(
    extract_dir: Path,
    *,
    release_id: str,
    source_lock_sha256: str,
    split_map_sha256: str,
    pit_policy_hash: str,
    e08_formula_hash: str,
    applprev_formula_hash: str | None,
    included_extracts: Sequence[str],
    expected_static_rows: int,
    diagnostics: Mapping[str, Any],
) -> Path:
    """Persist `extract_manifest.json` + `extract_diagnostics.json` for P1.4 representation extracts."""
    extract_dir = Path(extract_dir)
    assert_no_test_perimeter(extract_dir)
    files_meta: dict[str, dict[str, Any]] = {}
    for stem in included_extracts:
        fp = extract_dir / f"{stem}.parquet"
        if not fp.is_file():
            raise FileNotFoundError(f"Expected extract parquet missing: {fp}")
        assert_no_forbidden_label_columns_in_parquet(fp)
        nrows = pq.ParquetFile(fp).metadata.num_rows
        if stem == "e08_static" and nrows != expected_static_rows:
            raise ValueError(f"{fp.name}: row count {nrows} != expected {expected_static_rows}")
        files_meta[fp.name] = {
            "sha256": compute_file_sha256(fp),
            "rows": int(nrows),
            "size_bytes": fp.stat().st_size,
        }

    diag_path = extract_dir / "extract_diagnostics.json"
    diag_path.write_text(json.dumps(diagnostics, indent=2, default=str) + "\n", encoding="utf-8")
    diag_sha = compute_file_sha256(diag_path)

    file_hashes_digest = hashlib.sha256(
        json.dumps({k: v["sha256"] for k, v in sorted(files_meta.items())}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = {
        "schema_version": "P1.4-extracts-v1",
        "release_id": release_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_rows": 0,
        "expected_static_rows": int(expected_static_rows),
        "included_extracts": list(included_extracts),
        "hashes": {
            "source_lock_sha256": source_lock_sha256,
            "split_map_sha256": split_map_sha256,
            "pit_policy_hash": pit_policy_hash,
            "e08_formula_hash": e08_formula_hash,
            "applprev_formula_hash": applprev_formula_hash,
            "diagnostics_sha256": diag_sha,
            "payload_digest_sha256": file_hashes_digest,
        },
        "files": files_meta,
    }
    manifest_path = extract_dir / "extract_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def load_and_verify_extract_diagnostics(
    extract_dir: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Load `extract_diagnostics.json` attached to a release and verify consistency against `manifest`."""
    extract_dir = Path(extract_dir)
    diag_path = extract_dir / "extract_diagnostics.json"
    if not diag_path.is_file():
        raise FileNotFoundError(f"extract_diagnostics.json not found in {extract_dir}")

    expected_diag_sha = manifest.get("hashes", {}).get("diagnostics_sha256")
    if expected_diag_sha is not None:
        actual_diag_sha = compute_file_sha256(diag_path)
        if actual_diag_sha != expected_diag_sha:
            raise ValueError(
                f"SHA-256 mismatch on '{diag_path}': expected {expected_diag_sha}, got {actual_diag_sha}"
            )

    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    if "e08" not in diag or "applprev" not in diag:
        raise ValueError(f"extract_diagnostics.json missing 'e08' or 'applprev' blocks: {list(diag.keys())}")

    files_meta = manifest.get("files", {})
    e08_diag = diag["e08"]
    prev_diag = diag["applprev"]

    if "e08_static.parquet" in files_meta:
        m_rows = int(files_meta["e08_static.parquet"]["rows"])
        d_rows = int(e08_diag.get("e08_static_rows", -1))
        if m_rows != d_rows:
            raise ValueError(f"Diagnostics/manifest mismatch for e08_static rows: {d_rows} vs {m_rows}")
    if "cba_contract_t0.parquet" in files_meta:
        m_rows = int(files_meta["cba_contract_t0.parquet"]["rows"])
        d_rows = int(e08_diag.get("cba_contract_rows", -1))
        if m_rows != d_rows:
            raise ValueError(f"Diagnostics/manifest mismatch for cba_contract_t0 rows: {d_rows} vs {m_rows}")
    if "applprev_t0.parquet" in files_meta:
        m_rows = int(files_meta["applprev_t0.parquet"]["rows"])
        d_rows = int(prev_diag.get("audit", {}).get("n_events", -1))
        if m_rows != d_rows:
            raise ValueError(f"Diagnostics/manifest mismatch for applprev_t0 rows: {d_rows} vs {m_rows}")
    return diag


def verify_extract_manifest(
    extract_dir: Path,
    *,
    expected_source_lock_sha256: str | None = None,
    expected_split_map_sha256: str | None = None,
    expected_pit_policy_hash: str | None = None,
    expected_e08_formula_hash: str | None = None,
    expected_applprev_formula_hash: str | None = None,
    required_files: Sequence[str] = (),
    require_diagnostics: bool = False,
) -> dict[str, Any]:
    """Fail-closed verification of P1.4 extract release files, SHA-256, zero-label, and lineage."""
    extract_dir = Path(extract_dir)
    assert_no_test_perimeter(extract_dir)
    manifest_path = extract_dir / "extract_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"extract_manifest.json not found in {extract_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_rows", -1) != 0:
        raise ValueError(f"SAFE-01 Violation: extract manifest test_rows={manifest.get('test_rows')}")
    hashes = manifest.get("hashes", {})
    checks = (
        ("source_lock_sha256", expected_source_lock_sha256),
        ("split_map_sha256", expected_split_map_sha256),
        ("pit_policy_hash", expected_pit_policy_hash),
        ("e08_formula_hash", expected_e08_formula_hash),
        ("applprev_formula_hash", expected_applprev_formula_hash),
    )
    for key, exp in checks:
        if exp is not None and hashes.get(key) != exp:
            raise ValueError(f"Extract lineage mismatch on '{key}': expected {exp}, got {hashes.get(key)}")

    files_meta = manifest.get("files", {})
    for req in required_files:
        if req not in files_meta:
            raise FileNotFoundError(f"Required extract file '{req}' missing from extract_manifest.json")
    for fname, meta in files_meta.items():
        fp = extract_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing extract file listed in manifest: {fp}")
        assert_no_forbidden_label_columns_in_parquet(fp)
        actual_sha = compute_file_sha256(fp)
        if actual_sha != meta.get("sha256"):
            raise ValueError(f"SHA-256 mismatch on '{fp}': expected {meta.get('sha256')}, got {actual_sha}")
    if require_diagnostics or hashes.get("diagnostics_sha256") is not None:
        load_and_verify_extract_diagnostics(extract_dir, manifest)
    return manifest


def verify_extract_integrity_and_ordering(
    con: duckdb.DuckDBPyConnection,
    extract_dir: Path,
    *,
    k_max: int = 20,
    n_partitions: int = 8,
    expected_static_rows: int | None = None,
    fail_on_error: bool = True,
) -> dict[str, Any]:
    """Verify unique keys, K_MAX node conservation, and explicit partition/global ordering contracts.

    Contract:
    - `e08_static.parquet`: `case_id` non-null & unique, globally sorted ascending by `case_id`.
    - `cba_contract_t0.parquet`: `(case_id, rn)` non-null & unique, `1 <= rn <= k_max`,
      per-case row count == `LEAST(e08_static.total_nodes, k_max)`, sorted `(case_id, rn)`
      within each contiguous `MOD(case_id, n_partitions)` partition (global sort is NOT required;
      consumers MUST index/join on `(case_id, rn)`).
    - `applprev_t0.parquet`: `(case_id, num_group1)` & `(case_id, cdays, num_group1)` non-null & unique,
      globally sorted ascending by `(case_id, cdays, num_group1)`.
    """
    extract_dir = Path(extract_dir)
    static_sql = sql_quote(extract_dir / "e08_static.parquet")
    cba_sql = sql_quote(extract_dir / "cba_contract_t0.parquet")
    prev_sql = sql_quote(extract_dir / "applprev_t0.parquet")

    st_row = con.execute(
        f"""
        WITH x AS (
            SELECT case_id, LAG(case_id) OVER () AS prev_id
            FROM read_parquet({static_sql})
        )
        SELECT COUNT(*) AS rows,
               COUNT(DISTINCT case_id) AS distinct_cases,
               COUNT(*) FILTER (WHERE case_id IS NULL) AS null_keys,
               COUNT(*) FILTER (WHERE prev_id IS NOT NULL AND case_id <= prev_id) AS order_violations
        FROM x
        """
    ).fetchone()
    st_rows, st_dist, st_nulls, st_ord_viol = (int(v) for v in st_row)
    st_dups = st_rows - st_dist
    if expected_static_rows is not None and st_rows != expected_static_rows:
        st_count_ok = False
    else:
        st_count_ok = True

    cba_row = con.execute(
        f"""
        WITH raw AS (
            SELECT case_id, rn,
                   MOD(case_id, {int(n_partitions)}) AS part,
                   LAG(case_id) OVER () AS prev_id,
                   LAG(rn) OVER () AS prev_rn,
                   LAG(MOD(case_id, {int(n_partitions)})) OVER () AS prev_part
            FROM read_parquet({cba_sql})
        ),
        uniq AS (
            SELECT COUNT(*) AS total_rows,
                   COUNT(*) FILTER (WHERE case_id IS NULL OR rn IS NULL) AS null_keys,
                   COUNT(*) FILTER (WHERE rn < 1 OR rn > {int(k_max)}) AS invalid_rn_range,
                   COUNT(*) FILTER (WHERE prev_part IS NOT NULL AND part = prev_part AND (case_id < prev_id OR (case_id = prev_id AND rn <= prev_rn))) AS within_part_order_violations,
                   COUNT(*) FILTER (WHERE prev_part IS NOT NULL AND part <> prev_part) AS partition_transitions
            FROM raw
        ),
        grp AS (
            SELECT COUNT(*) AS distinct_pairs
            FROM (SELECT DISTINCT case_id, rn FROM read_parquet({cba_sql}))
        ),
        cons AS (
            WITH cnt AS (
                SELECT case_id, COUNT(*) AS n_nodes
                FROM read_parquet({cba_sql})
                GROUP BY case_id
            )
            SELECT COUNT(*) AS conservation_mismatches
            FROM read_parquet({static_sql}) s
            FULL OUTER JOIN cnt c ON s.case_id = c.case_id
            WHERE s.case_id IS NULL
               OR COALESCE(c.n_nodes, 0) <> LEAST(s.total_nodes, {int(k_max)})
        )
        SELECT u.total_rows, g.distinct_pairs, u.null_keys, u.invalid_rn_range,
               u.within_part_order_violations, u.partition_transitions, cons.conservation_mismatches
        FROM uniq u, grp g, cons
        """
    ).fetchone()
    cba_rows, cba_dist, cba_nulls, cba_rn_bad, cba_ord_viol, cba_breaks, cba_cons_bad = (int(v) for v in cba_row)
    cba_dups = cba_rows - cba_dist

    prev_row = con.execute(
        f"""
        WITH x AS (
            SELECT case_id, cdays, num_group1,
                   LAG(case_id) OVER () AS prev_id,
                   LAG(cdays) OVER () AS prev_c,
                   LAG(num_group1) OVER () AS prev_ng
            FROM read_parquet({prev_sql})
        )
        SELECT COUNT(*) AS total_rows,
               COUNT(*) FILTER (WHERE case_id IS NULL OR cdays IS NULL OR num_group1 IS NULL) AS null_keys,
               (SELECT COUNT(*) FROM (SELECT DISTINCT case_id, num_group1 FROM read_parquet({prev_sql}))) AS distinct_case_ng,
               (SELECT COUNT(*) FROM (SELECT DISTINCT case_id, cdays, num_group1 FROM read_parquet({prev_sql}))) AS distinct_case_cdays_ng,
               COUNT(*) FILTER (
                   WHERE prev_id IS NOT NULL AND (
                       case_id < prev_id
                       OR (case_id = prev_id AND cdays < prev_c)
                       OR (case_id = prev_id AND cdays = prev_c AND num_group1 <= prev_ng)
                   )
               ) AS global_order_violations
        FROM x
        """
    ).fetchone()
    prev_rows, prev_nulls, prev_dist_ng, prev_dist_tri, prev_ord_viol = (int(v) for v in prev_row)
    prev_dups_ng = prev_rows - prev_dist_ng
    prev_dups_tri = prev_rows - prev_dist_tri

    passed = (
        st_count_ok
        and st_nulls == 0
        and st_dups == 0
        and st_ord_viol == 0
        and cba_nulls == 0
        and cba_dups == 0
        and cba_rn_bad == 0
        and cba_ord_viol == 0
        and cba_cons_bad == 0
        and prev_nulls == 0
        and prev_dups_ng == 0
        and prev_dups_tri == 0
        and prev_ord_viol == 0
    )

    report: dict[str, Any] = {
        "passed": passed,
        "e08_static": {
            "rows": st_rows,
            "null_keys": st_nulls,
            "duplicate_case_ids": st_dups,
            "global_order_violations": st_ord_viol,
            "ordering_contract": "globally_sorted_by_case_id_asc",
        },
        "cba_contract_t0": {
            "rows": cba_rows,
            "null_keys": cba_nulls,
            "duplicate_case_rn": cba_dups,
            "invalid_rn_range": cba_rn_bad,
            "conservation_mismatches": cba_cons_bad,
            "within_partition_order_violations": cba_ord_viol,
            "partition_transitions": cba_breaks,
            "global_sort": False,
            "ordering_contract": f"sorted_(case_id,rn)_within_MOD(case_id,{n_partitions});consumers_must_join_on_(case_id,rn)",
        },
        "applprev_t0": {
            "rows": prev_rows,
            "null_keys": prev_nulls,
            "duplicate_case_num_group1": prev_dups_ng,
            "duplicate_case_cdays_num_group1": prev_dups_tri,
            "global_order_violations": prev_ord_viol,
            "ordering_contract": "globally_sorted_by_(case_id,cdays,num_group1)_asc",
        },
    }
    if fail_on_error and not passed:
        raise RuntimeError(f"Extract key/ordering integrity check FAILED: {report}")
    return report
