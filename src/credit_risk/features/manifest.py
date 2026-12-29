"""P1.3D: Atomic Release Staging, Cohort/Matrix Manifest Verification, and Rollback Helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence
import uuid

import pyarrow.parquet as pq

from credit_risk.features.sources import assert_no_test_perimeter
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
            "payload_digest_sha256": file_hashes_digest,
        },
        "files": files_meta,
    }
    diag_path = extract_dir / "extract_diagnostics.json"
    diag_path.write_text(json.dumps(diagnostics, indent=2, default=str) + "\n", encoding="utf-8")
    manifest_path = extract_dir / "extract_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def verify_extract_manifest(
    extract_dir: Path,
    *,
    expected_source_lock_sha256: str | None = None,
    expected_split_map_sha256: str | None = None,
    expected_pit_policy_hash: str | None = None,
    expected_e08_formula_hash: str | None = None,
    expected_applprev_formula_hash: str | None = None,
    required_files: Sequence[str] = (),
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
    return manifest
