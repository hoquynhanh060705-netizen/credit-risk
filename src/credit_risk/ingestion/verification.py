"""Commit verification for Bronze ingestion batches."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import logging
from pathlib import Path
from typing import Any

from credit_risk.common.storage import get_resolver
from credit_risk.ingestion.discovery import TABLE_CATALOG, parse_source_filename
from credit_risk.ingestion.validation import (
    compute_file_sha256,
    compute_schema_fingerprint,
    validate_parquet_file,
)

logger = logging.getLogger(__name__)


class CommitState(str, Enum):
    """Lifecycle and verification states for Bronze ingestion batches."""

    COMMITTED = "COMMITTED"
    UNCOMMITTED = "UNCOMMITTED"
    CORRUPTED = "CORRUPTED"
    NOT_VERIFIED = "NOT_VERIFIED"


@dataclass(frozen=True)
class CommitVerificationResult:
    """Detailed result of verifying a Bronze ingestion batch commit."""

    state: CommitState
    batch_id: str
    manifest_path: Path | None
    marker_path: Path | None
    details: dict[str, Any]
    error: str | None = None

    @property
    def is_valid_committed(self) -> bool:
        return self.state == CommitState.COMMITTED


def verify_bronze_commit(
    batch_target: Path | str,
    bronze_dir: Path | str | None = None,
    metadata_dir: Path | str | None = None,
    check_payload_integrity: bool = True,
) -> CommitVerificationResult:
    """Verify the commit integrity of a Bronze ingestion batch.

    Verifies:
    1. Batch directory and manifest.json exist and are well-formed.
    2. _SUCCESS marker exists, matches manifest SHA256, and declares status SUCCESS.
    3. Manifest status is SUCCESS.
    4. All files recorded in manifest have status INGESTED or SKIPPED_IDENTICAL.
    5. Corresponding physical files exist in bronze layer.
    6. If check_payload_integrity=True, verify file SHA256 and Parquet data page integrity.

    Returns CommitVerificationResult with state:
    - COMMITTED: Fully valid, immutable, verified data and metadata.
    - UNCOMMITTED: Batch without SUCCESS marker, in-progress, dry-run, or failed cleanly.
    - CORRUPTED: Manifest/marker mismatch, missing files, corrupted parquet data or checksums.
    - NOT_VERIFIED: Batch does not exist or invalid invocation.
    """
    target = Path(batch_target)
    if target.is_dir() or target.suffix == ".json" or "/" in str(batch_target) or "\\" in str(batch_target):
        batch_dir = target if target.is_dir() else target.parent
        batch_id = batch_dir.name
    else:
        batch_id = str(batch_target)
        if metadata_dir is not None:
            batch_dir = Path(metadata_dir) / batch_id
        else:
            resolver = get_resolver()
            batch_dir = resolver.get_layer("metadata_manifests") / "bronze_ingestion" / batch_id

    if not batch_dir.exists():
        return CommitVerificationResult(
            state=CommitState.NOT_VERIFIED,
            batch_id=batch_id,
            manifest_path=None,
            marker_path=None,
            details={},
            error=f"Batch directory does not exist: {batch_dir}",
        )

    manifest_path = batch_dir / "manifest.json"
    marker_path = batch_dir / "_SUCCESS"

    if not manifest_path.exists():
        if marker_path.exists():
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=None,
                marker_path=marker_path,
                details={},
                error=f"Marker _SUCCESS exists but manifest.json is missing in {batch_dir}",
            )
        return CommitVerificationResult(
            state=CommitState.NOT_VERIFIED,
            batch_id=batch_id,
            manifest_path=None,
            marker_path=None,
            details={},
            error=f"manifest.json missing in {batch_dir}",
        )

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path if marker_path.exists() else None,
            details={},
            error=f"Malformed manifest.json: {type(exc).__name__}: {exc}",
        )

    has_marker = marker_path.exists()
    manifest_batch_id = manifest_data.get("batch_id")
    if manifest_batch_id and manifest_batch_id != batch_id:
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path if has_marker else None,
            details={"manifest_batch_id": manifest_batch_id, "expected_batch_id": batch_id},
            error=f"Batch ID mismatch in manifest: expected '{batch_id}', got '{manifest_batch_id}'",
        )

    manifest_status = manifest_data.get("status")

    # If no marker exists
    if not has_marker:
        return CommitVerificationResult(
            state=CommitState.UNCOMMITTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=None,
            details={"manifest_status": manifest_status},
            error=f"Batch is uncommitted: _SUCCESS marker missing (status={manifest_status})",
        )

    # Marker exists: read and verify marker
    try:
        marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details={"manifest_status": manifest_status},
            error=f"Malformed _SUCCESS marker: {type(exc).__name__}: {exc}",
        )

    marker_batch_id = marker_data.get("batch_id")
    if marker_batch_id and marker_batch_id != batch_id:
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details={"marker_batch_id": marker_batch_id, "expected_batch_id": batch_id},
            error=f"Batch ID mismatch in _SUCCESS marker: expected '{batch_id}', got '{marker_batch_id}'",
        )

    if manifest_status != "SUCCESS":
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details={"manifest_status": manifest_status, "marker_status": marker_data.get("status")},
            error=f"Conflict: _SUCCESS marker present but manifest status is '{manifest_status}'",
        )

    if marker_data.get("status") != "SUCCESS":
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details=marker_data,
            error=f"Marker declares non-success status: '{marker_data.get('status')}'",
        )

    actual_manifest_sha = compute_file_sha256(manifest_path)
    expected_manifest_sha = marker_data.get("manifest_sha256")
    if actual_manifest_sha != expected_manifest_sha:
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details={"actual_manifest_sha": actual_manifest_sha, "expected_manifest_sha": expected_manifest_sha},
            error=f"manifest_sha256 mismatch in _SUCCESS marker: expected {expected_manifest_sha}, computed {actual_manifest_sha}",
        )

    # Check file inventory
    files = manifest_data.get("files", {})
    if not files:
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details={"files_count": 0},
            error="Manifest declares 0 files in SUCCESS batch",
        )

    recorded_total_files = manifest_data.get("total_files")
    if recorded_total_files is not None and recorded_total_files != len(files):
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details={"recorded_total_files": recorded_total_files, "actual_files_count": len(files)},
            error=f"File count mismatch in manifest: recorded {recorded_total_files}, files dict has {len(files)}",
        )

    files_verified = marker_data.get("files_verified")
    if files_verified is not None and files_verified != len(files):
        return CommitVerificationResult(
            state=CommitState.CORRUPTED,
            batch_id=batch_id,
            manifest_path=manifest_path,
            marker_path=marker_path,
            details={"marker_files_verified": files_verified, "actual_files_count": len(files)},
            error=f"Files verified count mismatch in _SUCCESS marker: recorded {files_verified}, manifest has {len(files)}",
        )

    resolved_bronze_dir = (
        Path(bronze_dir).resolve()
        if bronze_dir is not None
        else get_resolver().get_layer("bronze")
    )

    verified_files = 0
    for filename, finfo in files.items():
        file_status = finfo.get("status")
        if file_status not in ("INGESTED", "SKIPPED_IDENTICAL"):
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=manifest_path,
                marker_path=marker_path,
                details={"file": filename, "status": file_status},
                error=f"Committed manifest contains uningested file '{filename}' with status '{file_status}'",
            )

        # Physical file location
        # Check bronze_path or dest filename
        dest_filename = finfo.get("destination_filename") or Path(finfo.get("bronze_path", filename)).name
        physical_file = resolved_bronze_dir / dest_filename
        if not physical_file.exists():
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=manifest_path,
                marker_path=marker_path,
                details={"missing_file": str(physical_file)},
                error=f"Committed file missing from Bronze layer: {physical_file}",
            )

        # F01: Reconcile manifest with independent source catalog / schema contract
        catalog_info = parse_source_filename(dest_filename)
        if catalog_info is None:
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=manifest_path,
                marker_path=marker_path,
                details={"file": dest_filename},
                error=f"Semantic violation: Destination '{dest_filename}' is not a recognized canonical table in catalog",
            )

        # 1. Semantic metadata checks: source_table, split, depth, partition
        if finfo.get("source_table") != catalog_info.table_name:
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=manifest_path,
                marker_path=marker_path,
                details={"file": dest_filename, "manifest_table": finfo.get("source_table"), "expected_table": catalog_info.table_name},
                error=f"Semantic mismatch in manifest for '{dest_filename}': source_table is '{finfo.get('source_table')}', expected '{catalog_info.table_name}'",
            )

        if finfo.get("split") != catalog_info.split:
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=manifest_path,
                marker_path=marker_path,
                details={"file": dest_filename, "manifest_split": finfo.get("split"), "expected_split": catalog_info.split},
                error=f"Semantic mismatch in manifest for '{dest_filename}': split is '{finfo.get('split')}', expected '{catalog_info.split}'",
            )

        if finfo.get("depth") != catalog_info.depth:
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=manifest_path,
                marker_path=marker_path,
                details={"file": dest_filename, "manifest_depth": finfo.get("depth"), "expected_depth": catalog_info.depth},
                error=f"Semantic mismatch in manifest for '{dest_filename}': depth is '{finfo.get('depth')}', expected '{catalog_info.depth}'",
            )

        if finfo.get("partition") != catalog_info.partition:
            return CommitVerificationResult(
                state=CommitState.CORRUPTED,
                batch_id=batch_id,
                manifest_path=manifest_path,
                marker_path=marker_path,
                details={"file": dest_filename, "manifest_partition": finfo.get("partition"), "expected_partition": catalog_info.partition},
                error=f"Semantic mismatch in manifest for '{dest_filename}': partition is '{finfo.get('partition')}', expected '{catalog_info.partition}'",
            )

        # 2. Check declared schema in manifest against catalog contract
        declared_schema = finfo.get("schema")
        if declared_schema is not None:
            if not isinstance(declared_schema, list) or len(declared_schema) == 0:
                return CommitVerificationResult(
                    state=CommitState.CORRUPTED,
                    batch_id=batch_id,
                    manifest_path=manifest_path,
                    marker_path=marker_path,
                    details={"file": dest_filename, "declared_schema": declared_schema},
                    error=f"Declared schema in manifest for '{dest_filename}' is empty or invalid",
                )
            declared_cols = {col[0]: str(col[1]).lower() for col in declared_schema}
            for req_key in catalog_info.required_keys:
                if req_key not in declared_cols:
                    return CommitVerificationResult(
                        state=CommitState.CORRUPTED,
                        batch_id=batch_id,
                        manifest_path=manifest_path,
                        marker_path=marker_path,
                        details={"file": dest_filename, "missing_key": req_key},
                        error=f"Declared schema in manifest for '{dest_filename}' is missing required key '{req_key}'",
                    )
            if "case_id" in declared_cols:
                t = declared_cols["case_id"]
                if not (t.startswith("int") or t.startswith("uint")):
                    return CommitVerificationResult(
                        state=CommitState.CORRUPTED,
                        batch_id=batch_id,
                        manifest_path=manifest_path,
                        marker_path=marker_path,
                        details={"file": dest_filename, "case_id_type": t},
                        error=f"Declared schema violation in manifest for '{dest_filename}': 'case_id' must be integer, got {t}",
                    )
            if catalog_info.table_name == "base":
                if "date_decision" not in declared_cols:
                    return CommitVerificationResult(
                        state=CommitState.CORRUPTED,
                        batch_id=batch_id,
                        manifest_path=manifest_path,
                        marker_path=marker_path,
                        details={"file": dest_filename},
                        error=f"Declared schema violation in manifest for base table '{dest_filename}': 'date_decision' is required",
                    )
                if catalog_info.split == "train":
                    if "target" not in declared_cols:
                        return CommitVerificationResult(
                            state=CommitState.CORRUPTED,
                            batch_id=batch_id,
                            manifest_path=manifest_path,
                            marker_path=marker_path,
                            details={"file": dest_filename},
                            error=f"Declared schema violation in manifest for train_base '{dest_filename}': 'target' is required",
                        )
                    tt = declared_cols["target"]
                    if not (tt.startswith("int") or tt.startswith("uint")):
                        return CommitVerificationResult(
                            state=CommitState.CORRUPTED,
                            batch_id=batch_id,
                            manifest_path=manifest_path,
                            marker_path=marker_path,
                            details={"file": dest_filename, "target_type": tt},
                            error=f"Declared schema violation in manifest for train_base '{dest_filename}': 'target' must be integer, got {tt}",
                        )

        if check_payload_integrity:
            expected_sha = finfo.get("sha256")
            actual_sha = compute_file_sha256(physical_file)
            if actual_sha != expected_sha:
                return CommitVerificationResult(
                    state=CommitState.CORRUPTED,
                    batch_id=batch_id,
                    manifest_path=manifest_path,
                    marker_path=marker_path,
                    details={"file": dest_filename, "expected_sha": expected_sha, "actual_sha": actual_sha},
                    error=f"Checksum mismatch for '{dest_filename}': expected {expected_sha}, found {actual_sha}",
                )

            # Check Parquet data integrity with independent catalog_info
            v_res = validate_parquet_file(
                physical_file,
                expected_info=catalog_info,
                verify_data_pages=True,
                expected_schema=finfo.get("schema"),
            )
            if not v_res.is_valid:
                return CommitVerificationResult(
                    state=CommitState.CORRUPTED,
                    batch_id=batch_id,
                    manifest_path=manifest_path,
                    marker_path=marker_path,
                    details={"file": dest_filename, "parquet_error": v_res.error},
                    error=f"Parquet corruption or contract violation in '{dest_filename}': {v_res.error}",
                )

            # Reconcile declared schema against actual Parquet schema
            if declared_schema is not None:
                manifest_schema_pairs = [(c[0], str(c[1])) for c in declared_schema]
                manifest_fp = compute_schema_fingerprint(manifest_schema_pairs)
                if manifest_fp != v_res.schema_fingerprint:
                    return CommitVerificationResult(
                        state=CommitState.CORRUPTED,
                        batch_id=batch_id,
                        manifest_path=manifest_path,
                        marker_path=marker_path,
                        details={"file": dest_filename, "manifest_fp": manifest_fp, "actual_fp": v_res.schema_fingerprint},
                        error=f"Declared schema in manifest does not match actual Parquet schema for '{dest_filename}'",
                    )

            expected_row_count = finfo.get("row_count")
            if expected_row_count is not None and v_res.num_rows != expected_row_count:
                return CommitVerificationResult(
                    state=CommitState.CORRUPTED,
                    batch_id=batch_id,
                    manifest_path=manifest_path,
                    marker_path=marker_path,
                    details={"file": dest_filename, "expected_row_count": expected_row_count, "actual_rows": v_res.num_rows},
                    error=f"Row count mismatch in manifest for '{dest_filename}': recorded {expected_row_count}, actual {v_res.num_rows}",
                )

            expected_fp = finfo.get("schema_fingerprint")
            if expected_fp and v_res.schema_fingerprint != expected_fp:
                return CommitVerificationResult(
                    state=CommitState.CORRUPTED,
                    batch_id=batch_id,
                    manifest_path=manifest_path,
                    marker_path=marker_path,
                    details={"file": dest_filename, "expected_fingerprint": expected_fp, "actual_fingerprint": v_res.schema_fingerprint},
                    error=f"Schema fingerprint mismatch in manifest for '{dest_filename}': recorded {expected_fp}, actual {v_res.schema_fingerprint}",
                )

        verified_files += 1

    if check_payload_integrity:
        recorded_total_rows = manifest_data.get("total_rows")
        if recorded_total_rows is not None:
            actual_total_rows = sum(f.get("row_count", 0) for f in files.values() if f.get("status") in ("INGESTED", "SKIPPED_IDENTICAL"))
            if recorded_total_rows != actual_total_rows:
                return CommitVerificationResult(
                    state=CommitState.CORRUPTED,
                    batch_id=batch_id,
                    manifest_path=manifest_path,
                    marker_path=marker_path,
                    details={"recorded_total_rows": recorded_total_rows, "actual_total_rows": actual_total_rows},
                    error=f"Batch total_rows mismatch in manifest: recorded {recorded_total_rows}, files sum to {actual_total_rows}",
                )


    return CommitVerificationResult(
        state=CommitState.COMMITTED,
        batch_id=batch_id,
        manifest_path=manifest_path,
        marker_path=marker_path,
        details={
            "files_verified": verified_files,
            "manifest_sha256": actual_manifest_sha,
            "ingestion_timestamp_utc": manifest_data.get("ingestion_timestamp_utc"),
        },
        error=None,
    )
