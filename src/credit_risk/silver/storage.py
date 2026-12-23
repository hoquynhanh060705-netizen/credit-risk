"""Centralized Storage Path Resolver and Safe Windows Atomic Publishing for Silver Layer.

Follows SPEC-SILVER-C2-V3 Section 4.2, Section 5.1, Section 5.2.
Guarantees:
- Strict path resolution for tables/, quarantine/, and diagnostics/
- Same-volume staging directory invariants (preventing cross-device copy hazards)
- Safe atomic publishing on Windows NTFS with DuckDB handle closure & retry backoff
"""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any
import uuid
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Constants for Directory & Partition Names
TABLES_DIR_NAME = "tables"
QUARANTINE_DIR_NAME = "quarantine"
DIAGNOSTICS_DIR_NAME = "diagnostics"
STAGING_DIR_NAME = "_staging"
BATCHES_DIR_NAME = "batches"

# Diagnostics File & Subdirectory Names
COL_ANOMALY_SUMMARY_FILE = "column_anomaly_summary.parquet"
ANOMALY_LEDGER_DIR_NAME = "anomaly_ledger"
KEY_INDEX_DIR_NAME = "key_index"
DUPLICATE_KEYS_DIR_NAME = "duplicate_keys"
PINNED_SPLIT_MAP_FILE = "pinned_case_split_map.parquet"

# Markers & Manifests
RELEASE_MANIFEST_FILE = "release_manifest.json"
BATCH_MANIFEST_FILE = "batch_manifest.json"
ACTIVE_RELEASE_POINTER_FILE = "active_release_train.json"
SUCCESS_WAVE_MARKER = "_SUCCESS_WAVE"
SUCCESS_PARTIAL_MARKER = "_SUCCESS_PARTIAL"
SUCCESS_FULL_RELEASE_MARKER = "_SUCCESS_FULL_RELEASE"


# =====================================================================
# Exception Classes
# =====================================================================

class SilverStorageError(Exception):
    """Base exception for all Silver storage and path resolution errors."""


class StoragePathError(SilverStorageError, ValueError):
    """Raised when an invalid storage path or path traversal is detected."""


class CrossVolumeStorageError(StoragePathError):
    """Raised when staging and target directories reside on different physical volumes."""


class WindowsFileLockError(SilverStorageError, PermissionError):
    """Raised when atomic rename fails after retries due to active Windows file locks."""


class BatchAlreadyCommittedError(SilverStorageError):
    """Raised when attempting to publish into an already committed immutable batch directory."""


class TableNotCommittedError(SilverStorageError):
    """Raised when a table path is queried without a batch_id and is not mapped in release_manifest."""


class ReleaseManifestNotFoundError(SilverStorageError):
    """Raised when release_manifest.json is missing for a committed release query."""


class PathTraversalSecurityError(StoragePathError):
    """Raised when a resolved path escapes the designated storage root."""


# =====================================================================
# Dataclasses
# =====================================================================

@dataclass(frozen=True)
class TableStoragePaths:
    """Encapsulates structured filesystem paths for a specific Silver table."""

    table_name: str
    accepted_dir: Path
    quarantine_dir: Path
    anomaly_ledger_file: Path
    key_index_file: Path | None = None
    parent_key_index_file: Path | None = None


@dataclass(frozen=True)
class BatchStoragePaths:
    """Encapsulates structured filesystem paths for an entire Silver Wave batch."""

    release_id: str
    batch_id: str
    batch_dir: Path
    tables_dir: Path
    quarantine_dir: Path
    diagnostics_dir: Path
    column_anomaly_summary_file: Path
    anomaly_ledger_dir: Path
    key_index_dir: Path
    duplicate_keys_dir: Path
    pinned_case_split_map_file: Path
    is_staging: bool = False


@dataclass(frozen=True)
class ReleaseStoragePaths:
    """Encapsulates root-level metadata and storage paths for a Silver Release."""

    release_id: str
    release_dir: Path
    staging_root_dir: Path
    batches_root_dir: Path
    metadata_release_dir: Path
    release_manifest_file: Path
    release_history_dir: Path
    active_release_pointer_file: Path
    full_marker_file: Path
    partial_marker_file: Path


# =====================================================================
# Helper Functions: Volume & Ancestor Checks
# =====================================================================

def _get_existing_ancestor(path: Path) -> Path:
    """Traverses upward until an existing directory is found on disk."""
    current = path.resolve()
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def _clean_drive(drive_str: str) -> str:
    r"""Strips Windows extended path prefixes (\\?\ and \\?\UNC\) and normalizes drive or share.

    Ensures consistent volume comparison regardless of whether a path was resolved
    via Windows NT handle API (which prepends extended prefixes) or lexical normalization.
    """
    d = drive_str.strip().replace("/", "\\")
    if d.upper().startswith("\\\\?\\UNC\\"):
        d = "\\\\" + d[8:]
    elif d.startswith("\\\\?\\"):
        d = d[4:]
    return d.upper()


def _strip_extended_prefix(path: Path | str) -> Path:
    r"""Strips Windows extended prefixes (\\?\ and \\?\UNC\) from a full filesystem path."""
    s = str(path).strip().replace("/", "\\")
    if s.upper().startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + s[8:])
    elif s.startswith("\\\\?\\"):
        return Path(s[4:])
    return Path(s)


def verify_same_volume(path_a: Path | str, path_b: Path | str) -> bool:
    r"""Checks whether two paths reside on the same physical filesystem volume on Windows/NTFS.

    Handles Windows NT extended path prefixes (\\?\ and \\?\UNC\) transparently.
    Returns True if same volume, raises CrossVolumeStorageError if different.
    """
    anc_a = _get_existing_ancestor(Path(path_a))
    anc_b = _get_existing_ancestor(Path(path_b))

    # 1. Drive letter / UNC share comparison (prefix-clean and case-insensitive)
    drive_a = _clean_drive(anc_a.drive)
    drive_b = _clean_drive(anc_b.drive)
    if drive_a != drive_b:
        raise CrossVolumeStorageError(
            f"Cross-volume staging detected! Path A ('{path_a}') is on drive '{drive_a}' "
            f"while Path B ('{path_b}') is on drive '{drive_b}'. "
            "Staging and target must reside on the exact same physical volume for atomic rename."
        )

    # 2. Check root anchor / UNC share components if applicable
    if anc_a.is_absolute() and anc_b.is_absolute():
        parts_a = anc_a.parts
        parts_b = anc_b.parts
        if parts_a and parts_b:
            root_a = _clean_drive(parts_a[0]).rstrip("\\")
            root_b = _clean_drive(parts_b[0]).rstrip("\\")
            if root_a != root_b:
                raise CrossVolumeStorageError(
                    f"UNC share mismatch: '{parts_a[0]}' vs '{parts_b[0]}'."
                )

    # 3. Check OS stat st_dev identifier if available
    try:
        dev_a = os.stat(anc_a).st_dev
        dev_b = os.stat(anc_b).st_dev
        if dev_a != dev_b:
            raise CrossVolumeStorageError(
                f"Device ID mismatch between '{anc_a}' (dev={dev_a}) and '{anc_b}' (dev={dev_b})."
            )
    except OSError:
        pass  # Fall back to drive letter match

    return True


_TEST_HARNESS_ISOLATED_ROOT: Path | None = None
_EXPLICIT_TEST_ROOTS: set[Path] = set()


def register_test_root(path: Path | str) -> None:
    """Compatibility stub. Caller registration cannot grant mock authority to non-temp roots."""
    pass


def unregister_test_root(path: Path | str) -> None:
    """Compatibility stub."""
    pass


def is_isolated_test_context(path: Path | str | None = None) -> bool:
    r"""Determines whether a given path is strictly inside an isolated system temporary test root.

    Returns True IF AND ONLY IF:
    1. A concrete path is provided (path is not None).
    2. The canonical real path (resolving all symlinks and junctions) does NOT reside
       within any protected production data root OR source code repository root.
    3. The canonical real path resides strictly within the authorized system temporary
       directory (tempfile.gettempdir(), e.g. AppData\Local\Temp or /tmp).

    Note: Caller registration, environment variables (CREDIT_RISK_TEST_ROOT,
    CREDIT_RISK_TEST_MODE), and test runner presence (pytest in sys.modules) are strictly
    forbidden from conferring test authority to repository or production paths.
    """
    if path is None:
        return False

    try:
        p = Path(path).resolve()
    except Exception:
        return False

    # Check against strictly forbidden roots (production data root and source repository root)
    forbidden_roots: list[Path] = []
    try:
        from credit_risk.common.storage import PROJECT_ROOT, StorageResolver

        forbidden_roots.append(StorageResolver().data_root.resolve())
        forbidden_roots.append(PROJECT_ROOT.resolve())
    except Exception:
        pass

    for forbidden_root in forbidden_roots:
        try:
            if p == forbidden_root or p.is_relative_to(forbidden_root):
                return False
        except (ValueError, AttributeError):
            pass

    # Check authorized test root: strictly inside system temporary directory
    try:
        temp_dir = Path(tempfile.gettempdir()).resolve()
        if p == temp_dir or p.is_relative_to(temp_dir):
            return True
    except (ValueError, AttributeError):
        pass

    return False


# =====================================================================
# SilverStorageResolver Implementation
# =====================================================================

class SilverStorageResolver:
    """Resolves and manages physical storage paths for the Silver Medallion layer."""

    def __init__(
        self,
        base_dir: Path | str | None = None,
        metadata_dir: Path | str | None = None,
        temp_dir: Path | str | None = None,
        release_id: str | None = None,
    ) -> None:
        """Initialize the SilverStorageResolver.

        Args:
            base_dir: Optional explicit root directory for Silver layer or credit-risk-data root.
                      If base_dir ends with 02_silver/home_credit_2024, it is used directly.
                      Otherwise, 02_silver/home_credit_2024 is appended.
            metadata_dir: Optional explicit root for Silver manifests.
            temp_dir: Optional explicit root for DuckDB disk spill and runtime temporary files.
            release_id: Optional default silver_release_id.
        """
        if base_dir is not None:
            b_path = Path(base_dir).resolve()
            if b_path.name == "home_credit_2024" and b_path.parent.name == "02_silver":
                self._silver_root = b_path
                data_root = b_path.parent.parent
            else:
                self._silver_root = (b_path / "02_silver" / "home_credit_2024").resolve()
                data_root = b_path
        else:
            try:
                from credit_risk.common.storage import get_layer_path
                self._silver_root = get_layer_path("silver").resolve()
                data_root = self._silver_root.parent.parent
            except Exception:
                repo_root = Path(__file__).resolve().parents[3]
                data_root = (repo_root / "../credit-risk-data").resolve()
                self._silver_root = (data_root / "02_silver" / "home_credit_2024").resolve()

        if metadata_dir is not None:
            self._metadata_root = Path(metadata_dir).resolve()
        elif base_dir is not None:
            self._metadata_root = (data_root / "06_metadata" / "manifests" / "silver_releases").resolve()
        else:
            try:
                from credit_risk.common.storage import get_layer_path
                self._metadata_root = (get_layer_path("metadata_manifests") / "silver_releases").resolve()
            except Exception:
                self._metadata_root = (data_root / "06_metadata" / "manifests" / "silver_releases").resolve()

        if temp_dir is not None:
            self._temp_root = Path(temp_dir).resolve()
        elif base_dir is not None:
            self._temp_root = (data_root / "07_runtime" / "temp" / "silver_duckdb_spill").resolve()
        else:
            try:
                from credit_risk.common.storage import get_layer_path
                self._temp_root = (get_layer_path("runtime_temp") / "silver_duckdb_spill").resolve()
            except Exception:
                self._temp_root = (data_root / "07_runtime" / "temp" / "silver_duckdb_spill").resolve()

        self._data_root = data_root
        self.default_release_id = release_id

    @property
    def data_root(self) -> Path:
        """Absolute Path to the data root containing all medallion layers."""
        return self._data_root

    @property
    def silver_root(self) -> Path:
        """Absolute Path to the Silver data root."""
        return self._silver_root

    @property
    def metadata_root(self) -> Path:
        """Absolute Path to the Silver metadata root."""
        return self._metadata_root

    @property
    def temp_root(self) -> Path:
        """Absolute Path to runtime temporary / DuckDB spill root."""
        return self._temp_root

    def _check_traversal_str(self, val: str, name: str) -> None:
        """Reject relative path escaping or absolute path injections, as well as wildcard globs."""
        if any(c in val for c in ("*", "?", "[", "]")):
            raise StoragePathError(f"Wildcard characters are strictly prohibited in {name}: '{val}'.")
        if ".." in val or val.startswith(("/", "\\")):
            raise StoragePathError(f"Path traversal detected in {name}: '{val}'")
        p = Path(val)
        if p.is_absolute() or p.drive:
            raise StoragePathError(f"Absolute path not permitted for {name}: '{val}'")

    def _assert_safe_path(self, target: Path, boundary: Path) -> None:
        """Guards against directory traversal attacks."""
        norm_target = _strip_extended_prefix(target.resolve())
        norm_boundary = _strip_extended_prefix(boundary.resolve())
        try:
            norm_target.relative_to(norm_boundary)
        except ValueError:
            raise PathTraversalSecurityError(
                f"Path traversal detected! Resolved path '{target}' escapes root boundary '{boundary}'."
            )

    # -----------------------------------------------------------------
    # Path Resolution Methods
    # -----------------------------------------------------------------

    def get_release_dir(self, release_id: str | None = None) -> Path:
        """Get the root directory for a given silver_release_id."""
        rel_id = release_id or self.default_release_id
        if not rel_id:
            raise ValueError("release_id must be provided or default_release_id configured")
        self._check_traversal_str(rel_id, "release_id")
        target = (self._silver_root / "releases" / rel_id).resolve()
        self._assert_safe_path(target, self._silver_root)
        return target

    def get_metadata_release_dir(self, release_id: str | None = None) -> Path:
        """Get the metadata directory for a given silver_release_id."""
        rel_id = release_id or self.default_release_id
        if not rel_id:
            raise ValueError("release_id must be provided or default_release_id configured")
        self._check_traversal_str(rel_id, "release_id")
        target = (self._metadata_root / rel_id).resolve()
        self._assert_safe_path(target, self._metadata_root)
        return target

    def get_staging_dir(self, release_id: str, batch_id: str) -> Path:
        """Get the same-volume staging directory for a specific batch execution."""
        self._check_traversal_str(release_id, "release_id")
        self._check_traversal_str(batch_id, "batch_id")
        rel_dir = self.get_release_dir(release_id)
        staging = (rel_dir / STAGING_DIR_NAME / batch_id).resolve()
        self._assert_safe_path(staging, rel_dir)
        return staging

    def get_batch_dir(self, release_id: str, batch_id: str) -> Path:
        """Get the final committed immutable directory for a specific batch."""
        self._check_traversal_str(release_id, "release_id")
        self._check_traversal_str(batch_id, "batch_id")
        rel_dir = self.get_release_dir(release_id)
        batch_dir = (rel_dir / BATCHES_DIR_NAME / batch_id).resolve()
        self._assert_safe_path(batch_dir, rel_dir)
        return batch_dir

    def get_committed_batch_dir(self, release_id: str, batch_id: str) -> Path:
        """Alias for get_batch_dir."""
        return self.get_batch_dir(release_id, batch_id)

    def get_table_dir(
        self,
        release_id: str,
        table_name: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get directory containing accepted partitioned Parquet files for table_name."""
        self._check_traversal_str(table_name, "table_name")
        active_batch_id = batch_id or self._lookup_table_batch(release_id, table_name)
        base = (
            self.get_staging_dir(release_id, active_batch_id)
            if is_staging
            else self.get_batch_dir(release_id, active_batch_id)
        )
        target = (base / TABLES_DIR_NAME / table_name).resolve()
        self._assert_safe_path(target, self._silver_root)
        return target

    def get_quarantine_dir(
        self,
        release_id: str,
        table_name: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get directory containing quarantined partitioned Parquet files for table_name."""
        self._check_traversal_str(table_name, "table_name")
        active_batch_id = batch_id or self._lookup_table_batch(release_id, table_name)
        base = (
            self.get_staging_dir(release_id, active_batch_id)
            if is_staging
            else self.get_batch_dir(release_id, active_batch_id)
        )
        target = (base / QUARANTINE_DIR_NAME / table_name).resolve()
        self._assert_safe_path(target, self._silver_root)
        return target

    def get_diagnostics_dir(
        self,
        release_id: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get diagnostics directory for a batch or release."""
        if batch_id:
            base = (
                self.get_staging_dir(release_id, batch_id)
                if is_staging
                else self.get_batch_dir(release_id, batch_id)
            )
        else:
            base = self.get_release_dir(release_id)
        target = (base / DIAGNOSTICS_DIR_NAME).resolve()
        self._assert_safe_path(target, self._silver_root)
        return target

    def get_column_anomaly_summary_path(
        self,
        release_id: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get column anomaly summary Parquet path."""
        diag_dir = self.get_diagnostics_dir(release_id, batch_id=batch_id, is_staging=is_staging)
        return diag_dir / COL_ANOMALY_SUMMARY_FILE

    def get_anomaly_ledger_path(
        self,
        release_id: str,
        table_name: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get anomaly ledger Parquet path for a specific table."""
        self._check_traversal_str(table_name, "table_name")
        diag_dir = self.get_diagnostics_dir(release_id, batch_id=batch_id, is_staging=is_staging)
        return diag_dir / ANOMALY_LEDGER_DIR_NAME / f"{table_name}.parquet"

    def get_key_index_path(
        self,
        release_id: str,
        table_name: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get key index Parquet path for a specific table."""
        self._check_traversal_str(table_name, "table_name")
        diag_dir = self.get_diagnostics_dir(release_id, batch_id=batch_id, is_staging=is_staging)
        return diag_dir / KEY_INDEX_DIR_NAME / f"{table_name}_keys.parquet"

    def get_duplicate_keys_path(
        self,
        release_id: str,
        table_name: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get duplicate keys Parquet path for a specific table."""
        self._check_traversal_str(table_name, "table_name")
        diag_dir = self.get_diagnostics_dir(release_id, batch_id=batch_id, is_staging=is_staging)
        return diag_dir / DUPLICATE_KEYS_DIR_NAME / f"{table_name}_dup_keys.parquet"

    def get_pinned_case_split_map_path(
        self,
        release_id: str,
        batch_id: str | None = None,
        is_staging: bool = False,
    ) -> Path:
        """Get pinned case split map Parquet path."""
        diag_dir = self.get_diagnostics_dir(release_id, batch_id=batch_id, is_staging=is_staging)
        return diag_dir / PINNED_SPLIT_MAP_FILE

    def get_batch_paths(
        self,
        release_id: str,
        batch_id: str,
        is_staging: bool = False,
    ) -> BatchStoragePaths:
        """Returns all structured paths for a batch packaged in a BatchStoragePaths dataclass."""
        base = (
            self.get_staging_dir(release_id, batch_id)
            if is_staging
            else self.get_batch_dir(release_id, batch_id)
        )
        diag = base / DIAGNOSTICS_DIR_NAME
        return BatchStoragePaths(
            release_id=release_id,
            batch_id=batch_id,
            batch_dir=base,
            tables_dir=base / TABLES_DIR_NAME,
            quarantine_dir=base / QUARANTINE_DIR_NAME,
            diagnostics_dir=diag,
            column_anomaly_summary_file=diag / COL_ANOMALY_SUMMARY_FILE,
            anomaly_ledger_dir=diag / ANOMALY_LEDGER_DIR_NAME,
            key_index_dir=diag / KEY_INDEX_DIR_NAME,
            duplicate_keys_dir=diag / DUPLICATE_KEYS_DIR_NAME,
            pinned_case_split_map_file=diag / PINNED_SPLIT_MAP_FILE,
            is_staging=is_staging,
        )

    def get_release_paths(self, release_id: str) -> ReleaseStoragePaths:
        """Returns structured metadata and release root paths in a ReleaseStoragePaths dataclass."""
        rel_dir = self.get_release_dir(release_id)
        meta_dir = self.get_metadata_release_dir(release_id)
        return ReleaseStoragePaths(
            release_id=release_id,
            release_dir=rel_dir,
            staging_root_dir=rel_dir / STAGING_DIR_NAME,
            batches_root_dir=rel_dir / BATCHES_DIR_NAME,
            metadata_release_dir=meta_dir,
            release_manifest_file=meta_dir / RELEASE_MANIFEST_FILE,
            release_history_dir=meta_dir / "release_history",
            active_release_pointer_file=self._metadata_root / ACTIVE_RELEASE_POINTER_FILE,
            full_marker_file=meta_dir / SUCCESS_FULL_RELEASE_MARKER,
            partial_marker_file=meta_dir / SUCCESS_PARTIAL_MARKER,
        )

    def get_duckdb_spill_dir(self, batch_id: str) -> Path:
        """Get dedicated disk spill directory for DuckDB execution."""
        self._check_traversal_str(batch_id, "batch_id")
        spill_dir = (self._temp_root / batch_id).resolve()
        spill_dir.mkdir(parents=True, exist_ok=True)
        return spill_dir

    def verify_same_volume(self, path_a: Path | str, path_b: Path | str) -> bool:
        """Asserts path_a and path_b reside on the same filesystem volume."""
        return verify_same_volume(path_a, path_b)

    # -----------------------------------------------------------------
    # Safe Atomic Publishing Protocol on Windows
    # -----------------------------------------------------------------

    def atomic_publish_staging(
        self,
        staging_path: Path | str,
        target_path: Path | str,
        connections_to_close: list[Any] | None = None,
        max_retries: int = 10,
        initial_backoff_sec: float = 0.2,
        retry_delay_sec: float | None = None,
        backoff_factor: float = 1.5,
    ) -> None:
        """Atomically publishes a staging directory to its final committed destination on Windows.

        Protocol:
        1. Pre-validation: verify staging directory exists and is on the SAME physical volume.
        2. Explicitly closes all DuckDB connections passed in connections_to_close.
        3. Forces garbage collection via gc.collect() to release lingering C++ file handles.
        4. Guard against overwriting committed batches; safely moves aside uncommitted leftovers.
        5. Executes os.replace() with exponential backoff retry loop for transient Windows file locks.
        """
        staging = Path(staging_path).resolve()
        target = Path(target_path).resolve()

        if not staging.exists() or not staging.is_dir():
            raise FileNotFoundError(f"Staging directory does not exist or is not a directory: {staging}")

        # Step 1: Same-volume assertion gate
        verify_same_volume(staging, target)

        # Step 2: Explicitly close all active DuckDB connections
        if connections_to_close:
            for con in connections_to_close:
                if con is not None:
                    try:
                        con.close()
                    except Exception as exc:
                        logger.warning(f"Error closing connection prior to rename: {exc}")

        # Step 3: Force garbage collection to release OS handles
        gc.collect()

        # Step 4: Immutability check and target preparation
        target.parent.mkdir(parents=True, exist_ok=True)
        trash_dir: Path | None = None

        if target.exists():
            if (target / SUCCESS_WAVE_MARKER).exists():
                raise BatchAlreadyCommittedError(
                    f"Target batch directory '{target}' is already committed and immutable. "
                    "Overwriting a committed batch is strictly prohibited by SPEC-SILVER-C2-V3."
                )
            # Safely move uncommitted leftover directory to temporary trash on the same volume
            trash_dir = target.with_name(f"{target.name}.trash.{uuid.uuid4().hex[:8]}")
            try:
                os.replace(target, trash_dir)
            except Exception as exc:
                raise WindowsFileLockError(
                    f"Failed to clear leftover uncommitted directory '{target}': {exc}"
                ) from exc

        # Step 5: Atomic rename with exponential backoff retry loop
        delay = retry_delay_sec if retry_delay_sec is not None else initial_backoff_sec

        for attempt in range(1, max_retries + 1):
            try:
                gc.collect()
                os.replace(staging, target)
                logger.info(f"Successfully published staging '{staging.name}' to '{target.name}'")
                break
            except (PermissionError, OSError) as exc:
                if attempt == max_retries:
                    logger.error(
                        f"Atomic rename failed after {max_retries} attempts: {exc}. "
                        "Likely caused by lingering Windows file locks from external processes."
                    )
                    # Attempt rollback of trash folder if target was not replaced
                    if trash_dir and trash_dir.exists() and not target.exists():
                        try:
                            os.replace(trash_dir, target)
                        except Exception:
                            pass
                    raise WindowsFileLockError(
                        f"Failed to atomically rename '{staging}' -> '{target}' after {max_retries} attempts. "
                        f"Windows error: {exc}"
                    ) from exc

                time.sleep(delay)
                if retry_delay_sec is None:
                    delay *= backoff_factor

        # Step 6: Post-publish cleanup of temporary trash directory
        if trash_dir and trash_dir.exists():
            shutil.rmtree(trash_dir, ignore_errors=True)

    def clean_staging(self, staging_path: Path | str) -> None:
        """Removes the temporary staging directory for a failed or cancelled batch.

        Safety guard: clean_staging must NEVER delete committed batches/ directories.
        """
        p = Path(staging_path).resolve()
        if "batches" in p.parts or not (STAGING_DIR_NAME in p.parts or "_staging" in p.name):
            raise StoragePathError(
                f"Safety guard: clean_staging must NEVER delete committed batches or non-staging directories: {p}"
            )
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            logger.info(f"Cleaned up staging directory: {p}")

    def cleanup_staging(self, release_id: str, batch_id: str) -> None:
        """Removes the staging directory resolved for release_id and batch_id."""
        staging_dir = self.get_staging_dir(release_id, batch_id)
        self.clean_staging(staging_dir)

    def clean_spill(self, batch_id: str) -> None:
        """Removes the temporary DuckDB disk spill directory for a batch."""
        spill_dir = self.get_duckdb_spill_dir(batch_id)
        if spill_dir.exists():
            shutil.rmtree(spill_dir, ignore_errors=True)
            logger.info(f"Cleaned up DuckDB spill directory: {spill_dir}")

    def cleanup_spill(self, batch_id: str) -> None:
        """Alias for clean_spill."""
        self.clean_spill(batch_id)

    # -----------------------------------------------------------------
    # Internal Manifest Lookup
    # -----------------------------------------------------------------

    def _lookup_table_batch(self, release_id: str, table_name: str) -> str:
        """Looks up the committed batch_id for table_name from release_manifest.json."""
        manifest_path = self.get_metadata_release_dir(release_id) / RELEASE_MANIFEST_FILE
        if not manifest_path.exists():
            raise ReleaseManifestNotFoundError(
                f"Release manifest not found at '{manifest_path}'. "
                f"Cannot resolve batch_id for table '{table_name}' without manifest or explicit batch_id."
            )
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            table_map = manifest_data.get("table_to_batch_map", {})
            if table_name not in table_map or not table_map[table_name]:
                raise TableNotCommittedError(
                    f"Table '{table_name}' is not committed in release '{release_id}'."
                )
            return table_map[table_name]
        except Exception as exc:
            if isinstance(exc, (ReleaseManifestNotFoundError, TableNotCommittedError)):
                raise
            raise SilverStorageError(f"Error parsing release manifest '{manifest_path}': {exc}") from exc
