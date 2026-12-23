"""Unit tests for Silver Layer Storage Resolver & Atomic Rename Protocol (Milestone 1).

Verifies SilverStorageResolver path generation, same-volume staging resolution,
and Windows safe atomic folder rename (with and without active DuckDB connections).
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch
import pytest

from credit_risk.silver.storage import (
    SilverStorageResolver,
    StoragePathError,
    WindowsFileLockError,
)

RELEASE_ID = "SREL_20261031T160000Z_train_v1"
BATCH_ID = "SBATCH_W1_20261031T160500Z_a1b2c3d4"


# -----------------------------------------------------------------------------
# 1. Path Generation & Structure Resolution
# -----------------------------------------------------------------------------

def test_resolver_root_and_release_paths(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Verify resolution of silver_root and release_dir."""
    expected_silver_root = silver_base_dir / "02_silver" / "home_credit_2024"
    assert silver_resolver.silver_root == expected_silver_root

    release_dir = silver_resolver.get_release_dir(RELEASE_ID)
    assert release_dir == expected_silver_root / "releases" / RELEASE_ID

    meta_release_dir = silver_resolver.get_metadata_release_dir(RELEASE_ID)
    expected_meta = silver_base_dir / "06_metadata" / "manifests" / "silver_releases" / RELEASE_ID
    assert meta_release_dir == expected_meta


def test_partitioned_paths_generation(silver_resolver: SilverStorageResolver):
    """Verify generation of staging, batch, tables, and quarantine directories."""
    staging_dir = silver_resolver.get_staging_dir(RELEASE_ID, BATCH_ID)
    assert "_staging" in staging_dir.parts
    assert staging_dir.name == BATCH_ID

    batch_dir = silver_resolver.get_batch_dir(RELEASE_ID, BATCH_ID)
    assert "batches" in batch_dir.parts
    assert batch_dir.name == BATCH_ID

    table_dir = silver_resolver.get_table_dir(RELEASE_ID, "base", batch_id=BATCH_ID)
    assert table_dir.parts[-2:] == ("tables", "base")

    quarantine_dir = silver_resolver.get_quarantine_dir(RELEASE_ID, "base", batch_id=BATCH_ID)
    assert quarantine_dir.parts[-2:] == ("quarantine", "base")


def test_diagnostics_subpaths_generation(silver_resolver: SilverStorageResolver):
    """Verify exact diagnostic file paths generated under diagnostics/."""
    diag_dir = silver_resolver.get_diagnostics_dir(RELEASE_ID, batch_id=BATCH_ID)
    assert diag_dir.name == "diagnostics"

    summary_path = silver_resolver.get_column_anomaly_summary_path(RELEASE_ID, batch_id=BATCH_ID)
    assert summary_path == diag_dir / "column_anomaly_summary.parquet"

    ledger_path = silver_resolver.get_anomaly_ledger_path(RELEASE_ID, "person_1", batch_id=BATCH_ID)
    assert ledger_path == diag_dir / "anomaly_ledger" / "person_1.parquet"

    key_index_path = silver_resolver.get_key_index_path(RELEASE_ID, "base", batch_id=BATCH_ID)
    assert key_index_path == diag_dir / "key_index" / "base_keys.parquet"

    dup_keys_path = silver_resolver.get_duplicate_keys_path(RELEASE_ID, "applprev_1", batch_id=BATCH_ID)
    assert dup_keys_path == diag_dir / "duplicate_keys" / "applprev_1_dup_keys.parquet"

    split_map_path = silver_resolver.get_pinned_case_split_map_path(RELEASE_ID, batch_id=BATCH_ID)
    assert split_map_path == diag_dir / "pinned_case_split_map.parquet"


def test_path_traversal_attack_prevention(silver_resolver: SilverStorageResolver):
    """Verify attempting directory traversal raises StoragePathError or ValueError."""
    with pytest.raises((StoragePathError, ValueError)):
        silver_resolver.get_table_dir(RELEASE_ID, "../../escape_dir")

    with pytest.raises((StoragePathError, ValueError)):
        silver_resolver.get_staging_dir("../../../root_escape", BATCH_ID)


# -----------------------------------------------------------------------------
# 2. Same-Volume Staging Resolution (R08)
# -----------------------------------------------------------------------------

def test_same_volume_staging_verification(silver_resolver: SilverStorageResolver):
    """Verify staging directory resides on the exact same physical volume as destination."""
    staging_dir = silver_resolver.get_staging_dir(RELEASE_ID, BATCH_ID)
    target_dir = silver_resolver.get_batch_dir(RELEASE_ID, BATCH_ID)

    # On Windows: drive letter must match
    assert staging_dir.drive == target_dir.drive
    assert silver_resolver.verify_same_volume(staging_dir, target_dir) is True


def test_cross_volume_detection_fails_closed(silver_resolver: SilverStorageResolver):
    """Verify cross-volume path combination is detected and rejected."""
    staging_dir = Path("C:/credit-risk-data/02_silver/releases/SREL_01/_staging/BATCH_01")
    fake_target_dir = Path("D:/credit-risk-data/02_silver/releases/SREL_01/batches/BATCH_01")

    with pytest.raises((StoragePathError, ValueError)):
        silver_resolver.verify_same_volume(staging_dir, fake_target_dir)


def test_clean_drive_helper_normalization():
    """Verify _clean_drive normalizes DOS drives, extended prefixes, and UNC shares."""
    from credit_risk.silver.storage import _clean_drive

    assert _clean_drive("C:") == "C:"
    assert _clean_drive("c:") == "C:"
    assert _clean_drive(r"\\?\C:") == "C:"
    assert _clean_drive(r"\\?\c:") == "C:"
    assert _clean_drive("//?/C:") == "C:"
    assert _clean_drive(r"\\server\share") == r"\\SERVER\SHARE"
    assert _clean_drive(r"\\?\UNC\server\share") == r"\\SERVER\SHARE"
    assert _clean_drive("//?/unc/server/share") == r"\\SERVER\SHARE"
    assert _clean_drive("") == ""
    assert _clean_drive("D:") == "D:"
    assert _clean_drive(r"\\?\D:") == "D:"


def test_verify_same_volume_handles_windows_extended_prefix(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verify same-volume check succeeds when one or both paths use Windows extended prefix (\\\\?\\).

    Windows path resolution can return '\\\\?\\C:\\path' for existing paths and 'C:\\path' for
    non-existing ancestors. Both represent the identical physical drive letter and must NOT
    raise CrossVolumeStorageError.
    """
    normal_path = silver_base_dir / "normal_dir"
    normal_path.mkdir(parents=True, exist_ok=True)

    drive_letter = normal_path.drive  # e.g. "C:" on Windows

    if drive_letter:
        # Windows environment test
        extended_path_str = f"\\\\?\\{normal_path}"
        normal_path_str = str(normal_path)

        # 1. Normal vs Extended
        assert silver_resolver.verify_same_volume(normal_path_str, extended_path_str) is True

        # 2. Extended vs Normal
        assert silver_resolver.verify_same_volume(extended_path_str, normal_path_str) is True

        # 3. Extended vs Extended
        extended_other_dir = f"\\\\?\\{silver_base_dir / 'other_dir'}"
        assert silver_resolver.verify_same_volume(extended_path_str, extended_other_dir) is True

        # 4. Cross-drive with extended prefix still fails closed
        other_drive = "D:" if drive_letter.upper() == "C:" else "C:"
        fake_cross_drive = f"\\\\?\\{other_drive}\\some_dir"
        with pytest.raises((StoragePathError, ValueError)):
            silver_resolver.verify_same_volume(extended_path_str, fake_cross_drive)
    else:
        # Non-Windows fallback (POSIX)
        assert silver_resolver.verify_same_volume(normal_path, silver_base_dir / "other") is True


def test_safe_path_boundary_with_extended_prefix(silver_resolver: SilverStorageResolver):
    """Verify _assert_safe_path handles mixed extended prefixes without false positives."""
    root = silver_resolver.silver_root
    safe_child = root / "releases" / "rel_01"

    # Both unprefixed
    silver_resolver._assert_safe_path(safe_child, root)

    # Prefix on target
    prefixed_child = Path(f"\\\\?\\{safe_child}")
    silver_resolver._assert_safe_path(prefixed_child, root)

    # Prefix on boundary
    prefixed_root = Path(f"\\\\?\\{root}")
    silver_resolver._assert_safe_path(safe_child, prefixed_root)


# -----------------------------------------------------------------------------
# 3. Windows Atomic Rename Protocol: Success When Handles Are Closed
# -----------------------------------------------------------------------------

def test_atomic_publish_staging_success(silver_resolver: SilverStorageResolver, parquet_factory):
    """Verify atomic folder publish succeeds when no connections or open handles exist."""
    staging_dir = silver_resolver.get_staging_dir(RELEASE_ID, BATCH_ID)
    target_dir = silver_resolver.get_batch_dir(RELEASE_ID, BATCH_ID)

    # Arrange: Create staging files
    part_file = staging_dir / "tables" / "base" / "part_0.parquet"
    parquet_factory(part_file, {"case_id": [1, 2, 3], "target": [0, 1, 0]})
    assert part_file.exists()

    # Act: Atomic publish
    silver_resolver.atomic_publish_staging(staging_dir, target_dir)

    # Assert: Target exists, staging is unlinked, files intact
    assert target_dir.exists()
    assert (target_dir / "tables" / "base" / "part_0.parquet").exists()
    assert not staging_dir.exists()


# -----------------------------------------------------------------------------
# 4. Windows Atomic Rename Protocol: File Locking & Handle Release
# -----------------------------------------------------------------------------

def test_atomic_publish_fails_and_recovers_when_file_locked(
    silver_resolver: SilverStorageResolver,
    parquet_factory,
):
    """Simulate Windows file locking: fail-closed with open handle, recover after handle closed."""
    staging_dir = silver_resolver.get_staging_dir(RELEASE_ID, BATCH_ID)
    target_dir = silver_resolver.get_batch_dir(RELEASE_ID, BATCH_ID)

    # Arrange: Write Parquet in staging
    part_file = staging_dir / "tables" / "base" / "part_0.parquet"
    parquet_factory(part_file, {"case_id": [10, 20], "date_decision": ["2019-01-01", "2019-01-02"]})

    # Lock the file by opening an active handle on Windows
    f_handle = open(part_file, "rb")
    try:
        # Act & Assert 1: Calling atomic publish while locked raises WindowsFileLockError / PermissionError
        with pytest.raises((WindowsFileLockError, PermissionError)):
            silver_resolver.atomic_publish_staging(staging_dir, target_dir)

        # Fail-closed check: staging intact, target not created
        assert staging_dir.exists()
        assert not target_dir.exists()
    finally:
        # Release the lock
        f_handle.close()

    # Act 2: Retry atomic publish now that lock is released
    silver_resolver.atomic_publish_staging(staging_dir, target_dir)

    # Assert 2: Successful rename
    assert target_dir.exists()
    assert not staging_dir.exists()


def test_atomic_publish_retries_transient_permission_error(
    silver_resolver: SilverStorageResolver,
    parquet_factory,
):
    """Verify atomic publish handles transient lock delays with retry logic."""
    staging_dir = silver_resolver.get_staging_dir(RELEASE_ID, BATCH_ID)
    target_dir = silver_resolver.get_batch_dir(RELEASE_ID, BATCH_ID)
    part_file = staging_dir / "tables" / "base" / "part_0.parquet"
    parquet_factory(part_file, {"case_id": [1]})

    original_replace = os.replace
    calls = 0

    def mock_replace(src, dst):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError(13, "Access is denied (transient mock)")
        return original_replace(src, dst)

    with patch("os.replace", side_effect=mock_replace):
        silver_resolver.atomic_publish_staging(staging_dir, target_dir, max_retries=4, retry_delay_sec=0.01)

    assert calls == 3
    assert target_dir.exists()


# -----------------------------------------------------------------------------
# 5. Cleanup Protocol for Staging and Spill Directories
# -----------------------------------------------------------------------------

def test_clean_staging_removes_staging_directory(silver_resolver: SilverStorageResolver):
    """Verify clean_staging completely removes uncommitted staging directory."""
    staging_dir = silver_resolver.get_staging_dir(RELEASE_ID, BATCH_ID)
    dummy_file = staging_dir / "temp.txt"
    dummy_file.parent.mkdir(parents=True, exist_ok=True)
    dummy_file.write_text("temporary staging content", encoding="utf-8")

    assert staging_dir.exists()
    silver_resolver.clean_staging(staging_dir)
    assert not staging_dir.exists()


def test_clean_staging_refuses_to_delete_committed_batch(silver_resolver: SilverStorageResolver):
    """Safety guard: clean_staging must NEVER delete committed batches/ directories."""
    committed_dir = silver_resolver.get_batch_dir(RELEASE_ID, BATCH_ID)
    committed_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises((StoragePathError, ValueError)):
        silver_resolver.clean_staging(committed_dir)

    assert committed_dir.exists()


def test_clean_spill_removes_spill_directory(silver_resolver: SilverStorageResolver):
    """Verify clean_spill removes DuckDB temporary spill directory."""
    spill_dir = silver_resolver.get_duckdb_spill_dir(BATCH_ID)
    dummy_spill = spill_dir / "spill.tmp"
    dummy_spill.write_text("spill data", encoding="utf-8")
    assert spill_dir.exists()

    silver_resolver.clean_spill(BATCH_ID)
    assert not spill_dir.exists()
