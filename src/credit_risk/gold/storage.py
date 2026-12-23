"""Gold Foundation Storage Resolver and Sibling-Staging Atomic Publisher (SPEC-GOLD-FOUNDATION-V1).

Enforces AC-06:
- Staging is a sibling directory (`03_gold/foundation/_staging/<gold_release_id>__<uuid>/`)
  of `03_gold/foundation/releases/<gold_release_id>/` on the same physical volume.
- Target release directory must not exist prior to atomic rename.
- `_SUCCESS_GOLD_FOUNDATION` marker is written only AFTER all artifacts and manifest are
  verified at the destination; any failure triggers compensating cleanup so readers never
  observe an invalid release.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import uuid

import duckdb

from credit_risk.gold.contracts import (
    GOLD_LABELS_FILE,
    GOLD_MNAR_SUMMARY_FILE,
    GOLD_PIT_AUDIT_FILE,
    GOLD_RELEASE_MANIFEST_FILE,
    GOLD_SUBSPLITS,
    SUBSPLIT_TO_STEM,
    SUCCESS_GOLD_FOUNDATION_MARKER,
    GoldFoundationError,
    GoldManifestIntegrityError,
    assert_safe_01_path,
)
from credit_risk.silver.storage import (
    CrossVolumeStorageError,
    PathTraversalSecurityError,
    StoragePathError,
    WindowsFileLockError,
    _get_existing_ancestor,
)

RELEASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def gold_connect() -> duckdb.DuckDBPyConnection:
    """Single DuckDB entry point for Gold: hard 4 GB cap (+ ~2 GB headroom for Python/Arrow stays < 6 GB)."""
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")
    return con


class GoldReleaseAlreadyExistsError(GoldFoundationError, FileExistsError):
    """Raised when attempting to publish a Gold release that already exists."""


@dataclass(frozen=True)
class GoldDirectoryLayout:
    """Resolved paths inside either a sibling staging directory or a committed release directory."""

    root_dir: Path
    labels_dir: Path
    labels_file: Path
    scaffolds_dir: Path
    feature_tables_dir: Path
    diagnostics_dir: Path
    pit_audit_file: Path
    mnar_summary_file: Path
    manifest_file: Path
    success_marker_file: Path

    def get_scaffold_file(self, subsplit: str) -> Path:
        norm = subsplit.strip().upper()
        if norm not in SUBSPLIT_TO_STEM:
            raise ValueError(
                f"Invalid Gold subsplit '{subsplit}'. Expected one of {GOLD_SUBSPLITS}."
            )
        stem = SUBSPLIT_TO_STEM[norm]
        return self.scaffolds_dir / f"{stem}_scaffold.parquet"

    def get_feature_group_dir(self, feature_group_name: str) -> Path:
        if not feature_group_name or not feature_group_name.isidentifier():
            raise ValueError(f"Invalid feature_group_name '{feature_group_name}'.")
        return self.feature_tables_dir / feature_group_name

    def get_feature_file(self, feature_group_name: str, subsplit: str) -> Path:
        norm = subsplit.strip().upper()
        if norm not in SUBSPLIT_TO_STEM:
            raise ValueError(
                f"Invalid Gold subsplit '{subsplit}'. Expected one of {GOLD_SUBSPLITS}."
            )
        stem = SUBSPLIT_TO_STEM[norm]
        return self.get_feature_group_dir(feature_group_name) / f"{stem}.parquet"


def compute_file_sha256(path: Path) -> str:
    """Compute SHA256 hex digest of a file."""
    assert_safe_01_path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_gold_manifest_artifacts(release_dir: Path) -> dict:
    """Fail closed unless every payload listed in `gold_release_manifest.json["artifacts"]` exists and matches its SHA-256.

    Checking the manifest file alone is not enough: the manifest does not change when a payload Parquet is edited.
    """
    release_dir = Path(release_dir).resolve()
    manifest_path = release_dir / GOLD_RELEASE_MANIFEST_FILE
    if not manifest_path.exists():
        raise GoldManifestIntegrityError(f"Gold release manifest not found: '{manifest_path}'")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise GoldManifestIntegrityError(f"Manifest '{manifest_path}' lists no artifacts to verify")
    for rel_key, meta in artifacts.items():
        fp = (release_dir / rel_key).resolve()
        if release_dir not in fp.parents:
            raise GoldManifestIntegrityError(f"Artifact path escapes the release directory: '{rel_key}'")
        if not fp.is_file():
            raise GoldManifestIntegrityError(f"Manifest artifact missing on disk: '{rel_key}'")
        expected = (meta or {}).get("sha256")
        if not expected:
            raise GoldManifestIntegrityError(f"Manifest artifact '{rel_key}' has no sha256")
        actual = compute_file_sha256(fp)
        if actual != expected:
            raise GoldManifestIntegrityError(
                f"SHA-256 mismatch for artifact '{rel_key}': manifest {expected}, on disk {actual}"
            )
    return {"gold_release_id": manifest.get("gold_release_id"), "artifacts_verified": len(artifacts)}


class GoldStorageResolver:
    """Manages paths and sibling-staging atomic publishing for Gold Foundation."""

    def __init__(self, data_root: Path | str) -> None:
        assert_safe_01_path(data_root)
        self._data_root = Path(data_root).resolve()
        self._foundation_root = self._data_root / "03_gold" / "foundation"
        self._staging_root = self._foundation_root / "_staging"
        self._releases_root = self._foundation_root / "releases"

    @property
    def data_root(self) -> Path:
        return self._data_root

    @property
    def foundation_root(self) -> Path:
        return self._foundation_root

    @property
    def staging_root(self) -> Path:
        return self._staging_root

    @property
    def releases_root(self) -> Path:
        return self._releases_root

    def _validate_identifier(self, value: str, name: str = "release_id") -> str:
        if not isinstance(value, str) or not RELEASE_ID_PATTERN.fullmatch(value):
            raise StoragePathError(f"Invalid {name}: '{value}'")
        if ".." in value or "/" in value or "\\" in value:
            raise PathTraversalSecurityError(f"Path traversal in {name}: '{value}'")
        return value

    def _ensure_within_foundation(self, target: Path) -> Path:
        resolved = target.resolve()
        if not resolved.is_relative_to(self._foundation_root):
            raise PathTraversalSecurityError(
                f"Resolved path '{resolved}' escapes Gold foundation root '{self._foundation_root}'."
            )
        assert_safe_01_path(resolved)
        return resolved

    def assert_same_volume(self) -> None:
        """Verify that _staging and releases reside on the same physical volume."""
        anc_staging = _get_existing_ancestor(self._staging_root)
        anc_releases = _get_existing_ancestor(self._releases_root)
        if os.stat(anc_staging).st_dev != os.stat(anc_releases).st_dev:
            raise CrossVolumeStorageError(
                f"Staging '{self._staging_root}' and releases '{self._releases_root}' "
                "must reside on the same physical volume."
            )
        if os.name == "nt":
            if anc_staging.drive.upper() != anc_releases.drive.upper():
                raise CrossVolumeStorageError(
                    f"Cross-drive configuration detected: {anc_staging.drive} vs {anc_releases.drive}"
                )

    def get_release_dir(self, gold_release_id: str) -> Path:
        """Return target release directory `03_gold/foundation/releases/<gold_release_id>`."""
        valid_id = self._validate_identifier(gold_release_id, "gold_release_id")
        return self._ensure_within_foundation(self._releases_root / valid_id)

    def get_layout(self, root_dir: Path) -> GoldDirectoryLayout:
        """Construct structured GoldDirectoryLayout for a staging or committed release root."""
        checked_root = self._ensure_within_foundation(root_dir)
        labels_dir = checked_root / "labels"
        scaffolds_dir = checked_root / "scaffolds"
        feature_tables_dir = checked_root / "feature_tables"
        diagnostics_dir = checked_root / "diagnostics"
        return GoldDirectoryLayout(
            root_dir=checked_root,
            labels_dir=labels_dir,
            labels_file=labels_dir / GOLD_LABELS_FILE,
            scaffolds_dir=scaffolds_dir,
            feature_tables_dir=feature_tables_dir,
            diagnostics_dir=diagnostics_dir,
            pit_audit_file=diagnostics_dir / GOLD_PIT_AUDIT_FILE,
            mnar_summary_file=diagnostics_dir / GOLD_MNAR_SUMMARY_FILE,
            manifest_file=checked_root / GOLD_RELEASE_MANIFEST_FILE,
            success_marker_file=checked_root / SUCCESS_GOLD_FOUNDATION_MARKER,
        )

    def create_sibling_staging_layout(
        self,
        gold_release_id: str,
        run_token: str | None = None,
    ) -> GoldDirectoryLayout:
        """Create an isolated sibling staging directory outside `releases/<gold_release_id>/` (AC-06)."""
        valid_id = self._validate_identifier(gold_release_id, "gold_release_id")
        self.assert_same_volume()

        target_release_dir = self.get_release_dir(valid_id)
        if target_release_dir.exists():
            raise GoldReleaseAlreadyExistsError(
                f"AC-06 Violation: Target Gold release directory already exists: '{target_release_dir}'."
            )

        token = self._validate_identifier(
            run_token or uuid.uuid4().hex[:12], "run_token"
        )
        staging_dir = self._ensure_within_foundation(
            self._staging_root / f"{valid_id}__{token}"
        )
        # Ensure staging_dir is strictly a sibling branch under _staging, NOT inside releases/
        if staging_dir.is_relative_to(self._releases_root):
            raise StoragePathError(
                f"AC-06 Violation: Staging directory '{staging_dir}' must not reside inside releases root."
            )

        layout = self.get_layout(staging_dir)
        layout.labels_dir.mkdir(parents=True, exist_ok=True)
        layout.scaffolds_dir.mkdir(parents=True, exist_ok=True)
        layout.feature_tables_dir.mkdir(parents=True, exist_ok=True)
        layout.diagnostics_dir.mkdir(parents=True, exist_ok=True)
        return layout

    def atomic_rename_staging_to_release(
        self,
        staging_dir: Path,
        gold_release_id: str,
        max_retries: int = 5,
        base_delay_sec: float = 0.05,
    ) -> GoldDirectoryLayout:
        """Atomically rename sibling staging directory to non-existent target release directory (AC-06).

        Does NOT write `_SUCCESS_GOLD_FOUNDATION`; the caller must verify all artifacts and
        manifest at the destination before writing the marker.
        """
        checked_staging = self._ensure_within_foundation(staging_dir)
        if not checked_staging.exists():
            raise FileNotFoundError(f"Staging directory does not exist: '{checked_staging}'")
        if not checked_staging.is_relative_to(self._staging_root):
            raise StoragePathError(
                f"AC-06 Violation: '{checked_staging}' is not inside sibling _staging root '{self._staging_root}'."
            )

        target_release_dir = self.get_release_dir(gold_release_id)
        if target_release_dir.exists():
            raise GoldReleaseAlreadyExistsError(
                f"AC-06 Violation: Target release directory '{target_release_dir}' already exists prior to atomic rename."
            )

        # Never allow a pre-existing success marker inside staging before verification
        premature_marker = checked_staging / SUCCESS_GOLD_FOUNDATION_MARKER
        if premature_marker.exists():
            premature_marker.unlink()

        self._releases_root.mkdir(parents=True, exist_ok=True)
        gc.collect()

        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                os.replace(str(checked_staging), str(target_release_dir))
                return self.get_layout(target_release_dir)
            except PermissionError as exc:
                last_err = exc
                gc.collect()
                time.sleep(base_delay_sec * (2**attempt))

        raise WindowsFileLockError(
            f"Failed to atomically rename '{checked_staging}' -> '{target_release_dir}' after {max_retries} attempts: {last_err}"
        )

    def cleanup_directory_safe(self, directory: Path) -> None:
        """Remove a staging or failed uncommitted release directory safely within foundation root."""
        checked = self._ensure_within_foundation(directory)
        if checked.exists():
            gc.collect()
            shutil.rmtree(checked, ignore_errors=True)
