"""Silver Release and Batch Lifecycle Management with Two-Level State Machine.

Follows SPEC-SILVER-C2-V3 Section 4.3, Section 5.1, Section 5.2, Section 0.1 (R08, F-04).
Implements:
- Two-level hierarchical state machines (ReleaseStatus & BatchStatus)
- Explicit valid state transitions and immutable terminal commit guards
- Dual-path JSON manifest persistence with atomic replacement
- Prevention of wildcard glob hazards via explicit table_to_batch_map
- Instant rollback and active release pointer management
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Mapping
import uuid

from credit_risk.silver.storage import (
    ACTIVE_RELEASE_POINTER_FILE,
    BATCH_MANIFEST_FILE,
    RELEASE_MANIFEST_FILE,
    SUCCESS_FULL_RELEASE_MARKER,
    SUCCESS_PARTIAL_MARKER,
    SUCCESS_WAVE_MARKER,
    BatchAlreadyCommittedError,
    ReleaseManifestNotFoundError,
    SilverStorageError,
    SilverStorageResolver,
    StoragePathError,
    TableNotCommittedError,
)

logger = logging.getLogger(__name__)

# =====================================================================
# Constants: Waves & Table Sets
# =====================================================================

WAVE_TABLES: dict[str, tuple[str, ...]] = {
    "WAVE_1": (
        "base",
        "static_0",
        "static_cb_0",
        "person_1",
        "applprev_1",
        "credit_bureau_a_1",
        "credit_bureau_b_1",
    ),
    "WAVE_2": (
        "deposit_1",
        "debitcard_1",
        "other_1",
        "tax_registry_a_1",
        "tax_registry_b_1",
        "tax_registry_c_1",
    ),
    "WAVE_3": (
        "applprev_2",
        "person_2",
        "credit_bureau_b_2",
        "credit_bureau_a_2",
    ),
}

ALL_17_TABLES: tuple[str, ...] = (
    WAVE_TABLES["WAVE_1"] + WAVE_TABLES["WAVE_2"] + WAVE_TABLES["WAVE_3"]
)

TABLE_TO_WAVE_MAP: dict[str, str] = {
    tbl: wave for wave, tbls in WAVE_TABLES.items() for tbl in tbls
}

MANDATORY_QUALITY_GATES: tuple[str, ...] = (
    "S_GATE_01",
    "S_GATE_02",
    "S_GATE_03",
    "S_GATE_04",
    "S_GATE_05",
    "S_GATE_06",
    "S_GATE_07",
)


# =====================================================================
# Exceptions
# =====================================================================

class SilverLifecycleError(SilverStorageError):
    """Base exception for all Silver lifecycle and state machine errors."""


class InvalidStateTransitionError(SilverLifecycleError, ValueError):
    """Raised when an illegal state transition is attempted."""


class ImmutableReleaseError(SilverLifecycleError):
    """Raised when attempting to modify a FULL_COMMITTED Silver release."""


class ImmutableBatchError(InvalidStateTransitionError, BatchAlreadyCommittedError):
    """Raised when attempting to modify an already COMMITTED wave batch."""


class IncompleteSilverReleaseError(SilverLifecycleError, RuntimeError):
    """Raised when querying a release requiring full release while in PLANNED or PARTIAL state."""


class FatalPublicationError(SilverLifecycleError):
    """Raised when publication marker creation fails AND compensating rollback fails, leaving a split-brain state."""


class ReleaseAlreadyExistsError(SilverLifecycleError):
    """Raised when attempting to create a release that already exists on disk."""


class BatchNotFoundError(SilverLifecycleError, FileNotFoundError):
    """Raised when a specified batch is not found in the manifest or storage."""


class ReleaseNotFoundError(SilverLifecycleError, FileNotFoundError):
    """Raised when a specified release manifest cannot be found."""


# =====================================================================
# Enums
# =====================================================================

class ReleaseStatus(str, Enum):
    """Lifecycle status for a Silver Release (silver_release_id)."""

    PLANNED = "PLANNED"
    PARTIAL = "PARTIAL"
    FULL_COMMITTED = "FULL_COMMITTED"


class BatchStatus(str, Enum):
    """Execution status for a Silver Wave Batch (silver_batch_id)."""

    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    VERIFIED = "VERIFIED"
    COMMITTED = "COMMITTED"


# =====================================================================
# State Transition Graphs
# =====================================================================

VALID_RELEASE_TRANSITIONS: dict[ReleaseStatus, frozenset[ReleaseStatus]] = {
    ReleaseStatus.PLANNED: frozenset({ReleaseStatus.PARTIAL, ReleaseStatus.FULL_COMMITTED}),
    ReleaseStatus.PARTIAL: frozenset({ReleaseStatus.PARTIAL, ReleaseStatus.FULL_COMMITTED}),
    ReleaseStatus.FULL_COMMITTED: frozenset(),  # Terminal state
}

VALID_BATCH_TRANSITIONS: dict[BatchStatus, frozenset[BatchStatus]] = {
    BatchStatus.PLANNED: frozenset({BatchStatus.RUNNING}),
    BatchStatus.RUNNING: frozenset({BatchStatus.VERIFIED, BatchStatus.FAILED}),
    BatchStatus.VERIFIED: frozenset({BatchStatus.COMMITTED, BatchStatus.FAILED}),
    BatchStatus.FAILED: frozenset({BatchStatus.RUNNING}),  # Resumption
    BatchStatus.COMMITTED: frozenset(),  # Terminal state
}


# =====================================================================
# Dataclasses
# =====================================================================

def _utc_now_iso() -> str:
    """Returns current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ReleaseManifest:
    """Represents the complete state of a Silver Release stored in release_manifest.json."""

    silver_release_id: str
    status: ReleaseStatus
    source_split: str = "train"
    bronze_batch_id: str = ""
    bronze_manifest_sha256: str | None = None
    silver_contract_version: str = "1.0"
    inherited_pit_status: str = "PRODUCTION_PIT_NOT_VERIFIED"
    temporal_pit_disclaimer: str = (
        "Silver validation certifies structural and schema integrity only; "
        "it does NOT certify Point-in-Time safety or chronology of num_group1/num_group2."
    )
    active_wave_batches: dict[str, str | None] = field(
        default_factory=lambda: {
            "WAVE_1": None,
            "WAVE_2": None,
            "WAVE_3": None,
        }
    )
    table_to_batch_map: dict[str, str] = field(default_factory=dict)
    committed_tables: list[str] = field(default_factory=list)
    pending_tables: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    manifest_version: int = 1
    wave_history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def release_id(self) -> str:
        """Alias for silver_release_id."""
        return self.silver_release_id

    @property
    def is_full_committed(self) -> bool:
        """True if release is completely committed across all 17 tables."""
        return self.status == ReleaseStatus.FULL_COMMITTED

    @property
    def is_partial(self) -> bool:
        """True if release is partially committed."""
        return self.status == ReleaseStatus.PARTIAL

    def to_dict(self) -> dict[str, Any]:
        """Convert manifest to JSON-serializable dictionary."""
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReleaseManifest:
        """Create ReleaseManifest instance from a dictionary."""
        required_fields = ["silver_release_id", "status", "active_wave_batches", "table_to_batch_map"]
        for f in required_fields:
            if f not in data:
                raise KeyError(f"Missing mandatory field in release manifest: '{f}'")

        d = dict(data)
        d["status"] = ReleaseStatus(d["status"])
        # Ensure list types
        if "committed_tables" in d:
            d["committed_tables"] = list(d["committed_tables"])
        if "pending_tables" in d:
            d["pending_tables"] = list(d["pending_tables"])
        return cls(**d)


@dataclass
class BatchManifest:
    """Represents the state of an individual wave batch stored in batch_manifest.json."""

    silver_batch_id: str
    silver_release_id: str
    wave_name: str
    status: BatchStatus
    tables: list[str] = field(default_factory=list)
    started_at: str | None = None
    completed_at: str | None = None
    error_message: str | None = None
    row_counts: dict[str, Any] = field(default_factory=dict)
    table_checkpoints: dict[str, dict[str, Any]] = field(default_factory=dict)
    quality_gate_results: dict[str, bool] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def batch_id(self) -> str:
        """Alias for silver_batch_id."""
        return self.silver_batch_id

    @property
    def release_id(self) -> str:
        """Alias for silver_release_id."""
        return self.silver_release_id

    @property
    def is_committed(self) -> bool:
        """True if batch has reached terminal COMMITTED status."""
        return self.status == BatchStatus.COMMITTED

    def to_dict(self) -> dict[str, Any]:
        """Convert manifest to JSON-serializable dictionary."""
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchManifest:
        """Create BatchManifest instance from a dictionary."""
        required_fields = ["silver_batch_id", "silver_release_id", "wave_name", "status"]
        for f in required_fields:
            if f not in data:
                raise KeyError(f"Missing mandatory field in batch manifest: '{f}'")

        d = dict(data)
        d["status"] = BatchStatus(d["status"])
        if "tables" in d:
            d["tables"] = list(d["tables"])
        return cls(**d)


# =====================================================================
# Helper: Atomic JSON Write
# =====================================================================

def _atomic_write_json(file_path: Path, data: dict[str, Any], max_retries: int = 15) -> None:
    """Atomically writes formatted JSON to file_path using same-directory temporary file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = file_path.with_name(f"{file_path.name}.tmp.{uuid.uuid4().hex[:8]}")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())

        delay = 0.005
        for attempt in range(1, max_retries + 1):
            try:
                os.replace(temp_path, file_path)
                break
            except (PermissionError, OSError):
                if attempt == max_retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 1.5, 0.1)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def _safe_read_json(
    file_path: Path | str,
    max_retries: int = 6,
    initial_delay: float = 0.01,
    backoff_factor: float = 2.0,
    max_delay: float = 0.2,
) -> dict[str, Any]:
    """Reads JSON from file_path with exponential backoff retry for Windows NTFS file locks.

    Handles transient PermissionError (Errno 13) and temporary empty/incomplete reads during
    concurrent atomic os.replace() operations.
    """
    p = Path(file_path)
    delay = initial_delay
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (PermissionError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt == max_retries:
                break
            time.sleep(delay)
            delay = min(delay * backoff_factor, max_delay)

    raise SilverLifecycleError(
        f"Failed to read JSON from '{p}' after {max_retries} attempts: {last_err}"
    ) from last_err


class ManifestFileLock:
    """Cross-platform, process-safe, and thread-safe lock for manifest updates.

    Combines an in-process threading.RLock (to avoid spin waste among threads in the same process)
    with atomic filesystem lock file creation (os.O_CREAT | os.O_EXCL) for cross-process synchronization.
    Safely handles Windows NTFS transient PermissionError during concurrent file deletion/creation.
    Supports reentrant acquisition by the same thread.
    """

    _IN_PROCESS_LOCKS: dict[str, threading.RLock] = {}
    _LOCAL_HOLDERS: dict[str, tuple[int, int]] = {}  # path_key -> (thread_ident, depth)
    _META_LOCK = threading.Lock()

    def __init__(
        self,
        lock_file: Path | str,
        timeout: float = 30.0,
        initial_delay: float = 0.005,
        max_delay: float = 0.05,
        stale_threshold_sec: float = 60.0,
    ) -> None:
        self.lock_file = Path(lock_file).resolve()
        self.timeout = timeout
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.stale_threshold_sec = stale_threshold_sec
        self._path_key = str(self.lock_file)

    @classmethod
    def _get_in_process_rlock(cls, path_key: str) -> threading.RLock:
        with cls._META_LOCK:
            if path_key not in cls._IN_PROCESS_LOCKS:
                cls._IN_PROCESS_LOCKS[path_key] = threading.RLock()
            return cls._IN_PROCESS_LOCKS[path_key]

    def __enter__(self) -> ManifestFileLock:
        # Tier 1: In-process reentrant lock
        rlock = self._get_in_process_rlock(self._path_key)
        rlock.acquire()

        current_thread = threading.get_ident()
        with self._META_LOCK:
            holder, depth = self._LOCAL_HOLDERS.get(self._path_key, (None, 0))
            if holder == current_thread:
                self._LOCAL_HOLDERS[self._path_key] = (current_thread, depth + 1)
                return self

        # Tier 2: Inter-process atomic lock file
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        start_time = time.time()
        delay = self.initial_delay

        while True:
            try:
                # Atomic creation: raises FileExistsError if another process holds the lock
                fd = os.open(self.lock_file, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                payload = f"pid={os.getpid()};thread={threading.get_ident()};time={time.time()}\n"
                os.write(fd, payload.encode("utf-8"))
                os.close(fd)

                with self._META_LOCK:
                    self._LOCAL_HOLDERS[self._path_key] = (current_thread, 1)
                return self
            except (FileExistsError, PermissionError):
                # On Windows, PermissionError occurs if lock_file is in pending deletion by another thread/process
                # Check for stale lock
                try:
                    mtime = self.lock_file.stat().st_mtime
                    if (time.time() - mtime) > self.stale_threshold_sec:
                        logger.warning(f"Reclaiming stale manifest lock file: {self.lock_file}")
                        try:
                            self.lock_file.unlink(missing_ok=True)
                            continue
                        except OSError:
                            pass
                except OSError:
                    pass

                if (time.time() - start_time) > self.timeout:
                    rlock.release()
                    raise TimeoutError(
                        f"Timed out after {self.timeout}s waiting for manifest lock '{self.lock_file}'."
                    )

                time.sleep(delay)
                delay = min(delay * 1.5, self.max_delay)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        current_thread = threading.get_ident()
        should_unlink = False
        with self._META_LOCK:
            holder, depth = self._LOCAL_HOLDERS.get(self._path_key, (None, 0))
            if holder == current_thread:
                if depth > 1:
                    self._LOCAL_HOLDERS[self._path_key] = (current_thread, depth - 1)
                else:
                    self._LOCAL_HOLDERS.pop(self._path_key, None)
                    should_unlink = True

        try:
            if should_unlink:
                for _ in range(5):
                    try:
                        self.lock_file.unlink(missing_ok=True)
                        break
                    except OSError:
                        time.sleep(0.005)
        finally:
            rlock = self._get_in_process_rlock(self._path_key)
            rlock.release()


# =====================================================================
# SilverLifecycleManager Implementation
# =====================================================================

class SilverLifecycleManager:
    """Manages the two-level lifecycle state machine for Silver releases and batches."""

    def __init__(
        self,
        resolver: SilverStorageResolver | None = None,
        base_dir: Path | str | None = None,
    ) -> None:
        """Initialize the SilverLifecycleManager.

        Args:
            resolver: Optional explicit SilverStorageResolver instance.
            base_dir: Optional root directory passed to create a default resolver.
        """
        self.resolver = resolver or SilverStorageResolver(base_dir=base_dir)

    # -----------------------------------------------------------------
    # Release Lifecycle Management
    # -----------------------------------------------------------------

    def create_release(
        self,
        release_id: str,
        source_split: str = "train",
        bronze_batch_id: str = "",
        bronze_manifest_sha256: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReleaseManifest:
        """Initializes a new Silver Release in PLANNED state.

        Args:
            release_id: Unique identifier (e.g. SREL_20261031T160000Z_train_v1).
            source_split: 'train' or 'test'.
            bronze_batch_id: Committed Bronze batch identifier.
            bronze_manifest_sha256: Hash of the Bronze batch manifest.
            metadata: Optional additional metadata dict.

        Returns:
            The created ReleaseManifest.

        Raises:
            ReleaseAlreadyExistsError: If release_manifest.json already exists.
        """
        paths = self.resolver.get_release_paths(release_id)
        if paths.release_manifest_file.exists():
            raise ReleaseAlreadyExistsError(
                f"Release '{release_id}' already exists at '{paths.release_manifest_file}'."
            )

        manifest = ReleaseManifest(
            silver_release_id=release_id,
            status=ReleaseStatus.PLANNED,
            source_split=source_split,
            bronze_batch_id=bronze_batch_id,
            bronze_manifest_sha256=bronze_manifest_sha256,
            active_wave_batches={"WAVE_1": None, "WAVE_2": None, "WAVE_3": None},
            table_to_batch_map={},
            committed_tables=[],
            pending_tables=list(ALL_17_TABLES),
            created_at=_utc_now_iso(),
            updated_at=_utc_now_iso(),
            manifest_version=1,
            wave_history=[],
            metadata=metadata or {},
        )

        self._persist_release_manifest(manifest, action="create")
        logger.info(f"Initialized Silver release '{release_id}' in PLANNED state.")
        return manifest

    def load_release_manifest(self, release_id: str) -> ReleaseManifest:
        """Loads and parses release_manifest.json for the specified release.

        Checks metadata directory first, then data release directory.

        Args:
            release_id: Identifier of the release.

        Returns:
            The parsed ReleaseManifest.

        Raises:
            ReleaseNotFoundError: If the manifest file cannot be found.
        """
        paths = self.resolver.get_release_paths(release_id)
        candidate_paths = [
            paths.release_manifest_file,
            paths.release_dir / RELEASE_MANIFEST_FILE,
        ]

        for p in candidate_paths:
            if p.exists():
                try:
                    data = _safe_read_json(p)
                    manifest = ReleaseManifest.from_dict(data)
                    if manifest.status == ReleaseStatus.FULL_COMMITTED and not paths.full_marker_file.exists():
                        raise IncompleteSilverReleaseError(
                            f"Release '{release_id}' manifest indicates FULL_COMMITTED but marker "
                            f"'{paths.full_marker_file}' is missing. Publication incomplete or corrupted."
                        )
                    return manifest
                except Exception as exc:
                    if isinstance(exc, (KeyError, ValueError, IncompleteSilverReleaseError)):
                        raise
                    raise SilverLifecycleError(f"Error parsing manifest at '{p}': {exc}") from exc

        raise ReleaseNotFoundError(
            f"Release manifest for '{release_id}' not found at {candidate_paths[0]}."
        )

    def _persist_release_manifest(
        self,
        manifest: ReleaseManifest,
        action: str = "update",
    ) -> None:
        """Atomically persists release manifest to both metadata and data root paths with history backup."""
        paths = self.resolver.get_release_paths(manifest.silver_release_id)

        # 1. Archive prior version if it exists
        if paths.release_manifest_file.exists():
            paths.release_history_dir.mkdir(parents=True, exist_ok=True)
            ts_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            try:
                prior_data = _safe_read_json(paths.release_manifest_file)
                prior_v = prior_data.get("manifest_version", manifest.manifest_version)
                prior_st = prior_data.get("status", manifest.status.value)
            except Exception:
                prior_v = manifest.manifest_version
                prior_st = manifest.status.value

            archive_file = (
                paths.release_history_dir
                / f"release_manifest_{ts_slug}_v{prior_v}_{prior_st}_{action}.json"
            )
            try:
                shutil.copy2(paths.release_manifest_file, archive_file)
            except OSError as exc:
                logger.warning(f"Could not archive release history: {exc}")

        # 2. Update timestamp
        manifest.updated_at = _utc_now_iso()
        data = manifest.to_dict()

        # 3. Dual-path atomic write
        _atomic_write_json(paths.release_manifest_file, data)
        _atomic_write_json(paths.release_dir / RELEASE_MANIFEST_FILE, data)

    def _assert_full_release_gate(self, release_id: str, manifest: ReleaseManifest) -> None:
        """Validates that all conditions for FULL_COMMITTED release publication are satisfied.

        Fail-Closed invariants:
        1. All 17 tables must be committed and 0 pending tables.
        2. All 17 tables must be present in table_to_batch_map.
        3. All 3 waves (WAVE_1, WAVE_2, WAVE_3) must have active batches matching the table mappings.
        4. Batch manifests must exist, be COMMITTED, match release/batch IDs, have wave markers,
           and ALL 7 MANDATORY_QUALITY_GATES must be present and True.
        5. Physical Parquet payloads must exist for all 17 tables, size > 0, valid schema (case_id INT64,
           no target column outside base), and row counts must satisfy non-negative integer types,
           equal accepted parquet rows, and satisfy conservation: source == accepted + quarantined.
        """
        import duckdb
        import pyarrow.parquet as pq
        import pyarrow as pa

        # 1. Check table membership
        if set(manifest.committed_tables) != set(ALL_17_TABLES) or manifest.pending_tables:
            raise IncompleteSilverReleaseError(
                f"Cannot publish release '{release_id}' as FULL_COMMITTED: "
                f"incomplete tables (committed={len(manifest.committed_tables)}/17, pending={len(manifest.pending_tables)})."
            )

        # 2. Check table-to-batch map
        if set(manifest.table_to_batch_map.keys()) != set(ALL_17_TABLES):
            raise IncompleteSilverReleaseError(
                f"Release '{release_id}' table_to_batch_map missing tables: "
                f"expected 17 tables, got {len(manifest.table_to_batch_map)}."
            )

        # 3. Check active wave batches
        distinct_wave_batches: set[str] = set()
        for wave in ("WAVE_1", "WAVE_2", "WAVE_3"):
            wb_id = manifest.active_wave_batches.get(wave)
            if not wb_id:
                raise IncompleteSilverReleaseError(f"Release '{release_id}' active_wave_batches missing '{wave}'.")
            distinct_wave_batches.add(wb_id)
            for tbl in WAVE_TABLES[wave]:
                if manifest.table_to_batch_map.get(tbl) != wb_id:
                    raise IncompleteSilverReleaseError(
                        f"Table '{tbl}' in {wave} mapped to '{manifest.table_to_batch_map.get(tbl)}', expected '{wb_id}'."
                    )
        if len(distinct_wave_batches) != 3:
            raise IncompleteSilverReleaseError(
                f"Release '{release_id}' active_wave_batches must contain 3 distinct batch IDs, got {len(distinct_wave_batches)}: {distinct_wave_batches}."
            )

        # 4. Verify batch manifests & 7 quality gates
        batch_manifests: dict[str, BatchManifest] = {}
        for wave in ("WAVE_1", "WAVE_2", "WAVE_3"):
            wb_id = manifest.active_wave_batches[wave]
            b_dir = self.resolver.get_batch_dir(release_id, wb_id)
            phys_file = b_dir / BATCH_MANIFEST_FILE
            if not phys_file.exists():
                raise IncompleteSilverReleaseError(f"Physical batch manifest missing: '{phys_file}'.")
            b_manifest = BatchManifest.from_dict(_safe_read_json(phys_file))
            if b_manifest.silver_release_id != release_id or b_manifest.silver_batch_id != wb_id or b_manifest.wave_name != wave:
                raise IncompleteSilverReleaseError(
                    f"Batch manifest metadata mismatch for batch '{wb_id}' in wave '{wave}'."
                )
            if b_manifest.status != BatchStatus.COMMITTED or not (b_dir / SUCCESS_WAVE_MARKER).exists():
                raise IncompleteSilverReleaseError(f"Batch '{wb_id}' not committed or missing wave marker.")

            # MANDATORY 7 GATES: must be present and True
            for req_gate in MANDATORY_QUALITY_GATES:
                if req_gate not in b_manifest.quality_gate_results or b_manifest.quality_gate_results[req_gate] is not True:
                    raise IncompleteSilverReleaseError(
                        f"Batch '{wb_id}' missing or non-True quality gate '{req_gate}'."
                    )
            batch_manifests[wb_id] = b_manifest

        # 5. Verify physical payload & row conservation for all 17 tables
        for tbl in ALL_17_TABLES:
            b_id = manifest.table_to_batch_map[tbl]
            b_manifest = batch_manifests[b_id]
            tbl_dir = self.resolver.get_table_dir(release_id, tbl, batch_id=b_id, is_staging=False)
            pq_files = list(tbl_dir.glob("*.parquet")) if tbl_dir.exists() else []
            if not pq_files:
                raise IncompleteSilverReleaseError(f"Table directory '{tbl_dir}' missing or empty.")

            # Row counts verification from manifest
            rc = b_manifest.row_counts.get(tbl)
            if not isinstance(rc, dict):
                raise IncompleteSilverReleaseError(f"Missing row_counts dict for table '{tbl}'.")
            for k in ("source", "accepted", "quarantined"):
                if k not in rc or not isinstance(rc[k], int) or isinstance(rc[k], bool) or rc[k] < 0:
                    raise IncompleteSilverReleaseError(f"Invalid row_counts['{tbl}']['{k}'] value.")

            # S_GATE_06 Physical Quarantine Audit: count rows on disk and verify physical row lineage
            quar_dir = self.resolver.get_quarantine_dir(release_id, tbl, batch_id=b_id, is_staging=False)
            quar_pq_files = list(quar_dir.glob("*.parquet")) if quar_dir.exists() else []
            total_quar_rows = 0
            nonempty_quar_paths: list[str] = []

            for f in quar_pq_files:
                if f.stat().st_size == 0:
                    raise IncompleteSilverReleaseError(f"Empty quarantine parquet file: '{f}'.")
                with pq.ParquetFile(f) as pf:
                    total_quar_rows += pf.metadata.num_rows

            if total_quar_rows != rc["quarantined"]:
                raise IncompleteSilverReleaseError(
                    f"Quarantine row count mismatch on table '{tbl}': disk={total_quar_rows} != quarantined={rc['quarantined']}."
                )

            if total_quar_rows > 0:
                for f in quar_pq_files:
                    with pq.ParquetFile(f) as pf:
                        num_rows = pf.metadata.num_rows
                        if num_rows == 0:
                            continue
                        schema = pf.schema_arrow
                        for req_col in ("_silver_source_shard", "_silver_file_row_number", "_silver_dq_status"):
                            if req_col not in schema.names:
                                raise IncompleteSilverReleaseError(
                                    f"Table '{tbl}' quarantine file '{f}' missing required source-row identity column '{req_col}'."
                                )
                        if schema.field("_silver_file_row_number").type != pa.int64():
                            raise IncompleteSilverReleaseError(
                                f"Table '{tbl}' quarantine file '{f}' column '_silver_file_row_number' must be INT64."
                            )
                        if tbl != "base" and "target" in schema.names:
                            raise IncompleteSilverReleaseError(
                                f"Forbidden 'target' column found in quarantine for '{tbl}'."
                            )
                        nonempty_quar_paths.append(str(f.resolve()).replace("\\", "/"))

            # Audit accepted files schema & row counts
            total_pq_rows = 0
            nonempty_acc_identity_paths: list[str] = []
            for f in pq_files:
                if f.stat().st_size == 0:
                    raise IncompleteSilverReleaseError(f"Empty parquet file: '{f}'.")
                with pq.ParquetFile(f) as pf:
                    num_rows = pf.metadata.num_rows
                    total_pq_rows += num_rows
                    schema = pf.schema_arrow
                    if "case_id" not in schema.names or schema.field("case_id").type != pa.int64():
                        raise IncompleteSilverReleaseError(f"Table '{tbl}' file '{f}' missing 'case_id' INT64 column.")
                    if tbl != "base" and "target" in schema.names:
                        raise IncompleteSilverReleaseError(f"Forbidden 'target' column found in non-base table '{tbl}'.")

                    has_shard = "_silver_source_shard" in schema.names
                    has_rownum = "_silver_file_row_number" in schema.names
                    if has_shard != has_rownum:
                        raise IncompleteSilverReleaseError(
                            f"Table '{tbl}' file '{f}' has incomplete source-row identity columns."
                        )
                    if has_rownum and schema.field("_silver_file_row_number").type != pa.int64():
                        raise IncompleteSilverReleaseError(
                            f"Table '{tbl}' file '{f}' column '_silver_file_row_number' must be INT64."
                        )
                    if num_rows > 0 and not (has_shard and has_rownum):
                        raise IncompleteSilverReleaseError(
                            f"Table '{tbl}' file '{f}' missing required source-row identity columns (_silver_source_shard, _silver_file_row_number)."
                        )
                    if num_rows > 0 and has_shard and has_rownum:
                        nonempty_acc_identity_paths.append(str(f.resolve()).replace("\\", "/"))

            if total_pq_rows != rc["accepted"]:
                raise IncompleteSilverReleaseError(
                    f"Row count mismatch on table '{tbl}': parquet={total_pq_rows} != accepted={rc['accepted']}."
                )

            if rc["source"] != rc["accepted"] + rc["quarantined"]:
                raise IncompleteSilverReleaseError(
                    f"S_GATE_06 conservation violation on table '{tbl}': source != accepted + quarantined."
                )

            # Out-of-core memory-bounded DuckDB audit for ALL rows (no 100k cap)
            if nonempty_quar_paths or nonempty_acc_identity_paths:
                with tempfile.TemporaryDirectory(prefix="silver_audit_") as tmp_dir:
                    audit_con = duckdb.connect()
                    try:
                        tmp_dir_sql = tmp_dir.replace("\\", "/").replace("'", "''")
                        audit_con.execute(f"SET temp_directory='{tmp_dir_sql}'")
                        audit_con.execute("SET preserve_insertion_order=false")
                        audit_con.execute("SET memory_limit='1GB'")
                        audit_con.execute("SET threads=1")

                        if nonempty_quar_paths:
                            q_list_sql = "[" + ", ".join(f"'{p}'" for p in nonempty_quar_paths) + "]"
                            null_q = audit_con.execute(
                                f"SELECT _silver_source_shard, _silver_file_row_number "
                                f"FROM read_parquet({q_list_sql}) "
                                f"WHERE _silver_source_shard IS NULL OR _silver_file_row_number IS NULL LIMIT 1"
                            ).fetchone()
                            if null_q is not None:
                                raise IncompleteSilverReleaseError(
                                    f"Table '{tbl}' quarantine file '{nonempty_quar_paths[0]}' contains NULL row identity: "
                                    f"shard={null_q[0]}, row={null_q[1]}."
                                )

                            bad_status = audit_con.execute(
                                f"SELECT _silver_dq_status FROM read_parquet({q_list_sql}) "
                                f"WHERE _silver_dq_status IS DISTINCT FROM 'QUARANTINED' LIMIT 1"
                            ).fetchone()
                            if bad_status is not None:
                                raise IncompleteSilverReleaseError(
                                    f"Table '{tbl}' quarantine file '{nonempty_quar_paths[0]}' contains non-quarantined status: '{bad_status[0]}'."
                                )

                            dup_q = audit_con.execute(
                                f"SELECT _silver_source_shard, _silver_file_row_number "
                                f"FROM read_parquet({q_list_sql}) "
                                f"GROUP BY _silver_source_shard, _silver_file_row_number "
                                f"HAVING COUNT(*) > 1 LIMIT 1"
                            ).fetchone()
                            if dup_q is not None:
                                raise IncompleteSilverReleaseError(
                                    f"Table '{tbl}' quarantine duplicate row identity: {(str(dup_q[0]), int(dup_q[1]))}."
                                )

                        if nonempty_acc_identity_paths:
                            a_list_sql = "[" + ", ".join(f"'{p}'" for p in nonempty_acc_identity_paths) + "]"
                            null_a = audit_con.execute(
                                f"SELECT _silver_source_shard, _silver_file_row_number "
                                f"FROM read_parquet({a_list_sql}) "
                                f"WHERE _silver_source_shard IS NULL OR _silver_file_row_number IS NULL LIMIT 1"
                            ).fetchone()
                            if null_a is not None:
                                raise IncompleteSilverReleaseError(
                                    f"Table '{tbl}' accepted file contains NULL row identity: "
                                    f"shard={null_a[0]}, row={null_a[1]}."
                                )

                            shards_a = [
                                row[0]
                                for row in audit_con.execute(
                                    f"SELECT DISTINCT _silver_source_shard FROM read_parquet({a_list_sql})"
                                ).fetchall()
                            ]
                            for shard_val in shards_a:
                                dup_a = audit_con.execute(
                                    f"SELECT _silver_file_row_number "
                                    f"FROM read_parquet({a_list_sql}) "
                                    f"WHERE _silver_source_shard = ? "
                                    f"GROUP BY _silver_file_row_number "
                                    f"HAVING COUNT(*) > 1 LIMIT 1",
                                    [shard_val],
                                ).fetchone()
                                if dup_a is not None:
                                    raise IncompleteSilverReleaseError(
                                        f"Table '{tbl}' accepted duplicate row identity: {(str(shard_val), int(dup_a[0]))}."
                                    )

                            if nonempty_quar_paths:
                                q_list_sql = "[" + ", ".join(f"'{p}'" for p in nonempty_quar_paths) + "]"
                                overlap = audit_con.execute(
                                    f"SELECT a._silver_source_shard, a._silver_file_row_number "
                                    f"FROM read_parquet({a_list_sql}) a "
                                    f"INNER JOIN read_parquet({q_list_sql}) q "
                                    f"ON a._silver_source_shard = q._silver_source_shard "
                                    f"AND a._silver_file_row_number = q._silver_file_row_number "
                                    f"LIMIT 1"
                                ).fetchone()
                                if overlap is not None:
                                    ident = (str(overlap[0]), int(overlap[1]))
                                    raise IncompleteSilverReleaseError(
                                        f"S_GATE_06 violation: overlapping row identity between accepted and quarantine in table '{tbl}': {ident}."
                                    )
                    finally:
                        audit_con.close()

    def _publish_full_release(
        self,
        release_id: str,
        manifest: ReleaseManifest,
        prev_status: ReleaseStatus,
    ) -> None:
        """Atomically updates release manifest to FULL_COMMITTED and creates full marker with rollback protection."""
        # 1. Full Release Quality Gate assertion
        self._assert_full_release_gate(release_id, manifest)

        # 2. Persist manifest as FULL_COMMITTED
        manifest.status = ReleaseStatus.FULL_COMMITTED
        manifest.manifest_version += 1
        self._persist_release_manifest(manifest, action="full_commit")

        # 3. Create _SUCCESS_FULL_RELEASE marker
        paths = self.resolver.get_release_paths(release_id)
        try:
            paths.full_marker_file.touch(exist_ok=True)
        except Exception as marker_err:
            logger.error(f"Marker creation failed for '{release_id}': {marker_err}. Initiating compensating rollback.")
            try:
                manifest.status = prev_status
                manifest.manifest_version += 1
                self._persist_release_manifest(manifest, action="rollback_marker_failure")
            except Exception as rollback_err:
                logger.critical(
                    f"FATAL: Compensating rollback failed for release '{release_id}'. "
                    f"Marker error: {marker_err}; Rollback error: {rollback_err}. "
                    "Manifest remains FULL_COMMITTED on disk without marker (split-brain)."
                )
                raise FatalPublicationError(
                    f"Fatal publication error on release '{release_id}': failed to create marker ({marker_err}) "
                    f"AND compensating rollback also failed ({rollback_err})."
                ) from rollback_err
            raise IncompleteSilverReleaseError(
                f"Failed to create full release marker for '{release_id}': {marker_err}. "
                f"Successfully rolled back release status to '{prev_status.value}'."
            ) from marker_err

    def transition_release_status(
        self,
        release_id: str,
        target_status: ReleaseStatus,
    ) -> ReleaseManifest:
        """Validates and applies a state transition to a Silver Release.

        Args:
            release_id: Identifier of the release.
            target_status: The desired ReleaseStatus.

        Returns:
            The updated ReleaseManifest.

        Raises:
            ImmutableReleaseError: If the release is already FULL_COMMITTED.
            InvalidStateTransitionError: If the transition is illegal.
        """
        lock_file = (
            self.resolver.get_metadata_release_dir(release_id)
            / f"{RELEASE_MANIFEST_FILE}.lock"
        )
        with ManifestFileLock(lock_file):
            manifest = self.load_release_manifest(release_id)

            if manifest.status == ReleaseStatus.FULL_COMMITTED:
                raise ImmutableReleaseError(
                    f"Release '{release_id}' is FULL_COMMITTED and immutable. No state changes allowed."
                )

            if target_status not in VALID_RELEASE_TRANSITIONS[manifest.status]:
                raise InvalidStateTransitionError(
                    f"Illegal release transition: '{manifest.status.value}' -> '{target_status.value}'."
                )

            prev_status = manifest.status
            if target_status == ReleaseStatus.FULL_COMMITTED:
                self._publish_full_release(release_id, manifest, prev_status)
                logger.info(f"Release '{release_id}' transitioned to '{target_status.value}'.")
                return manifest

            manifest.status = target_status
            manifest.manifest_version += 1
            self._persist_release_manifest(manifest, action=f"transition_{target_status.value.lower()}")

            paths = self.resolver.get_release_paths(release_id)
            if target_status == ReleaseStatus.PARTIAL:
                paths.partial_marker_file.touch(exist_ok=True)

            logger.info(f"Release '{release_id}' transitioned to '{target_status.value}'.")
            return manifest

    def reconcile_release_markers(self, release_id: str) -> ReleaseManifest:
        """Reconciles release manifest and markers, recovering from incomplete publications or split-brain states.

        Transactional Ordering:
        1. Reads raw JSON files directly from dual paths to bypass load_release_manifest() fail-closed check.
        2. Detects manifest divergence: if both exist and differ in content -> raise SilverLifecycleError.
        3. Verifies release against _assert_full_release_gate(release_id, manifest).
        4. IF GATES FAIL:
           - Step 1: Persist demoted manifest (status=PARTIAL) atomically to both paths with history backup.
                     If persisting fails -> report actual disk state and raise FatalPublicationError.
           - Step 2: Unlink marker paths.full_marker_file if present.
                     If unlink fails with OSError -> raise FatalPublicationError reporting partial failure.
           - Step 3: Re-read and verify dual-manifest parity post-demote.
                     If divergence detected -> raise FatalPublicationError.
           - Step 4: Raise IncompleteSilverReleaseError confirming clean demotion to PARTIAL.
        5. IF GATES PASS:
           - If one manifest copy was missing -> restores it to ensure dual parity.
           - Recreates marker paths.full_marker_file.touch().
           - If touch() raises OSError -> DOES NOT demote release! Retains FULL_COMMITTED, raises SilverLifecycleError.
        6. Non-FULL_COMMITTED releases:
           - Unlinks stray full marker if present (raises on unlink failure).
           - Restores missing manifest copy if needed.
           - Returns manifest.
        """
        paths = self.resolver.get_release_paths(release_id)
        lock_file = paths.metadata_release_dir / f"{RELEASE_MANIFEST_FILE}.lock"
        with ManifestFileLock(lock_file):
            meta_manifest_path = paths.release_manifest_file
            data_manifest_path = paths.release_dir / RELEASE_MANIFEST_FILE

            # 1. Existence check
            meta_exists = meta_manifest_path.exists()
            data_exists = data_manifest_path.exists()
            if not meta_exists and not data_exists:
                raise ReleaseNotFoundError(f"No release manifest found for '{release_id}'.")

            # 2. Dual-manifest divergence check & raw read
            if meta_exists and data_exists:
                meta_dict = _safe_read_json(meta_manifest_path)
                data_dict = _safe_read_json(data_manifest_path)
                if meta_dict != data_dict:
                    raise SilverLifecycleError(
                        f"Manifest divergence detected for release '{release_id}': "
                        f"metadata copy at '{meta_manifest_path}' and data copy at '{data_manifest_path}' do not match."
                    )
                manifest_dict = meta_dict
            elif meta_exists:
                manifest_dict = _safe_read_json(meta_manifest_path)
            else:
                manifest_dict = _safe_read_json(data_manifest_path)

            manifest = ReleaseManifest.from_dict(manifest_dict)

            # 3. Handle non-FULL_COMMITTED releases
            if manifest.status != ReleaseStatus.FULL_COMMITTED:
                if paths.full_marker_file.exists():
                    try:
                        paths.full_marker_file.unlink()
                        logger.warning(f"Unlinked stray full marker for non-full release '{release_id}' ({manifest.status.value}).")
                    except OSError as exc:
                        logger.error(f"Failed to unlink stray full marker: {exc}")
                        raise SilverLifecycleError(f"Failed to unlink stray full marker for '{release_id}': {exc}") from exc
                if not meta_exists or not data_exists:
                    self._persist_release_manifest(manifest, action="reconcile_restore_copy")
                return manifest

            # 4. Handle FULL_COMMITTED releases: verify gates before marker/copy sync
            logger.info(f"Reconciling release '{release_id}': status is FULL_COMMITTED, verifying gates before marker/copy sync.")
            try:
                self._assert_full_release_gate(release_id, manifest)
            except IncompleteSilverReleaseError as gate_err:
                # GATES FAILED -> Transactional demotion to PARTIAL
                logger.error(
                    f"Release '{release_id}' marked FULL_COMMITTED failed full release gate verification during reconciliation: {gate_err}. "
                    "Executing transactional demotion to PARTIAL."
                )
                manifest.status = ReleaseStatus.PARTIAL
                manifest.manifest_version += 1
                manifest.metadata["last_reconciliation"] = {
                    "timestamp": _utc_now_iso(),
                    "action": "demoted_to_partial",
                    "reason": str(gate_err),
                }

                # Step 1: Persist demoted manifest to both paths
                try:
                    self._persist_release_manifest(manifest, action="reconcile_demote")
                except Exception as persist_err:
                    curr_meta_exists = meta_manifest_path.exists()
                    curr_data_exists = data_manifest_path.exists()
                    curr_marker_exists = paths.full_marker_file.exists()
                    logger.critical(
                        f"FATAL: Failed to persist demoted manifest for release '{release_id}' during reconciliation: {persist_err}."
                    )
                    raise FatalPublicationError(
                        f"Reconciliation demotion failed for '{release_id}': gate verification failed ({gate_err}) "
                        f"AND persisting demoted manifest failed ({persist_err}). "
                        f"Actual disk state: meta_manifest_exists={curr_meta_exists}, data_manifest_exists={curr_data_exists}, full_marker_exists={curr_marker_exists}."
                    ) from persist_err

                # Step 2: Unlink full marker if present
                if paths.full_marker_file.exists():
                    try:
                        paths.full_marker_file.unlink()
                    except OSError as unlink_err:
                        logger.critical(
                            f"FATAL: Demoted manifest persisted but failed to unlink full marker for '{release_id}': {unlink_err}."
                        )
                        raise FatalPublicationError(
                            f"Reconciliation demotion split-brain on release '{release_id}': "
                            f"manifest successfully demoted to PARTIAL, but failed to unlink full marker '{paths.full_marker_file}' ({unlink_err}). "
                            "System left with PARTIAL manifest and stray full marker."
                        ) from unlink_err

                # Step 3: Verify dual-manifest parity post-demote
                try:
                    m1 = _safe_read_json(meta_manifest_path)
                    m2 = _safe_read_json(data_manifest_path)
                    if m1 != m2:
                        raise FatalPublicationError(
                            f"Reconciliation demotion post-write divergence on '{release_id}': metadata copy and data copy do not match."
                        )
                except Exception as check_err:
                    if isinstance(check_err, FatalPublicationError):
                        raise
                    raise FatalPublicationError(
                        f"Reconciliation demotion failed to verify dual manifest copies for '{release_id}': {check_err}"
                    ) from check_err

                # Step 4: Raise IncompleteSilverReleaseError confirming clean demotion
                raise IncompleteSilverReleaseError(
                    f"Release '{release_id}' marked FULL_COMMITTED failed quality gates ({gate_err}). "
                    "Demoted release status to PARTIAL and verified on disk."
                ) from gate_err

            # GATES PASSED!
            # Step 1: If one manifest copy was missing, restore it now
            if not meta_exists or not data_exists:
                logger.info(f"Restoring missing manifest copy for verified release '{release_id}'.")
                try:
                    self._persist_release_manifest(manifest, action="reconcile_restore_copy")
                except Exception as copy_err:
                    raise SilverLifecycleError(
                        f"Failed to restore missing manifest copy for release '{release_id}': {copy_err}"
                    ) from copy_err

            # Step 2: Recreate marker if missing
            if not paths.full_marker_file.exists():
                try:
                    paths.full_marker_file.touch(exist_ok=True)
                except OSError as io_err:
                    # Operational I/O error: DO NOT demote release!
                    logger.error(
                        f"Operational I/O failure recreating marker for verified release '{release_id}': {io_err}. "
                        "Release status retained as FULL_COMMITTED."
                    )
                    raise SilverLifecycleError(
                        f"Failed to create full release marker for verified release '{release_id}' due to I/O error: {io_err}."
                    ) from io_err
                logger.info(f"Successfully reconciled full release marker for verified release '{release_id}'.")

            return manifest

    # -----------------------------------------------------------------
    # Batch Lifecycle Management
    # -----------------------------------------------------------------

    def create_batch(
        self,
        release_id: str,
        batch_id: str,
        wave_name: str,
        tables: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BatchManifest:
        """Initializes a new Wave Batch in PLANNED state.

        Args:
            release_id: Identifier of the parent release.
            batch_id: Unique batch identifier (e.g. SBATCH_W1_20261031T160500Z_a1b2c3d4).
            wave_name: One of 'WAVE_1', 'WAVE_2', 'WAVE_3'.
            tables: Optional explicit tables list. Defaults to canonical WAVE_TABLES[wave_name].
            metadata: Optional additional metadata dict.

        Returns:
            The created BatchManifest.

        Raises:
            ImmutableReleaseError: If parent release is FULL_COMMITTED.
            ImmutableBatchError: If target batch directory already has a _SUCCESS_WAVE marker.
        """
        release = self.load_release_manifest(release_id)
        if release.status == ReleaseStatus.FULL_COMMITTED:
            raise ImmutableReleaseError(
                f"Cannot create batch: Release '{release_id}' is FULL_COMMITTED and immutable."
            )

        if wave_name not in WAVE_TABLES:
            raise ValueError(f"Unknown wave_name '{wave_name}'. Expected one of {list(WAVE_TABLES.keys())}")

        batch_tables = list(tables or WAVE_TABLES[wave_name])

        # Guard against reusing committed batch
        committed_batch_dir = self.resolver.get_batch_dir(release_id, batch_id)
        if (committed_batch_dir / SUCCESS_WAVE_MARKER).exists():
            raise ImmutableBatchError(
                f"Batch '{batch_id}' has already been committed and is immutable."
            )

        manifest = BatchManifest(
            silver_batch_id=batch_id,
            silver_release_id=release_id,
            wave_name=wave_name,
            status=BatchStatus.PLANNED,
            tables=batch_tables,
            started_at=None,
            completed_at=None,
            error_message=None,
            row_counts={},
            table_checkpoints={},
            quality_gate_results={},
            metadata=metadata or {},
        )

        self._persist_batch_manifest(manifest, is_staging=True)
        logger.info(f"Initialized batch '{batch_id}' ({wave_name}) in PLANNED state.")
        return manifest

    def start_batch(self, release_id: str, batch_id: str) -> BatchManifest:
        """Transitions batch from PLANNED or FAILED to RUNNING."""
        manifest = self.load_batch_manifest(release_id, batch_id, is_staging=True)

        if manifest.status == BatchStatus.COMMITTED:
            raise ImmutableBatchError(
                f"Cannot start batch '{batch_id}': batch is already COMMITTED and immutable."
            )

        if manifest.status not in (BatchStatus.PLANNED, BatchStatus.FAILED):
            raise InvalidStateTransitionError(
                f"Cannot start batch '{batch_id}': current status is '{manifest.status.value}'."
            )

        manifest.status = BatchStatus.RUNNING
        if not manifest.started_at:
            manifest.started_at = _utc_now_iso()
        manifest.error_message = None

        self._persist_batch_manifest(manifest, is_staging=True)
        logger.info(f"Batch '{batch_id}' transitioned to RUNNING.")
        return manifest

    def fail_batch(
        self,
        release_id: str,
        batch_id: str,
        error_message: str,
        clean_staging: bool = False,
    ) -> BatchManifest:
        """Transitions batch to FAILED and records error message.

        Args:
            release_id: Identifier of the parent release.
            batch_id: Unique batch identifier.
            error_message: Error description.
            clean_staging: If True, calls resolver.cleanup_staging(release_id, batch_id).

        Raises:
            ImmutableBatchError: If the batch is already COMMITTED.
            InvalidStateTransitionError: If transitioning to FAILED is illegal from current status.
            BatchNotFoundError: If the batch manifest does not exist in staging.
        """
        manifest = self.load_batch_manifest(release_id, batch_id, is_staging=True)

        current_status = BatchStatus(manifest.status)
        if current_status == BatchStatus.COMMITTED:
            raise ImmutableBatchError(f"Cannot fail committed batch '{batch_id}'.")

        if BatchStatus.FAILED not in VALID_BATCH_TRANSITIONS[current_status]:
            raise InvalidStateTransitionError(
                f"Cannot transition batch '{batch_id}' from '{current_status.value}' to 'FAILED': "
                f"transition not permitted by state machine."
            )

        manifest.status = BatchStatus.FAILED
        manifest.error_message = str(error_message)
        manifest.completed_at = _utc_now_iso()

        self._persist_batch_manifest(manifest, is_staging=True)
        logger.warning(f"Batch '{batch_id}' transitioned to FAILED: {error_message}")

        if clean_staging:
            self.clean_staging(release_id, batch_id)

        return manifest

    def verify_batch(
        self,
        release_id: str,
        batch_id: str,
        gate_results: dict[str, bool] | None = None,
        row_counts: dict[str, Any] | None = None,
        table_checkpoints: dict[str, dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BatchManifest:
        """Transitions batch from RUNNING to VERIFIED after all gates pass."""
        manifest = self.load_batch_manifest(release_id, batch_id, is_staging=True)

        if manifest.status != BatchStatus.RUNNING:
            raise InvalidStateTransitionError(
                f"Cannot verify batch '{batch_id}' from state '{manifest.status.value}'. Must be RUNNING."
            )

        # Finding C05 / R2-01: Require non-empty gate verification evidence unconditionally
        if not gate_results:
            raise ValueError(
                f"Cannot verify batch '{batch_id}': Quality gate verification results must be provided."
            )

        if gate_results:
            failed_gates = [g for g, passed in gate_results.items() if not passed]
            if failed_gates:
                err_msg = f"Quality gate verification failed for: {failed_gates}"
                self.fail_batch(release_id, batch_id, err_msg)
                raise SilverLifecycleError(err_msg)
            manifest.quality_gate_results.update(gate_results)

        if row_counts:
            manifest.row_counts.update(row_counts)
        if table_checkpoints:
            manifest.table_checkpoints.update(table_checkpoints)
        if metadata:
            manifest.metadata.update(metadata)

        manifest.status = BatchStatus.VERIFIED
        self._persist_batch_manifest(manifest, is_staging=True)
        logger.info(f"Batch '{batch_id}' transitioned to VERIFIED.")
        return manifest

    def commit_batch(
        self,
        release_id: str,
        batch_id: str,
        table_to_batch_updates: dict[str, str] | None = None,
        connections_to_close: list[Any] | None = None,
        row_counts: dict[str, Any] | None = None,
        table_checkpoints: dict[str, dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BatchManifest:
        """Atomically publishes a VERIFIED staging batch to committed storage.

        Executes:
        1. Atomic rename of staging folder to final committed batch folder.
        2. Creation of _SUCCESS_WAVE marker inside batch directory.
        3. Updates BatchManifest status to COMMITTED.
        4. Updates ReleaseManifest active_wave_batches and table_to_batch_map.
        5. Updates release status to PARTIAL or FULL_COMMITTED.
        """
        manifest = self.load_batch_manifest(release_id, batch_id, is_staging=True)

        if manifest.status != BatchStatus.VERIFIED:
            raise InvalidStateTransitionError(
                f"Cannot commit batch '{batch_id}' in state '{manifest.status.value}'. Must be VERIFIED."
            )

        if row_counts:
            manifest.row_counts.update(row_counts)
        if table_checkpoints:
            manifest.table_checkpoints.update(table_checkpoints)
        if metadata:
            manifest.metadata.update(metadata)

        staging_dir = self.resolver.get_staging_dir(release_id, batch_id)
        final_batch_dir = self.resolver.get_batch_dir(release_id, batch_id)

        # 1. Atomic publish staging -> batches
        if staging_dir.exists():
            self.resolver.atomic_publish_staging(
                staging_path=staging_dir,
                target_path=final_batch_dir,
                connections_to_close=connections_to_close,
            )
        else:
            final_batch_dir.mkdir(parents=True, exist_ok=True)

        # 2. Write _SUCCESS_WAVE marker inside batch directory
        (final_batch_dir / SUCCESS_WAVE_MARKER).touch(exist_ok=True)

        # 3. Transition Batch to COMMITTED
        manifest.status = BatchStatus.COMMITTED
        manifest.completed_at = _utc_now_iso()
        self._persist_batch_manifest(manifest, is_staging=False)

        # 4. Synchronized Update of Release Manifest (Guarded by ManifestFileLock)
        release_lock_file = (
            self.resolver.get_metadata_release_dir(release_id)
            / f"{RELEASE_MANIFEST_FILE}.lock"
        )
        with ManifestFileLock(release_lock_file):
            # Re-read the freshest release manifest under exclusive lock!
            rel = self.load_release_manifest(release_id)
            if rel.status == ReleaseStatus.FULL_COMMITTED:
                raise ImmutableReleaseError(
                    f"Cannot commit batch to FULL_COMMITTED release '{release_id}'."
                )

            rel.active_wave_batches[manifest.wave_name] = batch_id

            # Map each table in this wave to the new batch ID
            effective_updates = table_to_batch_updates or {
                tbl: batch_id for tbl in manifest.tables
            }
            rel.table_to_batch_map.update(effective_updates)

            # Update committed and pending tables
            for tbl in manifest.tables:
                if tbl not in rel.committed_tables:
                    rel.committed_tables.append(tbl)
                if tbl in rel.pending_tables:
                    rel.pending_tables.remove(tbl)

            # Record in wave_history
            rel.wave_history.append({
                "wave_name": manifest.wave_name,
                "batch_id": batch_id,
                "committed_at": _utc_now_iso(),
                "tables": list(manifest.tables),
            })

            # 5. Check if all 17 tables are committed
            prev_status = rel.status
            if len(rel.committed_tables) >= len(ALL_17_TABLES) and not rel.pending_tables:
                self._publish_full_release(release_id, rel, prev_status)
                logger.info(f"All 17 tables committed! Release '{release_id}' transitioned to FULL_COMMITTED.")
            else:
                rel.status = ReleaseStatus.PARTIAL
                rel.manifest_version += 1
                self._persist_release_manifest(rel, action=f"commit_{manifest.wave_name.lower()}")
                paths = self.resolver.get_release_paths(release_id)
                paths.partial_marker_file.touch(exist_ok=True)
                (self.resolver.get_metadata_release_dir(release_id) / SUCCESS_PARTIAL_MARKER).touch(exist_ok=True)
                logger.info(f"Wave '{manifest.wave_name}' committed. Release '{release_id}' remains in PARTIAL state ({len(rel.committed_tables)}/17 tables).")

        return manifest

    def resume_batch(self, release_id: str, batch_id: str) -> BatchManifest:
        """Resumes a FAILED batch execution after validating integrity of existing table checkpoints."""
        manifest = self.load_batch_manifest(release_id, batch_id, is_staging=True)
        # Finding C08: Verify checksum of recorded table checkpoints before resuming
        import hashlib
        for tbl, cp in manifest.table_checkpoints.items():
            if isinstance(cp, dict):
                expected_sha = cp.get("sha256")
                target_path = cp.get("path")
                if expected_sha and target_path:
                    p = Path(target_path)
                    if not p.exists():
                        raise RuntimeError(f"CheckpointCorruptionError: Checkpoint file for table '{tbl}' not found at '{target_path}'.")
                    actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
                    if actual_sha != expected_sha:
                        raise RuntimeError(
                            f"CheckpointCorruptionError: Checkpoint file for table '{tbl}' corrupted! Expected sha256={expected_sha}, got {actual_sha}."
                        )
        return self.start_batch(release_id, batch_id)

    def record_table_checkpoint(
        self,
        release_id: str,
        batch_id: str,
        table_name: str,
        checkpoint_data: dict[str, Any],
    ) -> None:
        """Records a completed table checkpoint within an in-progress batch with lock synchronization."""
        # Finding C07: Check if batch is already COMMITTED
        committed_path = self.resolver.get_batch_dir(release_id, batch_id) / BATCH_MANIFEST_FILE
        if committed_path.exists():
            committed_manifest = self.load_batch_manifest(release_id, batch_id, is_staging=False)
            if committed_manifest.status == BatchStatus.COMMITTED:
                raise RuntimeError(
                    f"ImmutableBatchError: Batch '{batch_id}' is COMMITTED and immutable. Checkpoint mutations forbidden."
                )

        meta_batch_dir = (
            self.resolver.get_metadata_release_dir(release_id)
            / "batches"
            / batch_id
        )
        lock_file = meta_batch_dir / f"{BATCH_MANIFEST_FILE}.lock"

        with ManifestFileLock(lock_file):
            manifest = self.load_batch_manifest(release_id, batch_id, is_staging=True)
            manifest.table_checkpoints[table_name] = {
                **checkpoint_data,
                "recorded_at": _utc_now_iso(),
            }
            self._persist_batch_manifest(manifest, is_staging=True)

    def load_batch_manifest(
        self,
        release_id: str,
        batch_id: str,
        is_staging: bool = False,
    ) -> BatchManifest:
        """Loads BatchManifest from staging, committed batch dir, or metadata dir."""
        candidate_paths: list[Path] = []
        if is_staging:
            staging_dir = self.resolver.get_staging_dir(release_id, batch_id)
            candidate_paths.append(staging_dir / BATCH_MANIFEST_FILE)

        batch_dir = self.resolver.get_batch_dir(release_id, batch_id)
        candidate_paths.append(batch_dir / BATCH_MANIFEST_FILE)

        meta_batch_dir = (
            self.resolver.get_metadata_release_dir(release_id) / "batches" / batch_id
        )
        candidate_paths.append(meta_batch_dir / BATCH_MANIFEST_FILE)

        for p in candidate_paths:
            if p.exists():
                try:
                    data = _safe_read_json(p)
                    return BatchManifest.from_dict(data)
                except Exception as exc:
                    if isinstance(exc, (KeyError, ValueError)):
                        raise
                    raise SilverLifecycleError(f"Error parsing batch manifest at '{p}': {exc}") from exc

        raise BatchNotFoundError(
            f"Batch manifest for '{batch_id}' not found in candidate paths: {candidate_paths}."
        )

    def _persist_batch_manifest(self, manifest: BatchManifest, is_staging: bool = False) -> None:
        """Atomically saves BatchManifest to batch directory and metadata directory."""
        if is_staging:
            base_dir = self.resolver.get_staging_dir(manifest.silver_release_id, manifest.silver_batch_id)
        else:
            base_dir = self.resolver.get_batch_dir(manifest.silver_release_id, manifest.silver_batch_id)

        meta_dir = (
            self.resolver.get_metadata_release_dir(manifest.silver_release_id)
            / "batches"
            / manifest.silver_batch_id
        )

        data = manifest.to_dict()
        _atomic_write_json(base_dir / BATCH_MANIFEST_FILE, data)
        _atomic_write_json(meta_dir / BATCH_MANIFEST_FILE, data)

    def clean_staging(self, release_id: str, batch_id: str) -> None:
        """Removes the staging directory resolved for release_id and batch_id."""
        self.resolver.cleanup_staging(release_id, batch_id)

    # -----------------------------------------------------------------
    # Query & Traversal Helpers (Strictly Prohibiting Wildcard Globs)
    # -----------------------------------------------------------------

    def get_table_batch_id(self, release_id: str, table_name: str) -> str:
        """Resolves the active committed batch_id for a table using release_manifest.json."""
        if any(char in table_name for char in ("*", "?", "[", "]")):
            raise StoragePathError(
                f"Wildcard characters are strictly prohibited in table names: '{table_name}'."
            )

        manifest = self.load_release_manifest(release_id)
        batch_id = manifest.table_to_batch_map.get(table_name)
        if not batch_id:
            raise TableNotCommittedError(
                f"Table '{table_name}' is not committed in release '{release_id}'."
            )
        return batch_id

    def get_table_read_path(
        self,
        table_name: str,
        release_id: str | None = None,
    ) -> Path:
        """Directly resolves the physical read path for a committed table using table_to_batch_map.

        Prohibits wildcard globbing. Raises TableNotCommittedError if table is not committed.
        """
        if any(char in table_name for char in ("*", "?", "[", "]")):
            raise StoragePathError(
                f"Wildcard characters are strictly prohibited in table names: '{table_name}'."
            )

        rel_id = release_id or self.get_active_release_id()
        if not rel_id:
            raise ReleaseNotFoundError("No active release ID found and no release_id provided.")

        batch_id = self.get_table_batch_id(rel_id, table_name)
        return self.resolver.get_table_dir(rel_id, table_name, batch_id=batch_id)

    def get_wave_batch_id(self, release_id: str, wave_name: str) -> str | None:
        """Returns the active batch_id for a wave, or None if not yet committed."""
        manifest = self.load_release_manifest(release_id)
        return manifest.active_wave_batches.get(wave_name)

    def list_committed_tables(self, release_id: str) -> list[str]:
        """Returns list of committed table names in the release."""
        return list(self.load_release_manifest(release_id).committed_tables)

    def list_pending_tables(self, release_id: str) -> list[str]:
        """Returns list of uncommitted/pending table names in the release."""
        return list(self.load_release_manifest(release_id).pending_tables)

    def assert_release_complete(self, release_id: str) -> None:
        """Verifies that release is in FULL_COMMITTED state; raises IncompleteSilverReleaseError otherwise."""
        rel = self.load_release_manifest(release_id)
        if not rel.is_full_committed:
            raise IncompleteSilverReleaseError(
                f"Release '{release_id}' is not fully committed (status='{rel.status.value}', "
                f"committed {len(rel.committed_tables)}/17 tables)."
            )

    # -----------------------------------------------------------------
    # Active Release Pointer & Rollback Management
    # -----------------------------------------------------------------

    def get_active_release_id(self) -> str | None:
        """Returns the current active release_id from active_release_train.json."""
        ptr_file = self.resolver.metadata_root / ACTIVE_RELEASE_POINTER_FILE
        if not ptr_file.exists():
            return None
        try:
            data = _safe_read_json(ptr_file)
            return data.get("active_release_id")
        except Exception:
            return None

    def set_active_release(
        self,
        release_id: str,
        source_split: str = "train",
        switch_reason: str = "Promote release",
    ) -> Path:
        """Atomically points active_release_train.json to the specified release_id."""
        lock_file = self.resolver.metadata_root / f"{ACTIVE_RELEASE_POINTER_FILE}.lock"
        with ManifestFileLock(lock_file):
            manifest = self.load_release_manifest(release_id)
            # Finding C10: Prevent activating a release under a mismatched source_split
            if manifest.source_split != source_split:
                raise ValueError(
                    f"Cannot activate release '{release_id}' as '{source_split}': release source_split is '{manifest.source_split}'."
                )
            prev_active = self.get_active_release_id()

            ptr_file = self.resolver.metadata_root / ACTIVE_RELEASE_POINTER_FILE
            data = {
                "active_release_id": manifest.silver_release_id,
                "status": manifest.status.value,
                "source_split": source_split,
                "activated_at": _utc_now_iso(),
                "previous_release_id": prev_active,
                "switch_reason": switch_reason,
            }
            _atomic_write_json(ptr_file, data)
            logger.info(f"Active release pointer updated to '{release_id}' (prev='{prev_active}').")
            return ptr_file

    def rollback_release(self, target_release_id: str, source_split: str = "train") -> Path:
        """Rolls back the active release pointer to an earlier verified release."""
        target_manifest = self.load_release_manifest(target_release_id)
        return self.set_active_release(
            target_manifest.silver_release_id,
            source_split=source_split,
            switch_reason=f"Rollback to {target_release_id}",
        )

    def rollback_wave_batch(
        self,
        release_id: str,
        wave_name: str,
        target_batch_id: str | None = None,
        reason: str = "Operator manual rollback",
    ) -> ReleaseManifest:
        """Rolls back or unregisters a wave batch in release_manifest.json."""
        lock_file = (
            self.resolver.get_metadata_release_dir(release_id)
            / f"{RELEASE_MANIFEST_FILE}.lock"
        )
        with ManifestFileLock(lock_file):
            rel = self.load_release_manifest(release_id)
            if wave_name not in WAVE_TABLES:
                raise ValueError(f"Unknown wave '{wave_name}'.")

            wave_tables = WAVE_TABLES[wave_name]

            if target_batch_id is not None:
                # Finding C06: Validate target batch belongs to the specified wave
                target_batch_manifest = self.load_batch_manifest(release_id, target_batch_id)
                if target_batch_manifest.wave_name != wave_name:
                    raise ValueError(
                        f"Target batch '{target_batch_id}' belongs to wave '{target_batch_manifest.wave_name}', "
                        f"cannot assign to wave '{wave_name}'."
                    )
                target_dir = self.resolver.get_batch_dir(release_id, target_batch_id)
                if not (target_dir / SUCCESS_WAVE_MARKER).exists():
                    raise BatchNotFoundError(
                        f"Target batch '{target_batch_id}' is not committed or missing _SUCCESS_WAVE."
                    )
                rel.active_wave_batches[wave_name] = target_batch_id
                for tbl in wave_tables:
                    rel.table_to_batch_map[tbl] = target_batch_id
                    if tbl not in rel.committed_tables:
                        rel.committed_tables.append(tbl)
                    if tbl in rel.pending_tables:
                        rel.pending_tables.remove(tbl)
            else:
                rel.active_wave_batches[wave_name] = None
                for tbl in wave_tables:
                    rel.table_to_batch_map.pop(tbl, None)
                    if tbl in rel.committed_tables:
                        rel.committed_tables.remove(tbl)
                    if tbl not in rel.pending_tables:
                        rel.pending_tables.append(tbl)

            if not rel.committed_tables:
                rel.status = ReleaseStatus.PLANNED
            elif len(rel.committed_tables) >= len(ALL_17_TABLES):
                self._assert_full_release_gate(release_id, rel)
                rel.status = ReleaseStatus.FULL_COMMITTED
            else:
                rel.status = ReleaseStatus.PARTIAL

            meta_dir = self.resolver.get_metadata_release_dir(release_id)
            if rel.status != ReleaseStatus.FULL_COMMITTED:
                full_marker = meta_dir / SUCCESS_FULL_RELEASE_MARKER
                if full_marker.exists():
                    full_marker.unlink()

            if rel.status == ReleaseStatus.PLANNED:
                partial_marker = meta_dir / SUCCESS_PARTIAL_MARKER
                if partial_marker.exists():
                    partial_marker.unlink()
            elif rel.status == ReleaseStatus.PARTIAL:
                (meta_dir / SUCCESS_PARTIAL_MARKER).touch(exist_ok=True)

            rel.manifest_version += 1
            self._persist_release_manifest(rel, action=f"rollback_{wave_name.lower()}")
            return rel

    def restore_manifest_snapshot(
        self,
        release_id: str,
        snapshot_path: Path | str,
    ) -> ReleaseManifest:
        """Restores release_manifest.json from an archived snapshot file in release_history/."""
        p = Path(snapshot_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Snapshot file not found: {p}")

        data = _safe_read_json(p)

        restored = ReleaseManifest.from_dict(data)
        if restored.silver_release_id != release_id:
            raise IncompleteSilverReleaseError(
                f"Cannot restore snapshot for release '{restored.silver_release_id}' onto release '{release_id}': "
                f"release ID mismatch."
            )

        release_lock_file = (
            self.resolver.get_metadata_release_dir(release_id)
            / f"{RELEASE_MANIFEST_FILE}.lock"
        )
        with ManifestFileLock(release_lock_file):
            if restored.status == ReleaseStatus.FULL_COMMITTED:
                self._assert_full_release_gate(release_id, restored)
            restored.manifest_version += 1
            self._persist_release_manifest(restored, action="restore_snapshot")

            meta_dir = self.resolver.get_metadata_release_dir(release_id)
            if restored.status == ReleaseStatus.FULL_COMMITTED:
                (meta_dir / SUCCESS_FULL_RELEASE_MARKER).touch(exist_ok=True)
            else:
                full_marker = meta_dir / SUCCESS_FULL_RELEASE_MARKER
                if full_marker.exists():
                    full_marker.unlink()

            if restored.status == ReleaseStatus.PARTIAL:
                (meta_dir / SUCCESS_PARTIAL_MARKER).touch(exist_ok=True)
            elif restored.status == ReleaseStatus.PLANNED:
                partial_marker = meta_dir / SUCCESS_PARTIAL_MARKER
                if partial_marker.exists():
                    partial_marker.unlink()

        return restored
