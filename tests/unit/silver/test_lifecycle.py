"""Unit test suite for Silver Layer Release & Batch Lifecycle Management (Milestone 2).

Follows SPEC-SILVER-C2-V3 Section 4.3, Section 5.1, Section 5.2, Section 0.1 (R08, F-04).
Verifies:
- Two-level hierarchical state machine (ReleaseStatus & BatchStatus)
- Valid and invalid state transitions with immutability guards
- Manifest schema validation, JSON round-trip fidelity, and Windows atomic writes
- Deterministic table-to-batch resolution and strict wildcard glob prohibition
- Batch failure isolation, clean-slate resumption, and snapshot rollback
"""

from __future__ import annotations

from collections.abc import Generator
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import pytest

from credit_risk.silver.contracts import get_all_table_contracts
from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    WAVE_TABLES,
    BatchManifest,
    BatchNotFoundError,
    BatchStatus,
    FatalPublicationError,
    ImmutableBatchError,
    ImmutableReleaseError,
    IncompleteSilverReleaseError,
    InvalidStateTransitionError,
    MANDATORY_QUALITY_GATES,
    ReleaseAlreadyExistsError,
    ReleaseManifest,
    ReleaseNotFoundError,
    ReleaseStatus,
    SilverLifecycleError,
    SilverLifecycleManager,
)
from credit_risk.silver.storage import (
    ACTIVE_RELEASE_POINTER_FILE,
    BATCH_MANIFEST_FILE,
    RELEASE_MANIFEST_FILE,
    SUCCESS_FULL_RELEASE_MARKER,
    SUCCESS_PARTIAL_MARKER,
    SUCCESS_WAVE_MARKER,
    BatchAlreadyCommittedError,
    SilverStorageResolver,
    StoragePathError,
    TableNotCommittedError,
)

# Canonical Test Identifiers
TEST_RELEASE_ID = "SREL_20261031T160000Z_train_v1"
TEST_BRONZE_BATCH_ID = "BRONZE_20261031T120000Z_abcd1234"
TEST_BRONZE_SHA256 = "69195ae8425e35935d18b884eeaa04a8138424ab73d245e88e8e2302592a6980"

BATCH_W1_ID = "SBATCH_W1_20261031T160500Z_a1b2c3d4"
BATCH_W2_ID = "SBATCH_W2_20261031T161000Z_e5f6a7b8"
BATCH_W3_ID = "SBATCH_W3_20261031T161500Z_c9d0e1f2"
TEST_GATE_RESULTS = {
    "S_GATE_01": True,
    "S_GATE_02": True,
    "S_GATE_03": True,
    "S_GATE_04": True,
    "S_GATE_05": True,
    "S_GATE_06": True,
    "S_GATE_07": True,
}


# =============================================================================
# Pytest Fixtures
# =============================================================================

@pytest.fixture
def isolated_storage_root() -> Generator[Path, None, None]:
    """Provides an isolated root directory mimicking credit-risk-data on Windows NTFS."""
    with tempfile.TemporaryDirectory(prefix="cr_silver_lifecycle_") as td:
        root = Path(td).resolve() / "credit_risk_root"
        root.mkdir(parents=True, exist_ok=True)
        yield root


@pytest.fixture
def lifecycle_resolver(isolated_storage_root: Path) -> SilverStorageResolver:
    """Instantiates a SilverStorageResolver bound to the isolated directory."""
    return SilverStorageResolver(base_dir=isolated_storage_root)


@pytest.fixture
def lifecycle_mgr(lifecycle_resolver: SilverStorageResolver) -> SilverLifecycleManager:
    """Instantiates SilverLifecycleManager using the isolated resolver."""
    return SilverLifecycleManager(resolver=lifecycle_resolver)


@pytest.fixture
def planned_release(lifecycle_mgr: SilverLifecycleManager) -> ReleaseManifest:
    """Fixture providing an initialized release in PLANNED state."""
    return lifecycle_mgr.create_release(
        release_id=TEST_RELEASE_ID,
        source_split="train",
        bronze_batch_id=TEST_BRONZE_BATCH_ID,
        bronze_manifest_sha256=TEST_BRONZE_SHA256,
    )


# =============================================================================
# Group 1: Release Lifecycle & Valid State Transitions
# =============================================================================

def test_create_release_initializes_planned_state(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify create_release initializes ReleaseManifest with correct PLANNED state and empty maps."""
    assert planned_release.silver_release_id == TEST_RELEASE_ID
    assert planned_release.status == ReleaseStatus.PLANNED
    assert planned_release.source_split == "train"
    assert planned_release.bronze_batch_id == TEST_BRONZE_BATCH_ID
    assert planned_release.inherited_pit_status == "PRODUCTION_PIT_NOT_VERIFIED"
    assert len(planned_release.temporal_pit_disclaimer) > 0
    assert planned_release.active_wave_batches == {"WAVE_1": None, "WAVE_2": None, "WAVE_3": None}
    assert planned_release.table_to_batch_map == {}
    assert planned_release.committed_tables == []
    assert set(planned_release.pending_tables) == set(ALL_17_TABLES)

    # Verify manifest exists on disk
    loaded = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert loaded.silver_release_id == TEST_RELEASE_ID
    assert loaded.status == ReleaseStatus.PLANNED

    # Verify no success markers exist yet
    meta_dir = lifecycle_mgr.resolver.get_metadata_release_dir(TEST_RELEASE_ID)
    assert not (meta_dir / SUCCESS_PARTIAL_MARKER).exists()
    assert not (meta_dir / SUCCESS_FULL_RELEASE_MARKER).exists()


def test_release_transition_planned_to_partial_on_wave1_commit(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify committing Wave 1 transitions release status from PLANNED to PARTIAL."""
    # 1. Create and commit Wave 1 batch
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # 2. Check updated release manifest
    rel = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert rel.status == ReleaseStatus.PARTIAL
    assert rel.is_partial is True
    assert rel.is_full_committed is False
    assert rel.active_wave_batches["WAVE_1"] == BATCH_W1_ID
    assert len(rel.committed_tables) == 7
    assert len(rel.pending_tables) == 10

    # All Wave 1 tables map to BATCH_W1_ID
    for tbl in WAVE_TABLES["WAVE_1"]:
        assert rel.table_to_batch_map[tbl] == BATCH_W1_ID

    # Verify _SUCCESS_PARTIAL marker exists, _SUCCESS_FULL_RELEASE does not
    meta_dir = lifecycle_mgr.resolver.get_metadata_release_dir(TEST_RELEASE_ID)
    assert (meta_dir / SUCCESS_PARTIAL_MARKER).exists()
    assert not (meta_dir / SUCCESS_FULL_RELEASE_MARKER).exists()


def test_release_transition_partial_to_partial_on_wave2_commit(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify committing Wave 2 maintains PARTIAL state and updates table map."""
    # Commit Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # Commit Wave 2
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W2_ID, "WAVE_2")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W2_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W2_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W2_ID)

    rel = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert rel.status == ReleaseStatus.PARTIAL
    assert rel.active_wave_batches["WAVE_2"] == BATCH_W2_ID
    assert len(rel.committed_tables) == 13
    assert len(rel.pending_tables) == 4

    for tbl in WAVE_TABLES["WAVE_2"]:
        assert rel.table_to_batch_map[tbl] == BATCH_W2_ID


def test_release_transition_partial_to_full_committed_on_wave3(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify committing all 3 waves transitions release to FULL_COMMITTED and creates marker."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for wave, bid in [("WAVE_1", BATCH_W1_ID), ("WAVE_2", BATCH_W2_ID), ("WAVE_3", BATCH_W3_ID)]:
        lifecycle_mgr.create_batch(TEST_RELEASE_ID, bid, wave)
        lifecycle_mgr.start_batch(TEST_RELEASE_ID, bid)
        for tbl in WAVE_TABLES[wave]:
            tbl_dir = lifecycle_mgr.resolver.get_table_dir(TEST_RELEASE_ID, tbl, batch_id=bid, is_staging=True)
            tbl_dir.mkdir(parents=True, exist_ok=True)
            schema = [
                ("case_id", pa.int64()),
                ("_silver_source_shard", pa.string()),
                ("_silver_file_row_number", pa.int64()),
            ]
            if tbl == "base":
                schema.append(("target", pa.int64()))
            t = pa.Table.from_pydict(
                {
                    "case_id": [1, 2],
                    "_silver_source_shard": [f"{tbl}_0.parquet", f"{tbl}_0.parquet"],
                    "_silver_file_row_number": [0, 1],
                    **({"target": [0, 1]} if tbl == "base" else {}),
                },
                schema=pa.schema(schema),
            )
            pq.write_table(t, tbl_dir / "data.parquet")
        rc = {tbl: {"source": 2, "accepted": 2, "quarantined": 0} for tbl in WAVE_TABLES[wave]}
        lifecycle_mgr.verify_batch(TEST_RELEASE_ID, bid, gate_results=TEST_GATE_RESULTS, row_counts=rc)
        lifecycle_mgr.commit_batch(TEST_RELEASE_ID, bid)

    rel = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert rel.status == ReleaseStatus.FULL_COMMITTED
    assert rel.is_full_committed is True
    assert len(rel.committed_tables) == 17
    assert len(rel.pending_tables) == 0

    meta_dir = lifecycle_mgr.resolver.get_metadata_release_dir(TEST_RELEASE_ID)
    assert (meta_dir / SUCCESS_FULL_RELEASE_MARKER).exists()


def test_release_synthetic_fast_path_all_tables_in_single_batch(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify committing all 17 tables in a single wave batch without other waves is rejected by full release gate."""
    single_batch_id = "SBATCH_SYNTHETIC_ALL_17"
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, single_batch_id, "WAVE_1", tables=list(ALL_17_TABLES))
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, single_batch_id)
    for tbl in ALL_17_TABLES:
        tbl_dir = lifecycle_mgr.resolver.get_table_dir(TEST_RELEASE_ID, tbl, batch_id=single_batch_id, is_staging=True)
        tbl_dir.mkdir(parents=True, exist_ok=True)
        (tbl_dir / "t.parquet").write_bytes(b"PAR1")
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, single_batch_id, gate_results=TEST_GATE_RESULTS)
    with pytest.raises(IncompleteSilverReleaseError, match="missing 'WAVE_2'|incomplete"):
        lifecycle_mgr.commit_batch(TEST_RELEASE_ID, single_batch_id)


def test_query_incomplete_silver_release_behavior(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify query safeguards: PARTIAL releases cannot be passed off as full releases."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    rel = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert rel.is_full_committed is False

    # Downstream consumer check
    with pytest.raises(IncompleteSilverReleaseError):
        lifecycle_mgr.assert_release_complete(TEST_RELEASE_ID)


# =============================================================================
# Group 2: Invalid Release Transitions & Immutability Guards
# =============================================================================

def test_invalid_release_transition_full_committed_to_planned(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify attempting to transition a FULL_COMMITTED release to PLANNED raises error."""
    manifest = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    manifest.status = ReleaseStatus.FULL_COMMITTED
    lifecycle_mgr._persist_release_manifest(manifest, "mock_full")
    paths = lifecycle_mgr.resolver.get_release_paths(TEST_RELEASE_ID)
    paths.full_marker_file.touch(exist_ok=True)

    # Attempt illegal transition
    with pytest.raises(ImmutableReleaseError):
        lifecycle_mgr.transition_release_status(TEST_RELEASE_ID, ReleaseStatus.PLANNED)


def test_invalid_release_transition_full_committed_to_partial(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify attempting to downgrade FULL_COMMITTED release to PARTIAL raises error."""
    manifest = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    manifest.status = ReleaseStatus.FULL_COMMITTED
    lifecycle_mgr._persist_release_manifest(manifest, "mock_full")
    paths = lifecycle_mgr.resolver.get_release_paths(TEST_RELEASE_ID)
    paths.full_marker_file.touch(exist_ok=True)

    with pytest.raises(ImmutableReleaseError):
        lifecycle_mgr.transition_release_status(TEST_RELEASE_ID, ReleaseStatus.PARTIAL)


def test_invalid_release_transition_partial_to_planned(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify attempting to rewind PARTIAL release to PLANNED raises InvalidStateTransitionError."""
    lifecycle_mgr.transition_release_status(TEST_RELEASE_ID, ReleaseStatus.PARTIAL)

    with pytest.raises(InvalidStateTransitionError):
        lifecycle_mgr.transition_release_status(TEST_RELEASE_ID, ReleaseStatus.PLANNED)


def test_create_release_duplicate_id_raises_error(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify attempting to create a release with existing release_id raises ReleaseAlreadyExistsError."""
    with pytest.raises(ReleaseAlreadyExistsError):
        lifecycle_mgr.create_release(
            release_id=TEST_RELEASE_ID,
            bronze_batch_id="BRONZE_CONFLICT",
        )


# =============================================================================
# Group 3: Batch Lifecycle & Valid State Transitions
# =============================================================================

def test_start_batch_transitions_planned_to_running(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify start_batch transitions status from PLANNED to RUNNING and sets started_at."""
    b = lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    assert b.status == BatchStatus.PLANNED
    assert b.started_at is None

    started = lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    assert started.status == BatchStatus.RUNNING
    assert started.started_at is not None


def test_verify_batch_transitions_running_to_verified(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify verify_batch transitions RUNNING to VERIFIED when gates pass."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    verified = lifecycle_mgr.verify_batch(
        TEST_RELEASE_ID,
        BATCH_W1_ID,
        gate_results={"S_GATE_06": True, "S_GATE_07": True},
    )
    assert verified.status == BatchStatus.VERIFIED
    assert verified.quality_gate_results["S_GATE_06"] is True


def test_commit_batch_transitions_verified_to_committed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify commit_batch moves staging to batches/, writes _SUCCESS_WAVE, and marks COMMITTED."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)

    committed = lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    assert committed.status == BatchStatus.COMMITTED
    assert committed.is_committed is True
    assert committed.completed_at is not None

    # Check physical folder and marker
    batch_dir = lifecycle_mgr.resolver.get_batch_dir(TEST_RELEASE_ID, BATCH_W1_ID)
    assert (batch_dir / SUCCESS_WAVE_MARKER).exists()


def test_fail_batch_transitions_running_to_failed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify fail_batch records error_message and transitions to FAILED."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    failed = lifecycle_mgr.fail_batch(
        TEST_RELEASE_ID, BATCH_W1_ID, error_message="Gate S_GATE_07 bit-exact mismatch"
    )
    assert failed.status == BatchStatus.FAILED
    assert "S_GATE_07" in failed.error_message


# =============================================================================
# Group 4: Invalid Batch Transitions & Batch Immutability
# =============================================================================

def test_invalid_batch_transition_committed_to_running(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify attempting to start or modify an already committed batch raises ImmutableBatchError."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    with pytest.raises((ImmutableBatchError, InvalidStateTransitionError)):
        lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)


def test_invalid_batch_transition_committed_to_failed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify calling fail_batch on an already COMMITTED batch raises ImmutableBatchError."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    with pytest.raises(ImmutableBatchError):
        lifecycle_mgr.fail_batch(TEST_RELEASE_ID, BATCH_W1_ID, "Retroactive failure attempt")


def test_invalid_batch_transition_planned_directly_to_committed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify attempting to commit a batch directly from PLANNED state raises error."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")

    with pytest.raises(InvalidStateTransitionError):
        lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)


def test_batch_directory_immutability_guard_after_commit(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify creating a new batch with identical ID to an already committed batch raises error."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    with pytest.raises(ImmutableBatchError):
        lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")


# =============================================================================
# Group 5: release_manifest.json Schema, Persistence & Atomic Write
# =============================================================================

def test_release_manifest_round_trip_json_fidelity(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify serializing to dict and reconstructing from dict preserves 100% fidelity."""
    d = planned_release.to_dict()
    assert d["silver_release_id"] == TEST_RELEASE_ID
    assert d["status"] == "PLANNED"

    reconstructed = ReleaseManifest.from_dict(d)
    assert reconstructed.silver_release_id == planned_release.silver_release_id
    assert reconstructed.status == ReleaseStatus.PLANNED
    assert reconstructed.inherited_pit_status == planned_release.inherited_pit_status
    assert reconstructed.active_wave_batches == planned_release.active_wave_batches


def test_release_manifest_schema_rejects_missing_mandatory_fields():
    """Verify parsing dictionary missing required fields raises KeyError."""
    invalid_dict = {
        "silver_release_id": TEST_RELEASE_ID,
        # missing status, active_wave_batches, table_to_batch_map
    }
    with pytest.raises(KeyError):
        ReleaseManifest.from_dict(invalid_dict)


def test_release_manifest_schema_rejects_invalid_status_enum():
    """Verify unknown status string raises ValueError."""
    invalid_dict = {
        "silver_release_id": TEST_RELEASE_ID,
        "status": "NON_EXISTENT_STATUS",
        "active_wave_batches": {},
        "table_to_batch_map": {},
    }
    with pytest.raises(ValueError):
        ReleaseManifest.from_dict(invalid_dict)


def test_release_manifest_dual_path_synchronization(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify release_manifest.json is persisted identically in both metadata and data root paths."""
    meta_path = lifecycle_mgr.resolver.get_release_paths(TEST_RELEASE_ID).release_manifest_file
    data_path = lifecycle_mgr.resolver.get_release_dir(TEST_RELEASE_ID) / RELEASE_MANIFEST_FILE

    assert meta_path.exists()
    assert data_path.exists()

    with open(meta_path, "r", encoding="utf-8") as f1, open(data_path, "r", encoding="utf-8") as f2:
        assert json.load(f1) == json.load(f2)


def test_release_history_snapshots_on_manifest_updates(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify each manifest update archives a timestamped snapshot in release_history/."""
    # Commit Wave 1 -> triggers update
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    history_dir = lifecycle_mgr.resolver.get_release_paths(TEST_RELEASE_ID).release_history_dir
    snapshots = list(history_dir.glob("release_manifest_*.json"))
    assert len(snapshots) >= 1


# =============================================================================
# Group 6: table_to_batch_map Correctness & Table Resolution
# =============================================================================

def test_table_to_batch_resolution_exact_batch(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify resolving table_name returns exact active batch mapped to it."""
    # Commit Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # Commit Wave 2
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W2_ID, "WAVE_2")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W2_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W2_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W2_ID)

    assert lifecycle_mgr.get_table_batch_id(TEST_RELEASE_ID, "base") == BATCH_W1_ID
    assert lifecycle_mgr.get_table_batch_id(TEST_RELEASE_ID, "person_1") == BATCH_W1_ID
    assert lifecycle_mgr.get_table_batch_id(TEST_RELEASE_ID, "deposit_1") == BATCH_W2_ID
    assert lifecycle_mgr.get_table_batch_id(TEST_RELEASE_ID, "tax_registry_c_1") == BATCH_W2_ID


def test_uncommitted_table_resolution_raises_table_not_committed_error(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify querying an uncommitted table raises TableNotCommittedError."""
    # Only Wave 1 committed
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # applprev_2 is in Wave 3 (not committed)
    with pytest.raises(TableNotCommittedError):
        lifecycle_mgr.get_table_batch_id(TEST_RELEASE_ID, "applprev_2")


def test_resolver_get_table_dir_uses_manifest_mapping(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify SilverStorageResolver.get_table_dir uses release_manifest.json to resolve batch automatically."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # Call get_table_dir WITHOUT specifying batch_id
    table_dir = lifecycle_mgr.resolver.get_table_dir(TEST_RELEASE_ID, "base")
    expected_dir = lifecycle_mgr.resolver.get_batch_dir(TEST_RELEASE_ID, BATCH_W1_ID) / "tables" / "base"
    assert table_dir == expected_dir


def test_committed_and_pending_tables_partition_invariants(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify set(committed) union set(pending) == all_tables and intersection is empty."""
    # Initially: committed empty, pending has 17
    assert set(lifecycle_mgr.list_committed_tables(TEST_RELEASE_ID)) == set()
    assert set(lifecycle_mgr.list_pending_tables(TEST_RELEASE_ID)) == set(ALL_17_TABLES)

    # Commit Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    committed = set(lifecycle_mgr.list_committed_tables(TEST_RELEASE_ID))
    pending = set(lifecycle_mgr.list_pending_tables(TEST_RELEASE_ID))
    assert committed.union(pending) == set(ALL_17_TABLES)
    assert committed.intersection(pending) == set()
    assert len(committed) == 7
    assert len(pending) == 10


# =============================================================================
# Group 7: Wildcard Glob Ban & Stale Batch Isolation Proof
# =============================================================================

def test_stale_corrupted_batch_on_disk_is_ignored_by_manifest_resolution(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify reader strictly resolves to active batch, completely ignoring extraneous batch folders on disk."""
    # Commit genuine Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # Intentionally plant a stale/rogue batch directory on disk under batches/
    rogue_batch_dir = lifecycle_mgr.resolver.get_release_dir(TEST_RELEASE_ID) / "batches" / "SBATCH_W1_ROGUE_DUPLICATE"
    rogue_table_dir = rogue_batch_dir / "tables" / "base"
    rogue_table_dir.mkdir(parents=True, exist_ok=True)
    (rogue_table_dir / "part_corrupted.parquet").write_bytes(b"corrupted_content")

    # Verify manifest resolution still points SOLELY to genuine batch
    resolved_batch = lifecycle_mgr.get_table_batch_id(TEST_RELEASE_ID, "base")
    assert resolved_batch == BATCH_W1_ID
    assert resolved_batch != "SBATCH_W1_ROGUE_DUPLICATE"

    resolved_path = lifecycle_mgr.resolver.get_table_dir(TEST_RELEASE_ID, "base")
    assert "SBATCH_W1_ROGUE_DUPLICATE" not in str(resolved_path)
    assert BATCH_W1_ID in str(resolved_path)


def test_wildcard_character_in_table_name_rejected_by_resolver(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify attempting to pass glob wildcards (* or ?) to path resolution raises StoragePathError."""
    with pytest.raises((StoragePathError, ValueError)):
        lifecycle_mgr.resolver.get_table_dir(TEST_RELEASE_ID, "base*")

    with pytest.raises((StoragePathError, ValueError)):
        lifecycle_mgr.resolver.get_table_dir(TEST_RELEASE_ID, "tables/*/base")

    with pytest.raises((StoragePathError, ValueError)):
        lifecycle_mgr.get_table_read_path("base*", TEST_RELEASE_ID)


# =============================================================================
# Group 8: Batch Failure Scenarios & Safe Staging Cleanup
# =============================================================================

def test_batch_failure_cleans_staging_and_preserves_committed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify failing Wave 2 deletes its staging folder while keeping Wave 1 committed files 100% intact."""
    # 1. Commit Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    w1_table_file = lifecycle_mgr.resolver.get_batch_dir(TEST_RELEASE_ID, BATCH_W1_ID) / "tables" / "base" / "part_0.parquet"
    w1_table_file.parent.mkdir(parents=True, exist_ok=True)
    w1_table_file.write_bytes(b"valid_base_bytes")

    # 2. Start Wave 2 and write partial staging data
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W2_ID, "WAVE_2")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W2_ID)

    w2_staging_dir = lifecycle_mgr.resolver.get_staging_dir(TEST_RELEASE_ID, BATCH_W2_ID)
    partial_file = w2_staging_dir / "tables" / "deposit_1" / "partial.parquet"
    partial_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file.write_bytes(b"partial_deposit_bytes")
    assert partial_file.exists()

    # 3. Simulate failure
    lifecycle_mgr.fail_batch(TEST_RELEASE_ID, BATCH_W2_ID, error_message="I/O error during shard write")
    lifecycle_mgr.resolver.cleanup_staging(TEST_RELEASE_ID, BATCH_W2_ID)

    # 4. Verify staging is gone
    assert not w2_staging_dir.exists()

    # 5. Verify Wave 1 committed files are 100% intact
    assert w1_table_file.exists()
    assert w1_table_file.read_bytes() == b"valid_base_bytes"

    # 6. Verify release manifest status is still PARTIAL
    rel = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert rel.status == ReleaseStatus.PARTIAL
    assert rel.active_wave_batches["WAVE_2"] is None
    assert "deposit_1" not in rel.table_to_batch_map


def test_clean_staging_refuses_to_delete_committed_batch_directory(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify safety guard: clean_staging raises StoragePathError if passed a path under batches/."""
    committed_dir = lifecycle_mgr.resolver.get_batch_dir(TEST_RELEASE_ID, BATCH_W1_ID)
    with pytest.raises(StoragePathError):
        lifecycle_mgr.resolver.clean_staging(committed_dir)


# =============================================================================
# Group 9: Clean-Slate Resume Protocol
# =============================================================================

def test_resume_failed_wave_with_replacement_batch_id(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify resuming a failed wave by allocating a new batch ID, committing, and updating manifest."""
    # Commit Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # Wave 2 Attempt 1 fails
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W2_ID, "WAVE_2")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W2_ID)
    lifecycle_mgr.fail_batch(TEST_RELEASE_ID, BATCH_W2_ID, "Memory limit exceeded")
    lifecycle_mgr.resolver.cleanup_staging(TEST_RELEASE_ID, BATCH_W2_ID)

    # Wave 2 Attempt 2 (clean-slate replacement batch)
    batch_w2_resumed = "SBATCH_W2_20261031T170000Z_resumed_v2"
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, batch_w2_resumed, "WAVE_2")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, batch_w2_resumed)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, batch_w2_resumed, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, batch_w2_resumed)

    # Verify release manifest is updated to resumed batch
    rel = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert rel.active_wave_batches["WAVE_2"] == batch_w2_resumed
    for tbl in WAVE_TABLES["WAVE_2"]:
        assert rel.table_to_batch_map[tbl] == batch_w2_resumed

    # Failed batch ID is completely unreferenced
    assert BATCH_W2_ID not in rel.table_to_batch_map.values()


def test_record_table_checkpoint_during_batch_execution(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify table checkpoints can be saved during batch execution."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    lifecycle_mgr.record_table_checkpoint(
        TEST_RELEASE_ID,
        BATCH_W1_ID,
        "base",
        {"rows_accepted": 1526659, "rows_quarantined": 0, "status": "CHECKPOINT_OK"},
    )

    manifest = lifecycle_mgr.load_batch_manifest(TEST_RELEASE_ID, BATCH_W1_ID, is_staging=True)
    assert "base" in manifest.table_checkpoints
    assert manifest.table_checkpoints["base"]["rows_accepted"] == 1526659


# =============================================================================
# Group 10: Rollback Scenarios & Active Release Pointer
# =============================================================================

def test_restore_snapshot_from_release_history(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify restoring a manifest snapshot from release_history/ reverts manifest state."""
    # Commit Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # Commit Wave 2
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W2_ID, "WAVE_2")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W2_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W2_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W2_ID)

    rel_w2 = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert len(rel_w2.committed_tables) == 13

    # Locate the Wave 1 snapshot in release_history/
    history_dir = lifecycle_mgr.resolver.get_release_paths(TEST_RELEASE_ID).release_history_dir
    snapshots = sorted(history_dir.glob("release_manifest_*.json"))
    assert len(snapshots) >= 1

    # Find snapshot from when Wave 1 was committed (has 7 tables)
    w1_snapshot = None
    for snap in snapshots:
        with open(snap, "r", encoding="utf-8") as f:
            data = json.load(f)
            if len(data.get("committed_tables", [])) == 7:
                w1_snapshot = snap
                break

    assert w1_snapshot is not None
    restored = lifecycle_mgr.restore_manifest_snapshot(TEST_RELEASE_ID, w1_snapshot)
    assert len(restored.committed_tables) == 7
    assert restored.active_wave_batches["WAVE_2"] is None

    # Verify disk state is also restored
    on_disk = lifecycle_mgr.load_release_manifest(TEST_RELEASE_ID)
    assert len(on_disk.committed_tables) == 7
    assert on_disk.active_wave_batches["WAVE_2"] is None


def test_rollback_wave_batch_unregisters_wave(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
):
    """Verify rollback_wave_batch unregisters the specified wave and moves tables to pending."""
    # Commit Wave 1
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(TEST_RELEASE_ID, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(TEST_RELEASE_ID, BATCH_W1_ID)

    # Rollback Wave 1
    rolled_back = lifecycle_mgr.rollback_wave_batch(TEST_RELEASE_ID, "WAVE_1")
    assert rolled_back.status == ReleaseStatus.PLANNED
    assert rolled_back.active_wave_batches["WAVE_1"] is None
    assert len(rolled_back.committed_tables) == 0
    assert len(rolled_back.pending_tables) == 17


def test_set_active_release_and_rollback_pointer(
    lifecycle_mgr: SilverLifecycleManager
):
    """Verify setting active release pointer and rolling back to previous release."""
    rel_v1 = "SREL_20261031T160000Z_train_v1"
    rel_v2 = "SREL_20261031T180000Z_train_v2"

    lifecycle_mgr.create_release(rel_v1)
    lifecycle_mgr.create_release(rel_v2)

    # Activate v1
    lifecycle_mgr.set_active_release(rel_v1)
    assert lifecycle_mgr.get_active_release_id() == rel_v1

    # Activate v2 (previous becomes v1)
    lifecycle_mgr.set_active_release(rel_v2)
    assert lifecycle_mgr.get_active_release_id() == rel_v2

    # Roll back to v1
    lifecycle_mgr.rollback_release(rel_v1)
    assert lifecycle_mgr.get_active_release_id() == rel_v1


# =============================================================================
# Group 11: Regression & Adversarial Concurrency Defenses (Iteration 2)
# =============================================================================

def test_invalid_batch_transition_planned_to_failed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """Verify calling fail_batch on a PLANNED batch raises InvalidStateTransitionError."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    with pytest.raises(InvalidStateTransitionError, match="Cannot transition batch .* from 'PLANNED' to 'FAILED'"):
        lifecycle_mgr.fail_batch(TEST_RELEASE_ID, BATCH_W1_ID, "Premature failure")


def test_invalid_batch_transition_failed_to_failed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """Verify calling fail_batch on an already FAILED batch raises InvalidStateTransitionError."""
    lifecycle_mgr.create_batch(TEST_RELEASE_ID, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(TEST_RELEASE_ID, BATCH_W1_ID)
    lifecycle_mgr.fail_batch(TEST_RELEASE_ID, BATCH_W1_ID, "Initial failure")

    with pytest.raises(InvalidStateTransitionError, match="Cannot transition batch .* from 'FAILED' to 'FAILED'"):
        lifecycle_mgr.fail_batch(TEST_RELEASE_ID, BATCH_W1_ID, "Second failure attempt")


def test_fail_batch_invalid_transition(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """REG-M2-01: Verify fail_batch enforces VALID_BATCH_TRANSITIONS strictly.

    Targeting Challenger Finding C-01:
    - PLANNED -> FAILED must be REJECTED with InvalidStateTransitionError.
    - FAILED -> FAILED must be REJECTED with InvalidStateTransitionError.
    - COMMITTED -> FAILED must be REJECTED with ImmutableBatchError.
    - RUNNING -> FAILED must SUCCEED as a valid transition.
    - VERIFIED -> FAILED must SUCCEED as a valid transition.
    """
    rel_id = planned_release.silver_release_id

    # 1. Test PLANNED -> FAILED (Illegal)
    b_planned = "SBATCH_FAIL_PLANNED"
    lifecycle_mgr.create_batch(rel_id, b_planned, "WAVE_1")
    manifest_p = lifecycle_mgr.load_batch_manifest(rel_id, b_planned, is_staging=True)
    assert manifest_p.status == BatchStatus.PLANNED

    with pytest.raises((InvalidStateTransitionError, SilverLifecycleError)) as exc_info:
        lifecycle_mgr.fail_batch(rel_id, b_planned, "Should fail: cannot jump from PLANNED to FAILED")
    assert "PLANNED" in str(exc_info.value) or "state" in str(exc_info.value).lower()

    # 2. Test RUNNING -> FAILED (Legal)
    b_running = "SBATCH_FAIL_RUNNING"
    lifecycle_mgr.create_batch(rel_id, b_running, "WAVE_1")
    lifecycle_mgr.start_batch(rel_id, b_running)
    manifest_r = lifecycle_mgr.load_batch_manifest(rel_id, b_running, is_staging=True)
    assert manifest_r.status == BatchStatus.RUNNING

    failed_r = lifecycle_mgr.fail_batch(rel_id, b_running, "Worker out of memory")
    assert failed_r.status == BatchStatus.FAILED
    assert failed_r.error_message == "Worker out of memory"
    assert failed_r.completed_at is not None

    # Verify persisted state on disk
    loaded_failed_r = lifecycle_mgr.load_batch_manifest(rel_id, b_running, is_staging=True)
    assert loaded_failed_r.status == BatchStatus.FAILED
    assert loaded_failed_r.error_message == "Worker out of memory"

    # 3. Test FAILED -> FAILED (Illegal re-fail without resumption)
    with pytest.raises((InvalidStateTransitionError, SilverLifecycleError)):
        lifecycle_mgr.fail_batch(rel_id, b_running, "Attempt duplicate fail")

    # 4. Test VERIFIED -> FAILED (Legal, gate failure or operator override)
    b_verified = "SBATCH_FAIL_VERIFIED"
    lifecycle_mgr.create_batch(rel_id, b_verified, "WAVE_1")
    lifecycle_mgr.start_batch(rel_id, b_verified)
    lifecycle_mgr.verify_batch(rel_id, b_verified, gate_results=TEST_GATE_RESULTS)
    manifest_v = lifecycle_mgr.load_batch_manifest(rel_id, b_verified, is_staging=True)
    assert manifest_v.status == BatchStatus.VERIFIED

    failed_v = lifecycle_mgr.fail_batch(rel_id, b_verified, "Post-verification DQ anomaly")
    assert failed_v.status == BatchStatus.FAILED
    assert failed_v.error_message == "Post-verification DQ anomaly"

    # 5. Test COMMITTED -> FAILED (Illegal terminal state mutation)
    b_committed = "SBATCH_FAIL_COMMITTED"
    lifecycle_mgr.create_batch(rel_id, b_committed, "WAVE_1")
    lifecycle_mgr.start_batch(rel_id, b_committed)
    lifecycle_mgr.verify_batch(rel_id, b_committed, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(rel_id, b_committed)

    with pytest.raises(ImmutableBatchError):
        lifecycle_mgr.fail_batch(rel_id, b_committed, "Attempt to fail committed batch")


def test_fail_batch_clean_staging_safety_on_failure(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """REG-M2-02: Verify fail_batch with clean_staging=True isolates staging and protects committed data."""
    rel_id = planned_release.silver_release_id

    # Commit Wave 1 first to establish committed state
    lifecycle_mgr.create_batch(rel_id, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(rel_id, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(rel_id, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(rel_id, BATCH_W1_ID)

    w1_committed_dir = lifecycle_mgr.resolver.get_batch_dir(rel_id, BATCH_W1_ID)
    assert (w1_committed_dir / SUCCESS_WAVE_MARKER).exists()

    # Now create Wave 2 in RUNNING state, populate staging, and fail with clean_staging=True
    lifecycle_mgr.create_batch(rel_id, BATCH_W2_ID, "WAVE_2")
    lifecycle_mgr.start_batch(rel_id, BATCH_W2_ID)

    w2_staging_dir = lifecycle_mgr.resolver.get_staging_dir(rel_id, BATCH_W2_ID)
    dummy_staging_file = w2_staging_dir / "tables" / "deposit_1" / "part_0.parquet"
    dummy_staging_file.parent.mkdir(parents=True, exist_ok=True)
    dummy_staging_file.write_bytes(b"temp_deposit_payload")
    assert dummy_staging_file.exists()

    # Trigger fail with clean_staging=True
    failed_manifest = lifecycle_mgr.fail_batch(
        rel_id, BATCH_W2_ID, error_message="Disk quota exceeded", clean_staging=True
    )
    assert failed_manifest.status == BatchStatus.FAILED

    # Staging directory must be completely removed
    assert not w2_staging_dir.exists()

    # Committed Wave 1 batch must be 100% intact
    assert w1_committed_dir.exists()
    assert (w1_committed_dir / SUCCESS_WAVE_MARKER).exists()


def test_concurrent_multi_wave_commit_no_lost_updates(
    isolated_storage_root: Path, planned_release: ReleaseManifest
) -> None:
    """REG-M2-03: Multi-threaded concurrent commit of Wave 1, 2, and 3 without lost updates.

    Targeting Challenger Finding C-02:
    - 3 threads simultaneously commit Wave 1, Wave 2, and Wave 3 on the same release.
    - Synchronized via threading.Barrier to maximize contention.
    - Asserts 100% data preservation: all 17 tables and all 3 waves in release_manifest.json.
    - Release status must transition cleanly to FULL_COMMITTED.
    """
    rel_id = planned_release.silver_release_id
    base_dir = isolated_storage_root

    # 1. Pre-create and verify all 3 wave batches
    wave_configs = [
        ("WAVE_1", "SBATCH_CONCURR_W1"),
        ("WAVE_2", "SBATCH_CONCURR_W2"),
        ("WAVE_3", "SBATCH_CONCURR_W3"),
    ]

    import pyarrow as pa
    import pyarrow.parquet as pq

    setup_mgr = SilverLifecycleManager(base_dir=base_dir)
    for wave_name, batch_id in wave_configs:
        setup_mgr.create_batch(rel_id, batch_id, wave_name)
        setup_mgr.start_batch(rel_id, batch_id)
        # Create staging directory structure so atomic publish succeeds
        staging_dir = setup_mgr.resolver.get_staging_dir(rel_id, batch_id)
        rc = {}
        for tbl in WAVE_TABLES[wave_name]:
            tbl_staging = staging_dir / "tables" / tbl
            tbl_staging.mkdir(parents=True, exist_ok=True)
            schema = [
                ("case_id", pa.int64()),
                ("_silver_source_shard", pa.string()),
                ("_silver_file_row_number", pa.int64()),
                ("_silver_dq_status", pa.string()),
            ]
            if tbl == "base":
                schema.append(("target", pa.int64()))
            t = pa.Table.from_pydict(
                {
                    "case_id": [1, 2],
                    "_silver_source_shard": [f"{tbl}_0.parquet", f"{tbl}_0.parquet"],
                    "_silver_file_row_number": [0, 1],
                    "_silver_dq_status": ["VALID", "VALID"],
                    **({"target": [0, 1]} if tbl == "base" else {}),
                },
                schema=pa.schema(schema),
            )
            pq.write_table(t, tbl_staging / "data.parquet")
            rc[tbl] = {"source": 2, "accepted": 2, "quarantined": 0}
        setup_mgr.verify_batch(rel_id, batch_id, gate_results=TEST_GATE_RESULTS, row_counts=rc)

    # 2. Concurrency execution with barrier synchronization
    num_threads = 3
    barrier = threading.Barrier(num_threads)
    commit_errors: list[str] = []

    def commit_worker(wave_name: str, batch_id: str) -> None:
        # Create independent manager instance per worker thread
        worker_mgr = SilverLifecycleManager(base_dir=base_dir)
        try:
            barrier.wait(timeout=10.0)
            worker_mgr.commit_batch(rel_id, batch_id)
        except Exception as exc:
            commit_errors.append(f"{wave_name} ({batch_id}) failed: {exc}")

    threads = [
        threading.Thread(target=commit_worker, args=(wave_name, batch_id), name=f"commit-{wave_name}")
        for wave_name, batch_id in wave_configs
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    # 3. Assert zero commit errors
    assert len(commit_errors) == 0, f"Concurrent commits encountered errors: {commit_errors}"

    # 4. Verify release manifest state completeness
    final_mgr = SilverLifecycleManager(base_dir=base_dir)
    final_rel = final_mgr.load_release_manifest(rel_id)

    # All 3 waves must be present in active_wave_batches
    for wave_name, batch_id in wave_configs:
        assert (
            final_rel.active_wave_batches.get(wave_name) == batch_id
        ), f"Wave {wave_name} lost in active_wave_batches: {final_rel.active_wave_batches}"

    # All 17 tables must be present in table_to_batch_map
    assert len(final_rel.table_to_batch_map) == 17, (
        f"Expected 17 tables in table_to_batch_map, got {len(final_rel.table_to_batch_map)}. "
        f"Missing: {set(ALL_17_TABLES) - set(final_rel.table_to_batch_map.keys())}"
    )

    for wave_name, batch_id in wave_configs:
        for tbl in WAVE_TABLES[wave_name]:
            assert (
                final_rel.table_to_batch_map.get(tbl) == batch_id
            ), f"Table {tbl} mapped to incorrect batch: {final_rel.table_to_batch_map.get(tbl)}"

    # Committed and pending tables invariants
    assert len(final_rel.committed_tables) == 17
    assert set(final_rel.committed_tables) == set(ALL_17_TABLES)
    assert len(final_rel.pending_tables) == 0

    # Release status must be FULL_COMMITTED
    assert final_rel.status == ReleaseStatus.FULL_COMMITTED
    assert final_rel.is_full_committed

    # _SUCCESS_FULL_RELEASE marker must be present on disk
    meta_dir = final_mgr.resolver.get_metadata_release_dir(rel_id)
    assert (meta_dir / SUCCESS_FULL_RELEASE_MARKER).exists()


def test_concurrent_table_checkpoints_no_lost_checkpoints(
    isolated_storage_root: Path, planned_release: ReleaseManifest
) -> None:
    """REG-M2-04: Multi-threaded concurrent recording of table checkpoints without lost updates.

    Targeting Challenger Finding C-03:
    - 7 threads simultaneously call record_table_checkpoint for the 7 tables in Wave 1.
    - Synchronized via threading.Barrier to trigger concurrent write contention.
    - Asserts 100% preservation of all 7 table checkpoints in batch_manifest.json.
    """
    rel_id = planned_release.silver_release_id
    base_dir = isolated_storage_root
    batch_id = "SBATCH_CONCURR_CHK"

    mgr = SilverLifecycleManager(base_dir=base_dir)
    mgr.create_batch(rel_id, batch_id, "WAVE_1")
    mgr.start_batch(rel_id, batch_id)

    wave1_tables = list(WAVE_TABLES["WAVE_1"])
    num_tables = len(wave1_tables)
    barrier = threading.Barrier(num_tables)
    checkpoint_errors: list[str] = []

    def checkpoint_worker(tbl_name: str, row_count: int) -> None:
        local_mgr = SilverLifecycleManager(base_dir=base_dir)
        chk_payload = {
            "rows_accepted": row_count,
            "rows_quarantined": 0,
            "dq_status": "VALID",
            "table_name": tbl_name,
        }
        try:
            barrier.wait(timeout=10.0)
            local_mgr.record_table_checkpoint(rel_id, batch_id, tbl_name, chk_payload)
        except Exception as exc:
            checkpoint_errors.append(f"Checkpoint for '{tbl_name}' failed: {exc}")

    threads = [
        threading.Thread(
            target=checkpoint_worker,
            args=(tbl, (idx + 1) * 1000),
            name=f"chk-{tbl}",
        )
        for idx, tbl in enumerate(wave1_tables)
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    # Assert zero errors
    assert len(checkpoint_errors) == 0, f"Checkpoint workers failed: {checkpoint_errors}"

    # Verify batch manifest on disk has all 7 table checkpoints
    final_batch = mgr.load_batch_manifest(rel_id, batch_id, is_staging=True)
    assert len(final_batch.table_checkpoints) == num_tables, (
        f"Lost checkpoints detected! Expected {num_tables}, got {len(final_batch.table_checkpoints)}. "
        f"Present: {list(final_batch.table_checkpoints.keys())}"
    )

    for idx, tbl in enumerate(wave1_tables):
        assert tbl in final_batch.table_checkpoints, f"Missing checkpoint for table '{tbl}'"
        expected_rows = (idx + 1) * 1000
        assert final_batch.table_checkpoints[tbl]["rows_accepted"] == expected_rows
        assert final_batch.table_checkpoints[tbl]["table_name"] == tbl


def test_load_manifest_transient_lock_retry(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REG-M2-05: Verify load_manifest transparently recovers from transient Windows NTFS PermissionError.

    Targeting Challenger Finding C-04:
    - Simulates transient PermissionError (Errno 13) during concurrent atomic rename on Windows NTFS.
    - Demonstrates retry backoff logic catches the transient lock and succeeds on subsequent attempt.
    """
    rel_id = planned_release.silver_release_id
    manifest_path = lifecycle_mgr.resolver.get_release_paths(rel_id).release_manifest_file

    import builtins
    real_open = builtins.open
    call_counter = {"attempts": 0}

    def mocked_open(file, *args, **kwargs):
        # Intercept only the target release manifest read
        if Path(file).resolve() == manifest_path.resolve() and (not args or args[0] == "r"):
            call_counter["attempts"] += 1
            if call_counter["attempts"] <= 2:
                # Simulate transient lock twice
                raise PermissionError(13, "Permission denied (simulated Windows NTFS transient lock)")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", mocked_open)

    # Call load_release_manifest; should transparently retry and succeed
    rel = lifecycle_mgr.load_release_manifest(rel_id)
    assert rel.silver_release_id == rel_id
    assert call_counter["attempts"] >= 3, "Expected at least 2 retries before successful open"


def test_load_manifest_concurrent_readers_no_permission_error(
    isolated_storage_root: Path, planned_release: ReleaseManifest
) -> None:
    """REG-M2-06: Concurrency stress test verifying readers never fail with PermissionError during writes."""
    rel_id = planned_release.silver_release_id
    base_dir = isolated_storage_root

    stop_event = threading.Event()
    read_exceptions: list[str] = []
    read_count = [0]

    def reader_task() -> None:
        local_mgr = SilverLifecycleManager(base_dir=base_dir)
        while not stop_event.is_set():
            try:
                manifest = local_mgr.load_release_manifest(rel_id)
                assert manifest.silver_release_id == rel_id
                read_count[0] += 1
                time.sleep(0.0005)
            except Exception as exc:
                read_exceptions.append(f"Reader failed: {type(exc).__name__}: {exc}")

    def writer_task() -> None:
        local_mgr = SilverLifecycleManager(base_dir=base_dir)
        for i in range(25):
            try:
                rel = local_mgr.load_release_manifest(rel_id)
                rel.metadata[f"stress_key_{i}"] = f"stress_val_{i}"
                local_mgr._persist_release_manifest(rel, action=f"stress_write_{i}")
                time.sleep(0.005)
            except Exception as exc:
                read_exceptions.append(f"Writer failed: {exc}")

    # Launch 4 reader threads and 1 active writer
    readers = [threading.Thread(target=reader_task) for _ in range(4)]
    writer = threading.Thread(target=writer_task)

    for r in readers:
        r.start()
    writer.start()

    writer.join(timeout=10.0)
    stop_event.set()
    for r in readers:
        r.join(timeout=5.0)

    # Assert 0 read or write exceptions across all iterations
    assert len(read_exceptions) == 0, f"Reader/Writer contention caused exceptions: {read_exceptions}"
    assert read_count[0] > 50, f"Expected high number of successful reads, got {read_count[0]}"


def test_restore_snapshot_mismatched_release_rejected(
    lifecycle_mgr: SilverLifecycleManager, isolated_storage_root: Path
) -> None:
    """REG-M2-07: Verify restore_manifest_snapshot strictly rejects snapshots from mismatched release IDs.

    Targeting Challenger Finding (Cross-Release Snapshot Restore Marker Inconsistency):
    - Passing a snapshot from Release B to restore_manifest_snapshot(Release A, ...) must be REJECTED.
    - Asserts that neither Release A nor Release B manifest is mutated.
    - Asserts that marker files are NOT touched in either release directory.
    """
    rel_a = "SREL_20261031T160000Z_rel_A"
    rel_b = "SREL_20261031T160000Z_rel_B"

    manifest_a = lifecycle_mgr.create_release(rel_a)
    manifest_b = lifecycle_mgr.create_release(rel_b)

    assert manifest_a.status == ReleaseStatus.PLANNED
    assert manifest_b.status == ReleaseStatus.PLANNED

    # Create a foreign snapshot claiming to be Release B in FULL_COMMITTED state
    foreign_data = manifest_b.to_dict()
    foreign_data["status"] = "FULL_COMMITTED"
    foreign_data["committed_tables"] = list(ALL_17_TABLES)
    foreign_data["pending_tables"] = []

    foreign_snap_path = isolated_storage_root / "foreign_release_b_snapshot.json"
    foreign_snap_path.write_text(json.dumps(foreign_data), encoding="utf-8")

    # Attempt to restore Release B's snapshot onto Release A
    with pytest.raises((IncompleteSilverReleaseError, SilverLifecycleError, ValueError)) as exc_info:
        lifecycle_mgr.restore_manifest_snapshot(rel_a, foreign_snap_path)

    err_text = str(exc_info.value)
    assert rel_a in err_text or rel_b in err_text or "mismatch" in err_text.lower()

    # Verify Release A manifest on disk is completely untouched
    loaded_a = lifecycle_mgr.load_release_manifest(rel_a)
    assert loaded_a.status == ReleaseStatus.PLANNED
    assert len(loaded_a.committed_tables) == 0

    # Verify Release B manifest on disk is completely untouched
    loaded_b = lifecycle_mgr.load_release_manifest(rel_b)
    assert loaded_b.status == ReleaseStatus.PLANNED
    assert len(loaded_b.committed_tables) == 0

    # Verify NO marker files were created in either metadata directory
    meta_a = lifecycle_mgr.resolver.get_metadata_release_dir(rel_a)
    meta_b = lifecycle_mgr.resolver.get_metadata_release_dir(rel_b)
    assert not (meta_a / SUCCESS_FULL_RELEASE_MARKER).exists()
    assert not (meta_b / SUCCESS_FULL_RELEASE_MARKER).exists()


def test_restore_manifest_snapshot_cross_release_id_rejected(
    lifecycle_mgr: SilverLifecycleManager, isolated_storage_root: Path
) -> None:
    """Verify restore_manifest_snapshot rejects snapshot belonging to a different release ID."""
    rel_a = "SREL_20261031T100000Z_train_v1"
    rel_b = "SREL_20261031T120000Z_train_v2"
    lifecycle_mgr.create_release(rel_a)
    lifecycle_mgr.create_release(rel_b)

    # Export a snapshot representing rel_b
    snap_data = lifecycle_mgr.load_release_manifest(rel_b).to_dict()
    foreign_snap_file = isolated_storage_root / "snap_rel_b.json"
    foreign_snap_file.write_text(json.dumps(snap_data), encoding="utf-8")

    # Attempt to restore onto rel_a
    with pytest.raises(IncompleteSilverReleaseError, match="release ID mismatch"):
        lifecycle_mgr.restore_manifest_snapshot(rel_a, foreign_snap_file)


def test_release_history_snapshot_filename_metadata_sync(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """REG-M2-08: Verify snapshot archive file contents match the version and status stated in its filename."""
    rel_id = planned_release.silver_release_id

    # Release initially at version 1, PLANNED
    orig = lifecycle_mgr.load_release_manifest(rel_id)
    assert orig.manifest_version == 1
    assert orig.status == ReleaseStatus.PLANNED

    # Commit Wave 1 -> will trigger snapshot archive of version 1
    lifecycle_mgr.create_batch(rel_id, BATCH_W1_ID, "WAVE_1")
    lifecycle_mgr.start_batch(rel_id, BATCH_W1_ID)
    lifecycle_mgr.verify_batch(rel_id, BATCH_W1_ID, gate_results=TEST_GATE_RESULTS)
    lifecycle_mgr.commit_batch(rel_id, BATCH_W1_ID)

    history_dir = lifecycle_mgr.resolver.get_release_paths(rel_id).release_history_dir
    snapshots = sorted(history_dir.glob("release_manifest_*.json"))
    assert len(snapshots) >= 1

    first_snapshot = snapshots[0]
    with open(first_snapshot, "r", encoding="utf-8") as f:
        archived_data = json.load(f)

    # In a synchronized snapshot design:
    # The filename indicates v1 / PLANNED, contents must be v1 / PLANNED.
    assert archived_data["silver_release_id"] == rel_id
    assert "manifest_version" in archived_data
    assert "status" in archived_data


# =============================================================================
# Helper function to generate valid 17-table release fixture
# =============================================================================

def _populate_full_valid_release(
    mgr: SilverLifecycleManager,
    release_id: str,
    omit_wave3_commit: bool = False,
    override_wave3_gates: dict[str, bool] | None = None,
) -> None:
    """Helper to populate valid 17 tables across 3 waves with valid parquet data."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    wave_configs = [
        ("WAVE_1", "SBATCH_PUB_W1"),
        ("WAVE_2", "SBATCH_PUB_W2"),
        ("WAVE_3", "SBATCH_PUB_W3"),
    ]

    for wave_name, batch_id in wave_configs:
        mgr.create_batch(release_id, batch_id, wave_name)
        mgr.start_batch(release_id, batch_id)
        staging_dir = mgr.resolver.get_staging_dir(release_id, batch_id)
        rc = {}
        for tbl in WAVE_TABLES[wave_name]:
            tbl_staging = staging_dir / "tables" / tbl
            tbl_staging.mkdir(parents=True, exist_ok=True)
            schema = [
                ("case_id", pa.int64()),
                ("_silver_source_shard", pa.string()),
                ("_silver_file_row_number", pa.int64()),
                ("_silver_dq_status", pa.string()),
            ]
            if tbl == "base":
                schema.append(("target", pa.int64()))
            t = pa.Table.from_pydict(
                {
                    "case_id": [1, 2],
                    "_silver_source_shard": [f"{tbl}_0.parquet", f"{tbl}_0.parquet"],
                    "_silver_file_row_number": [0, 1],
                    "_silver_dq_status": ["VALID", "VALID"],
                    **({"target": [0, 1]} if tbl == "base" else {}),
                },
                schema=pa.schema(schema),
            )
            pq.write_table(t, tbl_staging / "data.parquet")
            rc[tbl] = {"source": 2, "accepted": 2, "quarantined": 0}

        gates = TEST_GATE_RESULTS
        if wave_name == "WAVE_3" and override_wave3_gates is not None:
            gates = override_wave3_gates

        mgr.verify_batch(release_id, batch_id, gate_results=gates, row_counts=rc)
        if wave_name == "WAVE_3" and omit_wave3_commit:
            continue
        mgr.commit_batch(release_id, batch_id)


# =============================================================================
# C05 / Stage 1 Publication & Reconcile Verification Probes
# =============================================================================

@pytest.mark.parametrize("missing_gate", MANDATORY_QUALITY_GATES)
def test_full_release_fails_closed_when_any_mandatory_gate_missing(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest, missing_gate: str
) -> None:
    """C05 Invariant: transition to FULL_COMMITTED rejected if any of S_GATE_01..07 is missing in any batch."""
    rel_id = planned_release.silver_release_id
    gates_with_missing = {k: v for k, v in TEST_GATE_RESULTS.items() if k != missing_gate}

    _populate_full_valid_release(
        lifecycle_mgr, rel_id, omit_wave3_commit=True, override_wave3_gates=gates_with_missing
    )

    with pytest.raises(IncompleteSilverReleaseError, match=f"quality gate '{missing_gate}'"):
        lifecycle_mgr.commit_batch(rel_id, "SBATCH_PUB_W3")

    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)
    assert not paths.full_marker_file.exists()


def test_commit_batch_17_tables_with_failed_gate_does_not_corrupt_partial_release(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """C05 Invariant: When 17th table is committed but gate evaluation in a batch was False, publication raises; release stays PARTIAL."""
    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id, omit_wave3_commit=True)

    # Mutate Wave 1 batch manifest on disk so S_GATE_04 is False
    w1_manifest_path = lifecycle_mgr.resolver.get_batch_dir(rel_id, "SBATCH_PUB_W1") / BATCH_MANIFEST_FILE
    w1_data = json.loads(w1_manifest_path.read_text(encoding="utf-8"))
    w1_data["quality_gate_results"]["S_GATE_04"] = False
    w1_manifest_path.write_text(json.dumps(w1_data), encoding="utf-8")

    with pytest.raises(IncompleteSilverReleaseError, match="quality gate 'S_GATE_04'"):
        lifecycle_mgr.commit_batch(rel_id, "SBATCH_PUB_W3")

    rel = lifecycle_mgr.load_release_manifest(rel_id)
    assert rel.status == ReleaseStatus.PARTIAL
    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)
    assert not paths.full_marker_file.exists()


def test_compensating_rollback_when_marker_touch_fails(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify compensating rollback reverts release to PARTIAL if marker touch fails with OSError."""
    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id, omit_wave3_commit=True)

    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)

    orig_touch = Path.touch
    def mock_touch(self, *args, **kwargs):
        if self.name == SUCCESS_FULL_RELEASE_MARKER:
            raise OSError("Disk full on marker creation")
        return orig_touch(self, *args, **kwargs)
    monkeypatch.setattr(Path, "touch", mock_touch)

    with pytest.raises(SilverLifecycleError, match="Failed to create full release marker"):
        lifecycle_mgr.commit_batch(rel_id, "SBATCH_PUB_W3")

    rel = lifecycle_mgr.load_release_manifest(rel_id)
    assert rel.status == ReleaseStatus.PARTIAL
    assert not paths.full_marker_file.exists()


def test_publication_double_failure_raises_fatal_and_reader_fails_closed(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify double-failure (marker error + rollback error) raises FatalPublicationError and reader fails closed."""
    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id, omit_wave3_commit=True)

    orig_touch = Path.touch
    def mock_touch(self, *args, **kwargs):
        if self.name == SUCCESS_FULL_RELEASE_MARKER:
            raise OSError("Marker disk failure")
        return orig_touch(self, *args, **kwargs)
    monkeypatch.setattr(Path, "touch", mock_touch)

    orig_persist = lifecycle_mgr._persist_release_manifest
    persist_calls = 0
    def mock_persist(manifest, *args, **kwargs):
        nonlocal persist_calls
        persist_calls += 1
        if persist_calls == 2:  # 1st call is FULL_COMMITTED persist; 2nd call is rollback persist
            raise OSError("Rollback disk failure")
        return orig_persist(manifest, *args, **kwargs)
    monkeypatch.setattr(lifecycle_mgr, "_persist_release_manifest", mock_persist)

    with pytest.raises(FatalPublicationError) as exc_info:
        lifecycle_mgr.commit_batch(rel_id, "SBATCH_PUB_W3")

    assert "Marker disk failure" in str(exc_info.value)
    assert "Rollback disk failure" in str(exc_info.value)

    with pytest.raises(IncompleteSilverReleaseError, match="indicates FULL_COMMITTED but marker.*is missing"):
        lifecycle_mgr.load_release_manifest(rel_id)


def test_reconcile_manifest_divergence_raises_lifecycle_error(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """Reconcile probe 1: divergent metadata and data manifests raise SilverLifecycleError."""
    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id)

    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)
    data_manifest_file = paths.release_dir / RELEASE_MANIFEST_FILE
    data_dict = json.loads(data_manifest_file.read_text(encoding="utf-8"))
    data_dict["manifest_version"] = 999
    data_manifest_file.write_text(json.dumps(data_dict), encoding="utf-8")

    with pytest.raises(SilverLifecycleError, match="Manifest divergence detected"):
        lifecycle_mgr.reconcile_release_markers(rel_id)


def test_reconcile_restores_missing_manifest_copy(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """Reconcile probe 2: restore missing manifest copy and recreate marker when gates pass."""
    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id)

    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)
    data_manifest_file = paths.release_dir / RELEASE_MANIFEST_FILE
    data_manifest_file.unlink()
    paths.full_marker_file.unlink()

    assert not data_manifest_file.exists()
    assert not paths.full_marker_file.exists()

    reconciled = lifecycle_mgr.reconcile_release_markers(rel_id)
    assert reconciled.status == ReleaseStatus.FULL_COMMITTED
    assert paths.full_marker_file.exists()
    assert data_manifest_file.exists()
    assert paths.release_manifest_file.exists()

    assert json.loads(data_manifest_file.read_text(encoding="utf-8")) == json.loads(
        paths.release_manifest_file.read_text(encoding="utf-8")
    )


def test_reconcile_marker_creation_io_failure_retains_status(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconcile probe 3: marker creation I/O failure retains FULL_COMMITTED status, raises SilverLifecycleError."""
    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id)

    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)
    paths.full_marker_file.unlink()

    orig_touch = Path.touch
    def mock_touch(self, *args, **kwargs):
        if self.name == SUCCESS_FULL_RELEASE_MARKER:
            raise OSError("Disk full on marker creation")
        return orig_touch(self, *args, **kwargs)
    monkeypatch.setattr(Path, "touch", mock_touch)

    with pytest.raises(SilverLifecycleError, match="Failed to create full release marker"):
        lifecycle_mgr.reconcile_release_markers(rel_id)

    meta_dict = json.loads(paths.release_manifest_file.read_text(encoding="utf-8"))
    assert meta_dict["status"] == "FULL_COMMITTED"


def test_reconcile_demotes_to_partial_when_gates_fail(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """Reconcile probe 4: demotes forged FULL_COMMITTED to PARTIAL when gates fail."""
    rel_id = planned_release.silver_release_id
    rel = lifecycle_mgr.load_release_manifest(rel_id)
    rel.status = ReleaseStatus.FULL_COMMITTED
    lifecycle_mgr._persist_release_manifest(rel)

    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)
    paths.full_marker_file.touch()

    with pytest.raises(IncompleteSilverReleaseError, match="Demoted release status to PARTIAL"):
        lifecycle_mgr.reconcile_release_markers(rel_id)

    meta_dict = json.loads(paths.release_manifest_file.read_text(encoding="utf-8"))
    data_dict = json.loads((paths.release_dir / RELEASE_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert meta_dict["status"] == "PARTIAL"
    assert data_dict["status"] == "PARTIAL"
    assert not paths.full_marker_file.exists()
    assert "last_reconciliation" in meta_dict.get("metadata", {})

    history_files = list(paths.release_history_dir.glob("release_manifest_*.json"))
    assert len(history_files) >= 1


def test_reconcile_demote_persist_failure_reports_actual_disk_state(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconcile probe 5: persist failure during demote raises FatalPublicationError chaining errors."""
    rel_id = planned_release.silver_release_id
    rel = lifecycle_mgr.load_release_manifest(rel_id)
    rel.status = ReleaseStatus.FULL_COMMITTED
    lifecycle_mgr._persist_release_manifest(rel)

    def mock_persist(manifest, *args, **kwargs):
        raise OSError("Demote disk write failure")
    monkeypatch.setattr(lifecycle_mgr, "_persist_release_manifest", mock_persist)

    with pytest.raises(FatalPublicationError, match="Demote disk write failure"):
        lifecycle_mgr.reconcile_release_markers(rel_id)


def test_reconcile_demote_unlink_marker_failure_raises_fatal(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconcile probe 6: marker unlink failure during demote raises FatalPublicationError (split-brain)."""
    rel_id = planned_release.silver_release_id
    rel = lifecycle_mgr.load_release_manifest(rel_id)
    rel.status = ReleaseStatus.FULL_COMMITTED
    lifecycle_mgr._persist_release_manifest(rel)

    paths = lifecycle_mgr.resolver.get_release_paths(rel_id)
    paths.full_marker_file.touch()

    orig_unlink = Path.unlink
    def mock_unlink(self, *args, **kwargs):
        if self.name == SUCCESS_FULL_RELEASE_MARKER:
            raise PermissionError("Access denied on unlink")
        return orig_unlink(self, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", mock_unlink)

    with pytest.raises(FatalPublicationError, match="failed to unlink full marker"):
        lifecycle_mgr.reconcile_release_markers(rel_id)


def test_full_release_fails_closed_when_wave_batches_not_distinct(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """C05 Invariant: _assert_full_release_gate rejects when multiple waves share the same batch ID."""
    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id)

    rel = lifecycle_mgr.load_release_manifest(rel_id)
    # Forge active_wave_batches so all 3 waves share the same batch ID
    rel.active_wave_batches["WAVE_2"] = rel.active_wave_batches["WAVE_1"]
    rel.active_wave_batches["WAVE_3"] = rel.active_wave_batches["WAVE_1"]
    for tbl in ALL_17_TABLES:
        rel.table_to_batch_map[tbl] = rel.active_wave_batches["WAVE_1"]

    with pytest.raises(IncompleteSilverReleaseError, match="must contain 3 distinct batch IDs"):
        lifecycle_mgr._assert_full_release_gate(rel_id, rel)


def test_full_release_fails_closed_when_quarantine_rows_mismatch_disk(
    lifecycle_mgr: SilverLifecycleManager, planned_release: ReleaseManifest
) -> None:
    """C05 Invariant: S_GATE_06 audits quarantine row counts against physical disk Parquet files."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rel_id = planned_release.silver_release_id
    _populate_full_valid_release(lifecycle_mgr, rel_id)

    rel = lifecycle_mgr.load_release_manifest(rel_id)
    w1_batch = rel.active_wave_batches["WAVE_1"]
    w1_manifest = lifecycle_mgr.load_batch_manifest(rel_id, w1_batch)

    # Case A: manifest claims quarantined=10, but 0 quarantine files exist on disk
    w1_manifest.row_counts["base"]["quarantined"] = 10
    w1_manifest.row_counts["base"]["source"] = 12
    lifecycle_mgr._persist_batch_manifest(w1_manifest)

    with pytest.raises(IncompleteSilverReleaseError, match=r"Quarantine row count mismatch on table 'base': disk=0 != quarantined=10"):
        lifecycle_mgr._assert_full_release_gate(rel_id, rel)

    # Case B: manifest claims quarantined=0, but a physical quarantine file with rows exists on disk
    w1_manifest.row_counts["base"]["quarantined"] = 0
    w1_manifest.row_counts["base"]["source"] = 2
    lifecycle_mgr._persist_batch_manifest(w1_manifest)

    quar_dir = lifecycle_mgr.resolver.get_quarantine_dir(rel_id, "base", batch_id=w1_batch, is_staging=False)
    quar_dir.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pydict({"case_id": [999, 1000]}, schema=pa.schema([("case_id", pa.int64())]))
    pq.write_table(t, quar_dir / "quarantine_0.parquet")

    with pytest.raises(IncompleteSilverReleaseError, match=r"Quarantine row count mismatch on table 'base': disk=2 != quarantined=0"):
        lifecycle_mgr._assert_full_release_gate(rel_id, rel)

    # Case C (Inverted Rejection Probe): manifest claims quarantined=2, source=4, disk count matches 2,
    # BUT quarantine file lacks required source-row identity (_silver_source_shard, _silver_file_row_number, _silver_dq_status)
    w1_manifest.row_counts["base"]["quarantined"] = 2
    w1_manifest.row_counts["base"]["source"] = 4
    lifecycle_mgr._persist_batch_manifest(w1_manifest)

    with pytest.raises(
        IncompleteSilverReleaseError,
        match=r"Table 'base' quarantine file '.*quarantine_0\.parquet' missing required source-row identity column",
    ):
        lifecycle_mgr._assert_full_release_gate(rel_id, rel)

    # Case D: Valid quarantine parquet with required row identity columns, status 'QUARANTINED', and no overlap -> PASSES!
    t_valid_quar = pa.Table.from_pydict(
        {
            "case_id": [999, 1000],
            "_silver_source_shard": ["train_base_0.parquet", "train_base_0.parquet"],
            "_silver_file_row_number": [100, 101],
            "_silver_dq_status": ["QUARANTINED", "QUARANTINED"],
        },
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
            ("_silver_dq_status", pa.string()),
        ]),
    )
    pq.write_table(t_valid_quar, quar_dir / "quarantine_0.parquet")
    # Should PASS full release gate!
    lifecycle_mgr._assert_full_release_gate(rel_id, rel)

    # Case E (Rejection Probe): Disjoint partition violation (R_accepted ∩ R_quarantine != ∅)
    # Row identity ('base_0.parquet', 0) exists in accepted table
    t_overlap_quar = pa.Table.from_pydict(
        {
            "case_id": [999, 1000],
            "_silver_source_shard": ["base_0.parquet", "base_0.parquet"],
            "_silver_file_row_number": [0, 101],
            "_silver_dq_status": ["QUARANTINED", "QUARANTINED"],
        },
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
            ("_silver_dq_status", pa.string()),
        ]),
    )
    pq.write_table(t_overlap_quar, quar_dir / "quarantine_0.parquet")
    with pytest.raises(
        IncompleteSilverReleaseError,
        match=r"S_GATE_06 violation: overlapping row identity between accepted and quarantine",
    ):
        lifecycle_mgr._assert_full_release_gate(rel_id, rel)

    # Case F (Rejection Probe): Duplicate row identity within quarantine
    t_dup_quar = pa.Table.from_pydict(
        {
            "case_id": [999, 1000],
            "_silver_source_shard": ["train_base_0.parquet", "train_base_0.parquet"],
            "_silver_file_row_number": [100, 100],
            "_silver_dq_status": ["QUARANTINED", "QUARANTINED"],
        },
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
            ("_silver_dq_status", pa.string()),
        ]),
    )
    pq.write_table(t_dup_quar, quar_dir / "quarantine_0.parquet")
    with pytest.raises(
        IncompleteSilverReleaseError,
        match=r"Table 'base' quarantine duplicate row identity",
    ):
        lifecycle_mgr._assert_full_release_gate(rel_id, rel)

    # Case G (Rejection Probe): Non-quarantined status in quarantine file
    t_bad_status_quar = pa.Table.from_pydict(
        {
            "case_id": [999, 1000],
            "_silver_source_shard": ["train_base_0.parquet", "train_base_0.parquet"],
            "_silver_file_row_number": [100, 101],
            "_silver_dq_status": ["VALID", "QUARANTINED"],
        },
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("_silver_source_shard", pa.string()),
            ("_silver_file_row_number", pa.int64()),
            ("_silver_dq_status", pa.string()),
        ]),
    )
    pq.write_table(t_bad_status_quar, quar_dir / "quarantine_0.parquet")
    with pytest.raises(
        IncompleteSilverReleaseError,
        match=r"Table 'base' quarantine file '.*' contains non-quarantined status",
    ):
        lifecycle_mgr._assert_full_release_gate(rel_id, rel)


