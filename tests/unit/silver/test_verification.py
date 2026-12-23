"""Unit tests for Silver Release publication verification."""
from pathlib import Path
import pytest

from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    ReleaseStatus,
    SilverLifecycleManager,
    WAVE_TABLES,
)
from credit_risk.silver.storage import (
    SilverStorageResolver,
    SUCCESS_FULL_RELEASE_MARKER,
)
from credit_risk.silver.verification import (
    ReleaseVerificationResult,
    verify_silver_release_publication,
)

GATE_RESULTS_ALL_7 = {
    "S_GATE_01": True,
    "S_GATE_02": True,
    "S_GATE_03": True,
    "S_GATE_04": True,
    "S_GATE_05": True,
    "S_GATE_06": True,
    "S_GATE_07": True,
}


def _setup_full_release_fixture(
    lcm: SilverLifecycleManager,
    silver_resolver: SilverStorageResolver,
    release_id: str,
    bronze_batch_id: str | None = None,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    lcm.create_release(release_id, source_split="train", bronze_batch_id=bronze_batch_id)

    wave_configs = [
        ("WAVE_1", "SBATCH_VERIFY_W1"),
        ("WAVE_2", "SBATCH_VERIFY_W2"),
        ("WAVE_3", "SBATCH_VERIFY_W3"),
    ]

    for wave_name, batch_id in wave_configs:
        lcm.create_batch(release_id, batch_id, wave_name)
        lcm.start_batch(release_id, batch_id)
        staging_dir = lcm.resolver.get_staging_dir(release_id, batch_id)
        rc = {}
        for tbl in WAVE_TABLES[wave_name]:
            tbl_staging = staging_dir / "tables" / tbl
            tbl_staging.mkdir(parents=True, exist_ok=True)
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
            pq.write_table(t, tbl_staging / "data.parquet")
            rc[tbl] = {"source": 2, "accepted": 2, "quarantined": 0}

        lcm.verify_batch(release_id, batch_id, gate_results=GATE_RESULTS_ALL_7, row_counts=rc)
        lcm.commit_batch(release_id, batch_id)

    # Pinned split map
    diag_dir = silver_resolver.get_diagnostics_dir(release_id)
    diag_dir.mkdir(parents=True, exist_ok=True)
    sm_table = pa.Table.from_arrays(
        [
            pa.array(list(range(200))),
            pa.array(["TRAIN"] * 200),
            pa.array(["TRAIN_FIT"] * 200),
        ],
        names=["case_id", "internal_split", "internal_subsplit"],
    )
    pq.write_table(sm_table, diag_dir / "pinned_case_split_map.parquet")


def test_verify_silver_release_publication_passes_on_full_release(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verify verify_silver_release_publication succeeds when all 17 tables are committed."""
    release_id = "SREL_VERIFY_SUCCESS_001"
    lcm = SilverLifecycleManager(silver_resolver)

    _setup_full_release_fixture(lcm, silver_resolver, release_id, bronze_batch_id=None)
    lcm.set_active_release(release_id, source_split="train")

    result = verify_silver_release_publication(release_id, resolver=silver_resolver)
    assert result.is_valid is True
    assert len(result.errors) == 0
    assert result.release_status == ReleaseStatus.FULL_COMMITTED


def test_verify_silver_release_publication_detects_missing_tables(
    silver_resolver: SilverStorageResolver,
):
    """Verify verify_silver_release_publication fails if release is partial or missing tables."""
    release_id = "SREL_VERIFY_PARTIAL_001"
    batch_id = "SBATCH_VERIFY_PARTIAL"
    lcm = SilverLifecycleManager(silver_resolver)

    lcm.create_release(release_id, source_split="train")
    lcm.create_batch(release_id, batch_id, "WAVE_1", tables=["base"])
    lcm.start_batch(release_id, batch_id)

    tbl_dir = silver_resolver.get_table_dir(release_id, "base", batch_id=batch_id, is_staging=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)
    (tbl_dir / "base.parquet").write_bytes(b"PAR1")

    lcm.verify_batch(release_id, batch_id, gate_results={"S_GATE_01": True})
    lcm.commit_batch(release_id, batch_id)

    result = verify_silver_release_publication(release_id, resolver=silver_resolver)
    assert result.is_valid is False
    assert any("not FULL_COMMITTED" in e for e in result.errors)
    assert any("Missing committed tables" in e for e in result.errors)


def test_verify_silver_release_publication_require_lineage(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verify that require_lineage=True detects empty Bronze batch or unassigned waves."""
    release_id = "SREL_VERIFY_LINEAGE_001"
    lcm = SilverLifecycleManager(silver_resolver)

    _setup_full_release_fixture(lcm, silver_resolver, release_id, bronze_batch_id="")
    lcm.set_active_release(release_id, source_split="train")

    result = verify_silver_release_publication(release_id, resolver=silver_resolver, require_lineage=True)
    assert result.is_valid is False
    assert any("Bronze lineage missing" in e for e in result.errors)


def test_verifier_fails_when_metadata_batch_manifest_missing(
    silver_resolver: SilverStorageResolver,
):
    """Fail-closed: Missing metadata batch manifest must cause publication verification to fail."""
    from credit_risk.silver.storage import BATCH_MANIFEST_FILE

    release_id = "SREL_VERIFY_NO_META_001"
    lcm = SilverLifecycleManager(silver_resolver)

    _setup_full_release_fixture(lcm, silver_resolver, release_id, bronze_batch_id=None)
    lcm.set_active_release(release_id, source_split="train")

    # Delete the metadata batch manifest for SBATCH_VERIFY_W1
    meta_batch_file = (
        silver_resolver.get_metadata_release_dir(release_id)
        / "batches"
        / "SBATCH_VERIFY_W1"
        / BATCH_MANIFEST_FILE
    )
    if meta_batch_file.exists():
        meta_batch_file.unlink()

    result = verify_silver_release_publication(release_id, resolver=silver_resolver, require_lineage=True)
    assert result.is_valid is False
    assert any("Metadata batch manifest missing" in e for e in result.errors)


def test_verifier_fails_when_dual_manifest_sha_mismatch(
    silver_resolver: SilverStorageResolver,
):
    """Fail-closed: Hash mismatch between physical and metadata batch manifests must fail verification."""
    from credit_risk.silver.storage import BATCH_MANIFEST_FILE

    release_id = "SREL_VERIFY_SHA_MISMATCH_001"
    lcm = SilverLifecycleManager(silver_resolver)

    _setup_full_release_fixture(lcm, silver_resolver, release_id, bronze_batch_id=None)
    lcm.set_active_release(release_id, source_split="train")

    # Tamper with metadata batch manifest for SBATCH_VERIFY_W1
    meta_batch_file = (
        silver_resolver.get_metadata_release_dir(release_id)
        / "batches"
        / "SBATCH_VERIFY_W1"
        / BATCH_MANIFEST_FILE
    )
    assert meta_batch_file.exists()
    meta_batch_file.write_text('{"tampered": true}', encoding="utf-8")

    result = verify_silver_release_publication(release_id, resolver=silver_resolver, require_lineage=True)
    assert result.is_valid is False
    assert any("Dual-manifest SHA256 mismatch" in e for e in result.errors)


def test_verifier_detects_split_authority_sha_mismatch(
    silver_resolver: SilverStorageResolver,
):
    """Fail-closed: Champion split SHA256 mismatch must fail publication verification."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    release_id = "SREL_VERIFY_SPLIT_SHA_001"
    lcm = SilverLifecycleManager(silver_resolver)

    _setup_full_release_fixture(lcm, silver_resolver, release_id, bronze_batch_id=None)
    lcm.set_active_release(release_id, source_split="train")

    # Create dummy Champion splits in 05_model_input/splits with dummy SHA
    splits_dir = silver_resolver.data_root / "05_model_input" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    dummy_table = pa.Table.from_arrays([pa.array([1, 2, 3])], names=["case_id"])
    pq.write_table(dummy_table, splits_dir / "train.parquet")
    pq.write_table(dummy_table, splits_dir / "val.parquet")

    result = verify_silver_release_publication(release_id, resolver=silver_resolver, require_lineage=True)
    assert result.is_valid is False
    assert any("Split Authority Violation" in e for e in result.errors)
