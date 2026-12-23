"""Unit tests for Silver Layer Pipeline and Wave Orchestration."""
from pathlib import Path
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    WAVE_TABLES,
    ReleaseStatus,
)
from credit_risk.silver.storage import SilverStorageResolver


def _create_mock_bronze_source(bronze_dir: Path) -> dict[str, Path]:
    bronze_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Base table
    p = bronze_dir / "train_base.parquet"
    t = pa.Table.from_pylist(
        [
            {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
            {"case_id": 2, "date_decision": "2020-05-01", "MONTH": 202005, "WEEK_NUM": 70, "target": 1},
        ],
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("date_decision", pa.string()),
            ("MONTH", pa.int64()),
            ("WEEK_NUM", pa.int64()),
            ("target", pa.int64()),
        ]),
    )
    pq.write_table(t, p)
    paths["base"] = p

    # 2. Depth 0 static tables
    for tbl, p_name in [("static_0", "train_static_0_0.parquet"), ("static_cb_0", "train_static_cb_0.parquet")]:
        p = bronze_dir / p_name
        t = pa.Table.from_pylist(
            [{"case_id": 1, "annuity_780A": 100.0, "maininc_215A": 1000.0}, {"case_id": 2, "annuity_780A": 200.0, "maininc_215A": 2000.0}],
            schema=pa.schema([("case_id", pa.int64()), ("annuity_780A", pa.float64()), ("maininc_215A", pa.float64())]),
        )
        pq.write_table(t, p)
        paths[tbl] = p

    # 3. Depth 1 tables
    for tbl in list(WAVE_TABLES["WAVE_1"]) + list(WAVE_TABLES["WAVE_2"]):
        if tbl in paths:
            continue
        p = bronze_dir / f"train_{tbl}.parquet"
        t = pa.Table.from_pylist(
            [{"case_id": 1, "num_group1": 1, "annuity_853A": 50.0, "actualdpd_943P": 0.0}, {"case_id": 2, "num_group1": 1, "annuity_853A": 60.0, "actualdpd_943P": 0.0}],
            schema=pa.schema([("case_id", pa.int64()), ("num_group1", pa.int64()), ("annuity_853A", pa.float64()), ("actualdpd_943P", pa.float64())]),
        )
        pq.write_table(t, p)
        paths[tbl] = p

    # 4. Depth 2 tables
    for tbl in WAVE_TABLES["WAVE_3"]:
        p = bronze_dir / f"train_{tbl}.parquet"
        t = pa.Table.from_pylist(
            [{"case_id": 1, "num_group1": 1, "num_group2": 1, "pmtnum_254L": 1.0}, {"case_id": 2, "num_group1": 1, "num_group2": 1, "pmtnum_254L": 2.0}],
            schema=pa.schema([("case_id", pa.int64()), ("num_group1", pa.int64()), ("num_group2", pa.int64()), ("pmtnum_254L", pa.float64())]),
        )
        pq.write_table(t, p)
        paths[tbl] = p

    return paths


def test_pipeline_wave1_execution(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verify SilverPipeline.run_wave executes Wave 1, generates split map, and transitions to PARTIAL."""
    from credit_risk.silver.pipeline import SilverPipeline

    bronze_dir = silver_base_dir / "bronze"
    _create_mock_bronze_source(bronze_dir)

    pipeline = SilverPipeline(resolver=silver_resolver)
    release_id = "SREL_PIPE_W1_001"

    result = pipeline.run_wave(
        release_id=release_id,
        wave_name="WAVE_1",
        bronze_dir=bronze_dir,
        allow_mock_bronze=True,
    )

    assert result.status == "COMMITTED"
    assert result.wave_name == "WAVE_1"
    assert len(result.tables_processed) == len(WAVE_TABLES["WAVE_1"])
    assert result.is_conserved is True

    # Pinned split map must exist
    split_map = silver_resolver.get_pinned_case_split_map_path(release_id, result.batch_id)
    assert split_map.exists()


def test_pipeline_full_e2e_all_3_waves(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verify SilverPipeline.run_all_waves executes Waves 1, 2, 3 and publishes FULL_COMMITTED release."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.verification import verify_silver_release_publication

    bronze_dir = silver_base_dir / "bronze"
    _create_mock_bronze_source(bronze_dir)

    pipeline = SilverPipeline(resolver=silver_resolver)
    release_id = "SREL_PIPE_FULL_001"

    full_res = pipeline.run_all_waves(
        release_id=release_id,
        bronze_dir=bronze_dir,
        allow_mock_bronze=True,
    )

    assert full_res.release_status == ReleaseStatus.FULL_COMMITTED
    assert len(full_res.wave_results) == 3

    # Verification audit
    audit = verify_silver_release_publication(release_id, resolver=silver_resolver)
    assert audit.is_valid is True
    assert audit.is_active is True

    # Assert manifests have non-empty row_counts, table_checkpoints, and quality gates
    lcm = pipeline.lifecycle_mgr
    rel_manifest = lcm.load_release_manifest(release_id)
    for wave_name, b_id in rel_manifest.active_wave_batches.items():
        assert b_id is not None
        b_manifest = lcm.load_batch_manifest(release_id, b_id, is_staging=False)
        assert len(b_manifest.row_counts) > 0
        assert len(b_manifest.table_checkpoints) > 0
        assert b_manifest.quality_gate_results["S_GATE_01"] is True
        assert b_manifest.quality_gate_results["S_GATE_06"] is True
        assert b_manifest.quality_gate_results["S_GATE_07"] is True


def test_pipeline_fails_when_bronze_batch_not_provided(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Fail-closed: Calling run_wave without bronze_batch_id and allow_mock_bronze=False must raise ValueError."""
    from credit_risk.silver.pipeline import SilverPipeline

    bronze_dir = silver_base_dir / "bronze"
    _create_mock_bronze_source(bronze_dir)

    pipeline = SilverPipeline(resolver=silver_resolver)
    with pytest.raises(ValueError) as exc_info:
        pipeline.run_wave(
            release_id="SREL_ADV_PIPE_FAIL",
            wave_name="WAVE_1",
            bronze_dir=bronze_dir,
            allow_mock_bronze=False,
        )
    assert "S_GATE_01 Fail-Closed" in str(exc_info.value)


def test_extra_matching_shard_cannot_reach_router(tmp_path: Path) -> None:
    """QA-F01 Probe: Shard absent from Bronze manifest must not reach the table router."""
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir()
    expected = bronze_dir / "train_base.parquet"
    extra = bronze_dir / "train_base_0.parquet"
    static_shard = bronze_dir / "train_static_0_0.parquet"
    expected.write_bytes(b"synthetic")
    extra.write_bytes(b"synthetic-extra")
    static_shard.write_bytes(b"synthetic-static")

    from credit_risk.ingestion.verification import compute_file_sha256

    manifest_file = (
        data_root / "06_metadata" / "manifests" / "bronze_ingestion"
        / "BRONZE_SYNTHETIC" / "manifest.json"
    )
    manifest_file.parent.mkdir(parents=True)
    manifest_file.write_text(json.dumps({"files": {
        "base": {
            "source_table": "base",
            "bronze_path": str(expected),
            "sha256": compute_file_sha256(expected),
        },
        "static_0": {
            "source_table": "static_0",
            "bronze_path": str(static_shard),
            "sha256": compute_file_sha256(static_shard),
        },
    }}), encoding="utf-8")

    pipeline = SilverPipeline(resolver=SilverStorageResolver(base_dir=data_root))
    routed: list[list[Path]] = []

    def capture_route(**kwargs: object) -> None:
        routed.append(list(kwargs["source_parquet_paths"]))
        raise RuntimeError("PROBE_STOP_BEFORE_PAYLOAD_READ")

    with patch(
        "credit_risk.ingestion.verification.verify_bronze_commit",
        return_value=SimpleNamespace(is_valid_committed=True),
    ), patch.dict(
        "credit_risk.silver.pipeline.WAVE_TABLES", {"WAVE_1": ("base",)}
    ), patch.object(pipeline.router, "process_table", side_effect=capture_route):
        try:
            pipeline.run_wave(
                release_id="SREL_SYNTHETIC_PROBE", wave_name="WAVE_1",
                bronze_dir=bronze_dir, batch_id="SBATCH_SYNTHETIC_PROBE",
                bronze_batch_id="BRONZE_SYNTHETIC", allow_mock_bronze=False,
            )
        except RuntimeError as exc:
            assert str(exc) == "PROBE_STOP_BEFORE_PAYLOAD_READ"

    assert routed, "Probe did not reach shard routing"
    assert extra not in routed[0], (
        "S_GATE_01 let unlisted train_base_0.parquet reach the router: "
        f"{[p.name for p in routed[0]]}"
    )
    assert expected in routed[0], "Authorized train_base.parquet was not routed"


def test_find_table_shards_fails_closed_without_manifest_when_mock_forbidden(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """Fail-closed: Calling _find_table_shards without manifest_files when allow_mock_bronze=False must raise RuntimeError."""
    from credit_risk.silver.pipeline import SilverPipeline

    pipeline = SilverPipeline(resolver=silver_resolver)
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True, exist_ok=True)
    (bronze_dir / "train_base.parquet").write_bytes(b"dummy")

    with pytest.raises(RuntimeError, match="Fallback globbing for table 'base' is strictly forbidden"):
        pipeline._find_table_shards(
            table_name="base",
            bronze_dir=bronze_dir,
            manifest_files=None,
            allow_mock_bronze=False,
        )


def test_find_table_shards_rejects_manifest_entry_missing_sha256_in_production(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """Fail-closed: Manifest entry missing sha256 checksum must raise RuntimeError when allow_mock_bronze=False."""
    from credit_risk.silver.pipeline import SilverPipeline

    pipeline = SilverPipeline(resolver=silver_resolver)
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True, exist_ok=True)
    expected_file = bronze_dir / "train_base.parquet"
    expected_file.write_bytes(b"dummy_payload")

    manifest_files = {
        "base": {
            "source_table": "base",
            "bronze_path": str(expected_file),
            # sha256 is intentionally omitted
        }
    }

    with pytest.raises(RuntimeError, match="is missing mandatory sha256 checksum"):
        pipeline._find_table_shards(
            table_name="base",
            bronze_dir=bronze_dir,
            manifest_files=manifest_files,
            allow_mock_bronze=False,
        )


def test_find_table_shards_forbids_mock_bronze_outside_test_context(
    silver_resolver: SilverStorageResolver,
):
    """Security check: allow_mock_bronze=True must be rejected when pointing to non-test path and test env disabled."""
    from unittest.mock import patch
    from credit_risk.silver.pipeline import SilverPipeline

    pipeline = SilverPipeline(resolver=silver_resolver)
    prod_path = Path("C:/data/prod/credit-risk-data/01_bronze")

    # is_isolated_test_context(prod_path) naturally returns False
    with pytest.raises(RuntimeError, match="allow_mock_bronze=True is strictly forbidden outside an isolated test environment"):
        pipeline._find_table_shards(
            table_name="base",
            bronze_dir=prod_path,
            manifest_files=None,
            allow_mock_bronze=True,
        )


def test_pipeline_rejects_corrupted_sha(tmp_path: Path) -> None:
    """Authority Violation: Manifest with invalid SHA256 must fail closed."""
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir()
    expected = bronze_dir / "train_base.parquet"
    expected.write_bytes(b"synthetic")

    manifest_file = (
        data_root / "06_metadata" / "manifests" / "bronze_ingestion"
        / "BRONZE_CORRUPT" / "manifest.json"
    )
    manifest_file.parent.mkdir(parents=True)
    manifest_file.write_text(json.dumps({"files": {
        "base": {
            "source_table": "base",
            "bronze_path": str(expected),
            "sha256": "0" * 64,  # Intentionally corrupted
        }
    }}), encoding="utf-8")

    pipeline = SilverPipeline(resolver=SilverStorageResolver(base_dir=data_root))

    with patch(
        "credit_risk.ingestion.verification.verify_bronze_commit",
        return_value=SimpleNamespace(is_valid_committed=True),
    ):
        with pytest.raises(RuntimeError, match="SHA256 mismatch"):
            pipeline.run_wave(
                release_id="SREL_CORRUPT_SHA", wave_name="WAVE_1",
                bronze_dir=bronze_dir, batch_id="SBATCH_CORRUPT_SHA",
                bronze_batch_id="BRONZE_CORRUPT", allow_mock_bronze=False,
            )


def test_fail_before_write_leaves_no_release_or_batch_artifacts(tmp_path: Path) -> None:
    """Fail-before-write invariant: when preflight fails, zero lifecycle artifacts are written."""
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver
    from credit_risk.silver.lifecycle import ReleaseNotFoundError

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir()
    expected = bronze_dir / "train_base.parquet"
    expected.write_bytes(b"synthetic")

    manifest_file = (
        data_root / "06_metadata" / "manifests" / "bronze_ingestion"
        / "BRONZE_PREFLIGHT_FAIL" / "manifest.json"
    )
    manifest_file.parent.mkdir(parents=True)
    # Manifest missing sha256 to trigger preflight failure
    manifest_file.write_text(json.dumps({"files": {
        "base": {"source_table": "base", "bronze_path": str(expected)}
    }}), encoding="utf-8")

    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    with patch(
        "credit_risk.ingestion.verification.verify_bronze_commit",
        return_value=SimpleNamespace(is_valid_committed=True),
    ):
        with pytest.raises(RuntimeError, match="missing mandatory sha256"):
            pipeline.run_wave(
                release_id="SREL_CLEAN_FAIL", wave_name="WAVE_1",
                bronze_dir=bronze_dir, batch_id="SBATCH_CLEAN_FAIL",
                bronze_batch_id="BRONZE_PREFLIGHT_FAIL", allow_mock_bronze=False,
            )

    # Invariant: Neither release nor batch was created!
    with pytest.raises(ReleaseNotFoundError):
        pipeline.lifecycle_mgr.load_release_manifest("SREL_CLEAN_FAIL")

    release_dir = resolver.get_metadata_release_dir("SREL_CLEAN_FAIL")
    assert not release_dir.exists(), f"Release dir '{release_dir}' should not have been created."

    staging_dir = resolver.get_staging_dir("SREL_CLEAN_FAIL", "SBATCH_CLEAN_FAIL")
    assert not staging_dir.exists(), f"Staging dir '{staging_dir}' should not have been created."


def test_test_mode_env_vars_do_not_confer_isolation_to_production():
    """Environment variables (CREDIT_RISK_TEST_MODE, PYTEST_CURRENT_TEST) cannot bypass production path check."""
    import os
    from credit_risk.silver.storage import is_isolated_test_context

    prod_path = Path("C:/data/prod/credit-risk-data/01_bronze")
    os.environ["CREDIT_RISK_TEST_MODE"] = "1"
    try:
        assert is_isolated_test_context(prod_path) is False
        assert is_isolated_test_context(None) is False
    finally:
        os.environ.pop("CREDIT_RISK_TEST_MODE", None)


def test_mock_bronze_forbidden_when_resolver_in_production(tmp_path: Path):
    """allow_mock_bronze=True is rejected when resolver is rooted in production."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    pipeline = SilverPipeline()
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir()

    with pytest.raises(RuntimeError, match="allow_mock_bronze=True is strictly forbidden when resolver data_root is outside"):
        pipeline.run_wave(
            release_id="SREL_PROD_RESOLVER_MOCK", wave_name="WAVE_1",
            bronze_dir=bronze_dir, batch_id="SBATCH_PROD_RESOLVER_MOCK",
            allow_mock_bronze=True,
        )


def test_symlink_or_junction_to_production_is_not_isolated(tmp_path: Path):
    """Junction or symlink created inside temp dir pointing to production data root must evaluate to False."""
    import os
    import sys
    from credit_risk.common.storage import StorageResolver
    from credit_risk.silver.storage import is_isolated_test_context

    prod_root = StorageResolver().data_root.resolve()
    link_path = tmp_path / "link_to_prod"

    # Attempt directory junction on Windows or symlink on Unix
    if sys.platform == "win32":
        import _winapi
        try:
            _winapi.CreateJunction(str(prod_root), str(link_path))
        except OSError:
            pytest.skip("Insufficient permissions to create NTFS junction in this environment")
    else:
        try:
            os.symlink(prod_root, link_path, target_is_directory=True)
        except OSError:
            pytest.skip("Insufficient permissions to create symlink")

    try:
        assert is_isolated_test_context(link_path) is False
    finally:
        if link_path.exists():
            os.rmdir(link_path)


def test_wave2_fails_before_write_when_base_uncommitted(tmp_path: Path):
    """R4-03 Invariant: Wave 2 must fail before write if base table was not committed in Wave 1."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    # Create release without base table committed
    release_id = "SREL_W2_NO_BASE"
    pipeline.lifecycle_mgr.create_release(release_id, "train")

    with pytest.raises(RuntimeError, match="base table is not yet committed"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_NO_BASE",
            allow_mock_bronze=True,
        )

    # Invariant: Zero batch or staging artifacts created!
    batch_dir = resolver.get_batch_dir(release_id, "SBATCH_W2_NO_BASE")
    staging_dir = resolver.get_staging_dir(release_id, "SBATCH_W2_NO_BASE")
    assert not batch_dir.exists(), f"Batch dir '{batch_dir}' should not exist."
    assert not staging_dir.exists(), f"Staging dir '{staging_dir}' should not exist."


def _setup_committed_wave1(
    pipeline,
    resolver,
    release_id,
    batch_id="SBATCH_W1",
    invalid_manifest_field=None,
    invalid_value=None,
    omit_keys=False,
):
    from credit_risk.silver.lifecycle import BatchStatus, SUCCESS_WAVE_MARKER, MANDATORY_QUALITY_GATES
    import json
    rel = pipeline.lifecycle_mgr.create_release(release_id, "train")
    rel.active_wave_batches["WAVE_1"] = batch_id
    rel.table_to_batch_map["base"] = batch_id
    pipeline.lifecycle_mgr._persist_release_manifest(rel)

    b_dir = resolver.get_batch_dir(release_id, batch_id)
    b_dir.mkdir(parents=True, exist_ok=True)
    manifest_dict = {
        "silver_release_id": release_id,
        "silver_batch_id": batch_id,
        "wave_name": "WAVE_1",
        "status": BatchStatus.COMMITTED.value,
        "quality_gate_results": {g: True for g in MANDATORY_QUALITY_GATES},
    }
    if invalid_manifest_field:
        manifest_dict[invalid_manifest_field] = invalid_value
    (b_dir / "batch_manifest.json").write_text(json.dumps(manifest_dict), encoding="utf-8")
    (b_dir / SUCCESS_WAVE_MARKER).touch()

    if not omit_keys:
        key_dir = resolver.get_diagnostics_dir(release_id, batch_id, is_staging=False) / "key_index"
        key_dir.mkdir(parents=True, exist_ok=True)
        t = pa.table({"case_id": pa.array([1, 2], type=pa.int64())})
        pq.write_table(t, key_dir / "base_keys.parquet")

    return rel


def test_wave2_fails_before_write_when_base_keys_missing(tmp_path: Path):
    """R4-03 Invariant: Wave 2 must fail before write if base_keys.parquet is missing on disk."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_W2_NO_KEYS"
    _setup_committed_wave1(pipeline, resolver, release_id, "SBATCH_W1", omit_keys=True)

    # Invariant: base_keys.parquet does NOT exist
    with pytest.raises(FileNotFoundError, match="Committed base_keys index not found"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_NO_KEYS",
            allow_mock_bronze=True,
        )

    # Invariant: Zero batch or staging artifacts created for Wave 2!
    batch_dir = resolver.get_batch_dir(release_id, "SBATCH_W2_NO_KEYS")
    staging_dir = resolver.get_staging_dir(release_id, "SBATCH_W2_NO_KEYS")
    assert not batch_dir.exists(), f"Batch dir '{batch_dir}' should not exist."
    assert not staging_dir.exists(), f"Staging dir '{staging_dir}' should not exist."


def test_wave2_fails_before_write_when_base_keys_corrupted(tmp_path: Path):
    """R4-03 Invariant: Wave 2 must fail before write if base_keys.parquet is corrupted/unreadable."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_W2_CORRUPT_KEYS"
    _setup_committed_wave1(pipeline, resolver, release_id, "SBATCH_W1")

    # Write corrupt base_keys.parquet
    key_dir = resolver.get_diagnostics_dir(release_id, "SBATCH_W1", is_staging=False) / "key_index"
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "base_keys.parquet").write_bytes(b"not-a-valid-parquet-file")

    with pytest.raises(RuntimeError, match="corrupt or unreadable"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_CORRUPT_KEYS",
            allow_mock_bronze=True,
        )

    # Invariant: Zero batch or staging artifacts created for Wave 2!
    batch_dir = resolver.get_batch_dir(release_id, "SBATCH_W2_CORRUPT_KEYS")
    staging_dir = resolver.get_staging_dir(release_id, "SBATCH_W2_CORRUPT_KEYS")
    assert not batch_dir.exists(), f"Batch dir '{batch_dir}' should not exist."
    assert not staging_dir.exists(), f"Staging dir '{staging_dir}' should not exist."


def test_wave2_fails_before_write_when_active_wave1_missing(tmp_path: Path):
    """R4-03 Invariant: Preflight Check 4 rejects when active_wave_batches['WAVE_1'] is missing."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_W2_NO_ACTIVE_W1"
    rel = _setup_committed_wave1(pipeline, resolver, release_id, "SBATCH_W1")
    rel.active_wave_batches.clear()
    pipeline.lifecycle_mgr._persist_release_manifest(rel)

    with pytest.raises(RuntimeError, match="base table active WAVE_1 batch missing in release manifest"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_ID1",
            allow_mock_bronze=True,
        )

    assert not resolver.get_batch_dir(release_id, "SBATCH_W2_ID1").exists()
    assert not resolver.get_staging_dir(release_id, "SBATCH_W2_ID1").exists()


def test_wave2_fails_before_write_when_base_batch_mismatches_active_wave1(tmp_path: Path):
    """R4-03 Invariant: Preflight Check 4 rejects when table_to_batch_map['base'] != active_wave_batches['WAVE_1']."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_W2_MISMATCH_BATCH"
    rel = _setup_committed_wave1(pipeline, resolver, release_id, "SBATCH_W1_A")
    rel.table_to_batch_map["base"] = "SBATCH_W1_B"
    key_dir = resolver.get_diagnostics_dir(release_id, "SBATCH_W1_B", is_staging=False) / "key_index"
    key_dir.mkdir(parents=True, exist_ok=True)
    t = pa.table({"case_id": pa.array([1, 2], type=pa.int64())})
    pq.write_table(t, key_dir / "base_keys.parquet")
    pipeline.lifecycle_mgr._persist_release_manifest(rel)

    with pytest.raises(RuntimeError, match="does not match active WAVE_1 batch"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_ID2",
            allow_mock_bronze=True,
        )

    assert not resolver.get_batch_dir(release_id, "SBATCH_W2_ID2").exists()
    assert not resolver.get_staging_dir(release_id, "SBATCH_W2_ID2").exists()


def test_wave2_fails_before_write_when_wave1_manifest_release_id_mismatch(tmp_path: Path):
    """R4-03 Invariant: Preflight Check 4 rejects when physical batch manifest release_id != release_id."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_W2_FOREIGN_REL"
    _setup_committed_wave1(pipeline, resolver, release_id, "SBATCH_W1", invalid_manifest_field="silver_release_id", invalid_value="FOREIGN_RELEASE_XYZ")

    with pytest.raises(RuntimeError, match="Wave 1 batch manifest release_id 'FOREIGN_RELEASE_XYZ' does not match"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_ID3",
            allow_mock_bronze=True,
        )

    assert not resolver.get_batch_dir(release_id, "SBATCH_W2_ID3").exists()
    assert not resolver.get_staging_dir(release_id, "SBATCH_W2_ID3").exists()


def test_wave2_fails_before_write_when_wave1_manifest_batch_id_mismatch(tmp_path: Path):
    """R4-03 Invariant: Preflight Check 4 rejects when physical batch manifest batch_id != base_batch."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_W2_FOREIGN_BATCH"
    _setup_committed_wave1(pipeline, resolver, release_id, "SBATCH_W1", invalid_manifest_field="silver_batch_id", invalid_value="FOREIGN_BATCH_999")

    with pytest.raises(RuntimeError, match="Wave 1 batch manifest batch_id 'FOREIGN_BATCH_999' does not match"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_ID4",
            allow_mock_bronze=True,
        )

    assert not resolver.get_batch_dir(release_id, "SBATCH_W2_ID4").exists()
    assert not resolver.get_staging_dir(release_id, "SBATCH_W2_ID4").exists()


def test_wave2_fails_before_write_when_wave1_manifest_wave_name_mismatch(tmp_path: Path):
    """R4-03 Invariant: Preflight Check 4 rejects when physical batch manifest wave_name != 'WAVE_1'."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_W2_WRONG_WAVE"
    _setup_committed_wave1(pipeline, resolver, release_id, "SBATCH_W1", invalid_manifest_field="wave_name", invalid_value="WAVE_2")

    with pytest.raises(RuntimeError, match="Wave 1 batch manifest wave_name 'WAVE_2' is not 'WAVE_1'"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_W2_ID5",
            allow_mock_bronze=True,
        )

    assert not resolver.get_batch_dir(release_id, "SBATCH_W2_ID5").exists()
    assert not resolver.get_staging_dir(release_id, "SBATCH_W2_ID5").exists()


def test_run_wave_lowercase_wave_name_runs_preflight(tmp_path: Path):
    """Verify lowercase wave name e.g. 'wave_2' triggers preflight check and fails before write."""
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir(parents=True)
    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)

    release_id = "SREL_LOWERCASE_W2"
    pipeline.lifecycle_mgr.create_release(release_id, "train")

    with pytest.raises(RuntimeError, match="base table is not yet committed"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="wave_2",
            bronze_dir=bronze_dir,
            batch_id="SBATCH_LOWERCASE_W2",
            allow_mock_bronze=True,
        )


def test_wave1_fails_when_train_base_has_invalid_target(tmp_path: Path):
    """S_GATE_04 Invariant: train_base with target outside {0, 1} raises ContractGateViolationError before commit."""
    from credit_risk.silver.contracts import ContractGateViolationError
    from credit_risk.silver.pipeline import SilverPipeline
    from credit_risk.silver.storage import SilverStorageResolver

    data_root = tmp_path / "data"
    bronze_dir = tmp_path / "bronze"
    _create_mock_bronze_source(bronze_dir)

    # Overwrite train_base.parquet with invalid target=2
    p = bronze_dir / "train_base.parquet"
    t = pa.Table.from_pylist(
        [
            {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
            {"case_id": 2, "date_decision": "2020-05-01", "MONTH": 202005, "WEEK_NUM": 70, "target": 2},
        ],
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("date_decision", pa.string()),
            ("MONTH", pa.int64()),
            ("WEEK_NUM", pa.int64()),
            ("target", pa.int64()),
        ]),
    )
    pq.write_table(t, p)

    resolver = SilverStorageResolver(base_dir=data_root)
    pipeline = SilverPipeline(resolver=resolver)
    release_id = "SREL_INVALID_TARGET"

    with pytest.raises(ContractGateViolationError, match="invalid target values"):
        pipeline.run_wave(
            release_id=release_id,
            wave_name="WAVE_1",
            bronze_dir=bronze_dir,
            allow_mock_bronze=True,
        )








