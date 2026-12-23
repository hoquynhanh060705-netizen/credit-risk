"""Unit tests for Pinned Case Split Map generation (SAFE-01 compliant)."""
from pathlib import Path
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.storage import SilverStorageResolver


def _create_synthetic_base_parquet(file_path: Path, rows: list[dict]) -> Path:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        rows,
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("date_decision", pa.string()),
            ("MONTH", pa.int64()),
            ("WEEK_NUM", pa.int64()),
            ("target", pa.int64()),
        ]),
    )
    pq.write_table(table, file_path)
    return file_path


def test_generate_pinned_case_split_map_disjoint_and_safe_01(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verifies that split map generates disjoint TRAIN/VALIDATION splits and enforces SAFE-01."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    release_id = "SREL_SPLIT_MAP_001"
    batch_id = "SBATCH_SPLIT_001"

    # Create synthetic base table in staging
    base_file = silver_base_dir / "bronze" / "train_base.parquet"
    _create_synthetic_base_parquet(
        base_file,
        [
            {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
            {"case_id": 2, "date_decision": "2019-06-01", "MONTH": 201906, "WEEK_NUM": 22, "target": 1},
            {"case_id": 3, "date_decision": "2020-05-01", "MONTH": 202005, "WEEK_NUM": 70, "target": 0},
            {"case_id": 4, "date_decision": "2020-08-01", "MONTH": 202008, "WEEK_NUM": 83, "target": 1},
        ],
    )

    out_path = generate_pinned_case_split_map(
        release_id=release_id,
        batch_id=batch_id,
        base_parquet_path=base_file,
        resolver=silver_resolver,
        train_end_date="2020-01-01",
        is_staging=True,
        allow_synthetic_fallback=True,
    )

    assert out_path.exists()
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{out_path.as_posix()}')").df()
    con.close()

    assert set(df.columns) >= {"case_id", "internal_split", "internal_subsplit"}
    assert len(df) == 4

    train_cases = set(df[df["internal_split"] == "TRAIN"]["case_id"])
    val_cases = set(df[df["internal_split"] == "VALIDATION"]["case_id"])

    assert train_cases == {1, 2}
    assert val_cases == {3, 4}
    assert train_cases.isdisjoint(val_cases)

    # SAFE-01: Ensure NO 'TEST' split is generated in internal split map
    assert "TEST" not in set(df["internal_split"])


def test_reader_integration_with_generated_split_map(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Verifies that read_silver_table filters rows correctly using generated split map."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map
    from credit_risk.silver.lifecycle import SilverLifecycleManager
    from credit_risk.silver.routing import SilverTableRouter
    from credit_risk.silver.reader import read_silver_table

    release_id = "SREL_SPLIT_READER_001"
    batch_id = "SBATCH_SPLIT_W1"
    lcm = SilverLifecycleManager(silver_resolver)
    lcm.create_release(release_id=release_id, source_split="train")
    lcm.create_batch(release_id=release_id, batch_id=batch_id, wave_name="WAVE_1", tables=["base"])
    lcm.start_batch(release_id=release_id, batch_id=batch_id)

    base_file = silver_base_dir / "bronze" / "train_base.parquet"
    _create_synthetic_base_parquet(
        base_file,
        [
            {"case_id": 101, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
            {"case_id": 102, "date_decision": "2019-06-01", "MONTH": 201906, "WEEK_NUM": 22, "target": 1},
            {"case_id": 103, "date_decision": "2020-05-01", "MONTH": 202005, "WEEK_NUM": 70, "target": 0},
        ],
    )

    router = SilverTableRouter(silver_resolver)
    router.process_table(
        table_name="base",
        source_parquet_paths=[base_file],
        release_id=release_id,
        batch_id=batch_id,
        is_staging=True,
    )

    # Generate split map in staging
    acc_base = silver_resolver.get_table_dir(release_id, "base", batch_id=batch_id, is_staging=True) / "train_base.parquet"
    generate_pinned_case_split_map(
        release_id=release_id,
        batch_id=batch_id,
        base_parquet_path=acc_base,
        resolver=silver_resolver,
        train_end_date="2020-01-01",
        is_staging=True,
        allow_synthetic_fallback=True,
    )

    lcm.verify_batch(release_id=release_id, batch_id=batch_id, gate_results={"S_GATE_01": True})
    lcm.commit_batch(release_id=release_id, batch_id=batch_id)

    # Read with split='TRAIN'
    rel_train = read_silver_table(
        table_name="base",
        release_id=release_id,
        batch_id=batch_id,
        allowed_internal_splits=["TRAIN"],
        require_full_release=False,
        resolver=silver_resolver,
    )
    df_train = rel_train.df()
    assert set(df_train["case_id"]) == {101, 102}

    # Read with split='VALIDATION'
    rel_val = read_silver_table(
        table_name="base",
        release_id=release_id,
        batch_id=batch_id,
        allowed_internal_splits=["VALIDATION"],
        require_full_release=False,
        resolver=silver_resolver,
    )
    df_val = rel_val.df()
    assert set(df_val["case_id"]) == {103}



def test_generate_pinned_case_split_map_safe_01_violation_raises(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """SAFE-01: Accessing or referencing test.parquet must fail hard."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    forbidden_file = tmp_path / "test.parquet"
    forbidden_file.write_bytes(b"dummy")

    with pytest.raises(PermissionError) as exc_info:
        generate_pinned_case_split_map(
            release_id="SREL_VIOLATION",
            batch_id="SBATCH_VIOLATION",
            base_parquet_path=forbidden_file,
            resolver=silver_resolver,
        )
    assert "SAFE-01 Violation" in str(exc_info.value)


def test_generate_pinned_case_split_map_champion_v2_spec_47(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """Verifies SPEC §4.7 mapping: TRAIN_FIT, TRAIN_STOP, VALIDATION, and QUARANTINED_INTERNAL_TEST."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    base_file = tmp_path / "base.parquet"
    train_file = tmp_path / "train.parquet"
    val_file = tmp_path / "validation.parquet"

    # Base table has cases 1, 2, 3, 4
    _create_synthetic_base_parquet(
        base_file,
        [
            {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
            {"case_id": 2, "date_decision": "2019-11-15", "MONTH": 201911, "WEEK_NUM": 45, "target": 1},
            {"case_id": 3, "date_decision": "2020-05-01", "MONTH": 202005, "WEEK_NUM": 70, "target": 0},
            {"case_id": 4, "date_decision": "2020-08-01", "MONTH": 202008, "WEEK_NUM": 83, "target": 1},
        ],
    )

    # Train split has case 1 (date <= 2019-10-31) and case 2 (date >= 2019-11-01)
    _create_synthetic_base_parquet(
        train_file,
        [
            {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
            {"case_id": 2, "date_decision": "2019-11-15", "MONTH": 201911, "WEEK_NUM": 45, "target": 1},
        ],
    )

    # Validation split has case 3
    _create_synthetic_base_parquet(
        val_file,
        [
            {"case_id": 3, "date_decision": "2020-05-01", "MONTH": 202005, "WEEK_NUM": 70, "target": 0},
        ],
    )

    # Case 4 is not in train or val -> must be inferred as QUARANTINED_INTERNAL_TEST
    out_path = generate_pinned_case_split_map(
        release_id="SREL_SPEC47_TEST",
        batch_id="SBATCH_SPEC47_TEST",
        base_parquet_path=base_file,
        resolver=silver_resolver,
        train_split_path=train_file,
        val_split_path=val_file,
        is_staging=True,
        expected_total_rows=4,
        enforce_spec_sha256=False,
    )

    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_parquet('{out_path.as_posix()}') ORDER BY case_id").df()
    con.close()

    assert len(df) == 4
    row1 = df[df["case_id"] == 1].iloc[0]
    assert row1["internal_split"] == "TRAIN"
    assert row1["internal_subsplit"] == "TRAIN_FIT"

    row2 = df[df["case_id"] == 2].iloc[0]
    assert row2["internal_split"] == "TRAIN"
    assert row2["internal_subsplit"] == "TRAIN_STOP"

    row3 = df[df["case_id"] == 3].iloc[0]
    assert row3["internal_split"] == "VALIDATION"
    assert row3["internal_subsplit"] == "VALIDATION"

    row4 = df[df["case_id"] == 4].iloc[0]
    assert row4["internal_split"] == "QUARANTINED_INTERNAL_TEST"
    assert row4["internal_subsplit"] == "QUARANTINED_INTERNAL_TEST"


def test_split_map_fails_when_champion_missing(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """Fail-closed: Calling generate_pinned_case_split_map without Champion V2 and without synthetic fallback must fail."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    base_file = tmp_path / "base.parquet"
    _create_synthetic_base_parquet(
        base_file,
        [{"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0}],
    )

    with pytest.raises(RuntimeError) as exc_info:
        generate_pinned_case_split_map(
            release_id="SREL_ADV_FAIL_01",
            batch_id="SBATCH_ADV_FAIL_01",
            base_parquet_path=base_file,
            resolver=silver_resolver,
            allow_synthetic_fallback=False,
        )
    assert "SPEC §4.7 Fail-Closed" in str(exc_info.value)


def test_split_map_fails_when_row_count_not_exact(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """Fail-closed: Cardinality violation must raise RuntimeError."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    base_file = tmp_path / "base.parquet"
    train_file = tmp_path / "train.parquet"
    val_file = tmp_path / "val.parquet"

    _create_synthetic_base_parquet(base_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
        {"case_id": 2, "date_decision": "2019-02-01", "MONTH": 201902, "WEEK_NUM": 5, "target": 0},
    ])
    _create_synthetic_base_parquet(train_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
    ])
    _create_synthetic_base_parquet(val_file, [
        {"case_id": 2, "date_decision": "2019-02-01", "MONTH": 201902, "WEEK_NUM": 5, "target": 0},
    ])

    with pytest.raises(RuntimeError) as exc_info:
        generate_pinned_case_split_map(
            release_id="SREL_ADV_FAIL_02",
            batch_id="SBATCH_ADV_FAIL_02",
            base_parquet_path=base_file,
            resolver=silver_resolver,
            train_split_path=train_file,
            val_split_path=val_file,
            expected_total_rows=1526659,
            enforce_spec_sha256=False,
            allow_synthetic_fallback=False,
        )
    assert "SPEC §4.7 cardinality violation" in str(exc_info.value)


def test_split_map_fails_when_id_membership_mismatch(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """Fail-closed: Any case_id in Champion V2 train missing from base or mapped incorrectly must raise RuntimeError."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    base_file = tmp_path / "base.parquet"
    train_file = tmp_path / "train.parquet"
    val_file = tmp_path / "val.parquet"

    # Base only has case 1, but Champion V2 train claims cases 1 AND 999
    _create_synthetic_base_parquet(base_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
    ])
    _create_synthetic_base_parquet(train_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
        {"case_id": 999, "date_decision": "2019-02-01", "MONTH": 201902, "WEEK_NUM": 5, "target": 0},
    ])
    _create_synthetic_base_parquet(val_file, [
        {"case_id": 2, "date_decision": "2019-03-01", "MONTH": 201903, "WEEK_NUM": 9, "target": 0},
    ])

    with pytest.raises(RuntimeError) as exc_info:
        generate_pinned_case_split_map(
            release_id="SREL_ADV_FAIL_03",
            batch_id="SBATCH_ADV_FAIL_03",
            base_parquet_path=base_file,
            resolver=silver_resolver,
            train_split_path=train_file,
            val_split_path=val_file,
            expected_total_rows=1,
            enforce_spec_sha256=False,
            allow_synthetic_fallback=False,
        )
    assert "SPEC §4.7 Membership violation" in str(exc_info.value)


def test_split_map_fails_when_champion_sha256_mismatch(
    silver_resolver: SilverStorageResolver,
    tmp_path: Path,
):
    """Fail-closed: If Champion V2 split SHA256 does not match SPEC §4.7, fail closed."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    base_file = tmp_path / "base.parquet"
    train_file = tmp_path / "train.parquet"
    val_file = tmp_path / "val.parquet"

    _create_synthetic_base_parquet(base_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
    ])
    _create_synthetic_base_parquet(train_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
    ])
    _create_synthetic_base_parquet(val_file, [
        {"case_id": 2, "date_decision": "2019-03-01", "MONTH": 201903, "WEEK_NUM": 9, "target": 0},
    ])

    with pytest.raises(RuntimeError) as exc_info:
        generate_pinned_case_split_map(
            release_id="SREL_ADV_FAIL_SHA",
            batch_id="SBATCH_ADV_FAIL_SHA",
            base_parquet_path=base_file,
            resolver=silver_resolver,
            train_split_path=train_file,
            val_split_path=val_file,
            expected_total_rows=1,
            enforce_spec_sha256=True,  # Synthetic files have different SHA256 from real Champion V2
            allow_synthetic_fallback=False,
        )
    assert "SPEC §4.7 Split Authority Violation: Champion V2 train split SHA256 mismatch" in str(exc_info.value)


def test_split_map_forbids_synthetic_fallback_on_production_release(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Fail-closed: Calling generate_pinned_case_split_map with allow_synthetic_fallback=True on production release must raise."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    base_file = silver_base_dir / "bronze" / "train_base.parquet"
    _create_synthetic_base_parquet(base_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
    ])

    with pytest.raises(RuntimeError, match="allow_synthetic_fallback=True is strictly forbidden for (?:official release|production)"):
        generate_pinned_case_split_map(
            release_id="SREL_20261110_train_v2",
            batch_id="SBATCH_PROD_TEST",
            base_parquet_path=base_file,
            resolver=silver_resolver,
            allow_synthetic_fallback=True,
        )


def test_split_map_forbids_synthetic_fallback_on_future_official_release(
    silver_resolver: SilverStorageResolver,
    silver_base_dir: Path,
):
    """Fail-closed: Calling generate_pinned_case_split_map on future official release SREL_20261201_train_v3 must raise."""
    from credit_risk.silver.split_map import generate_pinned_case_split_map

    base_file = silver_base_dir / "bronze" / "train_base.parquet"
    _create_synthetic_base_parquet(base_file, [
        {"case_id": 1, "date_decision": "2019-01-01", "MONTH": 201901, "WEEK_NUM": 1, "target": 0},
    ])

    with pytest.raises(RuntimeError, match="allow_synthetic_fallback=True is strictly forbidden for official release 'SREL_20261201_train_v3'"):
        generate_pinned_case_split_map(
            release_id="SREL_20261201_train_v3",
            batch_id="SBATCH_FUTURE",
            base_parquet_path=base_file,
            resolver=silver_resolver,
            allow_synthetic_fallback=True,
            enforce_spec_sha256=False,
            expected_total_rows=None,
        )





