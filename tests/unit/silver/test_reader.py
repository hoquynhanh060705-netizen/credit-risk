"""Unit tests for Silver Read API and Safe Normalized Views (Milestone 4)."""

from pathlib import Path
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.silver.contracts import (
    DQFlag,
    DQStatus,
    ReadMode,
    ValueMode,
)
from credit_risk.silver.lifecycle import (
    ReleaseNotFoundError,
    SilverLifecycleManager,
)
from credit_risk.silver.reader import (
    SilverReader,
    read_silver_table,
    register_silver_views,
)
from credit_risk.silver.routing import SilverTableRouter
from credit_risk.silver.storage import SilverStorageResolver


def _create_synthetic_static_0_source(file_path: Path) -> Path:
    """Helper to write synthetic static_0 Parquet file with mixed valid, warning, and quarantined rows."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [
            # Row 1: Valid clean row
            {"case_id": 1001, "annuity_780A": 500.0, "maininc_215A": 1000.0},
            # Row 2: Warning row with NaN
            {"case_id": 1002, "annuity_780A": float("nan"), "maininc_215A": 1200.0},
            # Row 3: Warning row with Inf
            {"case_id": 1003, "annuity_780A": float("inf"), "maininc_215A": 1500.0},
            # Row 4: Quarantined row with orphan case_id (not in base)
            {"case_id": 9999, "annuity_780A": 300.0, "maininc_215A": 800.0},
        ],
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("annuity_780A", pa.float64()),
            ("maininc_215A", pa.float64()),
        ]),
    )
    pq.write_table(table, file_path)
    return file_path


@pytest.fixture
def populated_silver_release(silver_resolver: SilverStorageResolver, silver_base_dir: Path):
    """Sets up a committed Silver Release with processed static_0 table."""
    release_id = "SREL_READER_TEST_001"
    batch_id = "SBATCH_W1_TEST_001"
    lcm = SilverLifecycleManager(silver_resolver)

    # 1. Initialize release and batch
    lcm.create_release(release_id=release_id, source_split="train")
    lcm.create_batch(release_id=release_id, batch_id=batch_id, wave_name="WAVE_1", tables=["static_0"])
    lcm.start_batch(release_id=release_id, batch_id=batch_id)

    # 2. Process table in staging
    con = duckdb.connect()
    con.execute("CREATE TABLE _base_keys AS SELECT 1001::BIGINT AS case_id UNION ALL SELECT 1002 UNION ALL SELECT 1003")
    src_file = silver_base_dir / "bronze" / "train_static_0_src.parquet"
    _create_synthetic_static_0_source(src_file)

    router = SilverTableRouter(silver_resolver)
    router.process_table(
        table_name="static_0",
        source_parquet_paths=[src_file],
        release_id=release_id,
        batch_id=batch_id,
        con=con,
        base_case_ids_table="_base_keys",
        is_staging=True,
    )

    # 3. Transition batch to VERIFIED and COMMITTED
    lcm.verify_batch(
        release_id=release_id,
        batch_id=batch_id,
        gate_results={"S_GATE_01": True, "S_GATE_06": True, "S_GATE_07": True},
    )
    lcm.commit_batch(release_id=release_id, batch_id=batch_id)
    lcm.set_active_release(release_id=release_id, source_split="train")

    return release_id, batch_id


def test_read_silver_table_accepted_records_mode(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """accepted_records mode only reads from tables/ and excludes quarantine/."""
    release_id, batch_id = populated_silver_release
    rel = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df = rel.df()

    # Total 3 accepted rows (1 clean, 2 warning), 0 quarantined
    assert len(df) == 3
    assert set(df["case_id"]) == {1001, 1002, 1003}
    assert (df["_silver_dq_status"].isin(["VALID", "WARNING"])).all()


def test_read_silver_table_quarantined_records_mode(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """quarantined_records mode only reads from quarantine/."""
    release_id, batch_id = populated_silver_release
    rel = read_silver_table(
        table_name="static_0",
        read_mode="quarantined_records",
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df = rel.df()

    # Total 1 quarantined row
    assert len(df) == 1
    assert df["_silver_dq_status"].iloc[0] == "QUARANTINED"
    assert df["case_id"].iloc[0] == 9999
    assert DQFlag.QUARANTINE_ORPHAN_BASE_CASE in list(df["_silver_dq_flags"].iloc[0])


def test_read_silver_table_all_records_mode(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """all_records mode returns the union of accepted and quarantined rows (100% source conservation)."""
    release_id, batch_id = populated_silver_release
    rel = read_silver_table(
        table_name="static_0",
        read_mode="all_records",
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df = rel.df()

    # Total 4 rows = 3 accepted + 1 quarantined
    assert len(df) == 4
    status_counts = df["_silver_dq_status"].value_counts().to_dict()
    assert status_counts.get("QUARANTINED") == 1
    assert status_counts.get("WARNING") == 2
    assert status_counts.get("VALID") == 1


def test_read_silver_table_safe_null_transforms_nan_and_inf(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """value_mode='safe_null' projects IEEE-754 NaN and Inf as SQL NULL on DOUBLE columns."""
    release_id, batch_id = populated_silver_release
    rel = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        value_mode="safe_null",
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df = rel.df()

    row_1001 = df[df["case_id"] == 1001].iloc[0]
    row_1002 = df[df["case_id"] == 1002].iloc[0]
    row_1003 = df[df["case_id"] == 1003].iloc[0]

    # Valid float preserved
    assert row_1001["annuity_780A"] == 500.0
    # NaN converted to NULL (None/pandas NaN)
    assert row_1002["annuity_780A"] is None or df["annuity_780A"].isna().iloc[1]
    # Inf converted to NULL
    assert row_1003["annuity_780A"] is None or df["annuity_780A"].isna().iloc[2]


def test_read_silver_table_raw_exact_preserves_nan_and_inf(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """value_mode='raw_exact' returns NaN and Inf verbatim without modification."""
    release_id, batch_id = populated_silver_release
    con = duckdb.connect()
    rel = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        value_mode="raw_exact",
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
        con=con,
    )
    # Query duckdb directly from relation to inspect IEEE specials
    nan_check = con.execute("SELECT isnan(annuity_780A) FROM rel WHERE case_id = 1002").fetchone()[0]
    inf_check = con.execute("SELECT isinf(annuity_780A) FROM rel WHERE case_id = 1003").fetchone()[0]
    con.close()

    assert nan_check is True
    assert inf_check is True


def test_read_silver_table_exclude_dq_flags(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """exclude_dq_flags filters out rows containing specified flags."""
    release_id, batch_id = populated_silver_release
    rel = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        exclude_dq_flags=[DQFlag.WARN_NONFINITE_FLOAT],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df = rel.df()

    # The 2 rows with NaN/Inf both had WARN_NONFINITE_FLOAT, so only row 1001 remains
    assert len(df) == 1
    assert df["case_id"].iloc[0] == 1001


def test_register_silver_views(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """register_silver_views creates valid DuckDB views that can be queried via SQL."""
    release_id, batch_id = populated_silver_release
    con = duckdb.connect()

    registered = register_silver_views(
        con=con,
        release_id=release_id,
        read_mode="accepted_records",
        value_mode="safe_null",
        tables=["static_0"],
        require_full_release=False,
        resolver=silver_resolver,
    )

    assert "silver_clean_static_0" in registered
    assert "silver_static_0" in registered

    # Query the registered view
    res = con.execute("SELECT COUNT(*) FROM silver_clean_static_0").fetchone()[0]
    assert res == 3

    # Query with SQL filter
    filtered = con.execute("SELECT case_id FROM silver_static_0 WHERE maininc_215A > 1100").fetchall()
    assert set(r[0] for r in filtered) == {1002, 1003}
    con.close()


def test_read_silver_table_validation_errors(silver_resolver: SilverStorageResolver):
    """Invalid arguments raise ValueError."""
    with pytest.raises(ValueError, match="Unknown table"):
        require_full_release=False,
        read_silver_table("non_existent_table", resolver=silver_resolver)

    with pytest.raises(ValueError, match="Unknown read_mode"):
        require_full_release=False,
        read_silver_table("base", read_mode="invalid_mode", resolver=silver_resolver)

    with pytest.raises(ValueError, match="Unknown value_mode"):
        require_full_release=False,
        read_silver_table("base", value_mode="invalid_value_mode", resolver=silver_resolver)


def test_silver_reader_class(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """Tests the high-level SilverReader object-oriented API."""
    release_id, batch_id = populated_silver_release
    reader = SilverReader(resolver=silver_resolver, release_id=release_id)

    rel = reader.read_table("static_0", read_mode=ReadMode.ACCEPTED_RECORDS, require_full_release=False)
    assert rel.count("*").fetchone()[0] == 3

    views = reader.register_views(tables=["static_0"], require_full_release=False)
    assert "silver_clean_static_0" in views
    con_res = reader.con.execute("SELECT COUNT(*) FROM silver_clean_static_0").fetchone()[0]
    assert con_res == 3


def test_read_silver_table_allowed_internal_splits_success_and_case_insensitive(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """Finding R-M4-02 & R-M4-03: Semi-join on split map works and normalizes lower-case split strings."""
    release_id, batch_id = populated_silver_release

    # Create synthetic pinned_case_split_map.parquet
    diag_dir = silver_resolver.get_diagnostics_dir(release_id)
    diag_dir.mkdir(parents=True, exist_ok=True)
    split_map_file = diag_dir / "pinned_case_split_map.parquet"

    table = pa.Table.from_pylist(
        [
            {"case_id": 1001, "internal_split": "TRAIN", "internal_subsplit": "TRAIN_FIT"},
            {"case_id": 1002, "internal_split": "TRAIN", "internal_subsplit": "TRAIN_STOP"},
            {"case_id": 1003, "internal_split": "VALIDATION", "internal_subsplit": "VALIDATION"},
        ],
        schema=pa.schema([
            ("case_id", pa.int64()),
            ("internal_split", pa.string()),
            ("internal_subsplit", pa.string()),
        ]),
    )
    pq.write_table(table, split_map_file)

    # 1. Query with uppercase 'TRAIN'
    rel_train = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        allowed_internal_splits=["TRAIN"],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    df_train = rel_train.df()
    assert len(df_train) == 2
    assert set(df_train["case_id"]) == {1001, 1002}

    # 2. Query with lowercase 'train' (Finding R-M4-03: case-insensitive normalization)
    rel_lower = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        allowed_internal_splits=["train"],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    assert len(rel_lower.df()) == 2

    # 3. Query subsplit 'TRAIN_FIT'
    rel_fit = read_silver_table(
        table_name="static_0",
        read_mode="accepted_records",
        allowed_internal_splits=["train_fit"],
        release_id=release_id,
        batch_id=batch_id,
        require_full_release=False,
        resolver=silver_resolver,
    )
    assert len(rel_fit.df()) == 1
    assert rel_fit.df()["case_id"].iloc[0] == 1001


def test_read_silver_table_allowed_internal_splits_missing_map_raises_file_not_found(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """Finding R-M4-01 & T-M4-01: Fail-closed with FileNotFoundError when split map is missing."""
    release_id, batch_id = populated_silver_release

    # Ensure no split map exists in diagnostics
    diag_dir = silver_resolver.get_diagnostics_dir(release_id)
    split_map_file = diag_dir / "pinned_case_split_map.parquet"
    if split_map_file.exists():
        split_map_file.unlink()

    with pytest.raises(FileNotFoundError, match="Data Leakage Guard"):
        read_silver_table(
            table_name="static_0",
            read_mode="accepted_records",
            allowed_internal_splits=["TRAIN"],
            release_id=release_id,
            batch_id=batch_id,
            require_full_release=False,
            resolver=silver_resolver,
        )


def test_read_silver_table_exclude_dq_flags_special_chars_rejected(
    silver_resolver: SilverStorageResolver,
    populated_silver_release: tuple[str, str],
):
    """Finding R-M4-04: Flags containing illegal special characters or injection patterns are rejected."""
    release_id, batch_id = populated_silver_release

    with pytest.raises(ValueError, match="Invalid DQ flag code"):
        read_silver_table(
            table_name="static_0",
            read_mode="accepted_records",
            exclude_dq_flags=["FLAG' OR 1=1 --"],
            release_id=release_id,
            batch_id=batch_id,
            require_full_release=False,
            resolver=silver_resolver,
        )
