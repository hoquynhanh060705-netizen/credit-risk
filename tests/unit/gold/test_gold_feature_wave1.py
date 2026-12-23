"""Unit tests for Gold Feature Wave 1 (SPEC-GOLD-FEATURE-WAVE1 Revision 2).

Verifies criteria AC-W1-01 through AC-W1-07 on isolated synthetic fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path
import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.gold.contracts import (
    ForbiddenGoldLabelColumnError,
    GoldManifestIntegrityError,
    ScaffoldCardinalityMismatchError,
    assert_safe_01_path,
)
from credit_risk.gold.feature_wave1 import (
    D01_NUMERIC_COLUMNS,
    get_wave1_feature_specs,
    publish_gold_wave1_release,
    read_d01_applprev_features,
)
from credit_risk.gold.lifecycle import (
    read_gold_feature_table,
    verify_gold_foundation_release,
    verify_immutability_snapshots,
)
from credit_risk.gold.storage import (
    GoldStorageResolver,
    compute_file_sha256,
)
from credit_risk.silver.lifecycle import (
    MANDATORY_QUALITY_GATES,
    WAVE_TABLES,
    SilverLifecycleManager,
)
from credit_risk.silver.storage import SilverStorageResolver


def _build_synthetic_wave1_silver_release(
    silver_resolver: SilverStorageResolver,
    release_id: str = "SREL_SYNTH_W1_01",
) -> SilverLifecycleManager:
    """Create a complete 17-table, 3-wave FULL_COMMITTED synthetic Silver release with full D01 columns."""
    mgr = SilverLifecycleManager(silver_resolver)
    mgr.create_release(release_id, bronze_batch_id="B_SYNTH_01")

    base_cases = [101, 102, 103, 104, 105, 201, 301, 901]
    base_dates = [
        "2019-06-15",
        "2019-06-15",
        "2019-06-15",
        "2019-06-15",
        "2019-06-15",
        "2019-11-20",
        "2020-02-10",
        "2020-05-01",
    ]
    base_targets = [0, 1, 0, 1, 0, 1, 0, 1]

    wave_configs = [
        ("WAVE_1", "SBATCH_G_W1"),
        ("WAVE_2", "SBATCH_G_W2"),
        ("WAVE_3", "SBATCH_G_W3"),
    ]
    all_gates_true = {g: True for g in MANDATORY_QUALITY_GATES}

    for wave_name, batch_id in wave_configs:
        mgr.create_batch(release_id, batch_id, wave_name)
        mgr.start_batch(release_id, batch_id)
        staging_dir = silver_resolver.get_staging_dir(release_id, batch_id)
        rc: dict[str, dict[str, int]] = {}

        for tbl in WAVE_TABLES[wave_name]:
            tbl_dir = staging_dir / "tables" / tbl
            tbl_dir.mkdir(parents=True, exist_ok=True)

            if tbl == "base":
                t = pa.Table.from_pydict(
                    {
                        "case_id": base_cases,
                        "date_decision": base_dates,
                        "WEEK_NUM": [10, 10, 10, 10, 10, 30, 40, 50],
                        "MONTH": [201906] * 5 + [201911, 202002, 202005],
                        "target": base_targets,
                        "_silver_source_shard": ["train_base.parquet"] * 8,
                        "_silver_file_row_number": list(range(8)),
                        "_silver_dq_status": ["VALID"] * 8,
                        "_silver_dq_flags": [[] for _ in range(8)],
                        "_silver_nonfinite_count": [0] * 8,
                    },
                    schema=pa.schema(
                        [
                            ("case_id", pa.int64()),
                            ("date_decision", pa.string()),
                            ("WEEK_NUM", pa.int64()),
                            ("MONTH", pa.int64()),
                            ("target", pa.int64()),
                            ("_silver_source_shard", pa.string()),
                            ("_silver_file_row_number", pa.int64()),
                            ("_silver_dq_status", pa.string()),
                            ("_silver_dq_flags", pa.list_(pa.string())),
                            ("_silver_nonfinite_count", pa.int32()),
                        ]
                    ),
                )
                pq.write_table(t, tbl_dir / "part_0.parquet")
                rc[tbl] = {"source": 8, "accepted": 8, "quarantined": 0}
            elif tbl == "applprev_1":
                cids = [
                    102, 102,
                    103, 103, 103,
                    104, 104,
                    105, 105, 105, 105, 105,
                    201,
                    301,
                    901,
                ]
                ng1 = [0, 1, 0, 1, 2, 0, 1, 0, 1, 2, 3, 4, 0, 0, 0]
                vals = [
                    100.0, 200.0,
                    None, float("nan"), float("inf"),
                    0.0, 0.0,
                    0.0, 10.0, None, 999.0, 555.0,
                    25.0,
                    40.0,
                    777.0,
                ]
                dates = [
                    "2019-07-01", None,
                    "2019-01-10", "2019-01-11", "2019-01-12",
                    "2019-02-10", "2019-02-11",
                    "2019-03-01", "2019-03-02", "2019-03-03", "2019-08-01", "BAD_DATE",
                    "2019-10-01",
                    "2020-01-15",
                    "2020-01-01",
                ]
                n_rows = len(cids)
                t = pa.Table.from_pydict(
                    {
                        "case_id": cids,
                        "num_group1": ng1,
                        "annuity_853A": vals,
                        "credamount_590A": vals,
                        "currdebt_94A": vals,
                        "actualdpd_943P": vals,
                        "creationdate_885D": dates,
                        "_silver_source_shard": ["train_applprev_1_0.parquet"] * n_rows,
                        "_silver_file_row_number": list(range(n_rows)),
                        "_silver_dq_status": ["VALID"] * n_rows,
                        "_silver_dq_flags": [[] for _ in range(n_rows)],
                        "_silver_nonfinite_count": [0] * n_rows,
                    },
                    schema=pa.schema(
                        [
                            ("case_id", pa.int64()),
                            ("num_group1", pa.int64()),
                            ("annuity_853A", pa.float64()),
                            ("credamount_590A", pa.float64()),
                            ("currdebt_94A", pa.float64()),
                            ("actualdpd_943P", pa.float64()),
                            ("creationdate_885D", pa.string()),
                            ("_silver_source_shard", pa.string()),
                            ("_silver_file_row_number", pa.int64()),
                            ("_silver_dq_status", pa.string()),
                            ("_silver_dq_flags", pa.list_(pa.string())),
                            ("_silver_nonfinite_count", pa.int32()),
                        ]
                    ),
                )
                pq.write_table(t, tbl_dir / "part_0.parquet")
                rc[tbl] = {"source": n_rows, "accepted": n_rows, "quarantined": 0}
            else:
                t = pa.Table.from_pydict(
                    {
                        "case_id": [101, 201],
                        "_silver_source_shard": [f"{tbl}.parquet"] * 2,
                        "_silver_file_row_number": [0, 1],
                        "_silver_dq_status": ["VALID", "VALID"],
                        "_silver_dq_flags": [[], []],
                        "_silver_nonfinite_count": [0, 0],
                    },
                    schema=pa.schema(
                        [
                            ("case_id", pa.int64()),
                            ("_silver_source_shard", pa.string()),
                            ("_silver_file_row_number", pa.int64()),
                            ("_silver_dq_status", pa.string()),
                            ("_silver_dq_flags", pa.list_(pa.string())),
                            ("_silver_nonfinite_count", pa.int32()),
                        ]
                    ),
                )
                pq.write_table(t, tbl_dir / "part_0.parquet")
                rc[tbl] = {"source": 2, "accepted": 2, "quarantined": 0}

        if wave_name == "WAVE_1":
            split_map_path = silver_resolver.get_pinned_case_split_map_path(
                release_id=release_id, batch_id=batch_id, is_staging=True
            )
            split_map_path.parent.mkdir(parents=True, exist_ok=True)
            map_tbl = pa.Table.from_pydict(
                {
                    "case_id": base_cases,
                    "internal_split": [
                        "TRAIN", "TRAIN", "TRAIN", "TRAIN", "TRAIN",
                        "TRAIN",
                        "VALIDATION",
                        "QUARANTINED_INTERNAL_TEST",
                    ],
                    "internal_subsplit": [
                        "TRAIN_FIT", "TRAIN_FIT", "TRAIN_FIT", "TRAIN_FIT", "TRAIN_FIT",
                        "TRAIN_STOP",
                        "VALIDATION",
                        "QUARANTINED_INTERNAL_TEST",
                    ],
                },
                schema=pa.schema(
                    [
                        ("case_id", pa.int64()),
                        ("internal_split", pa.string()),
                        ("internal_subsplit", pa.string()),
                    ]
                ),
            )
            pq.write_table(map_tbl, split_map_path)

        mgr.verify_batch(
            release_id,
            batch_id,
            gate_results=all_gates_true,
            row_counts=rc,
        )
        mgr.commit_batch(release_id, batch_id)

    return mgr


def _setup_wave1_fixture(tmp_path: Path, silver_rel_id: str = "SREL_W1_01", gold_rel_id: str = "GREL_W1_01"):
    silver_dir = tmp_path / "silver_data"
    gold_dir = tmp_path / "gold_data"
    silver_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)

    silver_res = SilverStorageResolver(base_dir=silver_dir)
    gold_res = GoldStorageResolver(data_root=gold_dir)
    _build_synthetic_wave1_silver_release(silver_res, silver_rel_id)

    publish_gold_wave1_release(
        gold_release_id=gold_rel_id,
        silver_release_id=silver_rel_id,
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )
    return silver_res, gold_res


def test_ac_w1_01_split_allowlist_and_safe01_enforcement(tmp_path: Path) -> None:
    """AC-W1-01: Verifies split allowlist and SAFE-01 path guard."""
    with pytest.raises(PermissionError, match="SAFE-01"):
        assert_safe_01_path("some/path/to/test.parquet")

    with pytest.raises(PermissionError, match="SAFE-01"):
        assert_safe_01_path("path/with/*/wildcard")

    silver_dir = tmp_path / "silver_data"
    gold_dir = tmp_path / "gold_data"
    silver_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)
    silver_res = SilverStorageResolver(base_dir=silver_dir)
    gold_res = GoldStorageResolver(data_root=gold_dir)
    _build_synthetic_wave1_silver_release(silver_res, "SREL_W1_AC01")

    # Publishing with empty allowlist fails-closed
    with pytest.raises(ValueError, match="allowed_internal_splits must be a non-empty sequence"):
        publish_gold_wave1_release(
            gold_release_id="GREL_W1_AC01_EMPTY",
            silver_release_id="SREL_W1_AC01",
            gold_resolver=gold_res,
            silver_resolver=silver_res,
            allowed_internal_splits=[],
        )

    # Publishing with None allowlist also fails-closed (AC-W1-01)
    with pytest.raises(ValueError, match="allowed_internal_splits must be a non-empty sequence"):
        publish_gold_wave1_release(
            gold_release_id="GREL_W1_AC01_NONE",
            silver_release_id="SREL_W1_AC01",
            gold_resolver=gold_res,
            silver_resolver=silver_res,
            allowed_internal_splits=None,
        )


def test_ac_w1_02_target_isolation_perimeter(tmp_path: Path) -> None:
    """AC-W1-02: Schema footers of all Wave 1 feature tables strictly forbid target columns."""
    _, gold_res = _setup_wave1_fixture(tmp_path, "SREL_W1_AC02", "GREL_W1_AC02")
    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_W1_AC02"))

    for subsplit in ["TRAIN_FIT", "TRAIN_STOP", "VALIDATION"]:
        feat_path = layout.get_feature_file("d01_applprev", subsplit)
        assert feat_path.exists()
        schema = pq.read_schema(feat_path)
        assert "target" not in schema.names
        assert "target_amount" not in schema.names

    # Adversarial probe: inject target column into a feature parquet and confirm fail-closed rejection
    bad_table_path = tmp_path / "bad_feat.parquet"
    bad_t = pa.Table.from_pydict({"case_id": [101], "target": [1]})
    pq.write_table(bad_t, bad_table_path)
    from credit_risk.gold.contracts import assert_no_forbidden_label_columns_in_parquet
    with pytest.raises(ForbiddenGoldLabelColumnError, match="AC-03 Violation"):
        assert_no_forbidden_label_columns_in_parquet(bad_table_path)


def test_ac_w1_03_scaffold_cardinality_and_deduplication(tmp_path: Path) -> None:
    """AC-W1-03: Feature tables must strictly match scaffold case_id 1:1 and reject duplicates."""
    _, gold_res = _setup_wave1_fixture(tmp_path, "SREL_W1_AC03", "GREL_W1_AC03")
    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_W1_AC03"))

    con = duckdb.connect()
    try:
        for subsplit in ["TRAIN_FIT", "TRAIN_STOP", "VALIDATION"]:
            feat_file = str(layout.get_feature_file("d01_applprev", subsplit).resolve()).replace("\\", "/")
            scaf_file = str(layout.get_scaffold_file(subsplit).resolve()).replace("\\", "/")

            # Invariant: COUNT(*) = COUNT(case_id) = COUNT(DISTINCT case_id) = scaffold row count
            res = con.execute(
                f"""
                SELECT
                    COUNT(*) as total_rows,
                    COUNT(case_id) as non_null_ids,
                    COUNT(DISTINCT case_id) as distinct_ids,
                    (SELECT COUNT(*) FROM read_parquet('{scaf_file}')) as scaf_count
                FROM read_parquet('{feat_file}')
                """
            ).fetchone()
            assert res[0] == res[1] == res[2] == res[3]

            # Invariant: Both set differences are empty
            diff_res = con.execute(
                f"""
                SELECT
                    (SELECT COUNT(*) FROM (SELECT case_id FROM read_parquet('{feat_file}') EXCEPT SELECT case_id FROM read_parquet('{scaf_file}'))) as extra_ids,
                    (SELECT COUNT(*) FROM (SELECT case_id FROM read_parquet('{scaf_file}') EXCEPT SELECT case_id FROM read_parquet('{feat_file}'))) as missing_ids
                """
            ).fetchone()
            assert diff_res[0] == 0 and diff_res[1] == 0
    finally:
        con.close()

    # Adversarial probes: verify that missing, extra, and duplicate IDs are strictly rejected
    from credit_risk.gold.scaffold import verify_feature_table_against_scaffold
    scaf_p = layout.get_scaffold_file("VALIDATION")
    adv_dir = tmp_path / "adversarial_scaf_tests"
    adv_dir.mkdir(parents=True, exist_ok=True)

    # 1. Missing ID
    p_missing = adv_dir / "feat_missing.parquet"
    pq.write_table(pa.Table.from_pydict({"case_id": pa.array([], type=pa.int64())}), p_missing)
    with pytest.raises(ScaffoldCardinalityMismatchError):
        verify_feature_table_against_scaffold(p_missing, scaf_p)

    # 2. Extra ID
    p_extra = adv_dir / "feat_extra.parquet"
    pq.write_table(pa.Table.from_pydict({"case_id": [301, 999999]}), p_extra)
    with pytest.raises(ScaffoldCardinalityMismatchError):
        verify_feature_table_against_scaffold(p_extra, scaf_p)

    # 3. Duplicate ID
    p_dup = adv_dir / "feat_dup.parquet"
    pq.write_table(pa.Table.from_pydict({"case_id": [301, 301]}), p_dup)
    with pytest.raises(ScaffoldCardinalityMismatchError):
        verify_feature_table_against_scaffold(p_dup, scaf_p)


def test_ac_w1_04_pit_filtering_and_audit_conservation(tmp_path: Path) -> None:
    """AC-W1-04: Structural PIT filtering excludes future and missing/invalid dates and conserves rows."""
    _, gold_res = _setup_wave1_fixture(tmp_path, "SREL_W1_AC04", "GREL_W1_AC04")
    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_W1_AC04"))

    con = duckdb.connect()
    try:
        # Read diagnostics/gold_pit_audit_summary.parquet
        audit_path = str(layout.pit_audit_file.resolve()).replace("\\", "/")
        audit_df = con.execute(f"SELECT * FROM read_parquet('{audit_path}') WHERE feature_group_name = 'd01_applprev'").df()

        # Invariant: total_input_rows = retained_valid_pit_rows + filtered_post_decision_rows + filtered_null_or_unparseable_date_rows
        for _, row in audit_df.iterrows():
            assert row["total_input_rows"] == (
                row["retained_valid_pit_rows"]
                + row["filtered_post_decision_rows"]
                + row["filtered_null_or_unparseable_date_rows"]
            )

        # On TRAIN_FIT: 2 post-decision rows and 2 null/unparseable rows were excluded
        fit_audit = audit_df[audit_df["subsplit"] == "TRAIN_FIT"].iloc[0]
        assert fit_audit["filtered_post_decision_rows"] == 2
        assert fit_audit["filtered_null_or_unparseable_date_rows"] == 2
        assert fit_audit["retained_valid_pit_rows"] == 8

        # Verify manifest disclaimers
        manifest = json.loads(layout.manifest_file.read_text(encoding="utf-8"))
        assert manifest["temporal_pit_status"] == "STRUCTURAL_DATE_FILTER_ONLY_PRODUCTION_PIT_NOT_VERIFIED"
        assert "chronology_disclaimer" in manifest
    finally:
        con.close()


def test_ac_w1_05_four_state_mnar_mathematics(tmp_path: Path) -> None:
    """AC-W1-05: Verifies exact 4-state mathematical outcomes on d01_applprev."""
    _, gold_res = _setup_wave1_fixture(tmp_path, "SREL_W1_AC05", "GREL_W1_AC05")
    rel = read_d01_applprev_features("GREL_W1_AC05", "TRAIN_FIT", gold_res)
    df = rel.df().sort_values("case_id").reset_index(drop=True)

    # 1. case 101: NO_RECORD gốc
    c101 = df[df["case_id"] == 101].iloc[0]
    assert c101["has_d01_applprev_records"] == False
    assert c101["d01_applprev_record_count"] == 0
    assert c101["d01_applprev_annuity_853A_nonnull_count"] == 0
    assert pd.isna(c101["d01_applprev_annuity_853A_sum"])
    assert pd.isna(c101["d01_applprev_annuity_853A_avg"])
    assert pd.isna(c101["d01_applprev_credamount_590A_sum"])
    assert pd.isna(c101["d01_applprev_currdebt_94A_avg"])
    assert pd.isna(c101["d01_applprev_actualdpd_943P_max"])

    # 2. case 102: NO_RECORD do bị lọc hết bởi PIT (1 post-decision row + 1 NULL date row)
    c102 = df[df["case_id"] == 102].iloc[0]
    assert c102["has_d01_applprev_records"] == False
    assert c102["d01_applprev_record_count"] == 0
    assert c102["d01_applprev_annuity_853A_nonnull_count"] == 0
    assert pd.isna(c102["d01_applprev_annuity_853A_sum"])

    # 3. case 103: ALL_NULL (3 valid past rows with None, NaN, Inf)
    c103 = df[df["case_id"] == 103].iloc[0]
    assert c103["has_d01_applprev_records"] == True
    assert c103["d01_applprev_record_count"] == 3
    assert c103["d01_applprev_annuity_853A_nonnull_count"] == 0
    assert pd.isna(c103["d01_applprev_annuity_853A_sum"])
    assert pd.isna(c103["d01_applprev_credamount_590A_sum"])

    # 4. case 104: ALL_ZERO (2 valid past rows with 0.0)
    c104 = df[df["case_id"] == 104].iloc[0]
    assert c104["has_d01_applprev_records"] == True
    assert c104["d01_applprev_record_count"] == 2
    assert c104["d01_applprev_annuity_853A_nonnull_count"] == 2
    assert c104["d01_applprev_annuity_853A_sum"] == 0.0
    assert c104["d01_applprev_annuity_853A_avg"] == 0.0
    assert c104["d01_applprev_annuity_853A_min"] == 0.0
    assert c104["d01_applprev_annuity_853A_max"] == 0.0
    assert c104["d01_applprev_credamount_590A_sum"] == 0.0
    assert c104["d01_applprev_currdebt_94A_avg"] == 0.0
    assert c104["d01_applprev_actualdpd_943P_max"] == 0.0

    # 5. case 105: MIXED_FINITE (3 past rows with [0.0, 10.0, None]; 1 post-decision & 1 bad date excluded)
    c105 = df[df["case_id"] == 105].iloc[0]
    assert c105["has_d01_applprev_records"] == True
    assert c105["d01_applprev_record_count"] == 3
    assert c105["d01_applprev_annuity_853A_nonnull_count"] == 2
    assert c105["d01_applprev_annuity_853A_sum"] == 10.0
    assert c105["d01_applprev_annuity_853A_avg"] == 5.0
    assert c105["d01_applprev_annuity_853A_min"] == 0.0
    assert c105["d01_applprev_annuity_853A_max"] == 10.0
    assert c105["d01_applprev_credamount_590A_sum"] == 10.0
    assert c105["d01_applprev_currdebt_94A_avg"] == 5.0
    assert c105["d01_applprev_actualdpd_943P_max"] == 10.0


def test_ac_w1_06_sibling_staging_and_rogue_file_rejection(tmp_path: Path) -> None:
    """AC-W1-06: Verifies rogue feature file rejection (both parquet and non-parquet) and atomic publication."""
    _, gold_res = _setup_wave1_fixture(tmp_path, "SREL_W1_AC06", "GREL_W1_AC06")
    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_W1_AC06"))

    # Reader rejects unlisted feature group
    with pytest.raises(GoldManifestIntegrityError, match="not registered in gold_release_manifest.json"):
        read_gold_feature_table("GREL_W1_AC06", "rogue_feature_group", "TRAIN_FIT", gold_res)

    # 1. Injected rogue parquet file on disk causes verification failure
    rogue_dir = layout.feature_tables_dir / "unlisted_rogue"
    rogue_dir.mkdir(parents=True, exist_ok=True)
    rogue_file = rogue_dir / "train_fit.parquet"
    import pyarrow as pa
    t_rogue = pa.Table.from_pydict({"case_id": [101], "val": [1.0]})
    pq.write_table(t_rogue, rogue_file)

    with pytest.raises(GoldManifestIntegrityError, match="Rogue feature file detected on disk"):
        verify_gold_foundation_release("GREL_W1_AC06", gold_res)

    rogue_file.unlink()
    rogue_dir.rmdir()

    # 2. Injected non-parquet rogue file on disk also causes verification failure (AC-W1-06)
    rogue_txt = layout.feature_tables_dir / "untracked_notes.tmp"
    rogue_txt.write_text("rogue non-parquet data", encoding="utf-8")
    with pytest.raises(GoldManifestIntegrityError, match="Rogue feature file detected on disk"):
        verify_gold_foundation_release("GREL_W1_AC06", gold_res)
    rogue_txt.unlink()

    # 3. Tampering with gold_release_manifest.json on disk before marker creation fails-closed (AC-W1-06)
    from credit_risk.gold.lifecycle import publish_gold_foundation_release
    def _corrupt_manifest_hook(committed_layout):
        committed_layout.manifest_file.write_text('{"corrupted": true}', encoding="utf-8")

    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver_data")
    with pytest.raises(GoldManifestIntegrityError, match="AC-W1-06 Violation"):
        publish_gold_foundation_release(
            gold_release_id="GREL_CORRUPT_MANIFEST_HOOK",
            silver_release_id="SREL_W1_AC06",
            feature_group_specs=[],
            silver_resolver=silver_res,
            gold_resolver=gold_res,
            fail_after_rename_before_marker_hook=_corrupt_manifest_hook,
        )
    corrupt_layout = gold_res.get_layout(gold_res.get_release_dir("GREL_CORRUPT_MANIFEST_HOOK"))
    assert not corrupt_layout.success_marker_file.exists()

    # 4. Field-level tampering of source_silver_release_id or chronology_disclaimer fails-closed before marker (AC-W1-06)
    def _tamper_lineage_hook(committed_layout):
        raw = json.loads(committed_layout.manifest_file.read_text(encoding="utf-8"))
        raw["source_silver_release_id"] = "SREL_TAMPERED"
        committed_layout.manifest_file.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(GoldManifestIntegrityError, match="key 'source_silver_release_id' mismatch"):
        publish_gold_foundation_release(
            gold_release_id="GREL_TAMPER_LINEAGE_HOOK",
            silver_release_id="SREL_W1_AC06",
            feature_group_specs=[],
            silver_resolver=silver_res,
            gold_resolver=gold_res,
            fail_after_rename_before_marker_hook=_tamper_lineage_hook,
        )
    tamper_layout = gold_res.get_layout(gold_res.get_release_dir("GREL_TAMPER_LINEAGE_HOOK"))
    assert not tamper_layout.success_marker_file.exists()


def test_ac_w1_07_immutability_verification(tmp_path: Path) -> None:
    """AC-W1-07: Verifies snapshot immutability verification logic."""
    pre = {
        "silver_source_sha256": {"src/credit_risk/silver/reader.py": "abc"},
        "external_protected_assets": {
            "03_gold/feature_tables/table.parquet": {"exists": True, "size": 1024, "sha256": "sha_pre"}
        },
        "git_status_porcelain": [" M docs/multi_agent_governance.md"],
        "dirty_files": {"docs/multi_agent_governance.md": "gov_sha_pre"},
    }

    # Clean post snapshot passes
    post_clean = json.loads(json.dumps(pre))
    verify_immutability_snapshots(pre, post_clean)

    # Mutated dirty file fails
    post_bad_dirty = json.loads(json.dumps(pre))
    post_bad_dirty["dirty_files"]["docs/multi_agent_governance.md"] = "gov_sha_mutated"
    with pytest.raises(GoldManifestIntegrityError, match="Pre-existing dirty repository file was mutated"):
        verify_immutability_snapshots(pre, post_bad_dirty)

    # Newly added file outside allowed scope fails even if git status line didn't change (AC-W1-07)
    post_unauthorized_new = json.loads(json.dumps(pre))
    post_unauthorized_new["dirty_files"]["src/credit_risk/bronze/unauthorized_leak.py"] = "bad_sha"
    with pytest.raises(GoldManifestIntegrityError, match="Unauthorized newly created file detected outside allowed Gold scope"):
        verify_immutability_snapshots(pre, post_unauthorized_new)
