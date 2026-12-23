"""Unit Tests for Gold Foundation (`SPEC-GOLD-FOUNDATION-V1`, Frozen Criteria AC-01..AC-07)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.gold import (
    CHRONOLOGY_DISCLAIMER_CONSTANT,
    TEMPORAL_PIT_STATUS_CONSTANT,
    ForbiddenGoldLabelColumnError,
    ForbiddenGoldSplitError,
    GoldFeatureGroupSpec,
    GoldManifestIntegrityError,
    GoldReleaseAlreadyExistsError,
    GoldReleaseNotCommittedError,
    GoldStorageResolver,
    InvalidEventDateError,
    InvalidScaffoldDateError,
    PITMode,
    PostDecisionLeakageError,
    ScaffoldCardinalityMismatchError,
    UpstreamSilverReleaseError,
    aggregate_child_to_gold_scaffold,
    apply_structural_pit_filter,
    assert_no_forbidden_label_columns_in_parquet,
    assert_safe_01_path,
     materialize_gold_scaffolds_and_labels,
    publish_gold_foundation_release,
    read_gold_feature_table,
    read_gold_labels,
    read_silver_for_gold,
    validate_allowed_gold_splits,
    verify_gold_foundation_release,
    verify_immutability_snapshots,
    verify_scaffolds_and_labels_against_split_map,
    verify_upstream_silver_release,
)
from credit_risk.silver.lifecycle import (
    ALL_17_TABLES,
    MANDATORY_QUALITY_GATES,
    WAVE_TABLES,
    ReleaseStatus,
    SilverLifecycleManager,
)
from credit_risk.silver.storage import SilverStorageResolver


def _build_synthetic_full_silver_release(
    silver_resolver: SilverStorageResolver,
    release_id: str = "SREL_SYNTH_GOLD_01",
    omit_wave3_commit: bool = False,
) -> SilverLifecycleManager:
    """Create a complete 17-table, 3-wave FULL_COMMITTED synthetic Silver release."""
    mgr = SilverLifecycleManager(silver_resolver)
    mgr.create_release(release_id, bronze_batch_id="B_SYNTH_01")

    # 8 cases across all 4 subsplits (including QUARANTINED_INTERNAL_TEST which must be excluded by Gold)
    # 101..105 -> TRAIN_FIT (5 cases for testing all 5 MNAR/PIT states!)
    # 201 -> TRAIN_STOP
    # 301 -> VALIDATION
    # 901 -> QUARANTINED_INTERNAL_TEST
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
                # Construct rows covering all PIT and MNAR cases on TRAIN_FIT (T0 = 2019-06-15):
                # case 101: NO_RECORD (0 rows in applprev_1)
                # case 102: 2 rows, but 1 is post-decision ('2019-07-01' > T0) and 1 has NULL date -> becomes NO_RECORD after PIT!
                # case 103: 3 valid past rows ('2019-01-10'), values are [None, NaN, +Inf] -> ALL_NULL!
                # case 104: 2 valid past rows ('2019-02-10'), values are [0.0, 0.0] -> ALL_ZERO!
                # case 105: 3 valid past rows ('2019-03-10') with [0.0, 10.0, None]
                #           + 1 post-decision row ('2019-08-01') with 999.0
                #           + 1 unparseable date row ('BAD_DATE') with 555.0 -> MIXED_FINITE (sum=10, avg=5, min=0, max=10, nonnull=2)!
                # case 201 (TRAIN_STOP, T0='2019-11-20'): 1 valid row ('2019-10-01') with 25.0
                # case 301 (VALIDATION, T0='2020-02-10'): 1 valid row ('2020-01-15') with 40.0
                # case 901 (QUARANTINED_INTERNAL_TEST): 1 row with 777.0 (must never be read into Gold)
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
            # Write pinned_case_split_map.parquet in WAVE_1 diagnostics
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

        mgr.verify_batch(release_id, batch_id, gate_results=all_gates_true, row_counts=rc)
        if wave_name == "WAVE_3" and omit_wave3_commit:
            continue
        mgr.commit_batch(release_id, batch_id)

    return mgr


# =====================================================================
# AC-01: Upstream Silver Gate, Mandatory Split Allowlist & SAFE-01
# =====================================================================


def test_ac01_safe01_rejects_test_parquet_and_wildcards() -> None:
    """AC-01: SAFE-01 guard rejects test.parquet and wildcard globs."""
    with pytest.raises(PermissionError, match="SAFE-01 Violation"):
        assert_safe_01_path("03_gold/champion_v2_marts/20261005T182032_dbf4896212/test.parquet")
    with pytest.raises(PermissionError, match="SAFE-01 Violation"):
        assert_safe_01_path("data/batches/*/part.parquet")


def test_ac01_validate_allowed_gold_splits_enforces_non_empty_allowlist() -> None:
    """AC-01: Rejects None, empty list, or splits outside {'TRAIN', 'VALIDATION', 'TRAIN_FIT', 'TRAIN_STOP'}."""
    with pytest.raises(ForbiddenGoldSplitError, match="non-empty sequence"):
        validate_allowed_gold_splits(None)
    with pytest.raises(ForbiddenGoldSplitError, match="non-empty sequence"):
        validate_allowed_gold_splits([])
    with pytest.raises(ForbiddenGoldSplitError, match="non-empty sequence"):
        validate_allowed_gold_splits("TRAIN")  # type: ignore[arg-type]
    with pytest.raises(ForbiddenGoldSplitError, match="outside ALLOWED_GOLD_SPLITS"):
        validate_allowed_gold_splits(["QUARANTINED_INTERNAL_TEST"])
    with pytest.raises(ForbiddenGoldSplitError, match="outside ALLOWED_GOLD_SPLITS"):
        validate_allowed_gold_splits(["TRAIN_FIT", "TEST"])

    assert validate_allowed_gold_splits(["train_fit", "VALIDATION"]) == (
        "TRAIN_FIT",
        "VALIDATION",
    )


def test_ac01_upstream_gate_rejects_marker_only_or_partial_release(tmp_path: Path) -> None:
    """AC-01: Marker alone is insufficient; Silver release must pass full manifest + lifecycle gate."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    rel_id = "SREL_PARTIAL_01"
    _build_synthetic_full_silver_release(silver_res, rel_id, omit_wave3_commit=True)

    # Forge _SUCCESS_FULL_RELEASE marker while status is still PARTIAL
    r_paths = silver_res.get_release_paths(rel_id)
    r_paths.full_marker_file.touch()

    with pytest.raises(UpstreamSilverReleaseError, match="expected 'FULL_COMMITTED'"):
        verify_upstream_silver_release(rel_id, silver_res)

    # Also test reading child table with invalid split allowlist on a valid release
    valid_rel = "SREL_VALID_01"
    _build_synthetic_full_silver_release(silver_res, valid_rel, omit_wave3_commit=False)

    with pytest.raises(ForbiddenGoldSplitError):
        read_silver_for_gold("applprev_1", valid_rel, [], silver_res)
    with pytest.raises(ForbiddenGoldSplitError):
        read_silver_for_gold(
            "applprev_1", valid_rel, ["QUARANTINED_INTERNAL_TEST"], silver_res
        )


# =====================================================================
# AC-02 & AC-03: Physical Split Materialization, 2-Way Set Equality & Target Isolation
# =====================================================================


def test_ac02_ac03_scaffold_and_labels_bi_directional_equality_and_adversarial_probes(
    tmp_path: Path,
) -> None:
    """AC-02 & AC-03: Scaffolds and labels match split map 2-way; missing, extra, or duplicate IDs are rejected."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    rel_id = "SREL_AC02_01"
    _build_synthetic_full_silver_release(silver_res, rel_id)

    layout = gold_res.create_sibling_staging_layout("GREL_AC02_01")
    counts = materialize_gold_scaffolds_and_labels(rel_id, silver_res, layout)

    assert counts == {
        "TRAIN_FIT": 5,
        "TRAIN_STOP": 1,
        "VALIDATION": 1,
        "GOLD_LABELS": 7,
    }

    # Verify AC-03: No scaffold contains target
    for sub in ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"):
        assert_no_forbidden_label_columns_in_parquet(layout.get_scaffold_file(sub))

    split_map_path = silver_res.get_pinned_case_split_map_path(
        rel_id, "SBATCH_G_W1", is_staging=False
    )

    # Probe 1 (Missing ID / dropped row in TRAIN_FIT scaffold): remove case_id 105
    tf_path = layout.get_scaffold_file("TRAIN_FIT")
    orig_tf = pq.read_table(tf_path)
    dropped_tf = orig_tf.slice(0, 4)
    pq.write_table(dropped_tf, tf_path)
    with pytest.raises(ScaffoldCardinalityMismatchError, match="missing_count=1"):
        verify_scaffolds_and_labels_against_split_map(layout, split_map_path)

    # Probe 2 (Extra ID in TRAIN_FIT scaffold): inject case_id 999
    extra_tf = pa.concat_tables(
        [
            orig_tf,
            pa.Table.from_pydict(
                {
                    "case_id": [999],
                    "date_decision": ["2019-06-15"],
                    "WEEK_NUM": [10],
                    "MONTH": [201906],
                    "internal_split": ["TRAIN"],
                    "internal_subsplit": ["TRAIN_FIT"],
                },
                schema=orig_tf.schema,
            ),
        ]
    )
    pq.write_table(extra_tf, tf_path)
    with pytest.raises(ScaffoldCardinalityMismatchError, match="extra_count=1"):
        verify_scaffolds_and_labels_against_split_map(layout, split_map_path)

    # Probe 3 (Duplicate case_id in TRAIN_FIT scaffold): repeat first row
    dup_tf = pa.concat_tables([orig_tf, orig_tf.slice(0, 1)])
    pq.write_table(dup_tf, tf_path)
    with pytest.raises(ScaffoldCardinalityMismatchError, match="duplicate case_id"):
        verify_scaffolds_and_labels_against_split_map(layout, split_map_path)

    # Restore valid TRAIN_FIT scaffold
    pq.write_table(orig_tf, tf_path)
    verify_scaffolds_and_labels_against_split_map(layout, split_map_path)

    # Probe 4 (AC-03): Inject forbidden 'target' column into a scaffold file
    bad_tf = orig_tf.append_column("target", pa.array([0, 1, 0, 1, 0], type=pa.int64()))
    pq.write_table(bad_tf, tf_path)
    with pytest.raises(ForbiddenGoldLabelColumnError, match="Forbidden label column"):
        verify_scaffolds_and_labels_against_split_map(layout, split_map_path)


# =====================================================================
# AC-04 & AC-05: Structural PIT Filter & 4-State MNAR Aggregation
# =====================================================================


def test_ac04_pit_filter_rejects_empty_date_cols_and_filters_post_and_missing_dates(
    tmp_path: Path,
) -> None:
    """AC-04: Rejects empty pit_date_columns; excludes both > T0 and NULL/unparseable dates."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    rel_id = "SREL_AC04_01"
    _build_synthetic_full_silver_release(silver_res, rel_id)
    layout = gold_res.create_sibling_staging_layout("GREL_AC04_01")
    materialize_gold_scaffolds_and_labels(rel_id, silver_res, layout)

    con = duckdb.connect()
    try:
        child_rel = read_silver_for_gold(
            "applprev_1", rel_id, ["TRAIN_FIT"], silver_res, con=con
        )
        tf_scaf = layout.get_scaffold_file("TRAIN_FIT")

        # Empty pit_date_columns must be rejected
        with pytest.raises(ValueError, match="non-empty sequence"):
            apply_structural_pit_filter(child_rel, tf_scaf, [], con)

        # Strict mode FAIL_ON_POST_DECISION must raise PostDecisionLeakageError
        with pytest.raises(PostDecisionLeakageError, match="post-decision row"):
            apply_structural_pit_filter(
                child_rel,
                tf_scaf,
                ["creationdate_885D"],
                con,
                pit_mode=PITMode.FAIL_ON_POST_DECISION,
            )

        # Default filter mode excludes both post-decision and NULL/unparseable date rows
        filtered_rel, audit = apply_structural_pit_filter(
            child_rel,
            tf_scaf,
            ["creationdate_885D"],
            con,
            feature_group_name="applprev_1_grp",
            source_table_name="applprev_1",
            subsplit="TRAIN_FIT",
            pit_mode=PITMode.FILTER_INVALID_AND_POST_DECISION,
        )
        # In TRAIN_FIT (cases 101..105):
        # Total rows = 12 (2 for 102, 3 for 103, 2 for 104, 5 for 105)
        # Post-decision (> 2019-06-15) = 2 (1 in case 102, 1 in case 105)
        # NULL or unparseable ('BAD_DATE') = 2 (1 NULL in case 102, 1 'BAD_DATE' in case 105)
        # Retained valid past rows = 8 (3 in case 103, 2 in case 104, 3 in case 105)
        assert audit.total_input_rows == 12
        assert audit.filtered_post_decision_rows == 2
        assert audit.filtered_null_or_unparseable_date_rows == 2
        assert audit.retained_valid_pit_rows == 8
        assert filtered_rel.count("*").fetchone()[0] == 8
    finally:
        con.close()


def test_ac05_four_state_mnar_aggregation_exact_mathematics(tmp_path: Path) -> None:
    """AC-05: Verifies NO_RECORD, NO_RECORD_AFTER_PIT, ALL_NULL, ALL_ZERO, and MIXED_FINITE."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    rel_id = "SREL_AC05_01"
    _build_synthetic_full_silver_release(silver_res, rel_id)
    layout = gold_res.create_sibling_staging_layout("GREL_AC05_01")
    materialize_gold_scaffolds_and_labels(rel_id, silver_res, layout)

    spec = GoldFeatureGroupSpec(
        feature_group_name="applprev_agg",
        source_table_name="applprev_1",
        numeric_columns=("annuity_853A",),
        pit_date_columns=("creationdate_885D",),
        requires_pit_filter=True,
    )

    con = duckdb.connect()
    try:
        child_rel = read_silver_for_gold(
            "applprev_1", rel_id, ["TRAIN_FIT"], silver_res, con=con
        )
        tf_scaf = layout.get_scaffold_file("TRAIN_FIT")
        filtered_rel, _ = apply_structural_pit_filter(
            child_rel, tf_scaf, spec.pit_date_columns, con
        )
        out_file = layout.get_feature_file("applprev_agg", "TRAIN_FIT")
        cov = aggregate_child_to_gold_scaffold(
            spec, filtered_rel, tf_scaf, out_file, con, subsplit="TRAIN_FIT"
        )
        assert len(cov) == 1
        rec = cov[0]
        assert rec.total_scaffold_cases == 5
        assert rec.no_record_cases == 2  # cases 101 and 102
        assert rec.all_null_cases == 1   # case 103
        assert rec.all_zero_cases == 1   # case 104
        assert rec.nonzero_or_mixed_finite_cases == 1  # case 105

        out_sql = str(out_file.resolve()).replace("\\", "/")
        rows = con.execute(
            f"""
            SELECT
                case_id,
                has_applprev_1_records,
                applprev_1_record_count,
                applprev_1_annuity_853A_nonnull_count,
                applprev_1_annuity_853A_sum,
                applprev_1_annuity_853A_avg,
                applprev_1_annuity_853A_min,
                applprev_1_annuity_853A_max
            FROM read_parquet('{out_sql}')
            ORDER BY case_id
            """
        ).fetchall()

        by_cid = {int(r[0]): r[1:] for r in rows}
        # Case 101: NO_RECORD (originally absent)
        assert by_cid[101] == (False, 0, 0, None, None, None, None)
        # Case 102: NO_RECORD (all rows filtered out by PIT because > T0 or NULL date)
        assert by_cid[102] == (False, 0, 0, None, None, None, None)
        # Case 103: ALL_NULL ([None, NaN, +Inf] -> 3 records, 0 nonnull, stats are NULL)
        assert by_cid[103] == (True, 3, 0, None, None, None, None)
        # Case 104: ALL_ZERO ([0.0, 0.0] -> 2 records, 2 nonnull, sum=avg=min=max=0.0)
        assert by_cid[104] == (True, 2, 2, 0.0, 0.0, 0.0, 0.0)
        # Case 105: MIXED_FINITE ([0.0, 10.0, None] -> 3 records, 2 nonnull, sum=10.0, avg=5.0, min=0.0, max=10.0)
        assert by_cid[105] == (True, 3, 2, 10.0, 5.0, 0.0, 10.0)
    finally:
        con.close()


# =====================================================================
# AC-06 & AC-07: Sibling Staging Atomic Publish, Mid-Publish Failure & Immutability
# =====================================================================


def test_ac06_sibling_staging_and_mid_publish_failure_blocks_reader(
    tmp_path: Path,
) -> None:
    """AC-06: Staging is sibling of releases/; mid-publish failure leaves no valid release for readers."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    rel_id = "SREL_AC06_01"
    _build_synthetic_full_silver_release(silver_res, rel_id)

    # Check sibling staging path structure
    sample_staging = gold_res.create_sibling_staging_layout("GREL_CHECK_SIBLING")
    assert sample_staging.root_dir.is_relative_to(gold_res.staging_root)
    assert not sample_staging.root_dir.is_relative_to(gold_res.releases_root)
    gold_res.cleanup_directory_safe(sample_staging.root_dir)

    spec = GoldFeatureGroupSpec(
        feature_group_name="applprev_agg",
        source_table_name="applprev_1",
        numeric_columns=("annuity_853A",),
        pit_date_columns=("creationdate_885D",),
        requires_pit_filter=True,
    )

    # Simulate mid-publish failure after rename but before _SUCCESS_GOLD_FOUNDATION marker
    def _boom(layout: Any) -> None:
        raise RuntimeError("Simulated crash before marker creation")

    with pytest.raises(RuntimeError, match="Simulated crash before marker creation"):
        publish_gold_foundation_release(
            gold_release_id="GREL_FAILED_01",
            silver_release_id=rel_id,
            gold_resolver=gold_res,
            silver_resolver=silver_res,
            feature_group_specs=[spec],
            fail_after_rename_before_marker_hook=_boom,
        )

    # Reader must refuse to read the incomplete release
    with pytest.raises(GoldReleaseNotCommittedError, match="Missing _SUCCESS_GOLD_FOUNDATION"):
        read_gold_feature_table("GREL_FAILED_01", "applprev_agg", "TRAIN_FIT", gold_res)
    with pytest.raises(GoldReleaseNotCommittedError, match="Missing _SUCCESS_GOLD_FOUNDATION"):
        read_gold_labels("GREL_FAILED_01", ["TRAIN_FIT"], gold_res)


def test_ac07_verify_immutability_snapshots_detects_mutations() -> None:
    """AC-07: Snapshot verifier detects mutations in Silver code, external assets, or unauthorized repo files."""
    pre = {
        "silver_source_sha256": {"src/credit_risk/silver/reader.py": "abc"},
        "external_protected_assets": {
            "05_artifacts/models/champion_a/manifest.json": {
                "exists": True,
                "size": 100,
                "sha256": "def",
            }
        },
        "git_status_porcelain": [" M existing_user_file.md"],
        "dirty_files": {"existing_user_file.md": "hash_pre"},
    }
    post_valid = {
        "silver_source_sha256": {"src/credit_risk/silver/reader.py": "abc"},
        "external_protected_assets": {
            "05_artifacts/models/champion_a/manifest.json": {
                "exists": True,
                "size": 100,
                "sha256": "def",
            }
        },
        "git_status_porcelain": [
            " M existing_user_file.md",
            "?? src/credit_risk/gold/contracts.py",
        ],
        "dirty_files": {"existing_user_file.md": "hash_pre"},
    }
    verify_immutability_snapshots(pre, post_valid)

    # Mutate external protected asset
    post_bad_ext = json.loads(json.dumps(post_valid))
    post_bad_ext["external_protected_assets"][
        "05_artifacts/models/champion_a/manifest.json"
    ]["sha256"] = "tampered"
    with pytest.raises(GoldManifestIntegrityError, match="External protected assets"):
        verify_immutability_snapshots(pre, post_bad_ext)

    # Unauthorized repo file touched
    post_bad_repo = json.loads(json.dumps(post_valid))
    post_bad_repo["git_status_porcelain"].append(" M src/credit_risk/v2.py")
    with pytest.raises(
        GoldManifestIntegrityError, match="Unauthorized repository change"
    ):
        verify_immutability_snapshots(pre, post_bad_repo)


def test_ac04_historical_table_requires_pit_and_rejects_missing_pit_config(
    tmp_path: Path,
) -> None:
    """AC-04: Historical event tables cannot skip PIT filtering by default or configuration."""
    # 1. Spec construction rejection for known historical table with event date columns
    with pytest.raises(ValueError, match="cannot skip structural PIT filter"):
        GoldFeatureGroupSpec(
            feature_group_name="applprev_nopit",
            source_table_name="applprev_1",
            numeric_columns=("annuity_853A",),
            pit_date_columns=(),
            requires_pit_filter=False,
        )

    # 2. Pipeline-level rejection if caller attempts to publish historical table without PIT
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    rel_id = "SREL_AC04_REJECT"
    _build_synthetic_full_silver_release(silver_res, rel_id)

    # A custom/mock spec attempting to bypass PIT on applprev_1
    object_spec = object.__new__(GoldFeatureGroupSpec)
    object.__setattr__(object_spec, "feature_group_name", "applprev_bypass")
    object.__setattr__(object_spec, "source_table_name", "applprev_1")
    object.__setattr__(object_spec, "numeric_columns", ("annuity_853A",))
    object.__setattr__(object_spec, "pit_date_columns", ())
    object.__setattr__(object_spec, "requires_pit_filter", False)
    object.__setattr__(object_spec, "pit_mode", PITMode.FILTER_INVALID_AND_POST_DECISION)

    with pytest.raises(ValueError, match="cannot skip structural PIT filter"):
        publish_gold_foundation_release(
            gold_release_id="GREL_AC04_REJECT",
            silver_release_id=rel_id,
            gold_resolver=gold_res,
            silver_resolver=silver_res,
            feature_group_specs=[object_spec],
        )


def test_ac02_ac06_reader_rejects_rogue_feature_file_and_checks_manifest_and_scaffold(
    tmp_path: Path,
) -> None:
    """AC-02 & AC-06: Reader checks manifest relative path, sha256, and scaffold bi-directionally; rejects rogue files."""
    silver_res = SilverStorageResolver(base_dir=tmp_path)
    gold_res = GoldStorageResolver(data_root=tmp_path)
    silver_rel_id = "SREL_AC02_ROGUE"
    gold_rel_id = "GREL_AC02_ROGUE"
    _build_synthetic_full_silver_release(silver_res, silver_rel_id)

    spec = GoldFeatureGroupSpec(
        feature_group_name="applprev_clean",
        source_table_name="applprev_1",
        numeric_columns=("annuity_853A",),
        pit_date_columns=("creationdate_885D",),
        requires_pit_filter=True,
    )
    publish_gold_foundation_release(
        gold_release_id=gold_rel_id,
        silver_release_id=silver_rel_id,
        gold_resolver=gold_res,
        silver_resolver=silver_res,
        feature_group_specs=[spec],
    )

    # Reading a non-registered feature group raises GoldManifestIntegrityError
    with pytest.raises(GoldManifestIntegrityError, match="not registered in gold_release_manifest.json"):
        read_gold_feature_table(gold_rel_id, "rogue_group", "TRAIN_FIT", gold_res)

    # Creating a rogue feature file on disk inside a valid or new group is detected by verify_gold_foundation_release
    layout = gold_res.get_layout(gold_res.get_release_dir(gold_rel_id))
    rogue_dir = layout.feature_tables_dir / "rogue_group"
    rogue_dir.mkdir(parents=True, exist_ok=True)
    rogue_file = rogue_dir / "train_fit.parquet"
    t_rogue = pa.Table.from_pydict({"case_id": [101], "val": [1.0]})
    pq.write_table(t_rogue, rogue_file)

    with pytest.raises(GoldManifestIntegrityError, match="Rogue feature file detected on disk"):
        verify_gold_foundation_release(gold_rel_id, gold_res)

    rogue_file.unlink()
    rogue_dir.rmdir()


def test_ac07_nested_subdir_and_mutated_dirty_file_detection() -> None:
    """AC-07: Snapshot verifier detects mutations in nested feature_tables subdirectories and already-dirty files."""
    pre = {
        "silver_source_sha256": {"src/credit_risk/silver/reader.py": "abc"},
        "external_protected_assets": {
            "03_gold/feature_tables/nested_sub/table.parquet": {
                "exists": True,
                "size": 2048,
                "sha256": "nested_sha_pre",
            }
        },
        "git_status_porcelain": [" M historical_script.py"],
        "dirty_files": {"historical_script.py": "dirty_file_sha_pre"},
    }

    # Case A: nested parquet file in feature_tables mutated
    post_bad_nested = json.loads(json.dumps(pre))
    post_bad_nested["external_protected_assets"][
        "03_gold/feature_tables/nested_sub/table.parquet"
    ]["sha256"] = "nested_sha_tampered"
    with pytest.raises(GoldManifestIntegrityError, match="External protected assets"):
        verify_immutability_snapshots(pre, post_bad_nested)

    # Case B: already-dirty repo file outside allowed Gold scope mutated
    post_bad_dirty = json.loads(json.dumps(pre))
    post_bad_dirty["dirty_files"]["historical_script.py"] = "dirty_file_sha_mutated"
    with pytest.raises(GoldManifestIntegrityError, match="Pre-existing dirty repository file was mutated"):
        verify_immutability_snapshots(pre, post_bad_dirty)

    # Case C: pre-existing dirty governance doc mutated (Codex Round 2 probe)
    post_bad_gov = json.loads(json.dumps(pre))
    post_bad_gov["dirty_files"]["docs/multi_agent_governance.md"] = "0" * 64
    pre_with_gov = json.loads(json.dumps(pre))
    pre_with_gov["dirty_files"]["docs/multi_agent_governance.md"] = "1" * 64
    with pytest.raises(GoldManifestIntegrityError, match="Pre-existing dirty repository file was mutated: 'docs/multi_agent_governance.md'"):
        verify_immutability_snapshots(pre_with_gov, post_bad_gov)

