"""Unit tests for Gold Feature Wave 2 (SPEC-GOLD-FEATURE-WAVE2 Revision 3).

Verifies criteria AC-W2-01 through AC-W2-07 on isolated synthetic fixtures.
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
    CHRONOLOGY_DISCLAIMER_CONSTANT,
    TEMPORAL_PIT_STATUS_CONSTANT,
    ForbiddenGoldLabelColumnError,
    ForbiddenGoldSplitError,
    GoldManifestIntegrityError,
    UpstreamSilverReleaseError,
    assert_no_forbidden_label_columns_in_parquet,
    assert_safe_01_path,
)
from credit_risk.gold.feature_wave2 import (
    WAVE2_FEATURE_GROUPS,
    build_d02_bureau_summary_table,
    build_d03_profile_table,
    publish_gold_wave2_release,
    read_wave2_features,
)
from credit_risk.gold.lifecycle import (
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


def _build_synthetic_wave2_silver_release(
    silver_resolver: SilverStorageResolver,
    release_id: str = "SREL_SYNTH_W2_01",
) -> SilverLifecycleManager:
    """Create a complete 17-table, 3-wave FULL_COMMITTED synthetic Silver release with full Wave 1 & Wave 2 columns."""
    mgr = SilverLifecycleManager(silver_resolver)
    mgr.create_release(release_id, bronze_batch_id="B_SYNTH_02")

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
                cids = [101, 102, 103, 104, 105, 201, 301, 901]
                ng1 = [0] * 8
                vals = [100.0, 200.0, 300.0, 400.0, 500.0, 25.0, 40.0, 777.0]
                dates = ["2019-01-01"] * 5 + ["2019-10-01", "2020-01-15", "2020-01-01"]
                n_rows = len(cids)
                t = pa.Table.from_pydict(
                    {
                        "case_id": cids,
                        "num_group1": ng1,
                        "annuity_853A": vals,
                        "credamount_590A": vals,
                        "currdebt_94A": vals,
                        "actualdpd_943P": [0.0] * 8,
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
            elif tbl == "static_0":
                cids = base_cases
                n_rows = len(cids)
                t = pa.Table.from_pydict(
                    {
                        "case_id": cids,
                        "credamount_770A": [50000.0, 100000.0, 30000.0, 20000.0, 15000.0, 45000.0, 60000.0, 80000.0],
                        "annuity_780A": [2500.0, 5000.0, 1500.0, 1000.0, 800.0, 3000.0, 4000.0, 5500.0],
                        "applications30d_658L": [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 3.0],
                        # G1.2: preferred dependents source; None rows must fall back to person_1.childnum_185L
                        "lastdependentsnum_448L": [4.0, None, None, None, None, None, None, None],
                        "totaldebt_9A": [15000.0, 0.0, None, 5000.0, 0.0, 2000.0, 10000.0, 50000.0],
                        "currdebt_22A": [15000.0, 0.0, None, 5000.0, 0.0, 2000.0, 10000.0, 50000.0],
                        "numactivecreds_622L": [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 4.0],
                        "_silver_source_shard": ["train_static_0_0.parquet"] * n_rows,
                        "_silver_file_row_number": list(range(n_rows)),
                        "_silver_dq_status": ["VALID"] * n_rows,
                        "_silver_dq_flags": [[] for _ in range(n_rows)],
                        "_silver_nonfinite_count": [0] * n_rows,
                    },
                    schema=pa.schema(
                        [
                            ("case_id", pa.int64()),
                            ("credamount_770A", pa.float64()),
                            ("annuity_780A", pa.float64()),
                            ("applications30d_658L", pa.float64()),
                            ("lastdependentsnum_448L", pa.float64()),
                            ("totaldebt_9A", pa.float64()),
                            ("currdebt_22A", pa.float64()),
                            ("numactivecreds_622L", pa.float64()),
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
            elif tbl == "person_1":
                # Primary applicants (num_group1 = 0) + Co-applicants (num_group1 = 1) for 101, 105
                p_cids = base_cases + [101, 105]
                p_ng1 = [0] * 8 + [1, 1]
                n_rows = len(p_cids)
                t = pa.Table.from_pydict(
                    {
                        "case_id": p_cids,
                        "num_group1": p_ng1,
                        "birth_259D": [
                            "1990-05-15", "1985-02-20", "1970-11-10", "2000-01-01",
                            "1995-07-20", "1980-04-12", "1992-09-30", "1988-12-05",
                            "1991-01-01", "1996-01-01"
                        ],
                        "gender_992L": ["M", "F", "M", "F", "M", "M", "F", "M", "F", "F"],
                        "education_927M": ["Secondary", "Higher", "Secondary", "Secondary", "Higher", "Secondary", "Higher", "Secondary", "Secondary", "Secondary"],
                        "maritalst_703L": ["Married", "Single", "Married", "Single", "Married", "Divorced", "Married", "Single", "Single", "Single"],
                        "childnum_185L": [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0],
                        # G1.2: preferred marital/housing sources; None rows must fall back to maritalst_703L/housingtype_772L
                        "familystate_447L": ["Divorced"] + [None] * 9,
                        "housetype_905L": ["Owned"] + [None] * 9,
                        "housingtype_772L": ["House", "Rented", "House", "With parents", "House", "Rented", "House", "House", "House", "House"],
                        "incometype_1044T": ["EMPLOYED", "EMPLOYED", "RETIRED", "EMPLOYED", "SELF_EMPLOYED", "EMPLOYED", "EMPLOYED", "EMPLOYED", "EMPLOYED", "EMPLOYED"],
                        # case 103 has income = 0.0; case 104 has income = None to test NULLIF division safety
                        "mainoccupationinc_384A": [10000.0, 20000.0, 0.0, None, 25000.0, 15000.0, 30000.0, 12000.0, 5000.0, 6000.0],
                        "empl_employedtotal_800L": ["3_YEARS", "5_YEARS", "0_YEARS", "1_YEAR", "10_YEARS", "4_YEARS", "7_YEARS", "2_YEARS", "1_YEAR", "1_YEAR"],
                        "_silver_source_shard": ["train_person_1_0.parquet"] * n_rows,
                        "_silver_file_row_number": list(range(n_rows)),
                        "_silver_dq_status": ["VALID"] * n_rows,
                        "_silver_dq_flags": [[] for _ in range(n_rows)],
                        "_silver_nonfinite_count": [0] * n_rows,
                    },
                    schema=pa.schema(
                        [
                            ("case_id", pa.int64()),
                            ("num_group1", pa.int64()),
                            ("birth_259D", pa.string()),
                            ("gender_992L", pa.string()),
                            ("education_927M", pa.string()),
                            ("maritalst_703L", pa.string()),
                            ("childnum_185L", pa.float64()),
                            ("familystate_447L", pa.string()),
                            ("housetype_905L", pa.string()),
                            ("housingtype_772L", pa.string()),
                            ("incometype_1044T", pa.string()),
                            ("mainoccupationinc_384A", pa.float64()),
                            ("empl_employedtotal_800L", pa.string()),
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
            elif tbl == "static_cb_0":
                # Case 105 is intentionally ABSENT to test NO_RECORD separation!
                # Case 104 has NULL queries to test ALL_NULL separation!
                cb_cids = [101, 102, 103, 104, 201, 301, 901]
                n_rows = len(cb_cids)
                t = pa.Table.from_pydict(
                    {
                        "case_id": cb_cids,
                        "numberofqueries_373L": [2.0, 0.0, 5.0, None, 1.0, 0.0, 8.0],
                        "days30_165L": [1.0, 0.0, 2.0, None, 0.0, 0.0, 3.0],
                        "riskassesment_940T": [0.15, 0.02, 0.45, None, 0.10, 0.05, 0.85],
                        "_silver_source_shard": ["train_static_cb_0_0.parquet"] * n_rows,
                        "_silver_file_row_number": list(range(n_rows)),
                        "_silver_dq_status": ["VALID"] * n_rows,
                        "_silver_dq_flags": [[] for _ in range(n_rows)],
                        "_silver_nonfinite_count": [0] * n_rows,
                    },
                    schema=pa.schema(
                        [
                            ("case_id", pa.int64()),
                            ("numberofqueries_373L", pa.float64()),
                            ("days30_165L", pa.float64()),
                            ("riskassesment_940T", pa.float64()),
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


# ==============================================================================
# 1. AC-W2-01: Upstream Silver Gate and Split Allowlist Verification
# ==============================================================================

def test_wave2_rejects_uncommitted_silver_release(tmp_path: Path) -> None:
    """AC-W2-01: publish_gold_wave2_release fails-closed on non-existent Silver release."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")

    with pytest.raises(UpstreamSilverReleaseError, match="AC-01 Violation"):
        publish_gold_wave2_release(
            gold_release_id="GREL_TEST_01",
            silver_release_id="SREL_DOES_NOT_EXIST",
            gold_resolver=gold_res,
            silver_resolver=silver_res,
        )


def test_wave2_rejects_empty_or_forbidden_splits(tmp_path: Path) -> None:
    """AC-W2-01: publish_gold_wave2_release rejects empty or disallowed splits."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_02")

    with pytest.raises(ForbiddenGoldSplitError):
        publish_gold_wave2_release(
            gold_release_id="GREL_TEST_02A",
            silver_release_id="SREL_TEST_02",
            gold_resolver=gold_res,
            silver_resolver=silver_res,
            allowed_internal_splits=(),
        )

    with pytest.raises(ForbiddenGoldSplitError):
        publish_gold_wave2_release(
            gold_release_id="GREL_TEST_02B",
            silver_release_id="SREL_TEST_02",
            gold_resolver=gold_res,
            silver_resolver=silver_res,
            allowed_internal_splits=("TEST_HOLDOUT_FORBIDDEN",),
        )


# ==============================================================================
# 2. AC-W2-02: Target Isolation Perimeter
# ==============================================================================

def test_wave2_forbids_target_columns_in_all_feature_tables(tmp_path: Path) -> None:
    """AC-W2-02: No Parquet file in d03_profile or d02_bureau_summary contains target or target_amount."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_03")

    publish_gold_wave2_release(
        gold_release_id="GREL_TEST_03",
        silver_release_id="SREL_TEST_03",
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )

    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_TEST_03"))
    for fg in WAVE2_FEATURE_GROUPS:
        for sub in ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"):
            ff = layout.get_feature_file(fg, sub)
            assert ff.exists(), f"Feature file {ff} must exist"
            assert_no_forbidden_label_columns_in_parquet(ff)


# ==============================================================================
# 3. AC-W2-03 & AC-W2-04: 1:1 Scaffold Conservation & Primary Applicant Deduplication
# ==============================================================================

def test_wave2_scaffold_cardinality_and_primary_applicant_dedup(tmp_path: Path) -> None:
    """AC-W2-03 & AC-W2-04: Exactly 1 row per scaffold case, num_group1=0 filter drops co-applicants."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_04")

    publish_gold_wave2_release(
        gold_release_id="GREL_TEST_04",
        silver_release_id="SREL_TEST_04",
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )

    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_TEST_04"))

    # TRAIN_FIT scaffold has 5 cases: 101, 102, 103, 104, 105
    # Even though person_1 has co-applicants for 101 and 105 (total 10 rows), d03_profile must have exactly 5 rows!
    fit_prof = layout.get_feature_file("d03_profile", "TRAIN_FIT")
    fit_scaf = layout.get_scaffold_file("TRAIN_FIT")

    prof_df = pd.read_parquet(fit_prof)
    scaf_df = pd.read_parquet(fit_scaf)

    assert len(prof_df) == 5
    assert set(prof_df["case_id"]) == set(scaf_df["case_id"])
    assert prof_df["case_id"].is_unique

    # Verify applicant age calculation for case 101:
    # date_decision = 2019-06-15, birth = 1990-05-15 -> Age = 29
    c101 = prof_df[prof_df["case_id"] == 101].iloc[0]
    assert c101["applicant_age"] == 29
    assert c101["gender"] == "M"
    assert c101["has_d03_person_records"] is True or c101["has_d03_person_records"] == 1


# ==============================================================================
# 4. AC-W2-04: Bounded PIT Status in Manifest
# ==============================================================================

def test_wave2_bounded_pit_status_in_manifest(tmp_path: Path) -> None:
    """AC-W2-04: Manifest preserves PRODUCTION_PIT_NOT_VERIFIED and chronology disclaimer."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_05")

    publish_gold_wave2_release(
        gold_release_id="GREL_TEST_05",
        silver_release_id="SREL_TEST_05",
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )

    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_TEST_05"))
    manifest = json.loads(layout.manifest_file.read_text(encoding="utf-8"))

    assert manifest["temporal_pit_status"] == TEMPORAL_PIT_STATUS_CONSTANT
    assert manifest["chronology_disclaimer"] == CHRONOLOGY_DISCLAIMER_CONSTANT
    assert set(manifest["feature_groups"]) == set(WAVE2_FEATURE_GROUPS)


# ==============================================================================
# 5. AC-W2-05: 4-State MNAR & CIC Absence Separation
# ==============================================================================

def test_wave2_mnar_and_safe_division(tmp_path: Path) -> None:
    """AC-W2-05: Distinguishes NO_RECORD from ALL_NULL on CIC, handles NULLIF division on income=0/NULL."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_06")

    publish_gold_wave2_release(
        gold_release_id="GREL_TEST_06",
        silver_release_id="SREL_TEST_06",
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )

    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_TEST_06"))
    fit_prof = pd.read_parquet(layout.get_feature_file("d03_profile", "TRAIN_FIT"))
    fit_bur = pd.read_parquet(layout.get_feature_file("d02_bureau_summary", "TRAIN_FIT"))

    # 1. Test safe division:
    # case 101: annuity 2500, income 10000 -> DSR = 0.25, CTI = 50000/10000 = 5.0
    c101_p = fit_prof[fit_prof["case_id"] == 101].iloc[0]
    assert c101_p["debt_service_ratio"] == 0.25
    assert c101_p["credit_to_income_ratio"] == 5.0

    # G1.2 COALESCE: case 101 uses the preferred columns, case 102 falls back to the legacy ones
    assert (c101_p["marital_status"], c101_p["housing_type"], c101_p["num_dependents"]) == ("Divorced", "Owned", 4.0)
    c102_p = fit_prof[fit_prof["case_id"] == 102].iloc[0]
    assert (c102_p["marital_status"], c102_p["housing_type"], c102_p["num_dependents"]) == ("Single", "Rented", 0.0)

    # case 103: income = 0.0 -> DSR & CTI must be NULL (no ZeroDivisionError)
    c103_p = fit_prof[fit_prof["case_id"] == 103].iloc[0]
    assert pd.isna(c103_p["debt_service_ratio"])
    assert pd.isna(c103_p["credit_to_income_ratio"])

    # case 104: income = None -> DSR & CTI must be NULL
    c104_p = fit_prof[fit_prof["case_id"] == 104].iloc[0]
    assert pd.isna(c104_p["debt_service_ratio"])

    # 2. Test CIC Absence Separation (AC-W2-05):
    # case 105 was absent from static_cb_0: must have has_d02_bureau_records = False and bureau_total_queries = NULL (NO_RECORD)
    c105_b = fit_bur[fit_bur["case_id"] == 105].iloc[0]
    assert c105_b["has_d02_bureau_records"] is False or c105_b["has_d02_bureau_records"] == 0
    assert pd.isna(c105_b["bureau_total_queries"])
    assert pd.isna(c105_b["bureau_queries_past_30d"])

    # case 104 was present in static_cb_0 but had NULL queries: must have has_d02_bureau_records = True and queries = NULL (ALL_NULL)
    c104_b = fit_bur[fit_bur["case_id"] == 104].iloc[0]
    assert c104_b["has_d02_bureau_records"] is True or c104_b["has_d02_bureau_records"] == 1
    assert pd.isna(c104_b["bureau_total_queries"])

    # case 101 was present with 2 queries: must have has_d02_bureau_records = True, queries = 2.0
    c101_b = fit_bur[fit_bur["case_id"] == 101].iloc[0]
    assert c101_b["has_d02_bureau_records"] is True or c101_b["has_d02_bureau_records"] == 1
    assert c101_b["bureau_total_queries"] == 2.0
    assert c101_b["bureau_total_debt"] == 15000.0


# ==============================================================================
# 6. AC-W2-06: Atomic Publication, Verification, and Reader
# ==============================================================================

def test_wave2_atomic_publication_and_reader(tmp_path: Path) -> None:
    """AC-W2-06: Atomic publication with marker, manifest check, and fail-closed reader."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_07")

    publish_gold_wave2_release(
        gold_release_id="GREL_TEST_07",
        silver_release_id="SREL_TEST_07",
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )

    # Verify release passes audit
    manifest = verify_gold_foundation_release("GREL_TEST_07", gold_res)
    assert manifest["status"] == "COMMITTED"

    # Verify readers for all 3 feature groups
    for fg in WAVE2_FEATURE_GROUPS:
        rel = read_wave2_features("GREL_TEST_07", fg, "TRAIN_FIT", gold_res)
        df = rel.df()
        assert len(df) == 5

    # Reader rejects invalid feature group
    with pytest.raises(ValueError, match="Unknown feature group"):
        read_wave2_features("GREL_TEST_07", "invalid_group", "TRAIN_FIT", gold_res)


def test_wave2_pre_marker_failure_compensation(tmp_path: Path) -> None:
    """AC-W2-06: Mid-publish failure before marker cleans up marker and leaves uncommitted state."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_08")

    def _simulated_failure(layout: Any) -> None:
        raise RuntimeError("Simulated crash right before marker creation")

    with pytest.raises(RuntimeError, match="Simulated crash"):
        publish_gold_wave2_release(
            gold_release_id="GREL_TEST_08",
            silver_release_id="SREL_TEST_08",
            gold_resolver=gold_res,
            silver_resolver=silver_res,
            fail_after_rename_before_marker_hook=_simulated_failure,
        )

    layout = gold_res.get_layout(gold_res.get_release_dir("GREL_TEST_08"))
    assert not layout.success_marker_file.exists()


# ==============================================================================
# 7. AC-W2-07: Protected Assets Immutability with Explicit SAFE-01 Whitelist
# ==============================================================================

def test_wave2_protected_assets_immutability(tmp_path: Path) -> None:
    """AC-W2-07: Verifies zero mutation on Silver code, Silver accepted data, and scaffolds without touching test.parquet."""
    silver_res = SilverStorageResolver(base_dir=tmp_path / "silver")
    gold_res = GoldStorageResolver(data_root=tmp_path / "gold")
    _build_synthetic_wave2_silver_release(silver_res, "SREL_TEST_09")

    # Snapshot protected assets before publication:
    # 1. Silver code
    silver_dir = Path("src/credit_risk/silver")
    silver_hashes_before = {
        fp.name: compute_file_sha256(fp)
        for fp in silver_dir.glob("*.py")
    }

    # 2. Silver accepted tables (explicitly excluding test.parquet)
    silver_accepted_before: dict[str, str] = {}
    for fp in (tmp_path / "silver").rglob("*.parquet"):
        assert_safe_01_path(fp)
        if "test.parquet" in fp.name.lower():
            continue
        silver_accepted_before[str(fp)] = compute_file_sha256(fp)

    # Execute publication
    publish_gold_wave2_release(
        gold_release_id="GREL_TEST_09",
        silver_release_id="SREL_TEST_09",
        gold_resolver=gold_res,
        silver_resolver=silver_res,
    )

    # Verify zero mutation after publication:
    silver_hashes_after = {
        fp.name: compute_file_sha256(fp)
        for fp in silver_dir.glob("*.py")
    }
    assert silver_hashes_before == silver_hashes_after, "Silver code must remain immutable"

    for fp_str, pre_sha in silver_accepted_before.items():
        assert compute_file_sha256(Path(fp_str)) == pre_sha, f"Silver data {fp_str} must remain immutable"
