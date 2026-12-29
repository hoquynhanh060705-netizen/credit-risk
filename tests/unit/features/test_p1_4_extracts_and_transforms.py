"""Synthetic and contract unit tests for Phase 2 P1.4 (E08 extracts, applprev_t0, P1.4C transforms, G12)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.features.builders import CohortBuildContext, compute_pit_policy_hash
from credit_risk.features.depth2_e08 import (
    CBA_FEATURE_NAMES,
    E08_8_FEATURES,
    E08_D_CBA,
    E08_K_MAX,
    compute_e08_formula_hash,
    extract_cba_and_e08_static_cohort,
)
from credit_risk.features.manifest import (
    atomic_publish_directory,
    compute_file_sha256,
    load_and_verify_extract_diagnostics,
    verify_extract_integrity_and_ordering,
    verify_extract_manifest,
    write_extract_manifest,
)
from credit_risk.features.sequence_extract import (
    APPLPREV_EVENT_COLUMNS,
    audit_applprev_pit_parquet,
    compute_applprev_formula_hash,
    extract_applprev_t0_cohort,
)
from credit_risk.features.transforms import (
    CASE_COLS,
    DEFAULT_SEQ_CAP,
    EMPLOYMENT_ORDINAL,
    RaggedSequenceView,
    cap_last_k,
    cap_sequences,
    lockbox_case_transform,
)
from credit_risk.features.views import create_profile_feature_view
from credit_risk.lockbox.pipeline import (
    cap_sequences as lockbox_pipeline_cap_sequences,
    lockbox_case_transform as lockbox_pipeline_case_transform,
)
from credit_risk.models import sequence_e06_e07 as S


def _write_synthetic_p1_4_bronze(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, int]]:
    """Create minimal Bronze + split_map + DATA_LOCK fixture testing slot PIT, K_MAX=20, applprev, and TEST isolation."""
    bronze = tmp_path / "01_bronze"
    (bronze / "base").mkdir(parents=True)
    (bronze / "credit_bureau_a_1").mkdir(parents=True)
    (bronze / "credit_bureau_a_2").mkdir(parents=True)
    (bronze / "applprev_1").mkdir(parents=True)

    # Case 1 (TRAIN_FIT, T0=2020-02-01): 22 valid contracts (> K_MAX=20) to verify static8 BEFORE cap!
    # Case 2 (TRAIN_STOP, T0=2020-02-01): closed slot with post-T0 repayment + D2 child, PLUS valid active slot
    # Case 3 (VALIDATION, T0=2020-02-01): 0 CBA contracts, 0 applprev events (no-history)
    # Case 99 (QUARANTINED_INTERNAL_TEST, T0=2020-02-01): must NEVER enter extract outputs
    base_df = pd.DataFrame(
        {
            "case_id": [1, 2, 3, 99],
            "date_decision": ["2020-02-01", "2020-02-01", "2020-02-01", "2020-02-01"],
            "WEEK_NUM": [10, 10, 10, 10],
            "MONTH": [202002, 202002, 202002, 202002],
        }
    )
    pq.write_table(pa.Table.from_pandas(base_df, preserve_index=False), bronze / "base" / "part_0.parquet")

    split_df = pd.DataFrame(
        {
            "case_id": [1, 2, 3, 99],
            "internal_subsplit": ["TRAIN_FIT", "TRAIN_STOP", "VALIDATION", "QUARANTINED_INTERNAL_TEST"],
        }
    )
    split_map = tmp_path / "split_map.parquet"
    pq.write_table(pa.Table.from_pandas(split_df, preserve_index=False), split_map)
    cohorts = {"TRAIN_FIT": 1, "TRAIN_STOP": 1, "VALIDATION": 1}

    # Build credit_bureau_a_1: 22 active contracts for case 1, plus tricky case 2 and TEST case 99
    a1_rows: list[dict[str, object]] = []
    for ng in range(22):
        # First 2 contracts are older, while contracts 2..21 are recent; one non-recent contract gets high DPD
        a1_rows.append(
            {
                "case_id": 1,
                "num_group1": ng,
                "dateofcredstart_739D": f"2019-01-{ng + 1:02d}",
                "dateofcredend_289D": "2021-01-01",
                "credlmt_935A": 100.0 + ng,
                "totalamount_996A": 100.0 + ng,
                "totaloutstanddebtvalue_39A": 90.0,
                "debtoutstand_525A": None,
                "totaldebtoverduevalue_178A": 0.0,
                "debtoverdue_47A": None,
                "monthlyinstlamount_332A": 10.0,
                "instlamount_768A": None,
                "dateofcredstart_181D": None,
                "dateofrealrepmt_138D": None,
                "dateofcredend_353D": None,
                "credlmt_230A": None,
                "totalamount_6A": None,
                "totaloutstanddebtvalue_668A": None,
                "totaldebtoverduevalue_718A": None,
                "monthlyinstlamount_674A": None,
                "instlamount_852A": None,
            }
        )
    # Case 2: num_group1=0 has BOTH valid active slot AND closed slot whose c_rep >= T0 (2020-02-15 >= 2020-02-01 -> drop closed slot!)
    a1_rows.append(
        {
            "case_id": 2,
            "num_group1": 0,
            "dateofcredstart_739D": "2019-06-01",
            "dateofcredend_289D": "2020-08-01",
            "credlmt_935A": 500.0,
            "totalamount_996A": 500.0,
            "totaloutstanddebtvalue_39A": 200.0,
            "debtoutstand_525A": None,
            "totaldebtoverduevalue_178A": 0.0,
            "debtoverdue_47A": None,
            "monthlyinstlamount_332A": 25.0,
            "instlamount_768A": None,
            "dateofcredstart_181D": "2018-01-01",
            "dateofrealrepmt_138D": "2020-02-15",  # >= T0 -> closed slot MUST be dropped!
            "dateofcredend_353D": "2020-03-01",
            "credlmt_230A": 9999.0,
            "totalamount_6A": 9999.0,
            "totaloutstanddebtvalue_668A": 8888.0,
            "totaldebtoverduevalue_718A": 777.0,
            "monthlyinstlamount_674A": 50.0,
            "instlamount_852A": None,
        }
    )
    a1_rows.append(
        {
            **a1_rows[-1],
            "case_id": 99,
            "num_group1": 0,
            "dateofrealrepmt_138D": "2019-01-01",
        }
    )
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(a1_rows), preserve_index=False), bronze / "credit_bureau_a_1" / "part_0.parquet")

    # Build credit_bureau_a_2: for case 1, ng 0..21 have 2020-01 (< T0) except contract 0 & 1 are OLD (2018-01) so they fall outside top-20 cap
    # Giving contract 0 a huge act_dpd=42 at 2018-01 (actually high util overall) and contract 21 a recent 2019-12 dpd=15
    a2_rows: list[dict[str, object]] = []
    for ng in range(22):
        # Contracts 0 & 1 have min_m_ago = 25 (2018-01), contracts 2..21 have min_m_ago = 2 (2019-12) so rn=1..20 picks contracts 2..21!
        yr, mo = (2018, 1) if ng < 2 else (2019, 12)
        dpd = 50.0 if ng == 0 else (15.0 if ng == 2 else 0.0)
        a2_rows.append(
            {
                "case_id": 1,
                "num_group1": ng,
                "num_group2": 0,
                "pmts_dpd_1073P": dpd,
                "pmts_overdue_1140A": 0.0,
                "pmts_dpd_303P": None,
                "pmts_overdue_1152A": None,
                "pmts_year_1139T": float(yr),
                "pmts_month_158T": float(mo),
                "pmts_year_507T": None,
                "pmts_month_706T": None,
            }
        )
    # Case 2: active month 2020-01 (valid, dpd=3) AND closed month 2020-01 whose parent closed slot has c_rep >= T0 (must drop closed node!)
    a2_rows.append(
        {
            "case_id": 2,
            "num_group1": 0,
            "num_group2": 0,
            "pmts_dpd_1073P": 3.0,
            "pmts_overdue_1140A": 0.0,
            "pmts_dpd_303P": 999.0,  # closed parent slot has c_rep >= T0 so cls node MUST NOT be emitted
            "pmts_overdue_1152A": 999.0,
            "pmts_year_1139T": 2020.0,
            "pmts_month_158T": 1.0,
            "pmts_year_507T": 2020.0,
            "pmts_month_706T": 1.0,
        }
    )
    # Post-T0 D2 row for case 2 (2020-02 == T0 month) -> dropped by D2 PIT
    a2_rows.append(
        {
            "case_id": 2,
            "num_group1": 0,
            "num_group2": 1,
            "pmts_dpd_1073P": 777.0,
            "pmts_overdue_1140A": 777.0,
            "pmts_dpd_303P": None,
            "pmts_overdue_1152A": None,
            "pmts_year_1139T": 2020.0,
            "pmts_month_158T": 2.0,
            "pmts_year_507T": None,
            "pmts_month_706T": None,
        }
    )
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(a2_rows), preserve_index=False), bronze / "credit_bureau_a_2" / "part_0.parquet")

    # Build applprev_1: case 1 has 1 valid PIT closed event + 1 post-T0 creation event (>= T0, dropped) + 1 unverified K event (debt masked)
    # case 2 has 1 event with post-T0 repayment (currdebt masked, has_valid_debt_obs=0), case 99 is TEST (dropped)
    prev_rows = [
        {
            "case_id": 1,
            "num_group1": 0,
            "creationdate_885D": "2019-01-01",
            "approvaldate_319D": "2019-01-02",
            "dateactivated_425D": "2019-01-03",
            "dtlastpmtallstes_3545839D": "2019-06-01",
            "dtlastpmt_581D": "2019-06-01",
            "status_219L": "K",
            "credamount_590A": 1000.0,
            "annuity_853A": 100.0,
            "mainoccupationinc_437A": 5000.0,
            "tenor_203L": 12.0,
            "currdebt_94A": 250.0,
            "actualdpd_943P": 5.0,
        },
        {
            "case_id": 1,
            "num_group1": 1,
            "creationdate_885D": "2019-02-01",
            "approvaldate_319D": None,
            "dateactivated_425D": None,
            "dtlastpmtallstes_3545839D": None,
            "dtlastpmt_581D": None,
            "status_219L": "K",
            "credamount_590A": 800.0,
            "annuity_853A": 80.0,
            "mainoccupationinc_437A": 5000.0,
            "tenor_203L": 10.0,
            "currdebt_94A": 999.0,  # unverified K closure -> MUST be masked to NULL
            "actualdpd_943P": 99.0,
        },
        {
            "case_id": 1,
            "num_group1": 2,
            "creationdate_885D": "2020-02-01",  # == T0 -> MUST be excluded completely
            "approvaldate_319D": None,
            "dateactivated_425D": None,
            "dtlastpmtallstes_3545839D": None,
            "dtlastpmt_581D": None,
            "status_219L": "A",
            "credamount_590A": 1234.0,
            "annuity_853A": 100.0,
            "mainoccupationinc_437A": 5000.0,
            "tenor_203L": 12.0,
            "currdebt_94A": 1234.0,
            "actualdpd_943P": 0.0,
        },
        {
            "case_id": 2,
            "num_group1": 0,
            "creationdate_885D": "2019-03-01",
            "approvaldate_319D": "2019-03-02",
            "dateactivated_425D": "2019-03-05",
            "dtlastpmtallstes_3545839D": "2020-03-01",  # >= T0 -> debt masked!
            "dtlastpmt_581D": None,
            "status_219L": "K",
            "credamount_590A": 2000.0,
            "annuity_853A": 200.0,
            "mainoccupationinc_437A": 6000.0,
            "tenor_203L": 24.0,
            "currdebt_94A": 555.0,
            "actualdpd_943P": 12.0,
        },
        {
            "case_id": 99,
            "num_group1": 0,
            "creationdate_885D": "2019-01-01",
            "approvaldate_319D": None,
            "dateactivated_425D": None,
            "dtlastpmtallstes_3545839D": None,
            "dtlastpmt_581D": None,
            "status_219L": "D",
            "credamount_590A": 300.0,
            "annuity_853A": 30.0,
            "mainoccupationinc_437A": 1000.0,
            "tenor_203L": 6.0,
            "currdebt_94A": None,
            "actualdpd_943P": None,
        },
    ]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(prev_rows), preserve_index=False), bronze / "applprev_1" / "part_0.parquet")

    data_lock = tmp_path / "DATA_LOCK.json"
    data_lock.write_text(json.dumps({"lock": "p1_4_synthetic_v1"}), encoding="utf-8")
    return bronze, split_map, data_lock, cohorts


def test_p1_4_single_pass_e08_applprev_view_and_invalidation(tmp_path: Path) -> None:
    bronze, split_map, data_lock, cohorts = _write_synthetic_p1_4_bronze(tmp_path)
    split_sha = compute_file_sha256(split_map)
    ctx = CohortBuildContext(
        split_map_path=split_map,
        expected_split_map_sha256=split_sha,
        expected_cohort_counts=cohorts,
        data_lock_path=data_lock,
        repo_root=tmp_path,
        shard_overrides={
            "base": [bronze / "base" / "part_0.parquet"],
            "credit_bureau_a_1": [bronze / "credit_bureau_a_1" / "part_0.parquet"],
            "credit_bureau_a_2": [bronze / "credit_bureau_a_2" / "part_0.parquet"],
            "applprev_1": [bronze / "applprev_1" / "part_0.parquet"],
        },
    )

    staging = tmp_path / "_staging_extract"
    release_dir = tmp_path / "02_features" / "representation_extracts" / "EREL_test"
    cba_out = staging / "cba_contract_t0.parquet"
    static_out = staging / "e08_static.parquet"
    prev_out = staging / "applprev_t0.parquet"

    con = duckdb.connect()
    try:
        e08_res = extract_cba_and_e08_static_cohort(
            con,
            ctx,
            cba_contract_out_path=cba_out,
            e08_static_out_path=static_out,
            n_partitions=4,
            run_independent_audit=True,
        )
        assert e08_res["e08_static_rows"] == 3  # TEST case 99 excluded
        assert e08_res["node_audit"]["closed_nodes_with_post_t0_repayment"] == 0
        assert e08_res["node_audit"]["nodes_with_start_ge_t0"] == 0
        assert e08_res["node_audit"]["nodes_d2_not_before_t0"] == 0
        assert e08_res["node_audit"]["closed_slots_post_t0_repayment_dropped"] == 1
        assert e08_res["independent_pit_audit"]["d2_act_violations"] == 0
        assert e08_res["independent_pit_audit"]["d2_cls_violations"] == 0

        # Check e08_static computed BEFORE K_MAX=20 cap!
        st_tbl = pq.read_table(static_out).to_pydict()
        assert st_tbl["case_id"] == [1, 2, 3]
        idx1 = st_tbl["case_id"].index(1)
        idx2 = st_tbl["case_id"].index(2)
        idx3 = st_tbl["case_id"].index(3)

        assert st_tbl["total_nodes"][idx1] == 22
        assert st_tbl["e08_cba_capped"][idx1] == 1.0
        # Contract 0 (dpd=50.0, capped out of top 20!) MUST still determine e08_static_high_util_dpd_max!
        assert st_tbl["e08_static_high_util_dpd_max"][idx1] == pytest.approx(50.0)
        assert st_tbl["e08_static_d1_d2_matched_count"][idx1] == 22.0

        # Case 2: only active node kept (closed node with c_rep >= T0 dropped + D2 cls 999 dropped); post-T0 777 dropped
        assert st_tbl["total_nodes"][idx2] == 1
        assert st_tbl["e08_static_act_dpd_6m_max"][idx2] == pytest.approx(3.0)
        assert st_tbl["e08_static_cls_dpd_6m_max"][idx2] is None

        # Case 3: no CBA nodes -> shape cols = 0.0, others stay NULL
        assert st_tbl["total_nodes"][idx3] == 0
        assert st_tbl["e08_cba_capped"][idx3] == 0.0
        assert st_tbl["e08_static_d1_d2_matched_count"][idx3] == 0.0
        assert st_tbl["e08_static_act_dpd_6m_max"][idx3] is None

        # Check cba_contract_t0 capped cleanly at K_MAX=20 per case
        cba_tbl = pq.read_table(cba_out).to_pydict()
        case1_rns = [rn for cid, rn in zip(cba_tbl["case_id"], cba_tbl["rn"]) if cid == 1]
        assert case1_rns == list(range(1, E08_K_MAX + 1))
        assert set(cba_tbl["case_id"]) == {1, 2}
        assert len(cba_tbl["case_id"]) == E08_K_MAX + 1  # 20 capped nodes for case 1 + 1 active node for case 2

        # P1.4B: Extract raw applprev_t0 (no z-scoring) and verify PIT + masking
        prev_res = extract_applprev_t0_cohort(con, ctx, prev_out, run_audit=True)
        assert prev_res["audit"]["n_events"] == 3
        assert prev_res["audit"]["cdays_ge_t0_violations"] == 0
        assert prev_res["audit"]["unmasked_post_t0_debt_violations"] == 0
        prev_tbl = pq.read_table(prev_out)
        assert tuple(prev_tbl.column_names) == APPLPREV_EVENT_COLUMNS
        prev_py = prev_tbl.to_pydict()
        assert 99 not in prev_py["case_id"]
        # Case 1 ng=0 has unscaled credamount=1000.0 & currdebt_pit=250.0; ng=1 unverified K -> currdebt_pit is None
        assert prev_py["credamount"][0] == pytest.approx(1000.0)
        assert prev_py["currdebt_pit"][0] == pytest.approx(250.0)
        assert prev_py["currdebt_pit"][1] is None
        assert prev_py["has_valid_debt_obs"][1] == 0.0
        # Case 2 had post-T0 repayment -> masked
        assert prev_py["case_id"][2] == 2
        assert prev_py["currdebt_pit"][2] is None
        assert prev_py["has_valid_debt_obs"][2] == 0.0

        # P1.4D: Manifest + Atomic publish + Virtual Feature View `e08_8`
        write_extract_manifest(
            staging,
            release_id="EREL_test",
            source_lock_sha256=compute_file_sha256(data_lock),
            split_map_sha256=split_sha,
            pit_policy_hash=compute_pit_policy_hash(),
            e08_formula_hash=compute_e08_formula_hash(),
            applprev_formula_hash=compute_applprev_formula_hash(),
            included_extracts=("cba_contract_t0", "e08_static", "applprev_t0"),
            expected_static_rows=3,
            diagnostics={"e08": e08_res, "applprev": prev_res},
        )
        atomic_publish_directory(staging, release_dir)

        v_e08 = create_profile_feature_view(
            con,
            profile_name="e08_8",
            cohort_dir=tmp_path / "unused",
            extract_dir=release_dir,
            split_map_path=split_map,
            expected_split_map_sha256=split_sha,
            expected_cohort_counts=cohorts,
            data_lock_path=data_lock,
        )
        view_df = con.execute(f"SELECT * FROM {v_e08} ORDER BY case_id").df()
        assert list(view_df.columns) == ["case_id", *E08_8_FEATURES]
        assert view_df["case_id"].tolist() == [1, 2, 3]
        for col in E08_8_FEATURES:
            assert str(view_df[col].dtype) == "float32"

        # Live DATA_LOCK change MUST invalidate `verify_extract_manifest` and `e08_8` view
        data_lock.write_text(json.dumps({"lock": "p1_4_changed"}), encoding="utf-8")
        with pytest.raises(ValueError, match="Extract lineage mismatch on 'source_lock_sha256'"):
            verify_extract_manifest(
                release_dir,
                expected_source_lock_sha256=compute_file_sha256(data_lock),
            )
    finally:
        con.close()


def test_p1_4c_case_transform_and_cap_sequences_edge_cases() -> None:
    # 1. Case transform: known ordinal, unknown label, None, np.nan, Categorical, negative/NaN money, out-of-range ratios, empty frame
    empty = pd.DataFrame({c: pd.Series(dtype=float) for c in CASE_COLS})
    assert lockbox_case_transform(empty).shape == (0, len(CASE_COLS))

    df = pd.DataFrame(
        {
            "requested_credit_amount": [0.0, -50.0, np.nan, 100.0],
            "requested_annuity": [10.0, np.nan, 20.0, 0.0],
            "main_monthly_income": [1000.0, 2000.0, None, 3000.0],
            "applicant_age": [30.0, np.nan, 40.0, 50.0],
            "employment_length": pd.Categorical(["LESS_ONE", "BRAND_NEW_OOD", None, "MORE_FIVE"]),
            "debt_service_ratio": [-1.0, 15.0, np.nan, 2.5],
            "credit_to_income_ratio": [-5.0, 80.0, np.nan, 10.0],
            "bureau_total_queries": [0.0, 3.0, None, np.nan],
        }
    )
    out = lockbox_case_transform(df)
    assert out.shape == (4, 8)
    assert out.dtype == np.float64
    assert out[0, 4] == 0.0  # LESS_ONE
    assert np.isnan(out[1, 4])  # OOD string -> NaN (no ValueError)
    assert np.isnan(out[2, 4])  # None -> NaN
    assert out[3, 4] == 2.0  # MORE_FIVE
    assert out[1, 0] == 0.0  # negative -> log1p(0) = 0
    assert np.isnan(out[2, 0])  # NaN stays NaN
    assert np.isnan(out[2, 2])  # None income stays NaN
    assert out[1, 5] == 10.0 and out[0, 5] == 0.0 and np.isnan(out[2, 5])  # debt_service_ratio clipped [0, 10]
    assert out[1, 6] == 50.0 and out[0, 6] == 0.0 and np.isnan(out[2, 6])  # credit_to_income_ratio clipped [0, 50]
    # Lockbox wrapper produces exact same array
    np.testing.assert_allclose(lockbox_pipeline_case_transform(df), out, equal_nan=True)

    # 2. Sequence capping: lengths 0 (no-history), 1, 19, 20 (exact cap -> seq_capped=1, 0 dropped), 21 (trimmed to last 20)
    lengths = [0, 1, 19, 20, 21]
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total = int(offsets[-1])
    case_id = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    x = np.arange(total * 2, dtype=np.float32).reshape(total, 2)
    cdays = np.arange(total, dtype=np.int32)
    t0days = np.full(5, 1000, dtype=np.int32)
    raw = np.arange(total * 3, dtype=np.float32).reshape(total, 3)

    # Test with both S.RaggedSequences and neutral RaggedSequenceView
    for cls in (RaggedSequenceView, S.RaggedSequences):
        store = cls(case_id=case_id, offsets=offsets, x=x, cdays=cdays, t0days=t0days, raw=raw)
        capped_store, capped_flag = lockbox_pipeline_cap_sequences(store, k=DEFAULT_SEQ_CAP) if cls is S.RaggedSequences else cap_sequences(store, k=DEFAULT_SEQ_CAP)
        assert isinstance(capped_store, cls)
        np.testing.assert_array_equal(capped_flag, np.array([0.0, 0.0, 0.0, 1.0, 1.0]))
        np.testing.assert_array_equal(np.diff(capped_store.offsets), np.array([0, 1, 19, 20, 20]))
        # Case 14 originally had events 40..60 (cdays 40..60); keep LAST 20 -> cdays 41..60 (event 40 dropped!)
        last_case_cdays = capped_store.cdays[capped_store.offsets[-2] : capped_store.offsets[-1]]
        np.testing.assert_array_equal(last_case_cdays, np.arange(total - 20, total, dtype=np.int32))

    # Empty store (0 cases)
    empty_store = RaggedSequenceView(
        case_id=np.zeros(0, dtype=np.int64),
        offsets=np.zeros(1, dtype=np.int64),
        x=np.zeros((0, 2), dtype=np.float32),
        cdays=np.zeros(0, dtype=np.int32),
        t0days=np.zeros(0, dtype=np.int32),
        raw=np.zeros((0, 3), dtype=np.float32),
    )
    cap_empty, flag_empty = cap_sequences(empty_store, k=20)
    assert len(cap_empty.x) == 0 and len(flag_empty) == 0
    new_off, new_pos = cap_last_k(np.array([0, 0, 5]), k=2)
    assert new_off.tolist() == [0, 0, 2] and new_pos.tolist() == [3, 4]


def test_p1_4_applprev_audit_rejects_violations(tmp_path: Path) -> None:
    bad_pq = tmp_path / "bad_applprev.parquet"
    df = pd.DataFrame(
        {
            "case_id": [1],
            "num_group1": [0],
            "cdays": [100],
            "t0days": [100],  # violation: cdays >= t0days
            "has_valid_debt_obs": [0.0],
            "is_approved_pit": [1.0],
            "is_activated_pit": [1.0],
            "status_declined": [0.0],
            "status_closed_pit": [1.0],
            "status_closure_unverified": [0.0],
            "status_active_pit": [0.0],
            "status_tender": [0.0],
            "credamount": [100.0],
            "annuity": [10.0],
            "income": [500.0],
            "tenor": [12.0],
            "currdebt_pit": [50.0],  # violation: has_valid_debt_obs=0 but currdebt_pit is not NULL
            "actualdpd_pit": [0.0],
        }
    )
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), bad_pq)
    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="applprev_t0 PIT audit FAILED"):
            audit_applprev_pit_parquet(con, bad_pq)
    finally:
        con.close()


def test_p1_4_g12_neutral_modules_never_import_models() -> None:
    """Confirm P1.4 feature modules (`transforms.py`, `sequence_extract.py`, `depth2_e08.py`) obey G12."""
    features_dir = Path(__file__).resolve().parents[3] / "src" / "credit_risk" / "features"
    for fname in ("transforms.py", "sequence_extract.py", "depth2_e08.py", "views.py", "manifest.py"):
        tree = ast.parse((features_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("credit_risk.models", "credit_risk.api", "credit_risk.experiments")), fname
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("credit_risk.models", "credit_risk.api", "credit_risk.experiments")), fname


def test_p1_4_unique_keys_ordering_contract_and_negative_cases(tmp_path: Path) -> None:
    """Verify unique keys, K_MAX conservation, partition-local ordering, and fail-closed rejections."""
    d = tmp_path / "extract_ok"
    d.mkdir()

    # e08_static sorted globally by case_id ASC: 1 (0 nodes), 4 (2 nodes), 5 (21 nodes -> capped 20), 8 (1 node)
    static_df = pd.DataFrame(
        {
            "case_id": [1, 4, 5, 8],
            "total_nodes": [0, 2, 21, 1],
        }
    )
    pq.write_table(pa.Table.from_pandas(static_df, preserve_index=False), d / "e08_static.parquet")

    # cba_contract_t0 ordered by MOD(case_id, 4) partition then (case_id, rn):
    # partition 0: (4,1), (4,2), (8,1); partition 1: (5,1..20) -> 1 partition transition, global_sort=False!
    cba_rows = [(4, 1), (4, 2), (8, 1)] + [(5, rn) for rn in range(1, 21)]
    cba_df = pd.DataFrame(cba_rows, columns=["case_id", "rn"])
    pq.write_table(pa.Table.from_pandas(cba_df, preserve_index=False), d / "cba_contract_t0.parquet")

    # applprev_t0 sorted globally by (case_id, cdays, num_group1)
    prev_df = pd.DataFrame(
        {
            "case_id": [1, 1, 5],
            "cdays": [10, 12, 5],
            "num_group1": [1, 0, 0],
        }
    )
    pq.write_table(pa.Table.from_pandas(prev_df, preserve_index=False), d / "applprev_t0.parquet")

    con = duckdb.connect()
    try:
        rep = verify_extract_integrity_and_ordering(con, d, k_max=20, n_partitions=4, expected_static_rows=4)
        assert rep["passed"] is True
        assert rep["cba_contract_t0"]["global_sort"] is False
        assert rep["cba_contract_t0"]["partition_transitions"] == 1
        assert rep["cba_contract_t0"]["within_partition_order_violations"] == 0

        # Negative 1: duplicate case_id in e08_static
        bad1 = tmp_path / "bad1"
        bad1.mkdir()
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"case_id": [1, 1], "total_nodes": [0, 0]}), preserve_index=False), bad1 / "e08_static.parquet")
        pq.write_table(pa.Table.from_pandas(cba_df.iloc[:0], preserve_index=False), bad1 / "cba_contract_t0.parquet")
        pq.write_table(pa.Table.from_pandas(prev_df, preserve_index=False), bad1 / "applprev_t0.parquet")
        with pytest.raises(RuntimeError, match="integrity check FAILED"):
            verify_extract_integrity_and_ordering(con, bad1, k_max=20, n_partitions=4)

        # Negative 2: within-partition ordering break in cba_contract_t0 (partition 0: case 8 before case 4!)
        bad2 = tmp_path / "bad2"
        bad2.mkdir()
        pq.write_table(pa.Table.from_pandas(static_df, preserve_index=False), bad2 / "e08_static.parquet")
        bad_cba = pd.DataFrame([(8, 1), (4, 1), (4, 2)] + [(5, rn) for rn in range(1, 21)], columns=["case_id", "rn"])
        pq.write_table(pa.Table.from_pandas(bad_cba, preserve_index=False), bad2 / "cba_contract_t0.parquet")
        pq.write_table(pa.Table.from_pandas(prev_df, preserve_index=False), bad2 / "applprev_t0.parquet")
        with pytest.raises(RuntimeError, match="within_partition_order_violations"):
            verify_extract_integrity_and_ordering(con, bad2, k_max=20, n_partitions=4)

        # Negative 3: duplicate (case_id, rn) or invalid rn > 20 / conservation mismatch
        bad3 = tmp_path / "bad3"
        bad3.mkdir()
        pq.write_table(pa.Table.from_pandas(pd.DataFrame({"case_id": [4], "total_nodes": [2]}), preserve_index=False), bad3 / "e08_static.parquet")
        pq.write_table(pa.Table.from_pandas(pd.DataFrame([(4, 1), (4, 1)], columns=["case_id", "rn"]), preserve_index=False), bad3 / "cba_contract_t0.parquet")
        pq.write_table(pa.Table.from_pandas(prev_df, preserve_index=False), bad3 / "applprev_t0.parquet")
        with pytest.raises(RuntimeError, match="duplicate_case_rn"):
            verify_extract_integrity_and_ordering(con, bad3, k_max=20, n_partitions=4)

        # Negative 4: duplicate (case_id, num_group1) or wrong global order in applprev_t0
        bad4 = tmp_path / "bad4"
        bad4.mkdir()
        pq.write_table(pa.Table.from_pandas(static_df, preserve_index=False), bad4 / "e08_static.parquet")
        pq.write_table(pa.Table.from_pandas(cba_df, preserve_index=False), bad4 / "cba_contract_t0.parquet")
        bad_prev = pd.DataFrame({"case_id": [5, 1], "cdays": [5, 10], "num_group1": [0, 0]})
        pq.write_table(pa.Table.from_pandas(bad_prev, preserve_index=False), bad4 / "applprev_t0.parquet")
        with pytest.raises(RuntimeError, match="global_order_violations"):
            verify_extract_integrity_and_ordering(con, bad4, k_max=20, n_partitions=4)
    finally:
        con.close()


def test_p1_4_staging_gate_preserves_old_release_and_no_tmp_diagnostics(tmp_path: Path) -> None:
    """Verification runs on staging BEFORE publish; failed verify preserves prior release; verify needs no `.tmp`."""
    from scripts.p1_4_materialize_and_verify import publish_with_staging_gate

    target_dir = tmp_path / "02_features" / "representation_extracts" / "EREL_test"
    target_dir.mkdir(parents=True)
    sentinel = target_dir / "old_sentinel.txt"
    sentinel.write_text("KEEP_PRIOR_RELEASE", encoding="utf-8")

    staging = tmp_path / "02_features" / "representation_extracts" / "_staging_EREL_test"
    staging.mkdir(parents=True)
    for stem, df in (
        ("cba_contract_t0", pd.DataFrame({"case_id": [1], "rn": [1]})),
        ("e08_static", pd.DataFrame({"case_id": [1], "total_nodes": [1]})),
        ("applprev_t0", pd.DataFrame({"case_id": [1], "num_group1": [0]})),
    ):
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), staging / f"{stem}.parquet")

    diag = {
        "e08": {"e08_static_rows": 1, "cba_contract_rows": 1, "node_audit": {}, "independent_pit_audit": {}, "resources": {}},
        "applprev": {"audit": {"n_events": 1}, "resources": {}},
    }
    write_extract_manifest(
        staging,
        release_id="EREL_test",
        source_lock_sha256="lock1",
        split_map_sha256="split1",
        pit_policy_hash="pit1",
        e08_formula_hash="e08f1",
        applprev_formula_hash="prevf1",
        included_extracts=("cba_contract_t0", "e08_static", "applprev_t0"),
        expected_static_rows=1,
        diagnostics=diag,
    )

    # 1. Failing staging verification MUST NOT overwrite existing target_dir!
    with pytest.raises(RuntimeError, match="Staging verification FAILED"):
        publish_with_staging_gate(
            staging,
            target_dir,
            verify_fn=lambda _s: {"acceptance_passed": False, "failures": ["simulated_parity_fail"]},
            allow_replace=True,
        )
    assert sentinel.read_text(encoding="utf-8") == "KEEP_PRIOR_RELEASE"
    assert staging.is_dir()

    # 2. Passing staging verification publishes atomically and replaces target_dir
    res = publish_with_staging_gate(
        staging,
        target_dir,
        verify_fn=lambda s: {"acceptance_passed": True, "failures": [], "extract_dir": str(s)},
        allow_replace=True,
    )
    assert not sentinel.exists()
    assert res["extract_dir"] == str(target_dir)

    # 3. Diagnostics verify works cleanly without `.tmp/`, and detects tampering in extract_diagnostics.json
    manifest = verify_extract_manifest(target_dir, require_diagnostics=True)
    loaded_diag = load_and_verify_extract_diagnostics(target_dir, manifest)
    assert loaded_diag["e08"]["e08_static_rows"] == 1

    (target_dir / "extract_diagnostics.json").write_text('{"e08": {"e08_static_rows": 999}, "applprev": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch on"):
        verify_extract_manifest(target_dir, require_diagnostics=True)

    # 4. Skipped reproducibility must report NOT_RUN / passed=None (never passed=True)
    from scripts.p1_4_materialize_and_verify import build_skipped_repro_state

    sk = build_skipped_repro_state()
    assert sk["skipped"] is True
    for k in ("e08_static", "cba_contract_t0", "applprev_t0"):
        assert sk[k]["passed"] is None and sk[k]["status"] == "NOT_RUN"
