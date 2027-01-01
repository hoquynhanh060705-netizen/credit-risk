"""Unit tests for DEC-EXP-028 Multi-Representation Feature Store Contracts & PIT V2 Builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.features.builders_representations_v2 import materialize_erel_pit_v2_cohort
from credit_risk.features.registry import (
    get_representation_profile_v2,
    list_feature_profiles,
    list_feature_profiles_v2,
    list_representation_profiles_v2,
)
from credit_risk.features.representation_contracts import (
    ALL_REPRESENTATION_FGS,
    K_MAX_CONTRACT,
    PREREGISTERED_E28_DELONG_PAIRS,
    RepresentationType,
    compute_representation_contract_hash,
)
from credit_risk.silver.contracts import get_table_contract


def _write_silver_table(path: Path, table_name: str, rows: list[dict[str, Any]]) -> Path:
    contract = get_table_contract(table_name)
    cols: dict[str, list[Any]] = {c: [] for c in contract.schema}
    for r in rows:
        for c in contract.schema:
            cols[c].append(r.get(c, None))
    arrays, fields = [], []
    for c, dtype in contract.schema.items():
        if dtype == "BIGINT":
            t = pa.int64()
        elif dtype == "DOUBLE":
            t = pa.float64()
        elif dtype == "BOOLEAN":
            t = pa.bool_()
        else:
            t = pa.string()
        arrays.append(pa.array(cols[c], type=t))
        fields.append(pa.field(c, t))
    pq.write_table(pa.Table.from_arrays(arrays, schema=pa.schema(fields)), path)
    return path


def test_representation_contracts_and_registry_preserve_p12_and_e27() -> None:
    # Backward compatibility: P1.2 (6) and E27 (6) profiles untouched
    assert len(list_feature_profiles()) == 6
    assert len(list_feature_profiles_v2()) == 6
    e28_profs = list_representation_profiles_v2()
    assert e28_profs == ("e28_tabular_199", "e28_sequence_dual", "e28_set_contracts_active", "e28_graph_hetero_2hop")
    assert len(ALL_REPRESENTATION_FGS) == 5
    assert len(PREREGISTERED_E28_DELONG_PAIRS) == 7
    assert len(compute_representation_contract_hash()) == 64

    g_prof = get_representation_profile_v2("e28_graph_hetero_2hop")
    assert g_prof.representation_type == RepresentationType.GRAPH
    assert g_prof.active_only_track is True
    assert "graph_payment_months_active_pit_v2" in g_prof.feature_groups


def test_erel_pit_v2_ordering_truncation_graph_integrity_and_missing_history(tmp_path: Path) -> None:
    # 3 synthetic cases (T0 = 2019-06-01 -> T0+14d = 2019-06-15, m0 = 2019*12+6):
    # - Case 1: out-of-order num_group1 in applprev (+10d kept, +15d dropped, post-T0+14d debt masked),
    #           20 Active cba1 contracts -> truncated deterministically to K_MAX_CONTRACT=16,
    #           20 cba2 Active months (< M0 kept, >= M0 dropped) + 1 Closed slot that MUST be ignored!
    # - Case 2: Bureau B contract + Bureau B depth-2 (< M0)
    # - Case 3: Pure missing history (0 applprev, 0 cba, 0 cbb -> NO_HISTORY_TOTAL & NO_GRAPH_NEIGHBORS)
    sm_path = tmp_path / "split_map.parquet"
    pq.write_table(
        pa.Table.from_pydict({"case_id": [1, 2, 3], "internal_subsplit": ["TRAIN_FIT", "TRAIN_FIT", "TRAIN_FIT"]}),
        sm_path,
    )

    ap_rows = [
        # Case 1: num_group1=0 is LATER (2019-06-10) than num_group1=5 (2019-01-01) -> MUST order by creationdate ASC!
        # B1 regression: post-T0+14d dtlastpmt_581D MUST NOT mask currdebt/actualdpd/maxdpdtol (forbid_o4_sql_mask=True)!
        {"case_id": 1, "num_group1": 0, "creationdate_885D": "2019-06-10", "approvaldate_319D": "2019-06-11", "dateactivated_425D": "2019-06-11", "dtlastpmt_581D": "2019-06-20", "status_219L": "A", "credamount_590A": 50000.0, "currdebt_94A": 18000.0, "actualdpd_943P": 12.0, "maxdpdtolerance_577P": 30.0},
        # B1 regression: status='K' with NULL dtlastpmt MUST NOT mask currdebt/dpd/maxdpdtol either!
        {"case_id": 1, "num_group1": 5, "creationdate_885D": "2019-01-01", "approvaldate_319D": "2019-01-02", "dateactivated_425D": "2019-01-03", "dtlastpmt_581D": None, "status_219L": "K", "credamount_590A": 20000.0, "currdebt_94A": 18000.0, "actualdpd_943P": 12.0, "maxdpdtolerance_577P": 30.0},
        # Future creationdate == T0+14d (2019-06-15) -> MUST BE DROPPED!
        {"case_id": 1, "num_group1": 9, "creationdate_885D": "2019-06-15", "status_219L": "D", "credamount_590A": 80000.0},
    ]

    # Case 1: 20 Active contracts (num_group1 = 0..19) + 1 Closed-only row (num_group1 = 99) -> cap to 16 Active, 0 Closed!
    cba1_rows = [
        {"case_id": 1, "num_group1": i, "dateofcredstart_739D": "2018-06-01", "totalamount_996A": float(1000 * (i + 1)), "totaloutstanddebtvalue_39A": float(500 * (i + 1))}
        for i in range(20)
    ] + [
        # Closed-only row (no Active fields) -> MUST NEVER enter Active contract set!
        {"case_id": 1, "num_group1": 99, "dateofcredstart_181D": "2017-01-01", "dateofrealrepmt_138D": "2018-01-01", "totalamount_6A": 999999.0},
    ]

    # Case 1 cba2: valid Active months for contracts 0..19 (2019-05 -> m_ago=1) + invalid 2019-06 (m_ago=0 -> MUST DROP!)
    cba2_rows = [
        {"case_id": 1, "num_group1": i, "num_group2": 0, "pmts_year_1139T": 2019.0, "pmts_month_158T": 5.0, "pmts_dpd_1073P": float(i), "pmts_overdue_1140A": float(10 * i)}
        for i in range(20)
    ] + [
        {"case_id": 1, "num_group1": 0, "num_group2": 1, "pmts_year_1139T": 2019.0, "pmts_month_158T": 6.0, "pmts_dpd_1073P": 999.0, "pmts_overdue_1140A": 999.0},
        # Closed-slot d2 row for contract 99 -> MUST BE IGNORED by Active-only scan!
        {"case_id": 1, "num_group1": 99, "num_group2": 0, "pmts_year_507T": 2018.0, "pmts_month_706T": 5.0, "pmts_dpd_303P": 500.0},
    ]

    cbb1_rows = [{"case_id": 2, "num_group1": 0, "contractdate_551D": "2019-01-10", "amount_1115A": 25000.0, "debtvalue_227A": 10000.0}]
    cbb2_rows = [
        {"case_id": 2, "num_group1": 0, "num_group2": 0, "pmts_date_1107D": "2019-05-15", "pmts_dpdvalue_108P": 5.0, "pmts_pmtsoverdue_635A": 100.0},
        {"case_id": 2, "num_group1": 0, "num_group2": 1, "pmts_date_1107D": "2019-06-05", "pmts_dpdvalue_108P": 999.0, "pmts_pmtsoverdue_635A": 999.0},  # same month -> DROP!
    ]

    shards = {
        "base": [_write_silver_table(tmp_path / "base.parquet", "base", [
            {"case_id": 1, "date_decision": "2019-06-01", "MONTH": 201906, "WEEK_NUM": 22, "target": 0},
            {"case_id": 2, "date_decision": "2019-06-01", "MONTH": 201906, "WEEK_NUM": 22, "target": 1},
            {"case_id": 3, "date_decision": "2019-06-01", "MONTH": 201906, "WEEK_NUM": 22, "target": 0},
        ])],
        "applprev_1": [_write_silver_table(tmp_path / "ap.parquet", "applprev_1", ap_rows)],
        "credit_bureau_a_1": [_write_silver_table(tmp_path / "cba1.parquet", "credit_bureau_a_1", cba1_rows)],
        "credit_bureau_a_2": [_write_silver_table(tmp_path / "cba2.parquet", "credit_bureau_a_2", cba2_rows)],
        "credit_bureau_b_1": [_write_silver_table(tmp_path / "cbb1.parquet", "credit_bureau_b_1", cbb1_rows)],
        "credit_bureau_b_2": [_write_silver_table(tmp_path / "cbb2.parquet", "credit_bureau_b_2", cbb2_rows)],
    }

    out_dir = tmp_path / "erel_v2"
    con = duckdb.connect()
    try:
        manifest = materialize_erel_pit_v2_cohort(
            con,
            out_dir=out_dir,
            split_map_path=sm_path,
            allowed_splits=("TRAIN_FIT",),
            expected_split_map_sha256=None,
            expected_cohort_counts={"TRAIN_FIT": 3},
            shard_overrides=shards,
            n_partitions=2,
        )
    finally:
        con.close()

    assert manifest["test_rows"] == 0
    assert manifest["audits"]["seq_applprev_pit_v2"]["ordering_viol"] == 0
    assert manifest["audits"]["seq_applprev_pit_v2"]["obs_flag_mismatch"] == 0
    assert manifest["audits"]["seq_applprev_pit_v2"]["forbid_o4_sql_mask_enforced"] is True
    assert manifest["audits"]["graph_payment_months_active"]["orphan_edges"] == 0

    # 1. Verify applprev ordering (event_idx=0 is 2019-01-01 num_group1=5, event_idx=1 is 2019-06-10 num_group1=0)
    #    AND B1: ZERO O4 masking on post-T0+14d dtlastpmt or status='K' without payment dates!
    ap_df = pd.read_parquet(out_dir / "seq_applprev_pit_v2.parquet")
    assert len(ap_df) == 2
    assert "status_closure_unverified" not in ap_df.columns
    assert ap_df["num_group1"].tolist() == [5, 0]
    for r_idx in (0, 1):
        assert float(ap_df.iloc[r_idx]["has_valid_debt_obs"]) == 1.0
        assert float(ap_df.iloc[r_idx]["currdebt_pit"]) == 18000.0
        assert float(ap_df.iloc[r_idx]["actualdpd_pit"]) == 12.0
        assert float(ap_df.iloc[r_idx]["maxdpdtol_pit"]) == 30.0
    assert float(ap_df.iloc[0]["status_closed"]) == 1.0
    assert float(ap_df.iloc[1]["status_active"]) == 1.0

    # 2. Verify set truncation (20 -> 16) & Active-only (contract 99*2=198 absent!)
    set_df = pd.read_parquet(out_dir / "set_bureau_contracts_active_pit_v2.parquet")
    c1_set = set_df[set_df["case_id"] == 1]
    assert len(c1_set) == K_MAX_CONTRACT
    assert 198 not in set(c1_set["contract_uid"].tolist())

    # 3. Verify 2-hop PaymentMonth FK integrity (every edge matches kept contracts; 2019-06 blocked!)
    pay_df = pd.read_parquet(out_dir / "graph_payment_months_active_pit_v2.parquet")
    assert (pay_df["m_ago"] >= 1).all()
    assert set(pay_df[pay_df["case_id"] == 1]["contract_uid"]).issubset(set(c1_set["contract_uid"]))
    assert len(pay_df[pay_df["case_id"] == 2]) == 1  # Bureau B 2019-05 kept, 2019-06 dropped

    # 4. Verify rep_case_meta truncation & missing-history flags
    meta_df = pd.read_parquet(out_dir / "rep_case_meta_pit_v2.parquet").set_index("case_id")
    assert int(meta_df.loc[1, "k_contract_raw"]) == 20
    assert int(meta_df.loc[1, "k_contract_kept"]) == K_MAX_CONTRACT
    assert float(meta_df.loc[1, "set_contract_capped"]) == 1.0
    assert int(meta_df.loc[3, "k_prev_kept"]) == 0
    assert int(meta_df.loc[3, "k_monthly_kept"]) == 0
    assert int(meta_df.loc[3, "k_contract_kept"]) == 0
    assert manifest["audits"]["no_history_total_cases"] == 1
