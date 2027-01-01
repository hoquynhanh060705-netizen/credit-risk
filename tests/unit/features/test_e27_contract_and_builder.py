"""Unit & synthetic end-to-end tests for DEC-EXP-027 Feature Contract V2, Registry V2, and Builders V2."""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.features.builders_pit_v2 import (
    compute_builders_v2_formula_hash,
    compute_feature_group_stats_train_fit,
    materialize_exp027_union_for_split,
)
from credit_risk.features.pit_v2_contract import (
    AC10_MONITORED_FEATURES,
    AC10_PSI_THRESHOLD,
    CONTRACT_V2_VERSION,
    E27_D_CONTRACTS,
    E27_RES_ONLY_CONTRACTS,
    PREREGISTERED_E27_DELONG_PAIRS,
    T0_SUFFIX,
    TransformClass,
    compute_contract_v2_sha256,
    export_contract_v2_json,
    get_e27_model_specs,
    get_e27_monotone_constraints,
    get_union_exp027_parquet_columns,
    validate_contract_v2,
)
from credit_risk.features.registry import (
    get_feature_profile_v2,
    list_feature_profiles,
    list_feature_profiles_v2,
)
from credit_risk.silver.contracts import _CANONICAL_SCHEMAS


def test_contract_v2_exact_cardinalities_gates_and_registry_v2() -> None:
    summary = validate_contract_v2()
    assert summary["validated"] is True
    assert summary["counts"] == {
        "E27-A": 49,
        "E27-B0": 68,
        "E27-B": 68,
        "E27-C": 75,
        "E27-D": 199,
        "E27-D-RES": 253,
    }
    assert summary["e27_d_mit"] == 193
    assert summary["e27_d_odt"] == 6
    assert len(summary["e27_d_categories"]) == 13
    assert len(E27_D_CONTRACTS) == 199
    assert len(E27_RES_ONLY_CONTRACTS) == 54
    assert len(get_union_exp027_parquet_columns()) == 293  # case_id + 253 + 39 __t0
    assert len(PREREGISTERED_E27_DELONG_PAIRS) == 6
    assert AC10_MONITORED_FEATURES == ("p1_empl_tenure_t0d",)
    assert AC10_PSI_THRESHOLD == 0.25

    # P1.2 registry unchanged; V2 registry exposes exact 6 e27_* profiles
    assert list_feature_profiles() == ("pit1_126", "pit1_comp_124", "comp_106", "clean_38", "p2_28", "e08_8")
    v2_names = list_feature_profiles_v2()
    assert v2_names == ("e27_a_49", "e27_b0_68", "e27_b_68", "e27_c_75", "e27_d_199", "e27_d_res_253")

    for pname, exp_len in zip(v2_names, (49, 68, 68, 75, 199, 253)):
        prof = get_feature_profile_v2(pname)
        assert prof.version == CONTRACT_V2_VERSION
        assert len(prof.columns) == exp_len
        assert len(prof.monotone_constraints) == exp_len
        assert len(prof.columns_sha256) == 64
        assert len(prof.pit_policy_v2_hash) == 64
        assert len(prof.odt_formula_hash) == 64

    # E27-C must NOT contain mixed Active+Closed e08_static_recent6m_dpd_contract_ratio
    c_cols = set(get_feature_profile_v2("e27_c_75").column_names)
    assert "e08_static_recent6m_dpd_contract_ratio" not in c_cols
    assert "cba2_act_dpd_gt0_6m_share" in c_cols
    assert "cba2_act_dpd_6m_max" in c_cols

    # E27-D must have exact 8/8 monotone constraints
    d_specs = get_e27_model_specs()["E27-D"]
    mc = get_e27_monotone_constraints(d_specs["features"])
    assert sum(1 for v in mc if v != 0) == 8
    assert len(compute_contract_v2_sha256()) == 64
    assert len(compute_builders_v2_formula_hash()) == 64
    exported = export_contract_v2_json()
    assert exported["pit_certification"] == "NONE"
    assert len(exported["columns"]) == 253


def _write_table_with_schema(path: Path, table_name: str, rows: list[dict]) -> Path:
    schema = _CANONICAL_SCHEMAS[table_name]
    data: dict[str, list] = {col: [] for col in schema}
    for row in rows:
        for col, dtype in schema.items():
            if col in row:
                data[col].append(row[col])
            else:
                data[col].append(None)
    pa_fields = []
    pa_arrays = []
    for col, dtype in schema.items():
        up = dtype.upper()
        if up == "BIGINT":
            pa_fields.append(pa.field(col, pa.int64()))
            pa_arrays.append(pa.array(data[col], type=pa.int64()))
        elif up == "DOUBLE":
            pa_fields.append(pa.field(col, pa.float64()))
            pa_arrays.append(pa.array(data[col], type=pa.float64()))
        elif up == "BOOLEAN":
            pa_fields.append(pa.field(col, pa.bool_()))
            pa_arrays.append(pa.array(data[col], type=pa.bool_()))
        else:
            pa_fields.append(pa.field(col, pa.string()))
            pa_arrays.append(pa.array([None if v is None else str(v) for v in data[col]], type=pa.string()))
    pq.write_table(pa.Table.from_arrays(pa_arrays, schema=pa.schema(pa_fields)), path)
    return path


def test_synthetic_end_to_end_builder_v2_pit_dob_offset_and_stats(tmp_path: Path) -> None:
    # 3 synthetic cases: T0 = 2019-06-01 (T0_D = 2019-06-15; m0 = 2019*12+6)
    # case 1: normal valid applicant; applprev row at 2019-06-10 (+9d -> kept in T0_D, dropped in T0!)
    # case 2: anomalous future DOB (2019-06-10 -> MUST be NULL!) & income=500 (< 1000 -> ODT ratios NULL!)
    # case 3: dirty cba1 dateofrealrepmt_138D=2097-01-01 (> T0_D -> MUST be blocked!) & cba2 m0+1 (2019-07 -> blocked!)
    sm_path = tmp_path / "split_map.parquet"
    pq.write_table(
        pa.Table.from_pydict({"case_id": [1, 2, 3], "internal_subsplit": ["TRAIN_FIT", "TRAIN_FIT", "TRAIN_FIT"]}),
        sm_path,
    )

    shards = {
        "base": [
            _write_table_with_schema(
                tmp_path / "base.parquet",
                "base",
                [
                    {"case_id": 1, "date_decision": "2019-06-01", "MONTH": 201906, "WEEK_NUM": 22, "target": 0},
                    {"case_id": 2, "date_decision": "2019-06-01", "MONTH": 201906, "WEEK_NUM": 22, "target": 1},
                    {"case_id": 3, "date_decision": "2019-07-01", "MONTH": 201907, "WEEK_NUM": 26, "target": 0},
                ],
            )
        ],
        "static_0": [
            _write_table_with_schema(
                tmp_path / "static_0.parquet",
                "static_0",
                [
                    {"case_id": 1, "credamount_770A": 50000.0, "annuity_780A": 5000.0, "pmtnum_254L": 12.0, "cardtype_51L": "INSTANT", "credtype_322L": "COL", "twobodfilling_608L": "BO", "inittransactioncode_186L": "POS"},
                    {"case_id": 2, "credamount_770A": 40000.0, "annuity_780A": 4000.0, "pmtnum_254L": 12.0, "cardtype_51L": "INSTANT", "credtype_322L": "CAL", "twobodfilling_608L": "FO", "inittransactioncode_186L": "CASH"},
                    {"case_id": 3, "credamount_770A": 30000.0, "annuity_780A": 3000.0, "pmtnum_254L": 12.0, "cardtype_51L": "INSTANT", "credtype_322L": "COL", "twobodfilling_608L": "BO", "inittransactioncode_186L": "POS"},
                ],
            )
        ],
        "person_1": [
            _write_table_with_schema(
                tmp_path / "person_1.parquet",
                "person_1",
                [
                    {"case_id": 1, "num_group1": 0, "mainoccupationinc_384A": 50000.0, "birth_259D": "1990-01-01", "empl_employedfrom_271D": "2019-06-05", "incometype_1044T": "SALARIED_GOVT", "education_927M": "E1", "familystate_447L": "MARRIED", "empl_employedtotal_800L": "MORE_FIVE", "empl_industry_691L": "IT", "language1_981M": "EN"},
                    {"case_id": 2, "num_group1": 0, "mainoccupationinc_384A": 500.0, "birth_259D": "2019-06-10", "empl_employedfrom_271D": "2015-01-01", "incometype_1044T": "EMPLOYED", "education_927M": "E1", "familystate_447L": "SINGLE", "empl_employedtotal_800L": "MORE_FIVE"},
                    {"case_id": 3, "num_group1": 0, "mainoccupationinc_384A": 30000.0, "birth_259D": "1985-05-01", "empl_employedfrom_271D": "2018-01-01", "incometype_1044T": "EMPLOYED", "education_927M": "E2", "familystate_447L": "SINGLE", "empl_employedtotal_800L": "LESS_ONE"},
                ],
            )
        ],
        "applprev_1": [
            _write_table_with_schema(
                tmp_path / "applprev_1.parquet",
                "applprev_1",
                [
                    # case 1 row 0: created 2019-06-10 (+9d -> kept in T0_D=2019-06-15 with dist=5, dropped in T0=2019-06-01!)
                    {"case_id": 1, "num_group1": 0, "creationdate_885D": "2019-06-10", "approvaldate_319D": "2019-06-11", "dateactivated_425D": "2019-06-12", "annuity_853A": 1000.0, "credamount_590A": 10000.0, "outstandingdebt_522A": 12000.0, "currdebt_94A": 12000.0, "maxdpdtolerance_577P": 5.0, "actualdpd_943P": 0.0, "status_219L": "A"},
                    # case 1 row 1: created 2019-06-15 (== T0_D -> DROPPED in BOTH!)
                    {"case_id": 1, "num_group1": 1, "creationdate_885D": "2019-06-15", "annuity_853A": 9999.0, "credamount_590A": 99999.0, "outstandingdebt_522A": 99999.0, "status_219L": "T"},
                ],
            )
        ],
        "static_cb_0": [
            _write_table_with_schema(
                tmp_path / "static_cb_0.parquet",
                "static_cb_0",
                [
                    {"case_id": 1, "responsedate_1012D": "2019-06-15", "days30_165L": 2.0, "days180_256L": 4.0, "numberofqueries_373L": 8.0, "riskassesment_940T": 5.0, "fortoday_1092L": 1.0},
                ],
            )
        ],
        "credit_bureau_a_1": [
            _write_table_with_schema(
                tmp_path / "cba1.parquet",
                "credit_bureau_a_1",
                [
                    {"case_id": 1, "num_group1": 0, "dateofcredstart_739D": "2019-06-05", "monthlyinstlamount_332A": 2500.0, "totaloutstanddebtvalue_39A": 20000.0, "credlmt_935A": 40000.0, "numberofoverdueinstls_725L": 1.0},
                    # case 3: dirty future repayment date 2097-01-01 MUST be blocked!
                    {"case_id": 3, "num_group1": 0, "dateofcredstart_181D": "2018-01-01", "dateofrealrepmt_138D": "2097-01-01", "credlmt_230A": 99999.0, "dpdmax_757P": 999.0},
                ],
            )
        ],
        "credit_bureau_b_1": [
            _write_table_with_schema(
                tmp_path / "cbb1.parquet",
                "credit_bureau_b_1",
                [{"case_id": 1, "num_group1": 0, "contractdate_551D": "2019-05-01", "dpdmax_851P": 10.0, "debtvalue_227A": 5000.0}],
            )
        ],
        "credit_bureau_a_2": [
            _write_table_with_schema(
                tmp_path / "cba2.parquet",
                "credit_bureau_a_2",
                [
                    # case 1: 2019-05 (< m0=2019-06 -> KEEP), 2019-06 (== m0 -> DROP), 2019-07 (m0+1 -> DROP)
                    {"case_id": 1, "num_group1": 0, "num_group2": 0, "pmts_year_1139T": 2019.0, "pmts_month_158T": 5.0, "pmts_dpd_1073P": 0.0, "pmts_overdue_1140A": 0.0},
                    {"case_id": 1, "num_group1": 0, "num_group2": 1, "pmts_year_1139T": 2019.0, "pmts_month_158T": 6.0, "pmts_dpd_1073P": 999.0, "pmts_overdue_1140A": 999.0},
                    {"case_id": 1, "num_group1": 0, "num_group2": 2, "pmts_year_1139T": 2019.0, "pmts_month_158T": 7.0, "pmts_dpd_1073P": 888.0, "pmts_overdue_1140A": 888.0},
                ],
            )
        ],
    }

    # Stub FREL p2_depth2 & EREL e08_static parquets
    p2_path = tmp_path / "p2_depth2.parquet"
    p2_cols = {
        "case_id": [1, 2, 3],
        "cba2_pmts_dpd_1073P_parent_max_max": [0.0, None, None],
        "cba2_pmts_dpd_1073P_parent_mean_mean": [0.0, None, None],
        "cba2_pmts_dpd_1073P_parent_mean_std": [0.0, None, None],
        "cba2_pmts_overdue_1140A_parent_max_max": [0.0, None, None],
        "cba2_pmts_overdue_1140A_parent_mean_mean": [0.0, None, None],
        "cba2_pmts_overdue_1140A_parent_mean_std": [0.0, None, None],
        "cba2_collater_typofvalofguarant_298M_parent_distinct_mean": [1.0, None, None],
        "cba2_collaterals_typeofguarante_669M_parent_distinct_mean": [1.0, None, None],
        "cba2_subjectroles_name_838M_parent_distinct_mean": [1.0, None, None],
        "cbb2_observed_parent_count": [0.0, 0.0, 0.0],
        "cbb2_mean_child_rows_per_parent": [0.0, 0.0, 0.0],
        "cbb2_pmts_dpdvalue_108P_parent_max_max": [None, None, None],
        "cbb2_pmts_dpdvalue_108P_parent_mean_mean": [None, None, None],
        "cbb2_pmts_dpdvalue_108P_parent_mean_std": [None, None, None],
        "cbb2_pmts_pmtsoverdue_635A_parent_max_max": [None, None, None],
        "cbb2_pmts_pmtsoverdue_635A_parent_mean_mean": [None, None, None],
        "cbb2_pmts_pmtsoverdue_635A_parent_mean_std": [None, None, None],
        "cba2_pmts_dpd_303P_parent_max_max": [None, None, None],
        "cba2_pmts_dpd_303P_parent_mean_mean": [None, None, None],
        "cba2_pmts_dpd_303P_parent_mean_std": [None, None, None],
        "cba2_pmts_overdue_1152A_parent_max_max": [None, None, None],
        "cba2_pmts_overdue_1152A_parent_mean_mean": [None, None, None],
        "cba2_pmts_overdue_1152A_parent_mean_std": [None, None, None],
        "cba2_collater_typofvalofguarant_407M_parent_distinct_mean": [None, None, None],
        "cba2_collaterals_typeofguarante_359M_parent_distinct_mean": [None, None, None],
        "cba2_subjectroles_name_541M_parent_distinct_mean": [None, None, None],
    }
    pq.write_table(pa.Table.from_pydict(p2_cols), p2_path)

    e08_path = tmp_path / "e08_static.parquet"
    pq.write_table(
        pa.Table.from_pydict(
            {
                "case_id": [1, 2, 3],
                "e08_static_cls_dpd_6m_max": [None, None, None],
                "e08_static_debt_weighted_dpd": [0.0, None, None],
                "e08_static_recent6m_dpd_contract_ratio": [0.0, None, None],
            }
        ),
        e08_path,
    )

    con = duckdb.connect()
    try:
        df, audit = materialize_exp027_union_for_split(
            con,
            split_name="TRAIN_FIT",
            split_map_path=sm_path,
            p2_depth2_parquet=p2_path,
            e08_static_parquet=e08_path,
            expected_split_map_sha256=None,
            expected_cohort_counts={"TRAIN_FIT": 3},
            shard_overrides=shards,
            n_cba2_partitions=2,
        )
    finally:
        con.close()

    assert audit["passed"] is True
    assert audit["odt_batch_vs_single_max_diff"] == 0.0
    assert list(df.columns) == list(get_union_exp027_parquet_columns())
    assert len(df) == 3

    r1 = df.set_index("case_id").loc[1]
    r2 = df.set_index("case_id").loc[2]
    r3 = df.set_index("case_id").loc[3]

    # Case 1: +14d vs 0d synchronization checks
    assert float(r1["d01_applprev_record_count"]) == 1.0          # 2019-06-10 kept (< 2019-06-15), 2019-06-15 dropped
    assert float(r1[f"d01_applprev_record_count{T0_SUFFIX}"]) == 0.0  # 2019-06-10 dropped (< 2019-06-01)
    assert float(r1["ap_recency_days_t0d"]) == 5.0                 # DATEDIFF('2019-06-10', '2019-06-15') == +5!
    assert float(r1["p1_empl_tenure_t0d"]) == 10.0                 # DATEDIFF('2019-06-05', '2019-06-15') == +10!
    assert pd.isna(r1[f"p1_empl_tenure_t0d{T0_SUFFIX}"])           # dropped at offset=0
    assert float(r1["cba_act_cnt_t0d"]) == 1.0
    assert float(r1["cba_act_numovdinstl_725_max_t0d"]) == 1.0
    assert float(r1["cba2_act_dpd_3m_max"]) == 0.0                 # 2019-06 (999) and 2019-07 (888) blocked!
    # Shared ODTs computed cleanly
    assert float(r1["debt_service_ratio"]) == pytest.approx(0.1, abs=1e-6)
    assert float(r1["total_monthly_obligations_to_income_t0d"]) == pytest.approx((5000.0 + 2500.0) / 50000.0, abs=1e-6)
    assert float(r1["ratio_internal_total_debt_to_income_t0d"]) == pytest.approx((12000.0 + 50000.0) / 600000.0, abs=1e-6)

    # Case 2: future DOB blocked (NULL) & income=500 (< 1000) sets all 5 income ODTs to NULL
    assert pd.isna(r2["applicant_age"])
    assert pd.isna(r2["debt_service_ratio"])
    assert pd.isna(r2["credit_to_income_ratio"])
    assert pd.isna(r2["net_income_after_req_annuity"])
    assert pd.isna(r2["ratio_internal_total_debt_to_income_t0d"])
    assert pd.isna(r2["total_monthly_obligations_to_income_t0d"])

    # Case 3: dirty 2097 repayment date blocked from RES-G3 closed features
    assert float(r3["cba_closed_limit_observed_count"]) == 0.0
    assert pd.isna(r3["cba_cls_dpdmax_757P_max_t0d"])

    # Feature Group Stats covers all 253 features on TRAIN_FIT
    stats = compute_feature_group_stats_train_fit(df, pd.Series(["2019-06-01", "2019-06-01", "2019-07-01"]))
    assert stats["test_rows"] == 0
    assert stats["n_features"] == 253
    assert set(stats["features"].keys()) == set(c.name for c in (E27_D_CONTRACTS + E27_RES_ONLY_CONTRACTS))


def test_synthetic_end_to_end_kaggle_runner_and_local_verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Smoke-test all 6 DEC-EXP-027 LightGBM models + ModelBundle 6-hash lock + What-If + TreeSHAP + local verifier."""
    import hashlib
    import importlib.util
    import json
    import sys

    from credit_risk.features.on_demand import ODT_EXTENDED_6, compute_whatif_odts_batch
    from credit_risk.features.pit_v2_contract import CONTRACTS_V2_BY_NAME, compute_contract_v2_sha256

    repo_root = Path(__file__).resolve().parents[3]
    runner_path = repo_root / "scripts" / "experiments" / "kaggle_exp027_pit_v2_ablation.py"
    verifier_path = repo_root / "scripts" / "exp027_verify_kaggle_outputs.py"

    def _load_mod(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    runner = _load_mod("_e27_runner_smoke", runner_path)
    verifier = _load_mod("_e27_verifier_smoke", verifier_path)

    rng = np.random.default_rng(2027)
    union_cols = list(get_union_exp027_parquet_columns())
    cat_cols = sorted(c.name for c in E27_D_CONTRACTS if c.dtype == "category")
    vocab = {c: ["A", "B", "C"] for c in cat_cols}

    ds_dir = tmp_path / "ds_pkg"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "categorical_vocabulary_exp027.json").write_text(json.dumps(vocab), encoding="utf-8")

    def _make_split(n: int, id_offset: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        data: dict[str, Any] = {"case_id": np.arange(id_offset, id_offset + n, dtype=np.int64)}
        for col in union_cols[1:]:
            base = col.removesuffix(T0_SUFFIX)
            spec = CONTRACTS_V2_BY_NAME[base]
            if spec.dtype == "category":
                data[col] = rng.choice(["A", "B", "C"], size=n).astype(object)
            else:
                data[col] = rng.uniform(10.0, 500.0, size=n).astype(np.float32)
        # Positive valid What-If base columns matching realistic scale
        data["requested_credit_amount"] = rng.uniform(10_000.0, 100_000.0, size=n).astype(np.float32)
        data["requested_annuity"] = (data["requested_credit_amount"] * rng.uniform(0.05, 0.12, size=n)).astype(np.float32)
        data["main_monthly_income"] = rng.uniform(20_000.0, 120_000.0, size=n).astype(np.float32)
        data["static_pmtnum_254L"] = rng.choice([12.0, 24.0, 36.0], size=n).astype(np.float32)
        data["ap_outdebt_sum_t0d"] = rng.uniform(0.0, 30_000.0, size=n).astype(np.float32)
        data["cba_act_instl_sum_t0d"] = rng.uniform(0.0, 5_000.0, size=n).astype(np.float32)
        df = pd.DataFrame(data)
        odt = compute_whatif_odts_batch(df, feature_subset=ODT_EXTENDED_6)
        for oc in ODT_EXTENDED_6:
            df[oc] = odt[oc]
        # Monotone-aligned synthetic binary target (strong DSR signal across 253 features)
        dsr_arr = df["debt_service_ratio"].to_numpy(dtype=np.float64)
        logit = -2.0 + 35.0 * (dsr_arr - float(np.median(dsr_arr)))
        prob = 1.0 / (1.0 + np.exp(-logit))
        y = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.int32)
        if y.sum() < 15:
            y[:15] = 1
        if (y == 0).sum() < 15:
            y[-15:] = 0
        y_df = pd.DataFrame({"case_id": df["case_id"], "target": y, "date_decision": pd.to_datetime("2019-06-01")})
        return df[union_cols], y_df

    for stem, n, off in (("train_fit", 300, 1), ("train_stop", 150, 1000), ("validation", 120, 2000)):
        x_df, y_df = _make_split(n, off)
        x_df.to_parquet(ds_dir / f"X_{stem}_exp027.parquet", index=False)
        y_df.to_parquet(ds_dir / f"y_{stem}_exp027.parquet", index=False)
        if stem == "validation":
            pd.DataFrame(
                {"case_id": y_df["case_id"], "raw_pd": np.full(n, 0.05), "calibrated_pd": np.linspace(0.01, 0.25, n)}
            ).to_parquet(ds_dir / "ref_m0_predictions_validation.parquet", index=False)

    files_meta = {}
    for fp in sorted(ds_dir.iterdir()):
        if fp.is_file():
            files_meta[fp.name] = {"sha256": hashlib.sha256(fp.read_bytes()).hexdigest(), "bytes": fp.stat().st_size}
    ds_manifest = {
        "schema_version": "DEC-EXP-027-dataset-v1",
        "dec_id": "DEC-EXP-027",
        "test_rows": 0,
        "hashes": {
            "source_lock_sha256": "deadbeef" * 8,
            "feature_stats_sha256": "cafebabe" * 8,
            "vocab_sha256": files_meta["categorical_vocabulary_exp027.json"]["sha256"],
            "contract_v2_sha256": compute_contract_v2_sha256(),
        },
        "files": files_meta,
    }
    (ds_dir / "dataset_manifest.json").write_text(json.dumps(ds_manifest), encoding="utf-8")

    # Fast synthetic LightGBM hyperparams (monkeypatched ONLY inside this test)
    monkeypatch.setitem(runner.LGBM_PARAMS, "n_estimators", 20)
    monkeypatch.setitem(runner.LGBM_PARAMS, "num_leaves", 7)
    monkeypatch.setitem(runner.LGBM_PARAMS, "min_child_samples", 10)
    monkeypatch.setitem(runner.LGBM_PARAMS, "reg_alpha", 0.1)

    out_dir = tmp_path / "kaggle_out"
    monkeypatch.setattr(sys, "argv", ["kaggle_exp027_pit_v2_ablation.py", "--dataset-dir", str(ds_dir), "--output-dir", str(out_dir)])
    assert runner.main() == 0

    rep = verifier.verify_kaggle_outputs(out_dir, ds_dir, tmp_path / "local_ver.json", shap_sample_n=30)
    assert rep["all_passed"] is True, f"Local verifier failed: {json.dumps(rep, indent=2)}"
    assert rep["ac10_gate_ok"] is True
    assert rep["test_rows"] == 0
    assert set(rep["models"].keys()) == {"E27-A", "E27-B0", "E27-B", "E27-C", "E27-D", "E27-D-RES"}
    for cfg_id, m in rep["models"].items():
        assert m["hash_lock_ok"] is True, cfg_id
        assert m["parity_ok"] is True, cfg_id
        assert m["shap_ok"] is True, cfg_id
        assert m["mono_ok"] is True, cfg_id
        assert m["worst_whatif_viol_rate"] == 0.0, cfg_id
        assert m["total_adverse_flips"] == 0, cfg_id

    # R2-A: Holm-Bonferroni MUST keep m=6 pre-registered family even when M5 reference is absent (p_value=1.0)
    ablation = json.loads((out_dir / "ablation_metrics.json").read_text(encoding="utf-8"))
    assert len(ablation["holm_bonferroni"]) == 6
    assert ablation["delong_paired"]["E27_D_vs_M5"]["status"] == "MISSING_REF_CONSERVATIVE_P1"
    assert ablation["delong_paired"]["E27_D_vs_M5"]["p_value"] == 1.0
    holm_6 = runner.holm_bonferroni({"p1": 0.009, "p2": 0.5, "p3": 0.5, "p4": 0.5, "p5": 0.5, "p6": 1.0})
    assert holm_6["p1"]["p_adj"] == pytest.approx(0.054, abs=1e-9)
    assert holm_6["p1"]["reject_alpha_0_05"] is False

    # R3: E27-B (+14d) and E27-B0 (0d) MUST have distinct profile_signature_sha256
    p_b = get_feature_profile_v2("e27_b_68")
    p_b0 = get_feature_profile_v2("e27_b0_68")
    assert p_b.columns_sha256 == p_b0.columns_sha256
    assert p_b.profile_signature_sha256 != p_b0.profile_signature_sha256

    # R4-A: E27-B0 offset scope explicitly documented as 39 event-time columns (static_cb_0 unmasked)
    from credit_risk.features.pit_v2_contract import get_e27_model_specs
    assert "39 date-sensitive columns" in get_e27_model_specs()["E27-B0"]["offset_scope"]

    # R1 negative test: extreme drift on p1_empl_tenure_t0d (> 0.25) MUST flip ac10_gate_ok & all_passed to False
    x_val_path = ds_dir / "X_validation_exp027.parquet"
    x_val_drifted = pd.read_parquet(x_val_path)
    x_val_drifted["p1_empl_tenure_t0d"] = np.float32(99999.0)
    x_val_drifted.to_parquet(x_val_path, index=False)
    rep_drift = verifier.verify_kaggle_outputs(out_dir, ds_dir, tmp_path / "local_ver_drift.json", shap_sample_n=30)
    assert rep_drift["ac10_gate_ok"] is False
    assert rep_drift["all_passed"] is False
    assert rep_drift["ac10_drift_audit_local"]["p1_empl_tenure_t0d"]["psi_train_fit_to_val"] > 0.25


