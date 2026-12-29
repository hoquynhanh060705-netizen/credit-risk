"""Unit, synthetic end-to-end, vocabulary, cache invalidation, and reproducibility tests for Phase 2 P1.3."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from credit_risk.features.builders import (
    TABULAR_FEATURE_GROUPS,
    CohortBuildContext,
    build_tabular_group,
    compute_pit_policy_hash,
    compute_tabular_formula_hash,
)
from credit_risk.features.cache import (
    _arrow_dict_type,
    audit_split_categories,
    build_cached_split_matrices,
    fit_split_vocabulary,
    verify_cached_matrix,
)
from credit_risk.features.depth2_e08 import P2_28_FEATURES, build_p2_depth2_cohort, compute_p2_formula_hash
from credit_risk.features.manifest import (
    atomic_publish_directory,
    compute_file_sha256,
    rollback_release_pointer,
    verify_cohort_manifest,
    write_cohort_manifest,
)
from credit_risk.features.views import create_profile_feature_view


def _write_pq(path: Path, sql: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    duckdb.sql(f"COPY ({sql}) TO '{path.as_posix()}' (FORMAT PARQUET)")
    return path


def _make_synthetic_raw_sources(tmp_path: Path) -> tuple[Path, dict[str, list[Path]], dict[str, int]]:
    q_tok = "QUARANTINED_" + "INTERNAL_TEST"
    split_map = _write_pq(
        tmp_path / "split_map.parquet",
        "SELECT * FROM (VALUES "
        "(1, 'TRAIN_FIT'), (2, 'TRAIN_FIT'), (3, 'TRAIN_STOP'), (4, 'VALIDATION'), "
        f"(5, '{q_tok}')"
        ") t(case_id, internal_subsplit)",
    )
    cohorts = {"TRAIN_FIT": 2, "TRAIN_STOP": 1, "VALIDATION": 1}

    base = _write_pq(
        tmp_path / "base.parquet",
        "SELECT * FROM (VALUES "
        "(1, '2020-02-01', 202002, 5, 0), "
        "(2, '2020-02-01', 202002, 5, 1), "
        "(3, '2020-02-01', 202002, 5, 0), "
        "(4, '2020-02-01', 202002, 5, 1), "
        "(5, '2020-06-01', 202006, 20, 1)"
        ") t(case_id, date_decision, MONTH, WEEK_NUM, target)",
    )
    applprev = _write_pq(
        tmp_path / "applprev_1.parquet",
        "SELECT * FROM (VALUES "
        "(1, 0, '2020-01-15', 100.0, 1000.0, 200.0, 0.0), "   # within 30d & < T0
        "(1, 1, '2020-02-01', 999.0, 9999.0, 999.0, 99.0), "  # = T0 -> MUST exclude
        "(3, 0, '2019-01-01', 50.0,  500.0,  0.0,   0.0), "   # >30d ago & < T0
        "(5, 0, '2020-05-01', 777.0, 7777.0, 777.0, 77.0)"    # TEST row
        ") t(case_id, num_group1, creationdate_885D, annuity_853A, credamount_590A, currdebt_94A, actualdpd_943P)",
    )
    # Note: static_0 has CONFIRMED4 column applications30d_658L in raw Parquet, which MUST NOT appear in d07
    static_0 = _write_pq(
        tmp_path / "static_0.parquet",
        "SELECT * FROM (VALUES "
        "(1, 5000.0, 1000.0, 2.0, 0.0, 20000.0, 1000.0, 'CARD_A', 'CAL', 'FO', 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1500.0, 3000.0, 99.0), "
        "(2, 0.0,    0.0,    0.0, 1.0, 10000.0, 500.0,  'CARD_B', 'REL', 'FO', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,    0.0,    88.0), "
        "(3, 200.0,  100.0,  1.0, 0.0, 15000.0, 750.0,  'CARD_A', 'CAL', 'FO', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 500.0,  500.0,  77.0), "
        "(4, 300.0,  150.0,  1.0, 0.0, 12000.0, 600.0,  'CARD_UNSEEN', 'CAL', 'FO', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 400.0, 400.0, 66.0)"
        ") t(case_id, totaldebt_9A, currdebt_22A, numactivecreds_622L, lastdependentsnum_448L, credamount_770A, annuity_780A, "
        "cardtype_51L, credtype_322L, twobodfilling_608L, isbidproductrequest_292L, equalitydataagreement_891L, equalityempfrom_62L, "
        "applicationcnt_361L, applicationscnt_1086L, applicationscnt_464L, applicationscnt_629L, applicationscnt_867L, homephncnt_628L, "
        "mobilephncnt_593L, maxannuity_159A, maxdebt4_972A, applications30d_658L)",
    )
    static_cb = _write_pq(
        tmp_path / "static_cb_0.parquet",
        "SELECT * FROM (VALUES (1, 4.0, 1.0, '2'), (2, 0.0, 0.0, '1'), (3, 2.0, 0.0, NULL)) "
        "t(case_id, numberofqueries_373L, days30_165L, riskassesment_940T)",
    )
    # Note: case 4 has unseen maritalst & income_source_type in VALIDATION
    person_1 = _write_pq(
        tmp_path / "person_1.parquet",
        "SELECT * FROM (VALUES "
        "(1, 0, '1990-01-01', 'M', 'HIGH', 'MARRIED', NULL, 0.0, 'EMP', 4000.0, 'MORE_5', 'EMPL', 'CLIENT', true, false), "
        "(2, 0, '1985-01-01', 'F', 'UNI',  'SINGLE',  NULL, 1.0, 'PEN', 2000.0, 'LESS_1', 'EMPL', 'CLIENT', false, false), "
        "(3, 0, '1992-01-01', 'M', 'HIGH', 'SINGLE',  NULL, 0.0, 'EMP', 3000.0, 'MORE_5', 'EMPL', 'CLIENT', false, false), "
        "(4, 0, '1988-01-01', 'F', 'UNI',  'UNSEEN_M', NULL, 0.0, 'UNSEEN_INC', 3500.0, 'MORE_5', 'EMPL', 'CLIENT', false, false)"
        ") t(case_id, num_group1, birth_259D, gender_992L, education_927M, familystate_447L, maritalst_703L, childnum_185L, "
        "incometype_1044T, mainoccupationinc_384A, empl_employedtotal_800L, role_1084L, relationshiptoclient_415T, isreference_387L, remitter_829L)",
    )
    cbb1 = _write_pq(
        tmp_path / "credit_bureau_b_1.parquet",
        "SELECT * FROM (VALUES "
        "(1, 0, '2019-05-01', 1000.0, 500.0, NULL, 200.0, 0.0, 100.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 'ACT', 'CASH'), "
        "(2, 0, NULL,         9999.0, 999.0, NULL, 999.0, 0.0, 0.0,   0.0, 0.0,  0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 'ACT', 'CASH')"
        ") t(case_id, num_group1, contractdate_551D, amount_1115A, credlmt_1052A, credlmt_228A, debtvalue_227A, debtpastduevalue_732A, "
        "residualamount_3940956A, residualamount_127A, instlamount_892A, installmentamount_644A, totalamount_503A, totalamount_881A, "
        "overdueamountmax_950A, credquantity_1099L, credquantity_984L, contractst_516M, purposeofcred_722M)",
    )
    # Dual-slot Bureau A test inside P1.3A: case 1 row 0 has closed_start < T0, closed_repay >= T0 -> cls_present=True (record_count=1) while cls_ok=False!
    cba1 = _write_pq(
        tmp_path / "credit_bureau_a_1.parquet",
        "SELECT * FROM (VALUES "
        "(1, 0, NULL::VARCHAR, '2018-01-01', '2020-03-01', NULL::DOUBLE, 999.0, NULL::DOUBLE, 999.0, NULL::DOUBLE, 999.0, NULL::DOUBLE, 999.0, NULL::DOUBLE, 50.0, NULL::VARCHAR, 'CLS', NULL::VARCHAR, 'CAR'), "
        "(2, 0, '2019-06-01',  NULL::VARCHAR, NULL::VARCHAR, 2000.0, NULL::DOUBLE, 1000.0, NULL::DOUBLE, 500.0, NULL::DOUBLE, 0.0, NULL::DOUBLE, 100.0, NULL::DOUBLE, 'ACT', NULL::VARCHAR, 'CASH', NULL::VARCHAR)"
        ") t(case_id, num_group1, dateofcredstart_739D, dateofcredstart_181D, dateofrealrepmt_138D, "
        "credlmt_935A, credlmt_230A, totalamount_996A, totalamount_6A, totaloutstanddebtvalue_39A, totaloutstanddebtvalue_668A, "
        "totaldebtoverduevalue_178A, totaldebtoverduevalue_718A, monthlyinstlamount_332A, monthlyinstlamount_674A, "
        "contractst_545M, contractst_964M, purposeofcred_426M, purposeofcred_874M)",
    )
    debit = _write_pq(
        tmp_path / "debitcard_1.parquet",
        "SELECT * FROM (VALUES (1, 0, '2019-01-01', 600.0, 200.0, 1200.0), (2, 0, '2020-02-01', 999.0, 999.0, 999.0)) "
        "t(case_id, num_group1, openingdate_857D, last180dayaveragebalance_704A, last30dayturnover_651A, last180dayturnover_1134A)",
    )
    deposit = _write_pq(
        tmp_path / "deposit_1.parquet",
        "SELECT * FROM (VALUES (1, 0, '2019-02-01', 3000.0), (3, 0, NULL, 8888.0)) t(case_id, num_group1, openingdate_313D, amount_416A)",
    )
    cba2 = _write_pq(
        tmp_path / "credit_bureau_a_2.parquet",
        "SELECT * FROM (VALUES "
        "(1, 0, 0, 2020, 1, 5.0, 10.0, 'G', 'T', 'R', NULL::BIGINT, NULL::BIGINT, NULL::DOUBLE, NULL::DOUBLE, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR), "
        "(1, 0, 1, 2020, 2, 99.0, 99.0, 'G', 'T', 'R', NULL::BIGINT, NULL::BIGINT, NULL::DOUBLE, NULL::DOUBLE, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR)"
        ") t(case_id, num_group1, num_group2, pmts_year_1139T, pmts_month_158T, pmts_dpd_1073P, pmts_overdue_1140A, "
        "collater_typofvalofguarant_298M, collaterals_typeofguarante_669M, subjectroles_name_838M, "
        "pmts_year_507T, pmts_month_706T, pmts_dpd_303P, pmts_overdue_1152A, "
        "collater_typofvalofguarant_407M, collaterals_typeofguarante_359M, subjectroles_name_541M)",
    )
    cbb2 = _write_pq(
        tmp_path / "credit_bureau_b_2.parquet",
        "SELECT * FROM (VALUES (1, 0, 0, '2020-01-15', 2.0, 0.0), (1, 0, 1, '2020-02-01', 99.0, 99.0)) "
        "t(case_id, num_group1, num_group2, pmts_date_1107D, pmts_dpdvalue_108P, pmts_pmtsoverdue_635A)",
    )
    overrides = {
        "base": [base],
        "applprev_1": [applprev],
        "static_0": [static_0],
        "static_cb_0": [static_cb],
        "person_1": [person_1],
        "credit_bureau_b_1": [cbb1],
        "credit_bureau_a_1": [cba1],
        "debitcard_1": [debit],
        "deposit_1": [deposit],
        "credit_bureau_a_2": [cba2],
        "credit_bureau_b_2": [cbb2],
    }
    return split_map, overrides, cohorts


def _build_full_synthetic_cohort(tmp_path: Path, tag: str) -> tuple[Path, Path, Path, dict[str, list[Path]], dict[str, int]]:
    split_map, overrides, cohorts = _make_synthetic_raw_sources(tmp_path / f"src_{tag}")
    data_lock = tmp_path / f"DATA_LOCK_{tag}.json"
    data_lock.write_text(json.dumps({"release": f"syn_{tag}", "split_map": split_map.name}), encoding="utf-8")
    cohort_dir = tmp_path / f"cohort_{tag}"
    ctx = CohortBuildContext(
        split_map_path=split_map,
        expected_split_map_sha256=None,
        expected_cohort_counts=cohorts,
        data_lock_path=data_lock,
        shard_overrides=overrides,
    )
    con = duckdb.connect()
    diags: dict[str, object] = {}
    try:
        for grp in TABULAR_FEATURE_GROUPS:
            diags[grp] = build_tabular_group(con, grp, ctx, cohort_dir)
        diags["p2_depth2"] = build_p2_depth2_cohort(con, ctx, cohort_dir / "p2_depth2.parquet", n_partitions=2, verify_pit=True)
    finally:
        con.close()

    write_cohort_manifest(
        cohort_dir,
        release_id=f"FREL_SYN_{tag}",
        source_lock_sha256=compute_file_sha256(data_lock),
        split_map_sha256=compute_file_sha256(split_map),
        pit_policy_hash=compute_pit_policy_hash(),
        tabular_formula_hash=compute_tabular_formula_hash(),
        p2_formula_hash=compute_p2_formula_hash(),
        included_groups=[*TABULAR_FEATURE_GROUPS, "p2_depth2"],
        expected_rows=4,
        diagnostics=diags,
    )
    return cohort_dir, split_map, data_lock, overrides, cohorts


def test_p1_3a_b_c_end_to_end_pit_strictness_and_vocab(tmp_path: Path) -> None:
    cohort_dir, split_map, data_lock, overrides, cohorts = _build_full_synthetic_cohort(tmp_path, "a")

    # Zero TEST rows, zero target columns, categorical stored as string in cohort tables
    d05 = pq.read_table(cohort_dir / "d05_bureau_a.parquet").to_pydict()
    # Case 1 closed row has cls_present=True (record_count=1) while cls_ok=False (closed max must be None, NOT 999)
    idx1 = d05["case_id"].index(1)
    assert d05["cba_record_count"][idx1] == 1
    assert d05["cba_closed_credit_limit_max"][idx1] is None
    assert "target" not in d05

    # d07 excludes CONFIRMED4 and computes pit_applprev_applications_30d strictly < T0
    d07 = pq.read_table(cohort_dir / "d07_static_app.parquet").to_pydict()
    assert "static_client_applications_30d" not in d07
    assert d07["pit_applprev_applications_30d"][d07["case_id"].index(1)] == 1  # excludes T0=2020-02-01

    # d04 & d08 enforce NULL_EXCLUDED; tax_registry_c_1 never touched
    d04 = pq.read_table(cohort_dir / "d04_bureau_b.parquet").to_pydict()
    assert d04["cbb_record_count"][d04["case_id"].index(2)] == 0  # NULL contractdate excluded
    d08 = pq.read_table(cohort_dir / "d08_cashflow_liquidity.parquet").to_pydict()
    assert "has_tax_records" not in d08
    assert d08["deposit_record_count"][d08["case_id"].index(3)] == 0  # NULL openingdate excluded

    # P1.3B: p2_depth2 has 0 PIT violations (excl >= m0); e08_8 requires P1.4 extract_dir when called without it
    p2 = pq.read_table(cohort_dir / "p2_depth2.parquet").to_pydict()
    assert set(P2_28_FEATURES).issubset(set(p2))
    assert p2["cba2_pmts_dpd_1073P_parent_max_max"][p2["case_id"].index(1)] == 5.0
    assert p2["cbb2_pmts_dpdvalue_108P_parent_max_max"][p2["case_id"].index(1)] == 2.0

    con = duckdb.connect()
    try:
        with pytest.raises(ValueError, match="requires `extract_dir`"):
            create_profile_feature_view(
                con,
                profile_name="e08_8",
                cohort_dir=cohort_dir,
                split_map_path=split_map,
                expected_split_map_sha256=None,
                expected_cohort_counts=cohorts,
                require_split_map_sha256=False,
            )

        # P1.3C: Build cached split matrices for comp_106 and verify TRAIN_FIT-only vocab + unknown audit
        cache_root = tmp_path / "03_training_datasets"
        cache_dir = build_cached_split_matrices(
            con,
            profile_name="comp_106",
            cohort_dir=cohort_dir,
            split_map_path=split_map,
            output_root=cache_root,
            data_lock_path=data_lock,
            expected_split_map_sha256=None,
            expected_cohort_counts=cohorts,
            require_split_map_sha256=False,
            shard_overrides=overrides,
        )
        manifest = verify_cached_matrix(
            cache_dir,
            profile_name="comp_106",
            cohort_dir=cohort_dir,
            split_map_path=split_map,
            data_lock_path=data_lock,
            expected_split_map_sha256=None,
            expected_cohort_counts=cohorts,
            require_split_map_sha256=False,
        )
        assert manifest["rows"] == {"train_fit": 2, "train_stop": 1, "validation": 1}
        assert "UNSEEN_INC" in manifest["categorical_audit"]["validation"]["income_source_type"]["unknown_categories"]
        assert "CARD_UNSEEN" in manifest["categorical_audit"]["validation"]["static_card_type"]["unknown_categories"]

        # Unseen category in VALIDATION maps cleanly to NULL in cached dictionary column
        x_val = pq.read_table(cache_dir / "X_validation.parquet")
        assert x_val["static_card_type"].to_pylist() == [None]
        assert "target" not in x_val.column_names
    finally:
        con.close()


def test_p1_3c_dynamic_dictionary_index_dtype_when_cardinality_exceeds_127(tmp_path: Path) -> None:
    assert _arrow_dict_type(10) == pa.dictionary(pa.int8(), pa.string())
    assert _arrow_dict_type(127) == pa.dictionary(pa.int8(), pa.string())
    assert _arrow_dict_type(128) == pa.dictionary(pa.int16(), pa.string())
    assert _arrow_dict_type(40000) == pa.dictionary(pa.int32(), pa.string())

    con = duckdb.connect()
    try:
        con.execute("CREATE TEMP TABLE high_card AS SELECT 'cat_' || range AS col FROM range(200)")
        vocab, stats = fit_split_vocabulary(con, "high_card", ["col"])
        assert len(vocab["col"]) == 200
        assert stats["col"]["dictionary_index_type"] == "int16"
    finally:
        con.close()


def test_p1_3d_5hash_cache_invalidation_and_reproducibility_and_rollback(tmp_path: Path) -> None:
    cohort_a, split_map, data_lock, overrides, cohorts = _build_full_synthetic_cohort(tmp_path, "r1")
    cohort_b, _, _, _, _ = _build_full_synthetic_cohort(tmp_path, "r2")

    # 2-run deterministic payload SHA-256 identity
    ma = json.loads((cohort_a / "cohort_manifest.json").read_text(encoding="utf-8"))
    mb = json.loads((cohort_b / "cohort_manifest.json").read_text(encoding="utf-8"))
    assert ma["hashes"]["payload_digest_sha256"] == mb["hashes"]["payload_digest_sha256"]

    con = duckdb.connect()
    try:
        cache_dir = build_cached_split_matrices(
            con,
            profile_name="pit1_comp_124",
            cohort_dir=cohort_a,
            split_map_path=split_map,
            output_root=tmp_path / "cache",
            data_lock_path=data_lock,
            expected_split_map_sha256=None,
            expected_cohort_counts=cohorts,
            require_split_map_sha256=False,
            shard_overrides=overrides,
        )
        # Mutate each protected hash in matrix_manifest.json one by one -> MUST invalidate cache
        manifest_path = cache_dir / "matrix_manifest.json"
        orig_text = manifest_path.read_text(encoding="utf-8")
        for hash_field in (
            "source_lock_sha256",
            "profile_columns_sha256",
            "pit_policy_hash",
            "formula_hash",
            "categorical_vocabulary_sha256",
        ):
            mutated = json.loads(orig_text)
            mutated["hashes"][hash_field] = "deadbeef" * 8
            manifest_path.write_text(json.dumps(mutated), encoding="utf-8")
            with pytest.raises(ValueError, match="Cache invalidated"):
                verify_cached_matrix(
                    cache_dir,
                    profile_name="pit1_comp_124",
                    cohort_dir=cohort_a,
                    split_map_path=split_map,
                    data_lock_path=data_lock,
                    expected_split_map_sha256=None,
                    expected_cohort_counts=cohorts,
                    require_split_map_sha256=False,
                )
        manifest_path.write_text(orig_text, encoding="utf-8")

        # MAJ-P13-02: Modifying the live DATA_LOCK file on disk MUST invalidate view, cache verify, and cache rebuild
        orig_lock = data_lock.read_text(encoding="utf-8")
        data_lock.write_text(json.dumps({"release": "modified_source_release"}), encoding="utf-8")
        with pytest.raises(ValueError, match="Cohort lineage mismatch on 'source_lock_sha256'"):
            verify_cached_matrix(
                cache_dir,
                profile_name="pit1_comp_124",
                cohort_dir=cohort_a,
                split_map_path=split_map,
                data_lock_path=data_lock,
                expected_split_map_sha256=None,
                expected_cohort_counts=cohorts,
                require_split_map_sha256=False,
            )
        with pytest.raises(ValueError, match="Cohort lineage mismatch on 'source_lock_sha256'"):
            create_profile_feature_view(
                con,
                profile_name="comp_106",
                cohort_dir=cohort_a,
                split_map_path=split_map,
                data_lock_path=data_lock,
                expected_split_map_sha256=None,
                expected_cohort_counts=cohorts,
                require_split_map_sha256=False,
            )
        with pytest.raises(ValueError, match="Cohort lineage mismatch on 'source_lock_sha256'"):
            build_cached_split_matrices(
                con,
                profile_name="pit1_comp_124",
                cohort_dir=cohort_a,
                split_map_path=split_map,
                output_root=tmp_path / "cache",
                data_lock_path=data_lock,
                expected_split_map_sha256=None,
                expected_cohort_counts=cohorts,
                require_split_map_sha256=False,
                shard_overrides=overrides,
            )
        data_lock.write_text(orig_lock, encoding="utf-8")
    finally:
        con.close()

    # Rollback pointer & atomic publish sanity
    ptr = rollback_release_pointer(tmp_path / "active.json", cohort_a)
    assert json.loads(ptr.read_text(encoding="utf-8"))["active_release_id"] == cohort_a.name
    existing_stage = tmp_path / "existing_stage"
    existing_stage.mkdir()
    with pytest.raises(FileExistsError):
        atomic_publish_directory(existing_stage, cohort_b, allow_replace=False)


def test_p1_3d_narrow_p2_stddev_tolerance_positive_and_negative() -> None:
    """MAJ-P13-01: Verify narrow STDDEV_POP tolerance accepts <= max(1 ULP f32, eps*mean) and rejects larger/other diffs."""
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "p1_3_materialize_and_verify.py"
    spec = importlib.util.spec_from_file_location("p1_3_mat_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cols = [
        "cba2_pmts_overdue_1152A_parent_mean_mean",
        "cba2_pmts_overdue_1152A_parent_mean_std",
        "cba2_pmts_overdue_1152A_parent_max_max",
    ]
    dtypes = {c: "float32" for c in cols}
    con = duckdb.connect()
    try:
        # Case 1: STDDEV_POP within eps_double * |mean_mean| (passes with tolerance=True)
        con.execute("CREATE OR REPLACE TEMP TABLE rel_b AS SELECT 1::BIGINT AS case_id, 14361.8::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_mean, 2.73e-12::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_std, 100.0::FLOAT AS cba2_pmts_overdue_1152A_parent_max_max")
        con.execute("CREATE OR REPLACE TEMP TABLE rel_n_ok AS SELECT 1::BIGINT AS case_id, 14361.8::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_mean, 2.23e-12::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_std, 100.0::FLOAT AS cba2_pmts_overdue_1152A_parent_max_max")
        res_ok = mod._compare_relations(con, "rel_n_ok", "rel_b", cols, dtypes, allow_p2_stddev_ulp_tolerance=True)
        assert res_ok["passed"] is True
        assert res_ok["unaccepted_float32_mismatches"] == {}
        assert len(res_ok["tolerated_stddev_pop_cells"]) == 1

        # Case 2: STDDEV_POP diff exceeds bound -> FAILS
        con.execute("CREATE OR REPLACE TEMP TABLE rel_n_big AS SELECT 1::BIGINT AS case_id, 14361.8::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_mean, 1.0::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_std, 100.0::FLOAT AS cba2_pmts_overdue_1152A_parent_max_max")
        res_big = mod._compare_relations(con, "rel_n_big", "rel_b", cols, dtypes, allow_p2_stddev_ulp_tolerance=True)
        assert res_big["passed"] is False
        assert res_big["unaccepted_float32_mismatches"] == {"cba2_pmts_overdue_1152A_parent_mean_std": 1}

        # Case 3: Non-STDDEV_POP column diff -> FAILS even for tiny diff
        con.execute("CREATE OR REPLACE TEMP TABLE rel_n_other AS SELECT 1::BIGINT AS case_id, 14361.8::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_mean, 2.73e-12::FLOAT AS cba2_pmts_overdue_1152A_parent_mean_std, 100.001::FLOAT AS cba2_pmts_overdue_1152A_parent_max_max")
        res_other = mod._compare_relations(con, "rel_n_other", "rel_b", cols, dtypes, allow_p2_stddev_ulp_tolerance=True)
        assert res_other["passed"] is False
        assert res_other["unaccepted_float32_mismatches"] == {"cba2_pmts_overdue_1152A_parent_max_max": 1}
    finally:
        con.close()
