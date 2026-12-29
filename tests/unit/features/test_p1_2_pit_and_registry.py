"""Unit, semantic PIT, lineage, negative, and profile-parity tests for P1.2 (PIT Policy & Feature Registry)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

from credit_risk.features.pit_policy import (
    SOURCE_PIT_POLICIES,
    AvailabilityTimeStatus,
    NullDatePolicy,
    PITMechanism,
    filter_relation_by_pit,
    get_source_pit_policy,
    validate_all_sources_covered,
)
from credit_risk.features.registry import (
    PROFILE_REGISTRY_VERSION,
    AvailabilityTimeStatus as RegAvailStatus,
    FeatureProfileSpec,
    ProfileColumn,
    get_feature_profile,
    inherit_cautions_monotonically,
    list_feature_profiles,
    validate_no_pit_self_upgrade,
    validate_profile_dependencies,
)
from credit_risk.gold import feature_contract as fc
from credit_risk.models import bureau_depth2_p2_e09 as p2
from credit_risk.models import hetero_gnn_e08 as e08
from credit_risk.silver.contracts import get_all_table_contracts
import scripts.fast_check as fast_check

ROOT = Path(__file__).resolve().parents[3]


def test_all_17_sources_covered_across_all_4_pit_mechanisms() -> None:
    covered = validate_all_sources_covered()
    assert len(covered) == 17
    assert set(covered) == set(get_all_table_contracts())

    mechs = {p.default_mechanism for p in SOURCE_PIT_POLICIES.values()}
    override_mechs = {
        ov.mechanism
        for p in SOURCE_PIT_POLICIES.values()
        for ov in p.field_overrides
    }
    assert set(PITMechanism) == (mechs | override_mechs)


def test_event_time_vs_availability_time_distinction_and_overrides() -> None:
    app = get_source_pit_policy("applprev_1")
    assert app.event_time_columns == ("creationdate_885D",)
    assert app.availability_time_columns == ()
    assert app.availability_status == AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN

    seq_ov = get_source_pit_policy("applprev_1", override_scope="sequence_e06")
    assert "POST_T0_BALANCE_MASKED" in seq_ov.cautions

    base = get_source_pit_policy("base")
    assert base.availability_status == AvailabilityTimeStatus.DECLARED_AT_T0

    tax_c = get_source_pit_policy("tax_registry_c_1")
    assert tax_c.availability_status == AvailabilityTimeStatus.EXTINCT_SOURCE
    assert tax_c.hard_blocked

    static_confirmed = get_source_pit_policy("static_0", override_scope="CONFIRMED4")
    assert static_confirmed.hard_blocked

    cba1_legacy = get_source_pit_policy("credit_bureau_a_1", override_scope="legacy_d05_null_kept")
    assert cba1_legacy.null_date_policy == NullDatePolicy.KEEP
    assert cba1_legacy.default_pit_status == fc.PITStatus.UNVERIFIED

    dep_ratio = get_source_pit_policy("deposit_1", override_scope="ratio_avg_balance_to_annuity")
    assert dep_ratio.default_pit_status == fc.PITStatus.UNVERIFIED


def test_semantic_pit_strict_event_lt_t0_and_null_handling() -> None:
    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TEMP TABLE b AS SELECT * FROM (VALUES (1, '2020-01-15')) t(case_id, date_decision)"
        )
        con.execute(
            "CREATE TEMP TABLE cbb AS SELECT * FROM (VALUES "
            "(1, 0, '2020-01-14'), "  # < T0: KEEP
            "(1, 1, '2020-01-15'), "  # = T0: DROP
            "(1, 2, '2020-01-16'), "  # > T0: DROP
            "(1, 3, NULL), "          # NULL: DROP under strict, KEEP under legacy override
            "(1, 4, 'not-a-date')"    # Unparseable: DROP in both
            ") t(case_id, num_group1, contractdate_551D)"
        )
        v_strict = filter_relation_by_pit(
            con, table_name="credit_bureau_b_1", relation_name="cbb", base_relation_name="b"
        )
        strict_ids = [r[0] for r in con.execute(f"SELECT num_group1 FROM {v_strict} ORDER BY 1").fetchall()]
        assert strict_ids == [0]

        v_legacy = filter_relation_by_pit(
            con,
            table_name="credit_bureau_b_1",
            relation_name="cbb",
            base_relation_name="b",
            override_scope="legacy_d04_null_kept",
        )
        legacy_ids = [r[0] for r in con.execute(f"SELECT num_group1 FROM {v_legacy} ORDER BY 1").fetchall()]
        assert legacy_ids == [0, 3]
    finally:
        con.close()


def test_semantic_pit_month_int_boundary() -> None:
    con = duckdb.connect()
    try:
        # T0 = 2020-01-15 -> m0 = 2020*12 + 1. Only <= 2019-12 may pass!
        con.execute(
            "CREATE TEMP TABLE b AS SELECT * FROM (VALUES (1, '2020-01-15')) t(case_id, date_decision)"
        )
        con.execute(
            "CREATE TEMP TABLE cba2 AS SELECT * FROM (VALUES "
            "(1, 0, 0, 2019, 12, NULL::BIGINT, NULL::BIGINT), "  # 2019-12 < 2020-01 -> KEEP
            "(1, 0, 1, 2020, 1,  NULL::BIGINT, NULL::BIGINT), "  # 2020-01 == m0 -> DROP
            "(1, 0, 2, 2020, 2,  NULL::BIGINT, NULL::BIGINT), "  # 2020-02 > m0 -> DROP
            "(1, 0, 3, 2019, 13, NULL::BIGINT, NULL::BIGINT), "  # invalid month -> DROP
            "(1, 0, 4, NULL::BIGINT, NULL::BIGINT, 2019, 11)"    # closed slot prior month -> KEEP
            ") t(case_id, num_group1, num_group2, pmts_year_1139T, pmts_month_158T, pmts_year_507T, pmts_month_706T)"
        )
        v_a2 = filter_relation_by_pit(
            con, table_name="credit_bureau_a_2", relation_name="cba2", base_relation_name="b"
        )
        kept_a2 = [r[0] for r in con.execute(f"SELECT num_group2 FROM {v_a2} ORDER BY 1").fetchall()]
        assert kept_a2 == [0, 4]

        con.execute(
            "CREATE TEMP TABLE cbb2 AS SELECT * FROM (VALUES "
            "(1, 0, 0, '2019-12-31'), "  # 2019-12 -> KEEP
            "(1, 0, 1, '2020-01-01'), "  # 2020-01 == m0 -> DROP even though 01 < 15
            "(1, 0, 2, NULL)"
            ") t(case_id, num_group1, num_group2, pmts_date_1107D)"
        )
        v_b2 = filter_relation_by_pit(
            con, table_name="credit_bureau_b_2", relation_name="cbb2", base_relation_name="b"
        )
        kept_b2 = [r[0] for r in con.execute(f"SELECT num_group2 FROM {v_b2} ORDER BY 1").fetchall()]
        assert kept_b2 == [0]
    finally:
        con.close()


def test_semantic_pit_closed_slot_repayment_drops_d1_slot_and_d2_children() -> None:
    con = duckdb.connect()
    try:
        con.execute(
            "CREATE TEMP TABLE b AS SELECT * FROM (VALUES (1, '2020-01-15')) t(case_id, date_decision)"
        )
        # Slot 0: closed contract started 2018-01-01, repaid 2019-06-01 (< T0) -> KEEP slot & D2 children
        # Slot 1: closed contract started 2018-01-01, repaid 2020-01-15 (= T0) -> DROP slot AND D2 children!
        con.execute(
            "CREATE TEMP TABLE d1 AS SELECT * FROM (VALUES "
            "(1, 0, NULL::DATE, '2018-01-01'::DATE, '2019-06-01'::DATE), "
            "(1, 1, NULL::DATE, '2018-01-01'::DATE, '2020-01-15'::DATE)"
            ") t(case_id, num_group1, dateofcredstart_739D, dateofcredstart_181D, dateofrealrepmt_138D)"
        )
        con.execute(
            "CREATE TEMP TABLE d2 AS SELECT * FROM (VALUES "
            "(1, 0, 0, NULL::BIGINT, NULL::BIGINT, 2019, 5), "
            "(1, 1, 0, NULL::BIGINT, NULL::BIGINT, 2019, 5)"   # closed-slot child from past month under leaked closed slot 1
            ") t(case_id, num_group1, num_group2, pmts_year_1139T, pmts_month_158T, pmts_year_507T, pmts_month_706T)"
        )
        v_d1 = filter_relation_by_pit(
            con,
            table_name="credit_bureau_a_1",
            relation_name="d1",
            base_relation_name="b",
            override_scope="e08_nodes",
        )
        assert [r[0] for r in con.execute(f"SELECT num_group1 FROM {v_d1} WHERE cls_ok").fetchall()] == [0]

        v_d2 = filter_relation_by_pit(
            con,
            table_name="credit_bureau_a_2",
            relation_name="d2",
            base_relation_name="b",
            override_scope="e08_d2_children",
            parent_slot_relation="d1",
        )
        assert [r[0] for r in con.execute(f"SELECT num_group1 FROM {v_d2} WHERE cls_ok").fetchall()] == [0]
    finally:
        con.close()


def test_dual_slot_bureau_a_per_slot_flags_prevent_leak_and_overdrop() -> None:
    """Regression for BLK-P12-01 & MAJ-P12-01: dual-slot rows keep valid active slot while blocking leaked closed slot."""
    con = duckdb.connect()
    try:
        con.execute("CREATE TEMP TABLE b AS SELECT * FROM (VALUES (1, '2020-02-01')) t(case_id, date_decision)")
        con.execute(
            "CREATE TEMP TABLE a1 AS SELECT * FROM (VALUES "
            "(1, 0, '2019-01-01'::DATE, '2020-06-01'::DATE, '2020-06-15'::DATE, 500.0, 999.0), "
            "(1, 1, NULL::DATE,         '2018-01-01'::DATE, '2020-03-01'::DATE, NULL,  888.0), "
            "(1, 2, '2019-01-01'::DATE, '2018-01-01'::DATE, '2019-12-01'::DATE, 100.0, 200.0) "
            ") t(case_id, num_group1, dateofcredstart_739D, dateofcredstart_181D, dateofrealrepmt_138D, act_amt, credlmt_230A)"
        )
        # Default strict policy: row 0 keeps act_ok=True, cls_ok=False;
        # row 1 has a_start=NULL, c_start=2018-01-01 (< T0), c_rep=2020-03-01 (>= T0) -> cls_present=True, cls_ok=False (MAJ-P12-02)
        # row 2 has both slots valid (act_ok=True, cls_ok=True, cls_present=True)
        v_a1 = filter_relation_by_pit(con, table_name="credit_bureau_a_1", relation_name="a1", base_relation_name="b")
        rows_a1 = con.execute(f"SELECT num_group1, act_ok, cls_ok, cls_present FROM {v_a1} ORDER BY 1").fetchall()
        assert rows_a1 == [
            (0, True, False, False),
            (1, False, False, True),
            (2, True, True, True),
        ]
        # Aggregating closed slot with FILTER (WHERE cls_ok) never leaks credlmt_230A=999 or 888
        cls_max = con.execute(f"SELECT MAX(credlmt_230A) FILTER (WHERE cls_ok) FROM {v_a1}").fetchone()[0]
        assert cls_max == 200.0

        # MAJ-P12-02 parity vs Gold _d05_predicates(strict=True) when a_start is NULL and 181D < T0
        from credit_risk.gold.feature_wave3 import _d05_predicates

        con.execute(
            "CREATE TEMP TABLE a1_pres AS SELECT * FROM (VALUES "
            "(1, 0, NULL::DATE, '2018-01-01'::DATE, NULL::DATE), "
            "(1, 1, NULL::DATE, '2018-01-01'::DATE, '2020-03-01'::DATE), "
            "(1, 2, NULL::DATE, '2018-01-01'::DATE, '2019-03-01'::DATE) "
            ") t(case_id, num_group1, dateofcredstart_739D, dateofcredstart_181D, dateofrealrepmt_138D)"
        )
        v_pres = filter_relation_by_pit(con, table_name="credit_bureau_a_1", relation_name="a1_pres", base_relation_name="b")
        assert [r[0] for r in con.execute(f"SELECT num_group1 FROM {v_pres} ORDER BY 1").fetchall()] == [0, 1, 2]
        assert [r[0] for r in con.execute(f"SELECT num_group1 FROM {v_pres} WHERE cls_ok ORDER BY 1").fetchall()] == [2]
        _, gold_cls_vals, gold_pres = _d05_predicates(strict=True)
        gold_pres_ids = [
            r[0]
            for r in con.execute(
                f"SELECT c.num_group1 FROM a1_pres c JOIN b sc ON c.case_id = sc.case_id WHERE {gold_pres} ORDER BY 1"
            ).fetchall()
        ]
        gold_cls_ids = [
            r[0]
            for r in con.execute(
                f"SELECT c.num_group1 FROM a1_pres c JOIN b sc ON c.case_id = sc.case_id WHERE {gold_cls_vals} ORDER BY 1"
            ).fetchall()
        ]
        assert gold_pres_ids == [0, 1, 2]
        assert gold_cls_ids == [2]

        # E08 override: row 0 active slot MUST survive (act_ok=True, cls_ok=False); row 1 has NULL a_start -> act_ok=True, cls_ok=False
        v_e08_a1 = filter_relation_by_pit(
            con, table_name="credit_bureau_a_1", relation_name="a1", base_relation_name="b", override_scope="e08_nodes"
        )
        assert con.execute(f"SELECT num_group1, act_ok, cls_ok FROM {v_e08_a1} ORDER BY 1").fetchall() == [
            (0, True, False),
            (1, True, False),
            (2, True, True),
        ]

        # credit_bureau_a_2: active 2019-12 (< 2020-02) valid, closed 2020-05 (>= 2020-02) blocked
        con.execute(
            "CREATE TEMP TABLE a2 AS SELECT * FROM (VALUES "
            "(1, 0, 0, 2019, 12, 2020, 5, 77), "
            "(1, 2, 0, 2019, 12, 2019, 11, 3) "
            ") t(case_id, num_group1, num_group2, pmts_year_1139T, pmts_month_158T, pmts_year_507T, pmts_month_706T, pmts_dpd_303P)"
        )
        v_a2 = filter_relation_by_pit(con, table_name="credit_bureau_a_2", relation_name="a2", base_relation_name="b")
        assert con.execute(f"SELECT num_group1, act_ok, cls_ok FROM {v_a2} ORDER BY 1").fetchall() == [
            (0, True, False),
            (2, True, True),
        ]
        assert con.execute(f"SELECT MAX(pmts_dpd_303P) FILTER (WHERE cls_ok) FROM {v_a2}").fetchone()[0] == 3

        v_e08_a2 = filter_relation_by_pit(
            con,
            table_name="credit_bureau_a_2",
            relation_name="a2",
            base_relation_name="b",
            override_scope="e08_d2_children",
            parent_slot_relation="a1",
        )
        assert con.execute(f"SELECT num_group1, act_ok, cls_ok FROM {v_e08_a2} ORDER BY 1").fetchall() == [
            (0, True, False),
            (2, True, True),
        ]
    finally:
        con.close()


def test_semantic_pit_static_passthrough_and_hard_blocked_source() -> None:
    con = duckdb.connect()
    try:
        con.execute("CREATE TEMP TABLE b AS SELECT * FROM (VALUES (1, '2020-01-15')) t(case_id, date_decision)")
        con.execute("CREATE TEMP TABLE p1 AS SELECT * FROM (VALUES (1, 0, 'M'), (99, 0, 'F')) t(case_id, num_group1, sex_738L)")
        v_p1 = filter_relation_by_pit(con, table_name="person_1", relation_name="p1", base_relation_name="b")
        assert [r[0] for r in con.execute(f"SELECT case_id FROM {v_p1}").fetchall()] == [1]

        with pytest.raises(PermissionError, match="HARD_BLOCKED"):
            filter_relation_by_pit(con, table_name="tax_registry_c_1", relation_name="p1", base_relation_name="b")
    finally:
        con.close()


def test_six_feature_profiles_exact_names_order_dtypes_and_hashes() -> None:
    names = list_feature_profiles()
    assert names == ("pit1_126", "pit1_comp_124", "comp_106", "clean_38", "p2_28", "e08_8")

    # 1. pit1_126 == D126 feature_list.json & fc.PROFILES['REMEDIATED_126']
    p126 = get_feature_profile("pit1_126")
    d126_json = json.loads((ROOT / "models/challenger_v5/gold_pit1/D126/feature_list.json").read_text(encoding="utf-8"))
    assert p126.version == PROFILE_REGISTRY_VERSION
    assert list(p126.column_names) == d126_json == list(fc.PROFILES["REMEDIATED_126"])
    assert len(p126.columns) == 126

    # 2. pit1_comp_124 == matrix_manifest.json + X_train_fit_pit1_completion.parquet exact dtypes
    p124 = get_feature_profile("pit1_comp_124")
    manifest = json.loads((ROOT / "data/processed/gold_pit1_completion/matrix/matrix_manifest.json").read_text(encoding="utf-8"))
    assert list(p124.column_names) == manifest["columns"]
    assert len(p124.columns) == 124

    pq_schema = pq.read_schema(ROOT / "data/processed/gold_pit1_completion/matrix/X_train_fit_pit1_completion.parquet")
    expected_dtypes = {}
    for field in pq_schema:
        if field.name == "case_id":
            continue
        ts = str(field.type)
        expected_dtypes[field.name] = "category" if ts.startswith("dictionary") else ("bool" if ts == "bool" else "float32")
    assert p124.dtypes_by_name == expected_dtypes

    # 3. comp_106 MUST equal pit1_comp_124 minus UNRESOLVED18 in exact names, order, and dtypes
    p106 = get_feature_profile("comp_106")
    expected_106 = [c for c in p124.columns if c.name not in fc.UNRESOLVED18]
    assert list(p106.column_names) == [c.name for c in expected_106]
    assert p106.dtypes_by_name == {c.name: c.dtype for c in expected_106}
    assert len(p106.columns) == 106

    # 4. clean_38 & comp_106 parity with kaggle_pit1_completion_suite.py
    spec = importlib.util.spec_from_file_location("ksuite", ROOT / "scripts/experiments/kaggle_pit1_completion_suite.py")
    assert spec is not None and spec.loader is not None
    ks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ks)
    ksets = ks.define_feature_sets(manifest["columns"])
    p38 = get_feature_profile("clean_38")
    assert p106.column_names == ksets["Comp106"]
    assert p38.column_names == ksets["Clean38"]
    assert len(p38.columns) == 38

    # 5 & 6. p2_28 and e08_8
    pp2 = get_feature_profile("p2_28")
    assert list(pp2.column_names) == list(p2.FEATURES)
    assert all(dt == "float32" for dt in pp2.dtypes_by_name.values())
    cba2_col = next(c for c in pp2.columns if c.name.startswith("cba2_"))
    assert "credit_bureau_a_2.pmts_year_507T" in cba2_col.source_columns
    assert "credit_bureau_a_2.pmts_month_706T" in cba2_col.source_columns

    pe08 = get_feature_profile("e08_8")
    assert list(pe08.column_names) == list(e08.E08_STATIC_COLS)
    assert all(dt == "float32" for dt in pe08.dtypes_by_name.values())

    # SHA-256 locks are distinct 64-char hex digests
    hashes = [get_feature_profile(n).columns_sha256 for n in names]
    assert len(set(hashes)) == 6
    assert all(len(h) == 64 for h in hashes)


def _dummy_col(
    name: str,
    *,
    source_tables: tuple[str, ...] = ("applprev_1",),
    derived_from: tuple[str, ...] = (),
    avail: RegAvailStatus = RegAvailStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
    status: fc.PITStatus = fc.PITStatus.RECONSTRUCTED_EVENT_LT_T0,
    cautions: tuple[str, ...] = (),
    evidence: str = "test:evidence",
) -> ProfileColumn:
    return ProfileColumn(
        name=name,
        dtype="float32",
        group="test",
        source_tables=source_tables,
        source_columns=(),
        derived_from=derived_from,
        pit_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        availability_status=avail,
        pit_status=status,
        cautions=cautions,
        evidence=evidence,
    )


def test_lineage_dependency_cycle_hard_block_caution_and_non_upgrade_validators() -> None:
    # Missing dependency
    with pytest.raises(ValueError, match="missing dependency 'ghost'"):
        validate_profile_dependencies([_dummy_col("a", derived_from=("ghost",))])

    # Unknown source
    with pytest.raises(ValueError, match="unknown source table"):
        validate_profile_dependencies([_dummy_col("a", source_tables=("fake_src",))])

    # Cycle detection
    with pytest.raises(ValueError, match="Dependency cycle"):
        validate_profile_dependencies([_dummy_col("a", derived_from=("b",)), _dummy_col("b", derived_from=("a",))])

    # Hard-blocked feature, source table, and source column
    with pytest.raises(ValueError, match="Hard-blocked feature"):
        validate_profile_dependencies([_dummy_col("applications_past_30d")])
    with pytest.raises(ValueError, match="hard-blocked source"):
        validate_profile_dependencies([_dummy_col("tax_feat", source_tables=("tax_registry_c_1",))])
    with pytest.raises(ValueError, match="hard-blocked source column"):
        validate_profile_dependencies(
            [
                ProfileColumn(
                    name="leak_col",
                    dtype="float32",
                    group="test",
                    source_tables=("static_0",),
                    source_columns=("static_0.applications30d_658L",),
                    derived_from=(),
                    pit_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
                    availability_status=RegAvailStatus.AVAILABILITY_UNKNOWN,
                    pit_status=fc.PITStatus.UNVERIFIED,
                    cautions=(),
                    evidence="test",
                )
            ]
        )

    # Monotonic caution inheritance & weakest-link status downgrade
    parent = _dummy_col(
        "p",
        source_tables=("static_0",),
        avail=RegAvailStatus.AVAILABILITY_UNKNOWN,
        status=fc.PITStatus.UNVERIFIED,
        cautions=("AVAILABILITY_UNKNOWN",),
    )
    child = _dummy_col(
        "c",
        source_tables=(),
        derived_from=("p",),
        avail=RegAvailStatus.DECLARED_AT_T0,
        status=fc.PITStatus.AVAILABLE_BY_SEMANTICS,
        cautions=(),
    )
    inherited = inherit_cautions_monotonically([child, parent])
    by_n = {c.name: c for c in inherited}
    assert by_n["c"].pit_status == fc.PITStatus.UNVERIFIED
    assert "AVAILABILITY_UNKNOWN" in by_n["c"].cautions
    assert "INHERITED_UNVERIFIED_PARENT" in by_n["c"].cautions

    # Non-upgrade checks
    with pytest.raises(ValueError, match="without supporting evidence"):
        validate_no_pit_self_upgrade([_dummy_col("x", evidence="")])

    with pytest.raises(ValueError, match="availability_status=AVAILABILITY_UNKNOWN"):
        validate_no_pit_self_upgrade(
            [_dummy_col("x", avail=RegAvailStatus.AVAILABILITY_UNKNOWN, status=fc.PITStatus.AVAILABLE_BY_SEMANTICS)]
        )

    with pytest.raises(ValueError, match="cannot self-upgrade above ancestor"):
        validate_no_pit_self_upgrade([parent, child])

    with pytest.raises(ValueError, match="cannot self-upgrade from UNVERIFIED"):
        validate_no_pit_self_upgrade([_dummy_col("x")], baseline_statuses={"x": fc.PITStatus.UNVERIFIED})


def test_static_guards_protect_features_package() -> None:
    assert fast_check.find_forbidden_imports("import credit_risk.models.hetero_gnn_e08\n", "credit_risk.features.registry")
    assert fast_check.find_forbidden_imports("from credit_risk.api import service\n", "credit_risk.features.sources")
    assert fast_check.find_legacy_matrix_imports(
        "from credit_risk.gold.matrix import load_gold_split\n", "src/credit_risk/features/pipeline.py"
    )
    assert fast_check.check_all_repo() == []
