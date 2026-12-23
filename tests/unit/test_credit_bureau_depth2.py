"""AC-P2-06: the 8 boundary tests of the P2/E09 Depth-2 extraction (SPEC-P2-E09-BUREAU-DEPTH2-V3), on tiny in-memory DuckDB fixtures."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from credit_risk.models import bureau_depth2_p2_e09 as D

A_NUMERIC = D.A_SLOT_COLS + [c for c, _ in D.A_NUM]
A_TEXT = [c for c, _ in D.A_CAT]
B_NUMERIC = [c for c, _ in D.B_NUM]
T0 = "2020-03-20"  # m0 = 2020 * 12 + 3


def make_db(a_rows: list[dict], b_rows: list[dict] | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    ddl_a = ", ".join(["case_id BIGINT", "num_group1 BIGINT", "num_group2 BIGINT"] + [f"{c} DOUBLE" for c in A_NUMERIC] + [f"{c} VARCHAR" for c in A_TEXT])
    ddl_b = ", ".join(["case_id BIGINT", "num_group1 BIGINT", "num_group2 BIGINT", "pmts_date_1107D VARCHAR"] + [f"{c} DOUBLE" for c in B_NUMERIC])
    con.execute(f"CREATE TABLE bureau_a ({ddl_a})")
    con.execute(f"CREATE TABLE bureau_b ({ddl_b})")
    for table, rows in (("bureau_a", a_rows), ("bureau_b", b_rows or [])):
        if rows:
            df = pd.DataFrame(rows)
            con.register("_df", df)
            cols = ", ".join(f'"{c}"' for c in df.columns)
            con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM _df")
            con.unregister("_df")
    return con


def a(case: int, parent: int, **kw: object) -> dict:
    return {"case_id": case, "num_group1": parent, **kw}


def run(con: duckdb.DuckDBPyConnection, scaffold: dict[int, str | None], n: int = 8) -> pd.DataFrame:
    sc = pd.DataFrame({"case_id": list(scaffold), "date_decision": list(scaffold.values())})
    f, d = D.extract_depth2(con, "bureau_a", "bureau_b", sc, n_partitions=n)
    assert list(f["case_id"]) == list(d["case_id"]) == list(scaffold)
    return f.merge(d, on="case_id").set_index("case_id")


def test_all_future_parent_excluded_from_shape() -> None:
    rows = [a(1, 0, pmts_year_1139T=2020, pmts_month_158T=3, pmts_dpd_1073P=9.0), a(1, 0, pmts_year_1139T=2020, pmts_month_158T=4, pmts_dpd_1073P=9.0),
            a(1, 1, pmts_year_1139T=2020, pmts_month_158T=2, pmts_dpd_1073P=1.0),
            a(2, 0, pmts_year_1139T=2020, pmts_month_158T=5, pmts_dpd_1073P=7.0)]
    out = run(make_db(rows), {1: T0, 2: T0})
    assert (out.loc[1, "cba2_observed_parent_count"], out.loc[1, "cba2_mean_child_rows_per_parent"]) == (1.0, 1.0)
    assert out.loc[1, "cba2_pmts_dpd_1073P_parent_max_max"] == 1.0  # the 9.0 of the future parent P0 never reaches the aggregate
    assert (out.loc[2, "cba2_observed_parent_count"], out.loc[2, "cba2_mean_child_rows_per_parent"]) == (0.0, 0.0)
    assert out.loc[2, D.CONTENT].isna().all() and len(D.CONTENT) == 24
    assert out.loc[2, "diag_cba2_raw_rows"] == 1 and out.loc[2, "diag_cba2_pit_rows"] == 0 and out.loc[2, "diag_cba2_coverage_state"] == D.PIT_FILTERED_EMPTY


def test_bureau_b_month_boundary_pit() -> None:
    b = [{"case_id": 10, "num_group1": 0, "pmts_date_1107D": "2020-03-15", "pmts_dpdvalue_108P": 4.0},
         {"case_id": 11, "num_group1": 0, "pmts_date_1107D": "2020-02-15", "pmts_dpdvalue_108P": 7.0}]
    out = run(make_db([], b), {10: "2020-03-20", 11: "2020-03-01"})
    assert out.loc[10, "cbb2_observed_parent_count"] == 0.0 and np.isnan(out.loc[10, "cbb2_pmts_dpdvalue_108P_parent_max_max"])  # same month as T0: dropped
    assert out.loc[10, "diag_cbb2_coverage_state"] == D.PIT_FILTERED_EMPTY and out.loc[10, "diag_cbb2_raw_rows"] == 1
    assert out.loc[11, "cbb2_observed_parent_count"] == 1.0 and out.loc[11, "cbb2_pmts_dpdvalue_108P_parent_max_max"] == 7.0  # previous month: kept
    assert out.loc[11, "diag_cbb2_coverage_state"] == D.COVERED_PIT and out.loc[11, "diag_cba2_coverage_state"] == D.NO_RAW_SOURCE


def test_invalid_month_and_null_t0_fail_closed() -> None:
    def slots(month: float | None) -> dict:
        return {"pmts_year_1139T": 2019, "pmts_month_158T": month, "pmts_year_507T": 2019, "pmts_month_706T": month, "pmts_dpd_1073P": 5.0, "pmts_dpd_303P": 6.0}
    a_rows = [a(1, 0, **slots(None)), a(2, 0, **slots(0)), a(3, 0, **slots(13)), a(4, 0, **slots(1))]  # case 4 has a valid slot but T0 is NULL
    b_rows = [{"case_id": c, "num_group1": 0, "pmts_date_1107D": d, "pmts_dpdvalue_108P": 3.0}
              for c, d in ((1, None), (2, "not-a-date"), (3, "2019-13-45"), (4, "2019-01-15"))]
    out = run(make_db(a_rows, b_rows), {1: T0, 2: T0, 3: T0, 4: None})
    assert (out["diag_cba2_raw_rows"] == 1).all() and (out["diag_cbb2_raw_rows"] == 1).all()
    assert (out["diag_cba2_pit_rows"] == 0).all() and (out["diag_cbb2_pit_rows"] == 0).all()  # act_ok = cls_ok = b_ok = FALSE
    assert (out["diag_cba2_coverage_state"] == D.PIT_FILTERED_EMPTY).all() and (out["diag_cbb2_coverage_state"] == D.PIT_FILTERED_EMPTY).all()
    assert (out[D.SHAPE] == 0.0).all().all() and out[D.CONTENT].isna().all().all()


def test_cross_slot_isolation_on_same_row() -> None:
    row = a(1, 0, pmts_year_1139T=2020, pmts_month_158T=2, pmts_dpd_1073P=5.0, pmts_year_507T=2020, pmts_month_706T=3, pmts_dpd_303P=999.0,
            subjectroles_name_838M="act-role", subjectroles_name_541M="cls-role")  # closed slot is in the T0 month
    out = run(make_db([row]), {1: T0})
    assert out.loc[1, "cba2_pmts_dpd_1073P_parent_max_max"] == 5.0 and out.loc[1, "cba2_subjectroles_name_838M_parent_distinct_mean"] == 1.0
    assert np.isnan(out.loc[1, "cba2_pmts_dpd_303P_parent_max_max"]) and np.isnan(out.loc[1, "cba2_subjectroles_name_541M_parent_distinct_mean"])
    assert out.loc[1, "cba2_observed_parent_count"] == 1.0  # the row survives through its active slot only


def test_two_stage_unweighted_parent_aggregation() -> None:
    def r(case: int, parent: int, dpd: float) -> dict:
        return a(case, parent, pmts_year_1139T=2020, pmts_month_158T=1, pmts_dpd_1073P=dpd)
    rows = [r(1, 0, 0.0), r(1, 0, 2.0), r(1, 1, 10.0), r(2, 0, 4.0)]
    out = run(make_db(rows), {1: "2020-06-15", 2: "2020-06-15"})
    assert out.loc[1, "cba2_pmts_dpd_1073P_parent_mean_mean"] == 5.5  # not the flat row mean 4.0
    assert out.loc[1, "cba2_pmts_dpd_1073P_parent_mean_std"] == 4.5 and out.loc[1, "cba2_pmts_dpd_1073P_parent_max_max"] == 10.0
    assert out.loc[1, "cba2_observed_parent_count"] == 2.0 and out.loc[1, "cba2_mean_child_rows_per_parent"] == 1.5
    assert out.loc[2, "cba2_pmts_dpd_1073P_parent_mean_std"] == 0.0  # a single parent has population std 0.0


def test_nonfinite_and_blank_categorical_handling() -> None:
    def r(parent: int, dpd: float | None, cat: str | None) -> dict:
        return a(1, parent, pmts_year_1139T=2020, pmts_month_158T=1, pmts_dpd_1073P=dpd, collater_typofvalofguarant_298M=cat)
    rows = [r(0, float("inf"), "a55475b1"), r(0, float("-inf"), ""), r(0, float("nan"), "   "), r(0, 3.0, None), r(0, 1.0, "x"), r(0, None, "x"),
            r(1, None, ""), r(1, None, "  ")]  # parent 1 has only blank categories -> NULL distinct count, ignored by the mean
    out = run(make_db(rows), {1: T0})
    assert out.loc[1, "cba2_pmts_dpd_1073P_parent_max_max"] == 3.0 and out.loc[1, "cba2_pmts_dpd_1073P_parent_mean_mean"] == 2.0
    assert out.loc[1, "cba2_collater_typofvalofguarant_298M_parent_distinct_mean"] == 2.0  # 'a55475b1' (a sentinel code, kept) and 'x'
    assert out.loc[1, "cba2_observed_parent_count"] == 2.0


def test_quarantine_isolation_and_scaffold_bijection() -> None:
    rows = [a(c, 0, pmts_year_1139T=2019, pmts_month_158T=1, pmts_dpd_1073P=float(c)) for c in (1, 3, 5, 7, 9, 999)]  # 7 and 999 are outside the scaffold
    con = make_db(rows, [{"case_id": 999, "num_group1": 0, "pmts_date_1107D": "2019-01-15", "pmts_dpdvalue_108P": 1.0}])
    out = run(con, {5: T0, 3: T0, 9: T0, 1: T0, 2: T0})  # shuffled order, case 2 has no source row at all
    assert list(out.index) == [5, 3, 9, 1, 2] and 7 not in out.index and 999 not in out.index
    assert out.loc[5, "cba2_pmts_dpd_1073P_parent_max_max"] == 5.0
    assert out.loc[2, "diag_cba2_coverage_state"] == D.NO_RAW_SOURCE and out.loc[2, "diag_cbb2_coverage_state"] == D.NO_RAW_SOURCE
    assert not (set(D.DIAG) & set(D.FEATURES)) and len(D.FEATURES) == 28
    with pytest.raises(ValueError):
        D.extract_depth2(con, "bureau_a", "bureau_b", pd.DataFrame({"case_id": [1, 1], "date_decision": [T0, T0]}))


def test_8way_hash_partition_equivalence() -> None:
    rng = np.random.default_rng(42)
    cases = rng.permutation(np.arange(100, 160))
    a_rows, b_rows = [], []
    for c in cases:
        for _ in range(rng.integers(0, 12)):
            a_rows.append(a(int(c), int(rng.integers(0, 4)), pmts_year_1139T=int(rng.choice([2019, 2020])), pmts_month_158T=float(rng.integers(0, 14)),
                            pmts_year_507T=int(rng.choice([2019, 2020])), pmts_month_706T=float(rng.integers(0, 14)),
                            pmts_dpd_1073P=float(rng.choice([0.0, 1.5, 30.0, float("nan"), float("inf")])), pmts_dpd_303P=float(rng.integers(0, 90)),
                            pmts_overdue_1140A=float(rng.random() * 1e4), pmts_overdue_1152A=float(rng.random() * 1e3),
                            subjectroles_name_838M=str(rng.choice(["p", "q", "", "  ", "a55475b1"])), collaterals_typeofguarante_359M=str(rng.choice(["m", "n", ""]))))
        for _ in range(rng.integers(0, 6)):
            b_rows.append({"case_id": int(c), "num_group1": int(rng.integers(0, 3)), "pmts_date_1107D": str(rng.choice(["2020-02-15", "2020-03-15", "2020-04-15", "2019-12-15"])),
                           "pmts_dpdvalue_108P": float(rng.integers(0, 50)), "pmts_pmtsoverdue_635A": float(rng.random() * 100)})
    con = make_db(a_rows, b_rows)
    scaffold = {int(c): "2020-03-20" for c in cases}
    one, eight = run(con, scaffold, n=1), run(con, scaffold, n=8)
    assert list(one.index) == list(eight.index) == list(scaffold)
    assert np.allclose(one[D.FEATURES].to_numpy(np.float64), eight[D.FEATURES].to_numpy(np.float64), rtol=1e-5, atol=1e-6, equal_nan=True)
    assert np.array_equal(one[D.DIAG].to_numpy(), eight[D.DIAG].to_numpy())
    assert (one["diag_cba2_coverage_state"] == D.COVERED_PIT).any() and (one["diag_cba2_coverage_state"] == D.NO_RAW_SOURCE).any()  # fixture is not trivial
    sc = pd.DataFrame({"case_id": list(scaffold), "date_decision": list(scaffold.values())})
    audit = D.count_pit_violations(con, "bureau_a", "bureau_b", sc)  # independent month-distance recomputation
    assert audit["bureau_a_act_violations"] == audit["bureau_a_cls_violations"] == audit["bureau_b_violations"] == 0
    assert audit["bureau_a_act_slots_kept"] > 0 and audit["bureau_b_rows_kept"] > 0
