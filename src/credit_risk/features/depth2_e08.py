"""P1.3B: Split-Independent Depth-2 Bureau Materialization (p2_28).

Per approved Decision B2:
- Only `p2_28` (`p2_depth2`) is materialized in P1.3B.
- `e08_8` static features are deferred to P1.4 to execute in a single pass alongside `cba_contract_t0`.
- Strictly complies with G12 (never imports `credit_risk.models`).
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.features.builders import CohortBuildContext, create_cohort_anchor_view, open_authorized_source
from credit_risk.features.pit_policy import bureau_a2_slot_predicates, date_month_lt_m0_sql
from credit_risk.features.sources import assert_no_test_perimeter, sql_quote
from credit_risk.gold.contracts import assert_no_forbidden_label_columns_in_parquet

P2_SPEC_ID = "SPEC-P2-E09-BUREAU-DEPTH2-V3-FTI"
A_NUM: tuple[tuple[str, str], ...] = (
    ("pmts_dpd_1073P", "act"),
    ("pmts_overdue_1140A", "act"),
    ("pmts_dpd_303P", "cls"),
    ("pmts_overdue_1152A", "cls"),
)
A_CAT: tuple[tuple[str, str], ...] = (
    ("collater_typofvalofguarant_298M", "act"),
    ("collaterals_typeofguarante_669M", "act"),
    ("subjectroles_name_838M", "act"),
    ("collater_typofvalofguarant_407M", "cls"),
    ("collaterals_typeofguarante_359M", "cls"),
    ("subjectroles_name_541M", "cls"),
)
B_NUM: tuple[tuple[str, str], ...] = (("pmts_dpdvalue_108P", "b"), ("pmts_pmtsoverdue_635A", "b"))
SLOT_FLAG = {"act": "act_ok", "cls": "cls_ok", "b": "b_ok"}
A_SLOT_COLS: tuple[str, ...] = ("pmts_month_158T", "pmts_year_1139T", "pmts_month_706T", "pmts_year_507T")

SOURCE_A_COLS: tuple[str, ...] = (
    "case_id",
    "num_group1",
    *(c for c, _ in A_NUM),
    *(c for c, _ in A_CAT),
    *A_SLOT_COLS,
)
SOURCE_B_COLS: tuple[str, ...] = ("case_id", "num_group1", *(c for c, _ in B_NUM), "pmts_date_1107D")


def _num_names(prefix: str, cols: Sequence[tuple[str, str]], slot: str | None = None) -> list[str]:
    return [
        f"{prefix}_{c}_parent_{s}"
        for c, sl in cols
        if slot in (None, sl)
        for s in ("max_max", "mean_mean", "mean_std")
    ]


A_FEATURES: tuple[str, ...] = tuple(
    ["cba2_observed_parent_count", "cba2_mean_child_rows_per_parent"]
    + _num_names("cba2", A_NUM, "act")
    + _num_names("cba2", A_NUM, "cls")
    + [f"cba2_{c}_parent_distinct_mean" for c, _ in A_CAT]
)
B_FEATURES: tuple[str, ...] = tuple(
    ["cbb2_observed_parent_count", "cbb2_mean_child_rows_per_parent"] + _num_names("cbb2", B_NUM)
)
P2_28_FEATURES: tuple[str, ...] = A_FEATURES + B_FEATURES
P2_SHAPE_ZERO_FILL: frozenset[str] = frozenset(
    {"cba2_observed_parent_count", "cba2_mean_child_rows_per_parent", "cbb2_observed_parent_count", "cbb2_mean_child_rows_per_parent"}
)
P2_DIAG_COLUMNS: tuple[str, ...] = (
    "diag_cba2_raw_rows",
    "diag_cba2_pit_rows",
    "diag_cba2_coverage_state",
    "diag_cbb2_raw_rows",
    "diag_cbb2_pit_rows",
    "diag_cbb2_coverage_state",
)


def compute_p2_formula_hash() -> str:
    """Deterministic SHA-256 over P2_28 features, sources, and PIT predicates."""
    payload = {
        "spec_id": P2_SPEC_ID,
        "features": list(P2_28_FEATURES),
        "source_a": list(SOURCE_A_COLS),
        "source_b": list(SOURCE_B_COLS),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _parents_sql(source: str, flags: str, where: str, num: Sequence[tuple[str, str]], cat: Sequence[tuple[str, str]]) -> str:
    cols = ["COUNT(*) AS child_rows"]
    for c, slot in num:
        ok = f"{SLOT_FLAG[slot]} AND isfinite({c})"
        cols += [f"MAX({c}) FILTER (WHERE {ok}) AS mx_{c}", f"AVG({c}) FILTER (WHERE {ok}) AS mn_{c}"]
    for c, slot in cat:
        cols.append(f"NULLIF(COUNT(DISTINCT {c}) FILTER (WHERE {SLOT_FLAG[slot]} AND {c} IS NOT NULL AND trim({c}) <> ''), 0) AS ds_{c}")
    return f"SELECT case_id, num_group1, {', '.join(cols)} FROM (SELECT {flags} FROM {source}) t WHERE {where} GROUP BY case_id, num_group1"


def _cases_sql(prefix: str, parents: str, num: Sequence[tuple[str, str]], cat: Sequence[tuple[str, str]]) -> str:
    cols = [
        "SUM(child_rows)::BIGINT AS pit_rows",
        f"COUNT(*)::FLOAT AS {prefix}_observed_parent_count",
        f"AVG(child_rows)::FLOAT AS {prefix}_mean_child_rows_per_parent",
    ]
    for c, _ in num:
        cols += [
            f"MAX(mx_{c})::FLOAT AS {prefix}_{c}_parent_max_max",
            f"AVG(mn_{c})::FLOAT AS {prefix}_{c}_parent_mean_mean",
            f"STDDEV_POP(mn_{c})::FLOAT AS {prefix}_{c}_parent_mean_std",
        ]
    cols += [f"AVG(ds_{c})::FLOAT AS {prefix}_{c}_parent_distinct_mean" for c, _ in cat]
    return f"SELECT case_id, {', '.join(cols)} FROM ({parents}) GROUP BY case_id"


def _partition_sql(bureau_a: str, bureau_b: str) -> str:
    a_src = f"{bureau_a} a JOIN _p2_part s ON a.case_id = s.case_id"
    b_src = f"{bureau_b} b JOIN _p2_part s ON b.case_id = s.case_id"
    a_act_ok, a_cls_ok = bureau_a2_slot_predicates(t0_col="t0_date", alias="a", t0_alias="s")
    b_ok = date_month_lt_m0_sql("pmts_date_1107D", t0_col="t0_date", alias="b", t0_alias="s")
    a_flags = f"a.case_id, a.num_group1, {', '.join(f'a.{c}' for c in SOURCE_A_COLS if c not in ('case_id', 'num_group1'))}, {a_act_ok} AS act_ok, {a_cls_ok} AS cls_ok"
    b_flags = f"b.case_id, b.num_group1, {', '.join(f'b.{c}' for c in SOURCE_B_COLS if c not in ('case_id', 'num_group1'))}, {b_ok} AS b_ok"
    ca = _cases_sql("cba2", _parents_sql(a_src, a_flags, "act_ok OR cls_ok", A_NUM, A_CAT), A_NUM, A_CAT)
    cb = _cases_sql("cbb2", _parents_sql(b_src, b_flags, "b_ok", B_NUM, ()), B_NUM, ())

    select = [
        f"COALESCE({'ca' if f.startswith('cba2') else 'cb'}.{f}, 0.0)::FLOAT AS {f}"
        if f in P2_SHAPE_ZERO_FILL
        else f"{'ca' if f.startswith('cba2') else 'cb'}.{f}"
        for f in P2_28_FEATURES
    ]
    for p, t in (("cba2", "a"), ("cbb2", "b")):
        raw, pit = f"COALESCE(r{t}.raw_rows, 0)", f"COALESCE(c{t}.pit_rows, 0)"
        select += [
            f"{raw}::INTEGER AS diag_{p}_raw_rows",
            f"{pit}::INTEGER AS diag_{p}_pit_rows",
            f"CASE WHEN {raw} = 0 THEN 0 WHEN {pit} = 0 THEN 1 ELSE 2 END::TINYINT AS diag_{p}_coverage_state",
        ]
    raw_a = f"SELECT a.case_id, COUNT(*)::BIGINT AS raw_rows FROM {a_src} GROUP BY a.case_id"
    raw_b = f"SELECT b.case_id, COUNT(*)::BIGINT AS raw_rows FROM {b_src} GROUP BY b.case_id"
    return (
        f"WITH ca AS ({ca}), cb AS ({cb}), ra AS ({raw_a}), rb AS ({raw_b}) "
        f"SELECT CAST(s.case_id AS BIGINT) AS case_id, s.t0_date AS date_decision, CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM, {', '.join(select)} "
        "FROM _p2_part s LEFT JOIN ca ON ca.case_id = s.case_id LEFT JOIN cb ON cb.case_id = s.case_id "
        "LEFT JOIN ra ON ra.case_id = s.case_id LEFT JOIN rb ON rb.case_id = s.case_id"
    )


def count_p2_pit_violations(
    con: duckdb.DuckDBPyConnection,
    bureau_a: str,
    bureau_b: str,
    anchor_view: str,
) -> dict[str, int]:
    """Independent whole-cohort audit verifying 0 month PIT violations using relative month distance."""
    a_act_ok, a_cls_ok = bureau_a2_slot_predicates(t0_col="date_decision", alias="a", t0_alias="s")
    b_ok = date_month_lt_m0_sql("pmts_date_1107D", t0_col="date_decision", alias="b", t0_alias="s")
    a_dist = lambda y, m: f"(TRY_CAST(a.{y} AS BIGINT) - YEAR(s.date_decision)) * 12 + (TRY_CAST(a.{m} AS BIGINT) - MONTH(s.date_decision))"  # noqa: E731
    a = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE {a_act_ok}), COUNT(*) FILTER (WHERE {a_cls_ok}), "
        f"COUNT(*) FILTER (WHERE ({a_act_ok}) AND {a_dist('pmts_year_1139T', 'pmts_month_158T')} >= 0), "
        f"COUNT(*) FILTER (WHERE ({a_cls_ok}) AND {a_dist('pmts_year_507T', 'pmts_month_706T')} >= 0) "
        f"FROM {bureau_a} a JOIN {anchor_view} s ON a.case_id = s.case_id"
    ).fetchone()
    b = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE {b_ok}), "
        f"COUNT(*) FILTER (WHERE ({b_ok}) AND DATE_DIFF('month', s.date_decision, TRY_CAST(CAST(b.pmts_date_1107D AS VARCHAR) AS DATE)) >= 0) "
        f"FROM {bureau_b} b JOIN {anchor_view} s ON b.case_id = s.case_id"
    ).fetchone()
    return {
        "bureau_a_act_slots_kept": int(a[0]),
        "bureau_a_cls_slots_kept": int(a[1]),
        "bureau_a_act_violations": int(a[2]),
        "bureau_a_cls_violations": int(a[3]),
        "bureau_b_rows_kept": int(b[0]),
        "bureau_b_violations": int(b[1]),
    }


def build_p2_depth2_cohort(
    con: duckdb.DuckDBPyConnection,
    ctx: CohortBuildContext,
    out_path: Path,
    diag_out_path: Path | None = None,
    *,
    n_partitions: int = 8,
    verify_pit: bool = False,
) -> dict[str, Any]:
    """Materialize split-independent `p2_depth2.parquet` (`28` FLOAT features) in 8 hash passes."""
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")
    assert_no_test_perimeter(out_path)
    anchor = create_cohort_anchor_view(con, ctx, view_name="_p2_anchor")
    v_a2, a2_raw_nf = open_authorized_source(con, "credit_bureau_a_2", ctx, view_name="_src_p2_a2", columns=SOURCE_A_COLS, run_dq_check=False)
    v_b2, b2_raw_nf = open_authorized_source(con, "credit_bureau_b_2", ctx, view_name="_src_p2_b2", columns=SOURCE_B_COLS, run_dq_check=False)

    part_sql = _partition_sql(v_a2, v_b2)
    frames: list[pd.DataFrame] = []
    try:
        for k in range(n_partitions):
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE _p2_part AS "
                f"SELECT case_id, date_decision AS t0_date, WEEK_NUM FROM {anchor} WHERE MOD(case_id, ?) = ?",
                [n_partitions, k],
            )
            frames.append(con.execute(part_sql).df())
            gc.collect()
    finally:
        con.execute("DROP TABLE IF EXISTS _p2_part")

    full = pd.concat(frames, ignore_index=True).sort_values("case_id", kind="stable").reset_index(drop=True)
    n_anchor = int(con.execute(f"SELECT COUNT(*) FROM {anchor}").fetchone()[0])
    if len(full) != n_anchor or full["case_id"].duplicated().any():
        raise RuntimeError(f"p2_depth2 row conservation failed: got {len(full)}, expected {n_anchor}")

    feat_cols = ["case_id", "date_decision", "WEEK_NUM", *P2_28_FEATURES]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    full[feat_cols].to_parquet(tmp_path, index=False, compression="zstd")
    assert_no_forbidden_label_columns_in_parquet(tmp_path)
    tmp_path.replace(out_path)

    if diag_out_path is not None:
        assert_no_test_perimeter(diag_out_path)
        diag_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_diag = diag_out_path.with_suffix(".tmp.parquet")
        full[["case_id", *P2_DIAG_COLUMNS]].to_parquet(tmp_diag, index=False, compression="zstd")
        assert_no_forbidden_label_columns_in_parquet(tmp_diag)
        tmp_diag.replace(diag_out_path)

    pit_audit = count_p2_pit_violations(con, v_a2, v_b2, anchor) if verify_pit else {}
    return {
        "group": "p2_depth2",
        "rows": int(len(full)),
        "a2_raw_nonfinite": a2_raw_nf,
        "b2_raw_nonfinite": b2_raw_nf,
        "pit_audit": pit_audit,
        "e08_8_status": "DEFERRED_TO_P1_4_PER_B2",
    }


# ---------------------------------------------------------------------------------------------------------------------
# P1.4A: Single-pass Credit Bureau A contract nodes (`cba_contract_t0`) + static graph summary (`e08_static`)
# ---------------------------------------------------------------------------------------------------------------------

E08_SPEC_ID = "SPEC-E08-CBA-CONTRACT-AND-STATIC8-V1"
E08_K_MAX = 20
E08_D_CBA = 16

CBA_FEATURE_NAMES: tuple[str, ...] = (
    "log_days_since_start",
    "log_days_repmt_or_rem",
    "log_credit_exposure",
    "log_outstanding_debt",
    "log_d1_overdue_debt",
    "log_instalment",
    "log_d2_pit_months",
    "log_d2_min_m_ago",
    "log_d2_max_dpd",
    "log_d2_max_dpd_6m",
    "is_active_slot",
    "has_d1_obs",
    "has_d2_obs",
    "has_recent_6m_dpd_gt0",
    "has_any_overdue",
    "is_high_utilization",
)

E08_8_FEATURES: tuple[str, ...] = (
    "e08_cba_capped",
    "e08_static_d1_d2_matched_count",
    "e08_static_act_dpd_6m_max",
    "e08_static_cls_dpd_6m_max",
    "e08_static_min_months_ago",
    "e08_static_recent6m_dpd_contract_ratio",
    "e08_static_debt_weighted_dpd",
    "e08_static_high_util_dpd_max",
)


def _e08_num(col: str) -> str:
    return f"CASE WHEN isfinite(c.{col}) THEN c.{col} END"


def _e08_date(col: str) -> str:
    return f"TRY_CAST(CAST(c.{col} AS VARCHAR) AS DATE)"


_E08_D1_COLS: tuple[tuple[str, str, str], ...] = (
    ("a_start", "dateofcredstart_739D", "DATE"),
    ("a_end", "dateofcredend_289D", "DATE"),
    ("a_lim", "credlmt_935A", "DOUBLE"),
    ("a_tot", "totalamount_996A", "DOUBLE"),
    ("a_out", "totaloutstanddebtvalue_39A", "DOUBLE"),
    ("a_out2", "debtoutstand_525A", "DOUBLE"),
    ("a_ovd", "totaldebtoverduevalue_178A", "DOUBLE"),
    ("a_ovd2", "debtoverdue_47A", "DOUBLE"),
    ("a_inst", "monthlyinstlamount_332A", "DOUBLE"),
    ("a_inst2", "instlamount_768A", "DOUBLE"),
    ("c_start", "dateofcredstart_181D", "DATE"),
    ("c_rep", "dateofrealrepmt_138D", "DATE"),
    ("c_end", "dateofcredend_353D", "DATE"),
    ("c_lim", "credlmt_230A", "DOUBLE"),
    ("c_tot", "totalamount_6A", "DOUBLE"),
    ("c_out", "totaloutstanddebtvalue_668A", "DOUBLE"),
    ("c_ovd", "totaldebtoverduevalue_718A", "DOUBLE"),
    ("c_inst", "monthlyinstlamount_674A", "DOUBLE"),
    ("c_inst2", "instlamount_852A", "DOUBLE"),
)

E08_CBA1_COLS: tuple[str, ...] = ("case_id", "num_group1", *(src for _, src, _ in _E08_D1_COLS))
E08_CBA2_COLS: tuple[str, ...] = (
    "case_id",
    "num_group1",
    "pmts_dpd_1073P",
    "pmts_overdue_1140A",
    "pmts_dpd_303P",
    "pmts_overdue_1152A",
    "pmts_year_1139T",
    "pmts_month_158T",
    "pmts_year_507T",
    "pmts_month_706T",
)

_E08_ACT_ANY = " OR ".join(
    f"{n} IS NOT NULL"
    for n in ("a_start", "a_end", "a_lim", "a_tot", "a_out", "a_out2", "a_ovd", "a_ovd2", "a_inst", "a_inst2")
)
_E08_CLS_ANY = " OR ".join(
    f"{n} IS NOT NULL"
    for n in ("c_start", "c_rep", "c_end", "c_lim", "c_tot", "c_out", "c_ovd", "c_inst", "c_inst2")
)
_E08_D2_NAMES = tuple(
    f"{p}_d2_{n}"
    for p in ("act", "cls")
    for n in ("months", "min_m_ago", "max_dpd", "max_dpd_6m", "max_ovd")
)


def _e08_slot_select(slot: str) -> str:
    """Create 1 node per (case_id, num_group1, slot) iff COALESCE(date_ok, TRUE) AND (has_d1 OR d2_months > 0)."""
    act = slot == "act"
    c = (
        dict(
            start="a_start",
            end="a_end",
            rep="NULL::DATE",
            tot="a_tot",
            lim="a_lim",
            out="a_out",
            out2="a_out2",
            ovd="a_ovd",
            ovd2="a_ovd2",
            inst="a_inst",
            inst2="a_inst2",
        )
        if act
        else dict(
            start="c_start",
            end="c_end",
            rep="c_rep",
            tot="c_tot",
            lim="c_lim",
            out="c_out",
            out2="NULL::DOUBLE",
            ovd="c_ovd",
            ovd2="NULL::DOUBLE",
            inst="c_inst",
            inst2="c_inst2",
        )
    )
    mx = (
        lambda a, b: f"CASE WHEN {a} IS NULL AND {b} IS NULL THEN NULL ELSE GREATEST(COALESCE({a}, 0.0), COALESCE({b}, 0.0), 0.0) END"  # noqa: E731
    )
    return (
        f"SELECT case_id, num_group1, t0, {1 if act else 0} AS is_active, {c['start']} AS start_d, {c['rep']} AS rep_d, {c['end']} AS end_d, "
        f"date_diff('day', {c['start']}, t0) AS days_since_start, {mx(c['tot'], c['lim'])} AS exposure, {mx(c['out'], c['out2'])} AS outstanding, "
        f"{mx(c['ovd'], c['ovd2'])} AS d1_overdue, {mx(c['inst'], c['inst2'])} AS instalment, {slot}_has_d1 AS has_d1, "
        f"COALESCE({slot}_d2_months, 0) AS d2_months, {slot}_d2_min_m_ago AS d2_min_m_ago, {slot}_d2_max_dpd AS d2_max_dpd, "
        f"{slot}_d2_max_dpd_6m AS d2_max_dpd_6m, {slot}_d2_max_ovd AS d2_max_ovd FROM f2 "
        f"WHERE COALESCE({slot}_date_ok, TRUE) AND (COALESCE({slot}_has_d1, FALSE) OR COALESCE({slot}_d2_months, 0) > 0)"
    )


def _e08_ln1p(expr: str) -> str:
    return f"CASE WHEN ({expr}) IS NULL THEN NULL ELSE LN(1 + GREATEST(({expr}), 0)) END"


_E08_X_EXPR: tuple[str, ...] = (
    _e08_ln1p("days_since_start"),
    "CASE WHEN is_active = 0 THEN "
    + _e08_ln1p("date_diff('day', rep_d, t0)")
    + " ELSE "
    + _e08_ln1p("date_diff('day', t0, end_d)")
    + " END",
    "LN(1 + exposure)",
    "LN(1 + outstanding)",
    "LN(1 + d1_overdue)",
    "LN(1 + instalment)",
    "LN(1 + d2_months)",
    "CASE WHEN d2_months > 0 THEN LN(1 + d2_min_m_ago) END",
    _e08_ln1p("d2_max_dpd"),
    _e08_ln1p("d2_max_dpd_6m"),
    "is_active",
    "COALESCE(has_d1, FALSE)::INTEGER",
    "(d2_months > 0)::INTEGER",
    "(COALESCE(d2_max_dpd_6m, 0) > 0)::INTEGER",
    "(COALESCE(d1_overdue, 0) > 0 OR COALESCE(d2_max_ovd, 0) > 0)::INTEGER",
    "(COALESCE(outstanding, 0) > 0.8 * COALESCE(exposure, 0) AND COALESCE(exposure, 0) > 0)::INTEGER",
)

_E08_STATIC_SQL = f"""
WITH st AS (
  SELECT case_id, COUNT(*) AS total_nodes, COUNT(*) FILTER (WHERE has_d1 AND d2_months > 0) AS matched,
         MAX(d2_max_dpd_6m) FILTER (WHERE is_active = 1) AS act_dpd6,
         MAX(d2_max_dpd_6m) FILTER (WHERE is_active = 0) AS cls_dpd6,
         MIN(d2_min_m_ago) FILTER (WHERE d2_months > 0) AS min_m,
         AVG(CASE WHEN COALESCE(d2_max_dpd_6m, 0) > 0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE d2_months > 0) AS ratio,
         SUM(LN(1 + outstanding) * d2_max_dpd) FILTER (WHERE outstanding IS NOT NULL AND d2_max_dpd IS NOT NULL)
           / NULLIF(SUM(LN(1 + outstanding)) FILTER (WHERE outstanding IS NOT NULL AND d2_max_dpd IS NOT NULL), 0) AS dwdpd,
         MAX(d2_max_dpd) FILTER (WHERE COALESCE(outstanding, 0) > 0.8 * COALESCE(exposure, 0) AND COALESCE(exposure, 0) > 0) AS hu_dpd
  FROM _e08_nodes GROUP BY case_id
)
SELECT CAST(s.case_id AS BIGINT) AS case_id,
       s.t0 AS date_decision,
       CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
       COALESCE(st.total_nodes, 0)::INTEGER AS total_nodes,
       (COALESCE(st.total_nodes, 0) >= {E08_K_MAX})::FLOAT AS e08_cba_capped,
       COALESCE(st.matched, 0)::FLOAT AS e08_static_d1_d2_matched_count,
       st.act_dpd6::FLOAT AS e08_static_act_dpd_6m_max,
       st.cls_dpd6::FLOAT AS e08_static_cls_dpd_6m_max,
       st.min_m::FLOAT AS e08_static_min_months_ago,
       st.ratio::FLOAT AS e08_static_recent6m_dpd_contract_ratio,
       st.dwdpd::FLOAT AS e08_static_debt_weighted_dpd,
       st.hu_dpd::FLOAT AS e08_static_high_util_dpd_max
FROM _e08_part s LEFT JOIN st ON st.case_id = s.case_id
"""

_E08_NODES_OUT_SQL = (
    "SELECT CAST(case_id AS BIGINT) AS case_id, CAST(rn AS BIGINT) AS rn, "
    + ", ".join(f"({expr})::FLOAT AS x{i}" for i, expr in enumerate(_E08_X_EXPR))
    + f" FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY is_active DESC, COALESCE(d2_min_m_ago, 9999) ASC, "
    f"COALESCE(days_since_start, 999999) ASC, COALESCE(exposure, -1.0) DESC, num_group1 ASC) AS rn FROM _e08_nodes) "
    f"WHERE rn <= {E08_K_MAX} ORDER BY case_id ASC, rn ASC"
)

_E08_AUDIT_SQL = """
SELECT COUNT(*) AS nodes_total,
       COUNT(*) FILTER (WHERE is_active = 1) AS nodes_active,
       COUNT(*) FILTER (WHERE is_active = 0) AS nodes_closed,
       COUNT(*) FILTER (WHERE is_active = 0 AND rep_d IS NOT NULL AND date_diff('day', t0, rep_d) >= 0) AS closed_nodes_with_post_t0_repayment,
       COUNT(*) FILTER (WHERE start_d IS NOT NULL AND date_diff('day', t0, start_d) >= 0) AS nodes_with_start_ge_t0,
       COUNT(*) FILTER (WHERE d2_min_m_ago IS NOT NULL AND d2_min_m_ago < 1) AS nodes_d2_not_before_t0,
       COUNT(*) FILTER (WHERE has_d1 AND d2_months > 0) AS nodes_matched_d1_d2
FROM _e08_nodes
"""

_E08_AUDIT_D1_SQL = """
SELECT COALESCE(SUM(d1_rows), 0) AS d1_rows_raw,
       COALESCE(SUM(d1_rows - 1), 0) AS d1_duplicate_rows,
       COUNT(*) FILTER (WHERE c_rep IS NOT NULL AND date_diff('day', t0, c_rep) >= 0) AS closed_slots_post_t0_repayment_dropped,
       COUNT(*) FILTER (WHERE c_start IS NOT NULL AND date_diff('day', t0, c_start) >= 0) AS closed_slots_post_t0_start_dropped
FROM _e08_d1
"""


def compute_e08_formula_hash() -> str:
    """Deterministic SHA-256 over E08_SPEC_ID, K_MAX, feature lists, source cols, and node/static SQL."""
    payload = {
        "spec_id": E08_SPEC_ID,
        "k_max": E08_K_MAX,
        "cba_features": list(CBA_FEATURE_NAMES),
        "e08_8_features": list(E08_8_FEATURES),
        "cba1_cols": list(E08_CBA1_COLS),
        "cba2_cols": list(E08_CBA2_COLS),
        "static_sql": _E08_STATIC_SQL.strip(),
        "nodes_out_sql": _E08_NODES_OUT_SQL.strip(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def count_e08_pit_violations(
    con: duckdb.DuckDBPyConnection,
    bureau_a1: str,
    bureau_a2: str,
    anchor_view: str,
) -> dict[str, int]:
    """Independent whole-cohort audit verifying 0 D2 month PIT violations and counting dropped post-T0 D1 candidates."""
    act_ok, cls_ok = bureau_a2_slot_predicates(t0_col="date_decision", alias="a", t0_alias="s")
    dist = lambda y, m: f"(TRY_CAST(a.{y} AS BIGINT) - YEAR(s.date_decision)) * 12 + (TRY_CAST(a.{m} AS BIGINT) - MONTH(s.date_decision))"  # noqa: E731
    d2 = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE {act_ok}), COUNT(*) FILTER (WHERE {cls_ok}), "
        f"COUNT(*) FILTER (WHERE ({act_ok}) AND {dist('pmts_year_1139T', 'pmts_month_158T')} >= 0), "
        f"COUNT(*) FILTER (WHERE ({cls_ok}) AND {dist('pmts_year_507T', 'pmts_month_706T')} >= 0) "
        f"FROM {bureau_a2} a JOIN {anchor_view} s ON a.case_id = s.case_id"
    ).fetchone()
    d1 = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE TRY_CAST(CAST(c.dateofrealrepmt_138D AS VARCHAR) AS DATE) IS NOT NULL "
        f"AND date_diff('day', CAST(s.date_decision AS DATE), TRY_CAST(CAST(c.dateofrealrepmt_138D AS VARCHAR) AS DATE)) >= 0), "
        f"COUNT(*) FILTER (WHERE TRY_CAST(CAST(c.dateofcredstart_181D AS VARCHAR) AS DATE) IS NOT NULL "
        f"AND date_diff('day', CAST(s.date_decision AS DATE), TRY_CAST(CAST(c.dateofcredstart_181D AS VARCHAR) AS DATE)) >= 0), "
        f"COUNT(*) FILTER (WHERE TRY_CAST(CAST(c.dateofcredstart_739D AS VARCHAR) AS DATE) IS NOT NULL "
        f"AND date_diff('day', CAST(s.date_decision AS DATE), TRY_CAST(CAST(c.dateofcredstart_739D AS VARCHAR) AS DATE)) >= 0) "
        f"FROM {bureau_a1} c JOIN {anchor_view} s ON c.case_id = s.case_id"
    ).fetchone()
    return {
        "d2_act_slots_kept": int(d2[0]),
        "d2_cls_slots_kept": int(d2[1]),
        "d2_act_violations": int(d2[2]),
        "d2_cls_violations": int(d2[3]),
        "d1_raw_rows_closed_repayment_ge_t0": int(d1[0]),
        "d1_raw_rows_closed_start_ge_t0": int(d1[1]),
        "d1_raw_rows_active_start_ge_t0": int(d1[2]),
    }


def extract_cba_and_e08_static_cohort(
    con: duckdb.DuckDBPyConnection,
    ctx: CohortBuildContext,
    *,
    cba_contract_out_path: Path,
    e08_static_out_path: Path,
    n_partitions: int = 8,
    run_independent_audit: bool = True,
) -> dict[str, Any]:
    """Single-pass extraction of `cba_contract_t0.parquet` (capped <=20) and `e08_static.parquet` (uncapped static8)."""
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")
    cba_contract_out_path = Path(cba_contract_out_path)
    e08_static_out_path = Path(e08_static_out_path)
    assert_no_test_perimeter(cba_contract_out_path)
    assert_no_test_perimeter(e08_static_out_path)

    anchor = create_cohort_anchor_view(con, ctx, view_name="_e08_anchor")
    v_a1, a1_raw_nf = open_authorized_source(
        con,
        "credit_bureau_a_1",
        ctx,
        view_name="_src_e08_a1",
        columns=E08_CBA1_COLS,
        run_dq_check=False,
    )
    v_a2, a2_raw_nf = open_authorized_source(
        con,
        "credit_bureau_a_2",
        ctx,
        view_name="_src_e08_a2",
        columns=E08_CBA2_COLS,
        run_dq_check=False,
    )

    act_ok, cls_ok = bureau_a2_slot_predicates(t0_col="t0", alias="a", t0_alias="s")
    d2_sql = f"""
    CREATE OR REPLACE TEMP TABLE _e08_d2 AS
    WITH r AS (
      SELECT a.case_id, a.num_group1, s.m0,
             a.pmts_dpd_1073P AS a_dpd, a.pmts_overdue_1140A AS a_ovd,
             a.pmts_dpd_303P AS c_dpd, a.pmts_overdue_1152A AS c_ovd,
             TRY_CAST(a.pmts_year_1139T AS BIGINT) * 12 + TRY_CAST(a.pmts_month_158T AS BIGINT) AS m_act,
             TRY_CAST(a.pmts_year_507T AS BIGINT) * 12 + TRY_CAST(a.pmts_month_706T AS BIGINT) AS m_cls,
             {act_ok} AS act_ok, {cls_ok} AS cls_ok
      FROM {v_a2} a JOIN _e08_part s ON a.case_id = s.case_id
    )
    SELECT case_id, num_group1,
      COUNT(*) FILTER (WHERE act_ok) AS act_d2_months, MIN(m0 - m_act) FILTER (WHERE act_ok) AS act_d2_min_m_ago,
      MAX(a_dpd) FILTER (WHERE act_ok AND isfinite(a_dpd)) AS act_d2_max_dpd,
      MAX(a_dpd) FILTER (WHERE act_ok AND (m0 - m_act) <= 6 AND isfinite(a_dpd)) AS act_d2_max_dpd_6m,
      MAX(a_ovd) FILTER (WHERE act_ok AND isfinite(a_ovd)) AS act_d2_max_ovd,
      COUNT(*) FILTER (WHERE cls_ok) AS cls_d2_months, MIN(m0 - m_cls) FILTER (WHERE cls_ok) AS cls_d2_min_m_ago,
      MAX(c_dpd) FILTER (WHERE cls_ok AND isfinite(c_dpd)) AS cls_d2_max_dpd,
      MAX(c_dpd) FILTER (WHERE cls_ok AND (m0 - m_cls) <= 6 AND isfinite(c_dpd)) AS cls_d2_max_dpd_6m,
      MAX(c_ovd) FILTER (WHERE cls_ok AND isfinite(c_ovd)) AS cls_d2_max_ovd
    FROM r WHERE act_ok OR cls_ok GROUP BY case_id, num_group1
    """

    d1_exprs = ", ".join(
        f"{_e08_date(src) if typ == 'DATE' else _e08_num(src)} AS {name}" for name, src, typ in _E08_D1_COLS
    )
    d1_sql = (
        f"CREATE OR REPLACE TEMP TABLE _e08_d1 AS WITH r AS (SELECT c.case_id, c.num_group1, s.t0, {d1_exprs} "
        f"FROM {v_a1} c JOIN _e08_part s ON c.case_id = s.case_id) "
        f"SELECT case_id, num_group1, COUNT(*) AS d1_rows, MAX(t0) AS t0, "
        + ", ".join(f"MAX({name}) AS {name}" for name, _, _ in _E08_D1_COLS)
        + " FROM r GROUP BY case_id, num_group1"
    )

    nodes_sql = (
        "CREATE OR REPLACE TEMP TABLE _e08_nodes AS WITH j AS ("
        "SELECT COALESCE(d1.case_id, d2.case_id) AS case_id, COALESCE(d1.num_group1, d2.num_group1) AS num_group1, s.t0, "
        + ", ".join(f"d1.{n}" for n, _, _ in _E08_D1_COLS)
        + ", "
        + ", ".join(f"d2.{n}" for n in _E08_D2_NAMES)
        + " FROM _e08_d1 d1 FULL OUTER JOIN _e08_d2 d2 ON d1.case_id = d2.case_id AND d1.num_group1 = d2.num_group1 "
        "JOIN _e08_part s ON s.case_id = COALESCE(d1.case_id, d2.case_id)), "
        "f1 AS (SELECT *, (a_start IS NULL OR a_start < t0) AS act_date_ok, (c_start IS NULL OR c_start < t0) AS cls_start_ok, "
        "(c_rep IS NULL OR c_rep < t0) AS cls_repmt_ok FROM j), "
        f"f2 AS (SELECT *, (cls_start_ok AND cls_repmt_ok) AS cls_date_ok, (act_date_ok AND ({_E08_ACT_ANY})) AS act_has_d1, "
        f"((cls_start_ok AND cls_repmt_ok) AND ({_E08_CLS_ANY})) AS cls_has_d1 FROM f1) "
        + _e08_slot_select("act")
        + " UNION ALL "
        + _e08_slot_select("cls")
    )

    cba_contract_out_path.parent.mkdir(parents=True, exist_ok=True)
    e08_static_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cba = cba_contract_out_path.with_suffix(".tmp.parquet")
    tmp_static = e08_static_out_path.with_suffix(".tmp.parquet")
    for p in (tmp_cba, tmp_static):
        if p.exists():
            p.unlink()

    cba_schema = pa.schema([("case_id", pa.int64()), ("rn", pa.int64())] + [(f"x{i}", pa.float32()) for i in range(E08_D_CBA)])
    static_parts: list[pd.DataFrame] = []
    audit: dict[str, int] = {}
    cba_rows_total = 0

    writer = pq.ParquetWriter(tmp_cba, cba_schema, compression="zstd")
    try:
        for k in range(n_partitions):
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE _e08_part AS "
                f"SELECT CAST(case_id AS BIGINT) AS case_id, CAST(date_decision AS DATE) AS t0, "
                f"CAST(WEEK_NUM AS BIGINT) AS WEEK_NUM, YEAR(CAST(date_decision AS DATE)) * 12 + MONTH(CAST(date_decision AS DATE)) AS m0 "
                f"FROM {anchor} WHERE MOD(case_id, ?) = ?",
                [n_partitions, k],
            )
            con.execute(d2_sql)
            con.execute(d1_sql)
            con.execute(nodes_sql)
            static_parts.append(con.execute(_E08_STATIC_SQL).df())
            for sql in (_E08_AUDIT_SQL, _E08_AUDIT_D1_SQL):
                row = con.execute(sql).df().iloc[0]
                for key, val in row.items():
                    audit[key] = audit.get(key, 0) + int(val)
            nodes_df = con.execute(_E08_NODES_OUT_SQL).df()
            cba_rows_total += len(nodes_df)
            if len(nodes_df) > 0:
                tbl = pa.Table.from_pandas(nodes_df, schema=cba_schema, preserve_index=False)
                writer.write_table(tbl)
            for t in ("_e08_d2", "_e08_d1", "_e08_nodes", "_e08_part"):
                con.execute(f"DROP TABLE IF EXISTS {t}")
            gc.collect()
    finally:
        writer.close()

    if (
        audit.get("closed_nodes_with_post_t0_repayment", 0) != 0
        or audit.get("nodes_with_start_ge_t0", 0) != 0
        or audit.get("nodes_d2_not_before_t0", 0) != 0
    ):
        if tmp_cba.exists():
            tmp_cba.unlink()
        raise RuntimeError(f"E08 extraction node-level PIT audit FAILED: {audit}")

    static_full = pd.concat(static_parts, ignore_index=True).sort_values("case_id", kind="stable").reset_index(drop=True)
    n_anchor = int(con.execute(f"SELECT COUNT(*) FROM {anchor}").fetchone()[0])
    if len(static_full) != n_anchor or static_full["case_id"].duplicated().any():
        if tmp_cba.exists():
            tmp_cba.unlink()
        raise RuntimeError(f"e08_static row conservation failed: got {len(static_full)}, expected {n_anchor}")

    static_schema = pa.schema(
        [
            ("case_id", pa.int64()),
            ("date_decision", pa.date32()),
            ("WEEK_NUM", pa.int64()),
            ("total_nodes", pa.int32()),
        ]
        + [(col, pa.float32()) for col in E08_8_FEATURES]
    )
    static_full["date_decision"] = pd.to_datetime(static_full["date_decision"]).dt.date
    static_table = pa.Table.from_pandas(
        static_full[["case_id", "date_decision", "WEEK_NUM", "total_nodes", *E08_8_FEATURES]],
        schema=static_schema,
        preserve_index=False,
    )
    pq.write_table(static_table, tmp_static, compression="zstd")

    assert_no_forbidden_label_columns_in_parquet(tmp_cba)
    assert_no_forbidden_label_columns_in_parquet(tmp_static)
    tmp_cba.replace(cba_contract_out_path)
    tmp_static.replace(e08_static_out_path)

    independent_audit = count_e08_pit_violations(con, v_a1, v_a2, anchor) if run_independent_audit else {}
    if independent_audit and (
        independent_audit.get("d2_act_violations", 0) != 0 or independent_audit.get("d2_cls_violations", 0) != 0
    ):
        raise RuntimeError(f"E08 independent whole-cohort D2 PIT audit FAILED: {independent_audit}")

    return {
        "spec_id": E08_SPEC_ID,
        "formula_hash": compute_e08_formula_hash(),
        "e08_static_rows": int(len(static_full)),
        "cba_contract_rows": int(cba_rows_total),
        "a1_raw_nonfinite": a1_raw_nf,
        "a2_raw_nonfinite": a2_raw_nf,
        "node_audit": audit,
        "independent_pit_audit": independent_audit,
    }
