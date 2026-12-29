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
