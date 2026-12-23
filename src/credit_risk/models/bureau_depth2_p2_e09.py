"""P2/E09 (SPEC-P2-E09-BUREAU-DEPTH2-V3): 28 two-level Depth-2 features from credit_bureau_a_2 / credit_bureau_b_2.

Level 1 groups the child rows of one parent (`case_id, num_group1`); level 2 aggregates the parents of one case without weighting.
The point-in-time (PIT) filters are fail-closed and use integer month arithmetic (`year * 12 + month < m0`, never a tuple compare):

* Bureau A has two payment slots per row: `act_ok` (pmts_month_158T / pmts_year_1139T) and `cls_ok` (pmts_month_706T / pmts_year_507T).
* Bureau B stamps `pmts_date_1107D` with the 15th of the month, so it is compared by month as well (the T0 month itself is excluded).
* `WHERE act_ok OR cls_ok` / `WHERE b_ok` run BEFORE `GROUP BY case_id, num_group1`, so parents without any PIT row never reach the shape counters.

The caller passes the locked scaffold (case_id, date_decision): only those cases are read (INNER JOIN as soon as the source is scanned), the
output follows the scaffold row order, and the work is split into `n_partitions` passes `MOD(case_id, n) = k` to stay inside 1.5 GB of DuckDB RAM.
Diagnostics (raw rows, PIT rows, coverage state) are returned separately and are never predictors.
"""

from __future__ import annotations

import gc
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SPEC_ID = "SPEC-P2-E09-BUREAU-DEPTH2-V3"

# (column, slot): the slot decides which PIT flag filters the column.
A_NUM = [("pmts_dpd_1073P", "act"), ("pmts_overdue_1140A", "act"), ("pmts_dpd_303P", "cls"), ("pmts_overdue_1152A", "cls")]
A_CAT = [("collater_typofvalofguarant_298M", "act"), ("collaterals_typeofguarante_669M", "act"), ("subjectroles_name_838M", "act"),
         ("collater_typofvalofguarant_407M", "cls"), ("collaterals_typeofguarante_359M", "cls"), ("subjectroles_name_541M", "cls")]
B_NUM = [("pmts_dpdvalue_108P", "b"), ("pmts_pmtsoverdue_635A", "b")]
SLOT_FLAG = {"act": "act_ok", "cls": "cls_ok", "b": "b_ok"}
A_SLOT_COLS = ["pmts_month_158T", "pmts_year_1139T", "pmts_month_706T", "pmts_year_507T"]
SOURCE_A = [c for c, _ in A_NUM] + [c for c, _ in A_CAT] + A_SLOT_COLS
SOURCE_B = [c for c, _ in B_NUM] + ["pmts_date_1107D"]

M0 = "YEAR(TRY_CAST(date_decision AS DATE)) * 12 + MONTH(TRY_CAST(date_decision AS DATE))"
# Fail-closed: a NULL month / year / T0, a month outside 1..12 or an unparsable date all evaluate to FALSE.
ACT_OK = "COALESCE(pmts_month_158T BETWEEN 1 AND 12 AND TRY_CAST(pmts_year_1139T AS BIGINT) * 12 + TRY_CAST(pmts_month_158T AS BIGINT) < m0, FALSE)"
CLS_OK = "COALESCE(pmts_month_706T BETWEEN 1 AND 12 AND TRY_CAST(pmts_year_507T AS BIGINT) * 12 + TRY_CAST(pmts_month_706T AS BIGINT) < m0, FALSE)"
B_OK = "COALESCE(YEAR(TRY_CAST(pmts_date_1107D AS DATE)) * 12 + MONTH(TRY_CAST(pmts_date_1107D AS DATE)) < m0, FALSE)"

SHAPE_A = ["cba2_observed_parent_count", "cba2_mean_child_rows_per_parent"]
SHAPE_B = ["cbb2_observed_parent_count", "cbb2_mean_child_rows_per_parent"]
SHAPE = SHAPE_A + SHAPE_B  # the only four features filled with 0.0 when a case has no PIT row


def _num_names(prefix: str, cols: list[tuple[str, str]], slot: str | None = None) -> list[str]:
    return [f"{prefix}_{c}_parent_{s}" for c, sl in cols if slot in (None, sl) for s in ("max_max", "mean_mean", "mean_std")]


A_FEATURES = SHAPE_A + _num_names("cba2", A_NUM, "act") + _num_names("cba2", A_NUM, "cls") + [f"cba2_{c}_parent_distinct_mean" for c, _ in A_CAT]
B_FEATURES = SHAPE_B + _num_names("cbb2", B_NUM)
FEATURES = A_FEATURES + B_FEATURES  # 20 + 8 = 28, all float32
CONTENT = [f for f in FEATURES if f not in SHAPE]  # 24 columns that stay NaN when there is no PIT row
DIAG = ["diag_cba2_raw_rows", "diag_cba2_pit_rows", "diag_cba2_coverage_state", "diag_cbb2_raw_rows", "diag_cbb2_pit_rows", "diag_cbb2_coverage_state"]
NO_RAW_SOURCE, PIT_FILTERED_EMPTY, COVERED_PIT = 0, 1, 2
assert len(A_FEATURES) == 20 and len(B_FEATURES) == 8 and len(CONTENT) == 24 and len(set(FEATURES)) == 28


def make_connection(spill_dir: Path) -> duckdb.DuckDBPyConnection:
    """DuckDB bounded to 1.5 GB / 2 threads with its own spill directory (plan B7)."""
    spill_dir.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(config={"memory_limit": "1500MB", "threads": 2, "preserve_insertion_order": False,
                                  "temp_directory": str(spill_dir), "max_temp_directory_size": "20GB"})


def _parents_sql(source: str, flags: str, where: str, num: list[tuple[str, str]], cat: list[tuple[str, str]]) -> str:
    """Level 1: one row per surviving parent. The WHERE is applied to the child rows BEFORE the GROUP BY."""
    cols = ["COUNT(*) AS child_rows"]
    for c, slot in num:
        ok = f"{SLOT_FLAG[slot]} AND isfinite({c})"
        cols += [f"MAX({c}) FILTER (WHERE {ok}) AS mx_{c}", f"AVG({c}) FILTER (WHERE {ok}) AS mn_{c}"]
    for c, slot in cat:
        cols.append(f"NULLIF(COUNT(DISTINCT {c}) FILTER (WHERE {SLOT_FLAG[slot]} AND {c} IS NOT NULL AND trim({c}) <> ''), 0) AS ds_{c}")
    return f"SELECT case_id, num_group1, {', '.join(cols)} FROM (SELECT {flags} FROM {source}) t WHERE {where} GROUP BY case_id, num_group1"


def _cases_sql(prefix: str, parents: str, num: list[tuple[str, str]], cat: list[tuple[str, str]]) -> str:
    """Level 2: unweighted aggregation of the parents of one case (population std over the parent means)."""
    cols = ["SUM(child_rows)::BIGINT AS pit_rows", f"COUNT(*)::FLOAT AS {prefix}_observed_parent_count", f"AVG(child_rows)::FLOAT AS {prefix}_mean_child_rows_per_parent"]
    for c, _ in num:
        cols += [f"MAX(mx_{c})::FLOAT AS {prefix}_{c}_parent_max_max", f"AVG(mn_{c})::FLOAT AS {prefix}_{c}_parent_mean_mean",
                 f"STDDEV_POP(mn_{c})::FLOAT AS {prefix}_{c}_parent_mean_std"]
    cols += [f"AVG(ds_{c})::FLOAT AS {prefix}_{c}_parent_distinct_mean" for c, _ in cat]
    return f"SELECT case_id, {', '.join(cols)} FROM ({parents}) GROUP BY case_id"


def _partition_sql(bureau_a: str, bureau_b: str) -> str:
    """One pass over the cases in the temp table `s` (case_id, m0). Both bureaus are joined to `s` as soon as they are scanned."""
    a_src, b_src = f"{bureau_a} a JOIN s ON a.case_id = s.case_id", f"{bureau_b} b JOIN s ON b.case_id = s.case_id"
    a_flags = f"a.case_id, a.num_group1, {', '.join(f'a.{c}' for c in SOURCE_A)}, {ACT_OK} AS act_ok, {CLS_OK} AS cls_ok"
    b_flags = f"b.case_id, b.num_group1, {', '.join(f'b.{c}' for c in SOURCE_B)}, {B_OK} AS b_ok"
    ca = _cases_sql("cba2", _parents_sql(a_src, a_flags, "act_ok OR cls_ok", A_NUM, A_CAT), A_NUM, A_CAT)
    cb = _cases_sql("cbb2", _parents_sql(b_src, b_flags, "b_ok", B_NUM, []), B_NUM, [])
    select = [f"COALESCE({'ca' if f.startswith('cba2') else 'cb'}.{f}, 0.0)::FLOAT AS {f}" if f in SHAPE else f"{'ca' if f.startswith('cba2') else 'cb'}.{f}" for f in FEATURES]
    for p, t in (("cba2", "a"), ("cbb2", "b")):
        raw, pit = f"COALESCE(r{t}.raw_rows, 0)", f"COALESCE(c{t}.pit_rows, 0)"
        select += [f"{raw}::INTEGER AS diag_{p}_raw_rows", f"{pit}::INTEGER AS diag_{p}_pit_rows",
                   f"CASE WHEN {raw} = 0 THEN {NO_RAW_SOURCE} WHEN {pit} = 0 THEN {PIT_FILTERED_EMPTY} ELSE {COVERED_PIT} END::TINYINT AS diag_{p}_coverage_state"]
    raw_a = f"SELECT a.case_id, COUNT(*)::BIGINT AS raw_rows FROM {a_src} GROUP BY a.case_id"
    raw_b = f"SELECT b.case_id, COUNT(*)::BIGINT AS raw_rows FROM {b_src} GROUP BY b.case_id"
    return (f"WITH ca AS ({ca}), cb AS ({cb}), ra AS ({raw_a}), rb AS ({raw_b}) SELECT s.case_id, {', '.join(select)} FROM s "
            "LEFT JOIN ca ON ca.case_id = s.case_id LEFT JOIN cb ON cb.case_id = s.case_id "
            "LEFT JOIN ra ON ra.case_id = s.case_id LEFT JOIN rb ON rb.case_id = s.case_id")


def _clean_scaffold(scaffold: pd.DataFrame) -> pd.DataFrame:
    if "case_id" not in scaffold or "date_decision" not in scaffold:
        raise ValueError("scaffold needs case_id and date_decision")
    sc = scaffold[["case_id", "date_decision"]].reset_index(drop=True)
    if sc["case_id"].isna().any() or sc["case_id"].duplicated().any():
        raise ValueError("scaffold case_id must be non-null and unique")
    return sc.astype({"case_id": "int64"})


def extract_depth2(con: duckdb.DuckDBPyConnection, bureau_a: str, bureau_b: str, scaffold: pd.DataFrame, n_partitions: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (features, diagnostics), both with `case_id` first and in the row order of `scaffold`.

    `bureau_a` / `bureau_b` are table or view names visible in `con` (case_id, num_group1 and the columns above). Source rows whose
    case_id is not in the scaffold are never selected, so no other split can reach the output.
    """
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")
    sc = _clean_scaffold(scaffold)
    con.register("_p2_scaffold_df", sc)
    con.execute(f"CREATE OR REPLACE TEMP TABLE _p2_scaf AS SELECT case_id, {M0} AS m0 FROM _p2_scaffold_df")
    sql, parts = _partition_sql(bureau_a, bureau_b), []
    try:
        for k in range(n_partitions):
            con.execute("CREATE OR REPLACE TEMP TABLE s AS SELECT case_id, m0 FROM _p2_scaf WHERE MOD(case_id, ?) = ?", [n_partitions, k])
            parts.append(con.execute(sql).df())
            gc.collect()
    finally:
        for t in ("s", "_p2_scaf"):
            con.execute(f"DROP TABLE IF EXISTS {t}")
        con.unregister("_p2_scaffold_df")
    out = pd.concat(parts, ignore_index=True)
    if len(out) != len(sc) or out["case_id"].duplicated().any():
        raise RuntimeError(f"depth2 output has {len(out)} rows for {len(sc)} scaffold cases")
    out = out.iloc[np.argsort(pd.Series(np.arange(len(sc)), index=sc["case_id"]).loc[out["case_id"]].to_numpy(), kind="stable")].reset_index(drop=True)
    return out[["case_id"] + FEATURES], out[["case_id"] + DIAG]


def count_pit_violations(con: duckdb.DuckDBPyConnection, bureau_a: str, bureau_b: str, scaffold: pd.DataFrame) -> dict[str, int]:
    """Independent audit of the PIT filter: rows that pass a flag although their slot / payment month is not strictly before the T0 month.

    The month distance is recomputed with a relative formulation (`DATE_DIFF` for Bureau B, `(y - y0) * 12 + (m - m0)` for Bureau A),
    not with the `y * 12 + m < m0` expression of the extraction, and over the whole scaffold in one pass. Expected: all zeros.
    """
    sc = _clean_scaffold(scaffold)
    con.register("_p2_audit_df", sc)
    con.execute("CREATE OR REPLACE TEMP TABLE _p2_audit AS SELECT case_id, TRY_CAST(date_decision AS DATE) AS t0, "
                f"{M0} AS m0 FROM _p2_audit_df")
    try:
        a_dist = lambda y, m: f"(TRY_CAST({y} AS BIGINT) - YEAR(t0)) * 12 + (TRY_CAST({m} AS BIGINT) - MONTH(t0))"  # noqa: E731
        a = con.execute(f"SELECT COUNT(*) FILTER (WHERE {ACT_OK}), COUNT(*) FILTER (WHERE {CLS_OK}), "
                        f"COUNT(*) FILTER (WHERE {ACT_OK} AND {a_dist('pmts_year_1139T', 'pmts_month_158T')} >= 0), "
                        f"COUNT(*) FILTER (WHERE {CLS_OK} AND {a_dist('pmts_year_507T', 'pmts_month_706T')} >= 0) "
                        f"FROM (SELECT a.*, s.t0, s.m0 FROM {bureau_a} a JOIN _p2_audit s ON a.case_id = s.case_id)").fetchone()
        b = con.execute(f"SELECT COUNT(*) FILTER (WHERE {B_OK}), COUNT(*) FILTER (WHERE {B_OK} AND DATE_DIFF('month', t0, TRY_CAST(pmts_date_1107D AS DATE)) >= 0) "
                        f"FROM (SELECT b.*, s.t0, s.m0 FROM {bureau_b} b JOIN _p2_audit s ON b.case_id = s.case_id)").fetchone()
    finally:
        con.execute("DROP TABLE IF EXISTS _p2_audit")
        con.unregister("_p2_audit_df")
    return {"bureau_a_act_slots_kept": int(a[0]), "bureau_a_cls_slots_kept": int(a[1]), "bureau_a_act_violations": int(a[2]),
            "bureau_a_cls_violations": int(a[3]), "bureau_b_rows_kept": int(b[0]), "bureau_b_violations": int(b[1])}
