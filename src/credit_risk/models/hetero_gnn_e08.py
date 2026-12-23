"""E08 (SPEC-E08-HETERO-GNN-V2.1): heterogeneous ego-graph (case + applprev + cba_contract) on the PIT-clean Home Credit relations.

Phase 1 (DuckDB only): `extract_cba` builds one node per bureau-A contract slot by joining `credit_bureau_a_1` (depth 1) to `credit_bureau_a_2`
(depth 2) on `(case_id, num_group1)`, fail-closed `< T0` at slot level (B1: a closed slot repaid on/after T0 loses D1 *and* D2), the 8 static
de-confounding columns and the top-20 contract cap. Phase 2 (PyTorch, no DuckDB): `HeteroEgoGNN` (finite masked softmax, B3) is trained as 5-fold nested
OOF supervised model (folds identical to E06 on the active cases, N1) and as a label-free masked-attribute encoder. Nothing here reads TEST or the
quarantined holdout, labels never enter the SSL branch, no pickle is produced (npy / parquet / JSON / state_dict only).
"""

from __future__ import annotations

import gc
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.format import open_memmap
from sklearn.metrics import roc_auc_score

from credit_risk.models import sequence_e06_e07 as S
from credit_risk.models.sequence_e06_e07 import make_fold_splits

SPEC_ID = "SPEC-E08-HETERO-GNN-V2.1"
K_MAX, H = 20, 32
D_CASE = D_PREV = D_CBA = 16
N_PREV_CONT, N_CBA_CONT = 8, 10  # leading continuous columns of the child feature vectors (the rest are structural flags)
NEG = -1e9  # finite mask value: -inf would turn an all-masked row into NaN (B3)

CASE_COLS = ["requested_credit_amount", "requested_annuity", "main_monthly_income", "applicant_age", "employment_length", "debt_service_ratio",
             "credit_to_income_ratio", "bureau_total_queries"]
CASE_OBS_SRC = CASE_COLS[2:]  # the 6 variables that get an `isfinite` observation flag
CASE_FEATURE_NAMES = CASE_COLS + [f"obs_{c}" for c in CASE_OBS_SRC] + ["log1p_k_prev", "log1p_k_cba"]
CBA_FEATURE_NAMES = ["log_days_since_start", "log_days_repmt_or_rem", "log_credit_exposure", "log_outstanding_debt", "log_d1_overdue_debt", "log_instalment",
                     "log_d2_pit_months", "log_d2_min_m_ago", "log_d2_max_dpd", "log_d2_max_dpd_6m", "is_active_slot", "has_d1_obs", "has_d2_obs",
                     "has_recent_6m_dpd_gt0", "has_any_overdue", "is_high_utilization"]
E08_STATIC_COLS = ["e08_cba_capped", "e08_static_d1_d2_matched_count", "e08_static_act_dpd_6m_max", "e08_static_cls_dpd_6m_max", "e08_static_min_months_ago",
                   "e08_static_recent6m_dpd_contract_ratio", "e08_static_debt_weighted_dpd", "e08_static_high_util_dpd_max"]
STATIC_SHAPE = E08_STATIC_COLS[:2]  # 0.0 when the case has no contract node; the other six stay NaN
E08_SUP_COLS = ["e08_gnn_oof_logit"] + [f"e08_gnn_emb_{i}" for i in range(4)] + ["e08_gnn_prev_logit", "e08_gnn_cba_logit", "e08_gnn_cross_logit_diff",
                                                                                "e08_gnn_cross_cos_sim", "e08_gnn_cba_att_max", "e08_gnn_prev_att_max", "e08_cba_capped"]
E08_SSL_COLS = [f"e08_ssl_emb_{i}" for i in range(8)] + ["e08_ssl_cba_recon_mse", "e08_ssl_prev_recon_mse", "e08_cba_capped"]
E08_GNN_COLS = E08_SUP_COLS + [c for c in E08_SSL_COLS if c not in E08_SUP_COLS]
assert (len(E08_STATIC_COLS), len(E08_SUP_COLS), len(E08_SSL_COLS), len(E08_GNN_COLS)) == (8, 12, 11, 22) and len(CASE_FEATURE_NAMES) == D_CASE
assert len(CBA_FEATURE_NAMES) == D_CBA and len(set(E08_GNN_COLS)) == 22


# ---------------------------------------------------------------------------------------------------------------------
# 1. Phase 1: contract nodes from credit_bureau_a_1 (D1) FULL OUTER JOIN credit_bureau_a_2 (D2), fail-closed `< T0` at slot level
# ---------------------------------------------------------------------------------------------------------------------
def _num(col: str) -> str:
    return f"CASE WHEN isfinite(c.{col}) THEN c.{col} END"


def _date(col: str) -> str:
    return f"TRY_CAST(CAST(c.{col} AS VARCHAR) AS DATE)"


_ACT_OK = ("COALESCE(a.pmts_month_158T BETWEEN 1 AND 12 AND TRY_CAST(a.pmts_year_1139T AS BIGINT) * 12 + TRY_CAST(a.pmts_month_158T AS BIGINT) < s.m0, FALSE)")
_CLS_OK = ("COALESCE(a.pmts_month_706T BETWEEN 1 AND 12 AND TRY_CAST(a.pmts_year_507T AS BIGINT) * 12 + TRY_CAST(a.pmts_month_706T AS BIGINT) < s.m0, FALSE)")

_D2_SQL = f"""
CREATE OR REPLACE TEMP TABLE _e08_d2 AS
WITH r AS (
  SELECT a.case_id, a.num_group1, s.m0, a.pmts_dpd_1073P AS a_dpd, a.pmts_overdue_1140A AS a_ovd, a.pmts_dpd_303P AS c_dpd, a.pmts_overdue_1152A AS c_ovd,
         TRY_CAST(a.pmts_year_1139T AS BIGINT) * 12 + TRY_CAST(a.pmts_month_158T AS BIGINT) AS m_act,
         TRY_CAST(a.pmts_year_507T AS BIGINT) * 12 + TRY_CAST(a.pmts_month_706T AS BIGINT) AS m_cls,
         {_ACT_OK} AS act_ok, {_CLS_OK} AS cls_ok
  FROM {{a2}} a JOIN s ON a.case_id = s.case_id)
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
"""  # the WHERE runs BEFORE the GROUP BY: parents without any PIT month never reach the counters

_D1_COLS = [("a_start", _date("dateofcredstart_739D"), "DATE"), ("a_end", _date("dateofcredend_289D"), "DATE"), ("a_lim", _num("credlmt_935A"), "D"),
            ("a_tot", _num("totalamount_996A"), "D"), ("a_out", _num("totaloutstanddebtvalue_39A"), "D"), ("a_out2", _num("debtoutstand_525A"), "D"),
            ("a_ovd", _num("totaldebtoverduevalue_178A"), "D"), ("a_ovd2", _num("debtoverdue_47A"), "D"), ("a_inst", _num("monthlyinstlamount_332A"), "D"),
            ("a_inst2", _num("instlamount_768A"), "D"),
            ("c_start", _date("dateofcredstart_181D"), "DATE"), ("c_rep", _date("dateofrealrepmt_138D"), "DATE"), ("c_end", _date("dateofcredend_353D"), "DATE"),
            ("c_lim", _num("credlmt_230A"), "D"), ("c_tot", _num("totalamount_6A"), "D"), ("c_out", _num("totaloutstanddebtvalue_668A"), "D"),
            ("c_ovd", _num("totaldebtoverduevalue_718A"), "D"), ("c_inst", _num("monthlyinstlamount_674A"), "D"), ("c_inst2", _num("instlamount_852A"), "D")]
_D1_SQL = ("CREATE OR REPLACE TEMP TABLE _e08_d1 AS WITH r AS (SELECT c.case_id, c.num_group1, s.t0, "
           + ", ".join(f"{e} AS {n}" for n, e, _ in _D1_COLS)
           + " FROM {a1} c JOIN s ON c.case_id = s.case_id) SELECT case_id, num_group1, COUNT(*) AS d1_rows, MAX(t0) AS t0, "  # GROUP BY = fail-closed de-duplication
           + ", ".join(f"MAX({n}) AS {n}" for n, _, _ in _D1_COLS) + " FROM r GROUP BY case_id, num_group1")

_ACT_ANY = " OR ".join(f"{n} IS NOT NULL" for n in ("a_start", "a_end", "a_lim", "a_tot", "a_out", "a_out2", "a_ovd", "a_ovd2", "a_inst", "a_inst2"))
_CLS_ANY = " OR ".join(f"{n} IS NOT NULL" for n in ("c_start", "c_rep", "c_end", "c_lim", "c_tot", "c_out", "c_ovd", "c_inst", "c_inst2"))
_D2_NAMES = [f"{p}_d2_{n}" for p in ("act", "cls") for n in ("months", "min_m_ago", "max_dpd", "max_dpd_6m", "max_ovd")]


def _slot_select(slot: str) -> str:
    """One node per (case_id, num_group1, slot): created iff COALESCE(date_ok, TRUE) AND (has_d1 OR d2_months > 0)."""
    act = slot == "act"
    c = (dict(start="a_start", end="a_end", rep="NULL::DATE", tot="a_tot", lim="a_lim", out="a_out", out2="a_out2", ovd="a_ovd", ovd2="a_ovd2", inst="a_inst", inst2="a_inst2") if act
         else dict(start="c_start", end="c_end", rep="c_rep", tot="c_tot", lim="c_lim", out="c_out", out2="NULL::DOUBLE", ovd="c_ovd", ovd2="NULL::DOUBLE", inst="c_inst", inst2="c_inst2"))
    mx = lambda a, b: f"CASE WHEN {a} IS NULL AND {b} IS NULL THEN NULL ELSE GREATEST(COALESCE({a}, 0.0), COALESCE({b}, 0.0), 0.0) END"  # noqa: E731  (NULL stays NULL)
    return (f"SELECT case_id, num_group1, t0, {1 if act else 0} AS is_active, {c['start']} AS start_d, {c['rep']} AS rep_d, {c['end']} AS end_d, "
            f"date_diff('day', {c['start']}, t0) AS days_since_start, {mx(c['tot'], c['lim'])} AS exposure, {mx(c['out'], c['out2'])} AS outstanding, "
            f"{mx(c['ovd'], c['ovd2'])} AS d1_overdue, {mx(c['inst'], c['inst2'])} AS instalment, {slot}_has_d1 AS has_d1, "
            f"COALESCE({slot}_d2_months, 0) AS d2_months, {slot}_d2_min_m_ago AS d2_min_m_ago, {slot}_d2_max_dpd AS d2_max_dpd, "
            f"{slot}_d2_max_dpd_6m AS d2_max_dpd_6m, {slot}_d2_max_ovd AS d2_max_ovd FROM f2 "
            f"WHERE COALESCE({slot}_date_ok, TRUE) AND (COALESCE({slot}_has_d1, FALSE) OR COALESCE({slot}_d2_months, 0) > 0)")


_NODES_SQL = (
    "CREATE OR REPLACE TEMP TABLE _e08_nodes AS WITH j AS (SELECT COALESCE(d1.case_id, d2.case_id) AS case_id, COALESCE(d1.num_group1, d2.num_group1) AS num_group1, s.t0, "
    + ", ".join(f"d1.{n}" for n, _, _ in _D1_COLS) + ", " + ", ".join(f"d2.{n}" for n in _D2_NAMES)
    + " FROM _e08_d1 d1 FULL OUTER JOIN _e08_d2 d2 ON d1.case_id = d2.case_id AND d1.num_group1 = d2.num_group1 JOIN s ON s.case_id = COALESCE(d1.case_id, d2.case_id)), "
    "f1 AS (SELECT *, (a_start IS NULL OR a_start < t0) AS act_date_ok, (c_start IS NULL OR c_start < t0) AS cls_start_ok, "
    "(c_rep IS NULL OR c_rep < t0) AS cls_repmt_ok FROM j), "
    "f2 AS (SELECT *, (cls_start_ok AND cls_repmt_ok) AS cls_date_ok, "  # B1: a post-T0 repayment drops the whole closed slot
    f"(act_date_ok AND ({_ACT_ANY})) AS act_has_d1, ((cls_start_ok AND cls_repmt_ok) AND ({_CLS_ANY})) AS cls_has_d1 FROM f1) "
    + _slot_select("act") + " UNION ALL " + _slot_select("cls"))

_STATIC_SQL = f"""
WITH st AS (
  SELECT case_id, COUNT(*) AS total_nodes, COUNT(*) FILTER (WHERE has_d1 AND d2_months > 0) AS matched,
         MAX(d2_max_dpd_6m) FILTER (WHERE is_active = 1) AS act_dpd6, MAX(d2_max_dpd_6m) FILTER (WHERE is_active = 0) AS cls_dpd6,
         MIN(d2_min_m_ago) FILTER (WHERE d2_months > 0) AS min_m,
         AVG(CASE WHEN COALESCE(d2_max_dpd_6m, 0) > 0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE d2_months > 0) AS ratio,
         SUM(LN(1 + outstanding) * d2_max_dpd) FILTER (WHERE outstanding IS NOT NULL AND d2_max_dpd IS NOT NULL)
           / NULLIF(SUM(LN(1 + outstanding)) FILTER (WHERE outstanding IS NOT NULL AND d2_max_dpd IS NOT NULL), 0) AS dwdpd,
         MAX(d2_max_dpd) FILTER (WHERE COALESCE(outstanding, 0) > 0.8 * COALESCE(exposure, 0) AND COALESCE(exposure, 0) > 0) AS hu_dpd
  FROM _e08_nodes GROUP BY case_id)
SELECT s.case_id, COALESCE(st.total_nodes, 0)::INTEGER AS total_nodes, (COALESCE(st.total_nodes, 0) >= {K_MAX})::FLOAT AS e08_cba_capped,
       COALESCE(st.matched, 0)::FLOAT AS e08_static_d1_d2_matched_count, st.act_dpd6::FLOAT AS e08_static_act_dpd_6m_max, st.cls_dpd6::FLOAT AS e08_static_cls_dpd_6m_max,
       st.min_m::FLOAT AS e08_static_min_months_ago, st.ratio::FLOAT AS e08_static_recent6m_dpd_contract_ratio, st.dwdpd::FLOAT AS e08_static_debt_weighted_dpd,
       st.hu_dpd::FLOAT AS e08_static_high_util_dpd_max
FROM s LEFT JOIN st ON st.case_id = s.case_id
"""

def _ln1p(e: str) -> str:
    """log(1 + max(e, 0)) that keeps NULL = 'not observed' (DuckDB GREATEST would silently turn NULL into 0)."""
    return f"CASE WHEN ({e}) IS NULL THEN NULL ELSE LN(1 + GREATEST(({e}), 0)) END"


_X_EXPR = [
    _ln1p("days_since_start"),
    "CASE WHEN is_active = 0 THEN " + _ln1p("date_diff('day', rep_d, t0)") + " ELSE " + _ln1p("date_diff('day', t0, end_d)") + " END",
    "LN(1 + exposure)", "LN(1 + outstanding)", "LN(1 + d1_overdue)", "LN(1 + instalment)", "LN(1 + d2_months)",
    "CASE WHEN d2_months > 0 THEN LN(1 + d2_min_m_ago) END", _ln1p("d2_max_dpd"), _ln1p("d2_max_dpd_6m"),
    "is_active", "COALESCE(has_d1, FALSE)::INTEGER", "(d2_months > 0)::INTEGER", "(COALESCE(d2_max_dpd_6m, 0) > 0)::INTEGER",
    "(COALESCE(d1_overdue, 0) > 0 OR COALESCE(d2_max_ovd, 0) > 0)::INTEGER", "(COALESCE(outstanding, 0) > 0.8 * COALESCE(exposure, 0) AND COALESCE(exposure, 0) > 0)::INTEGER"]
_NODES_OUT_SQL = (f"SELECT case_id, rn, " + ", ".join(f"({e})::FLOAT AS x{i}" for i, e in enumerate(_X_EXPR))
                  + f" FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY is_active DESC, COALESCE(d2_min_m_ago, 9999) ASC, "
                  f"COALESCE(days_since_start, 999999) ASC, COALESCE(exposure, -1.0) DESC, num_group1 ASC) AS rn FROM _e08_nodes) WHERE rn <= {K_MAX}")
_AUDIT_SQL = """
SELECT COUNT(*) AS nodes_total, COUNT(*) FILTER (WHERE is_active = 1) AS nodes_active, COUNT(*) FILTER (WHERE is_active = 0) AS nodes_closed,
       COUNT(*) FILTER (WHERE is_active = 0 AND rep_d IS NOT NULL AND date_diff('day', t0, rep_d) >= 0) AS closed_nodes_with_post_t0_repayment,
       COUNT(*) FILTER (WHERE start_d IS NOT NULL AND date_diff('day', t0, start_d) >= 0) AS nodes_with_start_ge_t0,
       COUNT(*) FILTER (WHERE d2_min_m_ago IS NOT NULL AND d2_min_m_ago < 1) AS nodes_d2_not_before_t0,
       COUNT(*) FILTER (WHERE has_d1 AND d2_months > 0) AS nodes_matched_d1_d2 FROM _e08_nodes
"""
_AUDIT_D1_SQL = """
SELECT COALESCE(SUM(d1_rows), 0) AS d1_rows_raw, COALESCE(SUM(d1_rows - 1), 0) AS d1_duplicate_rows,
       COUNT(*) FILTER (WHERE c_rep IS NOT NULL AND date_diff('day', t0, c_rep) >= 0) AS closed_slots_post_t0_repayment_dropped,
       COUNT(*) FILTER (WHERE c_start IS NOT NULL AND date_diff('day', t0, c_start) >= 0) AS closed_slots_post_t0_start_dropped FROM _e08_d1
"""


def _clean_scaffold(scaffold: pd.DataFrame) -> pd.DataFrame:
    if "case_id" not in scaffold or "date_decision" not in scaffold:
        raise ValueError("scaffold needs case_id and date_decision")
    sc = scaffold[["case_id", "date_decision"]].reset_index(drop=True)
    if sc["case_id"].isna().any() or sc["case_id"].duplicated().any():
        raise ValueError("scaffold case_id must be non-null and unique")
    t0 = pd.to_datetime(sc["date_decision"], errors="coerce")
    if t0.isna().any():  # fail-closed: a case without a parseable T0 can never be filtered `< T0`
        raise ValueError("scaffold date_decision must be parseable")
    return pd.DataFrame({"case_id": sc["case_id"].astype("int64"), "date_decision": t0.dt.strftime("%Y-%m-%d")})


def make_connection(spill_dir: Path) -> duckdb.DuckDBPyConnection:
    """The single Phase-1 DuckDB connection: 1.5 GB, 2 threads, own spill directory."""
    spill_dir.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(config={"memory_limit": "1500MB", "threads": 2, "preserve_insertion_order": False, "temp_directory": str(spill_dir),
                                  "max_temp_directory_size": "20GB"})


def extract_cba(con: duckdb.DuckDBPyConnection, bureau_a1: str, bureau_a2: str, scaffold: pd.DataFrame, n_partitions: int = 8,
                sink: Callable[[int, pd.DataFrame], None] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Returns (static8 + total_nodes in the row order of `scaffold`, audit counters). `sink(k, nodes)` receives the top-20 nodes of every hash pass.

    `nodes` columns: case_id, rn (1..20, priority order of the plan), x0..x15 (raw log1p values, NaN = no observation). Only scaffold cases are read.
    """
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")
    sc = _clean_scaffold(scaffold)
    con.register("_e08_scaffold_df", sc)
    con.execute("CREATE OR REPLACE TEMP TABLE _e08_scaf AS SELECT case_id, CAST(date_decision AS DATE) AS t0 FROM _e08_scaffold_df")
    parts: list[pd.DataFrame] = []
    audit: dict[str, int] = {}
    try:
        for k in range(n_partitions):
            con.execute("CREATE OR REPLACE TEMP TABLE s AS SELECT case_id, t0, YEAR(t0) * 12 + MONTH(t0) AS m0 FROM _e08_scaf WHERE MOD(case_id, ?) = ?", [n_partitions, k])
            con.execute(_D2_SQL.format(a2=bureau_a2))
            con.execute(_D1_SQL.format(a1=bureau_a1))
            con.execute(_NODES_SQL)
            parts.append(con.execute(_STATIC_SQL).df())
            for sql in (_AUDIT_SQL, _AUDIT_D1_SQL):
                row = con.execute(sql).df().iloc[0]
                for key, val in row.items():
                    audit[key] = audit.get(key, 0) + int(val)
            if sink is not None:
                sink(k, con.execute(_NODES_OUT_SQL).df())
            for t in ("_e08_d2", "_e08_d1", "_e08_nodes", "s"):
                con.execute(f"DROP TABLE IF EXISTS {t}")
            gc.collect()
    finally:
        con.execute("DROP TABLE IF EXISTS _e08_scaf")
        con.unregister("_e08_scaffold_df")
    out = pd.concat(parts, ignore_index=True)
    if len(out) != len(sc) or out["case_id"].duplicated().any():
        raise RuntimeError(f"cba static output has {len(out)} rows for {len(sc)} scaffold cases")
    order = pd.Series(np.arange(len(sc)), index=sc["case_id"]).loc[out["case_id"]].to_numpy()
    return out.iloc[np.argsort(order, kind="stable")].reset_index(drop=True), audit


def count_e08_pit_violations(con: duckdb.DuckDBPyConnection, bureau_a1: str, bureau_a2: str, scaffold: pd.DataFrame) -> dict[str, int]:
    """Independent whole-scaffold audit of the raw relations, written with other formulations than the extraction (relative month distance, DATE_DIFF).

    Reports the D2 rows that pass a slot flag although their payment month is not strictly before the T0 month (expected 0) and, for D1, how many
    raw closed-slot rows are post-T0 candidates that the extraction must drop (informational; the node-level violations are in the extraction audit).
    """
    sc = _clean_scaffold(scaffold)
    con.register("_e08_audit_df", sc)
    con.execute("CREATE OR REPLACE TEMP TABLE _e08_audit AS SELECT case_id, CAST(date_decision AS DATE) AS t0, YEAR(CAST(date_decision AS DATE)) * 12 + MONTH(CAST(date_decision AS DATE)) AS m0 FROM _e08_audit_df")
    try:
        dist = lambda y, m: f"(TRY_CAST({y} AS BIGINT) - YEAR(t0)) * 12 + (TRY_CAST({m} AS BIGINT) - MONTH(t0))"  # noqa: E731
        act, cls = _ACT_OK.replace("a.", "").replace("s.m0", "m0"), _CLS_OK.replace("a.", "").replace("s.m0", "m0")
        d2 = con.execute(f"SELECT COUNT(*) FILTER (WHERE {act}), COUNT(*) FILTER (WHERE {cls}), COUNT(*) FILTER (WHERE {act} AND {dist('pmts_year_1139T', 'pmts_month_158T')} >= 0), "
                         f"COUNT(*) FILTER (WHERE {cls} AND {dist('pmts_year_507T', 'pmts_month_706T')} >= 0) "
                         f"FROM (SELECT a.*, s.t0, s.m0 FROM {bureau_a2} a JOIN _e08_audit s ON a.case_id = s.case_id)").fetchone()
        d1 = con.execute(f"SELECT COUNT(*) FILTER (WHERE TRY_CAST(CAST(dateofrealrepmt_138D AS VARCHAR) AS DATE) IS NOT NULL AND date_diff('day', t0, TRY_CAST(CAST(dateofrealrepmt_138D AS VARCHAR) AS DATE)) >= 0), "
                         f"COUNT(*) FILTER (WHERE TRY_CAST(CAST(dateofcredstart_181D AS VARCHAR) AS DATE) IS NOT NULL AND date_diff('day', t0, TRY_CAST(CAST(dateofcredstart_181D AS VARCHAR) AS DATE)) >= 0), "
                         f"COUNT(*) FILTER (WHERE TRY_CAST(CAST(dateofcredstart_739D AS VARCHAR) AS DATE) IS NOT NULL AND date_diff('day', t0, TRY_CAST(CAST(dateofcredstart_739D AS VARCHAR) AS DATE)) >= 0) "
                         f"FROM (SELECT c.*, s.t0 FROM {bureau_a1} c JOIN _e08_audit s ON c.case_id = s.case_id)").fetchone()
    finally:
        con.execute("DROP TABLE IF EXISTS _e08_audit")
        con.unregister("_e08_audit_df")
    return {"d2_act_slots_kept": int(d2[0]), "d2_cls_slots_kept": int(d2[1]), "d2_act_violations": int(d2[2]), "d2_cls_violations": int(d2[3]),
            "d1_raw_rows_closed_repayment_ge_t0": int(d1[0]), "d1_raw_rows_closed_start_ge_t0": int(d1[1]), "d1_raw_rows_active_start_ge_t0": int(d1[2])}


# ---------------------------------------------------------------------------------------------------------------------
# 2. Ragged graph arrays (cache on disk, memory-mapped by the Phase-2 workers)
# ---------------------------------------------------------------------------------------------------------------------
GRAPH_FILES = ("case_id", "case_x", "offsets_prev", "x_prev", "obs_prev", "offsets_cba", "x_cba", "obs_cba")


@dataclass
class RaggedHeteroGraph:
    case_id: np.ndarray  # (N,) scaffold order: train_fit, train_stop, validation
    case_x: np.ndarray  # (N, 16) float32
    offsets_prev: np.ndarray  # (N+1,) int64
    x_prev: np.ndarray  # (Ep, 16) float32, z-scored (E06 preprocessor), at most K_MAX most recent events per case
    obs_prev: np.ndarray  # (Ep, 8) uint8: 1 where the continuous attribute is a real observation
    offsets_cba: np.ndarray
    x_cba: np.ndarray  # (Ec, 16) float32, z-scored on TRAIN_FIT nodes, NaN imputed to 0.0
    obs_cba: np.ndarray  # (Ec, 10) uint8

    @property
    def k_prev(self) -> np.ndarray:
        return np.diff(np.asarray(self.offsets_prev))

    @property
    def k_cba(self) -> np.ndarray:
        return np.diff(np.asarray(self.offsets_cba))


def save_graph(graph: RaggedHeteroGraph, directory: Path | str) -> None:
    for f in GRAPH_FILES:
        np.save(Path(directory) / f"{f}.npy", getattr(graph, f))


def load_graph(directory: Path | str, mmap: bool = True) -> RaggedHeteroGraph:
    return RaggedHeteroGraph(**{f: np.load(Path(directory) / f"{f}.npy", mmap_mode="r" if mmap else None) for f in GRAPH_FILES})


def cap_last_k(offsets: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Keep the k LAST (= closest to T0) events of every segment. Returns (new offsets, positions into the old flat arrays)."""
    n = np.diff(offsets)
    keep = np.minimum(n, k)
    new = np.concatenate([[0], np.cumsum(keep)]).astype(np.int64)
    start = offsets[1:] - keep
    pos = np.repeat(start, keep) + (np.arange(new[-1]) - np.repeat(new[:-1], keep))
    return new, pos.astype(np.int64)


def prev_observed_mask(store: S.RaggedSequences) -> np.ndarray:
    """(E, 8) uint8 observation mask of the 8 continuous applprev inputs, computed on the UNcapped sequences."""
    e = len(store.x)
    obs = np.ones((e, N_PREV_CONT), dtype=np.uint8)
    first = np.zeros(e, dtype=bool)
    off = store.offsets
    first[off[:-1][np.diff(off) > 0]] = True
    obs[first, 1] = 0  # no inter-event gap before the first event
    obs[store.x[:, 8] != 1.0, 6:8] = 0  # PIT debt / DPD only observed when has_valid_debt_obs
    return obs


def build_prev_graph(stores: dict[str, S.RaggedSequences], order: tuple[str, ...], k_max: int = K_MAX) -> dict[str, np.ndarray]:
    """Concatenate the per-split E06 stores (in `order`) into one capped CSR: offsets, x, obs, n_ev_raw (uncapped events, defines active_e06)."""
    offs, xs, obs, n_raw, base = [np.zeros(1, np.int64)], [], [], [], 0
    for s in order:
        st = stores[s]
        new, pos = cap_last_k(st.offsets, k_max)
        xs.append(np.ascontiguousarray(st.x[pos]))
        obs.append(prev_observed_mask(st)[pos])
        offs.append(new[1:] + base)
        base += int(new[-1])
        n_raw.append(st.n_ev.astype(np.int32))
    return {"offsets": np.concatenate(offs), "x": np.concatenate(xs) if xs else np.zeros((0, D_PREV), np.float32),
            "obs": np.concatenate(obs) if obs else np.zeros((0, N_PREV_CONT), np.uint8), "n_ev_raw": np.concatenate(n_raw)}


def write_node_chunk(directory: Path | str, k: int, nodes: pd.DataFrame) -> int:
    d = Path(directory)
    np.save(d / f"cba_{k}_case.npy", nodes["case_id"].to_numpy(np.int64))
    np.save(d / f"cba_{k}_rn.npy", nodes["rn"].to_numpy(np.int8))
    np.save(d / f"cba_{k}_x.npy", nodes[[f"x{i}" for i in range(D_CBA)]].to_numpy(np.float32))
    return len(nodes)


def assemble_cba_graph(chunk_dir: Path | str, n_chunks: int, case_id: np.ndarray, n_fit: int, out_dir: Path | str, chunk_rows: int = 2_000_000) -> dict[str, Any]:
    """Merge the hash-pass chunks into one CSR in scaffold order (disk-backed, no second in-memory copy), then z-score the 10 continuous node columns with
    mean/std fitted on the nodes of the first `n_fit` cases (TRAIN_FIT) only; NaN -> 0.0 after scaling, the observation mask is kept apart.
    """
    cd, od = Path(chunk_dir), Path(out_dir)
    index = pd.Index(case_id)
    counts = np.zeros(len(case_id), np.int64)
    for k in range(n_chunks):
        pos = index.get_indexer(np.load(cd / f"cba_{k}_case.npy"))
        if (pos < 0).any():
            raise ValueError("a cba node belongs to a case_id outside the scaffold")
        counts += np.bincount(pos, minlength=len(case_id))
    if counts.max(initial=0) > K_MAX:
        raise ValueError("a case has more than K_MAX capped nodes")
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    total = int(offsets[-1])
    np.save(od / "offsets_cba.npy", offsets)
    if total == 0:  # nothing to memory-map
        np.save(od / "x_cba.npy", np.zeros((0, D_CBA), np.float32))
        np.save(od / "obs_cba.npy", np.zeros((0, N_CBA_CONT), np.uint8))
        return {"scaler": fit_cba_scaler(np.zeros((0, D_CBA), np.float32)), "n_nodes": 0, "n_fit_nodes": 0, "k_cba": counts}
    x = open_memmap(od / "x_cba.npy", mode="w+", dtype=np.float32, shape=(total, D_CBA))
    obs = open_memmap(od / "obs_cba.npy", mode="w+", dtype=np.uint8, shape=(total, N_CBA_CONT))
    for k in range(n_chunks):
        pos = index.get_indexer(np.load(cd / f"cba_{k}_case.npy"))
        dest = offsets[pos] + np.load(cd / f"cba_{k}_rn.npy").astype(np.int64) - 1
        raw = np.load(cd / f"cba_{k}_x.npy")
        x[dest] = raw
        obs[dest] = np.isfinite(raw[:, :N_CBA_CONT])
    fit_rows = int(offsets[n_fit])
    scaler = fit_cba_scaler(x[:fit_rows], chunk_rows)
    for s in range(0, total, chunk_rows):
        x[s:s + chunk_rows, :N_CBA_CONT] = apply_cba_scaler(x[s:s + chunk_rows, :N_CBA_CONT], scaler)
    x.flush()
    obs.flush()
    del x, obs
    return {"scaler": scaler, "n_nodes": total, "n_fit_nodes": fit_rows, "k_cba": counts}


def fit_cba_scaler(x_fit: np.ndarray, chunk_rows: int = 2_000_000) -> dict[str, list[float]]:
    """nan-aware mean / population std of the 10 continuous node columns, from TRAIN_FIT nodes only (streamed in chunks)."""
    n, s1, s2 = np.zeros(N_CBA_CONT), np.zeros(N_CBA_CONT), np.zeros(N_CBA_CONT)
    for i in range(0, len(x_fit), chunk_rows):
        c = np.asarray(x_fit[i:i + chunk_rows, :N_CBA_CONT], dtype=np.float64)
        ok = np.isfinite(c)
        n += ok.sum(0)
        s1 += np.where(ok, c, 0.0).sum(0)
        s2 += np.where(ok, c * c, 0.0).sum(0)
    mean = s1 / np.maximum(n, 1)
    std = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mean**2, 0.0))
    return {"mean": mean.tolist(), "std": np.where(std > 0, std, 1.0).tolist(), "n_obs": n.astype(np.int64).tolist()}


def apply_cba_scaler(cont: np.ndarray, scaler: dict[str, list[float]]) -> np.ndarray:
    return np.nan_to_num((np.asarray(cont, dtype=np.float64) - np.asarray(scaler["mean"])) / np.asarray(scaler["std"]), nan=0.0).astype(np.float32)


EMPLOYMENT_ORDINAL = {"LESS_ONE": 0.0, "MORE_ONE": 1.0, "MORE_FIVE": 2.0}  # the locked matrix stores employment_length as 3 ordered categories, not a number


def case_transform(frame: pd.DataFrame) -> np.ndarray:
    """(n, 8) float64 with NaN kept: log1p for money / counts, clip for the two ratios, age as is, employment_length as its ordinal 0/1/2 (unknown label -> error)."""
    v = {c: frame[c].to_numpy(np.float64) for c in CASE_COLS if c != "employment_length"}
    emp = frame["employment_length"].astype(object)
    unknown = set(emp.dropna().unique()) - set(EMPLOYMENT_ORDINAL)
    if unknown:
        raise ValueError(f"unknown employment_length label(s) {sorted(unknown)}")
    v["employment_length"] = emp.map(EMPLOYMENT_ORDINAL).to_numpy(np.float64)
    pos = lambda a: np.log1p(np.maximum(a, 0.0))  # noqa: E731
    return np.column_stack([pos(v["requested_credit_amount"]), pos(v["requested_annuity"]), pos(v["main_monthly_income"]), v["applicant_age"], v["employment_length"],
                            np.clip(v["debt_service_ratio"], 0.0, 10.0), np.clip(v["credit_to_income_ratio"], 0.0, 50.0), pos(v["bureau_total_queries"])])


def fit_case_scaler(raw_fit: np.ndarray) -> dict[str, list[float]]:
    mean, std = np.nanmean(raw_fit, axis=0), np.nanstd(raw_fit, axis=0)
    return {"mean": mean.tolist(), "std": np.where(std > 0, std, 1.0).tolist()}


def build_case_matrix(raw: np.ndarray, scaler: dict[str, list[float]], k_prev: np.ndarray, k_cba: np.ndarray) -> np.ndarray:
    """The 16 case attributes: 8 z-scored (NaN -> 0.0 after scaling), 6 `isfinite` flags (taken BEFORE the fill), log1p(K)/log(21) for both child types."""
    z = np.nan_to_num((raw - np.asarray(scaler["mean"])) / np.asarray(scaler["std"]), nan=0.0)
    flags = np.isfinite(raw[:, 2:]).astype(np.float64)
    deg = np.column_stack([np.log1p(k_prev), np.log1p(k_cba)]) / np.log(K_MAX + 1)
    return np.column_stack([z, flags, deg]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# 3. Two-tier folds that reproduce the E06 folds on the active cases (N1)
# ---------------------------------------------------------------------------------------------------------------------
def build_e08_fold_splits(y_fit: np.ndarray, n_ev_prev: np.ndarray, n_folds: int = 5, seed: int = 42, inner_val_frac: float = 0.2) -> list[dict[str, np.ndarray]]:
    """E06 folds `make_fold_splits(y_fit[active_e06], ...)` on active_e06 = (n_ev_prev >= 1) plus an independent split of the inactive cases, merged per fold."""
    active_e06, inactive_e06 = np.flatnonzero(n_ev_prev >= 1), np.flatnonzero(n_ev_prev == 0)
    empty = {k: np.array([], dtype=np.int64) for k in ("inner_train", "inner_val", "heldout")}
    splits_act = make_fold_splits(y_fit[active_e06], n_folds, seed, inner_val_frac)
    splits_inact = make_fold_splits(y_fit[inactive_e06], n_folds, seed, inner_val_frac) if len(inactive_e06) >= n_folds else [empty] * n_folds
    folds: list[dict[str, np.ndarray]] = []
    for k in range(n_folds):
        fold_k = {}
        for key in ("inner_train", "inner_val", "heldout"):
            act_idx = active_e06[splits_act[k][key]]
            inact_idx = inactive_e06[splits_inact[k][key]] if len(inactive_e06) >= n_folds else empty[key]
            combined = np.sort(np.concatenate([act_idx, inact_idx]))
            assert np.array_equal(np.intersect1d(combined, active_e06), act_idx)  # restricted to active_e06 == the E06 fold, index for index
            fold_k[key] = combined
        folds.append(fold_k)
    return folds


# ---------------------------------------------------------------------------------------------------------------------
# 4. HeteroEgoGNN
# ---------------------------------------------------------------------------------------------------------------------
def finite_masked_softmax(e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Row softmax over the unmasked entries that is exactly 0.0 (never NaN) when the whole row is masked (B3)."""
    w = torch.softmax(e.masked_fill(~mask, NEG), dim=1) * mask.to(e.dtype)
    return w / w.sum(dim=1, keepdim=True).clamp(min=1e-12)


def masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite Mean / Max pooling over the K axis: both are 0.0 when K_i = 0, `-1e9` never escapes."""
    m = mask.unsqueeze(-1).to(h.dtype)
    mean = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    mx = torch.where(mask.unsqueeze(-1), h, torch.full_like(h, NEG)).max(dim=1).values * mask.any(dim=1, keepdim=True).to(h.dtype)
    return mean, mx


def _enc(d_in: int, h: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.LayerNorm(h))


class HeteroEgoGNN(nn.Module):
    """Type-specific encoders -> case-conditioned child messages + Mean/Max pooling -> case state -> GATv2 case <- (prev, cba) -> z_i (32)."""

    def __init__(self, h: int = H, dropout: float = 0.1) -> None:
        super().__init__()
        self.enc_case, self.enc_prev, self.enc_cba = _enc(D_CASE, h), _enc(D_PREV, h), _enc(D_CBA, h)
        self.U_prev, self.U_cba = nn.Linear(h, h), nn.Linear(h, h)
        self.V_prev, self.V_cba = nn.Linear(h, h, bias=False), nn.Linear(h, h, bias=False)
        self.ln_prev, self.ln_cba = nn.LayerNorm(h), nn.LayerNorm(h)
        self.case_update = _enc(5 * h, h)
        self.att = nn.ModuleDict({r: nn.ModuleDict({"q": nn.Linear(h, h), "k": nn.Linear(h, h, bias=False), "v": nn.Linear(h, h), "a": nn.Linear(h, 1, bias=False)}) for r in ("prev", "cba")})
        self.z_update, self.drop = _enc(3 * h, h), nn.Dropout(dropout)
        self.emb_head, self.out_head = nn.Linear(h, 4), nn.Linear(4, 1)
        self.prev_head, self.cba_head = nn.Linear(h, 1), nn.Linear(h, 1)

    def _gat(self, rel: str, h_case: torch.Tensor, h_child: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.att[rel]
        e = m["a"](torch.tanh(m["q"](h_case).unsqueeze(1) + m["k"](h_child))).squeeze(-1)
        alpha = finite_masked_softmax(e, mask)
        return torch.einsum("bk,bkh->bh", alpha, m["v"](h_child) * mask.unsqueeze(-1).to(h_child.dtype)), alpha

    def forward(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h0c = self.enc_case(b["case_x"])
        pm, cm = b["prev_mask"], b["cba_mask"]
        h1p = self.ln_prev(F.gelu(self.U_prev(self.enc_prev(b["prev_x"])) + self.V_prev(h0c).unsqueeze(1))) * pm.unsqueeze(-1).to(h0c.dtype)
        h1c = self.ln_cba(F.gelu(self.U_cba(self.enc_cba(b["cba_x"])) + self.V_cba(h0c).unsqueeze(1))) * cm.unsqueeze(-1).to(h0c.dtype)
        mu_p, nu_p = masked_mean_max(h1p, pm)
        mu_c, nu_c = masked_mean_max(h1c, cm)
        h1_case = self.case_update(torch.cat([h0c, mu_p, nu_p, mu_c, nu_c], dim=-1))
        c_prev, a_prev = self._gat("prev", h1_case, h1p, pm)
        c_cba, a_cba = self._gat("cba", h1_case, h1c, cm)
        z = self.drop(self.z_update(torch.cat([h1_case, c_prev, c_cba], dim=-1)))
        emb = self.emb_head(z)
        return {"z": z, "emb": emb, "logit_joint": self.out_head(F.gelu(emb)).squeeze(-1), "logit_prev": self.prev_head(c_prev).squeeze(-1),
                "logit_cba": self.cba_head(c_cba).squeeze(-1), "c_prev": c_prev, "c_cba": c_cba, "alpha_prev": a_prev, "alpha_cba": a_cba, "h1_prev": h1p, "h1_cba": h1c}


class HeteroEgoSSL(HeteroEgoGNN):
    """Same encoder + L2-normalised 8-d projection u_i and two decoders that rebuild masked child attributes from [h_child, u_i] (no label anywhere)."""

    def __init__(self, h: int = H, dropout: float = 0.1) -> None:
        super().__init__(h, dropout)
        self.ssl_proj = nn.Linear(h, 8)
        self.dec_prev, self.dec_cba = nn.Linear(h + 8, N_PREV_CONT), nn.Linear(h + 8, N_CBA_CONT)

    def decode(self, out: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = F.normalize(self.ssl_proj(out["z"]), dim=-1)
        ue = u.unsqueeze(1)
        return u, self.dec_prev(torch.cat([out["h1_prev"], ue.expand(-1, out["h1_prev"].shape[1], -1)], dim=-1)), self.dec_cba(torch.cat([out["h1_cba"], ue.expand(-1, out["h1_cba"].shape[1], -1)], dim=-1))


# ---------------------------------------------------------------------------------------------------------------------
# 5. Batching, losses, training, inference
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class GnnConfig:
    epochs: int = 8
    ssl_epochs: int = 8
    batch_size: int = 2048
    lr: float = 2e-3
    weight_decay: float = 1e-4
    n_folds: int = 5
    inner_val_frac: float = 0.2
    aux_weight: float = 0.25
    mask_frac: float = 0.25
    seed: int = 42
    infer_batch_size: int = 8192
    verbose: bool = False  # progress lines from the worker processes


def _gather(offsets: np.ndarray, x: np.ndarray, obs: np.ndarray, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    off = np.asarray(offsets)
    start, n = off[idx], off[idx + 1] - off[idx]
    k = max(int(n.max()), 1) if len(n) else 1
    steps = np.arange(k)
    valid = steps[None, :] < n[:, None]
    pos = np.where(valid, start[:, None] + steps[None, :], 0)
    if len(x) == 0:
        xs, ob = np.zeros((len(idx), k, x.shape[1]), np.float32), np.zeros((len(idx), k, obs.shape[1]), np.uint8)
    else:
        xs, ob = np.asarray(x[pos]) * valid[..., None], np.asarray(obs[pos]) * valid[..., None]
    return torch.from_numpy(np.ascontiguousarray(xs, dtype=np.float32)), torch.from_numpy(valid), torch.from_numpy(ob.astype(bool)), n


def make_hetero_batch(g: RaggedHeteroGraph, idx: np.ndarray) -> dict[str, torch.Tensor]:
    idx = np.asarray(idx, dtype=np.int64)
    px, pm, po, kp = _gather(g.offsets_prev, g.x_prev, g.obs_prev, idx)
    cx, cm, co, kc = _gather(g.offsets_cba, g.x_cba, g.obs_cba, idx)
    return {"case_x": torch.from_numpy(np.asarray(g.case_x[idx], dtype=np.float32)), "prev_x": px, "prev_mask": pm, "prev_obs": po, "cba_x": cx, "cba_mask": cm,
            "cba_obs": co, "k_prev": torch.from_numpy(kp), "k_cba": torch.from_numpy(kc)}


def sup_loss(out: dict[str, torch.Tensor], y: torch.Tensor, k_prev: torch.Tensor, k_cba: torch.Tensor, aux: float = 0.25) -> torch.Tensor:
    """Joint BCE + 0.25 x indexed auxiliary BCE: rows with K_i = 0 are sliced away, never multiplied by 0 (B3)."""
    loss = F.binary_cross_entropy_with_logits(out["logit_joint"], y, reduction="mean")
    has_prev, has_cba = k_prev > 0, k_cba > 0
    if has_prev.any():
        loss = loss + aux * F.binary_cross_entropy_with_logits(out["logit_prev"][has_prev], y[has_prev], reduction="sum") / float(len(y))
    if has_cba.any():
        loss = loss + aux * F.binary_cross_entropy_with_logits(out["logit_cba"][has_cba], y[has_cba], reduction="sum") / float(len(y))
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss encountered in HeteroEgoGNN")
    return loss


def ssl_masks(b: dict[str, torch.Tensor], frac: float, gen: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Random `frac` of the OBSERVED continuous child attributes (valid nodes only)."""
    mp = (torch.rand(b["prev_obs"].shape[:2] + (N_PREV_CONT,), generator=gen) < frac) & b["prev_obs"][..., :N_PREV_CONT] & b["prev_mask"].unsqueeze(-1)
    mc = (torch.rand(b["cba_obs"].shape[:2] + (N_CBA_CONT,), generator=gen) < frac) & b["cba_obs"][..., :N_CBA_CONT] & b["cba_mask"].unsqueeze(-1)
    return mp, mc


def ssl_forward(model: HeteroEgoSSL, b: dict[str, torch.Tensor], mp: torch.Tensor, mc: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask the chosen attributes to 0.0 in the INPUT, return (encoder output, u, prev reconstruction, cba reconstruction)."""
    bi = dict(b)
    px, cx = b["prev_x"].clone(), b["cba_x"].clone()
    px[..., :N_PREV_CONT] = px[..., :N_PREV_CONT].masked_fill(mp, 0.0)
    cx[..., :N_CBA_CONT] = cx[..., :N_CBA_CONT].masked_fill(mc, 0.0)
    bi["prev_x"], bi["cba_x"] = px, cx
    out = model(bi)
    u, rp, rc = model.decode(out)
    return out, u, rp, rc


def ssl_loss(b: dict[str, torch.Tensor], rp: torch.Tensor, rc: torch.Tensor, mp: torch.Tensor, mc: torch.Tensor) -> torch.Tensor:
    """MSE only on the masked positions (boolean indexing); a batch without masked position contributes 0.0 without a graph-breaking NaN."""
    loss = rp.sum() * 0.0 + rc.sum() * 0.0  # keeps the autograd graph valid when nothing is masked (finite parameters x 0.0)
    if mp.any():
        loss = loss + F.mse_loss(rp[mp], b["prev_x"][..., :N_PREV_CONT][mp])
    if mc.any():
        loss = loss + F.mse_loss(rc[mc], b["cba_x"][..., :N_CBA_CONT][mc])
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss encountered in HeteroEgoSSL")
    return loss


@torch.no_grad()
def predict_outputs(model: HeteroEgoGNN, g: RaggedHeteroGraph, idx: np.ndarray, bs: int = 8192) -> dict[str, np.ndarray]:
    """Supervised-head outputs per case in `idx` order (finite everywhere; the MNAR NaNs are applied afterwards with NumPy)."""
    model.eval()
    keys = ("logit", "emb", "prev_logit", "cba_logit", "cos", "prev_att", "cba_att")
    parts: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for s in range(0, len(idx), bs):
        o = model(make_hetero_batch(g, idx[s:s + bs]))
        parts["logit"].append(o["logit_joint"].numpy())
        parts["emb"].append(o["emb"].numpy())
        parts["prev_logit"].append(o["logit_prev"].numpy())
        parts["cba_logit"].append(o["logit_cba"].numpy())
        parts["cos"].append(F.cosine_similarity(o["c_prev"], o["c_cba"], dim=-1, eps=1e-8).numpy())
        parts["prev_att"].append(o["alpha_prev"].max(dim=1).values.numpy())
        parts["cba_att"].append(o["alpha_cba"].max(dim=1).values.numpy())
    return {k: (np.concatenate(v) if v else np.zeros((0, 4) if k == "emb" else 0, np.float32)).astype(np.float32) for k, v in parts.items()}


def train_sup_model(g: RaggedHeteroGraph, y: np.ndarray, inner_train: np.ndarray, inner_val: np.ndarray, cfg: GnnConfig, seed: int) -> tuple[HeteroEgoGNN, dict[str, Any]]:
    """BCE (+ indexed auxiliary BCE) on inner_train; the epoch with the best inner_val ROC-AUC is kept. The held-out fold is never passed in."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HeteroEgoGNN()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    yt = torch.from_numpy(y.astype(np.float32))
    best: dict[str, Any] = {"auc": -1.0, "epoch": 0, "state": None}
    hist = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, perm = 0.0, rng.permutation(inner_train)
        for s in range(0, len(perm), cfg.batch_size):
            ib = perm[s:s + cfg.batch_size]
            b = make_hetero_batch(g, ib)
            opt.zero_grad(set_to_none=True)
            loss = sup_loss(model(b), yt[ib], b["k_prev"], b["k_cba"], cfg.aux_weight)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(ib)
        auc = float(roc_auc_score(y[inner_val], predict_outputs(model, g, inner_val, cfg.infer_batch_size)["logit"]))
        hist.append({"epoch": epoch, "train_loss": total / len(inner_train), "inner_val_auc": auc})
        if cfg.verbose:
            print(f"    [sup seed {seed}] epoch {epoch}/{cfg.epochs} loss {hist[-1]['train_loss']:.5f} inner-val AUC {auc:.4f}", flush=True)
        if auc > best["auc"]:
            best = {"auc": auc, "epoch": epoch, "state": deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "best_inner_val_auc": best["auc"], "history": hist}


def train_ssl_model(g: RaggedHeteroGraph, fit_idx: np.ndarray, cfg: GnnConfig) -> tuple[HeteroEgoSSL, list[dict[str, float]]]:
    """Masked-attribute reconstruction on TRAIN_FIT cases. The signature has no label argument: the SSL branch is label-free by construction."""
    torch.manual_seed(cfg.seed)
    gen, rng = torch.Generator().manual_seed(cfg.seed), np.random.default_rng(cfg.seed)
    model = HeteroEgoSSL()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist = []
    for epoch in range(1, cfg.ssl_epochs + 1):
        model.train()
        total, nb, perm = 0.0, 0, rng.permutation(fit_idx)
        for s in range(0, len(perm), cfg.batch_size):
            b = make_hetero_batch(g, perm[s:s + cfg.batch_size])
            mp, mc = ssl_masks(b, cfg.mask_frac, gen)
            _, _, rp, rc = ssl_forward(model, b, mp, mc)
            opt.zero_grad(set_to_none=True)
            loss = ssl_loss(b, rp, rc, mp, mc)
            loss.backward()
            opt.step()
            total, nb = total + float(loss.item()), nb + 1
        hist.append({"epoch": epoch, "loss": total / max(nb, 1)})
        if cfg.verbose:
            print(f"    [ssl] epoch {epoch}/{cfg.ssl_epochs} masked-MSE {hist[-1]['loss']:.5f}", flush=True)
    return model, hist


@torch.no_grad()
def predict_ssl(model: HeteroEgoSSL, g: RaggedHeteroGraph, idx: np.ndarray, cfg: GnnConfig) -> dict[str, np.ndarray]:
    """Deterministic export: u_i from the unmasked graph, reconstruction MSE per case under a fixed-seed 25 % mask (NaN where nothing was masked)."""
    model.eval()
    gen = torch.Generator().manual_seed(cfg.seed)
    emb, pm, cm = [], [], []
    for s in range(0, len(idx), cfg.infer_batch_size):
        b = make_hetero_batch(g, idx[s:s + cfg.infer_batch_size])
        mp, mc = ssl_masks(b, cfg.mask_frac, gen)
        _, u, rp, rc = ssl_forward(model, b, mp, mc)
        emb.append(F.normalize(model.ssl_proj(model(b)["z"]), dim=-1).numpy())
        for out, pred, tgt, m in ((pm, rp, b["prev_x"][..., :N_PREV_CONT], mp), (cm, rc, b["cba_x"][..., :N_CBA_CONT], mc)):
            cnt = m.sum(dim=(1, 2)).numpy().astype(np.float64)
            err = (((pred - tgt) ** 2) * m).sum(dim=(1, 2)).numpy().astype(np.float64)
            out.append(np.where(cnt > 0, err / np.maximum(cnt, 1.0), np.nan))
    cat = lambda v, w: np.concatenate(v) if v else np.zeros(w)  # noqa: E731
    return {"emb": cat(emb, (0, 8)).astype(np.float32), "prev_mse": cat(pm, 0).astype(np.float32), "cba_mse": cat(cm, 0).astype(np.float32)}


# process-pool entry points (module level so that Windows `spawn` can import them)
def sup_fold_job(cache_dir: str, y_fit: np.ndarray, inner_train: np.ndarray, inner_val: np.ndarray, held: np.ndarray, other_idx: np.ndarray, cfg: GnnConfig, seed: int,
                 threads: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    g = load_graph(cache_dir)
    model, info = train_sup_model(g, y_fit, inner_train, inner_val, cfg, seed)
    return {"info": info, "state": {k: v.clone() for k, v in model.state_dict().items()}, "held": predict_outputs(model, g, held, cfg.infer_batch_size),
            "others": predict_outputs(model, g, other_idx, cfg.infer_batch_size)}


def ssl_job(cache_dir: str, fit_idx: np.ndarray, all_idx: np.ndarray, cfg: GnnConfig, threads: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    g = load_graph(cache_dir)
    model, hist = train_ssl_model(g, fit_idx, cfg)
    return {"history": hist, "state": {k: v.clone() for k, v in model.state_dict().items()}, "out": predict_ssl(model, g, all_idx, cfg)}


def aggregate_sup_outputs(folds: list[dict[str, np.ndarray]], results: list[dict[str, Any]], n_fit: int, n_all: int) -> dict[str, np.ndarray]:
    """TRAIN_FIT rows come from the fold that did not train on them (OOF); TRAIN_STOP / VALIDATION rows get the mean of the fold models."""
    keys = list(results[0]["held"])
    out = {k: np.zeros((n_all,) + results[0]["held"][k].shape[1:], np.float64) for k in keys}
    for fold, res in zip(folds, results):
        for k in keys:
            out[k][fold["heldout"]] = res["held"][k]
            out[k][n_fit:] += res["others"][k] / len(results)
    return {k: v.astype(np.float32) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------------
# 6. Export tables with the MNAR contract (NaN assigned with NumPy AFTER inference only)
# ---------------------------------------------------------------------------------------------------------------------
def sup_frame(case_id: np.ndarray, k_prev: np.ndarray, k_cba: np.ndarray, out: dict[str, np.ndarray], capped: np.ndarray) -> pd.DataFrame:
    f = {"case_id": case_id, "e08_gnn_oof_logit": out["logit"].astype(np.float32)}
    f |= {f"e08_gnn_emb_{i}": out["emb"][:, i].astype(np.float32) for i in range(4)}
    f |= {"e08_gnn_prev_logit": out["prev_logit"].copy(), "e08_gnn_cba_logit": out["cba_logit"].copy(), "e08_gnn_cross_logit_diff": (out["cba_logit"] - out["prev_logit"]),
          "e08_gnn_cross_cos_sim": out["cos"].copy(), "e08_gnn_cba_att_max": out["cba_att"].copy(), "e08_gnn_prev_att_max": out["prev_att"].copy(), "e08_cba_capped": capped.astype(np.float32)}
    df = pd.DataFrame({k: (v if k == "case_id" else np.asarray(v, dtype=np.float32)) for k, v in f.items()})
    kp, kc = np.asarray(k_prev), np.asarray(k_cba)
    df.loc[kp == 0, "e08_gnn_prev_logit"] = np.nan
    df.loc[kc == 0, "e08_gnn_cba_logit"] = np.nan
    df.loc[(kp == 0) | (kc == 0), ["e08_gnn_cross_logit_diff", "e08_gnn_cross_cos_sim"]] = np.nan
    df.loc[kc < 2, "e08_gnn_cba_att_max"] = np.nan
    df.loc[kp < 2, "e08_gnn_prev_att_max"] = np.nan
    return df[["case_id"] + E08_SUP_COLS]


def ssl_frame(case_id: np.ndarray, k_prev: np.ndarray, k_cba: np.ndarray, out: dict[str, np.ndarray], capped: np.ndarray) -> pd.DataFrame:
    f = {"case_id": case_id} | {f"e08_ssl_emb_{i}": out["emb"][:, i].astype(np.float32) for i in range(8)}
    f |= {"e08_ssl_cba_recon_mse": out["cba_mse"].astype(np.float32), "e08_ssl_prev_recon_mse": out["prev_mse"].astype(np.float32), "e08_cba_capped": capped.astype(np.float32)}
    df = pd.DataFrame(f)
    df.loc[np.asarray(k_cba) == 0, "e08_ssl_cba_recon_mse"] = np.nan
    df.loc[np.asarray(k_prev) == 0, "e08_ssl_prev_recon_mse"] = np.nan
    return df[["case_id"] + E08_SSL_COLS]


# ---------------------------------------------------------------------------------------------------------------------
# 7. Property-graph (Neo4j style) explanation of one case
# ---------------------------------------------------------------------------------------------------------------------
def export_case_property_graph(graph: RaggedHeteroGraph, model: HeteroEgoGNN, case_id: int) -> dict[str, Any]:
    """Nodes (`Case`, `PrevApplication`, `BureauContract`) and relationships carrying the GATv2 weight alpha_i,m (sums to 1.0 per non-empty relation type)."""
    rows = np.flatnonzero(np.asarray(graph.case_id) == case_id)
    if len(rows) != 1:
        raise KeyError(f"case_id {case_id} is not in the graph exactly once")
    r = int(rows[0])
    model.eval()
    with torch.no_grad():
        b = make_hetero_batch(graph, np.array([r]))
        o = model(b)
        logit = float(o["logit_joint"][0])
    kp, kc = int(b["k_prev"][0]), int(b["k_cba"][0])
    rnd = lambda v: [round(float(a), 6) for a in v]  # noqa: E731
    cid = f"case:{case_id}"
    nodes = [{"id": cid, "labels": ["Case"], "properties": {"case_id": int(case_id), "gnn_logit": round(logit, 6), "k_prev": kp, "k_cba": kc,
                                                            **dict(zip(CASE_FEATURE_NAMES, rnd(b["case_x"][0])))}}]
    rels, cypher = [], [f"CREATE (c:Case {{case_id: {int(case_id)}, gnn_logit: {round(logit, 6)}}})"]
    for rel, label, rtype, names, alpha, x, k in (("prev", "PrevApplication", "HAS_PREV_APPLICATION", S.FEATURE_NAMES, o["alpha_prev"][0], b["prev_x"][0], kp),
                                                  ("cba", "BureauContract", "HAS_BUREAU_CONTRACT", CBA_FEATURE_NAMES, o["alpha_cba"][0], b["cba_x"][0], kc)):
        for j in range(k):
            nid, w = f"{rel}:{case_id}:{j}", round(float(alpha[j]), 8)
            nodes.append({"id": nid, "labels": [label], "properties": {"rank": j, **dict(zip(names, rnd(x[j])))}})
            rels.append({"id": f"{cid}->{nid}", "type": rtype, "start": cid, "end": nid, "properties": {"gat_attention_weight": w}})
            cypher.append(f"CREATE (c)-[:{rtype} {{gat_attention_weight: {w}}}]->(:{label} {{rank: {j}}})")
    return {"schema": "neo4j-property-graph/v1", "spec_id": SPEC_ID, "case_id": int(case_id), "nodes": nodes, "relationships": rels, "cypher_preview": cypher[:50]}
