"""P1.4B: Split-Independent Raw Sequence Event Extraction (`applprev_t0`).

Extracts PIT-clean historical application events (`creationdate_885D < T0`)
without fitting scalers or z-scoring, so Training and Inference can share
identical raw PIT observations cleanly under G12.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb

from credit_risk.features.builders import (
    CohortBuildContext,
    create_cohort_anchor_view,
    open_authorized_source,
)
from credit_risk.features.sources import assert_no_test_perimeter, sql_quote
from credit_risk.gold.contracts import assert_no_forbidden_label_columns_in_parquet

APPLPREV_EVENT_SPEC_ID = "SPEC-E06-E07-APPLPREV-RAW-PIT-V1"

APPLPREV_SOURCE_COLS: tuple[str, ...] = (
    "case_id",
    "num_group1",
    "creationdate_885D",
    "approvaldate_319D",
    "dateactivated_425D",
    "dtlastpmtallstes_3545839D",
    "dtlastpmt_581D",
    "status_219L",
    "credamount_590A",
    "annuity_853A",
    "mainoccupationinc_437A",
    "tenor_203L",
    "currdebt_94A",
    "actualdpd_943P",
)

APPLPREV_EVENT_COLUMNS: tuple[str, ...] = (
    "case_id",
    "num_group1",
    "cdays",
    "t0days",
    "has_valid_debt_obs",
    "is_approved_pit",
    "is_activated_pit",
    "status_declined",
    "status_closed_pit",
    "status_closure_unverified",
    "status_active_pit",
    "status_tender",
    "credamount",
    "annuity",
    "income",
    "tenor",
    "currdebt_pit",
    "actualdpd_pit",
)

_APPLPREV_EVENT_SQL = """
WITH cases_t0 AS (
  SELECT CAST(case_id AS BIGINT) AS case_id, CAST(date_decision AS DATE) AS t0
  FROM {anchor}
),
ev AS (
  SELECT a.case_id, a.num_group1, c.t0,
         TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) AS cdate,
         TRY_CAST(CAST(a.approvaldate_319D AS VARCHAR) AS DATE) AS appr,
         TRY_CAST(CAST(a.dateactivated_425D AS VARCHAR) AS DATE) AS act,
         TRY_CAST(CAST(a.dtlastpmtallstes_3545839D AS VARCHAR) AS DATE) AS d1,
         TRY_CAST(CAST(a.dtlastpmt_581D AS VARCHAR) AS DATE) AS d2,
         a.status_219L AS st,
         CASE WHEN isfinite(a.credamount_590A) THEN a.credamount_590A END AS credamount,
         CASE WHEN isfinite(a.annuity_853A) THEN a.annuity_853A END AS annuity,
         CASE WHEN isfinite(a.mainoccupationinc_437A) THEN a.mainoccupationinc_437A END AS income,
         CASE WHEN isfinite(a.tenor_203L) THEN a.tenor_203L END AS tenor,
         CASE WHEN isfinite(a.currdebt_94A) THEN a.currdebt_94A END AS currdebt,
         CASE WHEN isfinite(a.actualdpd_943P) THEN a.actualdpd_943P END AS dpd
  FROM {src} a JOIN cases_t0 c ON a.case_id = c.case_id
  WHERE TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) < c.t0
),
f AS (
  SELECT *,
         (COALESCE(d1 >= t0, FALSE) OR COALESCE(d2 >= t0, FALSE)) AS post_t0,
         COALESCE(act < t0, FALSE) AS is_act,
         COALESCE(appr < t0, FALSE) AS is_appr,
         COALESCE(st = 'D', FALSE) AS declined,
         COALESCE(st = 'K', FALSE) AS is_k,
         COALESCE(st = 'A', FALSE) AS is_a,
         COALESCE(st = 'T', FALSE) AS tender
  FROM ev
),
g AS (
  SELECT *,
         (is_k AND NOT post_t0 AND (d1 IS NOT NULL OR d2 IS NOT NULL)) AS closed,
         (is_k AND NOT post_t0 AND d1 IS NULL AND d2 IS NULL) AS unverified,
         (is_act AND (is_a OR (is_k AND post_t0))) AS active
  FROM f
),
h AS (
  SELECT *,
         (currdebt IS NOT NULL AND NOT post_t0 AND NOT unverified AND (closed OR is_act)) AS has_debt
  FROM g
)
SELECT CAST(case_id AS BIGINT) AS case_id,
       CAST(num_group1 AS BIGINT) AS num_group1,
       CAST(date_diff('day', DATE '1970-01-01', cdate) AS INTEGER) AS cdays,
       CAST(date_diff('day', DATE '1970-01-01', t0) AS INTEGER) AS t0days,
       CAST(has_debt AS FLOAT) AS has_valid_debt_obs,
       CAST(is_appr AS FLOAT) AS is_approved_pit,
       CAST(is_act AS FLOAT) AS is_activated_pit,
       CAST(declined AS FLOAT) AS status_declined,
       CAST(closed AS FLOAT) AS status_closed_pit,
       CAST(unverified AS FLOAT) AS status_closure_unverified,
       CAST(active AS FLOAT) AS status_active_pit,
       CAST(tender AS FLOAT) AS status_tender,
       CAST(credamount AS FLOAT) AS credamount,
       CAST(annuity AS FLOAT) AS annuity,
       CAST(income AS FLOAT) AS income,
       CAST(tenor AS FLOAT) AS tenor,
       CAST(CASE WHEN has_debt THEN currdebt END AS FLOAT) AS currdebt_pit,
       CAST(CASE WHEN has_debt THEN dpd END AS FLOAT) AS actualdpd_pit
FROM h
ORDER BY case_id ASC, cdays ASC, num_group1 ASC
"""


def compute_applprev_formula_hash() -> str:
    """Deterministic SHA-256 over the APPLPREV_EVENT_SPEC_ID, source cols, output cols, and SQL."""
    payload = {
        "spec_id": APPLPREV_EVENT_SPEC_ID,
        "source_cols": list(APPLPREV_SOURCE_COLS),
        "output_cols": list(APPLPREV_EVENT_COLUMNS),
        "sql": _APPLPREV_EVENT_SQL.strip(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def audit_applprev_pit_parquet(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> dict[str, int]:
    """Fail-closed PIT and masking invariants on a materialized `applprev_t0.parquet`."""
    p_sql = sql_quote(parquet_path)
    row = con.execute(
        f"""
        SELECT COUNT(*) AS n_events,
               COUNT(DISTINCT case_id) AS n_cases_with_events,
               COUNT(*) FILTER (WHERE cdays IS NULL OR t0days IS NULL OR cdays >= t0days) AS cdays_ge_t0_violations,
               COUNT(*) FILTER (
                   WHERE has_valid_debt_obs = 0.0 AND (currdebt_pit IS NOT NULL OR actualdpd_pit IS NOT NULL)
               ) AS unmasked_post_t0_debt_violations,
               COUNT(*) FILTER (WHERE status_closure_unverified = 1.0 AND status_closed_pit = 1.0) AS mutually_exclusive_status_violations
        FROM read_parquet({p_sql})
        """
    ).fetchone()
    audit = {
        "n_events": int(row[0]),
        "n_cases_with_events": int(row[1]),
        "cdays_ge_t0_violations": int(row[2]),
        "unmasked_post_t0_debt_violations": int(row[3]),
        "mutually_exclusive_status_violations": int(row[4]),
    }
    if (
        audit["cdays_ge_t0_violations"] != 0
        or audit["unmasked_post_t0_debt_violations"] != 0
        or audit["mutually_exclusive_status_violations"] != 0
    ):
        raise RuntimeError(f"applprev_t0 PIT audit FAILED: {audit}")
    return audit


def extract_applprev_t0_cohort(
    con: duckdb.DuckDBPyConnection,
    ctx: CohortBuildContext,
    out_path: Path,
    *,
    run_audit: bool = True,
) -> dict[str, Any]:
    """Stream split-independent raw PIT `applprev_t0.parquet` directly from authorized sources."""
    out_path = Path(out_path)
    assert_no_test_perimeter(out_path)
    anchor = create_cohort_anchor_view(con, ctx, view_name="_seq_anchor")
    v_prev, prev_raw_nf = open_authorized_source(
        con,
        "applprev_1",
        ctx,
        view_name="_src_seq_applprev",
        columns=APPLPREV_SOURCE_COLS,
        run_dq_check=False,
    )

    raw_stats = con.execute(
        f"""
        WITH cases_t0 AS (
          SELECT CAST(case_id AS BIGINT) AS case_id, CAST(date_decision AS DATE) AS t0
          FROM {anchor}
        )
        SELECT COUNT(*) AS raw_authorized_rows,
               COUNT(*) FILTER (
                   WHERE TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) IS NULL
                      OR TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) >= c.t0
               ) AS dropped_creation_null_or_ge_t0
        FROM {v_prev} a
        JOIN cases_t0 c ON a.case_id = c.case_id
        """
    ).fetchone()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    if tmp_path.exists():
        tmp_path.unlink()

    sql = _APPLPREV_EVENT_SQL.format(src=v_prev, anchor=anchor)
    con.execute(f"COPY ({sql}) TO {sql_quote(tmp_path)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    assert_no_forbidden_label_columns_in_parquet(tmp_path)
    tmp_path.replace(out_path)

    audit = audit_applprev_pit_parquet(con, out_path) if run_audit else {}
    return {
        "extract": "applprev_t0",
        "spec_id": APPLPREV_EVENT_SPEC_ID,
        "formula_hash": compute_applprev_formula_hash(),
        "raw_authorized_rows": int(raw_stats[0]),
        "dropped_creation_null_or_ge_t0": int(raw_stats[1]),
        "prev_raw_nonfinite": prev_raw_nf,
        "audit": audit,
    }
