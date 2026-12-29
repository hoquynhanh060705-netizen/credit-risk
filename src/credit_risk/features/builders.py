"""P1.3A: Split-Independent Cohort Feature Table Builders (d01..d09) on Authorized Non-TEST Perimeter."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

import duckdb

from credit_risk.features.dq_gate import run_source_dq_gate
from credit_risk.features.pit_policy import (
    SOURCE_PIT_POLICIES,
    filter_relation_by_pit,
)
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    assert_no_test_perimeter,
    build_feature_source_view,
    inspect_raw_source_view,
    sql_quote,
)
from credit_risk.gold.contracts import assert_no_forbidden_label_columns_in_parquet

COHORT_KEY_COLUMNS: tuple[str, ...] = ("case_id", "date_decision", "WEEK_NUM")

TABULAR_FEATURE_GROUPS: tuple[str, ...] = (
    "d01_applprev",
    "d02_bureau_summary",
    "d03_profile",
    "d04_bureau_b",
    "d05_bureau_a",
    "d06_person",
    "d07_static_app",
    "d08_cashflow_liquidity",
    "d09_financial_ratios",
)

# Exact source columns projected per table to stay inside 1.5 GB DuckDB RAM on wide Parquet shards (e.g. static_0).
SOURCE_COLUMN_PROJECTIONS: dict[str, tuple[str, ...]] = {
    "base": ("case_id", "date_decision", "WEEK_NUM"),
    "applprev_1": ("case_id", "num_group1", "creationdate_885D", "annuity_853A", "credamount_590A", "currdebt_94A", "actualdpd_943P"),
    "static_0_d02": ("case_id", "totaldebt_9A", "currdebt_22A", "numactivecreds_622L"),
    "static_cb_0_d02": ("case_id", "numberofqueries_373L", "days30_165L", "riskassesment_940T"),
    "person_1_d03": (
        "case_id", "num_group1", "birth_259D", "gender_992L", "education_927M",
        "familystate_447L", "maritalst_703L", "childnum_185L", "incometype_1044T",
        "mainoccupationinc_384A", "empl_employedtotal_800L",
    ),
    "static_0_d03": ("case_id", "lastdependentsnum_448L", "credamount_770A", "annuity_780A"),
    "credit_bureau_b_1": (
        "case_id", "num_group1", "contractdate_551D", "amount_1115A", "credlmt_1052A", "credlmt_228A",
        "debtvalue_227A", "debtpastduevalue_732A", "residualamount_3940956A", "residualamount_127A",
        "instlamount_892A", "installmentamount_644A", "totalamount_503A", "totalamount_881A",
        "overdueamountmax_950A", "credquantity_1099L", "credquantity_984L", "contractst_516M", "purposeofcred_722M",
    ),
    "credit_bureau_a_1": (
        "case_id", "num_group1", "dateofcredstart_739D", "dateofcredstart_181D", "dateofrealrepmt_138D",
        "credlmt_935A", "credlmt_230A", "totalamount_996A", "totalamount_6A",
        "totaloutstanddebtvalue_39A", "totaloutstanddebtvalue_668A",
        "totaldebtoverduevalue_178A", "totaldebtoverduevalue_718A",
        "monthlyinstlamount_332A", "monthlyinstlamount_674A",
        "contractst_545M", "contractst_964M", "purposeofcred_426M", "purposeofcred_874M",
    ),
    "person_1_d06": (
        "case_id", "num_group1", "mainoccupationinc_384A", "childnum_185L",
        "role_1084L", "relationshiptoclient_415T", "education_927M", "isreference_387L", "remitter_829L",
    ),
    "static_0_d07": (
        "case_id", "cardtype_51L", "credtype_322L", "twobodfilling_608L",
        "isbidproductrequest_292L", "equalitydataagreement_891L", "equalityempfrom_62L",
        "applicationcnt_361L", "applicationscnt_1086L", "applicationscnt_464L",
        "applicationscnt_629L", "applicationscnt_867L", "homephncnt_628L",
        "mobilephncnt_593L", "maxannuity_159A", "maxdebt4_972A",
    ),
    "debitcard_1": ("case_id", "num_group1", "openingdate_857D", "last180dayaveragebalance_704A", "last30dayturnover_651A", "last180dayturnover_1134A"),
    "deposit_1": ("case_id", "num_group1", "openingdate_313D", "amount_416A"),
}

_D01_NUMERIC: tuple[str, ...] = ("annuity_853A", "credamount_590A", "currdebt_94A", "actualdpd_943P")
_RECON_WINDOW_DAYS: int = 30
_FORMULA_VERSION_TAG: str = "P1.3A-v1-strict-pit1-completion"


@dataclass(frozen=True)
class CohortBuildContext:
    """Source binding and safety perimeter for cohort feature materialization."""

    split_map_path: Path
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256
    expected_cohort_counts: Mapping[str, int] | None = field(
        default_factory=lambda: dict(PINNED_AUTHORIZED_COHORT_COUNTS)
    )
    data_lock_path: Path | str = "DATA_LOCK.json"
    repo_root: Path | None = None
    shard_overrides: Mapping[str, Sequence[Path | str]] | None = None


def compute_pit_policy_hash(table_names: Sequence[str] | None = None) -> str:
    """Deterministic SHA-256 over declarative SourcePITPolicy entries."""
    names = sorted(table_names or SOURCE_PIT_POLICIES.keys())
    payload = {}
    for n in names:
        p = SOURCE_PIT_POLICIES[n]
        payload[n] = {
            "depth": p.depth,
            "grain": list(p.grain),
            "default_mechanism": p.default_mechanism.value,
            "event_time_columns": list(p.event_time_columns),
            "null_date_policy": p.null_date_policy.value,
            "hard_blocked": p.hard_blocked,
            "month_year_pairs": [list(x) for x in p.month_year_pairs],
            "overrides": [ov.target_scope for ov in p.field_overrides],
        }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_tabular_formula_hash() -> str:
    """Deterministic SHA-256 over P1.3A group projections, MNAR spec, and formula tag."""
    payload = {
        "version": _FORMULA_VERSION_TAG,
        "groups": list(TABULAR_FEATURE_GROUPS),
        "projections": {k: list(v) for k, v in sorted(SOURCE_COLUMN_PROJECTIONS.items())},
        "d01_numeric": list(_D01_NUMERIC),
        "recon_window_days": _RECON_WINDOW_DAYS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def open_authorized_source(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    ctx: CohortBuildContext,
    *,
    view_name: str,
    columns: Sequence[str],
    run_dq_check: bool = True,
) -> tuple[str, dict[str, int]]:
    """Load an authorized non-TEST source view using consumer gate (or pinned shard_overrides in synthetic tests)."""
    if ctx.shard_overrides is not None:
        if table_name not in ctx.shard_overrides:
            raise KeyError(f"shard_overrides missing entry for '{table_name}'")
        shards = ctx.shard_overrides[table_name]
        v, cast_errs, raw_nf = inspect_raw_source_view(
            con,
            table_name,
            view_name=view_name,
            shard_paths=shards,
            split_map_path=ctx.split_map_path,
            expected_split_map_sha256=ctx.expected_split_map_sha256,
            expected_cohort_counts=ctx.expected_cohort_counts,
            safe_null=True,
            strict_cast=True,
            exclude_quarantined=True,
            columns=columns,
            verify_hashes=False,
        )
        return v, raw_nf

    if ctx.expected_split_map_sha256 is None:
        raise ValueError("Real source read requires expected_split_map_sha256.")
    v, _ = build_feature_source_view(
        con,
        table_name,
        split_map_path=ctx.split_map_path,
        expected_split_map_sha256=ctx.expected_split_map_sha256,
        expected_cohort_counts=ctx.expected_cohort_counts,
        view_name=view_name,
        columns=columns,
        data_lock_path=ctx.data_lock_path,
        repo_root=ctx.repo_root,
    )
    if run_dq_check:
        # Lightweight structural sanity on projected relation (fail-closed if any mandatory key NULL or non-finite left)
        dq = run_source_dq_gate(
            con,
            table_name,
            v,
            require_1_to_1_with_base=False,
            allow_duplicate_grain=False,
        )
        # Note: partial column projection intentionally omits unused schema columns, so only check grain/nonfinite invariants
        if dq.nonfinite_counts or dq.null_mandatory_key_rows > 0 or dq.duplicate_extra_rows > 0:
            raise RuntimeError(
                f"Source DQ gate failed for '{table_name}': nonfinite={dq.nonfinite_counts}, "
                f"null_keys={dq.null_mandatory_key_rows}, dups={dq.duplicate_extra_rows}"
            )
    return v, {}


def create_cohort_anchor_view(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, view_name: str = "_p13_anchor") -> str:
    """Register the label-free authorized cohort anchor `(case_id, date_decision, WEEK_NUM)`."""
    src_base, _ = open_authorized_source(
        con, "base", ctx, view_name=f"_src_base_{uuid.uuid4().hex[:6]}", columns=SOURCE_COLUMN_PROJECTIONS["base"], run_dq_check=False
    )
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {view_name} AS "
        f"SELECT CAST(case_id AS BIGINT) AS case_id, "
        f"TRY_CAST(CAST(date_decision AS VARCHAR) AS DATE) AS date_decision, "
        f"CAST(WEEK_NUM AS BIGINT) AS WEEK_NUM "
        f"FROM {src_base}"
    )
    null_dates = int(con.execute(f"SELECT COUNT(*) FROM {view_name} WHERE date_decision IS NULL").fetchone()[0])
    if null_dates > 0:
        raise ValueError(f"Cohort anchor has {null_dates} NULL/unparseable date_decision rows.")
    return view_name


def _write_verified_cohort_parquet(
    con: duckdb.DuckDBPyConnection,
    query_sql: str,
    anchor_view: str,
    out_path: Path,
) -> int:
    assert_no_test_perimeter(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    if tmp_path.exists():
        tmp_path.unlink()
    con.execute(f"COPY ({query_sql} ORDER BY s.case_id) TO {sql_quote(tmp_path)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    assert_no_forbidden_label_columns_in_parquet(tmp_path)

    # Verify strict 1:1 bijection with authorized cohort anchor
    n_anchor = int(con.execute(f"SELECT COUNT(*) FROM {anchor_view}").fetchone()[0])
    n_out, n_uniq = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT case_id) FROM read_parquet({sql_quote(tmp_path)})"
    ).fetchone()
    if int(n_out) != n_anchor or int(n_uniq) != n_anchor:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"{out_path.name}: row conservation failed (out={n_out}, unique={n_uniq}, anchor={n_anchor})")
    miss = int(
        con.execute(
            f"SELECT COUNT(*) FROM {anchor_view} a ANTI JOIN read_parquet({sql_quote(tmp_path)}) o ON a.case_id = o.case_id"
        ).fetchone()[0]
    )
    if miss > 0:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"{out_path.name}: missing {miss} anchor case_id rows")
    tmp_path.replace(out_path)
    return int(n_out)


def build_d01_applprev(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    v_raw, _ = open_authorized_source(con, "applprev_1", ctx, view_name=f"_src_app_{uuid.uuid4().hex[:6]}", columns=SOURCE_COLUMN_PROJECTIONS["applprev_1"], run_dq_check=False)
    v_pit = filter_relation_by_pit(con, table_name="applprev_1", relation_name=v_raw, base_relation_name=anchor)
    agg_exprs = ["COUNT(*) AS _cnt"]
    sel_exprs = [
        "CAST(s.case_id AS BIGINT) AS case_id",
        "s.date_decision AS date_decision",
        "CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM",
        "CASE WHEN COALESCE(a._cnt, 0) > 0 THEN TRUE ELSE FALSE END AS has_d01_applprev_records",
        "CAST(COALESCE(a._cnt, 0) AS BIGINT) AS d01_applprev_record_count",
    ]
    for col in _D01_NUMERIC:
        fin = f'CASE WHEN c."{col}" IS NOT NULL AND isfinite(CAST(c."{col}" AS DOUBLE)) THEN CAST(c."{col}" AS DOUBLE) END'
        agg_exprs.extend([
            f'COUNT({fin}) AS "d01_applprev_{col}_nonnull_count"',
            f'SUM({fin}) AS "d01_applprev_{col}_sum"',
            f'AVG({fin}) AS "d01_applprev_{col}_avg"',
            f'MIN({fin}) AS "d01_applprev_{col}_min"',
            f'MAX({fin}) AS "d01_applprev_{col}_max"',
        ])
        sel_exprs.extend([
            f'CAST(COALESCE(a."d01_applprev_{col}_nonnull_count", 0) AS BIGINT) AS "d01_applprev_{col}_nonnull_count"',
            f'CAST(a."d01_applprev_{col}_sum" AS DOUBLE) AS "d01_applprev_{col}_sum"',
            f'CAST(a."d01_applprev_{col}_avg" AS DOUBLE) AS "d01_applprev_{col}_avg"',
            f'CAST(a."d01_applprev_{col}_min" AS DOUBLE) AS "d01_applprev_{col}_min"',
            f'CAST(a."d01_applprev_{col}_max" AS DOUBLE) AS "d01_applprev_{col}_max"',
        ])
    sql = f"""
        WITH agg AS (
            SELECT c.case_id, {', '.join(agg_exprs)}
            FROM {v_pit} c
            GROUP BY c.case_id
        )
        SELECT {', '.join(sel_exprs)}
        FROM {anchor} s
        LEFT JOIN agg a ON s.case_id = a.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    return {"group": "d01_applprev", "rows": rows}


def build_d02_bureau_summary(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    tok = uuid.uuid4().hex[:6]
    v_s0, _ = open_authorized_source(con, "static_0", ctx, view_name=f"_src_s0_d02_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["static_0_d02"], run_dq_check=False)
    v_cb, _ = open_authorized_source(con, "static_cb_0", ctx, view_name=f"_src_cb_d02_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["static_cb_0_d02"], run_dq_check=False)
    v_s0_pit = filter_relation_by_pit(con, table_name="static_0", relation_name=v_s0, base_relation_name=anchor)
    v_cb_pit = filter_relation_by_pit(con, table_name="static_cb_0", relation_name=v_cb, base_relation_name=anchor)
    sql = f"""
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            CASE WHEN cb.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_d02_bureau_records,
            CAST(st.totaldebt_9A AS DOUBLE) AS bureau_total_debt,
            CAST(st.currdebt_22A AS DOUBLE) AS bureau_current_debt,
            CAST(st.numactivecreds_622L AS DOUBLE) AS bureau_active_credits_count,
            CASE WHEN cb.case_id IS NOT NULL THEN CAST(cb.numberofqueries_373L AS DOUBLE) ELSE NULL END AS bureau_total_queries,
            CASE WHEN cb.case_id IS NOT NULL THEN CAST(cb.days30_165L AS DOUBLE) ELSE NULL END AS bureau_queries_past_30d,
            CASE WHEN cb.case_id IS NOT NULL THEN TRY_CAST(cb.riskassesment_940T AS DOUBLE) ELSE NULL END AS bureau_risk_score
        FROM {anchor} s
        LEFT JOIN {v_s0_pit} st ON s.case_id = st.case_id
        LEFT JOIN {v_cb_pit} cb ON s.case_id = cb.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    return {"group": "d02_bureau_summary", "rows": rows}


def build_d03_profile(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    tok = uuid.uuid4().hex[:6]
    v_p1, _ = open_authorized_source(con, "person_1", ctx, view_name=f"_src_p1_d03_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["person_1_d03"], run_dq_check=False)
    v_s0, _ = open_authorized_source(con, "static_0", ctx, view_name=f"_src_s0_d03_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["static_0_d03"], run_dq_check=False)
    v_p1_pit = filter_relation_by_pit(con, table_name="person_1", relation_name=v_p1, base_relation_name=anchor)
    v_s0_pit = filter_relation_by_pit(con, table_name="static_0", relation_name=v_s0, base_relation_name=anchor)
    sql = f"""
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            CASE WHEN p.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_d03_person_records,
            CAST(date_diff('year', TRY_CAST(p.birth_259D AS DATE), s.date_decision) AS BIGINT) AS applicant_age,
            CAST(p.gender_992L AS VARCHAR) AS gender,
            CAST(p.education_927M AS VARCHAR) AS education_level,
            COALESCE(CAST(p.familystate_447L AS VARCHAR), CAST(p.maritalst_703L AS VARCHAR)) AS marital_status,
            COALESCE(CAST(st.lastdependentsnum_448L AS DOUBLE), CAST(p.childnum_185L AS DOUBLE)) AS num_dependents,
            CAST(p.incometype_1044T AS VARCHAR) AS income_source_type,
            CAST(p.mainoccupationinc_384A AS DOUBLE) AS main_monthly_income,
            CAST(p.empl_employedtotal_800L AS VARCHAR) AS employment_length,
            CAST(st.credamount_770A AS DOUBLE) AS requested_credit_amount,
            CAST(st.annuity_780A AS DOUBLE) AS requested_annuity,
            ROUND(CAST(st.annuity_780A AS DOUBLE) / NULLIF(CAST(p.mainoccupationinc_384A AS DOUBLE), 0.0), 4) AS debt_service_ratio,
            ROUND(CAST(st.credamount_770A AS DOUBLE) / NULLIF(CAST(p.mainoccupationinc_384A AS DOUBLE), 0.0), 4) AS credit_to_income_ratio
        FROM {anchor} s
        LEFT JOIN (SELECT * FROM {v_p1_pit} WHERE num_group1 = 0) p ON s.case_id = p.case_id
        LEFT JOIN {v_s0_pit} st ON s.case_id = st.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    return {"group": "d03_profile", "rows": rows}


def build_d04_bureau_b(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    tok = uuid.uuid4().hex[:6]
    v_raw, _ = open_authorized_source(con, "credit_bureau_b_1", ctx, view_name=f"_src_cbb_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["credit_bureau_b_1"], run_dq_check=False)
    v_pit = filter_relation_by_pit(con, table_name="credit_bureau_b_1", relation_name=v_raw, base_relation_name=anchor)
    sql = f"""
        WITH cbb_agg AS (
            SELECT
                c.case_id AS case_id,
                COUNT(*) AS cbb_record_count,
                MAX(amount_1115A) AS cbb_active_credit_amount_max,
                COUNT(credlmt_1052A) AS cbb_active_limit_observed_count,
                MAX(credlmt_1052A) AS cbb_active_credit_limit_max,
                MAX(credlmt_228A) AS cbb_closed_credit_limit_max,
                MAX(debtvalue_227A) AS cbb_outstanding_debt_max,
                MAX(debtpastduevalue_732A) AS cbb_unpaid_debt_max,
                MAX(residualamount_3940956A) AS cbb_active_residual_amount_max,
                MAX(residualamount_127A) AS cbb_active_guaranteed_residual_max,
                AVG(instlamount_892A) AS cbb_active_instalment_mean,
                MAX(instlamount_892A) AS cbb_active_instalment_max,
                AVG(installmentamount_644A) AS cbb_closed_secured_instalment_mean,
                MAX(totalamount_503A) AS cbb_active_secured_total_amount_max,
                MAX(totalamount_881A) AS cbb_closed_secured_total_amount_max,
                MAX(overdueamountmax_950A) AS cbb_active_overdue_amount_max,
                MAX(credquantity_1099L) AS cbb_reported_credit_quantity_max,
                MAX(credquantity_984L) AS cbb_reported_closed_credit_quantity_max,
                COUNT(DISTINCT contractst_516M) AS cbb_contract_status_distinct_count,
                COUNT(DISTINCT purposeofcred_722M) AS cbb_active_credit_purpose_distinct_count
            FROM {v_pit} c
            GROUP BY c.case_id
        )
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            CASE WHEN b.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_credit_bureau_b,
            COALESCE(b.cbb_record_count, 0) AS cbb_record_count,
            CAST(b.cbb_active_credit_amount_max AS DOUBLE) AS cbb_active_credit_amount_max,
            COALESCE(b.cbb_active_limit_observed_count, 0) AS cbb_active_limit_observed_count,
            CAST(b.cbb_active_credit_limit_max AS DOUBLE) AS cbb_active_credit_limit_max,
            CAST(b.cbb_closed_credit_limit_max AS DOUBLE) AS cbb_closed_credit_limit_max,
            CAST(b.cbb_outstanding_debt_max AS DOUBLE) AS cbb_outstanding_debt_max,
            CAST(b.cbb_unpaid_debt_max AS DOUBLE) AS cbb_unpaid_debt_max,
            CAST(b.cbb_active_residual_amount_max AS DOUBLE) AS cbb_active_residual_amount_max,
            CAST(b.cbb_active_guaranteed_residual_max AS DOUBLE) AS cbb_active_guaranteed_residual_max,
            CAST(b.cbb_active_instalment_mean AS DOUBLE) AS cbb_active_instalment_mean,
            CAST(b.cbb_active_instalment_max AS DOUBLE) AS cbb_active_instalment_max,
            CAST(b.cbb_closed_secured_instalment_mean AS DOUBLE) AS cbb_closed_secured_instalment_mean,
            CAST(b.cbb_active_secured_total_amount_max AS DOUBLE) AS cbb_active_secured_total_amount_max,
            CAST(b.cbb_closed_secured_total_amount_max AS DOUBLE) AS cbb_closed_secured_total_amount_max,
            CAST(b.cbb_active_overdue_amount_max AS DOUBLE) AS cbb_active_overdue_amount_max,
            CAST(b.cbb_reported_credit_quantity_max AS DOUBLE) AS cbb_reported_credit_quantity_max,
            CAST(b.cbb_reported_closed_credit_quantity_max AS DOUBLE) AS cbb_reported_closed_credit_quantity_max,
            COALESCE(b.cbb_contract_status_distinct_count, 0) AS cbb_contract_status_distinct_count,
            COALESCE(b.cbb_active_credit_purpose_distinct_count, 0) AS cbb_active_credit_purpose_distinct_count
        FROM {anchor} s
        LEFT JOIN cbb_agg b ON s.case_id = b.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    total_src = int(con.execute(f"SELECT COUNT(*) FROM {v_raw}").fetchone()[0])
    kept_src = int(con.execute(f"SELECT COUNT(*) FROM {v_pit}").fetchone()[0])
    return {"group": "d04_bureau_b", "rows": rows, "rows_total": total_src, "rows_excluded": total_src - kept_src}


def build_d05_bureau_a(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    tok = uuid.uuid4().hex[:6]
    v_raw, _ = open_authorized_source(con, "credit_bureau_a_1", ctx, view_name=f"_src_cba_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["credit_bureau_a_1"], run_dq_check=False)
    v_pit = filter_relation_by_pit(con, table_name="credit_bureau_a_1", relation_name=v_raw, base_relation_name=anchor)
    sql = f"""
        WITH cba_agg AS (
            SELECT
                case_id,
                COUNT(*) FILTER (WHERE act_ok OR cls_present) AS cba_record_count,
                COUNT(credlmt_935A) FILTER (WHERE act_ok) AS cba_active_limit_observed_count,
                COUNT(credlmt_230A) FILTER (WHERE cls_ok) AS cba_closed_limit_observed_count,
                MAX(credlmt_935A) FILTER (WHERE act_ok) AS cba_active_credit_limit_max,
                MAX(credlmt_230A) FILTER (WHERE cls_ok) AS cba_closed_credit_limit_max,
                MAX(totalamount_996A) FILTER (WHERE act_ok) AS cba_active_total_amount_max,
                MAX(totalamount_6A) FILTER (WHERE cls_ok) AS cba_closed_total_amount_max,
                MAX(totaloutstanddebtvalue_39A) FILTER (WHERE act_ok) AS cba_active_outstanding_max,
                MAX(totaloutstanddebtvalue_668A) FILTER (WHERE cls_ok) AS cba_closed_outstanding_max,
                MAX(totaldebtoverduevalue_178A) FILTER (WHERE act_ok) AS cba_active_overdue_max,
                MAX(totaldebtoverduevalue_718A) FILTER (WHERE cls_ok) AS cba_closed_overdue_max,
                AVG(monthlyinstlamount_332A) FILTER (WHERE act_ok) AS cba_active_monthly_instalment_mean,
                MAX(monthlyinstlamount_332A) FILTER (WHERE act_ok) AS cba_active_monthly_instalment_max,
                AVG(monthlyinstlamount_674A) FILTER (WHERE cls_ok) AS cba_closed_monthly_instalment_mean,
                COUNT(DISTINCT contractst_545M) FILTER (WHERE act_ok) AS cba_contract_status_distinct_count,
                COUNT(DISTINCT contractst_964M) FILTER (WHERE cls_ok) AS cba_closed_status_distinct_count,
                COUNT(DISTINCT purposeofcred_426M) FILTER (WHERE act_ok) AS cba_active_credit_purpose_distinct_count,
                COUNT(DISTINCT purposeofcred_874M) FILTER (WHERE cls_ok) AS cba_closed_credit_purpose_distinct_count
            FROM {v_pit}
            GROUP BY case_id
        )
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            CASE WHEN COALESCE(a.cba_record_count, 0) > 0 THEN TRUE ELSE FALSE END AS has_credit_bureau_a,
            COALESCE(a.cba_record_count, 0) AS cba_record_count,
            COALESCE(a.cba_active_limit_observed_count, 0) AS cba_active_limit_observed_count,
            COALESCE(a.cba_closed_limit_observed_count, 0) AS cba_closed_limit_observed_count,
            CAST(a.cba_active_credit_limit_max AS DOUBLE) AS cba_active_credit_limit_max,
            CAST(a.cba_closed_credit_limit_max AS DOUBLE) AS cba_closed_credit_limit_max,
            CAST(a.cba_active_total_amount_max AS DOUBLE) AS cba_active_total_amount_max,
            CAST(a.cba_closed_total_amount_max AS DOUBLE) AS cba_closed_total_amount_max,
            CAST(a.cba_active_outstanding_max AS DOUBLE) AS cba_active_outstanding_max,
            CAST(a.cba_closed_outstanding_max AS DOUBLE) AS cba_closed_outstanding_max,
            CAST(a.cba_active_overdue_max AS DOUBLE) AS cba_active_overdue_max,
            CAST(a.cba_closed_overdue_max AS DOUBLE) AS cba_closed_overdue_max,
            CAST(a.cba_active_monthly_instalment_mean AS DOUBLE) AS cba_active_monthly_instalment_mean,
            CAST(a.cba_active_monthly_instalment_max AS DOUBLE) AS cba_active_monthly_instalment_max,
            CAST(a.cba_closed_monthly_instalment_mean AS DOUBLE) AS cba_closed_monthly_instalment_mean,
            COALESCE(a.cba_contract_status_distinct_count, 0) AS cba_contract_status_distinct_count,
            COALESCE(a.cba_closed_status_distinct_count, 0) AS cba_closed_status_distinct_count,
            COALESCE(a.cba_active_credit_purpose_distinct_count, 0) AS cba_active_credit_purpose_distinct_count,
            COALESCE(a.cba_closed_credit_purpose_distinct_count, 0) AS cba_closed_credit_purpose_distinct_count
        FROM {anchor} s
        LEFT JOIN cba_agg a ON s.case_id = a.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    total_src = int(con.execute(f"SELECT COUNT(*) FROM {v_raw}").fetchone()[0])
    act_kept, cls_kept, pres_kept = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE act_ok), COUNT(*) FILTER (WHERE cls_ok), COUNT(*) FILTER (WHERE act_ok OR cls_present) FROM {v_pit}"
    ).fetchone()
    return {
        "group": "d05_bureau_a",
        "rows": rows,
        "rows_total": total_src,
        "active_slots_kept": int(act_kept),
        "closed_slots_kept": int(cls_kept),
        "presence_rows_kept": int(pres_kept),
    }


def build_d06_person(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    tok = uuid.uuid4().hex[:6]
    v_p1, _ = open_authorized_source(con, "person_1", ctx, view_name=f"_src_p1_d06_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["person_1_d06"], run_dq_check=False)
    v_pit = filter_relation_by_pit(con, table_name="person_1", relation_name=v_p1, base_relation_name=anchor)
    sql = f"""
        WITH pers_agg AS (
            SELECT
                case_id,
                COUNT(*) AS person_record_count,
                AVG(mainoccupationinc_384A) AS person_main_income_mean,
                MAX(childnum_185L) AS person_applicant_children_max,
                COUNT(DISTINCT role_1084L) AS person_contact_role_nunique,
                COUNT(DISTINCT relationshiptoclient_415T) AS person_relationship_415_nunique,
                COUNT(DISTINCT education_927M) AS person_education_nunique,
                COUNT(isreference_387L) AS person_reference_contact_observed_count,
                COUNT(remitter_829L) AS person_remitter_observed_count,
                COUNT(*) FILTER (WHERE mainoccupationinc_384A IS NULL) * 1.0 / NULLIF(COUNT(*), 0) AS person_main_income_missing_ratio
            FROM {v_pit}
            GROUP BY case_id
        )
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            COALESCE(p.person_record_count, 0) AS person_record_count,
            CAST(p.person_main_income_mean AS DOUBLE) AS person_main_income_mean,
            CAST(p.person_applicant_children_max AS DOUBLE) AS person_applicant_children_max,
            COALESCE(p.person_contact_role_nunique, 0) AS person_contact_role_nunique,
            COALESCE(p.person_relationship_415_nunique, 0) AS person_relationship_415_nunique,
            COALESCE(p.person_education_nunique, 0) AS person_education_nunique,
            COALESCE(p.person_reference_contact_observed_count, 0) AS person_reference_contact_observed_count,
            COALESCE(p.person_remitter_observed_count, 0) AS person_remitter_observed_count,
            CAST(p.person_main_income_missing_ratio AS DOUBLE) AS person_main_income_missing_ratio
        FROM {anchor} s
        LEFT JOIN pers_agg p ON s.case_id = p.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    return {"group": "d06_person", "rows": rows}


def build_d07_static_app(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    tok = uuid.uuid4().hex[:6]
    v_s0, _ = open_authorized_source(con, "static_0", ctx, view_name=f"_src_s0_d07_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["static_0_d07"], run_dq_check=False)
    v_app, _ = open_authorized_source(con, "applprev_1", ctx, view_name=f"_src_app30_{tok}", columns=("case_id", "num_group1", "creationdate_885D"), run_dq_check=False)
    v_s0_pit = filter_relation_by_pit(con, table_name="static_0", relation_name=v_s0, base_relation_name=anchor)
    v_app_pit = filter_relation_by_pit(con, table_name="applprev_1", relation_name=v_app, base_relation_name=anchor)

    # Zero-leak guard for 30d reconstructed applications from applprev_1
    leak_30d = int(
        con.execute(
            f"SELECT COUNT(*) FROM {v_app_pit} a JOIN {anchor} s ON a.case_id = s.case_id "
            f"WHERE TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) >= s.date_decision OR a.creationdate_885D IS NULL"
        ).fetchone()[0]
    )
    if leak_30d > 0:
        raise RuntimeError(f"d07 pit_applprev_applications_30d leaked {leak_30d} post-T0/NULL rows.")

    sql = f"""
        WITH app30 AS (
            SELECT a.case_id, COUNT(*) AS pit_applprev_applications_30d
            FROM {v_app_pit} a
            JOIN {anchor} s ON a.case_id = s.case_id
            WHERE TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) >= s.date_decision - {_RECON_WINDOW_DAYS}
              AND TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) < s.date_decision
            GROUP BY a.case_id
        )
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            CAST(st.cardtype_51L AS VARCHAR) AS static_card_type,
            CAST(st.credtype_322L AS VARCHAR) AS static_credit_type,
            CAST(st.twobodfilling_608L AS VARCHAR) AS static_application_process_type,
            CAST(st.isbidproductrequest_292L AS DOUBLE) AS static_cross_sell_flag,
            CAST(st.equalitydataagreement_891L AS DOUBLE) AS static_demographic_change_flag,
            CAST(st.equalityempfrom_62L AS DOUBLE) AS static_employment_length_change_flag,
            CAST(st.applicationcnt_361L AS DOUBLE) AS static_same_email_application_count,
            CAST(st.applicationscnt_1086L AS DOUBLE) AS static_same_phone_application_count,
            CAST(st.applicationscnt_464L AS DOUBLE) AS static_same_employer_applications_30d,
            CAST(st.applicationscnt_629L AS DOUBLE) AS static_same_employer_applications_7d,
            CAST(st.applicationscnt_867L AS DOUBLE) AS static_same_mobile_application_count,
            CAST(st.homephncnt_628L AS DOUBLE) AS static_home_phone_count,
            CAST(st.mobilephncnt_593L AS DOUBLE) AS static_same_mobile_person_count,
            CAST(st.maxannuity_159A AS DOUBLE) AS static_previous_annuity_max,
            CAST(st.maxdebt4_972A AS DOUBLE) AS static_historical_principal_debt_max,
            CAST(COALESCE(a30.pit_applprev_applications_30d, 0) AS BIGINT) AS pit_applprev_applications_30d
        FROM {anchor} s
        LEFT JOIN {v_s0_pit} st ON s.case_id = st.case_id
        LEFT JOIN app30 a30 ON s.case_id = a30.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    return {"group": "d07_static_app", "rows": rows}


def build_d08_cashflow_liquidity(con: duckdb.DuckDBPyConnection, ctx: CohortBuildContext, anchor: str, out_path: Path) -> dict[str, Any]:
    """Build strict d08_cashflow_liquidity WITHOUT HARD_BLOCKED tax_registry_c_1 (R-P0-01)."""
    tok = uuid.uuid4().hex[:6]
    v_deb_raw, _ = open_authorized_source(con, "debitcard_1", ctx, view_name=f"_src_deb_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["debitcard_1"], run_dq_check=False)
    v_dep_raw, _ = open_authorized_source(con, "deposit_1", ctx, view_name=f"_src_dep_{tok}", columns=SOURCE_COLUMN_PROJECTIONS["deposit_1"], run_dq_check=False)
    v_deb = filter_relation_by_pit(con, table_name="debitcard_1", relation_name=v_deb_raw, base_relation_name=anchor)
    v_dep = filter_relation_by_pit(con, table_name="deposit_1", relation_name=v_dep_raw, base_relation_name=anchor)
    sql = f"""
        WITH deb_agg AS (
            SELECT
                c.case_id AS case_id,
                COUNT(*) AS debitcard_record_count,
                AVG(last180dayaveragebalance_704A) AS debitcard_avg_balance_180d_mean,
                MAX(last180dayaveragebalance_704A) AS debitcard_avg_balance_180d_max,
                AVG(last30dayturnover_651A) AS debitcard_turnover_30d_mean,
                MAX(last30dayturnover_651A) AS debitcard_turnover_30d_max,
                AVG(last180dayturnover_1134A) AS debitcard_turnover_180d_mean,
                MAX(last180dayturnover_1134A) AS debitcard_turnover_180d_max
            FROM {v_deb} c
            GROUP BY c.case_id
        ),
        dep_agg AS (
            SELECT
                c.case_id AS case_id,
                COUNT(*) AS deposit_record_count,
                SUM(amount_416A) AS deposit_amount_sum,
                MAX(amount_416A) AS deposit_amount_max
            FROM {v_dep} c
            GROUP BY c.case_id
        )
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            CASE WHEN b.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_debitcard,
            COALESCE(b.debitcard_record_count, 0) AS debitcard_record_count,
            CAST(b.debitcard_avg_balance_180d_mean AS DOUBLE) AS debitcard_avg_balance_180d_mean,
            CAST(b.debitcard_avg_balance_180d_max AS DOUBLE) AS debitcard_avg_balance_180d_max,
            CAST(b.debitcard_turnover_30d_mean AS DOUBLE) AS debitcard_turnover_30d_mean,
            CAST(b.debitcard_turnover_30d_max AS DOUBLE) AS debitcard_turnover_30d_max,
            CAST(b.debitcard_turnover_180d_mean AS DOUBLE) AS debitcard_turnover_180d_mean,
            CAST(b.debitcard_turnover_180d_max AS DOUBLE) AS debitcard_turnover_180d_max,
            CASE WHEN p.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_deposit,
            COALESCE(p.deposit_record_count, 0) AS deposit_record_count,
            CAST(p.deposit_amount_sum AS DOUBLE) AS deposit_amount_sum,
            CAST(p.deposit_amount_max AS DOUBLE) AS deposit_amount_max
        FROM {anchor} s
        LEFT JOIN deb_agg b ON s.case_id = b.case_id
        LEFT JOIN dep_agg p ON s.case_id = p.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    deb_tot = int(con.execute(f"SELECT COUNT(*) FROM {v_deb_raw}").fetchone()[0])
    deb_kept = int(con.execute(f"SELECT COUNT(*) FROM {v_deb}").fetchone()[0])
    dep_tot = int(con.execute(f"SELECT COUNT(*) FROM {v_dep_raw}").fetchone()[0])
    dep_kept = int(con.execute(f"SELECT COUNT(*) FROM {v_dep}").fetchone()[0])
    return {
        "group": "d08_cashflow_liquidity",
        "rows": rows,
        "debitcard_excluded": deb_tot - deb_kept,
        "deposit_excluded": dep_tot - dep_kept,
    }


def build_d09_financial_ratios(
    con: duckdb.DuckDBPyConnection,
    anchor: str,
    group_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    d02 = sql_quote(group_dir / "d02_bureau_summary.parquet")
    d03 = sql_quote(group_dir / "d03_profile.parquet")
    d05 = sql_quote(group_dir / "d05_bureau_a.parquet")
    d08 = sql_quote(group_dir / "d08_cashflow_liquidity.parquet")
    sql = f"""
        SELECT
            CAST(s.case_id AS BIGINT) AS case_id,
            s.date_decision AS date_decision,
            CAST(s.WEEK_NUM AS BIGINT) AS WEEK_NUM,
            CAST(cba.cba_active_overdue_max / NULLIF(cba.cba_active_credit_limit_max, 0) AS DOUBLE) AS ratio_overdue_to_credit_limit,
            CAST((COALESCE(b.bureau_total_debt, 0) + COALESCE(p.requested_credit_amount, 0)) / NULLIF(p.main_monthly_income * 12.0, 0) AS DOUBLE) AS ratio_total_debt_to_annual_income,
            CAST(b.bureau_queries_past_30d / NULLIF(b.bureau_total_queries, 0) AS DOUBLE) AS ratio_query_intensity_30d,
            CAST(b.bureau_current_debt / NULLIF(b.bureau_total_debt, 0) AS DOUBLE) AS ratio_current_debt_to_total_debt,
            CAST(d8.debitcard_avg_balance_180d_max / NULLIF(p.requested_annuity, 0) AS DOUBLE) AS ratio_avg_balance_to_annuity,
            CAST(d8.debitcard_avg_balance_180d_max / NULLIF(b.bureau_current_debt, 0) AS DOUBLE) AS ratio_balance_to_current_debt
        FROM {anchor} s
        LEFT JOIN read_parquet({d02}) b ON s.case_id = b.case_id
        LEFT JOIN read_parquet({d03}) p ON s.case_id = p.case_id
        LEFT JOIN read_parquet({d05}) cba ON s.case_id = cba.case_id
        LEFT JOIN read_parquet({d08}) d8 ON s.case_id = d8.case_id
    """
    rows = _write_verified_cohort_parquet(con, sql, anchor, out_path)
    return {"group": "d09_financial_ratios", "rows": rows}


GROUP_BUILDERS = {
    "d01_applprev": build_d01_applprev,
    "d02_bureau_summary": build_d02_bureau_summary,
    "d03_profile": build_d03_profile,
    "d04_bureau_b": build_d04_bureau_b,
    "d05_bureau_a": build_d05_bureau_a,
    "d06_person": build_d06_person,
    "d07_static_app": build_d07_static_app,
    "d08_cashflow_liquidity": build_d08_cashflow_liquidity,
}


def build_tabular_group(
    con: duckdb.DuckDBPyConnection,
    group_name: str,
    ctx: CohortBuildContext,
    output_dir: Path,
) -> dict[str, Any]:
    """Materialize a single split-independent cohort feature group table."""
    anchor = create_cohort_anchor_view(con, ctx)
    out_path = output_dir / f"{group_name}.parquet"
    if group_name == "d09_financial_ratios":
        return build_d09_financial_ratios(con, anchor, output_dir, out_path)
    if group_name not in GROUP_BUILDERS:
        raise KeyError(f"Unknown tabular group '{group_name}'.")
    return GROUP_BUILDERS[group_name](con, ctx, anchor, out_path)
