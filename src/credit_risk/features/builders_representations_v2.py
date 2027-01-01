"""DEC-EXP-028 Multi-Representation Feature Store Builders (`EREL_20270102_pit_v2`).

Pure Feature-layer DuckDB builders (G12-clean: zero imports from api/models/experiments; G15-clean: zero TEST access).
Materializes split-independent MIT (Model-Independent Transformation) parquets under PIT Policy V2:
  1. `seq_applprev_pit_v2.parquet`          — chronological applprev_1 (< T0+14d, K<=20, 0% truncation)
  2. `seq_cba2_active_monthly_pit_v2.parquet` — Active Bureau A monthly timeline (< M0, L<=24, oldest->newest)
  3. `set_bureau_contracts_active_pit_v2.parquet` — Active Bureau A + Bureau B contract set (K<=16, 0 Closed RES-G3)
  4. `graph_payment_months_active_pit_v2.parquet` — Depth-2 PaymentMonth nodes (< M0, M<=12, FK -> kept contracts)
  5. `rep_case_meta_pit_v2.parquet`         — 1 row/case_id degrees, cap flags & no-history/no-graph masks

All builders emit RAW semantic values (NO z-scoring, NO median imputation, NO padding, NO target labels).
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from credit_risk.features.pit_policy import (
    DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    DYNAMIC_SNAPSHOT_CONTROLS_V2,
    NullDatePolicy,
    compute_pit_policy_v2_hash,
    date_month_lt_m0_sql,
    event_lt_t0_eff_sql,
    month_int_lt_m0_sql,
    shifted_t0_expr,
)
from credit_risk.features.pit_v2_contract import compute_contract_v2_sha256
from credit_risk.features.on_demand import compute_odt_formula_hash
from credit_risk.features.representation_contracts import (
    DEC_ID_EXP028,
    EREL_V2_RELEASE_ID,
    EXPERIMENT_LABEL_EXP028,
    GRAPH_PAY_MONTHS_ACTIVE_COLS,
    K_MAX_CONTRACT,
    K_MAX_PREV,
    L_MAX_MONTHLY,
    M_MAX_PAY,
    PIT_CERTIFICATION_EXP028,
    PROMOTION_STATUS_EXP028,
    REP_CASE_META_COLS,
    SEQ_APPLPREV_COLS,
    SEQ_CBA2_MONTHLY_COLS,
    SET_CONTRACTS_ACTIVE_COLS,
    compute_representation_contract_hash,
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

REP_BUILDERS_V2_VERSION: str = "E28-REP-BUILDERS-V2.1"

E28_SOURCE_PROJECTIONS: dict[str, tuple[str, ...]] = {
    "base": ("case_id", "date_decision", "WEEK_NUM"),
    "applprev_1": (
        "case_id",
        "num_group1",
        "creationdate_885D",
        "approvaldate_319D",
        "dateactivated_425D",
        "status_219L",
        "credamount_590A",
        "annuity_853A",
        "mainoccupationinc_437A",
        "tenor_203L",
        "currdebt_94A",
        "actualdpd_943P",
        "maxdpdtolerance_577P",
    ),
    "credit_bureau_a_1": (
        "case_id",
        "num_group1",
        "dateofcredstart_739D",
        "dateofcredend_289D",
        "credlmt_935A",
        "totalamount_996A",
        "totaloutstanddebtvalue_39A",
        "debtoutstand_525A",
        "totaldebtoverduevalue_178A",
        "debtoverdue_47A",
        "monthlyinstlamount_332A",
        "instlamount_768A",
        "dpdmax_139P",
        "numberofoverdueinstls_725L",
    ),
    "credit_bureau_a_2": (
        "case_id",
        "num_group1",
        "pmts_year_1139T",
        "pmts_month_158T",
        "pmts_dpd_1073P",
        "pmts_overdue_1140A",
    ),
    "credit_bureau_b_1": (
        "case_id",
        "num_group1",
        "contractdate_551D",
        "contractmaturitydate_151D",
        "amount_1115A",
        "credlmt_1052A",
        "debtvalue_227A",
        "debtpastduevalue_732A",
        "installmentamount_644A",
        "dpdmax_851P",
        "overdueamountmax_950A",
    ),
    "credit_bureau_b_2": (
        "case_id",
        "num_group1",
        "pmts_date_1107D",
        "pmts_dpdvalue_108P",
        "pmts_pmtsoverdue_635A",
    ),
}


def compute_rep_builders_v2_hash() -> str:
    """Hash builder version, contract lock, projections, AND canonical LF source bytes (incl. SQL)."""
    src_bytes = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    payload = {
        "version": REP_BUILDERS_V2_VERSION,
        "contract_hash": compute_representation_contract_hash(),
        "projections": {k: list(v) for k, v in sorted(E28_SOURCE_PROJECTIONS.items())},
        "builder_source_sha256": hashlib.sha256(src_bytes).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_e27_pit_v2_compatibility(
    e27_pkg_dir: Path,
    *,
    data_lock_path: Path,
    expected_split_map_sha256: str = PINNED_SPLIT_MAP_SHA256,
    verify_file_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed check that reused DEC-EXP-027 Tabular dataset matches live PIT Policy V2 & DATA_LOCK."""
    manifest_path = Path(e27_pkg_dir) / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing DEC-EXP-027 manifest: {manifest_path}")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if m.get("test_rows") != 0:
        raise PermissionError(f"SAFE-01 violation in reused E27 manifest: test_rows={m.get('test_rows')}")
    hashes = m.get("hashes", {})
    live_checks = {
        "source_lock_sha256": _sha256_file(Path(data_lock_path)),
        "split_map_sha256": expected_split_map_sha256,
        "pit_policy_v2_hash": compute_pit_policy_v2_hash(),
        "odt_formula_hash": compute_odt_formula_hash(),
        "contract_v2_sha256": compute_contract_v2_sha256(),
    }
    mismatches = {k: {"expected": v, "actual": hashes.get(k)} for k, v in live_checks.items() if hashes.get(k) != v}
    if mismatches:
        raise ValueError(f"E27 PIT V2 compatibility FAILED (hash mismatch): {mismatches}")
    verified_files = 0
    if verify_file_hashes:
        for fname, fmeta in m.get("files", {}).items():
            fp = Path(e27_pkg_dir) / fname
            if not fp.is_file() or _sha256_file(fp) != fmeta["sha256"]:
                raise ValueError(f"E27 package file SHA-256 mismatch: {fname}")
            verified_files += 1
    return {
        "compatible": True,
        "e27_pkg_dir": str(e27_pkg_dir),
        "test_rows": 0,
        "rows": m.get("rows", {}),
        "verified_files": verified_files,
        "hashes": live_checks,
    }


def _open_src(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    *,
    split_map_path: Path,
    allowed_splits: Sequence[str],
    view_name: str,
    repo_root: Path | None,
    data_lock_path: Path | str,
    expected_split_map_sha256: str | None,
    expected_cohort_counts: Mapping[str, int] | None,
    shard_overrides: Mapping[str, Sequence[Path | str]] | None = None,
) -> str:
    cols = E28_SOURCE_PROJECTIONS[table_name]
    if shard_overrides is not None:
        v, _, _ = inspect_raw_source_view(
            con,
            table_name,
            view_name=view_name,
            shard_paths=shard_overrides[table_name],
            split_map_path=split_map_path,
            expected_split_map_sha256=expected_split_map_sha256,
            expected_cohort_counts=expected_cohort_counts,
            allowed_splits=allowed_splits,
            safe_null=True,
            strict_cast=True,
            exclude_quarantined=True,
            columns=cols,
            verify_hashes=False,
        )
        return v
    v, _ = build_feature_source_view(
        con,
        table_name,
        split_map_path=split_map_path,
        expected_split_map_sha256=expected_split_map_sha256 or PINNED_SPLIT_MAP_SHA256,
        expected_cohort_counts=expected_cohort_counts,
        allowed_splits=allowed_splits,
        view_name=view_name,
        columns=cols,
        data_lock_path=data_lock_path,
        repo_root=repo_root,
    )
    return v


def _extract_seq_applprev_pit_v2(
    con: duckdb.DuckDBPyConnection,
    anchor_table: str,
    applprev_view: str,
    out_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Materialize `seq_applprev_pit_v2.parquet` under PIT V2 (+14d, forbid_o4_sql_mask=True, aligned with E27-D)."""
    ctrl = DYNAMIC_SNAPSHOT_CONTROLS_V2["applprev_1_behavior_debt"]
    if not ctrl.forbid_o4_sql_mask:
        raise RuntimeError("PIT V2 policy drift: applprev_1_behavior_debt must have forbid_o4_sql_mask=True")
    offset = DATASET_DATE_TRANSFORM_OFFSET_DAYS
    t0_eff = shifted_t0_expr(t0_col="t0_date", offset_days=offset, t0_alias="s")
    cdate_ok = event_lt_t0_eff_sql(
        "creationdate_885D",
        t0_col="t0_date",
        offset_days=offset,
        alias="a",
        t0_alias="s",
        null_policy=NullDatePolicy.EXCLUDE,
    )
    sql = f"""
    WITH ev AS (
      SELECT
        CAST(a.case_id AS BIGINT) AS case_id,
        CAST(a.num_group1 AS INTEGER) AS num_group1,
        CAST({t0_eff} AS DATE) AS t0_eff,
        TRY_CAST(CAST(a.creationdate_885D AS VARCHAR) AS DATE) AS cdate,
        TRY_CAST(CAST(a.approvaldate_319D AS VARCHAR) AS DATE) AS appr,
        TRY_CAST(CAST(a.dateactivated_425D AS VARCHAR) AS DATE) AS act,
        CAST(a.status_219L AS VARCHAR) AS st,
        CASE WHEN isfinite(a.credamount_590A) THEN CAST(a.credamount_590A AS DOUBLE) END AS credamount,
        CASE WHEN isfinite(a.annuity_853A) THEN CAST(a.annuity_853A AS DOUBLE) END AS annuity,
        CASE WHEN isfinite(a.mainoccupationinc_437A) THEN CAST(a.mainoccupationinc_437A AS DOUBLE) END AS income,
        CASE WHEN isfinite(a.tenor_203L) THEN CAST(a.tenor_203L AS DOUBLE) END AS tenor,
        CASE WHEN isfinite(a.currdebt_94A) THEN CAST(a.currdebt_94A AS DOUBLE) END AS currdebt,
        CASE WHEN isfinite(a.actualdpd_943P) THEN CAST(a.actualdpd_943P AS DOUBLE) END AS dpd,
        CASE WHEN isfinite(a.maxdpdtolerance_577P) THEN CAST(a.maxdpdtolerance_577P AS DOUBLE) END AS maxdpdtol
      FROM {applprev_view} a
      JOIN {anchor_table} s ON a.case_id = s.case_id
      WHERE {cdate_ok}
    ),
    f AS (
      SELECT *,
        COALESCE(act < t0_eff, FALSE) AS is_act,
        COALESCE(appr < t0_eff, FALSE) AS is_appr,
        COALESCE(st = 'D', FALSE) AS declined,
        COALESCE(st = 'K', FALSE) AS is_k,
        COALESCE(st = 'A', FALSE) AS is_a,
        COALESCE(st = 'T', FALSE) AS tender,
        (currdebt IS NOT NULL OR dpd IS NOT NULL OR maxdpdtol IS NOT NULL) AS has_debt_obs
      FROM ev
    ),
    ranked AS (
      SELECT *,
        ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY cdate DESC, num_group1 DESC) AS rev_rn
      FROM f
    ),
    kept AS (
      SELECT *,
        ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY cdate ASC, num_group1 ASC) - 1 AS event_idx,
        LAG(cdate) OVER (PARTITION BY case_id ORDER BY cdate ASC, num_group1 ASC) AS prev_cdate
      FROM ranked
      WHERE rev_rn <= {K_MAX_PREV}
    )
    SELECT
      CAST(case_id AS BIGINT) AS case_id,
      CAST(event_idx AS INTEGER) AS event_idx,
      CAST(num_group1 AS INTEGER) AS num_group1,
      CAST(date_diff('day', DATE '1970-01-01', cdate) AS INTEGER) AS cdays,
      CAST(date_diff('day', DATE '1970-01-01', t0_eff) AS INTEGER) AS t0_eff_days,
      CAST(date_diff('day', cdate, t0_eff) AS FLOAT) AS days_before_t0_eff,
      CAST(CASE WHEN prev_cdate IS NOT NULL THEN date_diff('day', prev_cdate, cdate) END AS FLOAT) AS inter_event_days,
      CAST(credamount AS FLOAT) AS credamount,
      CAST(annuity AS FLOAT) AS annuity,
      CAST(income AS FLOAT) AS income,
      CAST(tenor AS FLOAT) AS tenor,
      CAST(currdebt AS FLOAT) AS currdebt_pit,
      CAST(dpd AS FLOAT) AS actualdpd_pit,
      CAST(maxdpdtol AS FLOAT) AS maxdpdtol_pit,
      CAST(has_debt_obs AS FLOAT) AS has_valid_debt_obs,
      CAST(is_appr AS FLOAT) AS is_approved_pit,
      CAST(is_act AS FLOAT) AS is_activated_pit,
      CAST(declined AS FLOAT) AS status_declined,
      CAST(is_k AS FLOAT) AS status_closed,
      CAST(is_a AS FLOAT) AS status_active,
      CAST(tender AS FLOAT) AS status_tender
    FROM kept
    ORDER BY case_id ASC, event_idx ASC
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.parquet")
    if tmp.exists():
        tmp.unlink()
    con.execute(f"COPY ({sql}) TO {sql_quote(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    assert_no_forbidden_label_columns_in_parquet(tmp)
    tmp.replace(out_path)

    # Raw & kept per-case counts (for rep_case_meta)
    counts_df = con.execute(
        f"""
        WITH raw_c AS (
          SELECT CAST(a.case_id AS BIGINT) AS case_id, COUNT(*)::INTEGER AS k_prev_raw
          FROM {applprev_view} a JOIN {anchor_table} s ON a.case_id = s.case_id
          WHERE {cdate_ok}
          GROUP BY 1
        ),
        kept_c AS (
          SELECT case_id, COUNT(*)::INTEGER AS k_prev_kept
          FROM read_parquet({sql_quote(out_path)})
          GROUP BY 1
        )
        SELECT CAST(s.case_id AS BIGINT) AS case_id,
               COALESCE(r.k_prev_raw, 0)::INTEGER AS k_prev_raw,
               COALESCE(k.k_prev_kept, 0)::INTEGER AS k_prev_kept,
               (COALESCE(r.k_prev_raw, 0) > {K_MAX_PREV})::FLOAT AS seq_prev_capped
        FROM {anchor_table} s
        LEFT JOIN raw_c r ON s.case_id = r.case_id
        LEFT JOIN kept_c k ON s.case_id = k.case_id
        ORDER BY s.case_id ASC
        """
    ).df()

    # Fail-closed PIT & ordering audit (forbid_o4_sql_mask=True enforced)
    p_sql = sql_quote(out_path)
    arow = con.execute(
        f"""
        WITH ordered AS (
          SELECT case_id, event_idx, cdays, t0_eff_days, days_before_t0_eff, inter_event_days,
                 has_valid_debt_obs, currdebt_pit, actualdpd_pit, maxdpdtol_pit,
                 LAG(cdays) OVER (PARTITION BY case_id ORDER BY event_idx ASC) AS prev_cdays
          FROM read_parquet({p_sql})
        )
        SELECT COUNT(*) AS n_events,
               COUNT(DISTINCT case_id) AS n_cases,
               COUNT(*) FILTER (WHERE cdays IS NULL OR t0_eff_days IS NULL OR cdays >= t0_eff_days) AS pit_ge_t0eff_viol,
               COUNT(*) FILTER (WHERE days_before_t0_eff < 1) AS neg_days_viol,
               COUNT(*) FILTER (WHERE prev_cdays IS NOT NULL AND cdays < prev_cdays) AS ordering_viol,
               COUNT(*) FILTER (
                 WHERE (has_valid_debt_obs = 1.0) != (currdebt_pit IS NOT NULL OR actualdpd_pit IS NOT NULL OR maxdpdtol_pit IS NOT NULL)
               ) AS obs_flag_mismatch
        FROM ordered
        """
    ).fetchone()
    audit = {
        "n_events": int(arow[0]),
        "n_cases": int(arow[1]),
        "pit_ge_t0eff_viol": int(arow[2]),
        "neg_days_viol": int(arow[3]),
        "ordering_viol": int(arow[4]),
        "obs_flag_mismatch": int(arow[5]),
        "forbid_o4_sql_mask_enforced": True,
    }
    if any(audit[k] != 0 for k in ("pit_ge_t0eff_viol", "neg_days_viol", "ordering_viol", "obs_flag_mismatch")):
        raise RuntimeError(f"seq_applprev_pit_v2 PIT/ordering audit FAILED: {audit}")
    return counts_df, audit


def _extract_bureau_multi_rep_partitioned(
    con: duckdb.DuckDBPyConnection,
    anchor_table: str,
    cba1_view: str,
    cba2_view: str,
    cbb1_view: str,
    cbb2_view: str,
    *,
    seq_monthly_out: Path,
    set_contracts_out: Path,
    graph_pay_out: Path,
    n_partitions: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Single 8-pass hash scan building Active monthly sequence, Active contract set, and 2-hop PaymentMonth table."""
    offset = DATASET_DATE_TRANSFORM_OFFSET_DAYS
    t0_eff = shifted_t0_expr(t0_col="t0_date", offset_days=offset, t0_alias="s")
    a2_act_ok = month_int_lt_m0_sql("pmts_year_1139T", "pmts_month_158T", t0_col="t0_date", alias="a", t0_alias="s")
    b2_ok = date_month_lt_m0_sql("pmts_date_1107D", t0_col="t0_date", alias="b", t0_alias="s")

    for p in (seq_monthly_out, set_contracts_out, graph_pay_out):
        p.parent.mkdir(parents=True, exist_ok=True)
    tmp_seq = seq_monthly_out.with_suffix(".tmp.parquet")
    tmp_set = set_contracts_out.with_suffix(".tmp.parquet")
    tmp_pay = graph_pay_out.with_suffix(".tmp.parquet")
    for p in (tmp_seq, tmp_set, tmp_pay):
        if p.exists():
            p.unlink()

    seq_schema = pa.schema(
        [("case_id", pa.int64()), ("m_ago", pa.int16())] + [(c, pa.float32()) for c in SEQ_CBA2_MONTHLY_COLS[2:]]
    )
    set_schema = pa.schema(
        [("case_id", pa.int64()), ("contract_uid", pa.int64())] + [(c, pa.float32()) for c in SET_CONTRACTS_ACTIVE_COLS[2:]]
    )
    pay_schema = pa.schema(
        [("case_id", pa.int64()), ("contract_uid", pa.int64()), ("m_ago", pa.int16())]
        + [(c, pa.float32()) for c in GRAPH_PAY_MONTHS_ACTIVE_COLS[3:]]
    )

    w_seq = pq.ParquetWriter(tmp_seq, seq_schema, compression="zstd")
    w_set = pq.ParquetWriter(tmp_set, set_schema, compression="zstd")
    w_pay = pq.ParquetWriter(tmp_pay, pay_schema, compression="zstd")
    meta_parts: list[pd.DataFrame] = []

    try:
        for k in range(n_partitions):
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _e28_part AS
                SELECT CAST(s.case_id AS BIGINT) AS case_id,
                       CAST(s.t0_date AS DATE) AS t0_date,
                       CAST({t0_eff} AS DATE) AS t0_eff,
                       YEAR(CAST(s.t0_date AS DATE)) * 12 + MONTH(CAST(s.t0_date AS DATE)) AS m0
                FROM {anchor_table} s
                WHERE MOD(s.case_id, ?) = ?
                """,
                [n_partitions, k],
            )

            # 1. Valid Active cba2 rows (< M0) for this partition
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _e28_a2_valid AS
                SELECT CAST(a.case_id AS BIGINT) AS case_id,
                       CAST(a.num_group1 AS BIGINT) * 2 AS contract_uid,
                       CAST(s.m0 - (TRY_CAST(a.pmts_year_1139T AS BIGINT) * 12 + TRY_CAST(a.pmts_month_158T AS BIGINT)) AS INTEGER) AS m_ago,
                       CASE WHEN isfinite(a.pmts_dpd_1073P) THEN CAST(a.pmts_dpd_1073P AS DOUBLE) END AS dpd,
                       CASE WHEN isfinite(a.pmts_overdue_1140A) THEN CAST(a.pmts_overdue_1140A AS DOUBLE) END AS ovd
                FROM {cba2_view} a
                JOIN _e28_part s ON a.case_id = s.case_id
                WHERE {a2_act_ok}
                """
            )

            # 2. Valid Bureau B depth-2 rows (< M0) for this partition
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _e28_b2_valid AS
                SELECT CAST(b.case_id AS BIGINT) AS case_id,
                       CAST(b.num_group1 AS BIGINT) * 2 + 1 AS contract_uid,
                       CAST(s.m0 - (YEAR(TRY_CAST(CAST(b.pmts_date_1107D AS VARCHAR) AS DATE)) * 12
                            + MONTH(TRY_CAST(CAST(b.pmts_date_1107D AS VARCHAR) AS DATE))) AS INTEGER) AS m_ago,
                       CASE WHEN isfinite(b.pmts_dpdvalue_108P) THEN CAST(b.pmts_dpdvalue_108P AS DOUBLE) END AS dpd,
                       CASE WHEN isfinite(b.pmts_pmtsoverdue_635A) THEN CAST(b.pmts_pmtsoverdue_635A AS DOUBLE) END AS ovd
                FROM {cbb2_view} b
                JOIN _e28_part s ON b.case_id = s.case_id
                WHERE {b2_ok}
                """
            )

            # 3. Sequence FG 2: Bureau A Active Monthly Timeline (m_ago in 1..24, oldest -> newest: m_ago DESC)
            seq_df = con.execute(
                f"""
                WITH m_agg AS (
                  SELECT case_id, m_ago,
                         COUNT(DISTINCT contract_uid)::FLOAT AS n_contracts_reported,
                         MAX(dpd)::FLOAT AS dpd_max,
                         AVG(dpd)::FLOAT AS dpd_mean,
                         AVG(CASE WHEN dpd > 0 THEN 1.0 ELSE 0.0 END)::FLOAT AS dpd_gt0_share,
                         MAX(CASE WHEN dpd > 30 THEN 1.0 ELSE 0.0 END)::FLOAT AS dpd_gt30_flag,
                         SUM(COALESCE(ovd, 0.0))::FLOAT AS overdue_sum,
                         MAX(ovd)::FLOAT AS overdue_max
                  FROM _e28_a2_valid
                  WHERE m_ago >= 1 AND m_ago <= {L_MAX_MONTHLY}
                  GROUP BY 1, 2
                ),
                with_delta AS (
                  SELECT *,
                         COALESCE(LAG(m_ago) OVER (PARTITION BY case_id ORDER BY m_ago DESC) - m_ago, 0)::FLOAT AS delta_m_prev
                  FROM m_agg
                )
                SELECT CAST(case_id AS BIGINT) AS case_id,
                       CAST(m_ago AS SMALLINT) AS m_ago,
                       delta_m_prev::FLOAT AS delta_m_prev,
                       n_contracts_reported, dpd_max, dpd_mean, dpd_gt0_share, dpd_gt30_flag, overdue_sum, overdue_max
                FROM with_delta
                ORDER BY case_id ASC, m_ago DESC
                """
            ).df()
            if len(seq_df) > 0:
                w_seq.write_table(pa.Table.from_pandas(seq_df[list(SEQ_CBA2_MONTHLY_COLS)], schema=seq_schema, preserve_index=False))

            # 4. Per-contract D2 summaries (Bureau A Active + Bureau B)
            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE _e28_d2_ct AS
                SELECT case_id, contract_uid,
                       COUNT(DISTINCT m_ago)::INTEGER AS d2_pit_months,
                       MIN(m_ago)::FLOAT AS d2_min_m_ago,
                       MAX(dpd)::FLOAT AS d2_max_dpd,
                       MAX(dpd) FILTER (WHERE m_ago <= 6)::FLOAT AS d2_max_dpd_6m,
                       MAX(ovd)::FLOAT AS d2_max_overdue,
                       AVG(CASE WHEN dpd > 0 THEN 1.0 ELSE 0.0 END)::FLOAT AS d2_dpd_gt0_share
                FROM (
                  SELECT case_id, contract_uid, m_ago, dpd, ovd FROM _e28_a2_valid
                  UNION ALL
                  SELECT case_id, contract_uid, m_ago, dpd, ovd FROM _e28_b2_valid
                )
                GROUP BY 1, 2
                """
            )

            # 5. Active D1 contracts (Bureau A Active + Bureau B) with PIT V2 +14d start guard
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _e28_d1_ct AS
                WITH a1 AS (
                  SELECT CAST(c.case_id AS BIGINT) AS case_id,
                         CAST(c.num_group1 AS BIGINT) * 2 AS contract_uid,
                         0.0::FLOAT AS is_bureau_b,
                         MAX(s.t0_eff) AS t0_eff,
                         MAX(TRY_CAST(CAST(c.dateofcredstart_739D AS VARCHAR) AS DATE)) AS start_d,
                         MAX(TRY_CAST(CAST(c.dateofcredend_289D AS VARCHAR) AS DATE)) AS end_d,
                         MAX(CASE WHEN isfinite(c.credlmt_935A) THEN c.credlmt_935A END) AS lim,
                         MAX(CASE WHEN isfinite(c.totalamount_996A) THEN c.totalamount_996A END) AS tot,
                         MAX(CASE WHEN isfinite(c.totaloutstanddebtvalue_39A) THEN c.totaloutstanddebtvalue_39A END) AS out1,
                         MAX(CASE WHEN isfinite(c.debtoutstand_525A) THEN c.debtoutstand_525A END) AS out2,
                         MAX(CASE WHEN isfinite(c.totaldebtoverduevalue_178A) THEN c.totaldebtoverduevalue_178A END) AS ovd1,
                         MAX(CASE WHEN isfinite(c.debtoverdue_47A) THEN c.debtoverdue_47A END) AS ovd2,
                         MAX(CASE WHEN isfinite(c.monthlyinstlamount_332A) THEN c.monthlyinstlamount_332A END) AS inst1,
                         MAX(CASE WHEN isfinite(c.instlamount_768A) THEN c.instlamount_768A END) AS inst2,
                         MAX(CASE WHEN isfinite(c.dpdmax_139P) THEN c.dpdmax_139P END) AS d1_dpdmax,
                         MAX(CASE WHEN isfinite(c.numberofoverdueinstls_725L) THEN c.numberofoverdueinstls_725L END) AS d1_num_ovd
                  FROM {cba1_view} c JOIN _e28_part s ON c.case_id = s.case_id
                  GROUP BY 1, 2
                ),
                a1_clean AS (
                  SELECT case_id, contract_uid, is_bureau_b, t0_eff, start_d, end_d,
                         CASE WHEN tot IS NULL AND lim IS NULL THEN NULL ELSE GREATEST(COALESCE(tot, 0.0), COALESCE(lim, 0.0), 0.0) END AS exposure,
                         CASE WHEN out1 IS NULL AND out2 IS NULL THEN NULL ELSE GREATEST(COALESCE(out1, 0.0), COALESCE(out2, 0.0), 0.0) END AS outstanding_debt,
                         CASE WHEN ovd1 IS NULL AND ovd2 IS NULL THEN NULL ELSE GREATEST(COALESCE(ovd1, 0.0), COALESCE(ovd2, 0.0), 0.0) END AS d1_overdue_debt,
                         CASE WHEN inst1 IS NULL AND inst2 IS NULL THEN NULL ELSE GREATEST(COALESCE(inst1, 0.0), COALESCE(inst2, 0.0), 0.0) END AS monthly_instalment,
                         d1_dpdmax, d1_num_ovd
                  FROM a1
                  WHERE (start_d IS NULL OR start_d < t0_eff)
                    AND (start_d IS NOT NULL OR end_d IS NOT NULL OR lim IS NOT NULL OR tot IS NOT NULL
                         OR out1 IS NOT NULL OR out2 IS NOT NULL OR ovd1 IS NOT NULL OR ovd2 IS NOT NULL
                         OR inst1 IS NOT NULL OR inst2 IS NOT NULL OR d1_dpdmax IS NOT NULL OR d1_num_ovd IS NOT NULL)
                ),
                b1 AS (
                  SELECT CAST(c.case_id AS BIGINT) AS case_id,
                         CAST(c.num_group1 AS BIGINT) * 2 + 1 AS contract_uid,
                         1.0::FLOAT AS is_bureau_b,
                         MAX(s.t0_eff) AS t0_eff,
                         MAX(TRY_CAST(CAST(c.contractdate_551D AS VARCHAR) AS DATE)) AS start_d,
                         MAX(TRY_CAST(CAST(c.contractmaturitydate_151D AS VARCHAR) AS DATE)) AS end_d,
                         MAX(CASE WHEN isfinite(c.amount_1115A) THEN c.amount_1115A END) AS tot,
                         MAX(CASE WHEN isfinite(c.credlmt_1052A) THEN c.credlmt_1052A END) AS lim,
                         MAX(CASE WHEN isfinite(c.debtvalue_227A) THEN c.debtvalue_227A END) AS out1,
                         MAX(CASE WHEN isfinite(c.debtpastduevalue_732A) THEN c.debtpastduevalue_732A END) AS ovd1,
                         MAX(CASE WHEN isfinite(c.overdueamountmax_950A) THEN c.overdueamountmax_950A END) AS ovd2,
                         MAX(CASE WHEN isfinite(c.installmentamount_644A) THEN c.installmentamount_644A END) AS inst1,
                         MAX(CASE WHEN isfinite(c.dpdmax_851P) THEN c.dpdmax_851P END) AS d1_dpdmax
                  FROM {cbb1_view} c JOIN _e28_part s ON c.case_id = s.case_id
                  GROUP BY 1, 2
                ),
                b1_clean AS (
                  SELECT case_id, contract_uid, is_bureau_b, t0_eff, start_d, end_d,
                         CASE WHEN tot IS NULL AND lim IS NULL THEN NULL ELSE GREATEST(COALESCE(tot, 0.0), COALESCE(lim, 0.0), 0.0) END AS exposure,
                         CASE WHEN out1 IS NULL THEN NULL ELSE GREATEST(out1, 0.0) END AS outstanding_debt,
                         CASE WHEN ovd1 IS NULL AND ovd2 IS NULL THEN NULL ELSE GREATEST(COALESCE(ovd1, 0.0), COALESCE(ovd2, 0.0), 0.0) END AS d1_overdue_debt,
                         CASE WHEN inst1 IS NULL THEN NULL ELSE GREATEST(inst1, 0.0) END AS monthly_instalment,
                         d1_dpdmax, NULL::DOUBLE AS d1_num_ovd
                  FROM b1
                  WHERE (start_d IS NULL OR start_d < t0_eff)
                    AND (start_d IS NOT NULL OR end_d IS NOT NULL OR tot IS NOT NULL OR lim IS NOT NULL
                         OR out1 IS NOT NULL OR ovd1 IS NOT NULL OR ovd2 IS NOT NULL OR inst1 IS NOT NULL OR d1_dpdmax IS NOT NULL)
                )
                SELECT * FROM a1_clean
                UNION ALL
                SELECT * FROM b1_clean
                """
            )

            # 6. Full Active Contract Nodes (D1 FULL OUTER JOIN D2) + deterministic top-16 cap
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _e28_contracts_all AS
                WITH j AS (
                  SELECT COALESCE(d1.case_id, d2.case_id) AS case_id,
                         COALESCE(d1.contract_uid, d2.contract_uid) AS contract_uid,
                         COALESCE(d1.is_bureau_b, CASE WHEN MOD(COALESCE(d1.contract_uid, d2.contract_uid), 2) = 1 THEN 1.0 ELSE 0.0 END)::FLOAT AS is_bureau_b,
                         s.t0_eff,
                         d1.start_d, d1.end_d, d1.exposure, d1.outstanding_debt, d1.d1_overdue_debt,
                         d1.monthly_instalment, d1.d1_dpdmax, d1.d1_num_ovd,
                         (d1.case_id IS NOT NULL)::FLOAT AS has_d1_obs,
                         (d2.case_id IS NOT NULL)::FLOAT AS has_d2_obs,
                         COALESCE(d2.d2_pit_months, 0)::FLOAT AS d2_pit_months,
                         d2.d2_min_m_ago, d2.d2_max_dpd, d2.d2_max_dpd_6m, d2.d2_max_overdue, d2.d2_dpd_gt0_share
                  FROM _e28_d1_ct d1
                  FULL OUTER JOIN _e28_d2_ct d2 ON d1.case_id = d2.case_id AND d1.contract_uid = d2.contract_uid
                  JOIN _e28_part s ON s.case_id = COALESCE(d1.case_id, d2.case_id)
                )
                SELECT *,
                       ROW_NUMBER() OVER (
                         PARTITION BY case_id
                         ORDER BY (COALESCE(d1_overdue_debt, 0.0) > 0 OR COALESCE(d2_max_dpd_6m, 0.0) > 0) DESC,
                                  COALESCE(exposure, -1.0) DESC,
                                  COALESCE(d2_min_m_ago, 9999.0) ASC,
                                  contract_uid ASC
                       ) AS rn
                FROM j
                """
            )

            con.execute(
                f"CREATE OR REPLACE TEMP TABLE _e28_contracts_kept AS SELECT * FROM _e28_contracts_all WHERE rn <= {K_MAX_CONTRACT}"
            )

            set_df = con.execute(
                """
                SELECT CAST(case_id AS BIGINT) AS case_id,
                       CAST(contract_uid AS BIGINT) AS contract_uid,
                       is_bureau_b::FLOAT AS is_bureau_b,
                       CAST(CASE WHEN start_d IS NOT NULL THEN date_diff('day', start_d, t0_eff) END AS FLOAT) AS days_since_start_t0d,
                       CAST(CASE WHEN end_d IS NOT NULL THEN GREATEST(date_diff('day', t0_eff, end_d), 0) END AS FLOAT) AS days_to_end_t0d,
                       exposure::FLOAT AS exposure,
                       outstanding_debt::FLOAT AS outstanding_debt,
                       d1_overdue_debt::FLOAT AS d1_overdue_debt,
                       monthly_instalment::FLOAT AS monthly_instalment,
                       CAST(CASE WHEN exposure IS NOT NULL AND exposure > 0 AND outstanding_debt IS NOT NULL
                                 THEN LEAST(GREATEST(outstanding_debt / exposure, 0.0), 10.0) END AS FLOAT) AS utilization_ratio,
                       d1_dpdmax::FLOAT AS d1_dpdmax,
                       d1_num_ovd::FLOAT AS d1_num_overdue_instls,
                       has_d1_obs::FLOAT AS has_d1_obs,
                       has_d2_obs::FLOAT AS has_d2_obs,
                       d2_pit_months::FLOAT AS d2_pit_months,
                       d2_min_m_ago::FLOAT AS d2_min_m_ago,
                       d2_max_dpd::FLOAT AS d2_max_dpd,
                       d2_max_dpd_6m::FLOAT AS d2_max_dpd_6m,
                       d2_max_overdue::FLOAT AS d2_max_overdue,
                       d2_dpd_gt0_share::FLOAT AS d2_dpd_gt0_share
                FROM _e28_contracts_kept
                ORDER BY case_id ASC, contract_uid ASC
                """
            ).df()
            if len(set_df) > 0:
                w_set.write_table(pa.Table.from_pandas(set_df[list(SET_CONTRACTS_ACTIVE_COLS)], schema=set_schema, preserve_index=False))

            # 7. Graph Depth-2 PaymentMonth nodes (m_ago in 1..12) STRICTLY INNER JOIN kept contracts -> 0 orphans!
            pay_df = con.execute(
                f"""
                WITH pm_all AS (
                  SELECT case_id, contract_uid, m_ago, MAX(dpd) AS pmts_dpd, MAX(ovd) AS pmts_overdue
                  FROM (
                    SELECT case_id, contract_uid, m_ago, dpd, ovd FROM _e28_a2_valid WHERE m_ago >= 1 AND m_ago <= {M_MAX_PAY}
                    UNION ALL
                    SELECT case_id, contract_uid, m_ago, dpd, ovd FROM _e28_b2_valid WHERE m_ago >= 1 AND m_ago <= {M_MAX_PAY}
                  )
                  GROUP BY 1, 2, 3
                )
                SELECT CAST(pm.case_id AS BIGINT) AS case_id,
                       CAST(pm.contract_uid AS BIGINT) AS contract_uid,
                       CAST(pm.m_ago AS SMALLINT) AS m_ago,
                       pm.pmts_dpd::FLOAT AS pmts_dpd,
                       pm.pmts_overdue::FLOAT AS pmts_overdue,
                       (COALESCE(pm.pmts_dpd, 0.0) > 0)::FLOAT AS is_dpd_gt0,
                       (COALESCE(pm.pmts_overdue, 0.0) > 0)::FLOAT AS is_overdue_gt0
                FROM pm_all pm
                INNER JOIN _e28_contracts_kept ck
                  ON pm.case_id = ck.case_id AND pm.contract_uid = ck.contract_uid
                ORDER BY pm.case_id ASC, pm.contract_uid ASC, pm.m_ago DESC
                """
            ).df()
            if len(pay_df) > 0:
                w_pay.write_table(pa.Table.from_pandas(pay_df[list(GRAPH_PAY_MONTHS_ACTIVE_COLS)], schema=pay_schema, preserve_index=False))

            # 8. Partition case-level structural metadata
            part_meta = con.execute(
                f"""
                WITH m_raw AS (
                  SELECT case_id, COUNT(DISTINCT m_ago)::INTEGER AS k_monthly_raw,
                         COUNT(DISTINCT CASE WHEN m_ago >= 1 AND m_ago <= {L_MAX_MONTHLY} THEN m_ago END)::INTEGER AS k_monthly_kept
                  FROM _e28_a2_valid GROUP BY 1
                ),
                c_raw AS (
                  SELECT case_id, COUNT(*)::INTEGER AS k_contract_raw,
                         COUNT(*) FILTER (WHERE rn <= {K_MAX_CONTRACT})::INTEGER AS k_contract_kept
                  FROM _e28_contracts_all GROUP BY 1
                ),
                p_kept AS (
                  SELECT pm.case_id, COUNT(*)::INTEGER AS k_pay_months_kept
                  FROM (
                    SELECT DISTINCT case_id, contract_uid, m_ago FROM _e28_a2_valid WHERE m_ago >= 1 AND m_ago <= {M_MAX_PAY}
                    UNION
                    SELECT DISTINCT case_id, contract_uid, m_ago FROM _e28_b2_valid WHERE m_ago >= 1 AND m_ago <= {M_MAX_PAY}
                  ) pm
                  INNER JOIN _e28_contracts_kept ck ON pm.case_id = ck.case_id AND pm.contract_uid = ck.contract_uid
                  GROUP BY 1
                )
                SELECT CAST(s.case_id AS BIGINT) AS case_id,
                       COALESCE(mr.k_monthly_raw, 0)::INTEGER AS k_monthly_raw,
                       COALESCE(mr.k_monthly_kept, 0)::INTEGER AS k_monthly_kept,
                       (COALESCE(mr.k_monthly_raw, 0) > {L_MAX_MONTHLY})::FLOAT AS seq_monthly_capped,
                       COALESCE(cr.k_contract_raw, 0)::INTEGER AS k_contract_raw,
                       COALESCE(cr.k_contract_kept, 0)::INTEGER AS k_contract_kept,
                       (COALESCE(cr.k_contract_raw, 0) > {K_MAX_CONTRACT})::FLOAT AS set_contract_capped,
                       COALESCE(pk.k_pay_months_kept, 0)::INTEGER AS k_pay_months_kept
                FROM _e28_part s
                LEFT JOIN m_raw mr ON s.case_id = mr.case_id
                LEFT JOIN c_raw cr ON s.case_id = cr.case_id
                LEFT JOIN p_kept pk ON s.case_id = pk.case_id
                """
            ).df()
            meta_parts.append(part_meta)

            for t in ("_e28_part", "_e28_a2_valid", "_e28_b2_valid", "_e28_d2_ct", "_e28_d1_ct", "_e28_contracts_all", "_e28_contracts_kept"):
                con.execute(f"DROP TABLE IF EXISTS {t}")
            del seq_df, set_df, pay_df
            gc.collect()
    finally:
        w_seq.close()
        w_set.close()
        w_pay.close()

    for tmp_p, final_p in ((tmp_seq, seq_monthly_out), (tmp_set, set_contracts_out), (tmp_pay, graph_pay_out)):
        assert_no_forbidden_label_columns_in_parquet(tmp_p)
        tmp_p.replace(final_p)

    # Fail-closed whole-extract integrity & PIT audits across all 3 Bureau parquets
    s_sql, c_sql, p_sql = sql_quote(seq_monthly_out), sql_quote(set_contracts_out), sql_quote(graph_pay_out)
    seq_a = con.execute(
        f"""
        SELECT COUNT(*) AS rows, COUNT(DISTINCT case_id) AS cases,
               COUNT(*) FILTER (WHERE m_ago < 1 OR m_ago > {L_MAX_MONTHLY}) AS bad_m_ago
        FROM read_parquet({s_sql})
        """
    ).fetchone()
    set_a = con.execute(
        f"""
        SELECT COUNT(*) AS rows, COUNT(DISTINCT case_id) AS cases,
               COUNT(*) FILTER (WHERE days_since_start_t0d IS NOT NULL AND days_since_start_t0d < 1) AS bad_start_t0d,
               (SELECT COUNT(*) FROM (SELECT case_id, contract_uid FROM read_parquet({c_sql}) GROUP BY 1, 2 HAVING COUNT(*) > 1)) AS dup_pk
        FROM read_parquet({c_sql})
        """
    ).fetchone()
    pay_a = con.execute(
        f"""
        SELECT COUNT(*) AS rows, COUNT(DISTINCT case_id) AS cases,
               COUNT(*) FILTER (WHERE m_ago < 1 OR m_ago > {M_MAX_PAY}) AS bad_m_ago,
               (SELECT COUNT(*) FROM read_parquet({p_sql}) pm
                ANTI JOIN read_parquet({c_sql}) ck
                ON pm.case_id = ck.case_id AND pm.contract_uid = ck.contract_uid) AS orphan_edges
        FROM read_parquet({p_sql})
        """
    ).fetchone()
    audit = {
        "seq_cba2_monthly": {"rows": int(seq_a[0]), "cases": int(seq_a[1]), "bad_m_ago": int(seq_a[2])},
        "set_bureau_contracts_active": {
            "rows": int(set_a[0]),
            "cases": int(set_a[1]),
            "bad_start_t0d": int(set_a[2]),
            "dup_pk": int(set_a[3]),
        },
        "graph_payment_months_active": {
            "rows": int(pay_a[0]),
            "cases": int(pay_a[1]),
            "bad_m_ago": int(pay_a[2]),
            "orphan_edges": int(pay_a[3]),
        },
    }
    if (
        audit["seq_cba2_monthly"]["bad_m_ago"] != 0
        or audit["set_bureau_contracts_active"]["bad_start_t0d"] != 0
        or audit["set_bureau_contracts_active"]["dup_pk"] != 0
        or audit["graph_payment_months_active"]["bad_m_ago"] != 0
        or audit["graph_payment_months_active"]["orphan_edges"] != 0
    ):
        raise RuntimeError(f"Bureau multi-representation PIT/Graph integrity audit FAILED: {audit}")

    bureau_meta_df = pd.concat(meta_parts, ignore_index=True).sort_values("case_id", kind="stable").reset_index(drop=True)
    return bureau_meta_df, audit


def materialize_erel_pit_v2_cohort(
    con: duckdb.DuckDBPyConnection,
    *,
    out_dir: Path,
    split_map_path: Path,
    allowed_splits: Sequence[str] = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"),
    repo_root: Path | None = None,
    data_lock_path: Path | str = "DATA_LOCK.json",
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    shard_overrides: Mapping[str, Sequence[Path | str]] | None = None,
    n_partitions: int = 8,
) -> dict[str, Any]:
    """Materialize split-independent `EREL_20270102_pit_v2` (5 MIT parquets + `extract_manifest_v2.json`, 0 TEST rows)."""
    out_dir = Path(out_dir)
    assert_no_test_perimeter(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_kwargs = dict(
        split_map_path=split_map_path,
        allowed_splits=allowed_splits,
        repo_root=repo_root,
        data_lock_path=data_lock_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        shard_overrides=shard_overrides,
    )
    v_base = _open_src(con, "base", view_name="_e28_src_base", **src_kwargs)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _e28_anchor AS "
        f"SELECT CAST(case_id AS BIGINT) AS case_id, TRY_CAST(CAST(date_decision AS VARCHAR) AS DATE) AS t0_date "
        f"FROM {v_base} ORDER BY case_id ASC"
    )
    n_anchor = int(con.execute("SELECT COUNT(*) FROM _e28_anchor").fetchone()[0])

    v_ap = _open_src(con, "applprev_1", view_name="_e28_src_ap", **src_kwargs)
    seq_ap_path = out_dir / "seq_applprev_pit_v2.parquet"
    prev_meta_df, ap_audit = _extract_seq_applprev_pit_v2(con, "_e28_anchor", v_ap, seq_ap_path)

    v_a1 = _open_src(con, "credit_bureau_a_1", view_name="_e28_src_a1", **src_kwargs)
    v_a2 = _open_src(con, "credit_bureau_a_2", view_name="_e28_src_a2", **src_kwargs)
    v_b1 = _open_src(con, "credit_bureau_b_1", view_name="_e28_src_b1", **src_kwargs)
    v_b2 = _open_src(con, "credit_bureau_b_2", view_name="_e28_src_b2", **src_kwargs)

    seq_m_path = out_dir / "seq_cba2_active_monthly_pit_v2.parquet"
    set_c_path = out_dir / "set_bureau_contracts_active_pit_v2.parquet"
    pay_g_path = out_dir / "graph_payment_months_active_pit_v2.parquet"
    bureau_meta_df, bureau_audit = _extract_bureau_multi_rep_partitioned(
        con,
        "_e28_anchor",
        v_a1,
        v_a2,
        v_b1,
        v_b2,
        seq_monthly_out=seq_m_path,
        set_contracts_out=set_c_path,
        graph_pay_out=pay_g_path,
        n_partitions=n_partitions,
    )

    if not np.array_equal(prev_meta_df["case_id"].to_numpy(dtype=np.int64), bureau_meta_df["case_id"].to_numpy(dtype=np.int64)):
        raise RuntimeError("rep_case_meta case_id alignment mismatch between applprev and bureau scans")
    if len(prev_meta_df) != n_anchor:
        raise RuntimeError(f"rep_case_meta row conservation failed: {len(prev_meta_df)} vs {n_anchor}")

    meta_df = pd.concat([prev_meta_df, bureau_meta_df.drop(columns=["case_id"])], axis=1)[list(REP_CASE_META_COLS)]
    meta_path = out_dir / "rep_case_meta_pit_v2.parquet"
    meta_schema = pa.schema(
        [
            ("case_id", pa.int64()),
            ("k_prev_raw", pa.int32()),
            ("k_prev_kept", pa.int32()),
            ("seq_prev_capped", pa.float32()),
            ("k_monthly_raw", pa.int32()),
            ("k_monthly_kept", pa.int32()),
            ("seq_monthly_capped", pa.float32()),
            ("k_contract_raw", pa.int32()),
            ("k_contract_kept", pa.int32()),
            ("set_contract_capped", pa.float32()),
            ("k_pay_months_kept", pa.int32()),
        ]
    )
    tmp_meta = meta_path.with_suffix(".tmp.parquet")
    pq.write_table(pa.Table.from_pandas(meta_df, schema=meta_schema, preserve_index=False), tmp_meta, compression="zstd")
    assert_no_forbidden_label_columns_in_parquet(tmp_meta)
    tmp_meta.replace(meta_path)

    con.execute("DROP TABLE IF EXISTS _e28_anchor")
    gc.collect()

    files_meta = {
        p.name: {"sha256": _sha256_file(p), "bytes": p.stat().st_size}
        for p in (seq_ap_path, seq_m_path, set_c_path, pay_g_path, meta_path)
    }
    manifest = {
        "schema_version": "EREL-PIT-V2-v1",
        "release_id": EREL_V2_RELEASE_ID,
        "dec_id": DEC_ID_EXP028,
        "experiment_label": EXPERIMENT_LABEL_EXP028,
        "pit_certification": PIT_CERTIFICATION_EXP028,
        "promotion": PROMOTION_STATUS_EXP028,
        "test_rows": 0,
        "allowed_splits": list(allowed_splits),
        "anchor_cases": n_anchor,
        "hashes": {
            "pit_policy_v2_hash": compute_pit_policy_v2_hash(),
            "representation_contract_sha256": compute_representation_contract_hash(),
            "rep_builders_v2_hash": compute_rep_builders_v2_hash(),
            "split_map_sha256": expected_split_map_sha256,
        },
        "audits": {
            "seq_applprev_pit_v2": ap_audit,
            **bureau_audit,
            "no_history_total_cases": int(
                ((meta_df["k_prev_kept"] == 0) & (meta_df["k_monthly_kept"] == 0) & (meta_df["k_contract_kept"] == 0)).sum()
            ),
            "no_graph_neighbors_cases": int(((meta_df["k_prev_kept"] == 0) & (meta_df["k_contract_kept"] == 0)).sum()),
        },
        "files": files_meta,
    }
    (out_dir / "extract_manifest_v2.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
