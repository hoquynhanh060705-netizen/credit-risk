"""DEC-EXP-027 Cohort Feature Builders & Feature Group Statistics under PIT Policy V2.

Pure Feature-layer module (G12-clean: zero imports from api/models/experiments; G15-clean: zero TEST access).
Materializes the 293-column union dataset (`case_id` + 253 canonical E27-D-RES + 39 `__t0` deltas) on
authorized splits (`TRAIN_FIT`, `TRAIN_STOP`, `VALIDATION`) while:
  - Reusing immutable `FREL_20261229_p1_3/p2_depth2.parquet` & `EREL_20261229_p1_4/e08_static.parquet` (0s ETL).
  - Running a memory-safe 8-pass hash scan (`MOD(case_id, 8)`) for the 20 new Active `cba2` `< M0` features.
  - Computing all 6 ODT columns EXCLUSIVELY through `credit_risk.features.on_demand.compute_whatif_odts_batch`.
  - Emitting `feature_group_stats.json` strictly on `TRAIN_FIT` (`n = 828,906`).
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

from credit_risk.features.on_demand import (
    INCOME_RATIO_MIN_VALID,
    ODT_EXTENDED_6,
    compute_whatif_odts_batch,
    compute_whatif_odts_single,
)
from credit_risk.features.pit_policy import (
    DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    NullDatePolicy,
    days_since_t0_eff_sql,
    dob_safe_age_years_sql,
    event_lt_t0_eff_sql,
    month_int_lt_m0_sql,
    shifted_t0_expr,
    window_days_t0_eff_sql,
)
from credit_risk.features.pit_v2_contract import (
    ALL_V2_CONTRACTS,
    CONTRACTS_V2_BY_NAME,
    E27_D_RES_COLUMNS,
    T0_SUFFIX,
    get_union_exp027_parquet_columns,
)
from credit_risk.features.sources import (
    PINNED_AUTHORIZED_COHORT_COUNTS,
    PINNED_SPLIT_MAP_SHA256,
    build_feature_source_view,
    inspect_raw_source_view,
    sql_quote,
)

BUILDERS_V2_VERSION: str = "E27-BUILDERS-V2.0"

# Exact minimal column projections per Bronze table (keeps DuckDB RSS < 1.5 GB on wide Parquet shards)
V2_SOURCE_PROJECTIONS: dict[str, tuple[str, ...]] = {
    "base": ("case_id", "date_decision", "WEEK_NUM"),
    "static_0": (
        "case_id",
        "credamount_770A", "annuity_780A", "pmtnum_254L",
        "cardtype_51L", "credtype_322L", "twobodfilling_608L",
        "inittransactioncode_186L", "inittransactionamount_650A", "downpmt_116A", "price_1097A",
        # RES-G1 (12 UNRESOLVED18)
        "mobilephncnt_593L", "homephncnt_628L", "applicationcnt_361L",
        "applicationscnt_464L", "applicationscnt_629L", "applicationscnt_867L", "applicationscnt_1086L",
        "maxannuity_159A", "maxdebt4_972A", "equalitydataagreement_891L", "equalityempfrom_62L",
        "lastdependentsnum_448L",
        # RES-G2 (21 static_0 repayment/DPD + eir_270L)
        "maxdpdlast3m_392P", "maxdpdlast6m_474P", "maxdpdlast9m_1059P", "maxdpdlast12m_727P", "maxdpdlast24m_143P",
        "maxdpdtolerance_374P", "avgdbddpdlast24m_3658932P", "avgdpdtolclosure24_3658938P", "avgmaxdpdlast9m_3716943P",
        "maxdbddpdlast1m_3658939P", "maxdbddpdtollast12m_3658940P", "mindbddpdlast24m_3658935P",
        "pctinstlsallpaidearl3d_427L", "pctinstlsallpaidlate1d_3546856L", "pctinstlsallpaidlate4d_3546849L",
        "pctinstlsallpaidlate6d_3546844L", "pctinstlsallpaidlat10d_839L",
        "numinstlsallpaid_934L", "numinstlswithdpd10_728L", "monthsannuity_845L", "eir_270L",
    ),
    "person_1": (
        "case_id", "num_group1", "mainoccupationinc_384A", "birth_259D",
        "incometype_1044T", "education_927M", "familystate_447L", "maritalst_703L",
        "empl_employedtotal_800L", "childnum_185L", "role_1084L", "relationshiptoclient_415T",
        "isreference_387L", "remitter_829L", "empl_employedfrom_271D",
        "empl_industry_691L", "language1_981M",
    ),
    "applprev_1": (
        "case_id", "num_group1", "creationdate_885D", "approvaldate_319D", "dateactivated_425D",
        "employedfrom_700D", "firstnonzeroinstldate_307D",
        "annuity_853A", "credamount_590A", "pmtnum_8L",
        "maxdpdtolerance_577P", "actualdpd_943P", "currdebt_94A", "outstandingdebt_522A",
        "status_219L", "rejectreason_755M",
        "credacc_credlmt_575A", "credacc_actualbalance_314A", "credacc_maxhisbal_375A",
        "credacc_transactions_402L", "tenor_203L", "downpmt_134A",
    ),
    "static_cb_0": (
        "case_id", "responsedate_1012D",
        "days30_165L", "days90_310L", "days120_123L", "days180_256L", "numberofqueries_373L",
        "firstquarter_103L", "secondquarter_766L", "thirdquarter_1082L", "fourthquarter_440L",
        "riskassesment_940T", "riskassesment_302T", "education_1103M", "maritalst_385M",
        "fortoday_1092L", "forweek_528L", "formonth_535L", "forquarter_634L", "foryear_850L", "for3years_504L",
    ),
    "credit_bureau_a_1": (
        "case_id", "num_group1",
        "dateofcredstart_739D", "dateofcredend_289D", "dateofcredstart_181D", "dateofrealrepmt_138D",
        "credlmt_935A", "totalamount_996A", "totaloutstanddebtvalue_39A", "debtoutstand_525A",
        "outstandingamount_362A", "residualamount_856A", "totaldebtoverduevalue_178A", "debtoverdue_47A",
        "monthlyinstlamount_332A", "contractst_545M", "purposeofcred_426M",
        "dpdmax_139P", "overdueamount_659A", "overdueamountmax_155A", "overdueamountmax2_14A",
        "numberofoverdueinstlmax_1039L", "numberofoverdueinstls_725L",
        "numberofoutstandinstls_59L", "numberofinstls_320L", "prolongationcount_1120L",
        "nominalrate_281L", "annualeffectiverate_199L", "numberofcontrsvalue_258L", "financialinstitution_591M",
        # Closed (RES-G3)
        "credlmt_230A", "totalamount_6A", "totaloutstanddebtvalue_668A", "totaldebtoverduevalue_718A",
        "monthlyinstlamount_674A", "contractst_964M", "purposeofcred_874M", "dpdmax_757P",
    ),
    "credit_bureau_b_1": (
        "case_id", "num_group1", "contractdate_551D",
        "amount_1115A", "credlmt_1052A", "credlmt_228A", "debtvalue_227A", "debtpastduevalue_732A",
        "residualamount_3940956A", "residualamount_127A", "instlamount_892A",
        "totalamount_503A", "totalamount_881A", "overdueamountmax_950A",
        "credquantity_1099L", "credquantity_984L", "contractst_516M", "purposeofcred_722M",
        "dpdmax_851P", "pmtdaysoverdue_1135P", "interestrateyearly_538L", "pmtnumpending_403L",
    ),
    "credit_bureau_a_2": (
        "case_id", "num_group1",
        "pmts_year_1139T", "pmts_month_158T", "pmts_dpd_1073P", "pmts_overdue_1140A",
        "collater_valueofguarantee_1124L",
    ),
}

CBA2_ACTIVE_NEW_20_COLS: tuple[str, ...] = (
    "cba2_act_dpd_3m_max", "cba2_act_dpd_3m_mean", "cba2_act_dpd_gt0_3m_share", "cba2_act_ovd_3m_max",
    "cba2_act_dpd_6m_max", "cba2_act_dpd_6m_mean", "cba2_act_dpd_gt0_6m_share", "cba2_act_ovd_6m_max",
    "cba2_act_dpd_12m_max", "cba2_act_dpd_12m_mean", "cba2_act_dpd_gt0_12m_share", "cba2_act_ovd_12m_max",
    "cba2_act_clean_streak_recent_months", "cba2_act_dpd_gt0_month_share", "cba2_act_dpd_ge30_share",
    "cba2_act_dpd_trend_3m_vs_prev3m", "cba2_act_dpd_trend_6m_vs_prev6m", "cba2_act_relapse_flag",
    "cba2_act_collater_val_max", "cba2_act_collater_val_sum",
)


def compute_builders_v2_formula_hash() -> str:
    payload = {
        "version": BUILDERS_V2_VERSION,
        "projections": {k: list(v) for k, v in sorted(V2_SOURCE_PROJECTIONS.items())},
        "cba2_new_20": list(CBA2_ACTIVE_NEW_20_COLS),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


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
    cols = V2_SOURCE_PROJECTIONS[table_name]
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


def _build_static0_sql(anchor_view: str, static0_view: str) -> str:
    res_g2_dpd = (
        "maxdpdlast3m_392P", "maxdpdlast6m_474P", "maxdpdlast9m_1059P", "maxdpdlast12m_727P", "maxdpdlast24m_143P",
        "maxdpdtolerance_374P", "avgdbddpdlast24m_3658932P", "avgdpdtolclosure24_3658938P", "avgmaxdpdlast9m_3716943P",
        "maxdbddpdlast1m_3658939P", "maxdbddpdtollast12m_3658940P", "mindbddpdlast24m_3658935P",
        "pctinstlsallpaidearl3d_427L", "pctinstlsallpaidlate1d_3546856L", "pctinstlsallpaidlate4d_3546849L",
        "pctinstlsallpaidlate6d_3546844L", "pctinstlsallpaidlat10d_839L",
        "numinstlsallpaid_934L", "numinstlswithdpd10_728L", "monthsannuity_845L", "eir_270L",
    )
    g2_exprs = ", ".join(f"CAST(st.{c} AS FLOAT) AS s0_{c}" for c in res_g2_dpd)
    return f"""
        SELECT
            s.case_id,
            CAST(st.credamount_770A AS FLOAT) AS requested_credit_amount,
            CAST(st.annuity_780A AS FLOAT) AS requested_annuity,
            CAST(st.pmtnum_254L AS FLOAT) AS static_pmtnum_254L,
            CAST(st.cardtype_51L AS VARCHAR) AS static_card_type,
            CAST(st.credtype_322L AS VARCHAR) AS static_credit_type,
            CAST(st.twobodfilling_608L AS VARCHAR) AS static_application_process_type,
            CAST(st.inittransactioncode_186L AS VARCHAR) AS static_init_tx_code,
            CAST(st.inittransactionamount_650A AS FLOAT) AS static_init_tx_amount,
            CAST(st.downpmt_116A AS FLOAT) AS static_downpmt_116A,
            CAST(st.price_1097A AS FLOAT) AS static_price_1097A,
            -- RES-G1
            CAST(st.mobilephncnt_593L AS FLOAT) AS static_same_mobile_person_count,
            CAST(st.homephncnt_628L AS FLOAT) AS static_home_phone_count,
            CAST(st.applicationcnt_361L AS FLOAT) AS static_same_email_application_count,
            CAST(st.applicationscnt_464L AS FLOAT) AS static_same_employer_applications_30d,
            CAST(st.applicationscnt_629L AS FLOAT) AS static_same_employer_applications_7d,
            CAST(st.applicationscnt_867L AS FLOAT) AS static_same_mobile_application_count,
            CAST(st.applicationscnt_1086L AS FLOAT) AS static_same_phone_application_count,
            CAST(st.maxannuity_159A AS FLOAT) AS static_previous_annuity_max,
            CAST(st.maxdebt4_972A AS FLOAT) AS static_historical_principal_debt_max,
            CAST(st.equalitydataagreement_891L AS FLOAT) AS static_demographic_change_flag,
            CAST(st.equalityempfrom_62L AS FLOAT) AS static_employment_length_change_flag,
            CAST(st.lastdependentsnum_448L AS DOUBLE) AS _s0_lastdependentsnum_448L,
            {g2_exprs}
        FROM {anchor_view} s
        LEFT JOIN {static0_view} st ON s.case_id = st.case_id
    """


def _build_person1_sql(anchor_view: str, person1_view: str) -> str:
    age_expr = dob_safe_age_years_sql("birth_259D", t0_col="t0_date", alias="p", t0_alias="s")
    e_lt14 = event_lt_t0_eff_sql("empl_employedfrom_271D", t0_col="t0_date", alias="p", t0_alias="s", offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS)
    e_d14 = days_since_t0_eff_sql("empl_employedfrom_271D", t0_col="t0_date", alias="p", t0_alias="s", offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS)
    e_lt0 = event_lt_t0_eff_sql("empl_employedfrom_271D", t0_col="t0_date", alias="p", t0_alias="s", offset_days=0)
    e_d0 = days_since_t0_eff_sql("empl_employedfrom_271D", t0_col="t0_date", alias="p", t0_alias="s", offset_days=0)
    return f"""
        WITH p0 AS (
            SELECT
                p.case_id,
                CAST(p.mainoccupationinc_384A AS FLOAT) AS main_monthly_income,
                CAST(({age_expr}) AS FLOAT) AS applicant_age,
                CAST(p.incometype_1044T AS VARCHAR) AS income_source_type,
                CAST(p.education_927M AS VARCHAR) AS education_level,
                COALESCE(CAST(p.familystate_447L AS VARCHAR), CAST(p.maritalst_703L AS VARCHAR)) AS marital_status,
                CAST(p.empl_employedtotal_800L AS VARCHAR) AS employment_length,
                CAST(p.childnum_185L AS DOUBLE) AS _p1_childnum0,
                CAST(CASE WHEN {e_lt14} THEN {e_d14} END AS FLOAT) AS p1_empl_tenure_t0d,
                CAST(CASE WHEN {e_lt0} THEN {e_d0} END AS FLOAT) AS p1_empl_tenure_t0d{T0_SUFFIX},
                CAST(p.empl_industry_691L AS VARCHAR) AS p1_empl_industry,
                CAST(p.language1_981M AS VARCHAR) AS p1_language
            FROM {person1_view} p
            INNER JOIN {anchor_view} s ON p.case_id = s.case_id
            WHERE p.num_group1 = 0
        ),
        pagg AS (
            SELECT
                p.case_id,
                CAST(MAX(p.childnum_185L) AS FLOAT) AS person_applicant_children_max,
                CAST(COUNT(*) AS FLOAT) AS person_record_count,
                CAST(COUNT(DISTINCT p.role_1084L) FILTER (WHERE p.role_1084L IS NOT NULL AND trim(CAST(p.role_1084L AS VARCHAR)) <> '') AS FLOAT) AS person_contact_role_nunique,
                CAST(COUNT(DISTINCT p.relationshiptoclient_415T) FILTER (WHERE p.relationshiptoclient_415T IS NOT NULL AND trim(CAST(p.relationshiptoclient_415T AS VARCHAR)) <> '') AS FLOAT) AS person_relationship_415_nunique,
                CAST(COUNT(DISTINCT p.education_927M) FILTER (WHERE p.education_927M IS NOT NULL AND trim(CAST(p.education_927M AS VARCHAR)) <> '') AS FLOAT) AS person_education_nunique,
                CAST(COUNT(*) FILTER (WHERE p.isreference_387L IS NOT NULL) AS FLOAT) AS person_reference_contact_observed_count,
                CAST(COUNT(*) FILTER (WHERE p.remitter_829L IS NOT NULL) AS FLOAT) AS person_remitter_observed_count,
                CAST(AVG(CASE WHEN p.mainoccupationinc_384A IS NULL THEN 1.0 ELSE 0.0 END) AS FLOAT) AS person_main_income_missing_ratio
            FROM {person1_view} p
            INNER JOIN {anchor_view} s ON p.case_id = s.case_id
            GROUP BY p.case_id
        )
        SELECT
            s.case_id,
            p0.main_monthly_income,
            p0.applicant_age,
            p0.income_source_type,
            p0.education_level,
            p0.marital_status,
            p0.employment_length,
            pagg.person_applicant_children_max,
            COALESCE(pagg.person_record_count, 0.0)::FLOAT AS person_record_count,
            COALESCE(pagg.person_contact_role_nunique, 0.0)::FLOAT AS person_contact_role_nunique,
            COALESCE(pagg.person_relationship_415_nunique, 0.0)::FLOAT AS person_relationship_415_nunique,
            COALESCE(pagg.person_education_nunique, 0.0)::FLOAT AS person_education_nunique,
            COALESCE(pagg.person_reference_contact_observed_count, 0.0)::FLOAT AS person_reference_contact_observed_count,
            COALESCE(pagg.person_remitter_observed_count, 0.0)::FLOAT AS person_remitter_observed_count,
            pagg.person_main_income_missing_ratio,
            p0.p1_empl_tenure_t0d,
            p0.p1_empl_tenure_t0d{T0_SUFFIX},
            p0.p1_empl_industry,
            p0.p1_language,
            p0._p1_childnum0
        FROM {anchor_view} s
        LEFT JOIN p0 ON s.case_id = p0.case_id
        LEFT JOIN pagg ON s.case_id = pagg.case_id
    """


def _build_applprev1_sql(
    anchor_view: str,
    applprev1_view: str,
    age_table: str,
    *,
    offset_days: int,
    suffix: str = "",
    b0_only: bool = False,
) -> str:
    ev_lt = event_lt_t0_eff_sql("creationdate_885D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    app_lt = event_lt_t0_eff_sql("approvaldate_319D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    act_lt = event_lt_t0_eff_sql("dateactivated_425D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    emp_lt = event_lt_t0_eff_sql("employedfrom_700D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    t0_eff = shifted_t0_expr(t0_col="t0_date", t0_alias="s", offset_days=offset_days)
    d_cre = days_since_t0_eff_sql("creationdate_885D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    d_emp = days_since_t0_eff_sql("employedfrom_700D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    w30 = window_days_t0_eff_sql("creationdate_885D", 30, t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    w90 = window_days_t0_eff_sql("creationdate_885D", 90, t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    w180 = window_days_t0_eff_sql("creationdate_885D", 180, t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    w365 = window_days_t0_eff_sql("creationdate_885D", 365, t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    w270 = window_days_t0_eff_sql("creationdate_885D", 270, t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)

    sx = suffix
    extra_select = ""
    if not b0_only:
        extra_select = f"""
            , COALESCE(a.ap_cnt_365d, 0.0)::FLOAT AS ap_cnt_365d_t0d{sx}
            , CAST(a.ap_avgdpd_tol AS FLOAT) AS ap_avgdpd_tol_t0d{sx}
            , CAST(a.ap_outdebt_sum AS FLOAT) AS ap_outdebt_sum_t0d{sx}
            , CAST(a.ap_outdebt_max AS FLOAT) AS ap_outdebt_max_t0d{sx}
            , CAST(CASE WHEN a.ap_outdebt_sum > 0 THEN a.ap_currdebt_sum / a.ap_outdebt_sum END AS FLOAT) AS ratio_internal_currdebt_to_outdebt_t0d{sx}
            , CAST(a.ap_denied_rate AS FLOAT) AS ap_denied_rate_t0d{sx}
            , CAST(a.ap_cancelled_rate AS FLOAT) AS ap_cancelled_rate_t0d{sx}
            , CAST(a.ap_denied_9m_cnt AS FLOAT) AS ap_denied_9m_cnt_t0d{sx}
            , CAST(a.ap_reject_reason_nunique AS FLOAT) AS ap_reject_reason_nunique_t0d{sx}
            , CAST(a.ap_closed_k_cnt AS FLOAT) AS ap_closed_k_cnt_t0d{sx}
            , CAST(a.ap_active_a_cnt AS FLOAT) AS ap_active_a_cnt_t0d{sx}
            , CAST(a.ap_credacc_lmt_max AS FLOAT) AS ap_credacc_lmt_max_t0d{sx}
            , CAST(a.ap_credacc_bal_max AS FLOAT) AS ap_credacc_bal_max_t0d{sx}
            , CAST(a.ap_credacc_maxhisbal AS FLOAT) AS ap_credacc_maxhisbal_t0d{sx}
            , CAST(a.ap_credacc_tx_sum AS FLOAT) AS ap_credacc_tx_sum_t0d{sx}
            , CAST(a.ap_tenor_mean AS FLOAT) AS ap_tenor_mean_t0d{sx}
            , CAST(a.ap_tenor_max AS FLOAT) AS ap_tenor_max_t0d{sx}
            , CAST(a.ap_downpmt_mean AS FLOAT) AS ap_downpmt_mean_t0d{sx}
        """

    return f"""
        WITH flt AS (
            SELECT
                c.case_id,
                c.num_group1,
                TRY_CAST(CAST(c.creationdate_885D AS VARCHAR) AS DATE) AS cre_d,
                ({app_lt}) AS is_appr,
                ({act_lt}) AS is_act,
                ({emp_lt}) AS emp_ok,
                ({d_cre})::DOUBLE AS cre_age_days,
                CASE WHEN {emp_lt} THEN ({d_emp})::DOUBLE END AS emp_tenure_days,
                ({w30}) AS in_30d,
                ({w90}) AS in_90d,
                ({w180}) AS in_180d,
                ({w365}) AS in_365d,
                ({w270}) AS in_270d,
                CASE
                    WHEN ({act_lt}) AND c.credamount_590A > 0 AND c.pmtnum_8L > 0 AND TRY_CAST(CAST(c.firstnonzeroinstldate_307D AS VARCHAR) AS DATE) IS NOT NULL
                    THEN c.credamount_590A * GREATEST(0.0, LEAST(1.0,
                        (c.pmtnum_8L - GREATEST(0.0, CAST(date_diff('month', TRY_CAST(CAST(c.firstnonzeroinstldate_307D AS VARCHAR) AS DATE), {t0_eff}) AS DOUBLE))) / c.pmtnum_8L
                    ))
                END AS sched_rem_princ,
                c.annuity_853A,
                c.credamount_590A,
                c.maxdpdtolerance_577P,
                c.actualdpd_943P,
                c.currdebt_94A,
                c.outstandingdebt_522A,
                CAST(c.status_219L AS VARCHAR) AS status_219L,
                CAST(c.rejectreason_755M AS VARCHAR) AS rejectreason_755M,
                c.credacc_credlmt_575A,
                c.credacc_actualbalance_314A,
                c.credacc_maxhisbal_375A,
                c.credacc_transactions_402L,
                c.tenor_203L,
                c.downpmt_134A
            FROM {applprev1_view} c
            INNER JOIN {anchor_view} s ON c.case_id = s.case_id
            WHERE {ev_lt}
        ),
        gaps AS (
            SELECT
                case_id,
                DATEDIFF('day', LAG(cre_d) OVER (PARTITION BY case_id ORDER BY cre_d ASC, num_group1 ASC), cre_d)::DOUBLE AS gap_days
            FROM flt
        ),
        gap_med AS (
            SELECT case_id, MEDIAN(gap_days) FILTER (WHERE gap_days IS NOT NULL) AS inter_arrival_med
            FROM gaps
            GROUP BY case_id
        ),
        latest_emp AS (
            SELECT case_id, emp_tenure_days
            FROM (
                SELECT case_id, emp_tenure_days,
                       ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY cre_d DESC, num_group1 ASC) AS rn
                FROM flt
                WHERE emp_ok AND emp_tenure_days IS NOT NULL
            )
            WHERE rn = 1
        ),
        agg AS (
            SELECT
                case_id,
                COUNT(*)::DOUBLE AS cnt_all,
                COUNT(annuity_853A)::DOUBLE AS ann_nn, SUM(annuity_853A) AS ann_sum, AVG(annuity_853A) AS ann_avg, MIN(annuity_853A) AS ann_min, MAX(annuity_853A) AS ann_max,
                COUNT(credamount_590A)::DOUBLE AS crd_nn, SUM(credamount_590A) AS crd_sum, AVG(credamount_590A) AS crd_avg, MIN(credamount_590A) AS crd_min, MAX(credamount_590A) AS crd_max,
                1.0 - AVG(CASE WHEN is_appr THEN 1.0 ELSE 0.0 END) AS non_appr_rate,
                COUNT(*) FILTER (WHERE is_act)::DOUBLE AS act_cnt,
                SUM(sched_rem_princ) AS srp_sum, AVG(sched_rem_princ) AS srp_avg, MAX(sched_rem_princ) AS srp_max,
                COUNT(*) FILTER (WHERE in_30d)::DOUBLE AS ap_cnt_30d,
                COUNT(*) FILTER (WHERE in_90d)::DOUBLE AS ap_cnt_90d,
                COUNT(*) FILTER (WHERE in_180d)::DOUBLE AS ap_cnt_180d,
                COUNT(*) FILTER (WHERE in_365d)::DOUBLE AS ap_cnt_365d,
                MIN(cre_age_days) AS recency_days,
                MAX(cre_age_days) AS rel_tenure_days,
                MAX(maxdpdtolerance_577P) AS ap_maxdpd_tol,
                AVG(maxdpdtolerance_577P) AS ap_avgdpd_tol,
                MAX(actualdpd_943P) AS ap_actualdpd_max,
                SUM(currdebt_94A) AS ap_currdebt_sum,
                MAX(currdebt_94A) AS ap_currdebt_max,
                SUM(outstandingdebt_522A) AS ap_outdebt_sum,
                MAX(outstandingdebt_522A) AS ap_outdebt_max,
                AVG(CASE WHEN status_219L = 'D' THEN 1.0 ELSE 0.0 END) AS ap_denied_rate,
                AVG(CASE WHEN status_219L = 'T' THEN 1.0 ELSE 0.0 END) AS ap_cancelled_rate,
                COUNT(*) FILTER (WHERE status_219L = 'D' AND in_270d)::DOUBLE AS ap_denied_9m_cnt,
                COUNT(DISTINCT CASE WHEN rejectreason_755M IS NOT NULL AND trim(rejectreason_755M) NOT IN ('', 'a55475b1', 'XAP') THEN rejectreason_755M END)::DOUBLE AS ap_reject_reason_nunique,
                COUNT(*) FILTER (WHERE status_219L = 'K')::DOUBLE AS ap_closed_k_cnt,
                COUNT(*) FILTER (WHERE status_219L = 'A')::DOUBLE AS ap_active_a_cnt,
                MAX(credacc_credlmt_575A) AS ap_credacc_lmt_max,
                MAX(credacc_actualbalance_314A) AS ap_credacc_bal_max,
                MAX(credacc_maxhisbal_375A) AS ap_credacc_maxhisbal,
                SUM(credacc_transactions_402L) AS ap_credacc_tx_sum,
                AVG(tenor_203L) AS ap_tenor_mean,
                MAX(tenor_203L) AS ap_tenor_max,
                AVG(downpmt_134A) AS ap_downpmt_mean
            FROM flt
            GROUP BY case_id
        )
        SELECT
            s.case_id,
            COALESCE(a.cnt_all, 0.0)::FLOAT AS d01_applprev_record_count{sx},
            COALESCE(a.ann_nn, 0.0)::FLOAT AS d01_applprev_annuity_853A_nonnull_count{sx},
            CAST(a.ann_sum AS FLOAT) AS d01_applprev_annuity_853A_sum{sx},
            CAST(a.ann_avg AS FLOAT) AS d01_applprev_annuity_853A_avg{sx},
            CAST(a.ann_min AS FLOAT) AS d01_applprev_annuity_853A_min{sx},
            CAST(a.ann_max AS FLOAT) AS d01_applprev_annuity_853A_max{sx},
            COALESCE(a.crd_nn, 0.0)::FLOAT AS d01_applprev_credamount_590A_nonnull_count{sx},
            CAST(a.crd_sum AS FLOAT) AS d01_applprev_credamount_590A_sum{sx},
            CAST(a.crd_avg AS FLOAT) AS d01_applprev_credamount_590A_avg{sx},
            CAST(a.crd_min AS FLOAT) AS d01_applprev_credamount_590A_min{sx},
            CAST(a.crd_max AS FLOAT) AS d01_applprev_credamount_590A_max{sx},
            CAST(a.non_appr_rate AS FLOAT) AS rep_ap_non_approval_rate_t0d{sx},
            COALESCE(a.act_cnt, 0.0)::FLOAT AS rep_ap_activated_cnt_t0d{sx},
            CAST(a.srp_sum AS FLOAT) AS rep_ap_sched_rem_principal_sum_t0d{sx},
            CAST(a.srp_avg AS FLOAT) AS rep_ap_sched_rem_principal_avg_t0d{sx},
            CAST(a.srp_max AS FLOAT) AS rep_ap_sched_rem_principal_max_t0d{sx},
            CAST(le.emp_tenure_days AS FLOAT) AS rep_ap_empl_tenure_days_t0d{sx},
            CAST(CASE WHEN le.emp_tenure_days IS NOT NULL AND ag.applicant_age > 18.0
                      THEN le.emp_tenure_days / ((ag.applicant_age - 18.0) * 365.25) END AS FLOAT) AS ap_empl_tenure_to_working_age_ratio_t0d{sx},
            COALESCE(a.ap_cnt_30d, 0.0)::FLOAT AS ap_cnt_30d_t0d{sx},
            COALESCE(a.ap_cnt_90d, 0.0)::FLOAT AS ap_cnt_90d_t0d{sx},
            COALESCE(a.ap_cnt_180d, 0.0)::FLOAT AS ap_cnt_180d_t0d{sx},
            CAST(a.recency_days AS FLOAT) AS ap_recency_days_t0d{sx},
            CAST(a.rel_tenure_days AS FLOAT) AS ap_rel_tenure_days_t0d{sx},
            CAST(gm.inter_arrival_med AS FLOAT) AS ap_inter_arrival_median_days{sx},
            CAST(a.ap_maxdpd_tol AS FLOAT) AS ap_maxdpd_tol_t0d{sx},
            CAST(a.ap_actualdpd_max AS FLOAT) AS ap_actualdpd_max_t0d{sx},
            CAST(a.ap_currdebt_sum AS FLOAT) AS ap_currdebt_sum_t0d{sx},
            CAST(a.ap_currdebt_max AS FLOAT) AS ap_currdebt_max_t0d{sx}
            {extra_select}
        FROM {anchor_view} s
        LEFT JOIN agg a ON s.case_id = a.case_id
        LEFT JOIN latest_emp le ON s.case_id = le.case_id
        LEFT JOIN gap_med gm ON s.case_id = gm.case_id
        LEFT JOIN {age_table} ag ON s.case_id = ag.case_id
    """


def _build_static_cb0_sql(anchor_view: str, scb0_view: str) -> str:
    return f"""
        SELECT
            s.case_id,
            CAST(cb.days30_165L AS FLOAT) AS bureau_queries_past_30d,
            CAST(cb.days90_310L AS FLOAT) AS scb_days90_310L,
            CAST(cb.days120_123L AS FLOAT) AS scb_days120_123L,
            CAST(cb.days180_256L AS FLOAT) AS scb_days180_256L,
            CAST(cb.numberofqueries_373L AS FLOAT) AS bureau_total_queries,
            CAST(CASE WHEN cb.numberofqueries_373L > 0 THEN cb.days30_165L / cb.numberofqueries_373L END AS FLOAT) AS ratio_query_intensity_30d,
            CAST(CASE WHEN cb.days180_256L > 0 THEN cb.days30_165L / cb.days180_256L END AS FLOAT) AS ratio_query_30d_to_180d,
            CAST(cb.firstquarter_103L AS FLOAT) AS scb_firstquarter_103L,
            CAST(cb.secondquarter_766L AS FLOAT) AS scb_secondquarter_766L,
            CAST(cb.thirdquarter_1082L AS FLOAT) AS scb_thirdquarter_1082L,
            CAST(cb.fourthquarter_440L AS FLOAT) AS scb_fourthquarter_440L,
            TRY_CAST(cb.riskassesment_940T AS FLOAT) AS bureau_risk_score,
            CAST(cb.riskassesment_302T AS VARCHAR) AS scb_riskassesment_302T,
            CAST(cb.education_1103M AS VARCHAR) AS scb_education_1103M,
            CAST(cb.maritalst_385M AS VARCHAR) AS scb_maritalst_385M,
            CAST(cb.fortoday_1092L AS FLOAT) AS scb_fortoday_1092L,
            CAST(cb.forweek_528L AS FLOAT) AS scb_forweek_528L,
            CAST(cb.formonth_535L AS FLOAT) AS scb_formonth_535L,
            CAST(cb.forquarter_634L AS FLOAT) AS scb_forquarter_634L,
            CAST(cb.foryear_850L AS FLOAT) AS scb_foryear_850L,
            CAST(cb.for3years_504L AS FLOAT) AS scb_for3years_504L
        FROM {anchor_view} s
        LEFT JOIN {scb0_view} cb ON s.case_id = cb.case_id
    """


def _build_cba1_sql(anchor_view: str, cba1_view: str, *, offset_days: int, suffix: str = "", b0_only: bool = False) -> str:
    act_lt = event_lt_t0_eff_sql("dateofcredstart_739D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    cls_s_lt = event_lt_t0_eff_sql("dateofcredstart_181D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    cls_r_lt = event_lt_t0_eff_sql("dateofrealrepmt_138D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    d_act = days_since_t0_eff_sql("dateofcredstart_739D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    w180 = window_days_t0_eff_sql("dateofcredstart_739D", 180, t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    sx = suffix

    if b0_only:
        return f"""
            WITH act AS (
                SELECT
                    c.case_id,
                    COUNT(c.credlmt_935A)::DOUBLE AS lim_cnt,
                    MAX(c.credlmt_935A) AS lim_max,
                    MAX(c.totalamount_996A) AS tot_max,
                    MAX(c.totaloutstanddebtvalue_39A) AS out_max,
                    MAX(c.totaldebtoverduevalue_178A) AS ovd_max,
                    AVG(c.monthlyinstlamount_332A) AS inst_mean,
                    MAX(c.monthlyinstlamount_332A) AS inst_max,
                    COUNT(DISTINCT c.contractst_545M) FILTER (WHERE c.contractst_545M IS NOT NULL AND trim(CAST(c.contractst_545M AS VARCHAR)) <> '')::DOUBLE AS st_dist,
                    COUNT(DISTINCT c.purposeofcred_426M) FILTER (WHERE c.purposeofcred_426M IS NOT NULL AND trim(CAST(c.purposeofcred_426M AS VARCHAR)) <> '')::DOUBLE AS purp_dist
                FROM {cba1_view} c
                INNER JOIN {anchor_view} s ON c.case_id = s.case_id
                WHERE {act_lt}
                GROUP BY c.case_id
            )
            SELECT
                s.case_id,
                COALESCE(a.lim_cnt, 0.0)::FLOAT AS cba_active_limit_observed_count{sx},
                CAST(a.lim_max AS FLOAT) AS cba_active_credit_limit_max{sx},
                CAST(a.tot_max AS FLOAT) AS cba_active_total_amount_max{sx},
                CAST(a.out_max AS FLOAT) AS cba_active_outstanding_max{sx},
                CAST(a.ovd_max AS FLOAT) AS cba_active_overdue_max{sx},
                CAST(a.inst_mean AS FLOAT) AS cba_active_monthly_instalment_mean{sx},
                CAST(a.inst_max AS FLOAT) AS cba_active_monthly_instalment_max{sx},
                COALESCE(a.st_dist, 0.0)::FLOAT AS cba_contract_status_distinct_count{sx},
                COALESCE(a.purp_dist, 0.0)::FLOAT AS cba_active_credit_purpose_distinct_count{sx},
                CAST(CASE WHEN a.lim_max > 0 THEN a.ovd_max / a.lim_max END AS FLOAT) AS ratio_overdue_to_credit_limit{sx}
            FROM {anchor_view} s
            LEFT JOIN act a ON s.case_id = a.case_id
        """

    return f"""
        WITH act AS (
            SELECT
                c.case_id,
                COUNT(*)::DOUBLE AS act_cnt,
                COUNT(c.credlmt_935A)::DOUBLE AS lim_cnt,
                MAX(c.credlmt_935A) AS lim_max,
                SUM(c.credlmt_935A) AS lim_sum,
                MAX(c.totalamount_996A) AS tot_max,
                SUM(c.totalamount_996A) AS tot_sum,
                MAX(c.totaloutstanddebtvalue_39A) AS out_max,
                SUM(c.totaloutstanddebtvalue_39A) AS out_sum,
                SUM(c.debtoutstand_525A) AS debt525_sum,
                SUM(c.outstandingamount_362A) AS out362_sum,
                SUM(c.residualamount_856A) AS res856_sum,
                MAX(c.totaldebtoverduevalue_178A) AS ovd_max,
                SUM(c.totaldebtoverduevalue_178A) AS ovd_sum,
                AVG(c.monthlyinstlamount_332A) AS inst_mean,
                MAX(c.monthlyinstlamount_332A) AS inst_max,
                SUM(c.monthlyinstlamount_332A) AS inst_sum,
                SUM(GREATEST(COALESCE(c.credlmt_935A, 0.0), COALESCE(c.totalamount_996A, 0.0))) AS exp_sum,
                AVG(CASE WHEN c.numberofinstls_320L > 0 THEN c.numberofoutstandinstls_59L / c.numberofinstls_320L END) AS rem_instl_ratio_mean,
                AVG(CASE
                    WHEN TRY_CAST(CAST(c.dateofcredend_289D AS VARCHAR) AS DATE) IS NOT NULL
                         AND DATEDIFF('day', TRY_CAST(CAST(c.dateofcredstart_739D AS VARCHAR) AS DATE), TRY_CAST(CAST(c.dateofcredend_289D AS VARCHAR) AS DATE)) > 0
                    THEN ({d_act})::DOUBLE / DATEDIFF('day', TRY_CAST(CAST(c.dateofcredstart_739D AS VARCHAR) AS DATE), TRY_CAST(CAST(c.dateofcredend_289D AS VARCHAR) AS DATE))::DOUBLE
                END) AS elapsed_mat_ratio,
                MAX(({d_act})::DOUBLE) AS oldest_days,
                MIN(({d_act})::DOUBLE) AS newest_days,
                COUNT(*) FILTER (WHERE {w180})::DOUBLE AS new_6m_cnt,
                COUNT(DISTINCT c.contractst_545M) FILTER (WHERE c.contractst_545M IS NOT NULL AND trim(CAST(c.contractst_545M AS VARCHAR)) <> '')::DOUBLE AS st_dist,
                COUNT(DISTINCT c.purposeofcred_426M) FILTER (WHERE c.purposeofcred_426M IS NOT NULL AND trim(CAST(c.purposeofcred_426M AS VARCHAR)) <> '')::DOUBLE AS purp_dist,
                COUNT(DISTINCT c.financialinstitution_591M) FILTER (WHERE c.financialinstitution_591M IS NOT NULL AND trim(CAST(c.financialinstitution_591M AS VARCHAR)) <> '')::DOUBLE AS fininst_nunique,
                MAX(c.numberofcontrsvalue_258L) AS numcontrs_max,
                SUM(c.prolongationcount_1120L) AS prolong_sum,
                AVG(c.nominalrate_281L) AS nomrate_mean,
                AVG(c.annualeffectiverate_199L) AS aer_mean,
                MAX(c.dpdmax_139P) AS dpd139_max,
                AVG(c.dpdmax_139P) AS dpd139_mean,
                MAX(c.overdueamountmax_155A) AS ovd155_max,
                MAX(c.overdueamountmax2_14A) AS ovd14_max,
                MAX(c.numberofoverdueinstlmax_1039L) AS numovd1039_max,
                MAX(c.numberofoverdueinstls_725L) AS numovd725_max,
                MAX(c.overdueamount_659A) AS ovdamt659_max,
                MAX(c.debtoverdue_47A) AS debtovd47_max
            FROM {cba1_view} c
            INNER JOIN {anchor_view} s ON c.case_id = s.case_id
            WHERE {act_lt}
            GROUP BY c.case_id
        ),
        cls AS (
            SELECT
                c.case_id,
                COUNT(c.credlmt_230A)::DOUBLE AS cls_lim_cnt,
                MAX(c.credlmt_230A) AS cls_lim_max,
                MAX(c.totalamount_6A) AS cls_tot_max,
                MAX(c.totaloutstanddebtvalue_668A) AS cls_out_max,
                MAX(c.totaldebtoverduevalue_718A) AS cls_ovd_max,
                AVG(c.monthlyinstlamount_674A) AS cls_inst_mean,
                COUNT(DISTINCT c.contractst_964M) FILTER (WHERE c.contractst_964M IS NOT NULL AND trim(CAST(c.contractst_964M AS VARCHAR)) <> '')::DOUBLE AS cls_st_dist,
                COUNT(DISTINCT c.purposeofcred_874M) FILTER (WHERE c.purposeofcred_874M IS NOT NULL AND trim(CAST(c.purposeofcred_874M AS VARCHAR)) <> '')::DOUBLE AS cls_purp_dist,
                MAX(c.dpdmax_757P) AS cls_dpd757_max
            FROM {cba1_view} c
            INNER JOIN {anchor_view} s ON c.case_id = s.case_id
            WHERE ({cls_s_lt}) AND ({cls_r_lt})
            GROUP BY c.case_id
        )
        SELECT
            s.case_id,
            COALESCE(a.lim_cnt, 0.0)::FLOAT AS cba_active_limit_observed_count,
            CAST(a.lim_max AS FLOAT) AS cba_active_credit_limit_max,
            CAST(a.tot_max AS FLOAT) AS cba_active_total_amount_max,
            CAST(a.out_max AS FLOAT) AS cba_active_outstanding_max,
            CAST(a.ovd_max AS FLOAT) AS cba_active_overdue_max,
            CAST(a.inst_mean AS FLOAT) AS cba_active_monthly_instalment_mean,
            CAST(a.inst_max AS FLOAT) AS cba_active_monthly_instalment_max,
            COALESCE(a.st_dist, 0.0)::FLOAT AS cba_contract_status_distinct_count,
            COALESCE(a.purp_dist, 0.0)::FLOAT AS cba_active_credit_purpose_distinct_count,
            CAST(CASE WHEN a.lim_max > 0 THEN a.ovd_max / a.lim_max END AS FLOAT) AS ratio_overdue_to_credit_limit,
            COALESCE(a.act_cnt, 0.0)::FLOAT AS cba_act_cnt_t0d,
            CAST(a.lim_sum AS FLOAT) AS cba_act_credlmt_sum_t0d,
            CAST(a.tot_sum AS FLOAT) AS cba_act_totalamt_sum_t0d,
            CAST(a.out_sum AS FLOAT) AS cba_act_outstand_sum_t0d,
            CAST(a.debt525_sum AS FLOAT) AS cba_act_debtoutstand_525_sum_t0d,
            CAST(a.out362_sum AS FLOAT) AS cba_act_outamt_362_sum_t0d,
            CAST(a.res856_sum AS FLOAT) AS cba_act_residual_856_sum_t0d,
            CAST(a.inst_sum AS FLOAT) AS cba_act_instl_sum_t0d,
            CAST(CASE WHEN a.exp_sum > 0 THEN a.out_sum / a.exp_sum END AS FLOAT) AS cba_act_util_sum_t0d,
            CAST(a.rem_instl_ratio_mean AS FLOAT) AS cba_act_rem_instl_ratio_mean_t0d,
            CAST(a.elapsed_mat_ratio AS FLOAT) AS cba_act_elapsed_mat_ratio_t0d,
            CAST(a.oldest_days AS FLOAT) AS cba_act_oldest_days_t0d,
            CAST(a.newest_days AS FLOAT) AS cba_act_newest_days_t0d,
            COALESCE(a.new_6m_cnt, 0.0)::FLOAT AS cba_act_new_6m_cnt_t0d,
            COALESCE(a.fininst_nunique, 0.0)::FLOAT AS cba_act_fininst_nunique_t0d,
            CAST(a.numcontrs_max AS FLOAT) AS cba_act_numcontrs_258_max_t0d,
            CAST(a.prolong_sum AS FLOAT) AS cba_act_prolong_sum_t0d,
            CAST(a.nomrate_mean AS FLOAT) AS cba_act_nomrate_mean_t0d,
            CAST(a.aer_mean AS FLOAT) AS cba_act_aer_mean_t0d,
            CAST(a.dpd139_max AS FLOAT) AS cba_act_dpdmax_139P_max_t0d,
            CAST(a.dpd139_mean AS FLOAT) AS cba_act_dpdmax_139P_mean_t0d,
            CAST(a.ovd155_max AS FLOAT) AS cba_act_ovdmax_155_max_t0d,
            CAST(a.ovd14_max AS FLOAT) AS cba_act_ovdmax2_14_max_t0d,
            CAST(a.numovd1039_max AS FLOAT) AS cba_act_numovdinstlmax_1039_max_t0d,
            CAST(a.numovd725_max AS FLOAT) AS cba_act_numovdinstl_725_max_t0d,
            CAST(a.ovdamt659_max AS FLOAT) AS cba_act_ovdamt_659_max_t0d,
            CAST(a.debtovd47_max AS FLOAT) AS cba_act_debtoverdue_47_max_t0d,
            CAST(a.ovd_sum AS FLOAT) AS cba_act_overdue_sum_t0d,
            -- RES-G3 Closed (9)
            COALESCE(cl.cls_lim_cnt, 0.0)::FLOAT AS cba_closed_limit_observed_count,
            CAST(cl.cls_lim_max AS FLOAT) AS cba_closed_credit_limit_max,
            CAST(cl.cls_tot_max AS FLOAT) AS cba_closed_total_amount_max,
            CAST(cl.cls_out_max AS FLOAT) AS cba_closed_outstanding_max,
            CAST(cl.cls_ovd_max AS FLOAT) AS cba_closed_overdue_max,
            CAST(cl.cls_inst_mean AS FLOAT) AS cba_closed_monthly_instalment_mean,
            COALESCE(cl.cls_st_dist, 0.0)::FLOAT AS cba_closed_status_distinct_count,
            COALESCE(cl.cls_purp_dist, 0.0)::FLOAT AS cba_closed_credit_purpose_distinct_count,
            CAST(cl.cls_dpd757_max AS FLOAT) AS cba_cls_dpdmax_757P_max_t0d
        FROM {anchor_view} s
        LEFT JOIN act a ON s.case_id = a.case_id
        LEFT JOIN cls cl ON s.case_id = cl.case_id
    """


def _build_cbb1_sql(anchor_view: str, cbb1_view: str, *, offset_days: int) -> str:
    ev_lt = event_lt_t0_eff_sql("contractdate_551D", t0_col="t0_date", alias="c", t0_alias="s", offset_days=offset_days)
    return f"""
        WITH agg AS (
            SELECT
                c.case_id,
                COUNT(*)::DOUBLE AS rec_cnt,
                MAX(c.amount_1115A) AS amt_max,
                COUNT(c.credlmt_1052A)::DOUBLE AS lim_cnt,
                MAX(c.credlmt_1052A) AS act_lim_max,
                MAX(c.credlmt_228A) AS cls_lim_max,
                MAX(c.debtvalue_227A) AS debt_max,
                SUM(c.debtvalue_227A) AS debt_sum,
                MAX(c.debtpastduevalue_732A) AS unpaid_max,
                MAX(c.residualamount_3940956A) AS res_max,
                MAX(c.residualamount_127A) AS gres_max,
                AVG(c.instlamount_892A) AS inst_mean,
                MAX(c.instlamount_892A) AS inst_max,
                MAX(c.totalamount_503A) AS act_sec_max,
                MAX(c.totalamount_881A) AS cls_sec_max,
                MAX(c.overdueamountmax_950A) AS ovd_max,
                MAX(c.credquantity_1099L) AS qty_max,
                MAX(c.credquantity_984L) AS cls_qty_max,
                COUNT(DISTINCT c.contractst_516M) FILTER (WHERE c.contractst_516M IS NOT NULL AND trim(CAST(c.contractst_516M AS VARCHAR)) <> '')::DOUBLE AS st_dist,
                COUNT(DISTINCT c.purposeofcred_722M) FILTER (WHERE c.purposeofcred_722M IS NOT NULL AND trim(CAST(c.purposeofcred_722M AS VARCHAR)) <> '')::DOUBLE AS purp_dist,
                MAX(c.dpdmax_851P) AS dpd851_max,
                MAX(c.pmtdaysoverdue_1135P) AS pmtdpd1135_max,
                AVG(c.interestrateyearly_538L) AS eir_mean,
                MAX(c.pmtnumpending_403L) AS pmtpend_max
            FROM {cbb1_view} c
            INNER JOIN {anchor_view} s ON c.case_id = s.case_id
            WHERE {ev_lt}
            GROUP BY c.case_id
        )
        SELECT
            s.case_id,
            COALESCE(a.rec_cnt, 0.0)::FLOAT AS cbb_record_count,
            CAST(a.amt_max AS FLOAT) AS cbb_active_credit_amount_max,
            COALESCE(a.lim_cnt, 0.0)::FLOAT AS cbb_active_limit_observed_count,
            CAST(a.act_lim_max AS FLOAT) AS cbb_active_credit_limit_max,
            CAST(a.cls_lim_max AS FLOAT) AS cbb_closed_credit_limit_max,
            CAST(a.debt_max AS FLOAT) AS cbb_outstanding_debt_max,
            CAST(a.unpaid_max AS FLOAT) AS cbb_unpaid_debt_max,
            CAST(a.res_max AS FLOAT) AS cbb_active_residual_amount_max,
            CAST(a.gres_max AS FLOAT) AS cbb_active_guaranteed_residual_max,
            CAST(a.inst_mean AS FLOAT) AS cbb_active_instalment_mean,
            CAST(a.inst_max AS FLOAT) AS cbb_active_instalment_max,
            CAST(a.act_sec_max AS FLOAT) AS cbb_active_secured_total_amount_max,
            CAST(a.cls_sec_max AS FLOAT) AS cbb_closed_secured_total_amount_max,
            CAST(a.ovd_max AS FLOAT) AS cbb_active_overdue_amount_max,
            CAST(a.qty_max AS FLOAT) AS cbb_reported_credit_quantity_max,
            CAST(a.cls_qty_max AS FLOAT) AS cbb_reported_closed_credit_quantity_max,
            COALESCE(a.st_dist, 0.0)::FLOAT AS cbb_contract_status_distinct_count,
            COALESCE(a.purp_dist, 0.0)::FLOAT AS cbb_active_credit_purpose_distinct_count,
            CAST(a.dpd851_max AS FLOAT) AS cbb_dpdmax_851P_max_t0d,
            CAST(a.pmtdpd1135_max AS FLOAT) AS cbb_pmtdpd_1135P_max_t0d,
            CAST(a.eir_mean AS FLOAT) AS cbb_eir_mean_t0d,
            CAST(a.debt_sum AS FLOAT) AS cbb_debt_sum_t0d,
            CAST(a.pmtpend_max AS FLOAT) AS cbb_pmtnumpending_max_t0d
        FROM {anchor_view} s
        LEFT JOIN agg a ON s.case_id = a.case_id
    """


def build_cba2_active_new20_partitioned(
    con: duckdb.DuckDBPyConnection,
    *,
    anchor_view: str,
    cba2_view: str,
    n_partitions: int = 8,
) -> pd.DataFrame:
    """Compute the 20 new Active-only `credit_bureau_a_2` (< M0) features in 8 memory-safe hash passes."""
    act_m = month_int_lt_m0_sql("pmts_year_1139T", "pmts_month_158T", t0_col="t0_date", alias="c", t0_alias="s")
    parts: list[pd.DataFrame] = []
    try:
        for k in range(n_partitions):
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE _e27_a2_part AS "
                f"SELECT case_id, t0_date, (EXTRACT(YEAR FROM t0_date)::BIGINT * 12 + EXTRACT(MONTH FROM t0_date)::BIGINT) AS m0 "
                f"FROM {anchor_view} WHERE MOD(case_id, ?) = ?",
                [n_partitions, k],
            )
            sql = f"""
                WITH rows_ok AS (
                    SELECT
                        c.case_id,
                        s.m0 - (TRY_CAST(c.pmts_year_1139T AS BIGINT) * 12 + TRY_CAST(c.pmts_month_158T AS BIGINT)) AS m_ago,
                        c.pmts_dpd_1073P AS dpd,
                        c.pmts_overdue_1140A AS ovd,
                        c.collater_valueofguarantee_1124L AS coll_val
                    FROM {cba2_view} c
                    INNER JOIN _e27_a2_part s ON c.case_id = s.case_id
                    WHERE {act_m}
                ),
                monthly AS (
                    SELECT
                        case_id,
                        m_ago,
                        MAX(dpd) AS m_dpd_max,
                        AVG(dpd) AS m_dpd_mean,
                        MAX(ovd) AS m_ovd_max
                    FROM rows_ok
                    WHERE dpd IS NOT NULL OR ovd IS NOT NULL
                    GROUP BY case_id, m_ago
                ),
                m_ordered AS (
                    SELECT
                        case_id,
                        m_ago,
                        m_dpd_max,
                        ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY m_ago ASC) AS seq_rn,
                        SUM(CASE WHEN COALESCE(m_dpd_max, 0.0) > 0.0 THEN 1 ELSE 0 END)
                            OVER (PARTITION BY case_id ORDER BY m_ago ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_bad_from_recent
                    FROM monthly
                    WHERE m_dpd_max IS NOT NULL
                ),
                streak_agg AS (
                    SELECT
                        case_id,
                        COUNT(*) FILTER (WHERE cum_bad_from_recent = 0)::DOUBLE AS clean_streak_recent,
                        AVG(CASE WHEN m_dpd_max > 0.0 THEN 1.0 ELSE 0.0 END) AS dpd_gt0_month_share,
                        AVG(CASE WHEN m_dpd_max >= 30.0 THEN 1.0 ELSE 0.0 END) AS dpd_ge30_share,
                        MAX(CASE WHEN m_ago <= 3 AND m_dpd_max > 0.0 THEN 1 ELSE 0 END) AS has_bad_3m,
                        COUNT(*) FILTER (WHERE m_ago > 3 AND m_dpd_max = 0.0) AS clean_before_3m_cnt
                    FROM m_ordered
                    GROUP BY case_id
                ),
                win_agg AS (
                    SELECT
                        case_id,
                        MAX(dpd) FILTER (WHERE m_ago BETWEEN 1 AND 3) AS dpd_3m_max,
                        AVG(dpd) FILTER (WHERE m_ago BETWEEN 1 AND 3) AS dpd_3m_mean,
                        AVG(CASE WHEN dpd > 0.0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE m_ago BETWEEN 1 AND 3 AND dpd IS NOT NULL) AS dpd_gt0_3m_share,
                        MAX(ovd) FILTER (WHERE m_ago BETWEEN 1 AND 3) AS ovd_3m_max,
                        MAX(dpd) FILTER (WHERE m_ago BETWEEN 1 AND 6) AS dpd_6m_max,
                        AVG(dpd) FILTER (WHERE m_ago BETWEEN 1 AND 6) AS dpd_6m_mean,
                        AVG(CASE WHEN dpd > 0.0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE m_ago BETWEEN 1 AND 6 AND dpd IS NOT NULL) AS dpd_gt0_6m_share,
                        MAX(ovd) FILTER (WHERE m_ago BETWEEN 1 AND 6) AS ovd_6m_max,
                        MAX(dpd) FILTER (WHERE m_ago BETWEEN 1 AND 12) AS dpd_12m_max,
                        AVG(dpd) FILTER (WHERE m_ago BETWEEN 1 AND 12) AS dpd_12m_mean,
                        AVG(CASE WHEN dpd > 0.0 THEN 1.0 ELSE 0.0 END) FILTER (WHERE m_ago BETWEEN 1 AND 12 AND dpd IS NOT NULL) AS dpd_gt0_12m_share,
                        MAX(ovd) FILTER (WHERE m_ago BETWEEN 1 AND 12) AS ovd_12m_max,
                        AVG(dpd) FILTER (WHERE m_ago BETWEEN 4 AND 6) AS dpd_prev3m_mean,
                        AVG(dpd) FILTER (WHERE m_ago BETWEEN 7 AND 12) AS dpd_prev6m_mean,
                        MAX(coll_val) AS coll_val_max,
                        SUM(coll_val) AS coll_val_sum
                    FROM rows_ok
                    GROUP BY case_id
                )
                SELECT
                    s.case_id,
                    CAST(w.dpd_3m_max AS FLOAT) AS cba2_act_dpd_3m_max,
                    CAST(w.dpd_3m_mean AS FLOAT) AS cba2_act_dpd_3m_mean,
                    CAST(w.dpd_gt0_3m_share AS FLOAT) AS cba2_act_dpd_gt0_3m_share,
                    CAST(w.ovd_3m_max AS FLOAT) AS cba2_act_ovd_3m_max,
                    CAST(w.dpd_6m_max AS FLOAT) AS cba2_act_dpd_6m_max,
                    CAST(w.dpd_6m_mean AS FLOAT) AS cba2_act_dpd_6m_mean,
                    CAST(w.dpd_gt0_6m_share AS FLOAT) AS cba2_act_dpd_gt0_6m_share,
                    CAST(w.ovd_6m_max AS FLOAT) AS cba2_act_ovd_6m_max,
                    CAST(w.dpd_12m_max AS FLOAT) AS cba2_act_dpd_12m_max,
                    CAST(w.dpd_12m_mean AS FLOAT) AS cba2_act_dpd_12m_mean,
                    CAST(w.dpd_gt0_12m_share AS FLOAT) AS cba2_act_dpd_gt0_12m_share,
                    CAST(w.ovd_12m_max AS FLOAT) AS cba2_act_ovd_12m_max,
                    CAST(st.clean_streak_recent AS FLOAT) AS cba2_act_clean_streak_recent_months,
                    CAST(st.dpd_gt0_month_share AS FLOAT) AS cba2_act_dpd_gt0_month_share,
                    CAST(st.dpd_ge30_share AS FLOAT) AS cba2_act_dpd_ge30_share,
                    CAST(w.dpd_3m_mean - w.dpd_prev3m_mean AS FLOAT) AS cba2_act_dpd_trend_3m_vs_prev3m,
                    CAST(w.dpd_6m_mean - w.dpd_prev6m_mean AS FLOAT) AS cba2_act_dpd_trend_6m_vs_prev6m,
                    CAST(CASE WHEN st.case_id IS NULL THEN NULL
                              WHEN st.has_bad_3m = 1 AND st.clean_before_3m_cnt >= 3 THEN 1.0
                              ELSE 0.0 END AS FLOAT) AS cba2_act_relapse_flag,
                    CAST(w.coll_val_max AS FLOAT) AS cba2_act_collater_val_max,
                    CAST(w.coll_val_sum AS FLOAT) AS cba2_act_collater_val_sum
                FROM _e27_a2_part s
                LEFT JOIN win_agg w ON s.case_id = w.case_id
                LEFT JOIN streak_agg st ON s.case_id = st.case_id
            """
            parts.append(con.execute(sql).df())
            gc.collect()
    finally:
        con.execute("DROP TABLE IF EXISTS _e27_a2_part")

    full = pd.concat(parts, ignore_index=True).sort_values("case_id", kind="stable").reset_index(drop=True)
    return full


def materialize_exp027_union_for_split(
    con: duckdb.DuckDBPyConnection,
    *,
    split_name: str,
    split_map_path: Path,
    p2_depth2_parquet: Path,
    e08_static_parquet: Path,
    repo_root: Path | None = None,
    data_lock_path: Path | str = "DATA_LOCK.json",
    expected_split_map_sha256: str | None = PINNED_SPLIT_MAP_SHA256,
    expected_cohort_counts: Mapping[str, int] | None = PINNED_AUTHORIZED_COHORT_COUNTS,
    shard_overrides: Mapping[str, Sequence[Path | str]] | None = None,
    n_cba2_partitions: int = 8,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build exact 293-column union DataFrame for one authorized split (`TRAIN_FIT`/`TRAIN_STOP`/`VALIDATION`).

    Returns `(union_df, pit_audit_report)`. ODT columns are computed strictly via `on_demand.compute_whatif_odts_batch`.
    """
    src_kwargs = dict(
        split_map_path=split_map_path,
        allowed_splits=(split_name,),
        repo_root=repo_root,
        data_lock_path=data_lock_path,
        expected_split_map_sha256=expected_split_map_sha256,
        expected_cohort_counts=expected_cohort_counts,
        shard_overrides=shard_overrides,
    )
    v_base = _open_src(con, "base", view_name="_e27_src_base", **src_kwargs)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE _e27_anchor AS "
        f"SELECT CAST(case_id AS BIGINT) AS case_id, TRY_CAST(CAST(date_decision AS VARCHAR) AS DATE) AS t0_date, "
        f"CAST(WEEK_NUM AS BIGINT) AS WEEK_NUM FROM {v_base} ORDER BY case_id ASC"
    )
    n_anchor = int(con.execute("SELECT COUNT(*) FROM _e27_anchor").fetchone()[0])

    # Accumulate compact float32/string columns into a single dict (avoids 3x DataFrame copies on 829K x 293)
    cols_buf: dict[str, Any] = {}
    base_ids: np.ndarray | None = None

    def _absorb(df_part: pd.DataFrame, label: str) -> None:
        nonlocal base_ids
        ids = df_part["case_id"].to_numpy(dtype=np.int64, copy=True)
        if base_ids is None:
            if len(ids) != n_anchor or np.any(np.diff(ids) <= 0):
                raise RuntimeError(f"{split_name}: {label} case_id conservation/ordering failed ({len(ids)} vs {n_anchor})")
            base_ids = ids
            cols_buf["case_id"] = ids
        elif not np.array_equal(base_ids, ids):
            raise RuntimeError(f"{split_name}: {label} case_id alignment mismatch")
        for c in df_part.columns:
            if c == "case_id":
                continue
            spec = CONTRACTS_V2_BY_NAME.get(c.removesuffix(T0_SUFFIX))
            if spec is not None and spec.dtype == "category":
                cols_buf[c] = df_part[c].to_numpy(dtype=object, copy=True)
            else:
                cols_buf[c] = pd.to_numeric(df_part[c], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan, copy=True)

    # 1. static_0
    v_s0 = _open_src(con, "static_0", view_name="_e27_src_s0", **src_kwargs)
    _df = con.execute(_build_static0_sql("_e27_anchor", v_s0) + " ORDER BY s.case_id ASC").df()
    _absorb(_df, "static_0")
    del _df
    gc.collect()

    # 2. person_1 (also persists lightweight temp table for applicant_age needed by applprev_1 working-age ratio)
    v_p1 = _open_src(con, "person_1", view_name="_e27_src_p1", **src_kwargs)
    _df = con.execute(_build_person1_sql("_e27_anchor", v_p1) + " ORDER BY s.case_id ASC").df()
    _age_df = _df[["case_id", "applicant_age"]].copy()
    _absorb(_df, "person_1")
    del _df
    gc.collect()
    con.register("_e27_age_df", _age_df)

    # 3. applprev_1 (offset=+14d full 45 cols + offset=0d 28 B0/A delta cols)
    v_ap = _open_src(con, "applprev_1", view_name="_e27_src_ap", **src_kwargs)
    _df = con.execute(
        _build_applprev1_sql("_e27_anchor", v_ap, "_e27_age_df", offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS, suffix="", b0_only=False)
        + " ORDER BY s.case_id ASC"
    ).df()
    _absorb(_df, "applprev_1_t0d")
    del _df
    gc.collect()
    _df = con.execute(
        _build_applprev1_sql("_e27_anchor", v_ap, "_e27_age_df", offset_days=0, suffix=T0_SUFFIX, b0_only=True)
        + " ORDER BY s.case_id ASC"
    ).df()
    _absorb(_df, "applprev_1_t0")
    del _df
    con.unregister("_e27_age_df")
    del _age_df
    gc.collect()

    # 4. static_cb_0
    v_scb = _open_src(con, "static_cb_0", view_name="_e27_src_scb", **src_kwargs)
    _df = con.execute(_build_static_cb0_sql("_e27_anchor", v_scb) + " ORDER BY s.case_id ASC").df()
    _absorb(_df, "static_cb_0")
    del _df
    gc.collect()

    # 5. credit_bureau_a_1 (offset=+14d Active 38 + Closed 9; offset=0d B0 10 cols)
    v_cba1 = _open_src(con, "credit_bureau_a_1", view_name="_e27_src_cba1", **src_kwargs)
    _df = con.execute(
        _build_cba1_sql("_e27_anchor", v_cba1, offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS, suffix="", b0_only=False)
        + " ORDER BY s.case_id ASC"
    ).df()
    _absorb(_df, "cba1_t0d")
    del _df
    gc.collect()
    _df = con.execute(
        _build_cba1_sql("_e27_anchor", v_cba1, offset_days=0, suffix=T0_SUFFIX, b0_only=True)
        + " ORDER BY s.case_id ASC"
    ).df()
    _absorb(_df, "cba1_t0")
    del _df
    gc.collect()

    # 6. credit_bureau_b_1 (offset=+14d 23 cols)
    v_cbb1 = _open_src(con, "credit_bureau_b_1", view_name="_e27_src_cbb1", **src_kwargs)
    _df = con.execute(
        _build_cbb1_sql("_e27_anchor", v_cbb1, offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS) + " ORDER BY s.case_id ASC"
    ).df()
    _absorb(_df, "cbb1")
    del _df
    gc.collect()

    # 7. Reuse immutable FREL p2_depth2 (9 cba2 Act + 8 cbb2 + 9 cba2 Cls) & EREL e08_static (3 RES)
    p2_reused_cols = (
        "cba2_pmts_dpd_1073P_parent_max_max", "cba2_pmts_dpd_1073P_parent_mean_mean", "cba2_pmts_dpd_1073P_parent_mean_std",
        "cba2_pmts_overdue_1140A_parent_max_max", "cba2_pmts_overdue_1140A_parent_mean_mean", "cba2_pmts_overdue_1140A_parent_mean_std",
        "cba2_collater_typofvalofguarant_298M_parent_distinct_mean", "cba2_collaterals_typeofguarante_669M_parent_distinct_mean",
        "cba2_subjectroles_name_838M_parent_distinct_mean",
        "cbb2_observed_parent_count", "cbb2_mean_child_rows_per_parent",
        "cbb2_pmts_dpdvalue_108P_parent_max_max", "cbb2_pmts_dpdvalue_108P_parent_mean_mean", "cbb2_pmts_dpdvalue_108P_parent_mean_std",
        "cbb2_pmts_pmtsoverdue_635A_parent_max_max", "cbb2_pmts_pmtsoverdue_635A_parent_mean_mean", "cbb2_pmts_pmtsoverdue_635A_parent_mean_std",
        "cba2_pmts_dpd_303P_parent_max_max", "cba2_pmts_dpd_303P_parent_mean_mean", "cba2_pmts_dpd_303P_parent_mean_std",
        "cba2_pmts_overdue_1152A_parent_max_max", "cba2_pmts_overdue_1152A_parent_mean_mean", "cba2_pmts_overdue_1152A_parent_mean_std",
        "cba2_collater_typofvalofguarant_407M_parent_distinct_mean", "cba2_collaterals_typeofguarante_359M_parent_distinct_mean",
        "cba2_subjectroles_name_541M_parent_distinct_mean",
    )
    p2_sel = ", ".join(f"CAST(p.{c} AS FLOAT) AS {c}" for c in p2_reused_cols)
    _df = con.execute(
        f"SELECT s.case_id, {p2_sel} FROM _e27_anchor s "
        f"LEFT JOIN read_parquet({sql_quote(p2_depth2_parquet)}) p ON s.case_id = p.case_id ORDER BY s.case_id ASC"
    ).df()
    _absorb(_df, "p2_depth2")
    del _df
    _df = con.execute(
        f"SELECT s.case_id, CAST(e.e08_static_cls_dpd_6m_max AS FLOAT) AS e08_static_cls_dpd_6m_max, "
        f"CAST(e.e08_static_debt_weighted_dpd AS FLOAT) AS e08_static_debt_weighted_dpd, "
        f"CAST(e.e08_static_recent6m_dpd_contract_ratio AS FLOAT) AS e08_static_recent6m_dpd_contract_ratio "
        f"FROM _e27_anchor s LEFT JOIN read_parquet({sql_quote(e08_static_parquet)}) e ON s.case_id = e.case_id ORDER BY s.case_id ASC"
    ).df()
    _absorb(_df, "e08_static")
    del _df
    gc.collect()

    # 8. 8-pass Active-only cba2 (< M0) 20 new features
    v_cba2 = _open_src(con, "credit_bureau_a_2", view_name="_e27_src_cba2", **src_kwargs)
    _df = build_cba2_active_new20_partitioned(
        con, anchor_view="_e27_anchor", cba2_view=v_cba2, n_partitions=n_cba2_partitions
    )
    _absorb(_df, "cba2_new20")
    del _df
    gc.collect()

    # Coalesce RES-G1 num_dependents = COALESCE(static_0.lastdependentsnum_448L, person_1.childnum_185L)
    s0_dep = cols_buf.pop("_s0_lastdependentsnum_448L")
    p1_dep = cols_buf.pop("_p1_childnum0")
    cols_buf["num_dependents"] = np.where(np.isfinite(s0_dep), s0_dep, p1_dep).astype(np.float32)

    # Derived pure-Active dpd_act_6m_to_lifetime_ratio
    dpd6 = cols_buf["cba2_act_dpd_6m_max"].astype(np.float64)
    dpd_lt = cols_buf["cba2_pmts_dpd_1073P_parent_max_max"].astype(np.float64)
    valid_rat = np.isfinite(dpd6) & np.isfinite(dpd_lt)
    cols_buf["dpd_act_6m_to_lifetime_ratio"] = np.where(valid_rat, (dpd6 + 1.0) / (dpd_lt + 1.0), np.nan).astype(np.float32)

    # 9. Compute ALL 6 ODT columns EXCLUSIVELY via shared `on_demand.py` (0 Training-Serving Skew!)
    odt_inputs = pd.DataFrame(
        {
            "requested_credit_amount": cols_buf["requested_credit_amount"],
            "requested_annuity": cols_buf["requested_annuity"],
            "main_monthly_income": cols_buf["main_monthly_income"],
            "static_pmtnum_254L": cols_buf["static_pmtnum_254L"],
            "ap_outdebt_sum_t0d": cols_buf["ap_outdebt_sum_t0d"],
            "cba_act_instl_sum_t0d": cols_buf["cba_act_instl_sum_t0d"],
        },
        copy=False,
    )
    odt_df = compute_whatif_odts_batch(odt_inputs, feature_subset=ODT_EXTENDED_6, income_min_valid=INCOME_RATIO_MIN_VALID)
    for col in ODT_EXTENDED_6:
        cols_buf[col] = odt_df[col].to_numpy(dtype=np.float32, copy=True)
    del odt_inputs, odt_df

    # Enforce exact canonical column order & single-allocation DataFrame construction
    union_cols = get_union_exp027_parquet_columns()
    missing_cols = [c for c in union_cols if c not in cols_buf]
    if missing_cols:
        raise RuntimeError(f"{split_name}: missing expected union columns: {missing_cols[:10]}")
    merged = pd.DataFrame({c: cols_buf.pop(c) for c in union_cols}, copy=False)
    cols_buf.clear()

    # Audit PIT V2 invariants (AC-03 & AC-04)
    audit = audit_pit_v2_materialized_frame(merged, split_name=split_name)
    con.execute("DROP TABLE IF EXISTS _e27_anchor")
    gc.collect()
    return merged, audit


def audit_pit_v2_materialized_frame(df: pd.DataFrame, *, split_name: str, odt_sample_n: int = 200) -> dict[str, Any]:
    """Verify AC-03 & AC-04 invariants directly on a materialized union DataFrame."""
    # 1. Zero negative day-distances on all synchronized recency/tenure columns
    nonneg_cols = (
        "ap_recency_days_t0d", f"ap_recency_days_t0d{T0_SUFFIX}",
        "ap_rel_tenure_days_t0d", f"ap_rel_tenure_days_t0d{T0_SUFFIX}",
        "rep_ap_empl_tenure_days_t0d", f"rep_ap_empl_tenure_days_t0d{T0_SUFFIX}",
        "p1_empl_tenure_t0d", f"p1_empl_tenure_t0d{T0_SUFFIX}",
        "cba_act_oldest_days_t0d", "cba_act_newest_days_t0d",
        "applicant_age",
    )
    neg_counts: dict[str, int] = {}
    for col in nonneg_cols:
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            cnt = int(np.sum(np.isfinite(arr) & (arr < 0.0)))
            if cnt > 0:
                neg_counts[col] = cnt

    # 2. Zero non-finite (+Inf/-Inf) across all numeric columns
    inf_counts: dict[str, int] = {}
    for col in df.columns:
        if col == "case_id":
            continue
        spec = CONTRACTS_V2_BY_NAME.get(col.removesuffix(T0_SUFFIX))
        if spec is not None and spec.dtype == "category":
            continue
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        n_inf = int(np.sum(np.isinf(arr)))
        if n_inf > 0:
            inf_counts[col] = n_inf

    # 3. AC-04: Verify exact 0.0 parity between batch ODT and single-row scalar ODT on deterministic sample
    sample_n = min(odt_sample_n, len(df))
    step = max(1, len(df) // max(1, sample_n))
    sub = df.iloc[::step].head(sample_n)
    max_odt_diff = 0.0
    odt_null_mismatches = 0
    for idx in range(len(sub)):
        row_dict = sub.iloc[idx].to_dict()
        single_out, _ = compute_whatif_odts_single(row_dict, model_feature_order=ODT_EXTENDED_6, income_min_valid=INCOME_RATIO_MIN_VALID)
        for col in ODT_EXTENDED_6:
            b_v = float(sub.iloc[idx][col])
            s_v = float(single_out[col])
            if np.isnan(b_v) != np.isnan(s_v):
                odt_null_mismatches += 1
            elif not np.isnan(b_v):
                max_odt_diff = max(max_odt_diff, abs(b_v - s_v))

    passed = (not neg_counts) and (not inf_counts) and (max_odt_diff == 0.0) and (odt_null_mismatches == 0)
    report = {
        "split": split_name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "negative_distance_violations": neg_counts,
        "nonfinite_inf_violations": inf_counts,
        "odt_parity_sample_n": int(len(sub)),
        "odt_batch_vs_single_max_diff": float(max_odt_diff),
        "odt_batch_vs_single_null_mismatches": int(odt_null_mismatches),
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"PIT V2 materialized frame audit FAILED on {split_name}: {report}")
    return report


def _psi_numeric(base: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float | None:
    b_fin = base[np.isfinite(base)]
    c_fin = cur[np.isfinite(cur)]
    if len(b_fin) < 20 or len(c_fin) < 20:
        return None
    edges = np.unique(np.quantile(b_fin, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    b_hist = np.histogram(b_fin, bins=edges)[0].astype(np.float64)
    c_hist = np.histogram(c_fin, bins=edges)[0].astype(np.float64)
    # Append explicit MNAR missing bin
    b_counts = np.append(b_hist, float(np.sum(~np.isfinite(base))))
    c_counts = np.append(c_hist, float(np.sum(~np.isfinite(cur))))
    p = np.maximum(b_counts / max(1.0, b_counts.sum()), 1e-4)
    p = p / p.sum()
    q = np.maximum(c_counts / max(1.0, c_counts.sum()), 1e-4)
    q = q / q.sum()
    return round(float(np.sum((q - p) * np.log(q / p))), 6)


def compute_feature_group_stats_train_fit(
    train_fit_df: pd.DataFrame,
    date_decision_series: pd.Series,
    *,
    feature_names: Sequence[str] = E27_D_RES_COLUMNS,
) -> dict[str, Any]:
    """Compute baseline Feature Group Statistics strictly on `TRAIN_FIT` (Feature Store.pdf Ch. 13/14).

    Persisted as `feature_group_stats.json` with SHA-256 bound to `ModelBundle.preprocessing`.
    """
    if len(train_fit_df) != len(date_decision_series):
        raise ValueError("train_fit_df and date_decision_series length mismatch")
    dt = pd.to_datetime(date_decision_series)
    ym = dt.dt.strftime("%Y%m").to_numpy()
    months = sorted(pd.unique(ym).tolist())
    # First half vs second half of TRAIN_FIT months for internal stability baseline
    mid_idx = max(1, len(months) // 2)
    h1_mask = np.isin(ym, months[:mid_idx])
    h2_mask = np.isin(ym, months[mid_idx:])

    stats_by_col: dict[str, dict[str, Any]] = {}
    n_total = len(train_fit_df)

    for col in feature_names:
        spec = CONTRACTS_V2_BY_NAME[col]
        s = train_fit_df[col]
        na_mask = s.isna().to_numpy()
        null_cnt = int(na_mask.sum())
        monthly_cov = {
            m: round(float((~na_mask[ym == m]).mean()), 6) for m in months if int(np.sum(ym == m)) > 0
        }

        if spec.dtype == "category":
            obs = s[~na_mask].astype(str)
            vc = obs.value_counts()
            top5 = {str(k): int(v) for k, v in vc.head(5).items()}
            stats_by_col[col] = {
                "group": spec.group,
                "pillar": spec.pillar,
                "dtype": "category",
                "transform_class": spec.transform_class.value,
                "pit_tier": spec.pit_tier.value,
                "drift_status": spec.drift_status.value,
                "count": int(n_total),
                "null_count": null_cnt,
                "null_rate": round(null_cnt / max(1, n_total), 6),
                "nunique": int(vc.shape[0]),
                "top_5_categories": top5,
                "monthly_coverage": monthly_cov,
            }
        else:
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            obs = arr[np.isfinite(arr)]
            if len(obs) > 0:
                q01, q50, q99 = np.quantile(obs, [0.01, 0.50, 0.99])
                num_stats: dict[str, Any] = {
                    "min": round(float(np.min(obs)), 6),
                    "p01": round(float(q01), 6),
                    "median": round(float(q50), 6),
                    "p99": round(float(q99), 6),
                    "max": round(float(np.max(obs)), 6),
                    "mean": round(float(np.mean(obs)), 6),
                    "std": round(float(np.std(obs)), 6),
                    "nunique": int(pd.Series(obs).nunique()),
                }
            else:
                num_stats = {"min": None, "p01": None, "median": None, "p99": None, "max": None, "mean": None, "std": None, "nunique": 0}
            psi_h1_h2 = _psi_numeric(arr[h1_mask], arr[h2_mask]) if (h1_mask.any() and h2_mask.any()) else None
            stats_by_col[col] = {
                "group": spec.group,
                "pillar": spec.pillar,
                "dtype": "float32",
                "transform_class": spec.transform_class.value,
                "pit_tier": spec.pit_tier.value,
                "drift_status": spec.drift_status.value,
                "count": int(n_total),
                "null_count": null_cnt,
                "null_rate": round(null_cnt / max(1, n_total), 6),
                **num_stats,
                "psi_h1_h2": psi_h1_h2,
                "monthly_coverage": monthly_cov,
            }

    return {
        "schema_version": "E27-feature-group-stats-v1",
        "split": "TRAIN_FIT",
        "test_rows": 0,
        "rows": int(n_total),
        "n_features": int(len(feature_names)),
        "months": months,
        "features": stats_by_col,
    }
