"""Gold Feature Wave 3 Implementation (SPEC-GOLD-FEATURE-WAVE3 Revision 1).

Implements:
- d04_bureau_b: Credit Bureau B Depth-1 (20 features: cbb_* + has_credit_bureau_b)
- d05_bureau_a: Credit Bureau A Depth-1 (19 features: cba_* + has_credit_bureau_a)
- d06_person: Person Depth-1 (9 features: person_*)
- d07_static_app: Advanced Static Application Attributes (18 features: static_*)
- Composite publication preserving d01_applprev, d03_profile, and d02_bureau_summary from Waves 1 & 2

Enforces:
- AC-W3-01: Upstream Silver FULL_COMMITTED verification, SAFE-01 guard, split allowlist.
- AC-W3-02: Target isolation perimeter (zero target/target_amount columns in feature tables).
- AC-W3-03: 1:1 bi-directional case_id conservation with scaffolds via LEFT OUTER JOIN.
- AC-W3-04: MNAR 4-state contracts and safe count coalescing.
- AC-W3-05: Atomic sibling staging publication, composite manifest, and _SUCCESS_GOLD_FOUNDATION marker.
- AC-W3-06: Protected assets immutability.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence
import uuid

import duckdb
import pyarrow.parquet as pq

from credit_risk.gold.contracts import (
    CHRONOLOGY_DISCLAIMER_CONSTANT,
    GOLD_SUBSPLITS,
    TEMPORAL_PIT_STATUS_CONSTANT,
    ForbiddenGoldLabelColumnError,
    GoldManifestIntegrityError,
    assert_no_forbidden_label_columns_in_parquet,
    assert_safe_01_path,
    validate_allowed_gold_splits,
)
from credit_risk.gold.lifecycle import (
    _parquet_row_count,
    read_gold_feature_table,
)
from credit_risk.gold.scaffold import (
    materialize_gold_scaffolds_and_labels,
    read_silver_for_gold,
    resolve_silver_split_map_path,
    verify_feature_table_against_scaffold,
    verify_scaffolds_and_labels_against_split_map,
    verify_upstream_silver_release,
)
from credit_risk.gold.storage import (
    GoldDirectoryLayout,
    GoldStorageResolver,
    compute_file_sha256,
    gold_connect,
)
from credit_risk.silver.storage import SilverStorageResolver

WAVE3_FEATURE_GROUPS = (
    "d01_applprev",
    "d03_profile",
    "d02_bureau_summary",
    "d04_bureau_b",
    "d05_bureau_a",
    "d06_person",
    "d07_static_app",
)


def build_d04_bureau_b_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
    *, strict_history: bool = False,
) -> dict[str, int]:
    """Build d04_bureau_b table by aggregating credit_bureau_b_1 onto scaffold; returns PIT filter counts."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)
    scaf_p = Path(scaffold_parquet_path)
    out_p = Path(output_parquet_path)
    if not scaf_p.exists():
        raise FileNotFoundError(f"Scaffold file not found: '{scaf_p}'")

    token = uuid.uuid4().hex[:8]
    cb_b_rel = read_silver_for_gold(
        table_name="credit_bureau_b_1",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    view_cbb_raw = f"_v_cbb_raw_{token}"
    cb_b_rel.create_view(view_cbb_raw, replace=True)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    query = f"""
        COPY (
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
                FROM {view_cbb_raw} c
                INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
                -- G1.3 PIT-E: a contract signed on/after T0 is not history (NULL date kept: PIT-A summary rows)
                WHERE {"FALSE" if strict_history else "c.contractdate_551D IS NULL"}
                   OR TRY_CAST(CAST(c.contractdate_551D AS VARCHAR) AS DATE) < TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)
                GROUP BY c.case_id
            )
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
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
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN cbb_agg b ON s.case_id = b.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    kept, total = con.execute(
        f"""
        SELECT COUNT(*) FILTER (WHERE {"FALSE" if strict_history else "c.contractdate_551D IS NULL"}
                   OR TRY_CAST(CAST(c.contractdate_551D AS VARCHAR) AS DATE) < TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)), COUNT(*)
        FROM {view_cbb_raw} c INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
        """
    ).fetchone()
    con.execute(query)

    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)
    return _d04_filter_counts(con, view_cbb_raw, scaf_sql, strict_history, total, kept)


def build_d05_bureau_a_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
    *, strict_history: bool = False,
) -> dict[str, int]:
    """Build d05_bureau_a table by aggregating credit_bureau_a_1 onto scaffold; returns PIT filter counts."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)
    scaf_p = Path(scaffold_parquet_path)
    out_p = Path(output_parquet_path)
    if not scaf_p.exists():
        raise FileNotFoundError(f"Scaffold file not found: '{scaf_p}'")

    token = uuid.uuid4().hex[:8]
    cb_a_rel = read_silver_for_gold(
        table_name="credit_bureau_a_1",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    view_cba_raw = f"_v_cba_raw_{token}"
    cb_a_rel.create_view(view_cba_raw, replace=True)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    # Slot existence is separate from the availability of a closed balance.
    # Record counts depend on observed starts, including a pre-T0 start whose
    # closure is still unknown. Financial values stay in their source slot.
    act_ok_sql, closed_ok_sql, row_ok_sql = _d05_predicates(strict_history)





    query = f"""
        COPY (
            WITH cba_flags AS (
                -- G1.3: each row carries an ACTIVE slot (start_739D, *_935A/_996A/...) and a CLOSED slot
                -- Assess dates per slot so the other slot does not suppress valid history.
                SELECT
                    c.*,
                    {act_ok_sql} AS act_ok,
                    {closed_ok_sql} AS closed_ok,
                    {row_ok_sql} AS row_ok
                FROM {view_cba_raw} c
                INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
            ),
            cba_agg AS (
                SELECT
                    case_id,
                    COUNT(*) FILTER (WHERE row_ok) AS cba_record_count,
                    COUNT(credlmt_935A) FILTER (WHERE act_ok) AS cba_active_limit_observed_count,
                    COUNT(credlmt_230A) FILTER (WHERE closed_ok) AS cba_closed_limit_observed_count,
                    MAX(credlmt_935A) FILTER (WHERE act_ok) AS cba_active_credit_limit_max,
                    MAX(credlmt_230A) FILTER (WHERE closed_ok) AS cba_closed_credit_limit_max,
                    MAX(totalamount_996A) FILTER (WHERE act_ok) AS cba_active_total_amount_max,
                    MAX(totalamount_6A) FILTER (WHERE closed_ok) AS cba_closed_total_amount_max,
                    MAX(totaloutstanddebtvalue_39A) FILTER (WHERE act_ok) AS cba_active_outstanding_max,
                    MAX(totaloutstanddebtvalue_668A) FILTER (WHERE closed_ok) AS cba_closed_outstanding_max,
                    MAX(totaldebtoverduevalue_178A) FILTER (WHERE act_ok) AS cba_active_overdue_max,
                    MAX(totaldebtoverduevalue_718A) FILTER (WHERE closed_ok) AS cba_closed_overdue_max,
                    AVG(monthlyinstlamount_332A) FILTER (WHERE act_ok) AS cba_active_monthly_instalment_mean,
                    MAX(monthlyinstlamount_332A) FILTER (WHERE act_ok) AS cba_active_monthly_instalment_max,
                    AVG(monthlyinstlamount_674A) FILTER (WHERE closed_ok) AS cba_closed_monthly_instalment_mean,
                    COUNT(DISTINCT contractst_545M) FILTER (WHERE act_ok) AS cba_contract_status_distinct_count,
                    COUNT(DISTINCT contractst_964M) FILTER (WHERE closed_ok) AS cba_closed_status_distinct_count,
                    COUNT(DISTINCT purposeofcred_426M) FILTER (WHERE act_ok) AS cba_active_credit_purpose_distinct_count,
                    COUNT(DISTINCT purposeofcred_874M) FILTER (WHERE closed_ok) AS cba_closed_credit_purpose_distinct_count
                FROM cba_flags
                GROUP BY case_id
            )
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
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
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN cba_agg a ON s.case_id = a.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    total, act_ok, closed_ok, row_ok = con.execute(
        f"""
        SELECT COUNT(*), COUNT(*) FILTER (WHERE {act_ok_sql}), COUNT(*) FILTER (WHERE {closed_ok_sql}),
               COUNT(*) FILTER (WHERE {row_ok_sql})
        FROM {view_cba_raw} c INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
        """
    ).fetchone()
    con.execute(query)

    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)
    return {
        "rows_total": int(total),
        "active_slots_excluded": int(total - act_ok),
        "closed_slots_excluded": int(total - closed_ok),
        "rows_dropped_from_record_count": int(total - row_ok),
    }


def build_d06_person_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
) -> None:
    """Build d06_person table by aggregating person_1 onto scaffold."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)

    scaf_p = Path(scaffold_parquet_path)
    out_p = Path(output_parquet_path)
    if not scaf_p.exists():
        raise FileNotFoundError(f"Scaffold file not found: '{scaf_p}'")

    token = uuid.uuid4().hex[:8]
    pers_rel = read_silver_for_gold(
        table_name="person_1",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    view_pers_raw = f"_v_pers_raw_{token}"
    pers_rel.create_view(view_pers_raw, replace=True)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    query = f"""
        COPY (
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
                FROM {view_pers_raw}
                GROUP BY case_id
            )
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
                COALESCE(p.person_record_count, 0) AS person_record_count,
                CAST(p.person_main_income_mean AS DOUBLE) AS person_main_income_mean,
                CAST(p.person_applicant_children_max AS DOUBLE) AS person_applicant_children_max,
                COALESCE(p.person_contact_role_nunique, 0) AS person_contact_role_nunique,
                COALESCE(p.person_relationship_415_nunique, 0) AS person_relationship_415_nunique,
                COALESCE(p.person_education_nunique, 0) AS person_education_nunique,
                COALESCE(p.person_reference_contact_observed_count, 0) AS person_reference_contact_observed_count,
                COALESCE(p.person_remitter_observed_count, 0) AS person_remitter_observed_count,
                CAST(p.person_main_income_missing_ratio AS DOUBLE) AS person_main_income_missing_ratio
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN pers_agg p ON s.case_id = p.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    con.execute(query)

    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)


def build_d07_static_app_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
) -> None:
    """Build d07_static_app table from static_0 onto scaffold."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)

    scaf_p = Path(scaffold_parquet_path)
    out_p = Path(output_parquet_path)
    if not scaf_p.exists():
        raise FileNotFoundError(f"Scaffold file not found: '{scaf_p}'")

    token = uuid.uuid4().hex[:8]
    s0_rel = read_silver_for_gold(
        table_name="static_0",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    view_s0 = f"_v_static_app_{token}"
    s0_rel.create_view(view_s0, replace=True)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    query = f"""
        COPY (
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
                st.cardtype_51L AS static_card_type,
                st.credtype_322L AS static_credit_type,
                st.twobodfilling_608L AS static_application_process_type,
                CAST(st.isbidproductrequest_292L AS DOUBLE) AS static_cross_sell_flag,
                CAST(st.equalitydataagreement_891L AS DOUBLE) AS static_demographic_change_flag,
                CAST(st.equalityempfrom_62L AS DOUBLE) AS static_employment_length_change_flag,
                CAST(st.applicationcnt_361L AS DOUBLE) AS static_same_email_application_count,
                CAST(st.applications30d_658L AS DOUBLE) AS static_client_applications_30d,
                CAST(st.applicationscnt_1086L AS DOUBLE) AS static_same_phone_application_count,
                CAST(st.applicationscnt_464L AS DOUBLE) AS static_same_employer_applications_30d,
                CAST(st.applicationscnt_629L AS DOUBLE) AS static_same_employer_applications_7d,
                CAST(st.applicationscnt_867L AS DOUBLE) AS static_same_mobile_application_count,
                CAST(st.homephncnt_628L AS DOUBLE) AS static_home_phone_count,
                CAST(st.mobilephncnt_593L AS DOUBLE) AS static_same_mobile_person_count,
                CAST(st.lastrejectcredamount_222A AS DOUBLE) AS static_previous_rejected_credit_amount,
                CAST(st.maxannuity_159A AS DOUBLE) AS static_previous_annuity_max,
                CAST(st.numrejects9m_859L AS DOUBLE) AS static_rejected_applications_9m,
                CAST(st.maxdebt4_972A AS DOUBLE) AS static_historical_principal_debt_max
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN {view_s0} st ON s.case_id = st.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    con.execute(query)

    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)


def publish_gold_wave3_release(
    gold_release_id: str,
    silver_release_id: str,
    base_wave2_release_id: str,
    gold_resolver: GoldStorageResolver,
    silver_resolver: SilverStorageResolver,
    allowed_internal_splits: Sequence[str] = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"),
    fail_after_rename_before_marker_hook: Callable[[GoldDirectoryLayout], None] | None = None,
) -> dict[str, Any]:
    """Execute and atomically publish composite Gold Wave 3 release (AC-W3-01..AC-W3-06)."""
    validate_allowed_gold_splits(allowed_internal_splits)

    # 1. AC-W3-01: Verify upstream Silver release is FULL_COMMITTED
    verify_upstream_silver_release(silver_release_id, silver_resolver)

    # 2. Verify base Wave 2 release exists
    w2_dir = gold_resolver.get_release_dir(base_wave2_release_id)
    w2_layout = gold_resolver.get_layout(w2_dir)
    if not w2_layout.success_marker_file.exists():
        raise FileNotFoundError(
            f"Base Gold Wave 2 release not committed: '{base_wave2_release_id}'"
        )

    # 3. Create sibling staging directory outside releases/
    base_manifest = json.loads(w2_layout.manifest_file.read_text(encoding="utf-8"))
    if base_manifest.get("source_silver_release_id") != silver_release_id:
        raise GoldManifestIntegrityError(
            f"Base Wave 2 release '{base_wave2_release_id}' was built from Silver "
            f"'{base_manifest.get('source_silver_release_id')}', not '{silver_release_id}'."
        )

    staging_layout = gold_resolver.create_sibling_staging_layout(gold_release_id)

    pit_counts: dict[str, dict[str, dict[str, int]]] = {"d04_bureau_b": {}, "d05_bureau_a": {}}
    con = gold_connect()
    try:
        # 4. Copy scaffolds, labels, diagnostics, and existing feature groups (d01, d03, d02) from Wave 2
        shutil.copytree(w2_layout.scaffolds_dir, staging_layout.scaffolds_dir, dirs_exist_ok=True)
        shutil.copytree(w2_layout.labels_dir, staging_layout.labels_dir, dirs_exist_ok=True)
        shutil.copytree(w2_layout.diagnostics_dir, staging_layout.diagnostics_dir, dirs_exist_ok=True)

        for fg in ("d01_applprev", "d03_profile", "d02_bureau_summary"):
            src_fg_dir = w2_layout.feature_tables_dir / fg
            dst_fg_dir = staging_layout.feature_tables_dir / fg
            shutil.copytree(src_fg_dir, dst_fg_dir, dirs_exist_ok=True)

        # 5. Build Wave 3 new feature groups: d04, d05, d06, d07 for all subsplits
        for subsplit in GOLD_SUBSPLITS:
            scaf_file = staging_layout.get_scaffold_file(subsplit)

            # d04_bureau_b
            out_d04 = staging_layout.get_feature_file("d04_bureau_b", subsplit)
            pit_counts["d04_bureau_b"][subsplit] = build_d04_bureau_b_table(
                scaffold_parquet_path=scaf_file,
                silver_release_id=silver_release_id,
                subsplit=subsplit,
                silver_resolver=silver_resolver,
                output_parquet_path=out_d04,
                con=con,
            )

            # d05_bureau_a
            out_d05 = staging_layout.get_feature_file("d05_bureau_a", subsplit)
            pit_counts["d05_bureau_a"][subsplit] = build_d05_bureau_a_table(
                scaffold_parquet_path=scaf_file,
                silver_release_id=silver_release_id,
                subsplit=subsplit,
                silver_resolver=silver_resolver,
                output_parquet_path=out_d05,
                con=con,
            )

            # d06_person
            out_d06 = staging_layout.get_feature_file("d06_person", subsplit)
            build_d06_person_table(
                scaffold_parquet_path=scaf_file,
                silver_release_id=silver_release_id,
                subsplit=subsplit,
                silver_resolver=silver_resolver,
                output_parquet_path=out_d06,
                con=con,
            )

            # d07_static_app
            out_d07 = staging_layout.get_feature_file("d07_static_app", subsplit)
            build_d07_static_app_table(
                scaffold_parquet_path=scaf_file,
                silver_release_id=silver_release_id,
                subsplit=subsplit,
                silver_resolver=silver_resolver,
                output_parquet_path=out_d07,
                con=con,
            )

        # G1.4: persist how many rows/slots the strict PIT (< T0) filters removed, before the release is committed
        (staging_layout.diagnostics_dir / "wave3_wave4_pit_filter_counts.json").write_text(
            json.dumps(pit_counts, indent=2), encoding="utf-8"
        )

        # Ensure no rogue uncommitted feature files exist in staging
        expected_feature_files = {
            staging_layout.get_feature_file(fg, sub).resolve()
            for fg in WAVE3_FEATURE_GROUPS
            for sub in GOLD_SUBSPLITS
        }
        for fp in staging_layout.feature_tables_dir.rglob("*"):
            if fp.is_file() and fp.resolve() not in expected_feature_files:
                raise GoldManifestIntegrityError(
                    f"AC-W3-03 Violation: Rogue feature file detected in staging: '{fp}'"
                )
    except Exception:
        con.close()
        gold_resolver.cleanup_directory_safe(staging_layout.root_dir)
        raise
    else:
        con.close()

    # 6. Atomically rename sibling staging directory to target release directory
    committed_layout = gold_resolver.atomic_rename_staging_to_release(
        staging_dir=staging_layout.root_dir,
        gold_release_id=gold_release_id,
    )

    # 7. Build manifest, verify all artifacts at destination, and create marker
    try:
        artifacts_meta: dict[str, dict[str, Any]] = {}

        def _register_artifact(file_path: Path, check_no_target: bool) -> None:
            if not file_path.exists() or file_path.stat().st_size == 0:
                raise GoldManifestIntegrityError(
                    f"Expected Gold artifact missing or empty: '{file_path}'"
                )
            if check_no_target:
                assert_no_forbidden_label_columns_in_parquet(file_path)
            rel_key = str(file_path.relative_to(committed_layout.root_dir)).replace(
                "\\", "/"
            )
            artifacts_meta[rel_key] = {
                "sha256": compute_file_sha256(file_path),
                "rows": _parquet_row_count(file_path),
                "size_bytes": file_path.stat().st_size,
            }

        _register_artifact(committed_layout.labels_file, check_no_target=False)
        for subsplit in GOLD_SUBSPLITS:
            _register_artifact(
                committed_layout.get_scaffold_file(subsplit), check_no_target=True
            )
        for fg in WAVE3_FEATURE_GROUPS:
            for subsplit in GOLD_SUBSPLITS:
                _register_artifact(
                    committed_layout.get_feature_file(fg, subsplit),
                    check_no_target=True,
                )
        _register_artifact(committed_layout.pit_audit_file, check_no_target=True)
        _register_artifact(committed_layout.mnar_summary_file, check_no_target=True)

        manifest_payload: dict[str, Any] = {
            "gold_release_id": gold_release_id,
            "source_silver_release_id": silver_release_id,
            "base_wave2_release_id": base_wave2_release_id,
            "status": "COMMITTED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "temporal_pit_status": TEMPORAL_PIT_STATUS_CONSTANT,
            "chronology_disclaimer": CHRONOLOGY_DISCLAIMER_CONSTANT,
            "feature_groups": list(WAVE3_FEATURE_GROUPS),
            "artifacts": artifacts_meta,
        }
        committed_layout.manifest_file.write_text(
            json.dumps(manifest_payload, indent=2), encoding="utf-8"
        )

        if fail_after_rename_before_marker_hook is not None:
            fail_after_rename_before_marker_hook(committed_layout)

        # Verify against split map at destination
        split_map_path = resolve_silver_split_map_path(
            silver_release_id, silver_resolver
        )
        verify_scaffolds_and_labels_against_split_map(
            layout=committed_layout,
            split_map_path=split_map_path,
        )

        # Re-verify destination files and scaffold parity
        for rel_key, meta in artifacts_meta.items():
            assert_safe_01_path(rel_key)
            fp = (committed_layout.root_dir / rel_key).resolve()
            if not fp.exists() or not fp.is_file():
                raise GoldManifestIntegrityError(
                    f"AC-W3-05 Violation: Missing artifact at destination before marker: '{rel_key}'"
                )
            actual_sha = compute_file_sha256(fp)
            if actual_sha != meta.get("sha256"):
                raise GoldManifestIntegrityError(
                    f"AC-W3-05 Violation: SHA256 mismatch at destination: expected {meta.get('sha256')}, got {actual_sha}"
                )
            if not rel_key.startswith("labels/"):
                assert_no_forbidden_label_columns_in_parquet(fp)

        # Pre-marker feature table verification against scaffold
        for fg in WAVE3_FEATURE_GROUPS:
            for subsplit in GOLD_SUBSPLITS:
                feat_fp = committed_layout.get_feature_file(fg, subsplit)
                scaf_fp = committed_layout.get_scaffold_file(subsplit)
                verify_feature_table_against_scaffold(feat_fp, scaf_fp)

        # Write _SUCCESS_GOLD_FOUNDATION marker
        committed_layout.success_marker_file.write_text(
            json.dumps(
                {
                    "gold_release_id": gold_release_id,
                    "source_silver_release_id": silver_release_id,
                    "status": "COMMITTED",
                    "feature_groups": list(WAVE3_FEATURE_GROUPS),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest_payload
    except Exception:
        if committed_layout.success_marker_file.exists():
            committed_layout.success_marker_file.unlink()
        raise


def read_wave3_features(
    gold_release_id: str,
    feature_group_name: str,
    subsplit: str,
    gold_resolver: GoldStorageResolver,
    con: duckdb.DuckDBPyConnection | None = None,
) -> duckdb.DuckDBPyRelation:
    """Read a verified Gold Wave 3 feature table with fail-closed marker check."""
    return read_gold_feature_table(
        gold_release_id=gold_release_id,
        feature_group_name=feature_group_name,
        subsplit=subsplit,
        resolver=gold_resolver,
        con=con,
    )

def _d04_filter_counts(con, view: str, scaffold: str, strict: bool, total: int, kept: int) -> dict[str, int]:
    counts = {"rows_total": int(total), "rows_excluded_contractdate_not_before_t0": int(total - kept)}
    if strict:
        missing, invalid = con.execute(f"""
            SELECT count(*) FILTER (WHERE c.contractdate_551D IS NULL),
                   count(*) FILTER (WHERE c.contractdate_551D IS NOT NULL
                      AND TRY_CAST(CAST(c.contractdate_551D AS VARCHAR) AS DATE) IS NULL)
            FROM {view} c INNER JOIN read_parquet('{scaffold}') sc ON c.case_id = sc.case_id
        """).fetchone()
        counts.update(contractdate_null=int(missing), contractdate_invalid=int(invalid))
    return counts


def _d05_predicates(strict: bool) -> tuple[str, str, str]:
    t0 = "TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)"
    active_start = "TRY_CAST(CAST(c.dateofcredstart_739D AS VARCHAR) AS DATE)"
    closed_start = "TRY_CAST(CAST(c.dateofcredstart_181D AS VARCHAR) AS DATE)"
    repayment = "TRY_CAST(CAST(c.dateofrealrepmt_138D AS VARCHAR) AS DATE)"
    if strict:
        # Use the existing Gold slot-to-date mapping, which remains unverified at source.
        # A valid date is required as presence evidence; category tokens cannot create it.
        active_values = f"({active_start} < {t0})"
        closed_present = f"({closed_start} < {t0})"
        closed_values = f"({closed_present} AND {repayment} < {t0})"
        return active_values, closed_values, f"({active_values} OR {closed_present})"
    active = f"(c.dateofcredstart_739D IS NULL OR {active_start} < {t0})"
    closed = (f"((c.dateofcredstart_181D IS NULL OR {closed_start} < {t0}) "
              f"AND (c.dateofrealrepmt_138D IS NULL OR {repayment} < {t0}))")
    return active, closed, f"({active} OR {closed})"
