"""Gold Feature Wave 2 Implementation (SPEC-GOLD-FEATURE-WAVE2 Revision 3).

Implements:
- D03 Profile: Demographics, employment, income, requested loan terms, DSR and CTI ratios
- D02 Bureau Summary: System-wide outstanding debt, active credit count, CIC queries and risk score
- Composite publication preserving D01 applprev from Wave 1

Enforces:
- AC-W2-01: Upstream Silver FULL_COMMITTED verification, SAFE-01 guard, split allowlist.
- AC-W2-02: Target isolation perimeter (zero target/target_amount columns in feature tables).
- AC-W2-03: 1:1 bi-directional case_id conservation with scaffolds via LEFT OUTER JOIN.
- AC-W2-04: Primary applicant filtering (num_group1 = 0) and bounded PIT disclaimer.
- AC-W2-05: 4-state MNAR contracts and safe ratio division with NULLIF.
- AC-W2-06: Atomic sibling staging publication, composite manifest, and _SUCCESS_GOLD_FOUNDATION marker.
- AC-W2-07: Protected assets immutability with explicit SAFE-01 whitelist.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Sequence
import uuid

import duckdb
import pyarrow.parquet as pq

from credit_risk.gold.aggregator import (
    MNARCoverageRecord,
    aggregate_child_to_gold_scaffold,
    write_mnar_coverage_summary,
)
from credit_risk.gold.contracts import (
    CHRONOLOGY_DISCLAIMER_CONSTANT,
    GOLD_SUBSPLITS,
    SUBSPLIT_TO_STEM,
    TEMPORAL_PIT_STATUS_CONSTANT,
    ForbiddenGoldLabelColumnError,
    GoldManifestIntegrityError,
    ScaffoldCardinalityMismatchError,
    assert_no_forbidden_label_columns_in_parquet,
    assert_safe_01_path,
    validate_allowed_gold_splits,
)
from credit_risk.gold.feature_wave1 import get_wave1_feature_specs
from credit_risk.gold.lifecycle import (
    _parquet_row_count,
    read_gold_feature_table,
)
from credit_risk.gold.pit_filter import (
    PITAuditRecord,
    apply_structural_pit_filter,
    write_pit_audit_summary,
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


# Whitelist of feature groups published in Gold Wave 2
WAVE2_FEATURE_GROUPS: tuple[str, ...] = (
    "d01_applprev",
    "d03_profile",
    "d02_bureau_summary",
)


def build_d03_profile_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
) -> None:
    """Build d03_profile table by joining person_1 (num_group1=0) and static_0 onto scaffold (AC-W2-02..05)."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)

    scaf_p = Path(scaffold_parquet_path)
    out_p = Path(output_parquet_path)
    if not scaf_p.exists():
        raise FileNotFoundError(f"Scaffold file not found: '{scaf_p}'")

    token = uuid.uuid4().hex[:8]
    p1_rel = read_silver_for_gold(
        table_name="person_1",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    s0_rel = read_silver_for_gold(
        table_name="static_0",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )

    view_p1 = f"_v_person_1_{token}"
    view_s0 = f"_v_static_0_{token}"
    p1_rel.create_view(view_p1, replace=True)
    s0_rel.create_view(view_s0, replace=True)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    query = f"""
        COPY (
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
                CASE WHEN p.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_d03_person_records,
                CAST(date_diff('year', TRY_CAST(p.birth_259D AS DATE), CAST(s.date_decision AS DATE)) AS BIGINT) AS applicant_age,
                CAST(p.gender_992L AS VARCHAR) AS gender,
                CAST(p.education_927M AS VARCHAR) AS education_level,
                COALESCE(CAST(p.familystate_447L AS VARCHAR), CAST(p.maritalst_703L AS VARCHAR)) AS marital_status,
                COALESCE(CAST(st.lastdependentsnum_448L AS DOUBLE), CAST(p.childnum_185L AS DOUBLE)) AS num_dependents,
                COALESCE(CAST(p.housetype_905L AS VARCHAR), CAST(p.housingtype_772L AS VARCHAR)) AS housing_type,
                CAST(p.incometype_1044T AS VARCHAR) AS income_source_type,
                CAST(p.mainoccupationinc_384A AS DOUBLE) AS main_monthly_income,
                CAST(p.empl_employedtotal_800L AS VARCHAR) AS employment_length,
                CAST(st.credamount_770A AS DOUBLE) AS requested_credit_amount,
                CAST(st.annuity_780A AS DOUBLE) AS requested_annuity,
                CAST(st.applications30d_658L AS DOUBLE) AS applications_past_30d,
                ROUND(CAST(st.annuity_780A AS DOUBLE) / NULLIF(CAST(p.mainoccupationinc_384A AS DOUBLE), 0.0), 4) AS debt_service_ratio,
                ROUND(CAST(st.credamount_770A AS DOUBLE) / NULLIF(CAST(p.mainoccupationinc_384A AS DOUBLE), 0.0), 4) AS credit_to_income_ratio
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN (
                SELECT * FROM {view_p1} WHERE num_group1 = 0
            ) p ON s.case_id = p.case_id
            LEFT OUTER JOIN {view_s0} st ON s.case_id = st.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    con.execute(query)

    # Post-generation gate invariants
    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)


def build_d02_bureau_summary_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
) -> None:
    """Build d02_bureau_summary table by joining static_0 (debt) and static_cb_0 (queries) onto scaffold (AC-W2-02..05)."""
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
    scb_rel = read_silver_for_gold(
        table_name="static_cb_0",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )

    view_s0 = f"_v_static_0_{token}"
    view_scb = f"_v_static_cb_0_{token}"
    s0_rel.create_view(view_s0, replace=True)
    scb_rel.create_view(view_scb, replace=True)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    query = f"""
        COPY (
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
                CASE WHEN cb.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_d02_bureau_records,
                CAST(st.totaldebt_9A AS DOUBLE) AS bureau_total_debt,
                CAST(st.currdebt_22A AS DOUBLE) AS bureau_current_debt,
                CAST(st.numactivecreds_622L AS DOUBLE) AS bureau_active_credits_count,
                CASE WHEN cb.case_id IS NOT NULL THEN CAST(cb.numberofqueries_373L AS DOUBLE) ELSE NULL END AS bureau_total_queries,
                CASE WHEN cb.case_id IS NOT NULL THEN CAST(cb.days30_165L AS DOUBLE) ELSE NULL END AS bureau_queries_past_30d,
                CASE WHEN cb.case_id IS NOT NULL THEN CAST(cb.riskassesment_940T AS DOUBLE) ELSE NULL END AS bureau_risk_score
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN {view_s0} st ON s.case_id = st.case_id
            LEFT OUTER JOIN {view_scb} cb ON s.case_id = cb.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    con.execute(query)

    # Post-generation gate invariants
    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)


def publish_gold_wave2_release(
    gold_release_id: str,
    silver_release_id: str,
    gold_resolver: GoldStorageResolver,
    silver_resolver: SilverStorageResolver,
    allowed_internal_splits: Sequence[str] = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"),
    fail_after_rename_before_marker_hook: Callable[[GoldDirectoryLayout], None] | None = None,
) -> dict[str, Any]:
    """Execute and atomically publish composite Gold Wave 2 release (AC-W2-01..AC-W2-07)."""
    validate_allowed_gold_splits(allowed_internal_splits)

    # 1. AC-W2-01: Verify upstream Silver release is FULL_COMMITTED
    verify_upstream_silver_release(silver_release_id, silver_resolver)

    # 2. AC-W2-06: Create sibling staging directory outside releases/
    staging_layout = gold_resolver.create_sibling_staging_layout(gold_release_id)

    pit_records: list[PITAuditRecord] = []
    mnar_records: list[MNARCoverageRecord] = []

    con = gold_connect()
    try:
        # 3. AC-W2-02 & AC-W2-03: Materialize target-free scaffolds and isolated gold_labels.parquet
        materialize_gold_scaffolds_and_labels(
            silver_release_id=silver_release_id,
            silver_resolver=silver_resolver,
            layout=staging_layout,
            con=con,
        )

        # 4. Build D01 applprev (Wave 1 features)
        w1_specs = get_wave1_feature_specs()
        for spec in w1_specs:
            for subsplit in GOLD_SUBSPLITS:
                scaf_file = staging_layout.get_scaffold_file(subsplit)
                out_file = staging_layout.get_feature_file(
                    spec.feature_group_name, subsplit
                )
                child_rel = read_silver_for_gold(
                    table_name=spec.source_table_name,
                    silver_release_id=silver_release_id,
                    allowed_internal_splits=[subsplit],
                    silver_resolver=silver_resolver,
                    con=con,
                )
                child_rel, pit_rec = apply_structural_pit_filter(
                    child_rel=child_rel,
                    scaffold_parquet_path=scaf_file,
                    pit_date_columns=spec.pit_date_columns,
                    con=con,
                    feature_group_name=spec.feature_group_name,
                    source_table_name=spec.source_table_name,
                    subsplit=subsplit,
                    pit_mode=spec.pit_mode,
                )
                pit_records.append(pit_rec)
                cov_recs = aggregate_child_to_gold_scaffold(
                    spec=spec,
                    child_rel=child_rel,
                    scaffold_parquet_path=scaf_file,
                    output_parquet_path=out_file,
                    con=con,
                    subsplit=subsplit,
                )
                mnar_records.extend(cov_recs)

        # 5. Build D03 profile (Wave 2 feature group 1)
        for subsplit in GOLD_SUBSPLITS:
            scaf_file = staging_layout.get_scaffold_file(subsplit)
            out_file = staging_layout.get_feature_file("d03_profile", subsplit)
            build_d03_profile_table(
                scaffold_parquet_path=scaf_file,
                silver_release_id=silver_release_id,
                subsplit=subsplit,
                silver_resolver=silver_resolver,
                output_parquet_path=out_file,
                con=con,
            )

        # 6. Build D02 bureau summary (Wave 2 feature group 2)
        for subsplit in GOLD_SUBSPLITS:
            scaf_file = staging_layout.get_scaffold_file(subsplit)
            out_file = staging_layout.get_feature_file("d02_bureau_summary", subsplit)
            build_d02_bureau_summary_table(
                scaffold_parquet_path=scaf_file,
                silver_release_id=silver_release_id,
                subsplit=subsplit,
                silver_resolver=silver_resolver,
                output_parquet_path=out_file,
                con=con,
            )

        # 7. Write diagnostic summaries
        write_pit_audit_summary(pit_records, staging_layout.pit_audit_file)
        write_mnar_coverage_summary(mnar_records, staging_layout.mnar_summary_file)

        # Ensure no rogue uncommitted feature files exist in staging
        expected_feature_files = {
            staging_layout.get_feature_file(fg, sub).resolve()
            for fg in WAVE2_FEATURE_GROUPS
            for sub in GOLD_SUBSPLITS
        }
        for fp in staging_layout.feature_tables_dir.rglob("*"):
            if fp.is_file() and fp.resolve() not in expected_feature_files:
                raise GoldManifestIntegrityError(
                    f"AC-W2-03 / AC-W2-06 Violation: Rogue feature file detected in staging: '{fp}'"
                )
    except Exception:
        con.close()
        gold_resolver.cleanup_directory_safe(staging_layout.root_dir)
        raise
    else:
        con.close()

    # 8. AC-W2-06: Atomically rename sibling staging directory to target release directory
    committed_layout = gold_resolver.atomic_rename_staging_to_release(
        staging_dir=staging_layout.root_dir,
        gold_release_id=gold_release_id,
    )

    # 9. AC-W2-06: Build manifest, verify all artifacts at destination, and create marker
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
        for fg in WAVE2_FEATURE_GROUPS:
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
            "status": "COMMITTED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "temporal_pit_status": TEMPORAL_PIT_STATUS_CONSTANT,
            "chronology_disclaimer": CHRONOLOGY_DISCLAIMER_CONSTANT,
            "feature_groups": list(WAVE2_FEATURE_GROUPS),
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
                    f"AC-W2-06 Violation: Missing artifact at destination before marker: '{rel_key}'"
                )
            actual_sha = compute_file_sha256(fp)
            if actual_sha != meta.get("sha256"):
                raise GoldManifestIntegrityError(
                    f"AC-W2-06 Violation: SHA256 mismatch at destination: expected {meta.get('sha256')}, got {actual_sha}"
                )
            if not rel_key.startswith("labels/"):
                assert_no_forbidden_label_columns_in_parquet(fp)

        # Pre-marker feature table verification against scaffold
        for fg in WAVE2_FEATURE_GROUPS:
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
                    "feature_groups": list(WAVE2_FEATURE_GROUPS),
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


def read_wave2_features(
    gold_release_id: str,
    feature_group_name: str,
    subsplit: str,
    gold_resolver: GoldStorageResolver,
    con: duckdb.DuckDBPyConnection | None = None,
) -> duckdb.DuckDBPyRelation:
    """Fail-closed reader for published Wave 2 features (AC-W2-01)."""
    if feature_group_name not in WAVE2_FEATURE_GROUPS:
        raise ValueError(
            f"Unknown feature group '{feature_group_name}'. Expected one of {WAVE2_FEATURE_GROUPS}."
        )
    return read_gold_feature_table(
        gold_release_id=gold_release_id,
        feature_group_name=feature_group_name,
        subsplit=subsplit,
        gold_resolver=gold_resolver,
        con=con,
    )
