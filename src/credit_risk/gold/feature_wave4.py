"""Gold Feature Wave 4 Implementation (SPEC-GOLD-FEATURE-WAVE4 Revision 1).

Implements:
- d08_cashflow_liquidity: Debit card balances/turnovers, deposits, and tax registry employer payments (17 features)
- d09_financial_ratios: Key interaction ratios between debt, overdue, income, and liquidity (7 features)
- Composite publication preserving all 7 groups from Wave 3

Enforces:
- AC-W4-01: Upstream Silver FULL_COMMITTED verification, SAFE-01 guard, split allowlist.
- AC-W4-02: Target isolation perimeter (zero target/target_amount columns in feature tables).
- AC-W4-03: 1:1 bi-directional case_id conservation with scaffolds via LEFT OUTER JOIN.
- AC-W4-04: MNAR 4-state contracts and count coalescing.
- AC-W4-05: Atomic sibling staging publication, composite manifest, and _SUCCESS_GOLD_FOUNDATION marker.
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

WAVE4_FEATURE_GROUPS = (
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


def build_d08_cashflow_liquidity_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
    *, strict_history: bool = False,
) -> dict[str, int]:
    """Build d08_cashflow_liquidity from debitcard_1, deposit_1, tax_registry_c_1; returns PIT filter counts."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)
    scaf_p = Path(scaffold_parquet_path)
    out_p = Path(output_parquet_path)
    if not scaf_p.exists():
        raise FileNotFoundError(f"Scaffold file not found: '{scaf_p}'")

    token = uuid.uuid4().hex[:8]
    deb_rel = read_silver_for_gold(
        table_name="debitcard_1",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    dep_rel = read_silver_for_gold(
        table_name="deposit_1",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    tax_rel = read_silver_for_gold(
        table_name="tax_registry_c_1",
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )

    view_deb = f"_v_deb_{token}"
    view_dep = f"_v_dep_{token}"
    view_tax = f"_v_tax_{token}"
    deb_rel.create_view(view_deb, replace=True)
    dep_rel.create_view(view_dep, replace=True)
    tax_rel.create_view(view_tax, replace=True)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    query = f"""
        COPY (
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
                FROM {view_deb} c
                INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
                -- G1.3 PIT-E: account opened on/after T0 is not history (NULL opening date kept)
                WHERE {"FALSE" if strict_history else "c.openingdate_857D IS NULL"}
                   OR TRY_CAST(CAST(c.openingdate_857D AS VARCHAR) AS DATE) < TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)
                GROUP BY c.case_id
            ),
            dep_agg AS (
                SELECT
                    c.case_id AS case_id,
                    COUNT(*) AS deposit_record_count,
                    SUM(amount_416A) AS deposit_amount_sum,
                    MAX(amount_416A) AS deposit_amount_max
                FROM {view_dep} c
                INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
                WHERE {"FALSE" if strict_history else "c.openingdate_313D IS NULL"}
                   OR TRY_CAST(CAST(c.openingdate_313D AS VARCHAR) AS DATE) < TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)
                GROUP BY c.case_id
            ),
            tax_agg AS (
                SELECT
                    c.case_id AS case_id,
                    COUNT(*) AS tax_record_count,
                    AVG(pmtamount_36A) AS tax_employer_pmt_mean,
                    MAX(pmtamount_36A) AS tax_employer_pmt_max,
                    COUNT(DISTINCT employername_160M) AS tax_employer_distinct_count
                FROM {view_tax} c
                INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
                -- G1.3 PIT-E: tax processing dated on/after T0 is future income (NULL excluded: no event clock)
                WHERE TRY_CAST(CAST(c.processingdate_168D AS VARCHAR) AS DATE) < TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)
                GROUP BY c.case_id
            )
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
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
                CAST(p.deposit_amount_max AS DOUBLE) AS deposit_amount_max,
                CASE WHEN t.case_id IS NOT NULL THEN TRUE ELSE FALSE END AS has_tax_records,
                COALESCE(t.tax_record_count, 0) AS tax_record_count,
                CAST(t.tax_employer_pmt_mean AS DOUBLE) AS tax_employer_pmt_mean,
                CAST(t.tax_employer_pmt_max AS DOUBLE) AS tax_employer_pmt_max,
                COALESCE(t.tax_employer_distinct_count, 0) AS tax_employer_distinct_count
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN deb_agg b ON s.case_id = b.case_id
            LEFT OUTER JOIN dep_agg p ON s.case_id = p.case_id
            LEFT OUTER JOIN tax_agg t ON s.case_id = t.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0_sql = "TRY_CAST(CAST(sc.date_decision AS VARCHAR) AS DATE)"

    def _excluded(view: str, col: str, keep_null: bool) -> tuple[int, int]:
        null_ok = f"c.{col} IS NULL OR " if keep_null else ""
        total, kept = con.execute(
            f"""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE {null_ok}TRY_CAST(CAST(c.{col} AS VARCHAR) AS DATE) < {t0_sql})
            FROM {view} c INNER JOIN read_parquet('{scaf_sql}') sc ON c.case_id = sc.case_id
            """
        ).fetchone()
        return int(total), int(total - kept)

    deb_total, deb_excl = _excluded(view_deb, "openingdate_857D", keep_null=not strict_history)
    dep_total, dep_excl = _excluded(view_dep, "openingdate_313D", keep_null=not strict_history)
    tax_total, tax_excl = _excluded(view_tax, "processingdate_168D", keep_null=False)
    con.execute(query)

    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)
    counts = {
        "debitcard_rows_total": deb_total, "debitcard_rows_excluded_open_not_before_t0": deb_excl,
        "deposit_rows_total": dep_total, "deposit_rows_excluded_open_not_before_t0": dep_excl,
        "tax_rows_total": tax_total, "tax_rows_excluded_processing_not_before_t0_or_null": tax_excl,
    }
    return _d08_filter_counts(con, counts, scaf_sql, view_deb, view_dep, strict_history)

def build_d09_financial_ratios_table(
    scaffold_parquet_path: Path | str,
    d02_path: Path | str,
    d03_path: Path | str,
    d05_path: Path | str,
    d08_path: Path | str,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Build d09_financial_ratios table by combining existing feature groups."""
    assert_safe_01_path(scaffold_parquet_path)
    assert_safe_01_path(output_parquet_path)

    scaf_p = Path(scaffold_parquet_path)
    out_p = Path(output_parquet_path)

    scaf_sql = str(scaf_p.resolve()).replace("\\", "/")
    d02_sql = str(Path(d02_path).resolve()).replace("\\", "/")
    d03_sql = str(Path(d03_path).resolve()).replace("\\", "/")
    d05_sql = str(Path(d05_path).resolve()).replace("\\", "/")
    d08_sql = str(Path(d08_path).resolve()).replace("\\", "/")
    out_sql = str(out_p.resolve()).replace("\\", "/")

    query = f"""
        COPY (
            SELECT
                CAST(s.case_id AS BIGINT) AS case_id,
                CAST(cba.cba_active_overdue_max / NULLIF(cba.cba_active_credit_limit_max, 0) AS DOUBLE) AS ratio_overdue_to_credit_limit,
                CAST((COALESCE(b.bureau_total_debt, 0) + COALESCE(p.requested_credit_amount, 0)) / NULLIF(p.main_monthly_income * 12.0, 0) AS DOUBLE) AS ratio_total_debt_to_annual_income,
                CAST(p.requested_annuity / NULLIF(p.main_monthly_income, 0) AS DOUBLE) AS ratio_annuity_to_monthly_income,
                CAST(b.bureau_queries_past_30d / NULLIF(b.bureau_total_queries, 0) AS DOUBLE) AS ratio_query_intensity_30d,
                CAST(b.bureau_current_debt / NULLIF(b.bureau_total_debt, 0) AS DOUBLE) AS ratio_current_debt_to_total_debt,
                CAST(d8.debitcard_avg_balance_180d_max / NULLIF(p.requested_annuity, 0) AS DOUBLE) AS ratio_avg_balance_to_annuity,
                CAST(d8.debitcard_avg_balance_180d_max / NULLIF(b.bureau_current_debt, 0) AS DOUBLE) AS ratio_balance_to_current_debt
            FROM read_parquet('{scaf_sql}') s
            LEFT OUTER JOIN read_parquet('{d02_sql}') b ON s.case_id = b.case_id
            LEFT OUTER JOIN read_parquet('{d03_sql}') p ON s.case_id = p.case_id
            LEFT OUTER JOIN read_parquet('{d05_sql}') cba ON s.case_id = cba.case_id
            LEFT OUTER JOIN read_parquet('{d08_sql}') d8 ON s.case_id = d8.case_id
            ORDER BY s.case_id
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    out_p.parent.mkdir(parents=True, exist_ok=True)
    con.execute(query)

    assert_no_forbidden_label_columns_in_parquet(out_p)
    verify_feature_table_against_scaffold(out_p, scaf_p)


def publish_gold_wave4_release(
    gold_release_id: str,
    silver_release_id: str,
    base_wave3_release_id: str,
    gold_resolver: GoldStorageResolver,
    silver_resolver: SilverStorageResolver,
    allowed_internal_splits: Sequence[str] = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"),
) -> dict[str, Any]:
    """Execute and atomically publish composite Gold Wave 4 release (AC-W4-01..AC-W4-05)."""
    validate_allowed_gold_splits(allowed_internal_splits)

    verify_upstream_silver_release(silver_release_id, silver_resolver)

    w3_dir = gold_resolver.get_release_dir(base_wave3_release_id)
    w3_layout = gold_resolver.get_layout(w3_dir)
    if not w3_layout.success_marker_file.exists():
        raise FileNotFoundError(
            f"Base Gold Wave 3 release not committed: '{base_wave3_release_id}'"
        )

    base_manifest = json.loads(w3_layout.manifest_file.read_text(encoding="utf-8"))
    if base_manifest.get("source_silver_release_id") != silver_release_id:
        raise GoldManifestIntegrityError(
            f"Base Wave 3 release '{base_wave3_release_id}' was built from Silver "
            f"'{base_manifest.get('source_silver_release_id')}', not '{silver_release_id}'."
        )

    staging_layout = gold_resolver.create_sibling_staging_layout(gold_release_id)

    d08_pit_counts: dict[str, dict[str, int]] = {}
    con = gold_connect()
    try:
        shutil.copytree(w3_layout.scaffolds_dir, staging_layout.scaffolds_dir, dirs_exist_ok=True)
        shutil.copytree(w3_layout.labels_dir, staging_layout.labels_dir, dirs_exist_ok=True)
        shutil.copytree(w3_layout.diagnostics_dir, staging_layout.diagnostics_dir, dirs_exist_ok=True)

        # Copy existing 7 feature groups
        for fg in (
            "d01_applprev",
            "d02_bureau_summary",
            "d03_profile",
            "d04_bureau_b",
            "d05_bureau_a",
            "d06_person",
            "d07_static_app",
        ):
            src_fg_dir = w3_layout.feature_tables_dir / fg
            dst_fg_dir = staging_layout.feature_tables_dir / fg
            shutil.copytree(src_fg_dir, dst_fg_dir, dirs_exist_ok=True)

        # Build Wave 4 new feature groups: d08 and d09 for all subsplits
        for subsplit in GOLD_SUBSPLITS:
            scaf_file = staging_layout.get_scaffold_file(subsplit)

            # d08_cashflow_liquidity
            out_d08 = staging_layout.get_feature_file("d08_cashflow_liquidity", subsplit)
            d08_pit_counts[subsplit] = build_d08_cashflow_liquidity_table(
                scaffold_parquet_path=scaf_file,
                silver_release_id=silver_release_id,
                subsplit=subsplit,
                silver_resolver=silver_resolver,
                output_parquet_path=out_d08,
                con=con,
            )

            # d09_financial_ratios
            out_d09 = staging_layout.get_feature_file("d09_financial_ratios", subsplit)
            d02_file = staging_layout.get_feature_file("d02_bureau_summary", subsplit)
            d03_file = staging_layout.get_feature_file("d03_profile", subsplit)
            d05_file = staging_layout.get_feature_file("d05_bureau_a", subsplit)
            build_d09_financial_ratios_table(
                scaffold_parquet_path=scaf_file,
                d02_path=d02_file,
                d03_path=d03_file,
                d05_path=d05_file,
                d08_path=out_d08,
                output_parquet_path=out_d09,
                con=con,
            )

        # G1.4: merge d08 PIT filter counts into the counts file inherited from Wave 3 (before commit)
        counts_file = staging_layout.diagnostics_dir / "wave3_wave4_pit_filter_counts.json"
        merged = json.loads(counts_file.read_text(encoding="utf-8")) if counts_file.exists() else {}
        merged["d08_cashflow_liquidity"] = d08_pit_counts
        counts_file.write_text(json.dumps(merged, indent=2), encoding="utf-8")

        expected_feature_files = {
            staging_layout.get_feature_file(fg, sub).resolve()
            for fg in WAVE4_FEATURE_GROUPS
            for sub in GOLD_SUBSPLITS
        }
        for fp in staging_layout.feature_tables_dir.rglob("*"):
            if fp.is_file() and fp.resolve() not in expected_feature_files:
                raise GoldManifestIntegrityError(
                    f"AC-W4-03 Violation: Rogue feature file detected in staging: '{fp}'"
                )
    except Exception:
        con.close()
        gold_resolver.cleanup_directory_safe(staging_layout.root_dir)
        raise
    else:
        con.close()

    committed_layout = gold_resolver.atomic_rename_staging_to_release(
        staging_dir=staging_layout.root_dir,
        gold_release_id=gold_release_id,
    )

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
        for fg in WAVE4_FEATURE_GROUPS:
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
            "base_wave3_release_id": base_wave3_release_id,
            "status": "COMMITTED",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "temporal_pit_status": TEMPORAL_PIT_STATUS_CONSTANT,
            "chronology_disclaimer": CHRONOLOGY_DISCLAIMER_CONSTANT,
            "feature_groups": list(WAVE4_FEATURE_GROUPS),
            "artifacts": artifacts_meta,
        }
        committed_layout.manifest_file.write_text(
            json.dumps(manifest_payload, indent=2), encoding="utf-8"
        )

        split_map_path = resolve_silver_split_map_path(
            silver_release_id, silver_resolver
        )
        verify_scaffolds_and_labels_against_split_map(
            layout=committed_layout,
            split_map_path=split_map_path,
        )

        for rel_key, meta in artifacts_meta.items():
            assert_safe_01_path(rel_key)
            fp = (committed_layout.root_dir / rel_key).resolve()
            if not fp.exists() or not fp.is_file():
                raise GoldManifestIntegrityError(
                    f"AC-W4-05 Violation: Missing artifact at destination: '{rel_key}'"
                )
            actual_sha = compute_file_sha256(fp)
            if actual_sha != meta.get("sha256"):
                raise GoldManifestIntegrityError(
                    f"AC-W4-05 Violation: SHA256 mismatch at destination: expected {meta.get('sha256')}, got {actual_sha}"
                )
            if not rel_key.startswith("labels/"):
                assert_no_forbidden_label_columns_in_parquet(fp)

        for fg in WAVE4_FEATURE_GROUPS:
            for subsplit in GOLD_SUBSPLITS:
                feat_fp = committed_layout.get_feature_file(fg, subsplit)
                scaf_fp = committed_layout.get_scaffold_file(subsplit)
                verify_feature_table_against_scaffold(feat_fp, scaf_fp)

        committed_layout.success_marker_file.write_text(
            json.dumps(
                {
                    "gold_release_id": gold_release_id,
                    "source_silver_release_id": silver_release_id,
                    "status": "COMMITTED",
                    "feature_groups": list(WAVE4_FEATURE_GROUPS),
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

def _d08_filter_counts(con, counts: dict[str, int], scaffold: str, debit: str, deposit: str,
                       strict: bool) -> dict[str, int]:
    if strict:
        for kind, view, col in (("debitcard", debit, "openingdate_857D"), ("deposit", deposit, "openingdate_313D")):
            missing, invalid = con.execute(f"""
                SELECT count(*) FILTER (WHERE c.{col} IS NULL),
                       count(*) FILTER (WHERE c.{col} IS NOT NULL AND TRY_CAST(CAST(c.{col} AS VARCHAR) AS DATE) IS NULL)
                FROM {view} c INNER JOIN read_parquet('{scaffold}') sc ON c.case_id = sc.case_id
            """).fetchone()
            counts.update({f"{kind}_opening_null": int(missing), f"{kind}_opening_invalid": int(invalid)})
    return counts
