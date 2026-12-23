"""Gold Upstream Silver Gate, Split Allowlist Reader, and Physical Scaffold/Label Materializer.

Enforces:
- AC-01: Full Silver lifecycle verification (`release_manifest.json` + `FULL_COMMITTED` +
  `_assert_full_release_gate` + `_SUCCESS_FULL_RELEASE`), mandatory non-empty split allowlist
  on every Silver read, and `SAFE-01` guard.
- AC-02: Physical materialization of `train_fit_scaffold.parquet`, `train_stop_scaffold.parquet`,
  `validation_scaffold.parquet`, and `gold_labels.parquet` with strict bi-directional set
  equality against `pinned_case_split_map.parquet`, uniqueness, non-nullity, and zero
  `QUARANTINED_INTERNAL_TEST` leakage.
- AC-03: Physical Parquet schema verification that no scaffold file contains `target` or `target_amount`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import duckdb

from credit_risk.gold.contracts import (
    GOLD_SUBSPLITS,
    ForbiddenGoldLabelColumnError,
    InvalidScaffoldDateError,
    ScaffoldCardinalityMismatchError,
    UpstreamSilverReleaseError,
    assert_no_forbidden_label_columns_in_parquet,
    assert_safe_01_path,
    validate_allowed_gold_splits,
)
from credit_risk.gold.storage import GoldDirectoryLayout, gold_connect
from credit_risk.silver.contracts import ReadMode, ValueMode
from credit_risk.silver.lifecycle import (
    IncompleteSilverReleaseError,
    ReleaseNotFoundError,
    ReleaseStatus,
    SilverLifecycleManager,
)
from credit_risk.silver.reader import read_silver_table
from credit_risk.silver.storage import (
    ReleaseManifestNotFoundError,
    SilverStorageResolver,
)


def verify_upstream_silver_release(
    silver_release_id: str,
    silver_resolver: SilverStorageResolver,
) -> None:
    """Strictly verify that a Silver release is FULL_COMMITTED via manifest, lifecycle gate, and marker (AC-01)."""
    assert_safe_01_path(silver_release_id)
    assert_safe_01_path(silver_resolver.silver_root)

    r_paths = silver_resolver.get_release_paths(silver_release_id)
    if not r_paths.release_manifest_file.exists():
        raise UpstreamSilverReleaseError(
            f"AC-01 Violation: Silver release_manifest.json missing for '{silver_release_id}' at '{r_paths.release_manifest_file}'."
        )
    if not r_paths.full_marker_file.exists():
        raise UpstreamSilverReleaseError(
            f"AC-01 Violation: Silver _SUCCESS_FULL_RELEASE marker missing for '{silver_release_id}' at '{r_paths.full_marker_file}'."
        )

    lcm = SilverLifecycleManager(silver_resolver)
    try:
        manifest = lcm.load_release_manifest(silver_release_id)
    except (ReleaseNotFoundError, ReleaseManifestNotFoundError, Exception) as exc:
        raise UpstreamSilverReleaseError(
            f"AC-01 Violation: Failed to load Silver release manifest for '{silver_release_id}': {exc}"
        ) from exc

    if manifest.status != ReleaseStatus.FULL_COMMITTED:
        raise UpstreamSilverReleaseError(
            f"AC-01 Violation: Silver release '{silver_release_id}' has status '{manifest.status.value}', expected 'FULL_COMMITTED'."
        )

    try:
        lcm._assert_full_release_gate(silver_release_id, manifest)
    except IncompleteSilverReleaseError as exc:
        raise UpstreamSilverReleaseError(
            f"AC-01 Violation: Silver release '{silver_release_id}' failed _assert_full_release_gate: {exc}"
        ) from exc


def resolve_silver_split_map_path(
    silver_release_id: str,
    silver_resolver: SilverStorageResolver,
) -> Path:
    """Resolve the committed `pinned_case_split_map.parquet` for a verified Silver release."""
    verify_upstream_silver_release(silver_release_id, silver_resolver)
    lcm = SilverLifecycleManager(silver_resolver)
    base_batch_id = lcm.get_table_batch_id(silver_release_id, "base")
    split_map_path = silver_resolver.get_pinned_case_split_map_path(
        release_id=silver_release_id,
        batch_id=base_batch_id,
        is_staging=False,
    )
    if not split_map_path.exists():
        split_map_path = (
            silver_resolver.get_diagnostics_dir(silver_release_id)
            / "pinned_case_split_map.parquet"
        )
    if not split_map_path.exists():
        raise UpstreamSilverReleaseError(
            f"AC-01 / AC-02 Violation: pinned_case_split_map.parquet not found for Silver release '{silver_release_id}'."
        )
    assert_safe_01_path(split_map_path)
    return split_map_path


def read_silver_for_gold(
    table_name: str,
    silver_release_id: str,
    allowed_internal_splits: Sequence[str] | None,
    silver_resolver: SilverStorageResolver,
    exclude_dq_flags: Sequence[str] | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    allowed_splits_override: frozenset[str] | None = None,
) -> duckdb.DuckDBPyRelation:
    """Read an accepted Silver table into Gold with mandatory split allowlist and upstream gate verification (AC-01)."""
    assert_safe_01_path(table_name)
    assert_safe_01_path(silver_release_id)
    valid_splits = validate_allowed_gold_splits(allowed_internal_splits, allowed_splits_override)
    verify_upstream_silver_release(silver_release_id, silver_resolver)

    return read_silver_table(
        table_name=table_name,
        read_mode=ReadMode.ACCEPTED_RECORDS,
        release_id=silver_release_id,
        value_mode=ValueMode.SAFE_NULL,
        exclude_dq_flags=exclude_dq_flags,
        allowed_internal_splits=valid_splits,
        is_staging=False,
        resolver=silver_resolver,
        con=con,
    )


def verify_scaffolds_and_labels_against_split_map(
    layout: GoldDirectoryLayout,
    split_map_path: Path,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, int]:
    """Verify physical scaffold and label Parquet files against pinned_case_split_map.parquet (AC-02 & AC-03).

    Checks:
    1. Physical Parquet schema of all 3 scaffolds contains NO forbidden label columns (`target`, `target_amount`).
    2. Each scaffold has non-null, strictly unique `case_id` and valid ISO `date_decision`.
    3. Exact bi-directional set equality (`S_scaffold == S_map`) for each subsplit (`TRAIN_FIT`, `TRAIN_STOP`, `VALIDATION`).
    4. Pairwise disjointness across the 3 scaffolds.
    5. `gold_labels.parquet` has non-null, strictly unique `case_id`, valid binary `target IN (0, 1)`,
       and exact bi-directional set equality with the union of the 3 scaffolds (0 `QUARANTINED_INTERNAL_TEST` rows).
    """
    assert_safe_01_path(split_map_path)
    if not split_map_path.exists():
        raise FileNotFoundError(f"Split map not found: '{split_map_path}'")

    active_con = con or gold_connect()
    close_con = con is None
    try:
        map_sql_path = str(split_map_path.resolve()).replace("\\", "/")
        map_rows = active_con.execute(
            f"SELECT case_id, internal_split, internal_subsplit FROM read_parquet('{map_sql_path}')"
        ).fetchall()

        expected_by_subsplit: dict[str, set[int]] = {s: set() for s in GOLD_SUBSPLITS}
        quarantined_test_ids: set[int] = set()
        for cid, isplit, isubsplit in map_rows:
            if cid is None:
                raise ScaffoldCardinalityMismatchError(
                    "Split map contains NULL case_id."
                )
            cid_int = int(cid)
            sub_str = str(isubsplit).strip().upper() if isubsplit is not None else ""
            split_str = str(isplit).strip().upper() if isplit is not None else ""
            if sub_str in expected_by_subsplit:
                expected_by_subsplit[sub_str].add(cid_int)
            elif "TEST" in sub_str or "TEST" in split_str:
                quarantined_test_ids.add(cid_int)

        observed_by_subsplit: dict[str, set[int]] = {}
        row_counts: dict[str, int] = {}

        for subsplit in GOLD_SUBSPLITS:
            scaf_path = layout.get_scaffold_file(subsplit)
            if not scaf_path.exists():
                raise ScaffoldCardinalityMismatchError(
                    f"AC-02 Violation: Missing scaffold file for '{subsplit}' at '{scaf_path}'."
                )
            # AC-03: Enforce zero forbidden label columns in scaffold Parquet footer
            assert_no_forbidden_label_columns_in_parquet(scaf_path)

            scaf_sql = str(scaf_path.resolve()).replace("\\", "/")
            stats = active_con.execute(
                f"""
                SELECT
                    COUNT(*) AS total_rows,
                    COUNT(case_id) AS nonnull_case_ids,
                    COUNT(DISTINCT case_id) AS distinct_case_ids,
                    SUM(CASE WHEN date_decision IS NULL OR TRY_CAST(date_decision AS DATE) IS NULL THEN 1 ELSE 0 END) AS invalid_dates,
                    SUM(CASE WHEN internal_subsplit IS NULL OR internal_subsplit != '{subsplit}' THEN 1 ELSE 0 END) AS wrong_subsplit
                FROM read_parquet('{scaf_sql}')
                """
            ).fetchone()
            total_rows, nonnull_cids, distinct_cids, invalid_dates, wrong_subsplit = (
                int(stats[0]),
                int(stats[1]),
                int(stats[2]),
                int(stats[3] or 0),
                int(stats[4] or 0),
            )
            if total_rows != nonnull_cids:
                raise ScaffoldCardinalityMismatchError(
                    f"AC-02 Violation: Scaffold '{subsplit}' contains NULL case_id (total={total_rows}, nonnull={nonnull_cids})."
                )
            if total_rows != distinct_cids:
                raise ScaffoldCardinalityMismatchError(
                    f"AC-02 Violation: Scaffold '{subsplit}' contains duplicate case_id (total={total_rows}, distinct={distinct_cids})."
                )
            if invalid_dates > 0:
                raise InvalidScaffoldDateError(
                    f"AC-04 Violation: Scaffold '{subsplit}' contains {invalid_dates} NULL or invalid ISO date_decision row(s)."
                )
            if wrong_subsplit > 0:
                raise ScaffoldCardinalityMismatchError(
                    f"AC-02 Violation: Scaffold '{subsplit}' contains {wrong_subsplit} row(s) with mismatched internal_subsplit."
                )

            cids = {
                int(r[0])
                for r in active_con.execute(
                    f"SELECT case_id FROM read_parquet('{scaf_sql}')"
                ).fetchall()
            }
            exp_cids = expected_by_subsplit[subsplit]
            missing_ids = exp_cids - cids
            extra_ids = cids - exp_cids
            if missing_ids or extra_ids:
                raise ScaffoldCardinalityMismatchError(
                    f"AC-02 Violation: Bi-directional set mismatch on scaffold '{subsplit}': "
                    f"missing_count={len(missing_ids)}, extra_count={len(extra_ids)}."
                )
            if cids.intersection(quarantined_test_ids):
                raise ScaffoldCardinalityMismatchError(
                    f"AC-02 Violation: Scaffold '{subsplit}' leaked QUARANTINED_INTERNAL_TEST case_id(s)."
                )

            observed_by_subsplit[subsplit] = cids
            row_counts[subsplit] = total_rows

        # Check pairwise disjointness across the 3 scaffolds
        all_subsplits = list(GOLD_SUBSPLITS)
        for i in range(len(all_subsplits)):
            for j in range(i + 1, len(all_subsplits)):
                s1, s2 = all_subsplits[i], all_subsplits[j]
                overlap = observed_by_subsplit[s1].intersection(observed_by_subsplit[s2])
                if overlap:
                    raise ScaffoldCardinalityMismatchError(
                        f"AC-02 Violation: Overlapping case_id(s) between '{s1}' and '{s2}': count={len(overlap)}."
                    )

        # Verify gold_labels.parquet
        labels_path = layout.labels_file
        if not labels_path.exists():
            raise ScaffoldCardinalityMismatchError(
                f"AC-02 / AC-03 Violation: Missing gold_labels.parquet at '{labels_path}'."
            )
        labels_sql = str(labels_path.resolve()).replace("\\", "/")
        lbl_cols = {
            r[0]
            for r in active_con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{labels_sql}')"
            ).fetchall()
        }
        if "target" not in lbl_cols:
            raise ForbiddenGoldLabelColumnError(
                "AC-03 Violation: gold_labels.parquet is missing required 'target' column."
            )

        lbl_stats = active_con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(case_id) AS nonnull_case_ids,
                COUNT(DISTINCT case_id) AS distinct_case_ids,
                SUM(CASE WHEN target IS NULL OR target NOT IN (0, 1) THEN 1 ELSE 0 END) AS invalid_targets,
                SUM(CASE WHEN date_decision IS NULL OR TRY_CAST(date_decision AS DATE) IS NULL THEN 1 ELSE 0 END) AS invalid_dates
            FROM read_parquet('{labels_sql}')
            """
        ).fetchone()
        l_total, l_nonnull, l_distinct, l_bad_target, l_bad_dates = (
            int(lbl_stats[0]),
            int(lbl_stats[1]),
            int(lbl_stats[2]),
            int(lbl_stats[3] or 0),
            int(lbl_stats[4] or 0),
        )
        if l_total != l_nonnull or l_total != l_distinct:
            raise ScaffoldCardinalityMismatchError(
                f"AC-02 Violation: gold_labels.parquet has NULL or duplicate case_id (total={l_total}, nonnull={l_nonnull}, distinct={l_distinct})."
            )
        if l_bad_target > 0:
            raise ForbiddenGoldLabelColumnError(
                f"AC-03 Violation: gold_labels.parquet has {l_bad_target} NULL or non-binary target value(s)."
            )
        if l_bad_dates > 0:
            raise InvalidScaffoldDateError(
                f"AC-04 Violation: gold_labels.parquet has {l_bad_dates} NULL or invalid date_decision value(s)."
            )

        lbl_cids = {
            int(r[0])
            for r in active_con.execute(
                f"SELECT case_id FROM read_parquet('{labels_sql}')"
            ).fetchall()
        }
        expected_union = (
            observed_by_subsplit["TRAIN_FIT"]
            | observed_by_subsplit["TRAIN_STOP"]
            | observed_by_subsplit["VALIDATION"]
        )
        missing_lbl = expected_union - lbl_cids
        extra_lbl = lbl_cids - expected_union
        if missing_lbl or extra_lbl:
            raise ScaffoldCardinalityMismatchError(
                f"AC-02 Violation: gold_labels.parquet case_id set does not equal union of scaffolds: "
                f"missing={len(missing_lbl)}, extra={len(extra_lbl)}."
            )
        if lbl_cids.intersection(quarantined_test_ids):
            raise ScaffoldCardinalityMismatchError(
                "AC-02 Violation: gold_labels.parquet leaked QUARANTINED_INTERNAL_TEST case_id(s)."
            )

        row_counts["GOLD_LABELS"] = l_total
        return row_counts
    finally:
        if close_con:
            active_con.close()


def materialize_gold_scaffolds_and_labels(
    silver_release_id: str,
    silver_resolver: SilverStorageResolver,
    layout: GoldDirectoryLayout,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, int]:
    """Materialize physical split scaffolds and isolated gold_labels.parquet from Silver base + split map (AC-01..AC-03)."""
    split_map_path = resolve_silver_split_map_path(silver_release_id, silver_resolver)
    active_con = con or gold_connect()
    close_con = con is None
    try:
        map_sql = str(split_map_path.resolve()).replace("\\", "/")
        layout.scaffolds_dir.mkdir(parents=True, exist_ok=True)
        layout.labels_dir.mkdir(parents=True, exist_ok=True)

        # Read allowed base records for each subsplit via read_silver_for_gold (AC-01)
        for subsplit in GOLD_SUBSPLITS:
            base_rel = read_silver_for_gold(
                table_name="base",
                silver_release_id=silver_release_id,
                allowed_internal_splits=[subsplit],
                silver_resolver=silver_resolver,
                con=active_con,
            )
            view_name = f"_tmp_gold_base_{subsplit.lower()}"
            base_rel.create_view(view_name, replace=True)

            scaf_out = layout.get_scaffold_file(subsplit)
            scaf_out_sql = str(scaf_out.resolve()).replace("\\", "/")

            # Materialize target-free scaffold (AC-03)
            active_con.execute(
                f"""
                COPY (
                    SELECT
                        CAST(b.case_id AS BIGINT) AS case_id,
                        CAST(b.date_decision AS VARCHAR) AS date_decision,
                        CAST(b.WEEK_NUM AS BIGINT) AS WEEK_NUM,
                        CAST(b.MONTH AS BIGINT) AS MONTH,
                        CAST(m.internal_split AS VARCHAR) AS internal_split,
                        CAST(m.internal_subsplit AS VARCHAR) AS internal_subsplit
                    FROM {view_name} b
                    INNER JOIN read_parquet('{map_sql}') m
                        ON b.case_id = m.case_id
                    WHERE m.internal_subsplit = '{subsplit}'
                    ORDER BY b.case_id
                ) TO '{scaf_out_sql}' (FORMAT PARQUET)
                """
            )
            active_con.execute(f"DROP VIEW IF EXISTS {view_name}")

        # Materialize gold_labels.parquet across all 3 allowed subsplits (AC-02 & AC-03)
        base_all_allowed = read_silver_for_gold(
            table_name="base",
            silver_release_id=silver_release_id,
            allowed_internal_splits=list(GOLD_SUBSPLITS),
            silver_resolver=silver_resolver,
            con=active_con,
        )
        lbl_view = "_tmp_gold_base_all_allowed"
        base_all_allowed.create_view(lbl_view, replace=True)
        labels_out_sql = str(layout.labels_file.resolve()).replace("\\", "/")

        active_con.execute(
            f"""
            COPY (
                SELECT
                    CAST(b.case_id AS BIGINT) AS case_id,
                    CAST(b.target AS BIGINT) AS target,
                    CAST(b.date_decision AS VARCHAR) AS date_decision,
                    CAST(m.internal_split AS VARCHAR) AS internal_split,
                    CAST(m.internal_subsplit AS VARCHAR) AS internal_subsplit,
                    CAST('{silver_release_id}' AS VARCHAR) AS _gold_source_silver_release_id
                FROM {lbl_view} b
                INNER JOIN read_parquet('{map_sql}') m
                    ON b.case_id = m.case_id
                WHERE m.internal_subsplit IN ('TRAIN_FIT', 'TRAIN_STOP', 'VALIDATION')
                ORDER BY b.case_id
            ) TO '{labels_out_sql}' (FORMAT PARQUET)
            """
        )
        active_con.execute(f"DROP VIEW IF EXISTS {lbl_view}")

        return verify_scaffolds_and_labels_against_split_map(
            layout=layout,
            split_map_path=split_map_path,
            con=active_con,
        )
    finally:
        if close_con:
            active_con.close()


def verify_feature_table_against_scaffold(
    feature_parquet_path: Path | str,
    scaffold_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection | None = None,
) -> None:
    """Verify that a feature table satisfies 1:1 bi-directional case_id equality and uniqueness with its scaffold (AC-W1-03)."""
    assert_safe_01_path(feature_parquet_path)
    assert_safe_01_path(scaffold_parquet_path)

    feat_path = Path(feature_parquet_path)
    scaf_path = Path(scaffold_parquet_path)
    if not feat_path.exists() or feat_path.stat().st_size == 0:
        raise ScaffoldCardinalityMismatchError(
            f"AC-W1-03 Violation: Feature table missing or empty at '{feat_path}'."
        )
    if not scaf_path.exists() or scaf_path.stat().st_size == 0:
        raise ScaffoldCardinalityMismatchError(
            f"AC-W1-03 Violation: Scaffold missing or empty at '{scaf_path}'."
        )

    active_con = con or gold_connect()
    close_con = con is None
    try:
        feat_sql = str(feat_path.resolve()).replace("\\", "/")
        scaf_sql = str(scaf_path.resolve()).replace("\\", "/")

        card_row = active_con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(case_id) AS non_null_ids,
                COUNT(DISTINCT case_id) AS distinct_ids,
                (SELECT COUNT(*) FROM read_parquet('{scaf_sql}')) AS scaf_count
            FROM read_parquet('{feat_sql}')
            """
        ).fetchone()

        total_rows, non_null_ids, distinct_ids, scaf_count = card_row
        if not (total_rows == non_null_ids == distinct_ids == scaf_count):
            raise ScaffoldCardinalityMismatchError(
                f"AC-W1-03 Violation: Cardinality mismatch in '{feat_path.name}': "
                f"total_rows={total_rows}, non_null_ids={non_null_ids}, distinct_ids={distinct_ids}, scaffold_count={scaf_count}."
            )

        diff_row = active_con.execute(
            f"""
            SELECT
                (SELECT COUNT(*) FROM (SELECT case_id FROM read_parquet('{feat_sql}') EXCEPT SELECT case_id FROM read_parquet('{scaf_sql}'))) AS extra_ids,
                (SELECT COUNT(*) FROM (SELECT case_id FROM read_parquet('{scaf_sql}') EXCEPT SELECT case_id FROM read_parquet('{feat_sql}'))) AS missing_ids
            """
        ).fetchone()

        extra_ids, missing_ids = diff_row
        if extra_ids > 0 or missing_ids > 0:
            raise ScaffoldCardinalityMismatchError(
                f"AC-W1-03 Violation: Bi-directional set difference non-empty in '{feat_path.name}': "
                f"extra_ids={extra_ids}, missing_ids={missing_ids}."
            )
    finally:
        if close_con:
            active_con.close()
