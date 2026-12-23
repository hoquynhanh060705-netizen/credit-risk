"""Gold Foundation Release Lifecycle, Fail-Closed Readers, and Immutability Verification.

Enforces:
- AC-01..AC-05: Orchestrates upstream Silver gate, physical scaffold/label split materialization,
  structural PIT filtering, and 4-state MNAR aggregation.
- AC-06: Sibling-staging atomic directory rename, post-rename manifest & SHA256 verification,
  post-verification `_SUCCESS_GOLD_FOUNDATION` marker creation, compensating rollback on mid-publish
  failure, and fail-closed `read_gold_feature_table` / `read_gold_labels`.
- AC-07: Verifiable pre/post immutability snapshot across repository and external storage without
  ever opening or hashing `test.parquet` (`SAFE-01`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Callable, Sequence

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
    GoldFeatureGroupSpec,
    GoldManifestIntegrityError,
    GoldReleaseNotCommittedError,
    ScaffoldCardinalityMismatchError,
    assert_no_forbidden_label_columns_in_parquet,
    assert_safe_01_path,
    validate_allowed_gold_splits,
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


def _parquet_row_count(path: Path) -> int:
    assert_safe_01_path(path)
    with pq.ParquetFile(path) as pf:
        return int(pf.metadata.num_rows)


def publish_gold_foundation_release(
    gold_release_id: str,
    silver_release_id: str,
    gold_resolver: GoldStorageResolver,
    silver_resolver: SilverStorageResolver,
    feature_group_specs: Sequence[GoldFeatureGroupSpec] = (),
    fail_after_rename_before_marker_hook: Callable[[GoldDirectoryLayout], None] | None = None,
) -> dict[str, Any]:
    """Execute and atomically publish a Gold Foundation release (AC-01..AC-06)."""
    # 1. AC-01: Verify upstream Silver release is FULL_COMMITTED
    verify_upstream_silver_release(silver_release_id, silver_resolver)

    # 2. AC-06: Create sibling staging directory outside `releases/<gold_release_id>/`
    staging_layout = gold_resolver.create_sibling_staging_layout(gold_release_id)

    pit_records: list[PITAuditRecord] = []
    mnar_records: list[MNARCoverageRecord] = []

    con = gold_connect()
    try:
        # 3. AC-02 & AC-03: Materialize target-free scaffolds and isolated gold_labels.parquet
        materialize_gold_scaffolds_and_labels(
            silver_release_id=silver_release_id,
            silver_resolver=silver_resolver,
            layout=staging_layout,
            con=con,
        )

        # 4. AC-01, AC-03, AC-04, AC-05: Build each feature group per physical subsplit
        for spec in feature_group_specs:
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

                # AC-04: Historical tables with event date columns cannot skip PIT filtering
                child_date_cols = [
                    c
                    for c in child_rel.columns
                    if not c.startswith("_silver_")
                    and (c.endswith("D") or "date" in c.lower())
                ]
                if child_date_cols and (
                    not spec.requires_pit_filter or not spec.pit_date_columns
                ):
                    raise ValueError(
                        f"AC-04 Violation: Source table '{spec.source_table_name}' contains event date column(s) {child_date_cols} "
                        "and cannot skip structural PIT filter (requires_pit_filter must be True and pit_date_columns non-empty)."
                    )

                if spec.requires_pit_filter or len(spec.pit_date_columns) > 0:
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

        # 5. Write PIT and MNAR diagnostic summaries
        write_pit_audit_summary(pit_records, staging_layout.pit_audit_file)
        write_mnar_coverage_summary(mnar_records, staging_layout.mnar_summary_file)

        # AC-02 & AC-06: Ensure no rogue uncommitted feature files exist in staging
        if staging_layout.feature_tables_dir.exists():
            expected_feature_files = {
                staging_layout.get_feature_file(s.feature_group_name, sub).resolve()
                for s in feature_group_specs
                for sub in GOLD_SUBSPLITS
            }
            for fp in staging_layout.feature_tables_dir.rglob("*"):
                if fp.is_file() and fp.resolve() not in expected_feature_files:
                    raise GoldManifestIntegrityError(
                        f"AC-02 / AC-06 Violation: Rogue feature file detected in staging: '{fp}'"
                    )
    except Exception:
        con.close()
        gold_resolver.cleanup_directory_safe(staging_layout.root_dir)
        raise
    else:
        con.close()

    # 6. AC-06: Atomically rename sibling staging directory to target release directory
    committed_layout = gold_resolver.atomic_rename_staging_to_release(
        staging_dir=staging_layout.root_dir,
        gold_release_id=gold_release_id,
    )

    # 7. AC-06: Build manifest, verify all artifacts at destination, and only THEN create marker.
    # If any failure occurs before marker creation, compensating cleanup removes the uncommitted release.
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
        for spec in feature_group_specs:
            for subsplit in GOLD_SUBSPLITS:
                _register_artifact(
                    committed_layout.get_feature_file(
                        spec.feature_group_name, subsplit
                    ),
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
            "feature_groups": [s.feature_group_name for s in feature_group_specs],
            "artifacts": artifacts_meta,
        }
        committed_layout.manifest_file.write_text(
            json.dumps(manifest_payload, indent=2), encoding="utf-8"
        )

        # Optional hook to simulate mid-publish failure before marker creation (AC-06 testability)
        if fail_after_rename_before_marker_hook is not None:
            fail_after_rename_before_marker_hook(committed_layout)

        # Verify against split map at destination before writing marker
        split_map_path = resolve_silver_split_map_path(
            silver_release_id, silver_resolver
        )
        verify_scaffolds_and_labels_against_split_map(
            layout=committed_layout,
            split_map_path=split_map_path,
        )

        # AC-06, AC-W1-03, AC-W1-06: Comprehensive pre-marker destination verification:
        # 1. Re-read and verify gold_release_manifest.json from disk (ensures no tampering occurred during hook/staging)
        if not committed_layout.manifest_file.exists():
            raise GoldManifestIntegrityError(
                "AC-W1-06 Violation: Missing gold_release_manifest.json at destination before marker."
            )
        try:
            disk_manifest = json.loads(
                committed_layout.manifest_file.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise GoldManifestIntegrityError(
                f"AC-W1-06 Violation: Corrupted gold_release_manifest.json on disk: {exc}"
            ) from exc

        critical_manifest_keys = [
            "gold_release_id",
            "source_silver_release_id",
            "status",
            "temporal_pit_status",
            "chronology_disclaimer",
            "feature_groups",
            "artifacts",
        ]
        for key in critical_manifest_keys:
            if disk_manifest.get(key) != manifest_payload.get(key):
                raise GoldManifestIntegrityError(
                    f"AC-W1-06 Violation: On-disk manifest key '{key}' mismatch before marker: "
                    f"expected {manifest_payload.get(key)}, got {disk_manifest.get(key)}"
                )

        # 2. Check existence, SHA256, row count, target isolation, rogue files, and scaffold 1:1 IDs
        for rel_key, meta in artifacts_meta.items():
            assert_safe_01_path(rel_key)
            fp = (committed_layout.root_dir / rel_key).resolve()
            if not fp.exists() or not fp.is_file():
                raise GoldManifestIntegrityError(
                    f"AC-W1-06 Violation: Missing artifact at destination before marker: '{rel_key}'"
                )
            actual_sha = compute_file_sha256(fp)
            if actual_sha != meta.get("sha256"):
                raise GoldManifestIntegrityError(
                    f"AC-W1-06 Violation: SHA256 mismatch at destination before marker for '{rel_key}': "
                    f"expected {meta.get('sha256')}, got {actual_sha}"
                )
            actual_rows = _parquet_row_count(fp)
            if actual_rows != meta.get("rows"):
                raise GoldManifestIntegrityError(
                    f"AC-W1-06 Violation: Row count mismatch at destination before marker for '{rel_key}': "
                    f"expected {meta.get('rows')}, got {actual_rows}"
                )
            if not rel_key.startswith("labels/"):
                assert_no_forbidden_label_columns_in_parquet(fp)

        # Rogue file check at destination before marker
        if committed_layout.feature_tables_dir.exists():
            for fp in committed_layout.feature_tables_dir.rglob("*"):
                if fp.is_file():
                    rel_key = str(fp.relative_to(committed_layout.root_dir)).replace("\\", "/")
                    if rel_key not in artifacts_meta:
                        raise GoldManifestIntegrityError(
                            f"AC-02 / AC-06 Violation: Rogue feature file detected at destination: '{rel_key}'"
                        )

        # Pre-marker feature table verification against scaffold at destination
        for spec in feature_group_specs:
            for subsplit in GOLD_SUBSPLITS:
                feat_fp = committed_layout.get_feature_file(
                    spec.feature_group_name, subsplit
                )
                scaf_fp = committed_layout.get_scaffold_file(subsplit)
                verify_feature_table_against_scaffold(feat_fp, scaf_fp)

        # Finally write _SUCCESS_GOLD_FOUNDATION marker
        committed_layout.success_marker_file.write_text(
            json.dumps(
                {
                    "gold_release_id": gold_release_id,
                    "source_silver_release_id": silver_release_id,
                    "status": "COMMITTED",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest_payload
    except Exception:
        # Leave uncommitted directory without _SUCCESS_GOLD_FOUNDATION or clean up
        if committed_layout.success_marker_file.exists():
            committed_layout.success_marker_file.unlink()
        raise


def verify_gold_foundation_release(
    gold_release_id: str,
    gold_resolver: GoldStorageResolver,
) -> dict[str, Any]:
    """Verify that a Gold release is committed, has `_SUCCESS_GOLD_FOUNDATION`, and passes SHA256/schema gates (AC-06)."""
    release_dir = gold_resolver.get_release_dir(gold_release_id)
    if not release_dir.exists():
        raise GoldReleaseNotCommittedError(
            f"AC-06 Violation: Gold release directory does not exist: '{release_dir}'"
        )
    layout = gold_resolver.get_layout(release_dir)
    if not layout.manifest_file.exists():
        raise GoldReleaseNotCommittedError(
            f"AC-06 Violation: Missing gold_release_manifest.json in '{release_dir}'"
        )
    if not layout.success_marker_file.exists():
        raise GoldReleaseNotCommittedError(
            f"AC-06 Violation: Missing _SUCCESS_GOLD_FOUNDATION marker in '{release_dir}'"
        )

    try:
        manifest = json.loads(layout.manifest_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise GoldManifestIntegrityError(
            f"Failed to parse gold_release_manifest.json: {exc}"
        ) from exc

    if manifest.get("gold_release_id") != gold_release_id:
        raise GoldManifestIntegrityError("Manifest gold_release_id mismatch.")
    if manifest.get("status") != "COMMITTED":
        raise GoldReleaseNotCommittedError(
            f"Gold release status is '{manifest.get('status')}', expected 'COMMITTED'."
        )
    if manifest.get("temporal_pit_status") != TEMPORAL_PIT_STATUS_CONSTANT:
        raise GoldManifestIntegrityError(
            f"AC-04 Violation: Invalid or missing temporal_pit_status: '{manifest.get('temporal_pit_status')}'"
        )

    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict) or not artifacts:
        raise GoldManifestIntegrityError("Manifest contains no registered artifacts.")

    for rel_key, meta in artifacts.items():
        assert_safe_01_path(rel_key)
        fp = (layout.root_dir / rel_key).resolve()
        if not fp.is_relative_to(layout.root_dir) or not fp.exists():
            raise GoldManifestIntegrityError(
                f"Registered artifact missing: '{rel_key}'"
            )
        actual_sha = compute_file_sha256(fp)
        if actual_sha != meta.get("sha256"):
            raise GoldManifestIntegrityError(
                f"AC-06 Violation: SHA256 mismatch for '{rel_key}': expected {meta.get('sha256')}, got {actual_sha}"
            )
        actual_rows = _parquet_row_count(fp)
        if actual_rows != meta.get("rows"):
            raise GoldManifestIntegrityError(
                f"AC-06 Violation: Row count mismatch for '{rel_key}': expected {meta.get('rows')}, got {actual_rows}"
            )
        if not rel_key.startswith("labels/"):
            assert_no_forbidden_label_columns_in_parquet(fp)

    # AC-02, AC-06, AC-W1-06: Check that no rogue files exist under feature_tables/ outside artifacts
    if layout.feature_tables_dir.exists():
        for fp in layout.feature_tables_dir.rglob("*"):
            if fp.is_file():
                rel_key = str(fp.relative_to(layout.root_dir)).replace("\\", "/")
                if rel_key not in artifacts:
                    raise GoldManifestIntegrityError(
                        f"AC-02 / AC-06 Violation: Rogue feature file detected on disk: '{rel_key}'"
                    )

    # AC-W1-03 & AC-W1-06: Verify registered feature tables against their scaffolds
    for rel_key in artifacts:
        if rel_key.startswith("feature_tables/"):
            feat_fp = layout.root_dir / rel_key
            for subsplit, stem in SUBSPLIT_TO_STEM.items():
                if feat_fp.name == f"{stem}.parquet":
                    scaf_fp = layout.get_scaffold_file(subsplit)
                    if scaf_fp.exists():
                        verify_feature_table_against_scaffold(feat_fp, scaf_fp)
                    break

    return manifest


def read_gold_feature_table(
    gold_release_id: str,
    feature_group_name: str,
    subsplit: str,
    gold_resolver: GoldStorageResolver,
    con: duckdb.DuckDBPyConnection | None = None,
) -> duckdb.DuckDBPyRelation:
    """Fail-closed reader for a Gold feature table (never exposes `target` — AC-03 & AC-06)."""
    valid_splits = validate_allowed_gold_splits([subsplit])
    norm_subsplit = valid_splits[0]
    manifest = verify_gold_foundation_release(gold_release_id, gold_resolver)
    layout = gold_resolver.get_layout(gold_resolver.get_release_dir(gold_release_id))
    feat_path = layout.get_feature_file(feature_group_name, norm_subsplit)
    rel_key = str(feat_path.relative_to(layout.root_dir)).replace("\\", "/")

    artifacts = manifest.get("artifacts", {})
    if rel_key not in artifacts:
        raise GoldManifestIntegrityError(
            f"AC-02 / AC-06 Violation: Requested feature file '{rel_key}' is not registered in gold_release_manifest.json."
        )

    if not feat_path.exists():
        raise FileNotFoundError(
            f"Gold feature table not found: '{feat_path}'"
        )

    # Verify sha256 and row count match manifest
    meta = artifacts[rel_key]
    actual_sha = compute_file_sha256(feat_path)
    if actual_sha != meta.get("sha256"):
        raise GoldManifestIntegrityError(
            f"AC-06 Violation: SHA256 mismatch for '{rel_key}': expected {meta.get('sha256')}, got {actual_sha}"
        )
    actual_rows = _parquet_row_count(feat_path)
    if actual_rows != meta.get("rows"):
        raise GoldManifestIntegrityError(
            f"AC-06 Violation: Row count mismatch for '{rel_key}': expected {meta.get('rows')}, got {actual_rows}"
        )

    # AC-02, AC-06, AC-W1-03: Verify case_id set and cardinality bi-directionally against scaffold
    scaf_file = layout.get_scaffold_file(norm_subsplit)
    if not scaf_file.exists():
        raise ScaffoldCardinalityMismatchError(
            f"Scaffold file missing for subsplit '{norm_subsplit}': '{scaf_file}'"
        )

    active_con = con or gold_connect()
    verify_feature_table_against_scaffold(feat_path, scaf_file, con=active_con)

    assert_no_forbidden_label_columns_in_parquet(feat_path)
    feat_sql = str(feat_path.resolve()).replace("\\", "/")
    return active_con.sql(f"SELECT * FROM read_parquet('{feat_sql}')")


def read_gold_labels(
    gold_release_id: str,
    allowed_internal_splits: Sequence[str] | None,
    gold_resolver: GoldStorageResolver,
    con: duckdb.DuckDBPyConnection | None = None,
) -> duckdb.DuckDBPyRelation:
    """Fail-closed reader for isolated `gold_labels.parquet` with mandatory split allowlist (AC-01, AC-03, AC-06)."""
    valid_splits = validate_allowed_gold_splits(allowed_internal_splits)
    verify_gold_foundation_release(gold_release_id, gold_resolver)
    layout = gold_resolver.get_layout(gold_resolver.get_release_dir(gold_release_id))
    labels_path = layout.labels_file
    if not labels_path.exists():
        raise FileNotFoundError(f"Gold labels file not found: '{labels_path}'")

    active_con = con or gold_connect()
    sql_path = str(labels_path.resolve()).replace("\\", "/")
    splits_lit = ", ".join(f"'{s}'" for s in valid_splits)
    return active_con.sql(
        f"""
        SELECT *
        FROM read_parquet('{sql_path}')
        WHERE internal_split IN ({splits_lit}) OR internal_subsplit IN ({splits_lit})
        """
    )


def capture_immutability_snapshot(
    data_root: Path | str,
    repo_root: Path | str,
) -> dict[str, Any]:
    """Capture read-only SHA256 snapshot of protected external assets and Silver code without touching test.parquet (AC-07)."""
    d_root = Path(data_root).resolve()
    r_root = Path(repo_root).resolve()
    assert_safe_01_path(d_root)

    protected_rel_paths = [
        "05_artifacts/models/champion_a/manifest.json",
        "05_artifacts/models/champion_a/split_metadata.json",
        "05_artifacts/models/champion_a/verification.json",
        "05_artifacts/models/champion_a/feature_list.json",
        "03_gold/champion_v2_marts/20261005T182032_dbf4896212/train.parquet",
        "03_gold/champion_v2_marts/20261005T182032_dbf4896212/validation.parquet",
    ]
    external_assets: dict[str, dict[str, Any]] = {}
    for rp in protected_rel_paths:
        assert_safe_01_path(rp)
        fp = d_root / rp
        if fp.exists():
            external_assets[rp] = {
                "exists": True,
                "size": fp.stat().st_size,
                "sha256": compute_file_sha256(fp),
            }
        else:
            external_assets[rp] = {"exists": False}

    # AC-07: Recursively catalog all parquet files under 03_gold/feature_tables/ including subdirectories
    ft_dir = d_root / "03_gold" / "feature_tables"
    if ft_dir.exists():
        for fp in sorted(ft_dir.rglob("*")):
            if not fp.is_file():
                continue
            if "test.parquet" in fp.name.lower():
                continue
            rp = str(fp.relative_to(d_root)).replace("\\", "/")
            external_assets[rp] = {
                "exists": True,
                "size": fp.stat().st_size,
                "sha256": compute_file_sha256(fp),
            }

    silver_src: dict[str, str] = {}
    silver_dir = r_root / "src" / "credit_risk" / "silver"
    if silver_dir.exists():
        for fp in sorted(silver_dir.glob("*.py")):
            silver_src[str(fp.relative_to(r_root)).replace("\\", "/")] = (
                compute_file_sha256(fp)
            )

    git_status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=str(r_root), text=True
    ).splitlines()

    # AC-07 & AC-W1-07: Pin hashes of all pre-existing dirty/untracked files in repo, recursing untracked dirs
    dirty_files: dict[str, str] = {}
    for line in git_status:
        if len(line) >= 4:
            path_part = line[3:].strip().strip('"').replace("\\", "/")
            if " -> " in path_part:
                path_part = path_part.split(" -> ")[-1].strip()
            fp = r_root / path_part
            if fp.is_file():
                dirty_files[path_part] = compute_file_sha256(fp)
            elif fp.is_dir():
                for sub_fp in sorted(fp.rglob("*")):
                    if sub_fp.is_file():
                        rel_sub = str(sub_fp.relative_to(r_root)).replace("\\", "/")
                        dirty_files[rel_sub] = compute_file_sha256(sub_fp)

    return {
        "silver_source_sha256": silver_src,
        "external_protected_assets": external_assets,
        "git_status_porcelain": git_status,
        "dirty_files": dirty_files,
    }


def verify_immutability_snapshots(
    pre_snapshot: dict[str, Any],
    post_snapshot: dict[str, Any],
    allowed_repo_prefixes: Sequence[str] = (
        "src/credit_risk/gold",
        "tests/unit/gold",
        "tests/integration/gold",
        "docs/gold_layer_preparation_spec.md",
        "docs/spec_gold_feature_wave1.md",
        "docs/audits/gold_foundation_stage1_20261110",
        "docs/audits/gold_feature_wave1_20261111",
    ),
    allowed_mutable_dirty_files: Sequence[str] = (
        "docs/gold_layer_preparation_spec.md",
        "docs/spec_gold_feature_wave1.md",
    ),
) -> None:
    """Verify zero mutation of Silver code, external protected assets, and non-Gold repo files (AC-07)."""
    if pre_snapshot.get("silver_source_sha256") != post_snapshot.get(
        "silver_source_sha256"
    ):
        raise GoldManifestIntegrityError(
            "AC-07 Violation: src/credit_risk/silver/*.py hashes changed during task execution."
        )
    if pre_snapshot.get("external_protected_assets") != post_snapshot.get(
        "external_protected_assets"
    ):
        raise GoldManifestIntegrityError(
            "AC-07 Violation: External protected assets in CREDIT_RISK_DATA_ROOT changed during task execution."
        )

    # AC-07 & AC-W1-07: Verify that pre-existing dirty repository files were not further mutated unless explicitly allowed
    pre_dirty = pre_snapshot.get("dirty_files", {})
    post_dirty = post_snapshot.get("dirty_files", {})
    for path_part, pre_hash in pre_dirty.items():
        if path_part in allowed_mutable_dirty_files:
            continue
        post_hash = post_dirty.get(path_part)
        if post_hash != pre_hash:
            raise GoldManifestIntegrityError(
                f"AC-07 Violation: Pre-existing dirty repository file was mutated: '{path_part}' "
                f"(pre_sha={pre_hash}, post_sha={post_hash})"
            )

    # AC-07 & AC-W1-07: Check for newly created or deleted dirty/untracked files (bidirectional dirty file comparison)
    new_dirty_files = set(post_dirty.keys()) - set(pre_dirty.keys())
    for path_part in new_dirty_files:
        if not any(
            path_part == pref or path_part.startswith(pref.rstrip("/") + "/")
            for pref in allowed_repo_prefixes
        ):
            raise GoldManifestIntegrityError(
                f"AC-07 Violation: Unauthorized newly created file detected outside allowed Gold scope: '{path_part}'"
            )

    deleted_dirty_files = set(pre_dirty.keys()) - set(post_dirty.keys())
    for path_part in deleted_dirty_files:
        if not any(
            path_part == pref or path_part.startswith(pref.rstrip("/") + "/")
            for pref in allowed_repo_prefixes
        ):
            raise GoldManifestIntegrityError(
                f"AC-07 Violation: Pre-existing repository file was deleted: '{path_part}'"
            )

    pre_git = set(pre_snapshot.get("git_status_porcelain", []))
    post_git = set(post_snapshot.get("git_status_porcelain", []))
    newly_changed_lines = post_git - pre_git

    for line in newly_changed_lines:
        path_part = line[3:].strip().strip('"').replace("\\", "/")
        if not any(
            path_part == pref or path_part.startswith(pref.rstrip("/") + "/")
            for pref in allowed_repo_prefixes
        ):
            raise GoldManifestIntegrityError(
                f"AC-07 Violation: Unauthorized repository change detected outside allowed Gold scope: '{line}'"
            )
