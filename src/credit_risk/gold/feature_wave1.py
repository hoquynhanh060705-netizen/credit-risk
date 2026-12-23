"""Gold Feature Wave 1 Implementation (SPEC-GOLD-FEATURE-WAVE1 Revision 2).

Implements D01 (applprev_1) feature group under strict:
- AC-W1-01: Silver upstream gate and split allowlist
- AC-W1-02: Zero target/target_amount columns in feature tables
- AC-W1-03: 1:1 bi-directional case_id conservation with scaffolds
- AC-W1-04: Structural PIT filtering via creationdate_885D < date_decision (same-day T0 rows excluded)
- AC-W1-05: 4-state MNAR mathematical contracts
- AC-W1-06: Sibling staging atomic publication and manifest alignment
- AC-W1-07: Immutability of protected external assets and Silver code
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import duckdb

from credit_risk.gold.aggregator import aggregate_child_to_gold_scaffold
from credit_risk.gold.contracts import (
    PITMode,
    GoldFeatureGroupSpec,
    validate_allowed_gold_splits,
)
from credit_risk.gold.lifecycle import (
    publish_gold_foundation_release,
    read_gold_feature_table,
)
from credit_risk.gold.pit_filter import apply_structural_pit_filter
from credit_risk.gold.scaffold import read_silver_for_gold
from credit_risk.gold.storage import GoldStorageResolver
from credit_risk.silver.storage import SilverStorageResolver

# Mandatory D01 numeric columns per SPEC-GOLD-FEATURE-WAVE1
D01_NUMERIC_COLUMNS: tuple[str, ...] = (
    "annuity_853A",
    "credamount_590A",
    "currdebt_94A",
    "actualdpd_943P",
)

# Mandatory D01 PIT date column per SPEC-GOLD-FEATURE-WAVE1
D01_PIT_DATE_COLUMNS: tuple[str, ...] = ("creationdate_885D",)


def get_wave1_feature_specs() -> list[GoldFeatureGroupSpec]:
    """Return the frozen GoldFeatureGroupSpec for Wave 1 (D01 applprev_1).

    Note: D02 (credit_bureau_a_1) is intentionally excluded per Gate 0 finding
    (semantic conflict on dateofcredstart_181D and PIT decision F06 on dpdmax_139P).
    """
    return [
        GoldFeatureGroupSpec(
            feature_group_name="d01_applprev",
            source_table_name="applprev_1",
            numeric_columns=D01_NUMERIC_COLUMNS,
            pit_date_columns=D01_PIT_DATE_COLUMNS,
            requires_pit_filter=True,
            pit_mode=PITMode.FILTER_INVALID_AND_POST_DECISION,
            column_prefix="d01_applprev",
        )
    ]


def publish_gold_wave1_release(
    gold_release_id: str,
    silver_release_id: str,
    gold_resolver: GoldStorageResolver,
    silver_resolver: SilverStorageResolver,
    allowed_internal_splits: Sequence[str] = ("TRAIN_FIT", "TRAIN_STOP", "VALIDATION"),
) -> None:
    """Execute end-to-end atomic publication of Gold Wave 1 release."""
    validate_allowed_gold_splits(allowed_internal_splits)
    specs = get_wave1_feature_specs()
    publish_gold_foundation_release(
        gold_release_id=gold_release_id,
        silver_release_id=silver_release_id,
        gold_resolver=gold_resolver,
        silver_resolver=silver_resolver,
        feature_group_specs=specs,
    )


def build_d01_applprev_table(
    scaffold_parquet_path: Path | str,
    silver_release_id: str,
    subsplit: str,
    silver_resolver: SilverStorageResolver,
    output_parquet_path: Path | str,
    con: duckdb.DuckDBPyConnection,
    allowed_splits_override: frozenset[str] | None = None,
) -> None:
    """D01 for one scaffold: the same read -> structural PIT filter -> aggregate steps as the release publisher's loop."""
    spec = get_wave1_feature_specs()[0]
    child_rel = read_silver_for_gold(
        table_name=spec.source_table_name,
        silver_release_id=silver_release_id,
        allowed_internal_splits=[subsplit],
        silver_resolver=silver_resolver,
        con=con,
        allowed_splits_override=allowed_splits_override,
    )
    child_rel, _ = apply_structural_pit_filter(
        child_rel=child_rel,
        scaffold_parquet_path=scaffold_parquet_path,
        pit_date_columns=spec.pit_date_columns,
        con=con,
        feature_group_name=spec.feature_group_name,
        source_table_name=spec.source_table_name,
        subsplit=subsplit,
        pit_mode=spec.pit_mode,
    )
    aggregate_child_to_gold_scaffold(
        spec=spec,
        child_rel=child_rel,
        scaffold_parquet_path=scaffold_parquet_path,
        output_parquet_path=output_parquet_path,
        con=con,
        subsplit=subsplit,
    )


def read_d01_applprev_features(
    gold_release_id: str,
    subsplit: str,
    gold_resolver: GoldStorageResolver,
    con: duckdb.DuckDBPyConnection | None = None,
) -> duckdb.DuckDBPyRelation:
    """Fail-closed reader for published Wave 1 d01_applprev features."""
    return read_gold_feature_table(
        gold_release_id=gold_release_id,
        feature_group_name="d01_applprev",
        subsplit=subsplit,
        gold_resolver=gold_resolver,
        con=con,
    )
