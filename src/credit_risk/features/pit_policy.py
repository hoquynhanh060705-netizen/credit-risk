"""4-Tier Source-Level PIT Policy Matrix, field/feature overrides, and DuckDB semantic PIT filters (P1.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import uuid

import duckdb

from credit_risk.gold.feature_contract import PITStatus
from credit_risk.silver.contracts import get_all_table_contracts


class PITMechanism(str, Enum):
    """Four point-in-time enforcement tiers across all 17 Home Credit 2024 source tables."""

    STRICT_EVENT_LT_T0 = "STRICT_EVENT_LT_T0"
    MONTH_INT_LT_M0 = "MONTH_INT_LT_M0"
    SLOT_REPAY_AND_CHILD_LT_T0 = "SLOT_REPAY_AND_CHILD_LT_T0"
    STATIC_NO_TIME_ANCHOR = "STATIC_NO_TIME_ANCHOR"


class AvailabilityTimeStatus(str, Enum):
    """Explicit distinction between event time and data availability time at T0."""

    DECLARED_AT_T0 = "DECLARED_AT_T0"
    EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN = "EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN"
    MONTH_GRANULARITY_ONLY = "MONTH_GRANULARITY_ONLY"
    EXTINCT_SOURCE = "EXTINCT_SOURCE"
    SNAPSHOT_AFTER_T0_OBSERVED = "SNAPSHOT_AFTER_T0_OBSERVED"
    AVAILABILITY_UNKNOWN = "AVAILABILITY_UNKNOWN"


class NullDatePolicy(str, Enum):
    """Explicit policy for missing/unparseable event dates in time-controlled sources."""

    EXCLUDE = "EXCLUDE"
    KEEP = "KEEP"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class FieldPITOverride:
    """Field, group, or representation-level exception to a table's default PIT policy."""

    target_scope: str
    mechanism: PITMechanism
    event_time_columns: tuple[str, ...]
    null_date_policy: NullDatePolicy
    availability_status: AvailabilityTimeStatus
    pit_status: PITStatus
    cautions: tuple[str, ...] = ()
    hard_blocked: bool = False
    mask_columns_on_post_t0: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class SourcePITPolicy:
    """Declarative PIT policy for a single Home Credit 2024 source table."""

    table_name: str
    depth: int
    grain: tuple[str, ...]
    default_mechanism: PITMechanism
    event_time_columns: tuple[str, ...]
    availability_time_columns: tuple[str, ...]
    availability_status: AvailabilityTimeStatus
    null_date_policy: NullDatePolicy
    default_pit_status: PITStatus
    cautions: tuple[str, ...] = ()
    hard_blocked: bool = False
    repayment_columns: tuple[str, ...] = ()
    month_year_pairs: tuple[tuple[str, str], ...] = ()
    parent_slot_table: str | None = None
    field_overrides: tuple[FieldPITOverride, ...] = ()
    evidence: str = ""


SOURCE_PIT_POLICIES: dict[str, SourcePITPolicy] = {
    "base": SourcePITPolicy(
        table_name="base",
        depth=0,
        grain=("case_id",),
        default_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
        event_time_columns=("date_decision", "MONTH"),
        availability_time_columns=("date_decision",),
        availability_status=AvailabilityTimeStatus.DECLARED_AT_T0,
        null_date_policy=NullDatePolicy.NOT_APPLICABLE,
        default_pit_status=PITStatus.AVAILABLE_BY_SEMANTICS,
        cautions=(),
        evidence="decision_anchor:case_id_T0",
    ),
    "static_0": SourcePITPolicy(
        table_name="static_0",
        depth=0,
        grain=("case_id",),
        default_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
        event_time_columns=(),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED,
        null_date_policy=NullDatePolicy.NOT_APPLICABLE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("AVAILABILITY_UNKNOWN", "SNAPSHOT_AFTER_T0_OBSERVED"),
        field_overrides=(
            FieldPITOverride(
                target_scope="CONFIRMED4",
                mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
                event_time_columns=(),
                null_date_policy=NullDatePolicy.NOT_APPLICABLE,
                availability_status=AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("CONFIRMED_LEAKAGE", "HARD_BLOCKED"),
                hard_blocked=True,
                notes="Proven post-T0 aggregate leakage in Home Credit 2024 static_0.",
            ),
            FieldPITOverride(
                target_scope="UNRESOLVED18",
                mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
                event_time_columns=(),
                null_date_policy=NullDatePolicy.NOT_APPLICABLE,
                availability_status=AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("AVAILABILITY_UNKNOWN", "SNAPSHOT_AFTER_T0_OBSERVED"),
                notes="Excluded from strict comp_106 profile due to unresolved post-T0 snapshot semantics.",
            ),
            FieldPITOverride(
                target_scope="D07_AVAIL_COLS",
                mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
                event_time_columns=(),
                null_date_policy=NullDatePolicy.NOT_APPLICABLE,
                availability_status=AvailabilityTimeStatus.DECLARED_AT_T0,
                pit_status=PITStatus.AVAILABLE_BY_SEMANTICS,
                cautions=(),
                notes="Product/application-type flags settled at application initiation (audit:R-P0-02).",
            ),
        ),
        evidence="audit:D07+PIT1_Completion",
    ),
    "static_cb_0": SourcePITPolicy(
        table_name="static_cb_0",
        depth=0,
        grain=("case_id",),
        default_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
        event_time_columns=(),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED,
        null_date_policy=NullDatePolicy.NOT_APPLICABLE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("AVAILABILITY_UNKNOWN", "SNAPSHOT_AFTER_T0_OBSERVED"),
        field_overrides=(
            FieldPITOverride(
                target_scope="d02_bureau_summary",
                mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
                event_time_columns=("responsedate_1012D", "assignmentdate_238D"),
                null_date_policy=NullDatePolicy.NOT_APPLICABLE,
                availability_status=AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("AVAILABILITY_UNKNOWN", "R_P0_02_UNRESOLVED"),
                notes="Wide summary table lacks verified row-level PIT reconstruction in Gold profiles.",
            ),
        ),
        evidence="audit:D02+feature_contract",
    ),
    "person_1": SourcePITPolicy(
        table_name="person_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
        event_time_columns=(),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.NOT_APPLICABLE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("AVAILABILITY_UNKNOWN",),
        field_overrides=(
            FieldPITOverride(
                target_scope="D03_applicant_profile",
                mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
                event_time_columns=("birth_259D",),
                null_date_policy=NullDatePolicy.NOT_APPLICABLE,
                availability_status=AvailabilityTimeStatus.DECLARED_AT_T0,
                pit_status=PITStatus.AVAILABLE_BY_SEMANTICS,
                cautions=(),
                notes="Applicant core demographics at T0 (num_group1 = 0), excluding unverified maininc_215A/housetype.",
            ),
            FieldPITOverride(
                target_scope="housing_type",
                mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
                event_time_columns=(),
                null_date_policy=NullDatePolicy.NOT_APPLICABLE,
                availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("AVAILABILITY_UNKNOWN", "REMOVED_IN_PIT1_COMPLETION"),
                notes="Excluded in pit1_comp_124.",
            ),
        ),
        evidence="audit:D03+D06",
    ),
    "person_2": SourcePITPolicy(
        table_name="person_2",
        depth=2,
        grain=("case_id", "num_group1", "num_group2"),
        default_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
        event_time_columns=(),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.NOT_APPLICABLE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("AVAILABILITY_UNKNOWN", "UNUSED_IN_CURRENT_PROFILES"),
        evidence="silver:contracts:person_2",
    ),
    "other_1": SourcePITPolicy(
        table_name="other_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
        event_time_columns=(),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.NOT_APPLICABLE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("NO_TIME_ANCHOR", "UNUSED_IN_CURRENT_PROFILES"),
        evidence="silver:contracts:other_1",
    ),
    "applprev_2": SourcePITPolicy(
        table_name="applprev_2",
        depth=2,
        grain=("case_id", "num_group1", "num_group2"),
        default_mechanism=PITMechanism.STATIC_NO_TIME_ANCHOR,
        event_time_columns=(),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.NOT_APPLICABLE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("NO_TIME_ANCHOR", "UNUSED_IN_CURRENT_PROFILES"),
        evidence="silver:contracts:applprev_2",
    ),
    "applprev_1": SourcePITPolicy(
        table_name="applprev_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("creationdate_885D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
        repayment_columns=("dtlastpmtallstes_3545839D", "dtlastpmt_581D"),
        cautions=("EVENT_TIME_ONLY_NO_AVAILABILITY_TS",),
        field_overrides=(
            FieldPITOverride(
                target_scope="sequence_e06",
                mechanism=PITMechanism.STRICT_EVENT_LT_T0,
                event_time_columns=("creationdate_885D",),
                null_date_policy=NullDatePolicy.EXCLUDE,
                availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
                cautions=("POST_T0_BALANCE_MASKED", "CLOSURE_STATUS_UNVERIFIED"),
                mask_columns_on_post_t0=("currdebt_94A", "actualdpd_943P"),
                notes="Sequence E06 masks post-T0 payment debt/DPD and drops unverified closure state.",
            ),
        ),
        evidence="audit:D01+sequence_e06_e07",
    ),
    "credit_bureau_b_1": SourcePITPolicy(
        table_name="credit_bureau_b_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("contractdate_551D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
        cautions=("EVENT_TIME_ONLY_NO_AVAILABILITY_TS",),
        field_overrides=(
            FieldPITOverride(
                target_scope="legacy_d04_null_kept",
                mechanism=PITMechanism.STRICT_EVENT_LT_T0,
                event_time_columns=("contractdate_551D",),
                null_date_policy=NullDatePolicy.KEEP,
                availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("NULL_DATE_KEPT",),
                notes="Legacy pit1_126 allowed NULL contractdate_551D; removed in pit1_comp_124.",
            ),
        ),
        evidence="code:src/credit_risk/gold/pit1_completion.py",
    ),
    "credit_bureau_a_1": SourcePITPolicy(
        table_name="credit_bureau_a_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("dateofcredstart_739D", "dateofcredstart_181D"),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
        repayment_columns=("dateofrealrepmt_138D",),
        cautions=("EVENT_TIME_ONLY_NO_AVAILABILITY_TS",),
        field_overrides=(
            FieldPITOverride(
                target_scope="legacy_d05_null_kept",
                mechanism=PITMechanism.STRICT_EVENT_LT_T0,
                event_time_columns=("dateofcredstart_739D", "dateofcredstart_181D"),
                null_date_policy=NullDatePolicy.KEEP,
                availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("NULL_DATE_KEPT",),
                notes="Legacy pit1_126 kept NULL contract start dates; pit1_comp_124 enforces NULL_EXCLUDED.",
            ),
            FieldPITOverride(
                target_scope="e08_nodes",
                mechanism=PITMechanism.SLOT_REPAY_AND_CHILD_LT_T0,
                event_time_columns=("dateofcredstart_739D", "dateofcredstart_181D", "dateofrealrepmt_138D"),
                null_date_policy=NullDatePolicy.KEEP,
                availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
                cautions=("SLOT_REPAY_DROPS_SLOT_AND_D2_CHILDREN",),
                notes="E08 closed slot with c_rep >= T0 or c_start >= T0 drops both D1 slot and D2 children.",
            ),
        ),
        evidence="code:src/credit_risk/gold/pit1_completion.py+hetero_gnn_e08.py",
    ),
    "credit_bureau_a_2": SourcePITPolicy(
        table_name="credit_bureau_a_2",
        depth=2,
        grain=("case_id", "num_group1", "num_group2"),
        default_mechanism=PITMechanism.MONTH_INT_LT_M0,
        event_time_columns=("pmts_year_1139T", "pmts_month_158T", "pmts_year_507T", "pmts_month_706T"),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.MONTH_GRANULARITY_ONLY,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
        month_year_pairs=(("pmts_year_1139T", "pmts_month_158T"), ("pmts_year_507T", "pmts_month_706T")),
        parent_slot_table="credit_bureau_a_1",
        cautions=("MONTH_RESOLUTION_ONLY",),
        field_overrides=(
            FieldPITOverride(
                target_scope="e08_d2_children",
                mechanism=PITMechanism.SLOT_REPAY_AND_CHILD_LT_T0,
                event_time_columns=("pmts_year_1139T", "pmts_month_158T", "pmts_year_507T", "pmts_month_706T"),
                null_date_policy=NullDatePolicy.EXCLUDE,
                availability_status=AvailabilityTimeStatus.MONTH_GRANULARITY_ONLY,
                pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
                cautions=("MONTH_RESOLUTION_ONLY", "DROPPED_WHEN_PARENT_SLOT_REPAY_GE_T0"),
                notes="Children inherit parent closed-slot drop when parent c_rep >= T0 or c_start >= T0.",
            ),
        ),
        evidence="code:src/credit_risk/models/bureau_depth2_p2_e09.py+hetero_gnn_e08.py",
    ),
    "credit_bureau_b_2": SourcePITPolicy(
        table_name="credit_bureau_b_2",
        depth=2,
        grain=("case_id", "num_group1", "num_group2"),
        default_mechanism=PITMechanism.MONTH_INT_LT_M0,
        event_time_columns=("pmts_date_1107D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.MONTH_GRANULARITY_ONLY,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
        parent_slot_table="credit_bureau_b_1",
        cautions=("MONTH_RESOLUTION_ONLY",),
        evidence="code:src/credit_risk/models/bureau_depth2_p2_e09.py",
    ),
    "debitcard_1": SourcePITPolicy(
        table_name="debitcard_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("openingdate_857D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
        cautions=("EVENT_TIME_ONLY_NO_AVAILABILITY_TS",),
        field_overrides=(
            FieldPITOverride(
                target_scope="legacy_d08_null_kept",
                mechanism=PITMechanism.STRICT_EVENT_LT_T0,
                event_time_columns=("openingdate_857D",),
                null_date_policy=NullDatePolicy.KEEP,
                availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("NULL_DATE_KEPT",),
                notes="Legacy pit1_126 retained NULL openingdate_857D; pit1_comp_124 excludes NULL.",
            ),
        ),
        evidence="code:src/credit_risk/gold/pit1_completion.py",
    ),
    "deposit_1": SourcePITPolicy(
        table_name="deposit_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("openingdate_313D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.RECONSTRUCTED_EVENT_LT_T0,
        cautions=("EVENT_TIME_ONLY_NO_AVAILABILITY_TS",),
        field_overrides=(
            FieldPITOverride(
                target_scope="legacy_d08_null_kept",
                mechanism=PITMechanism.STRICT_EVENT_LT_T0,
                event_time_columns=("openingdate_313D",),
                null_date_policy=NullDatePolicy.KEEP,
                availability_status=AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("NULL_DATE_KEPT",),
                notes="Legacy pit1_126 retained NULL openingdate_313D; pit1_comp_124 excludes NULL.",
            ),
            FieldPITOverride(
                target_scope="ratio_avg_balance_to_annuity",
                mechanism=PITMechanism.STRICT_EVENT_LT_T0,
                event_time_columns=("openingdate_313D",),
                null_date_policy=NullDatePolicy.EXCLUDE,
                availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
                pit_status=PITStatus.UNVERIFIED,
                cautions=("SNAPSHOT_UNKNOWN", "DERIVED_UNVERIFIED"),
                notes="Explicitly marked UNVERIFIED in pit1_completion.py despite passing openingdate_313D filter.",
            ),
        ),
        evidence="code:src/credit_risk/gold/pit1_completion.py",
    ),
    "tax_registry_a_1": SourcePITPolicy(
        table_name="tax_registry_a_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("recorddate_4527225D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("HARD_BLOCKED_IN_TAX5",),
        hard_blocked=True,
        evidence="governance:BLOCKED_SOURCES:TAX5",
    ),
    "tax_registry_b_1": SourcePITPolicy(
        table_name="tax_registry_b_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("deductiondate_4917603D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("HARD_BLOCKED_IN_TAX5",),
        hard_blocked=True,
        evidence="governance:BLOCKED_SOURCES:TAX5",
    ),
    "tax_registry_c_1": SourcePITPolicy(
        table_name="tax_registry_c_1",
        depth=1,
        grain=("case_id", "num_group1"),
        default_mechanism=PITMechanism.STRICT_EVENT_LT_T0,
        event_time_columns=("processingdate_168D",),
        availability_time_columns=(),
        availability_status=AvailabilityTimeStatus.EXTINCT_SOURCE,
        null_date_policy=NullDatePolicy.EXCLUDE,
        default_pit_status=PITStatus.UNVERIFIED,
        cautions=("TIME_EXTINCT", "HARD_BLOCKED_IN_TAX5"),
        hard_blocked=True,
        evidence="governance:BLOCKED_SOURCES:TAX5:time_extinct_2019_10",
    ),
}


def validate_all_sources_covered() -> tuple[str, ...]:
    """Verify SOURCE_PIT_POLICIES covers every table in Silver table contracts (17/17)."""
    expected = set(get_all_table_contracts())
    declared = set(SOURCE_PIT_POLICIES)
    if expected != declared:
        missing = sorted(expected - declared)
        extra = sorted(declared - expected)
        raise ValueError(f"Source PIT policy inventory mismatch: missing={missing}, extra={extra}")
    return tuple(sorted(declared))


def get_source_pit_policy(table_name: str, override_scope: str | None = None) -> SourcePITPolicy:
    """Return SourcePITPolicy (applying a named FieldPITOverride if requested)."""
    key = table_name.strip().lower()
    if key not in SOURCE_PIT_POLICIES:
        raise KeyError(f"Unknown source table '{table_name}' in PIT policy matrix.")
    policy = SOURCE_PIT_POLICIES[key]
    if override_scope is None:
        return policy
    matches = [ov for ov in policy.field_overrides if ov.target_scope == override_scope]
    if not matches:
        raise KeyError(f"No FieldPITOverride named '{override_scope}' on '{key}'.")
    ov = matches[0]
    return SourcePITPolicy(
        table_name=policy.table_name,
        depth=policy.depth,
        grain=policy.grain,
        default_mechanism=ov.mechanism,
        event_time_columns=ov.event_time_columns,
        availability_time_columns=policy.availability_time_columns,
        availability_status=ov.availability_status,
        null_date_policy=ov.null_date_policy,
        default_pit_status=ov.pit_status,
        cautions=ov.cautions,
        hard_blocked=ov.hard_blocked or policy.hard_blocked,
        repayment_columns=policy.repayment_columns,
        month_year_pairs=policy.month_year_pairs,
        parent_slot_table=policy.parent_slot_table,
        field_overrides=policy.field_overrides,
        evidence=f"{policy.evidence}|{ov.target_scope}",
    )


def strict_event_lt_t0_sql(
    event_col: str,
    t0_col: str = "t0_date",
    *,
    null_policy: NullDatePolicy = NullDatePolicy.EXCLUDE,
    alias: str = "c",
    t0_alias: str = "s",
) -> str:
    """Build DuckDB SQL predicate for strict `< T0` event filtering."""
    ev_raw = f'{alias}."{event_col}"'
    ev_date = f"TRY_CAST(CAST({ev_raw} AS VARCHAR) AS DATE)"
    t0_date = f"TRY_CAST(CAST({t0_alias}.\"{t0_col}\" AS VARCHAR) AS DATE)"
    strict_pred = f"({ev_raw} IS NOT NULL AND {ev_date} IS NOT NULL AND {ev_date} < {t0_date})"
    if null_policy == NullDatePolicy.KEEP:
        return f"({ev_raw} IS NULL OR {strict_pred})"
    if null_policy == NullDatePolicy.EXCLUDE:
        return strict_pred
    raise ValueError(f"strict_event_lt_t0_sql does not support null_policy={null_policy.value}")


def month_int_lt_m0_sql(
    year_col: str,
    month_col: str,
    t0_col: str = "t0_date",
    *,
    alias: str = "c",
    t0_alias: str = "s",
) -> str:
    """Build DuckDB SQL predicate for depth-2 month-resolution `(year*12 + month) < (YEAR(T0)*12 + MONTH(T0))`."""
    y = f'TRY_CAST({alias}."{year_col}" AS BIGINT)'
    m = f'TRY_CAST({alias}."{month_col}" AS BIGINT)'
    t0_date = f"TRY_CAST(CAST({t0_alias}.\"{t0_col}\" AS VARCHAR) AS DATE)"
    m0 = f"(EXTRACT(YEAR FROM {t0_date})::BIGINT * 12 + EXTRACT(MONTH FROM {t0_date})::BIGINT)"
    return f"({y} IS NOT NULL AND {m} IS NOT NULL AND {m} BETWEEN 1 AND 12 AND ({y} * 12 + {m}) < {m0})"


def date_month_lt_m0_sql(
    date_col: str,
    t0_col: str = "t0_date",
    *,
    alias: str = "c",
    t0_alias: str = "s",
) -> str:
    """Build DuckDB SQL predicate converting a date column to month integer strictly prior to decision month."""
    d = f"TRY_CAST(CAST({alias}.\"{date_col}\" AS VARCHAR) AS DATE)"
    t0_date = f"TRY_CAST(CAST({t0_alias}.\"{t0_col}\" AS VARCHAR) AS DATE)"
    dm = f"(EXTRACT(YEAR FROM {d})::BIGINT * 12 + EXTRACT(MONTH FROM {d})::BIGINT)"
    m0 = f"(EXTRACT(YEAR FROM {t0_date})::BIGINT * 12 + EXTRACT(MONTH FROM {t0_date})::BIGINT)"
    return f"({d} IS NOT NULL AND {dm} < {m0})"


def bureau_a1_slot_predicates(
    t0_col: str = "t0_date",
    *,
    null_policy: NullDatePolicy = NullDatePolicy.EXCLUDE,
    alias: str = "c",
    t0_alias: str = "s",
) -> tuple[str, str]:
    """Return independent (act_ok, cls_ok) SQL predicates for dual-slot credit_bureau_a_1 rows."""
    t0 = f"TRY_CAST(CAST({t0_alias}.\"{t0_col}\" AS VARCHAR) AS DATE)"
    a_start = f'TRY_CAST(CAST({alias}."dateofcredstart_739D" AS VARCHAR) AS DATE)'
    c_start = f'TRY_CAST(CAST({alias}."dateofcredstart_181D" AS VARCHAR) AS DATE)'
    c_rep = f'TRY_CAST(CAST({alias}."dateofrealrepmt_138D" AS VARCHAR) AS DATE)'
    if null_policy == NullDatePolicy.EXCLUDE:
        act_ok = f'({alias}."dateofcredstart_739D" IS NOT NULL AND {a_start} IS NOT NULL AND {a_start} < {t0})'
        cls_ok = (
            f'({alias}."dateofcredstart_181D" IS NOT NULL AND {c_start} IS NOT NULL AND {c_start} < {t0}) '
            f'AND ({alias}."dateofrealrepmt_138D" IS NOT NULL AND {c_rep} IS NOT NULL AND {c_rep} < {t0})'
        )
        return f"COALESCE({act_ok}, FALSE)", f"COALESCE({cls_ok}, FALSE)"
    if null_policy == NullDatePolicy.KEEP:
        act_ok = f'({alias}."dateofcredstart_739D" IS NULL OR ({a_start} IS NOT NULL AND {a_start} < {t0}))'
        cls_ok = (
            f'({alias}."dateofcredstart_181D" IS NULL OR ({c_start} IS NOT NULL AND {c_start} < {t0})) '
            f'AND ({alias}."dateofrealrepmt_138D" IS NULL OR ({c_rep} IS NOT NULL AND {c_rep} < {t0}))'
        )
        return f"COALESCE({act_ok}, FALSE)", f"COALESCE({cls_ok}, FALSE)"
    raise ValueError(f"bureau_a1_slot_predicates does not support null_policy={null_policy.value}")


def bureau_a1_closed_present_predicate(
    t0_col: str = "t0_date",
    *,
    null_policy: NullDatePolicy = NullDatePolicy.EXCLUDE,
    alias: str = "c",
    t0_alias: str = "s",
) -> str:
    """Return closed-slot presence predicate (`dateofcredstart_181D < T0`) matching Gold `_d05_predicates`."""
    t0 = f"TRY_CAST(CAST({t0_alias}.\"{t0_col}\" AS VARCHAR) AS DATE)"
    c_start = f'TRY_CAST(CAST({alias}."dateofcredstart_181D" AS VARCHAR) AS DATE)'
    if null_policy == NullDatePolicy.EXCLUDE:
        pred = f'({alias}."dateofcredstart_181D" IS NOT NULL AND {c_start} IS NOT NULL AND {c_start} < {t0})'
        return f"COALESCE({pred}, FALSE)"
    if null_policy == NullDatePolicy.KEEP:
        pred = f'({alias}."dateofcredstart_181D" IS NULL OR ({c_start} IS NOT NULL AND {c_start} < {t0}))'
        return f"COALESCE({pred}, FALSE)"
    raise ValueError(f"bureau_a1_closed_present_predicate does not support null_policy={null_policy.value}")


def bureau_a2_slot_predicates(
    t0_col: str = "t0_date",
    *,
    alias: str = "c",
    t0_alias: str = "s",
) -> tuple[str, str]:
    """Return independent (act_ok, cls_ok) month-resolution SQL predicates for credit_bureau_a_2."""
    act_ok = month_int_lt_m0_sql("pmts_year_1139T", "pmts_month_158T", t0_col=t0_col, alias=alias, t0_alias=t0_alias)
    cls_ok = month_int_lt_m0_sql("pmts_year_507T", "pmts_month_706T", t0_col=t0_col, alias=alias, t0_alias=t0_alias)
    return f"COALESCE({act_ok}, FALSE)", f"COALESCE({cls_ok}, FALSE)"


def filter_relation_by_pit(
    con: duckdb.DuckDBPyConnection,
    *,
    table_name: str,
    relation_name: str,
    base_relation_name: str,
    t0_col: str = "date_decision",
    override_scope: str | None = None,
    parent_slot_relation: str | None = None,
    output_view: str | None = None,
) -> str:
    """Apply the declarative SourcePITPolicy to a DuckDB child relation and return the filtered TEMP VIEW name.

    For dual-slot Bureau A tables (`credit_bureau_a_1`, `credit_bureau_a_2`), appends independent boolean
    `act_ok` and `cls_ok` columns and retains rows where `(act_ok OR cls_ok)`, preventing both post-T0 closed-slot
    leakage (BLK-P12-01) and accidental deletion of valid active slots (MAJ-P12-01).
    """
    policy = get_source_pit_policy(table_name, override_scope=override_scope)
    if policy.hard_blocked:
        raise PermissionError(f"Source '{policy.table_name}' is HARD_BLOCKED in PIT policy matrix ({policy.cautions}).")

    target_view = output_view or f"_pit_{policy.table_name}_{uuid.uuid4().hex[:8]}"
    base_t0 = f"_pit_base_{uuid.uuid4().hex[:8]}"
    con.execute(
        f'CREATE OR REPLACE TEMP VIEW {base_t0} AS '
        f'SELECT case_id, TRY_CAST(CAST("{t0_col}" AS VARCHAR) AS DATE) AS t0_date FROM {base_relation_name}'
    )
    bad_t0 = int(con.execute(f"SELECT COUNT(*) FROM {base_t0} WHERE t0_date IS NULL").fetchone()[0])
    if bad_t0 > 0:
        raise ValueError(f"Base anchor '{base_relation_name}' has {bad_t0} NULL/unparseable T0 dates.")

    mech = policy.default_mechanism
    if mech == PITMechanism.STATIC_NO_TIME_ANCHOR:
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
            f"SELECT c.* FROM {relation_name} c INNER JOIN {base_t0} s ON c.case_id = s.case_id"
        )
        return target_view

    # Dual-slot Bureau A tables always emit independent per-slot (act_ok, cls_ok) flags.
    if policy.table_name == "credit_bureau_a_1":
        act_ok, cls_ok = bureau_a1_slot_predicates(t0_col="t0_date", null_policy=policy.null_date_policy)
        cls_present = bureau_a1_closed_present_predicate(t0_col="t0_date", null_policy=policy.null_date_policy)
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
            f"SELECT c.*, ({act_ok}) AS act_ok, ({cls_ok}) AS cls_ok, ({cls_present}) AS cls_present "
            f"FROM {relation_name} c INNER JOIN {base_t0} s ON c.case_id = s.case_id "
            f"WHERE ({act_ok}) OR ({cls_present})"
        )
        return target_view

    if policy.table_name == "credit_bureau_a_2":
        act_m, cls_m = bureau_a2_slot_predicates(t0_col="t0_date")
        if mech == PITMechanism.SLOT_REPAY_AND_CHILD_LT_T0:
            if parent_slot_relation is None:
                raise ValueError("credit_bureau_a_2 under SLOT_REPAY_AND_CHILD_LT_T0 requires parent_slot_relation (D1).")
            p_act_ok, p_cls_ok = bureau_a1_slot_predicates(
                t0_col="t0_date", null_policy=NullDatePolicy.KEEP, alias="p", t0_alias="s"
            )
            act_ok = f"({act_m}) AND (p.case_id IS NULL OR ({p_act_ok}))"
            cls_ok = f"({cls_m}) AND (p.case_id IS NULL OR ({p_cls_ok}))"
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
                f"SELECT c.*, ({act_ok}) AS act_ok, ({cls_ok}) AS cls_ok "
                f"FROM {relation_name} c "
                f"INNER JOIN {base_t0} s ON c.case_id = s.case_id "
                f"LEFT JOIN {parent_slot_relation} p ON c.case_id = p.case_id AND c.num_group1 = p.num_group1 "
                f"WHERE ({act_ok}) OR ({cls_ok})"
            )
            return target_view
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
            f"SELECT c.*, ({act_m}) AS act_ok, ({cls_m}) AS cls_ok "
            f"FROM {relation_name} c INNER JOIN {base_t0} s ON c.case_id = s.case_id "
            f"WHERE ({act_m}) OR ({cls_m})"
        )
        return target_view

    if mech == PITMechanism.STRICT_EVENT_LT_T0:
        preds = [
            strict_event_lt_t0_sql(col, t0_col="t0_date", null_policy=policy.null_date_policy)
            for col in policy.event_time_columns
        ]
        where_expr = " OR ".join(preds) if len(preds) > 1 else preds[0]
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
            f"SELECT c.* FROM {relation_name} c INNER JOIN {base_t0} s ON c.case_id = s.case_id WHERE ({where_expr})"
        )
        return target_view

    if mech == PITMechanism.MONTH_INT_LT_M0:
        preds = [date_month_lt_m0_sql(col, t0_col="t0_date") for col in policy.event_time_columns]
        where_expr = " AND ".join(preds)
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {target_view} AS "
            f"SELECT c.* FROM {relation_name} c INNER JOIN {base_t0} s ON c.case_id = s.case_id WHERE ({where_expr})"
        )
        return target_view

    raise ValueError(f"Unsupported PIT mechanism '{mech.value}' for '{policy.table_name}'.")


# =====================================================================================================================
# PIT Policy V2 Extensions (DEC-PIT-001) — Strictly Additive & Backward-Compatible with P1.2
# =====================================================================================================================
# Preserves `SOURCE_PIT_POLICIES` and P1.2 `compute_pit_policy_hash()` byte-identically for FREL/EREL compatibility.
# Keeps `pit_certification = NONE` (I1: 0/17 sources provide availability_time) and all HARD_BLOCKED sources immutable.

PIT_POLICY_V2_VERSION: str = "PIT-V2.0"
DATASET_DATE_TRANSFORM_OFFSET_DAYS: int = 14
PIT_CERTIFICATION_V2: str = "NONE"


class DateColumnRole(str, Enum):
    """Four orthogonal temporal roles for date/period columns under PIT Policy V2."""

    EVENT_TIME = "EVENT_TIME"
    AVAILABILITY_TIME = "AVAILABILITY_TIME"
    CONTRACT_REFERENCE = "CONTRACT_REFERENCE"
    SNAPSHOT_METADATA = "SNAPSHOT_METADATA"


class DynamicSnapshotClass(str, Enum):
    """Three governance classes for dynamic snapshots, strictly orthogonal to +14d date offset."""

    S1_PROVIDER_BACKED_PARENT_FILTERED = "S1_PROVIDER_BACKED_PARENT_FILTERED"
    S2_UNRESOLVED_NO_LEDGER = "S2_UNRESOLVED_NO_LEDGER"
    S3_REGIME_BREAK_RESEARCH_ONLY = "S3_REGIME_BREAK_RESEARCH_ONLY"
    S3_HARD_BLOCKED = "S3_HARD_BLOCKED"


@dataclass(frozen=True)
class ColumnDateOffsetV2:
    """Per-column verified date-shift policy under PIT Policy V2 (never assumes all D columns shift +14d)."""

    table_name: str
    column_name: str
    role: DateColumnRole
    proven_shift_days: int  # 14 only where empirically verified on TRAIN_FIT; 0 for unshifted/DOB/Depth-2
    allow_offset_override: bool
    block_future_dob: bool = False
    evidence: str = ""


@dataclass(frozen=True)
class DynamicSnapshotControlV2:
    """Dedicated control contract for dynamic DPD, debt, and contract-status snapshots.

    Governance invariant: `application_eligible`, `research_eligible`, and `hard_blocked` are
    strictly independent of `dataset_offset_days` (+14d never legitimizes S2/S3 snapshots).
    """

    scope_id: str
    table_name: str
    snapshot_class: DynamicSnapshotClass
    application_eligible: bool
    research_eligible: bool
    hard_blocked: bool
    requires_parent_event_lt_t0_eff: bool
    requires_snapshot_meta_le_t0_eff: bool
    forbid_o4_sql_mask: bool
    notes: str = ""


COLUMN_DATE_OFFSETS_V2: tuple[ColumnDateOffsetV2, ...] = (
    # ---- Proven +14d shifted EVENT_TIME / CONTRACT_REFERENCE / SNAPSHOT_METADATA ----
    ColumnDateOffsetV2("applprev_1", "creationdate_885D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:holiday_litmus+lag_max_14"),
    ColumnDateOffsetV2("applprev_1", "approvaldate_319D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("applprev_1", "dateactivated_425D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("applprev_1", "dtlastpmt_581D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("applprev_1", "dtlastpmtallstes_3545839D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("applprev_1", "employedfrom_700D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_12"),
    ColumnDateOffsetV2("applprev_1", "firstnonzeroinstldate_307D", DateColumnRole.CONTRACT_REFERENCE, 14, True, False, "forensic:top_dom_15"),
    ColumnDateOffsetV2("credit_bureau_a_1", "dateofcredstart_739D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:holiday_litmus+lag_max_14"),
    ColumnDateOffsetV2("credit_bureau_a_1", "dateofcredstart_181D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("credit_bureau_a_1", "dateofrealrepmt_138D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_14_with_290_dirty_filtered"),
    ColumnDateOffsetV2("credit_bureau_a_1", "dateofcredend_289D", DateColumnRole.CONTRACT_REFERENCE, 14, True, False, "forensic:planned_maturity_ref"),
    ColumnDateOffsetV2("credit_bureau_a_1", "dateofcredend_353D", DateColumnRole.CONTRACT_REFERENCE, 14, True, False, "forensic:planned_maturity_ref_O10"),
    ColumnDateOffsetV2("credit_bureau_a_1", "refreshdate_3813885D", DateColumnRole.SNAPSHOT_METADATA, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("credit_bureau_a_1", "lastupdate_1112D", DateColumnRole.SNAPSHOT_METADATA, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("credit_bureau_a_1", "lastupdate_388D", DateColumnRole.SNAPSHOT_METADATA, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("credit_bureau_b_1", "contractdate_551D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("credit_bureau_b_1", "lastupdate_260D", DateColumnRole.SNAPSHOT_METADATA, 14, True, False, "forensic:lag_max_14"),
    ColumnDateOffsetV2("person_1", "empl_employedfrom_271D", DateColumnRole.EVENT_TIME, 14, True, False, "forensic:lag_max_13"),
    ColumnDateOffsetV2("static_cb_0", "responsedate_1012D", DateColumnRole.SNAPSHOT_METADATA, 14, True, False, "forensic:94.79pct_eq_14_max_14"),
    ColumnDateOffsetV2("static_cb_0", "responsedate_4527233D", DateColumnRole.SNAPSHOT_METADATA, 14, True, False, "forensic:98.61pct_eq_14_max_14"),
    # ---- Proven NOT +14d shifted (FORBIDDEN to apply +14d; explicit future-DOB guard required) ----
    ColumnDateOffsetV2("person_1", "birth_259D", DateColumnRole.CONTRACT_REFERENCE, 0, False, True, "forensic:76174_jan01_vs_0_jan15_month_truncated"),
    ColumnDateOffsetV2("static_cb_0", "dateofbirth_337D", DateColumnRole.CONTRACT_REFERENCE, 0, False, True, "forensic:99.85pct_match_birth_259D_month_truncated"),
    # ---- Depth-2 month-resolution controls (FORBIDDEN to apply +14d; keep MONTH_INT_LT_M0) ----
    ColumnDateOffsetV2("credit_bureau_a_2", "pmts_year_1139T", DateColumnRole.SNAPSHOT_METADATA, 0, False, False, "forensic:opaque_T_transform_keep_lt_m0"),
    ColumnDateOffsetV2("credit_bureau_a_2", "pmts_month_158T", DateColumnRole.SNAPSHOT_METADATA, 0, False, False, "forensic:opaque_T_transform_keep_lt_m0"),
    ColumnDateOffsetV2("credit_bureau_a_2", "pmts_year_507T", DateColumnRole.SNAPSHOT_METADATA, 0, False, False, "forensic:opaque_T_transform_keep_lt_m0"),
    ColumnDateOffsetV2("credit_bureau_a_2", "pmts_month_706T", DateColumnRole.SNAPSHOT_METADATA, 0, False, False, "forensic:opaque_T_transform_keep_lt_m0"),
    ColumnDateOffsetV2("credit_bureau_b_2", "pmts_date_1107D", DateColumnRole.SNAPSHOT_METADATA, 0, False, False, "forensic:100pct_dom15_keep_lt_m0"),
    # ---- Frozen / Unverified (NOT shifted) ----
    ColumnDateOffsetV2("debitcard_1", "openingdate_857D", DateColumnRole.EVENT_TIME, 0, False, False, "forensic:frozen_2017_07_31"),
    ColumnDateOffsetV2("deposit_1", "openingdate_313D", DateColumnRole.EVENT_TIME, 0, False, False, "forensic:frozen_2017_07_31"),
    ColumnDateOffsetV2("person_2", "empls_employedfrom_796D", DateColumnRole.EVENT_TIME, 0, False, False, "forensic:sparse_0.39pct_unverified"),
)

_COLUMN_OFFSET_INDEX_V2: dict[tuple[str, str], ColumnDateOffsetV2] = {
    (c.table_name, c.column_name): c for c in COLUMN_DATE_OFFSETS_V2
}

DYNAMIC_SNAPSHOT_CONTROLS_V2: dict[str, DynamicSnapshotControlV2] = {
    "applprev_1_behavior_debt": DynamicSnapshotControlV2(
        scope_id="applprev_1_behavior_debt",
        table_name="applprev_1",
        snapshot_class=DynamicSnapshotClass.S1_PROVIDER_BACKED_PARENT_FILTERED,
        application_eligible=True,
        research_eligible=True,
        hard_blocked=False,
        requires_parent_event_lt_t0_eff=True,
        requires_snapshot_meta_le_t0_eff=False,
        forbid_o4_sql_mask=True,
        notes="Internal DPD/debt/status filtered by creationdate_885D < T0_eff; O4 4-date mask & verified_k forbidden.",
    ),
    "cba1_active_snapshot": DynamicSnapshotControlV2(
        scope_id="cba1_active_snapshot",
        table_name="credit_bureau_a_1",
        snapshot_class=DynamicSnapshotClass.S1_PROVIDER_BACKED_PARENT_FILTERED,
        application_eligible=True,
        research_eligible=True,
        hard_blocked=False,
        requires_parent_event_lt_t0_eff=True,
        requires_snapshot_meta_le_t0_eff=True,
        forbid_o4_sql_mask=True,
        notes="Active bureau A contracts filtered by dateofcredstart_739D < T0_eff; refresh/lastupdate <= T0_eff audited.",
    ),
    "cbb1_snapshot": DynamicSnapshotControlV2(
        scope_id="cbb1_snapshot",
        table_name="credit_bureau_b_1",
        snapshot_class=DynamicSnapshotClass.S1_PROVIDER_BACKED_PARENT_FILTERED,
        application_eligible=True,
        research_eligible=True,
        hard_blocked=False,
        requires_parent_event_lt_t0_eff=True,
        requires_snapshot_meta_le_t0_eff=True,
        forbid_o4_sql_mask=True,
        notes="Bureau B contracts filtered by contractdate_551D < T0_eff; lastupdate_260D <= T0_eff audited.",
    ),
    "static_cb_0_bureau": DynamicSnapshotControlV2(
        scope_id="static_cb_0_bureau",
        table_name="static_cb_0",
        snapshot_class=DynamicSnapshotClass.S1_PROVIDER_BACKED_PARENT_FILTERED,
        application_eligible=True,
        research_eligible=True,
        hard_blocked=False,
        requires_parent_event_lt_t0_eff=False,
        requires_snapshot_meta_le_t0_eff=True,
        forbid_o4_sql_mask=True,
        notes="Bureau query/score snapshot audited with responsedate_1012D <= T0_eff (0 rows > +14d).",
    ),
    "static_0_unresolved18_no_ledger": DynamicSnapshotControlV2(
        scope_id="static_0_unresolved18_no_ledger",
        table_name="static_0",
        snapshot_class=DynamicSnapshotClass.S2_UNRESOLVED_NO_LEDGER,
        application_eligible=False,
        research_eligible=True,
        hard_blocked=False,
        requires_parent_event_lt_t0_eff=False,
        requires_snapshot_meta_le_t0_eff=False,
        forbid_o4_sql_mask=True,
        notes="12 opaque cross-application static_0 counters lacking event log/customer_id (I5). Strictly Research-Only regardless of +14d.",
    ),
    "static_0_repayment_dpd_no_ledger": DynamicSnapshotControlV2(
        scope_id="static_0_repayment_dpd_no_ledger",
        table_name="static_0",
        snapshot_class=DynamicSnapshotClass.S2_UNRESOLVED_NO_LEDGER,
        application_eligible=False,
        research_eligible=True,
        hard_blocked=False,
        requires_parent_event_lt_t0_eff=False,
        requires_snapshot_meta_le_t0_eff=False,
        forbid_o4_sql_mask=True,
        notes="20+1 pre-aggregated static_0 repayment/DPD snapshots lacking internal installment ledger. Strictly Research-Only regardless of +14d.",
    ),
    "cba_closed_regime_break": DynamicSnapshotControlV2(
        scope_id="cba_closed_regime_break",
        table_name="credit_bureau_a_1",
        snapshot_class=DynamicSnapshotClass.S3_REGIME_BREAK_RESEARCH_ONLY,
        application_eligible=False,
        research_eligible=True,
        hard_blocked=False,
        requires_parent_event_lt_t0_eff=True,
        requires_snapshot_meta_le_t0_eff=True,
        forbid_o4_sql_mask=True,
        notes="Bureau A Closed (D1/D2/e08) suffers June-2019 0%->82.5% regime break (PSI 0.36-0.74). Filtered < T0_eff & < M0, Research-Only.",
    ),
    "hard_blocked_confirmed4_tax5_other1": DynamicSnapshotControlV2(
        scope_id="hard_blocked_confirmed4_tax5_other1",
        table_name="static_0",
        snapshot_class=DynamicSnapshotClass.S3_HARD_BLOCKED,
        application_eligible=False,
        research_eligible=False,
        hard_blocked=True,
        requires_parent_event_lt_t0_eff=False,
        requires_snapshot_meta_le_t0_eff=False,
        forbid_o4_sql_mask=True,
        notes="CONFIRMED4 (DEC-EXP-010), TAX5 (R-P0-01 TIME_EXTINCT), and other_1 (0 rows in 2019). Permanently blocked across all tracks.",
    ),
}


def get_column_date_offset_v2(table_name: str, column_name: str) -> ColumnDateOffsetV2:
    """Lookup per-column PIT Policy V2 date role & proven offset."""
    key = (table_name.strip().lower(), column_name.strip())
    if key not in _COLUMN_OFFSET_INDEX_V2:
        raise KeyError(f"Column '{table_name}.{column_name}' is not registered in COLUMN_DATE_OFFSETS_V2.")
    return _COLUMN_OFFSET_INDEX_V2[key]


def resolve_effective_offset_days(
    table_name: str,
    column_name: str,
    dataset_offset_days: int = DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    *,
    strict: bool = False,
) -> int:
    """Resolve effective date offset for a specific column without blindly shifting all D columns.

    - Unshifted columns (e.g. `person_1.birth_259D`, `static_cb_0.dateofbirth_337D`, Depth-2) ALWAYS return `0`
      (and raise `ValueError` if `strict=True` with `dataset_offset_days != 0`).
    - Proven +14d columns accept `0` (conservative T0 / live serving) or `14` (offline HC2024 aligned T0_D).
    """
    if dataset_offset_days < 0:
        raise ValueError(f"dataset_offset_days must be >= 0, got {dataset_offset_days}")
    spec = get_column_date_offset_v2(table_name, column_name)
    if not spec.allow_offset_override or spec.proven_shift_days == 0:
        if strict and dataset_offset_days != 0:
            raise ValueError(
                f"PIT V2 Violation: column '{table_name}.{column_name}' is proven UNSHIFTED "
                f"(proven_shift_days=0); cannot apply offset_days={dataset_offset_days}."
            )
        return 0
    if dataset_offset_days not in (0, spec.proven_shift_days):
        raise ValueError(
            f"Unsupported dataset_offset_days={dataset_offset_days} for '{table_name}.{column_name}' "
            f"(allowed: 0 or {spec.proven_shift_days})."
        )
    return int(dataset_offset_days)


def check_dynamic_snapshot_eligibility(
    scope_id: str,
    *,
    target_track: str,
    dataset_offset_days: int = DATASET_DATE_TRANSFORM_OFFSET_DAYS,
) -> bool:
    """Verify dynamic snapshot eligibility STRICTLY INDEPENDENT of `dataset_offset_days`.

    `dataset_offset_days` is accepted only to enforce & attest orthogonality: shifting dates by +14d
    NEVER grants Application eligibility to S2 (`UNRESOLVED_NO_LEDGER`) or S3 (`REGIME_BREAK`/`HARD_BLOCKED`).
    """
    if dataset_offset_days not in (0, DATASET_DATE_TRANSFORM_OFFSET_DAYS):
        raise ValueError(f"Unsupported dataset_offset_days={dataset_offset_days}")
    if scope_id not in DYNAMIC_SNAPSHOT_CONTROLS_V2:
        raise KeyError(f"Unknown dynamic snapshot scope_id '{scope_id}'")
    ctrl = DYNAMIC_SNAPSHOT_CONTROLS_V2[scope_id]
    if ctrl.hard_blocked:
        raise PermissionError(f"Dynamic snapshot scope '{scope_id}' is HARD_BLOCKED ({ctrl.notes}).")
    track = target_track.strip().upper()
    if track == "APPLICATION":
        return bool(ctrl.application_eligible)
    if track == "RESEARCH":
        return bool(ctrl.research_eligible)
    raise ValueError(f"Unknown target_track '{target_track}' (expected 'APPLICATION' or 'RESEARCH').")


def shifted_t0_expr(
    t0_col: str = "t0_date",
    *,
    t0_alias: str = "s",
    offset_days: int = 0,
) -> str:
    """Return synchronized effective T0 SQL expression (`t0_date + INTERVAL offset_days DAY`)."""
    if offset_days < 0:
        raise ValueError(f"offset_days must be >= 0, got {offset_days}")
    base_expr = f"TRY_CAST(CAST({t0_alias}.\"{t0_col}\" AS VARCHAR) AS DATE)"
    if offset_days == 0:
        return base_expr
    return f"({base_expr} + INTERVAL {int(offset_days)} DAY)"


def event_lt_t0_eff_sql(
    event_col: str,
    *,
    t0_col: str = "t0_date",
    alias: str = "c",
    t0_alias: str = "s",
    offset_days: int = 0,
    null_policy: NullDatePolicy = NullDatePolicy.EXCLUDE,
) -> str:
    """Build synchronized DuckDB SQL predicate `event_date < T0_eff`."""
    ev_raw = f'{alias}."{event_col}"'
    ev_date = f"TRY_CAST(CAST({ev_raw} AS VARCHAR) AS DATE)"
    t0_eff = shifted_t0_expr(t0_col=t0_col, t0_alias=t0_alias, offset_days=offset_days)
    strict_pred = f"({ev_raw} IS NOT NULL AND {ev_date} IS NOT NULL AND {ev_date} < {t0_eff})"
    if null_policy == NullDatePolicy.EXCLUDE:
        return strict_pred
    if null_policy == NullDatePolicy.KEEP:
        return f"({ev_raw} IS NULL OR {strict_pred})"
    raise ValueError(f"Unsupported null_policy={null_policy.value}")


def snapshot_meta_le_t0_eff_sql(
    meta_col: str,
    *,
    t0_col: str = "t0_date",
    alias: str = "c",
    t0_alias: str = "s",
    offset_days: int = 0,
) -> str:
    """Build audit SQL predicate `meta_date <= T0_eff` for SNAPSHOT_METADATA columns."""
    m_raw = f'{alias}."{meta_col}"'
    m_date = f"TRY_CAST(CAST({m_raw} AS VARCHAR) AS DATE)"
    t0_eff = shifted_t0_expr(t0_col=t0_col, t0_alias=t0_alias, offset_days=offset_days)
    return f"({m_raw} IS NULL OR ({m_date} IS NOT NULL AND {m_date} <= {t0_eff}))"


def days_since_t0_eff_sql(
    event_col: str,
    *,
    t0_col: str = "t0_date",
    alias: str = "c",
    t0_alias: str = "s",
    offset_days: int = 0,
) -> str:
    """Return synchronized day distance `DATEDIFF('day', event_date, T0_eff)` (never negative when filtered < T0_eff)."""
    ev_date = f'TRY_CAST(CAST({alias}."{event_col}" AS VARCHAR) AS DATE)'
    t0_eff = shifted_t0_expr(t0_col=t0_col, t0_alias=t0_alias, offset_days=offset_days)
    return f"DATEDIFF('day', {ev_date}, {t0_eff})"


def window_days_t0_eff_sql(
    event_col: str,
    window_days: int,
    *,
    t0_col: str = "t0_date",
    alias: str = "c",
    t0_alias: str = "s",
    offset_days: int = 0,
) -> str:
    """Return synchronized rolling-window SQL predicate `[T0_eff - window_days, T0_eff)`."""
    if window_days <= 0:
        raise ValueError(f"window_days must be > 0, got {window_days}")
    ev_date = f'TRY_CAST(CAST({alias}."{event_col}" AS VARCHAR) AS DATE)'
    t0_eff = shifted_t0_expr(t0_col=t0_col, t0_alias=t0_alias, offset_days=offset_days)
    return f"({ev_date} IS NOT NULL AND {ev_date} >= ({t0_eff} - INTERVAL {int(window_days)} DAY) AND {ev_date} < {t0_eff})"


def dob_safe_age_years_sql(
    dob_col: str = "birth_259D",
    *,
    t0_col: str = "t0_date",
    alias: str = "p",
    t0_alias: str = "s",
) -> str:
    """Compute applicant age in years with FIXED offset=0 and explicit future-DOB guard (`dob < t0_date`).

    Matches FREL `d03_profile.applicant_age` (`date_diff('year', dob, t0_date)`) on all valid past birth dates
    while returning NULL for any anomalous future or same-day birth date (`dob >= t0_date`).
    """
    dob_date = f'TRY_CAST(CAST({alias}."{dob_col}" AS VARCHAR) AS DATE)'
    t0_unshifted = shifted_t0_expr(t0_col=t0_col, t0_alias=t0_alias, offset_days=0)
    return (
        f"CASE WHEN {dob_date} IS NOT NULL AND {dob_date} < {t0_unshifted} "
        f"THEN CAST(date_diff('year', {dob_date}, {t0_unshifted}) AS DOUBLE) ELSE NULL END"
    )


def compute_pit_policy_v2_hash() -> str:
    """Deterministic SHA-256 locking PIT Policy V2 column roles, proven offsets, and snapshot controls."""
    import hashlib
    import json

    payload = {
        "version": PIT_POLICY_V2_VERSION,
        "pit_certification": PIT_CERTIFICATION_V2,
        "default_offset_days": DATASET_DATE_TRANSFORM_OFFSET_DAYS,
        "column_offsets": [
            {
                "table": c.table_name,
                "column": c.column_name,
                "role": c.role.value,
                "proven_shift_days": c.proven_shift_days,
                "allow_offset_override": c.allow_offset_override,
                "block_future_dob": c.block_future_dob,
            }
            for c in COLUMN_DATE_OFFSETS_V2
        ],
        "snapshot_controls": {
            k: {
                "table": v.table_name,
                "snapshot_class": v.snapshot_class.value,
                "application_eligible": v.application_eligible,
                "research_eligible": v.research_eligible,
                "hard_blocked": v.hard_blocked,
                "forbid_o4_sql_mask": v.forbid_o4_sql_mask,
            }
            for k, v in sorted(DYNAMIC_SNAPSHOT_CONTROLS_V2.items())
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
