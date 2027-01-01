"""Versioned Feature Profile Registry with SHA-256 locking and lineage validation (P1.2)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Mapping, Sequence

from credit_risk.features.pit_policy import (
    SOURCE_PIT_POLICIES,
    AvailabilityTimeStatus,
    PITMechanism,
)
from credit_risk.gold import feature_contract as fc
from credit_risk.gold import pit1_completion as pc

PROFILE_REGISTRY_VERSION: str = "P1.2-v1"

# Parquet-verified non-float32 column dtypes matching Gold PIT1 Completion & D126 matrices
_BOOL_FEATURES: frozenset[str] = frozenset(
    {
        "has_d01_applprev_records",
        "has_d02_bureau_records",
        "has_d03_person_records",
        "has_credit_bureau_b",
        "has_credit_bureau_a",
        "has_debitcard",
        "has_deposit",
    }
)
_CATEGORY_FEATURES: frozenset[str] = frozenset(
    {
        "gender",
        "education_level",
        "marital_status",
        "income_source_type",
        "employment_length",
        "housing_type",
        "static_card_type",
        "static_credit_type",
        "static_application_process_type",
    }
)

_PIT1_REMOVED_FOR_COMPLETION: tuple[str, str] = ("housing_type", "ratio_annuity_to_monthly_income")

_CLEAN_38_NAMES: frozenset[str] = frozenset(
    {
        "has_d01_applprev_records",
        "d01_applprev_record_count",
        "d01_applprev_annuity_853A_nonnull_count",
        "d01_applprev_annuity_853A_sum",
        "d01_applprev_annuity_853A_avg",
        "d01_applprev_annuity_853A_min",
        "d01_applprev_annuity_853A_max",
        "d01_applprev_credamount_590A_nonnull_count",
        "d01_applprev_credamount_590A_sum",
        "d01_applprev_credamount_590A_avg",
        "d01_applprev_credamount_590A_min",
        "d01_applprev_credamount_590A_max",
        "has_d03_person_records",
        "applicant_age",
        "gender",
        "education_level",
        "marital_status",
        "income_source_type",
        "main_monthly_income",
        "employment_length",
        "requested_credit_amount",
        "requested_annuity",
        "debt_service_ratio",
        "credit_to_income_ratio",
        "person_record_count",
        "person_main_income_mean",
        "person_applicant_children_max",
        "person_contact_role_nunique",
        "person_relationship_415_nunique",
        "person_education_nunique",
        "person_reference_contact_observed_count",
        "person_remitter_observed_count",
        "person_main_income_missing_ratio",
        "static_card_type",
        "static_credit_type",
        "static_application_process_type",
        "static_cross_sell_flag",
        "pit_applprev_applications_30d",
    }
)

_P2_A_FEATURES: tuple[str, ...] = (
    "cba2_observed_parent_count",
    "cba2_mean_child_rows_per_parent",
    "cba2_pmts_dpd_1073P_parent_max_max",
    "cba2_pmts_dpd_1073P_parent_mean_mean",
    "cba2_pmts_dpd_1073P_parent_mean_std",
    "cba2_pmts_overdue_1140A_parent_max_max",
    "cba2_pmts_overdue_1140A_parent_mean_mean",
    "cba2_pmts_overdue_1140A_parent_mean_std",
    "cba2_pmts_dpd_303P_parent_max_max",
    "cba2_pmts_dpd_303P_parent_mean_mean",
    "cba2_pmts_dpd_303P_parent_mean_std",
    "cba2_pmts_overdue_1152A_parent_max_max",
    "cba2_pmts_overdue_1152A_parent_mean_mean",
    "cba2_pmts_overdue_1152A_parent_mean_std",
    "cba2_collater_typofvalofguarant_298M_parent_distinct_mean",
    "cba2_collaterals_typeofguarante_669M_parent_distinct_mean",
    "cba2_subjectroles_name_838M_parent_distinct_mean",
    "cba2_collater_typofvalofguarant_407M_parent_distinct_mean",
    "cba2_collaterals_typeofguarante_359M_parent_distinct_mean",
    "cba2_subjectroles_name_541M_parent_distinct_mean",
)
_P2_B_FEATURES: tuple[str, ...] = (
    "cbb2_observed_parent_count",
    "cbb2_mean_child_rows_per_parent",
    "cbb2_pmts_dpdvalue_108P_parent_max_max",
    "cbb2_pmts_dpdvalue_108P_parent_mean_mean",
    "cbb2_pmts_dpdvalue_108P_parent_mean_std",
    "cbb2_pmts_pmtsoverdue_635A_parent_max_max",
    "cbb2_pmts_pmtsoverdue_635A_parent_mean_mean",
    "cbb2_pmts_pmtsoverdue_635A_parent_mean_std",
)
_E08_8_FEATURES: tuple[str, ...] = (
    "e08_cba_capped",
    "e08_static_d1_d2_matched_count",
    "e08_static_act_dpd_6m_max",
    "e08_static_cls_dpd_6m_max",
    "e08_static_min_months_ago",
    "e08_static_recent6m_dpd_contract_ratio",
    "e08_static_debt_weighted_dpd",
    "e08_static_high_util_dpd_max",
)

_PIT_RANK: dict[fc.PITStatus, int] = {
    fc.PITStatus.UNVERIFIED: 0,
    fc.PITStatus.RECONSTRUCTED_EVENT_LT_T0: 1,
    fc.PITStatus.AVAILABLE_BY_SEMANTICS: 2,
}


@dataclass(frozen=True)
class ProfileColumn:
    """Immutable specification of one feature column inside a locked FTI profile."""

    name: str
    dtype: str
    group: str
    source_tables: tuple[str, ...]
    source_columns: tuple[str, ...]
    derived_from: tuple[str, ...]
    pit_mechanism: PITMechanism
    availability_status: AvailabilityTimeStatus
    pit_status: fc.PITStatus
    cautions: tuple[str, ...]
    evidence: str


@dataclass(frozen=True)
class FeatureProfileSpec:
    """Versioned, SHA-256-locked feature profile contract."""

    profile_name: str
    version: str
    description: str
    columns: tuple[ProfileColumn, ...]
    columns_sha256: str
    lineage_sha256: str

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def dtypes_by_name(self) -> dict[str, str]:
        return {c.name: c.dtype for c in self.columns}


def _infer_dtype(feature_name: str) -> str:
    if feature_name in _BOOL_FEATURES:
        return "bool"
    if feature_name in _CATEGORY_FEATURES:
        return "category"
    return "float32"


def _source_tables_from_contract(spec: fc.FeatureContract) -> tuple[str, ...]:
    tables: list[str] = []
    for item in spec.source:
        tbl = item.split(".", 1)[0]
        if tbl not in tables:
            tables.append(tbl)
    return tuple(tables)


def _pit_mechanism_from_contract(spec: fc.FeatureContract) -> PITMechanism:
    if spec.time_control == fc.TimeControl.EVENT_LT_T0_NULL_EXCLUDED:
        return PITMechanism.STRICT_EVENT_LT_T0
    if spec.time_control == fc.TimeControl.EVENT_LT_T0_NULL_KEPT:
        return PITMechanism.STRICT_EVENT_LT_T0
    if spec.time_control == fc.TimeControl.DERIVED:
        return PITMechanism.STATIC_NO_TIME_ANCHOR
    return PITMechanism.STATIC_NO_TIME_ANCHOR


def _availability_from_contract(spec: fc.FeatureContract) -> AvailabilityTimeStatus:
    caut = set(spec.caution)
    if "SNAPSHOT_AFTER_T0_OBSERVED" in caut:
        return AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED
    if "AVAILABILITY_UNKNOWN" in caut or "SNAPSHOT_UNKNOWN" in caut:
        return AvailabilityTimeStatus.AVAILABILITY_UNKNOWN
    if spec.status == fc.PITStatus.AVAILABLE_BY_SEMANTICS:
        return AvailabilityTimeStatus.DECLARED_AT_T0
    if spec.status == fc.PITStatus.RECONSTRUCTED_EVENT_LT_T0:
        return AvailabilityTimeStatus.EVENT_TIME_ONLY_AVAILABILITY_UNKNOWN
    return AvailabilityTimeStatus.AVAILABILITY_UNKNOWN


def compute_columns_sha256(columns: Sequence[ProfileColumn]) -> str:
    """Compute canonical SHA-256 over exact ordered (name, dtype) pairs."""
    payload = [[c.name, c.dtype] for c in columns]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_lineage_sha256(columns: Sequence[ProfileColumn]) -> str:
    """Compute canonical SHA-256 over full ordered column contracts including status, cautions, and lineage."""
    payload = [
        {
            "name": c.name,
            "dtype": c.dtype,
            "group": c.group,
            "source_tables": list(c.source_tables),
            "source_columns": list(c.source_columns),
            "derived_from": list(c.derived_from),
            "pit_mechanism": c.pit_mechanism.value,
            "availability_status": c.availability_status.value,
            "pit_status": c.pit_status.value,
            "cautions": list(c.cautions),
            "evidence": c.evidence,
        }
        for c in columns
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _is_blocked_source_column(src_col: str, blocked_patterns: Sequence[str]) -> bool:
    for pat in blocked_patterns:
        if pat.endswith(".*") and src_col.startswith(pat[:-1]):
            return True
        if src_col == pat:
            return True
    return False


def validate_profile_dependencies(
    columns: Sequence[ProfileColumn],
    *,
    known_sources: Mapping[str, object] = SOURCE_PIT_POLICIES,
    hard_blocked_features: frozenset[str] = fc.CONFIRMED4 | fc.TAX5,
    hard_blocked_sources: Sequence[str] = fc.BLOCKED_SOURCES,
) -> tuple[str, ...]:
    """Validate missing dependencies, cycles, and hard-blocked features/sources; return topological order."""
    blocked_tables = {
        s[:-2] if s.endswith(".*") else s
        for s in hard_blocked_sources
        if "." not in s or s.endswith(".*")
    }
    by_name: dict[str, ProfileColumn] = {}
    for col in columns:
        if col.name in by_name:
            raise ValueError(f"Duplicate feature column '{col.name}' in profile.")
        if col.name in hard_blocked_features:
            raise ValueError(f"Hard-blocked feature '{col.name}' cannot appear in profile.")
        for src_col in col.source_columns:
            if _is_blocked_source_column(src_col, hard_blocked_sources):
                raise ValueError(f"Feature '{col.name}' uses hard-blocked source column '{src_col}'.")
        for src_tbl in col.source_tables:
            if src_tbl not in known_sources:
                raise ValueError(f"Feature '{col.name}' references unknown source table '{src_tbl}'.")
            if src_tbl in blocked_tables or getattr(known_sources[src_tbl], "hard_blocked", False):
                raise ValueError(f"Feature '{col.name}' references hard-blocked source '{src_tbl}'.")
        by_name[col.name] = col

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
    topo: list[str] = []

    def dfs(node_name: str, trail: list[str]) -> None:
        st = state.get(node_name, 0)
        if st == 2:
            return
        if st == 1:
            raise ValueError(f"Dependency cycle detected in profile lineage: {' -> '.join(trail + [node_name])}")
        col = by_name[node_name]
        state[node_name] = 1
        for dep in col.derived_from:
            if dep in hard_blocked_features:
                raise ValueError(f"Feature '{node_name}' transitively depends on hard-blocked '{dep}'.")
            if dep not in by_name:
                raise ValueError(f"Feature '{node_name}' has missing dependency '{dep}'.")
            dfs(dep, trail + [node_name])
        state[node_name] = 2
        topo.append(node_name)

    for col in columns:
        if state.get(col.name, 0) == 0:
            dfs(col.name, [])
    return tuple(topo)


def inherit_cautions_monotonically(columns: Sequence[ProfileColumn]) -> tuple[ProfileColumn, ...]:
    """Propagate all ancestor cautions and conservative weakest-link PIT status down derived_from lineage."""
    topo = validate_profile_dependencies(columns)
    by_name: dict[str, ProfileColumn] = {c.name: c for c in columns}
    resolved: dict[str, ProfileColumn] = {}

    for name in topo:
        col = by_name[name]
        if not col.derived_from:
            resolved[name] = col
            continue
        merged_cautions: list[str] = list(col.cautions)
        weakest_status = col.pit_status
        avail = col.availability_status
        mech = col.pit_mechanism
        for dep_name in col.derived_from:
            dep = resolved[dep_name]
            for c in dep.cautions:
                if c not in merged_cautions:
                    merged_cautions.append(c)
            if _PIT_RANK[dep.pit_status] < _PIT_RANK[weakest_status]:
                weakest_status = dep.pit_status
            if dep.availability_status in (
                AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED,
                AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
            ) and avail == AvailabilityTimeStatus.DECLARED_AT_T0:
                avail = dep.availability_status
            if dep.pit_mechanism == PITMechanism.STRICT_EVENT_LT_T0 and mech == PITMechanism.STATIC_NO_TIME_ANCHOR:
                mech = PITMechanism.STRICT_EVENT_LT_T0

        if _PIT_RANK[weakest_status] < _PIT_RANK[col.pit_status] and "INHERITED_UNVERIFIED_PARENT" not in merged_cautions:
            merged_cautions.append("INHERITED_UNVERIFIED_PARENT")

        resolved[name] = replace(
            col,
            pit_mechanism=mech,
            availability_status=avail,
            pit_status=weakest_status,
            cautions=tuple(merged_cautions),
        )

    return tuple(resolved[c.name] for c in columns)


def validate_no_pit_self_upgrade(
    columns: Sequence[ProfileColumn],
    *,
    baseline_statuses: Mapping[str, fc.PITStatus] | None = None,
    attested_upgrades: Mapping[str, str] | None = None,
) -> None:
    """Fail closed if any feature upgrades PITStatus without verified evidence or verified ancestors."""
    by_name = {c.name: c for c in columns}
    attested = dict(attested_upgrades or {})
    for col in columns:
        if col.pit_status != fc.PITStatus.UNVERIFIED and not col.evidence.strip():
            raise ValueError(f"Feature '{col.name}' claims {col.pit_status.value} without supporting evidence.")
        if col.availability_status in (
            AvailabilityTimeStatus.SNAPSHOT_AFTER_T0_OBSERVED,
            AvailabilityTimeStatus.AVAILABILITY_UNKNOWN,
            AvailabilityTimeStatus.EXTINCT_SOURCE,
        ) and col.pit_status != fc.PITStatus.UNVERIFIED:
            if col.name not in attested:
                raise ValueError(
                    f"Feature '{col.name}' cannot have PITStatus={col.pit_status.value} under "
                    f"availability_status={col.availability_status.value} without attested evidence."
                )
        for dep_name in col.derived_from:
            dep = by_name[dep_name]
            if _PIT_RANK[col.pit_status] > _PIT_RANK[dep.pit_status] and col.name not in attested:
                raise ValueError(
                    f"Feature '{col.name}' ({col.pit_status.value}) cannot self-upgrade above ancestor "
                    f"'{dep_name}' ({dep.pit_status.value}) without attested audit evidence."
                )
        if baseline_statuses and col.name in baseline_statuses:
            base_st = baseline_statuses[col.name]
            if _PIT_RANK[col.pit_status] > _PIT_RANK[base_st] and not attested.get(col.name, "").strip():
                raise ValueError(
                    f"Feature '{col.name}' cannot self-upgrade from {base_st.value} to "
                    f"{col.pit_status.value} without attested upgrade evidence."
                )


def _columns_from_gold_contracts(specs: Sequence[fc.FeatureContract], order: Sequence[str]) -> tuple[ProfileColumn, ...]:
    by_name = {s.name: s for s in specs}
    raw_cols: list[ProfileColumn] = []
    for name in order:
        spec = by_name[name]
        raw_cols.append(
            ProfileColumn(
                name=spec.name,
                dtype=_infer_dtype(spec.name),
                group=spec.group,
                source_tables=_source_tables_from_contract(spec),
                source_columns=spec.source,
                derived_from=spec.derived_from,
                pit_mechanism=_pit_mechanism_from_contract(spec),
                availability_status=_availability_from_contract(spec),
                pit_status=spec.status,
                cautions=spec.caution,
                evidence=spec.evidence,
            )
        )
    propagated = inherit_cautions_monotonically(raw_cols)
    validate_no_pit_self_upgrade(propagated)
    return propagated


def _make_profile(
    profile_name: str,
    description: str,
    columns: tuple[ProfileColumn, ...],
    *,
    version: str = PROFILE_REGISTRY_VERSION,
) -> FeatureProfileSpec:
    validate_profile_dependencies(columns)
    validate_no_pit_self_upgrade(columns)
    return FeatureProfileSpec(
        profile_name=profile_name,
        version=version,
        description=description,
        columns=columns,
        columns_sha256=compute_columns_sha256(columns),
        lineage_sha256=compute_lineage_sha256(columns),
    )


def _build_registry() -> dict[str, FeatureProfileSpec]:
    pit1_126_order = tuple(fc.PROFILES["REMEDIATED_126"])
    pit1_126_cols = _columns_from_gold_contracts(fc.CONTRACT, pit1_126_order)

    comp_contracts = pc.completed_contract(_PIT1_REMOVED_FOR_COMPLETION)
    comp_124_order = tuple(c for c in pit1_126_order if c not in set(_PIT1_REMOVED_FOR_COMPLETION))
    comp_124_cols = _columns_from_gold_contracts(comp_contracts, comp_124_order)

    # comp_106 MUST equal pit1_comp_124 minus UNRESOLVED18 in exact name order and dtypes
    comp_106_cols = tuple(col for col in comp_124_cols if col.name not in fc.UNRESOLVED18)
    clean_38_cols = tuple(col for col in comp_124_cols if col.name in _CLEAN_38_NAMES)

    p2_cols = tuple(
        ProfileColumn(
            name=name,
            dtype="float32",
            group="d05_bureau_depth2" if name.startswith("cba2_") else "d04_bureau_depth2",
            source_tables=("credit_bureau_a_2",) if name.startswith("cba2_") else ("credit_bureau_b_2",),
            source_columns=(
                (
                    "credit_bureau_a_2.pmts_year_1139T",
                    "credit_bureau_a_2.pmts_month_158T",
                    "credit_bureau_a_2.pmts_year_507T",
                    "credit_bureau_a_2.pmts_month_706T",
                )
                if name.startswith("cba2_")
                else ("credit_bureau_b_2.pmts_date_1107D",)
            ),
            derived_from=(),
            pit_mechanism=PITMechanism.MONTH_INT_LT_M0,
            availability_status=AvailabilityTimeStatus.MONTH_GRANULARITY_ONLY,
            pit_status=fc.PITStatus.RECONSTRUCTED_EVENT_LT_T0,
            cautions=("MONTH_RESOLUTION_ONLY",),
            evidence="code:src/credit_risk/models/bureau_depth2_p2_e09.py",
        )
        for name in (_P2_A_FEATURES + _P2_B_FEATURES)
    )

    e08_cols = tuple(
        ProfileColumn(
            name=name,
            dtype="float32",
            group="e08_hetero_graph_static",
            source_tables=("credit_bureau_a_1", "credit_bureau_a_2"),
            source_columns=(
                "credit_bureau_a_1.dateofcredstart_739D",
                "credit_bureau_a_1.dateofcredstart_181D",
                "credit_bureau_a_1.dateofrealrepmt_138D",
                "credit_bureau_a_2.pmts_year_1139T",
                "credit_bureau_a_2.pmts_month_158T",
            ),
            derived_from=(),
            pit_mechanism=PITMechanism.SLOT_REPAY_AND_CHILD_LT_T0,
            availability_status=AvailabilityTimeStatus.MONTH_GRANULARITY_ONLY,
            pit_status=fc.PITStatus.RECONSTRUCTED_EVENT_LT_T0,
            cautions=("MONTH_RESOLUTION_ONLY", "GRAPH_NODE_CAP_20"),
            evidence="code:src/credit_risk/models/hetero_gnn_e08.py",
        )
        for name in _E08_8_FEATURES
    )

    profiles = (
        _make_profile(
            "pit1_126",
            "Legacy REMEDIATED_126 tabular baseline (pre-completion; keeps housing_type & NULL_DATE_KEPT in d04/d05/d08).",
            pit1_126_cols,
        ),
        _make_profile(
            "pit1_comp_124",
            "PIT1 Completion 124-feature matrix matching matrix_manifest.json canonical order and Parquet dtypes.",
            comp_124_cols,
        ),
        _make_profile(
            "comp_106",
            "Strict completion profile (pit1_comp_124 minus UNRESOLVED18) preserving exact column order and dtypes.",
            comp_106_cols,
        ),
        _make_profile(
            "clean_38",
            "Minimal clean 38-feature profile (D01a/b + D03 + D06 + D07_AVAIL + pit_applprev_applications_30d).",
            clean_38_cols,
        ),
        _make_profile(
            "p2_28",
            "Depth-2 bureau payment profile (20 credit_bureau_a_2 + 8 credit_bureau_b_2) using MONTH_INT_LT_M0.",
            p2_cols,
        ),
        _make_profile(
            "e08_8",
            "HeteroEgoGNN 8 static graph summary features using SLOT_REPAY_AND_CHILD_LT_T0.",
            e08_cols,
        ),
    )
    return {p.profile_name: p for p in profiles}


FEATURE_PROFILES: dict[str, FeatureProfileSpec] = _build_registry()


def get_feature_profile(name: str) -> FeatureProfileSpec:
    """Return an immutable FeatureProfileSpec by canonical profile name."""
    if name not in FEATURE_PROFILES:
        raise KeyError(f"Unknown feature profile '{name}'. Available: {sorted(FEATURE_PROFILES)}")
    return FEATURE_PROFILES[name]


def list_feature_profiles() -> tuple[str, ...]:
    """Return all registered P1.2 feature profile names in deterministic order."""
    return tuple(FEATURE_PROFILES.keys())


# =====================================================================================================================
# Feature Registry V2 (DEC-PIT-001 / DEC-EXP-027) — 3-Gate Profiles (`e27_a_49` .. `e27_d_res_253`)
# =====================================================================================================================
# Strictly additive: P1.2 `FEATURE_PROFILES` & `list_feature_profiles()` remain byte-identical.

from credit_risk.features.on_demand import compute_odt_formula_hash  # noqa: E402
from credit_risk.features.pit_policy import compute_pit_policy_v2_hash  # noqa: E402
from credit_risk.features.pit_v2_contract import (  # noqa: E402
    CONTRACT_V2_VERSION,
    CONTRACTS_V2_BY_NAME,
    FeatureContractV2,
    get_e27_model_specs,
    get_e27_monotone_constraints,
)


@dataclass(frozen=True)
class FeatureProfileSpecV2:
    """Versioned, SHA-256-locked Feature Profile V2 with 3 orthogonal gates & tight ODT/PIT hash coupling."""

    profile_name: str
    config_id: str
    version: str
    track: str  # APPLICATION | RESEARCH
    date_offset_days: int
    description: str
    columns: tuple[FeatureContractV2, ...]
    monotone_constraints: tuple[int, ...]
    columns_sha256: str
    lineage_sha256: str
    monotone_constraints_sha256: str
    profile_signature_sha256: str
    pit_policy_v2_hash: str
    odt_formula_hash: str

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def dtypes_by_name(self) -> dict[str, str]:
        return {c.name: c.dtype for c in self.columns}


def _compute_v2_columns_sha256(columns: Sequence[FeatureContractV2]) -> str:
    payload = [[c.name, c.dtype] for c in columns]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _compute_v2_lineage_sha256(columns: Sequence[FeatureContractV2]) -> str:
    payload = [
        {
            "name": c.name,
            "dtype": c.dtype,
            "group": c.group,
            "pillar": c.pillar,
            "transform_class": c.transform_class.value,
            "source_columns": list(c.source_columns),
            "derived_from": list(c.derived_from),
            "pit_tier": c.pit_tier.value,
            "dq_status": c.dq_status.value,
            "drift_status": c.drift_status.value,
            "monotone_sign": c.monotone_sign,
            "snapshot_scope": c.snapshot_scope,
        }
        for c in columns
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _build_registry_v2() -> dict[str, FeatureProfileSpecV2]:
    pit_v2_hash = compute_pit_policy_v2_hash()
    odt_hash = compute_odt_formula_hash()
    specs = get_e27_model_specs()
    out: dict[str, FeatureProfileSpecV2] = {}
    for cfg_id, spec in specs.items():
        pname = str(spec["profile_name"])
        cols = tuple(CONTRACTS_V2_BY_NAME[n] for n in spec["features"])
        mono = tuple(get_e27_monotone_constraints(spec["features"]))
        cols_sha = _compute_v2_columns_sha256(cols)
        mono_sha = hashlib.sha256(json.dumps(list(mono), separators=(",", ":")).encode("utf-8")).hexdigest()
        sig_payload = {
            "profile_name": pname,
            "version": CONTRACT_V2_VERSION,
            "date_offset_days": int(spec["date_offset_days"]),
            "columns_sha256": cols_sha,
            "monotone_constraints_sha256": mono_sha,
        }
        profile_sig_sha = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        out[pname] = FeatureProfileSpecV2(
            profile_name=pname,
            config_id=cfg_id,
            version=CONTRACT_V2_VERSION,
            track=str(spec["track"]),
            date_offset_days=int(spec["date_offset_days"]),
            description=f"{cfg_id} ({spec['title']}, {len(cols)} features, offset={spec['date_offset_days']}d)",
            columns=cols,
            monotone_constraints=mono,
            columns_sha256=cols_sha,
            lineage_sha256=_compute_v2_lineage_sha256(cols),
            monotone_constraints_sha256=mono_sha,
            profile_signature_sha256=profile_sig_sha,
            pit_policy_v2_hash=pit_v2_hash,
            odt_formula_hash=odt_hash,
        )
    return out


FEATURE_PROFILES_V2: dict[str, FeatureProfileSpecV2] = _build_registry_v2()


def get_feature_profile_v2(name: str) -> FeatureProfileSpecV2:
    """Return an immutable FeatureProfileSpecV2 by canonical V2 profile name (`e27_*`)."""
    if name not in FEATURE_PROFILES_V2:
        raise KeyError(f"Unknown V2 feature profile '{name}'. Available: {sorted(FEATURE_PROFILES_V2)}")
    return FEATURE_PROFILES_V2[name]


def list_feature_profiles_v2() -> tuple[str, ...]:
    """Return all registered V2 feature profile names in deterministic order."""
    return tuple(FEATURE_PROFILES_V2.keys())


# =====================================================================================================================
# Multi-Representation Feature Store Profiles (DEC-EXP-028 — Tabular / Sequence / Set / Graph)
# =====================================================================================================================
# Strictly additive: P1.2 `FEATURE_PROFILES` & E27 `FEATURE_PROFILES_V2` remain byte-identical.

from credit_risk.features.representation_contracts import (  # noqa: E402
    ALL_REPRESENTATION_FGS,
    EREL_V2_RELEASE_ID,
    REP_CONTRACT_VERSION,
    RepresentationFeatureGroupSpec,
    RepresentationType,
    compute_representation_contract_hash,
)


@dataclass(frozen=True)
class RepresentationProfileSpecV2:
    """Versioned, SHA-256-locked multi-representation Feature View linking Feature Store groups to E28 models."""

    profile_name: str
    model_id: str
    representation_type: RepresentationType
    version: str
    release_id: str
    tabular_profile: str
    feature_groups: tuple[str, ...]
    active_only_track: bool
    pit_policy_v2_hash: str
    representation_contract_sha256: str
    profile_signature_sha256: str
    description: str


def _build_representation_profiles_v2() -> dict[str, RepresentationProfileSpecV2]:
    pit_hash = compute_pit_policy_v2_hash()
    rep_hash = compute_representation_contract_hash()
    fg_names = {fg.name for fg in ALL_REPRESENTATION_FGS}
    defs = (
        (
            "e28_tabular_199",
            "E28-A/E28-B",
            RepresentationType.TABULAR,
            "e27_d_199",
            (),
            "Tabular 199 E27-D matrix (Algorithm-level: LR & TabM-mini+PLE vs frozen E27-D LGBM)",
        ),
        (
            "e28_sequence_dual",
            "E28-C",
            RepresentationType.SEQUENCE,
            "e27_d_199",
            ("seq_applprev_pit_v2", "seq_cba2_active_monthly_pit_v2", "rep_case_meta_pit_v2"),
            "Dual-Stream Sequence View (applprev < T0+14d + Bureau A Active monthly < M0 + case_anchor)",
        ),
        (
            "e28_set_contracts_active",
            "E28-D",
            RepresentationType.SET,
            "e27_d_199",
            ("set_bureau_contracts_active_pit_v2", "rep_case_meta_pit_v2"),
            "Permutation-Invariant Active Bureau Contract Set View (0 Closed RES-G3 + case_anchor)",
        ),
        (
            "e28_graph_hetero_2hop",
            "E28-E",
            RepresentationType.GRAPH,
            "e27_d_199",
            (
                "seq_applprev_pit_v2",
                "set_bureau_contracts_active_pit_v2",
                "graph_payment_months_active_pit_v2",
                "rep_case_meta_pit_v2",
            ),
            "Hierarchical 2-Hop Case-Centric Ego-Graph View (PaymentMonth -> BureauContract <-> Case <-> PrevApp)",
        ),
    )
    out: dict[str, RepresentationProfileSpecV2] = {}
    for pname, mid, rtype, tab_p, fgs, desc in defs:
        missing = [g for g in fgs if g not in fg_names]
        if missing:
            raise ValueError(f"Representation profile '{pname}' references unknown feature groups: {missing}")
        sig_payload = {
            "profile_name": pname,
            "model_id": mid,
            "representation_type": rtype.value,
            "version": REP_CONTRACT_VERSION,
            "release_id": EREL_V2_RELEASE_ID,
            "tabular_profile": tab_p,
            "feature_groups": list(fgs),
            "pit_policy_v2_hash": pit_hash,
            "representation_contract_sha256": rep_hash,
        }
        sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        out[pname] = RepresentationProfileSpecV2(
            profile_name=pname,
            model_id=mid,
            representation_type=rtype,
            version=REP_CONTRACT_VERSION,
            release_id=EREL_V2_RELEASE_ID,
            tabular_profile=tab_p,
            feature_groups=fgs,
            active_only_track=True,
            pit_policy_v2_hash=pit_hash,
            representation_contract_sha256=rep_hash,
            profile_signature_sha256=sig,
            description=desc,
        )
    return out


REPRESENTATION_PROFILES_V2: dict[str, RepresentationProfileSpecV2] = _build_representation_profiles_v2()


def get_representation_profile_v2(name: str) -> RepresentationProfileSpecV2:
    """Return an immutable RepresentationProfileSpecV2 by canonical name (`e28_*`)."""
    if name not in REPRESENTATION_PROFILES_V2:
        raise KeyError(f"Unknown E28 representation profile '{name}'. Available: {sorted(REPRESENTATION_PROFILES_V2)}")
    return REPRESENTATION_PROFILES_V2[name]


def list_representation_profiles_v2() -> tuple[str, ...]:
    """Return all registered E28 representation profile names in deterministic order."""
    return tuple(REPRESENTATION_PROFILES_V2.keys())
