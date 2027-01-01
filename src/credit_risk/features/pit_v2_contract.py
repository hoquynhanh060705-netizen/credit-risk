"""DEC-EXP-027 Feature Contract V2 (`E27-v2.0`) — Reconciled 6-Profile Specification & 3-Gate Governance.

Pure Feature-layer contract (G12-clean: zero imports from api/models/experiments; G15-clean: zero TEST access).
Declares exact reconciled column contracts for:
  - E27-A     (49 features, offset=0d,  6/6 monotone, APPLICATION_STRICT_CONTROL)
  - E27-B0    (68 features, offset=0d,  6/6 monotone, APPLICATION_T0_SENSITIVITY_CONTROL)
  - E27-B     (68 features, offset=14d, 6/6 monotone, APPLICATION_CLEAN_CONTROL)
  - E27-C     (75 features, offset=14d, 6/6 monotone, APPLICATION_ACTD2_CONTROL — pure Active < M0)
  - E27-D     (199 features = 193 MIT + 6 ODT, offset=14d, 8/8 monotone, APPLICATION_EXTENDED_V2)
  - E27-D-RES (253 features = 199 + 54 Research-Only, offset=14d, 8/8 monotone, RESEARCH_EXTENDED_V2)

Governance invariants:
  - `POST-LOCKBOX EXPLORATORY`, `pit_certification: NONE`, `promotion: NONE`, `test_rows: 0`.
  - Three independent gates: Gate 1 (PIT Eligibility), Gate 2 (Data Quality), Gate 3 (Temporal Drift).
  - Hard-blocked sources (`CONFIRMED4`, `TAX5`, `other_1`) fail closed on import/validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Mapping, Sequence

from credit_risk.features.on_demand import ODT_CORE_4, ODT_EXTENDED_6, WHATIF_DEPENDENCY_GRAPH
from credit_risk.features.pit_policy import (
    DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    DYNAMIC_SNAPSHOT_CONTROLS_V2,
    PIT_CERTIFICATION_V2,
    check_dynamic_snapshot_eligibility,
)
from credit_risk.gold import feature_contract as fc
from credit_risk.silver.contracts import _CANONICAL_SCHEMAS

CONTRACT_V2_VERSION: str = "E27-v2.0"
DEC_ID_EXP027: str = "DEC-EXP-027"
EXPERIMENT_LABEL_EXP027: str = "POST-LOCKBOX EXPLORATORY"
PIT_CERTIFICATION_EXP027: str = PIT_CERTIFICATION_V2  # "NONE"
PROMOTION_STATUS_EXP027: str = "NONE"

MATCHED_COVERAGE_APPROVED_COUNT: int = 134_828  # Exact M0 <3% approved count on VALIDATION (59.4495%)
DECISION_CUT_APPROVE: float = 0.03
DECISION_CUT_DECLINE: float = 0.15
AC10_PSI_THRESHOLD: float = 0.25
AC10_MONITORED_FEATURES: tuple[str, ...] = ("p1_empl_tenure_t0d",)

# 6 Pre-registered Paired DeLong + Holm-Bonferroni comparison pairs (alpha = 0.05)
PREREGISTERED_E27_DELONG_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("E27_B_vs_E27_B0", "E27-B", "E27-B0"),
    ("E27_B_vs_E27_A", "E27-B", "E27-A"),
    ("E27_C_vs_E27_B", "E27-C", "E27-B"),
    ("E27_D_vs_E27_C", "E27-D", "E27-C"),
    ("E27_D_vs_M5", "E27-D", "M5"),
    ("E27_D_RES_vs_E27_D", "E27-D-RES", "E27-D"),
)

# Lean append-only Feature & Prediction Log schema (Feature Store.pdf Ch. 11 p. 330 & Ch. 14)
INFERENCE_FEATURE_LOG_SCHEMA: dict[str, str] = {
    "request_id": "VARCHAR",
    "case_id": "BIGINT",
    "logged_at_utc": "VARCHAR",
    "bundle_manifest_sha256": "VARCHAR",
    "profile_name": "VARCHAR",
    "profile_version": "VARCHAR",
    "odt_formula_hash": "VARCHAR",
    "passed_inputs_json": "VARCHAR",
    "odt_outputs_json": "VARCHAR",
    "raw_pd": "DOUBLE",
    "calibrated_pd": "DOUBLE",
    "is_whatif_simulation": "BOOLEAN",
}


class PITEvidenceTier(str, Enum):
    """Gate 1: Orthogonal Point-in-Time evidence tier (0 VERIFIED features on HC2024 due to I1)."""

    VERIFIED = "VERIFIED"
    AVAILABLE_BY_SEMANTICS = "AVAILABLE_BY_SEMANTICS"
    RECONSTRUCTED = "RECONSTRUCTED"
    PROVIDER_BACKED = "PROVIDER_BACKED"
    UNRESOLVED_I1 = "UNRESOLVED_I1"
    UNRESOLVED_NO_LEDGER = "UNRESOLVED_NO_LEDGER"
    UNRESOLVED_NO_TS = "UNRESOLVED_NO_TS"
    HARD_BLOCKED = "HARD_BLOCKED"


class DQGateStatus(str, Enum):
    """Gate 2: Orthogonal Data Quality gate (never fails for high missingness or low gain)."""

    PASS = "PASS"
    FAIL_EXACT_DUPLICATE = "FAIL_EXACT_DUPLICATE"
    FAIL_CONSTANT_OR_NEAR_DEAD = "FAIL_CONSTANT_OR_NEAR_DEAD"
    FAIL_PROTECTED_ATTRIBUTE = "FAIL_PROTECTED_ATTRIBUTE"
    FAIL_SCHEMA_OR_NONFINITE = "FAIL_SCHEMA_OR_NONFINITE"


class DriftGateStatus(str, Enum):
    """Gate 3: Orthogonal Temporal Stability / Regime Break gate."""

    STABLE = "STABLE"
    MONITOR_SHIFT = "MONITOR_SHIFT"
    FAIL_REGIME_BREAK = "FAIL_REGIME_BREAK"
    FAIL_TIME_EXTINCT_OR_LATE_TURNON = "FAIL_TIME_EXTINCT_OR_LATE_TURNON"


class TransformClass(str, Enum):
    """Feature Store.pdf Ch. 7 & Fallacy 3 three-way transformation classification."""

    MIT = "MIT"
    MIT_MDT = "MIT+MDT"
    ODT = "ODT"


APPLICATION_ALLOWED_PIT_TIERS: frozenset[PITEvidenceTier] = frozenset(
    {
        PITEvidenceTier.AVAILABLE_BY_SEMANTICS,
        PITEvidenceTier.RECONSTRUCTED,
        PITEvidenceTier.PROVIDER_BACKED,
        PITEvidenceTier.UNRESOLVED_I1,
    }
)
APPLICATION_ALLOWED_DRIFT_GATES: frozenset[DriftGateStatus] = frozenset(
    {DriftGateStatus.STABLE, DriftGateStatus.MONITOR_SHIFT}
)
RESEARCH_ALLOWED_PIT_TIERS: frozenset[PITEvidenceTier] = APPLICATION_ALLOWED_PIT_TIERS | {
    PITEvidenceTier.UNRESOLVED_NO_LEDGER
}
RESEARCH_ALLOWED_DRIFT_GATES: frozenset[DriftGateStatus] = APPLICATION_ALLOWED_DRIFT_GATES | {
    DriftGateStatus.FAIL_REGIME_BREAK
}


@dataclass(frozen=True)
class FeatureContractV2:
    """Complete column-level specification under PIT Policy V2 & Feature Store Batch FTI."""

    name: str
    group: str
    pillar: str  # P1..P6
    dtype: str  # float32 | category
    transform_class: TransformClass
    grain: str
    source_tables: tuple[str, ...]
    source_columns: tuple[str, ...]
    derived_from: tuple[str, ...]
    pit_tier: PITEvidenceTier
    dq_status: DQGateStatus
    drift_status: DriftGateStatus
    null_policy: str
    whatif_dependency: str
    monotone_sign: int
    snapshot_scope: str | None
    formula: str
    version: str = CONTRACT_V2_VERSION


def _f(
    name: str,
    group: str,
    pillar: str,
    dtype: str,
    tc: TransformClass,
    pit: PITEvidenceTier,
    srcs: tuple[str, ...],
    *,
    derived: tuple[str, ...] = (),
    drift: DriftGateStatus = DriftGateStatus.STABLE,
    null_policy: str = "NULL_WHEN_UNOBSERVED",
    whatif: str = "NONE",
    mono: int = 0,
    snap: str | None = None,
    formula: str = "",
) -> FeatureContractV2:
    tbls: list[str] = []
    for s in srcs:
        t = s.split(".", 1)[0]
        if t not in tbls:
            tbls.append(t)
    return FeatureContractV2(
        name=name,
        group=group,
        pillar=pillar,
        dtype=dtype,
        transform_class=tc,
        grain="case_id",
        source_tables=tuple(tbls),
        source_columns=srcs,
        derived_from=derived,
        pit_tier=pit,
        dq_status=DQGateStatus.PASS,
        drift_status=drift,
        null_policy=null_policy,
        whatif_dependency=whatif,
        monotone_sign=mono,
        snapshot_scope=snap,
        formula=formula or name,
    )


_MIT = TransformClass.MIT
_MIT_MDT = TransformClass.MIT_MDT
_ODT = TransformClass.ODT
_AVAIL = PITEvidenceTier.AVAILABLE_BY_SEMANTICS
_RECON = PITEvidenceTier.RECONSTRUCTED
_PROV = PITEvidenceTier.PROVIDER_BACKED
_UNR_I1 = PITEvidenceTier.UNRESOLVED_I1
_UNR_NL = PITEvidenceTier.UNRESOLVED_NO_LEDGER
_STAB = DriftGateStatus.STABLE
_MON = DriftGateStatus.MONITOR_SHIFT
_RBRK = DriftGateStatus.FAIL_REGIME_BREAK

# =====================================================================================================================
# Exact 199 Application Features (`E27-D`) = 193 MIT (180 float32 + 13 category via MDT) + 6 ODT
# =====================================================================================================================
E27_D_CONTRACTS: tuple[FeatureContractV2, ...] = (
    # ---- G1: static_0 Current Application Terms (11) — P6 ----
    _f("requested_credit_amount", "G1_static0_terms", "P6", "float32", _MIT, _AVAIL, ("static_0.credamount_770A",), whatif="PASSED_INPUT", mono=1, formula="CAST(credamount_770A AS FLOAT)"),
    _f("requested_annuity", "G1_static0_terms", "P6", "float32", _MIT, _AVAIL, ("static_0.annuity_780A",), whatif="PASSED_OR_AMORTIZED", mono=1, formula="CAST(annuity_780A AS FLOAT)"),
    _f("static_pmtnum_254L", "G1_static0_terms", "P6", "float32", _MIT, _AVAIL, ("static_0.pmtnum_254L",), whatif="PASSED_TERM_INVARIANT_PROPORTIONAL", mono=0, formula="CAST(pmtnum_254L AS FLOAT)"),
    _f("implied_repay_multiple", "G1_static0_terms", "P6", "float32", _ODT, _AVAIL, (), derived=("requested_annuity", "static_pmtnum_254L", "requested_credit_amount"), whatif="ODT_PROPORTIONAL_BIT_INVARIANT", mono=0, formula="(requested_annuity * static_pmtnum_254L) / requested_credit_amount"),
    _f("static_card_type", "G1_static0_terms", "P6", "category", _MIT_MDT, _AVAIL, ("static_0.cardtype_51L",), formula="CAST(cardtype_51L AS VARCHAR)"),
    _f("static_credit_type", "G1_static0_terms", "P6", "category", _MIT_MDT, _AVAIL, ("static_0.credtype_322L",), formula="CAST(credtype_322L AS VARCHAR)"),
    _f("static_application_process_type", "G1_static0_terms", "P6", "category", _MIT_MDT, _AVAIL, ("static_0.twobodfilling_608L",), formula="CAST(twobodfilling_608L AS VARCHAR)"),
    _f("static_init_tx_code", "G1_static0_terms", "P6", "category", _MIT_MDT, _AVAIL, ("static_0.inittransactioncode_186L",), formula="CAST(inittransactioncode_186L AS VARCHAR)"),
    _f("static_init_tx_amount", "G1_static0_terms", "P6", "float32", _MIT, _AVAIL, ("static_0.inittransactionamount_650A",), formula="CAST(inittransactionamount_650A AS FLOAT)"),
    _f("static_downpmt_116A", "G1_static0_terms", "P6", "float32", _MIT, _AVAIL, ("static_0.downpmt_116A",), formula="CAST(downpmt_116A AS FLOAT)"),
    _f("static_price_1097A", "G1_static0_terms", "P6", "float32", _MIT, _AVAIL, ("static_0.price_1097A",), formula="CAST(price_1097A AS FLOAT)"),

    # ---- G2: Repayment Capacity Ratios (6) — P1 ----
    _f("debt_service_ratio", "G2_capacity_ratios", "P1", "float32", _ODT, _UNR_I1, (), derived=("requested_annuity", "main_monthly_income"), null_policy="NULL_WHEN_INCOME_LT_1000", whatif="ODT_DIRECT(A,I)", mono=1, formula="gold_round4(requested_annuity / main_monthly_income) IF income >= 1000"),
    _f("credit_to_income_ratio", "G2_capacity_ratios", "P1", "float32", _ODT, _UNR_I1, (), derived=("requested_credit_amount", "main_monthly_income"), null_policy="NULL_WHEN_INCOME_LT_1000", whatif="ODT_DIRECT(P,I)", mono=1, formula="gold_round4(requested_credit_amount / main_monthly_income) IF income >= 1000"),
    _f("net_income_after_req_annuity", "G2_capacity_ratios", "P1", "float32", _ODT, _UNR_I1, (), derived=("main_monthly_income", "requested_annuity"), null_policy="NULL_WHEN_INCOME_LT_1000", whatif="ODT_DIRECT(I,A)", mono=-1, formula="(main_monthly_income - requested_annuity) IF income >= 1000"),
    _f("ratio_internal_total_debt_to_income_t0d", "G2_capacity_ratios", "P1", "float32", _ODT, _UNR_I1, (), derived=("ap_outdebt_sum_t0d", "requested_credit_amount", "main_monthly_income"), null_policy="NULL_WHEN_INCOME_LT_1000", whatif="ODT_DIRECT(ap_outdebt,P,I)", mono=1, snap="applprev_1_behavior_debt", formula="(max(ap_outdebt_sum_t0d,0) + requested_credit_amount) / (12 * main_monthly_income)"),
    _f("ratio_internal_currdebt_to_outdebt_t0d", "G2_capacity_ratios", "P1", "float32", _MIT, _PROV, (), derived=("ap_currdebt_sum_t0d", "ap_outdebt_sum_t0d"), null_policy="NULL_WHEN_DENOM_LE_0", snap="applprev_1_behavior_debt", formula="ap_currdebt_sum_t0d / NULLIF(ap_outdebt_sum_t0d, 0)"),
    _f("total_monthly_obligations_to_income_t0d", "G2_capacity_ratios", "P1", "float32", _ODT, _UNR_I1, (), derived=("requested_annuity", "cba_act_instl_sum_t0d", "main_monthly_income"), null_policy="NULL_WHEN_INCOME_LT_1000", whatif="ODT_DIRECT(A,cba_instl,I)", mono=1, snap="cba1_active_snapshot", formula="(requested_annuity + max(cba_act_instl_sum_t0d,0)) / main_monthly_income"),

    # ---- G3: applprev_1 Immutable Events (< T0_eff) (25: 23 P2 + 2 P5) ----
    _f("d01_applprev_record_count", "G3_applprev_events", "P2", "float32", _MIT, _RECON, ("applprev_1.creationdate_885D",), null_policy="ZERO_WHEN_ABSENT", formula="COUNT(*) FILTER (creationdate_885D < T0_eff)"),
    *(
        _f(
            f"d01_applprev_{m}_{agg}", "G3_applprev_events", "P2", "float32", _MIT, _RECON,
            (f"applprev_1.{m}", "applprev_1.creationdate_885D"),
            null_policy="ZERO_WHEN_ABSENT" if agg == "nonnull_count" else "NULL_WHEN_UNOBSERVED",
            formula=f"{'COUNT' if agg == 'nonnull_count' else agg.upper()}({m}) FILTER (creationdate_885D < T0_eff)",
        )
        for m in ("annuity_853A", "credamount_590A")
        for agg in ("nonnull_count", "sum", "avg", "min", "max")
    ),
    _f("rep_ap_non_approval_rate_t0d", "G3_applprev_events", "P2", "float32", _MIT, _RECON, ("applprev_1.creationdate_885D", "applprev_1.approvaldate_319D"), formula="1 - COUNT(approvaldate_319D < T0_eff) / COUNT(*)"),
    _f("rep_ap_activated_cnt_t0d", "G3_applprev_events", "P2", "float32", _MIT, _RECON, ("applprev_1.creationdate_885D", "applprev_1.dateactivated_425D"), null_policy="ZERO_WHEN_ABSENT", formula="COUNT(*) FILTER (creationdate_885D < T0_eff AND dateactivated_425D < T0_eff)"),
    *(
        _f(
            f"rep_ap_sched_rem_principal_{agg}_t0d", "G3_applprev_events", "P2", "float32", _MIT, _RECON,
            ("applprev_1.credamount_590A", "applprev_1.pmtnum_8L", "applprev_1.firstnonzeroinstldate_307D", "applprev_1.dateactivated_425D", "applprev_1.creationdate_885D"),
            formula=f"{agg.upper()}(scheduled_remaining_principal_at_T0_eff)",
        )
        for agg in ("sum", "avg", "max")
    ),
    _f("rep_ap_empl_tenure_days_t0d", "G3_applprev_events", "P5", "float32", _MIT, _RECON, ("applprev_1.employedfrom_700D", "applprev_1.creationdate_885D"), formula="DATEDIFF('day', latest_employedfrom_700D, T0_eff)"),
    _f("ap_empl_tenure_to_working_age_ratio_t0d", "G3_applprev_events", "P5", "float32", _MIT, _RECON, ("applprev_1.employedfrom_700D", "person_1.birth_259D"), derived=("rep_ap_empl_tenure_days_t0d", "applicant_age"), formula="rep_ap_empl_tenure_days_t0d / NULLIF((applicant_age - 18) * 365.25, 0)"),
    *(
        _f(f"ap_cnt_{w}d_t0d", "G3_applprev_events", "P2", "float32", _MIT, _RECON, ("applprev_1.creationdate_885D",), null_policy="ZERO_WHEN_ABSENT", formula=f"COUNT(*) FILTER (creationdate_885D IN [T0_eff - {w}d, T0_eff))")
        for w in (30, 90, 180, 365)
    ),
    _f("ap_recency_days_t0d", "G3_applprev_events", "P2", "float32", _MIT, _RECON, ("applprev_1.creationdate_885D",), formula="DATEDIFF('day', MAX(creationdate_885D), T0_eff)"),
    _f("ap_rel_tenure_days_t0d", "G3_applprev_events", "P2", "float32", _MIT, _RECON, ("applprev_1.creationdate_885D",), formula="DATEDIFF('day', MIN(creationdate_885D), T0_eff)"),
    _f("ap_inter_arrival_median_days", "G3_applprev_events", "P2", "float32", _MIT, _RECON, ("applprev_1.creationdate_885D",), formula="MEDIAN(DATEDIFF('day', prev_885D, curr_885D))"),

    # ---- G4: applprev_1 Clean Behavior & Internal Debt (< T0_eff, 0 mask) (20: 17 P2 + 3 P4) ----
    _f("ap_maxdpd_tol_t0d", "G4_applprev_behavior", "P4", "float32", _MIT, _PROV, ("applprev_1.maxdpdtolerance_577P", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(maxdpdtolerance_577P) FILTER (creationdate_885D < T0_eff)"),
    _f("ap_avgdpd_tol_t0d", "G4_applprev_behavior", "P4", "float32", _MIT, _PROV, ("applprev_1.maxdpdtolerance_577P", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="AVG(maxdpdtolerance_577P) FILTER (creationdate_885D < T0_eff)"),
    _f("ap_actualdpd_max_t0d", "G4_applprev_behavior", "P4", "float32", _MIT, _PROV, ("applprev_1.actualdpd_943P", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(actualdpd_943P) FILTER (creationdate_885D < T0_eff)"),
    _f("ap_currdebt_sum_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.currdebt_94A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="SUM(currdebt_94A) FILTER (creationdate_885D < T0_eff)"),
    _f("ap_currdebt_max_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.currdebt_94A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(currdebt_94A) FILTER (creationdate_885D < T0_eff)"),
    _f("ap_outdebt_sum_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.outstandingdebt_522A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", whatif="INFERENCE_HELPER_FOR_INT_DEBT_RATIO", formula="SUM(outstandingdebt_522A) FILTER (creationdate_885D < T0_eff)"),
    _f("ap_outdebt_max_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.outstandingdebt_522A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(outstandingdebt_522A) FILTER (creationdate_885D < T0_eff)"),
    _f("ap_denied_rate_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.status_219L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="AVG(status_219L = 'D') FILTER (creationdate_885D < T0_eff)"),
    _f("ap_cancelled_rate_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.status_219L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="AVG(status_219L = 'T') FILTER (creationdate_885D < T0_eff)"),
    _f("ap_denied_9m_cnt_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.status_219L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="COUNT(*) FILTER (status_219L = 'D' AND 885D IN [T0_eff-270d, T0_eff))"),
    _f("ap_reject_reason_nunique_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.rejectreason_755M", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="COUNT(DISTINCT rejectreason_755M) FILTER (885D < T0_eff)"),
    _f("ap_closed_k_cnt_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.status_219L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="COUNT(*) FILTER (status_219L = 'K' AND 885D < T0_eff)"),
    _f("ap_active_a_cnt_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.status_219L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="COUNT(*) FILTER (status_219L = 'A' AND 885D < T0_eff)"),
    _f("ap_credacc_lmt_max_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.credacc_credlmt_575A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(credacc_credlmt_575A)"),
    _f("ap_credacc_bal_max_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.credacc_actualbalance_314A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(credacc_actualbalance_314A)"),
    _f("ap_credacc_maxhisbal_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.credacc_maxhisbal_375A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(credacc_maxhisbal_375A)"),
    _f("ap_credacc_tx_sum_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.credacc_transactions_402L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="SUM(credacc_transactions_402L)"),
    _f("ap_tenor_mean_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.tenor_203L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="AVG(tenor_203L)"),
    _f("ap_tenor_max_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.tenor_203L", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="MAX(tenor_203L)"),
    _f("ap_downpmt_mean_t0d", "G4_applprev_behavior", "P2", "float32", _MIT, _PROV, ("applprev_1.downpmt_134A", "applprev_1.creationdate_885D"), snap="applprev_1_behavior_debt", formula="AVG(downpmt_134A)"),

    # ---- G5: static_cb_0 Bureau Queries & Scores (21) — P3 ----
    _f("bureau_queries_past_30d", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.days30_165L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau", formula="CAST(days30_165L AS FLOAT)"),
    _f("scb_days90_310L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.days90_310L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau", formula="CAST(days90_310L AS FLOAT)"),
    _f("scb_days120_123L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.days120_123L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau", formula="CAST(days120_123L AS FLOAT)"),
    _f("scb_days180_256L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.days180_256L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau", formula="CAST(days180_256L AS FLOAT)"),
    _f("bureau_total_queries", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.numberofqueries_373L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau", formula="CAST(numberofqueries_373L AS FLOAT)"),
    _f("ratio_query_intensity_30d", "G5_static_cb0", "P3", "float32", _MIT, _PROV, (), derived=("bureau_queries_past_30d", "bureau_total_queries"), snap="static_cb_0_bureau", formula="bureau_queries_past_30d / NULLIF(bureau_total_queries, 0)"),
    _f("ratio_query_30d_to_180d", "G5_static_cb0", "P3", "float32", _MIT, _PROV, (), derived=("bureau_queries_past_30d", "scb_days180_256L"), snap="static_cb_0_bureau", formula="bureau_queries_past_30d / NULLIF(scb_days180_256L, 0)"),
    _f("scb_firstquarter_103L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.firstquarter_103L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_secondquarter_766L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.secondquarter_766L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_thirdquarter_1082L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.thirdquarter_1082L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_fourthquarter_440L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.fourthquarter_440L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("bureau_risk_score", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.riskassesment_940T", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau", formula="TRY_CAST(riskassesment_940T AS FLOAT)"),
    _f("scb_riskassesment_302T", "G5_static_cb0", "P3", "category", _MIT_MDT, _PROV, ("static_cb_0.riskassesment_302T", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_education_1103M", "G5_static_cb0", "P3", "category", _MIT_MDT, _PROV, ("static_cb_0.education_1103M", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_maritalst_385M", "G5_static_cb0", "P3", "category", _MIT_MDT, _PROV, ("static_cb_0.maritalst_385M", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_fortoday_1092L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.fortoday_1092L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_forweek_528L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.forweek_528L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_formonth_535L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.formonth_535L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_forquarter_634L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.forquarter_634L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_foryear_850L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.foryear_850L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),
    _f("scb_for3years_504L", "G5_static_cb0", "P3", "float32", _MIT, _PROV, ("static_cb_0.for3years_504L", "static_cb_0.responsedate_1012D"), snap="static_cb_0_bureau"),

    # ---- G6: credit_bureau_a_1 Active (< T0_eff) (38: 28 P3 + 10 P4) ----
    _f("cba_active_limit_observed_count", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.credlmt_935A", "credit_bureau_a_1.dateofcredstart_739D"), null_policy="ZERO_WHEN_ABSENT", snap="cba1_active_snapshot"),
    _f("cba_active_credit_limit_max", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.credlmt_935A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_active_total_amount_max", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.totalamount_996A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_active_outstanding_max", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaloutstanddebtvalue_39A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_active_overdue_max", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaldebtoverduevalue_178A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_active_monthly_instalment_mean", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.monthlyinstlamount_332A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_active_monthly_instalment_max", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.monthlyinstlamount_332A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_contract_status_distinct_count", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.contractst_545M", "credit_bureau_a_1.dateofcredstart_739D"), null_policy="ZERO_WHEN_ABSENT", snap="cba1_active_snapshot"),
    _f("cba_active_credit_purpose_distinct_count", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.purposeofcred_426M", "credit_bureau_a_1.dateofcredstart_739D"), null_policy="ZERO_WHEN_ABSENT", snap="cba1_active_snapshot"),
    _f("ratio_overdue_to_credit_limit", "G6_cba1_active", "P3", "float32", _MIT, _PROV, (), derived=("cba_active_overdue_max", "cba_active_credit_limit_max"), snap="cba1_active_snapshot", formula="cba_active_overdue_max / NULLIF(cba_active_credit_limit_max, 0)"),
    _f("cba_act_cnt_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.dateofcredstart_739D",), null_policy="ZERO_WHEN_ABSENT", snap="cba1_active_snapshot"),
    _f("cba_act_credlmt_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.credlmt_935A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_totalamt_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.totalamount_996A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_outstand_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaloutstanddebtvalue_39A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_debtoutstand_525_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.debtoutstand_525A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_outamt_362_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.outstandingamount_362A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_residual_856_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.residualamount_856A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_instl_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.monthlyinstlamount_332A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot", whatif="INFERENCE_HELPER_FOR_TOTAL_OBLIGATIONS"),
    _f("cba_act_util_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaloutstanddebtvalue_39A", "credit_bureau_a_1.credlmt_935A", "credit_bureau_a_1.totalamount_996A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_rem_instl_ratio_mean_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.numberofoutstandinstls_59L", "credit_bureau_a_1.numberofinstls_320L", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_elapsed_mat_ratio_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.dateofcredstart_739D", "credit_bureau_a_1.dateofcredend_289D"), snap="cba1_active_snapshot"),
    _f("cba_act_oldest_days_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.dateofcredstart_739D",), snap="cba1_active_snapshot"),
    _f("cba_act_newest_days_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.dateofcredstart_739D",), snap="cba1_active_snapshot"),
    _f("cba_act_new_6m_cnt_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.dateofcredstart_739D",), null_policy="ZERO_WHEN_ABSENT", snap="cba1_active_snapshot"),
    _f("cba_act_fininst_nunique_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.financialinstitution_591M", "credit_bureau_a_1.dateofcredstart_739D"), null_policy="ZERO_WHEN_ABSENT", snap="cba1_active_snapshot"),
    _f("cba_act_numcontrs_258_max_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.numberofcontrsvalue_258L", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_prolong_sum_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.prolongationcount_1120L", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_nomrate_mean_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.nominalrate_281L", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_aer_mean_t0d", "G6_cba1_active", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.annualeffectiverate_199L", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_dpdmax_139P_max_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.dpdmax_139P", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_dpdmax_139P_mean_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.dpdmax_139P", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_ovdmax_155_max_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.overdueamountmax_155A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_ovdmax2_14_max_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.overdueamountmax2_14A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_numovdinstlmax_1039_max_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.numberofoverdueinstlmax_1039L", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_numovdinstl_725_max_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.numberofoverdueinstls_725L", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_ovdamt_659_max_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.overdueamount_659A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_debtoverdue_47_max_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.debtoverdue_47A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),
    _f("cba_act_overdue_sum_t0d", "G6_cba1_active", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaldebtoverduevalue_178A", "credit_bureau_a_1.dateofcredstart_739D"), snap="cba1_active_snapshot"),

    # ---- G7: credit_bureau_b_1 (< T0_eff) (23: 19 P3 + 4 P4) ----
    _f("cbb_record_count", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.contractdate_551D",), null_policy="ZERO_WHEN_ABSENT", snap="cbb1_snapshot"),
    _f("cbb_active_credit_amount_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.amount_1115A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_active_limit_observed_count", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.credlmt_1052A", "credit_bureau_b_1.contractdate_551D"), null_policy="ZERO_WHEN_ABSENT", snap="cbb1_snapshot"),
    _f("cbb_active_credit_limit_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.credlmt_1052A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_closed_credit_limit_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.credlmt_228A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_outstanding_debt_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.debtvalue_227A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_unpaid_debt_max", "G7_cbb1", "P4", "float32", _MIT, _PROV, ("credit_bureau_b_1.debtpastduevalue_732A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_active_residual_amount_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.residualamount_3940956A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_active_guaranteed_residual_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.residualamount_127A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_active_instalment_mean", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.instlamount_892A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_active_instalment_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.instlamount_892A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_active_secured_total_amount_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.totalamount_503A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_closed_secured_total_amount_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.totalamount_881A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_active_overdue_amount_max", "G7_cbb1", "P4", "float32", _MIT, _PROV, ("credit_bureau_b_1.overdueamountmax_950A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_reported_credit_quantity_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.credquantity_1099L", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_reported_closed_credit_quantity_max", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.credquantity_984L", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_contract_status_distinct_count", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.contractst_516M", "credit_bureau_b_1.contractdate_551D"), null_policy="ZERO_WHEN_ABSENT", snap="cbb1_snapshot"),
    _f("cbb_active_credit_purpose_distinct_count", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.purposeofcred_722M", "credit_bureau_b_1.contractdate_551D"), null_policy="ZERO_WHEN_ABSENT", snap="cbb1_snapshot"),
    _f("cbb_dpdmax_851P_max_t0d", "G7_cbb1", "P4", "float32", _MIT, _PROV, ("credit_bureau_b_1.dpdmax_851P", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_pmtdpd_1135P_max_t0d", "G7_cbb1", "P4", "float32", _MIT, _PROV, ("credit_bureau_b_1.pmtdaysoverdue_1135P", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_eir_mean_t0d", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.interestrateyearly_538L", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_debt_sum_t0d", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.debtvalue_227A", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),
    _f("cbb_pmtnumpending_max_t0d", "G7_cbb1", "P3", "float32", _MIT, _PROV, ("credit_bureau_b_1.pmtnumpending_403L", "credit_bureau_b_1.contractdate_551D"), snap="cbb1_snapshot"),

    # ---- G8: credit_bureau_a_2 Active (< M0) (30) — P4 ----
    *(
        _f(f"cba2_{col}_parent_{st}", "G8_cba2_active", "P4", "float32", _MIT, _RECON, (f"credit_bureau_a_2.{col}", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T"))
        for col in ("pmts_dpd_1073P", "pmts_overdue_1140A")
        for st in ("max_max", "mean_mean", "mean_std")
    ),
    _f("cba2_collater_typofvalofguarant_298M_parent_distinct_mean", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.collater_typofvalofguarant_298M", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_collaterals_typeofguarante_669M_parent_distinct_mean", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.collaterals_typeofguarante_669M", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_subjectroles_name_838M_parent_distinct_mean", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.subjectroles_name_838M", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    *(
        _f(
            f"cba2_act_{metric}_{w}m_{suffix}", "G8_cba2_active", "P4", "float32", _MIT, _RECON,
            (f"credit_bureau_a_2.{'pmts_dpd_1073P' if metric == 'dpd' else 'pmts_overdue_1140A'}", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T"),
        )
        for w in (3, 6, 12)
        for metric, suffix in (("dpd", "max"), ("dpd", "mean"), ("dpd_gt0", "share"), ("ovd", "max"))
    ),
    _f("cba2_act_clean_streak_recent_months", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_act_dpd_gt0_month_share", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_act_dpd_ge30_share", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_act_dpd_trend_3m_vs_prev3m", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_act_dpd_trend_6m_vs_prev6m", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_act_relapse_flag", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("dpd_act_6m_to_lifetime_ratio", "G8_cba2_active", "P4", "float32", _MIT, _RECON, (), derived=("cba2_act_dpd_6m_max", "cba2_pmts_dpd_1073P_parent_max_max"), formula="(cba2_act_dpd_6m_max + 1.0) / (cba2_pmts_dpd_1073P_parent_max_max + 1.0)"),
    _f("cba2_act_collater_val_max", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.collater_valueofguarantee_1124L", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),
    _f("cba2_act_collater_val_sum", "G8_cba2_active", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.collater_valueofguarantee_1124L", "credit_bureau_a_2.pmts_year_1139T", "credit_bureau_a_2.pmts_month_158T")),

    # ---- G9: credit_bureau_b_2 (< M0) (8) — P4 ----
    _f("cbb2_observed_parent_count", "G9_cbb2", "P4", "float32", _MIT, _RECON, ("credit_bureau_b_2.pmts_date_1107D",), null_policy="ZERO_WHEN_ABSENT"),
    _f("cbb2_mean_child_rows_per_parent", "G9_cbb2", "P4", "float32", _MIT, _RECON, ("credit_bureau_b_2.pmts_date_1107D",), null_policy="ZERO_WHEN_ABSENT"),
    *(
        _f(f"cbb2_{col}_parent_{st}", "G9_cbb2", "P4", "float32", _MIT, _RECON, (f"credit_bureau_b_2.{col}", "credit_bureau_b_2.pmts_date_1107D"))
        for col in ("pmts_dpdvalue_108P", "pmts_pmtsoverdue_635A")
        for st in ("max_max", "mean_mean", "mean_std")
    ),

    # ---- G10: person_1 Profile & Demographics (17: 1 P1 + 16 P5) ----
    _f("main_monthly_income", "G10_person1", "P1", "float32", _MIT, _UNR_I1, ("person_1.mainoccupationinc_384A",), whatif="PASSED_INPUT", mono=-1, formula="mainoccupationinc_384A at num_group1 = 0"),
    _f("applicant_age", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.birth_259D",), null_policy="NULL_WHEN_FUTURE_OR_MISSING_DOB", formula="dob_safe_age_years(birth_259D, t0_date, offset=0)"),
    _f("income_source_type", "G10_person1", "P5", "category", _MIT_MDT, _UNR_I1, ("person_1.incometype_1044T",)),
    _f("education_level", "G10_person1", "P5", "category", _MIT_MDT, _UNR_I1, ("person_1.education_927M",)),
    _f("marital_status", "G10_person1", "P5", "category", _MIT_MDT, _UNR_I1, ("person_1.familystate_447L", "person_1.maritalst_703L")),
    _f("employment_length", "G10_person1", "P5", "category", _MIT_MDT, _UNR_I1, ("person_1.empl_employedtotal_800L",)),
    _f("person_applicant_children_max", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.childnum_185L",)),
    _f("person_record_count", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.num_group1",), null_policy="ZERO_WHEN_ABSENT"),
    _f("person_contact_role_nunique", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.role_1084L",), null_policy="ZERO_WHEN_ABSENT"),
    _f("person_relationship_415_nunique", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.relationshiptoclient_415T",), null_policy="ZERO_WHEN_ABSENT"),
    _f("person_education_nunique", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.education_927M",), null_policy="ZERO_WHEN_ABSENT"),
    _f("person_reference_contact_observed_count", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.isreference_387L",), null_policy="ZERO_WHEN_ABSENT"),
    _f("person_remitter_observed_count", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.remitter_829L",), null_policy="ZERO_WHEN_ABSENT"),
    _f("person_main_income_missing_ratio", "G10_person1", "P5", "float32", _MIT, _UNR_I1, ("person_1.mainoccupationinc_384A",)),
    _f("p1_empl_tenure_t0d", "G10_person1", "P5", "float32", _MIT, _PROV, ("person_1.empl_employedfrom_271D",), drift=_MON, formula="DATEDIFF('day', empl_employedfrom_271D, T0_eff) at num_group1=0 FILTER (< T0_eff)"),
    _f("p1_empl_industry", "G10_person1", "P5", "category", _MIT_MDT, _UNR_I1, ("person_1.empl_industry_691L",)),
    _f("p1_language", "G10_person1", "P5", "category", _MIT_MDT, _UNR_I1, ("person_1.language1_981M",)),
)

# =====================================================================================================================
# Exact 54 Research-Only Features (`E27-D-RES` = 199 + 54 = 253) — Strictly Excluded from Application
# =====================================================================================================================
E27_RES_ONLY_CONTRACTS: tuple[FeatureContractV2, ...] = (
    # ---- RES-G1: 12 UNRESOLVED18 static_0 without event log (P5) ----
    _f("static_same_mobile_person_count", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.mobilephncnt_593L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_home_phone_count", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.homephncnt_628L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_same_email_application_count", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.applicationcnt_361L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_same_employer_applications_30d", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.applicationscnt_464L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_same_employer_applications_7d", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.applicationscnt_629L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_same_mobile_application_count", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.applicationscnt_867L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_same_phone_application_count", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.applicationscnt_1086L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_previous_annuity_max", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.maxannuity_159A",), snap="static_0_unresolved18_no_ledger"),
    _f("static_historical_principal_debt_max", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.maxdebt4_972A",), snap="static_0_unresolved18_no_ledger"),
    _f("static_demographic_change_flag", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.equalitydataagreement_891L",), snap="static_0_unresolved18_no_ledger"),
    _f("static_employment_length_change_flag", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.equalityempfrom_62L",), snap="static_0_unresolved18_no_ledger"),
    _f("num_dependents", "RES_G1", "P5", "float32", _MIT, _UNR_NL, ("static_0.lastdependentsnum_448L", "person_1.childnum_185L"), snap="static_0_unresolved18_no_ledger"),

    # ---- RES-G2: 21 static_0 stable repayment/DPD snapshots + eir_270L (20 P4 + 1 P6) ----
    *(
        _f(f"s0_{col}", "RES_G2", "P4", "float32", _MIT, _UNR_NL, (f"static_0.{col}",), snap="static_0_repayment_dpd_no_ledger")
        for col in (
            "maxdpdlast3m_392P", "maxdpdlast6m_474P", "maxdpdlast9m_1059P", "maxdpdlast12m_727P", "maxdpdlast24m_143P",
            "maxdpdtolerance_374P", "avgdbddpdlast24m_3658932P", "avgdpdtolclosure24_3658938P", "avgmaxdpdlast9m_3716943P",
            "maxdbddpdlast1m_3658939P", "maxdbddpdtollast12m_3658940P", "mindbddpdlast24m_3658935P",
            "pctinstlsallpaidearl3d_427L", "pctinstlsallpaidlate1d_3546856L", "pctinstlsallpaidlate4d_3546849L",
            "pctinstlsallpaidlate6d_3546844L", "pctinstlsallpaidlat10d_839L",
            "numinstlsallpaid_934L", "numinstlswithdpd10_728L", "monthsannuity_845L",
        )
    ),
    _f("s0_eir_270L", "RES_G2", "P6", "float32", _MIT, _UNR_NL, ("static_0.eir_270L",), snap="static_0_repayment_dpd_no_ledger", formula="CAST(eir_270L AS FLOAT) [pricing-endogenous Research-Only]"),

    # ---- RES-G3: 21 Bureau A Closed (< T0_eff / < M0) & e08 (7 P3 + 14 P4) ----
    _f("cba_closed_limit_observed_count", "RES_G3", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.credlmt_230A", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, null_policy="ZERO_WHEN_ABSENT", snap="cba_closed_regime_break"),
    _f("cba_closed_credit_limit_max", "RES_G3", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.credlmt_230A", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("cba_closed_total_amount_max", "RES_G3", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.totalamount_6A", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("cba_closed_outstanding_max", "RES_G3", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaloutstanddebtvalue_668A", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("cba_closed_overdue_max", "RES_G3", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaldebtoverduevalue_718A", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("cba_closed_monthly_instalment_mean", "RES_G3", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.monthlyinstlamount_674A", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("cba_closed_status_distinct_count", "RES_G3", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.contractst_964M", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, null_policy="ZERO_WHEN_ABSENT", snap="cba_closed_regime_break"),
    _f("cba_closed_credit_purpose_distinct_count", "RES_G3", "P3", "float32", _MIT, _PROV, ("credit_bureau_a_1.purposeofcred_874M", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, null_policy="ZERO_WHEN_ABSENT", snap="cba_closed_regime_break"),
    _f("cba_cls_dpdmax_757P_max_t0d", "RES_G3", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.dpdmax_757P", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, snap="cba_closed_regime_break"),
    *(
        _f(f"cba2_{col}_parent_{st}", "RES_G3", "P4", "float32", _MIT, _RECON, (f"credit_bureau_a_2.{col}", "credit_bureau_a_2.pmts_year_507T", "credit_bureau_a_2.pmts_month_706T"), drift=_RBRK, snap="cba_closed_regime_break")
        for col in ("pmts_dpd_303P", "pmts_overdue_1152A")
        for st in ("max_max", "mean_mean", "mean_std")
    ),
    _f("cba2_collater_typofvalofguarant_407M_parent_distinct_mean", "RES_G3", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.collater_typofvalofguarant_407M", "credit_bureau_a_2.pmts_year_507T", "credit_bureau_a_2.pmts_month_706T"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("cba2_collaterals_typeofguarante_359M_parent_distinct_mean", "RES_G3", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.collaterals_typeofguarante_359M", "credit_bureau_a_2.pmts_year_507T", "credit_bureau_a_2.pmts_month_706T"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("cba2_subjectroles_name_541M_parent_distinct_mean", "RES_G3", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.subjectroles_name_541M", "credit_bureau_a_2.pmts_year_507T", "credit_bureau_a_2.pmts_month_706T"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("e08_static_cls_dpd_6m_max", "RES_G3", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_303P", "credit_bureau_a_1.dateofcredstart_181D", "credit_bureau_a_1.dateofrealrepmt_138D"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("e08_static_debt_weighted_dpd", "RES_G3", "P4", "float32", _MIT, _PROV, ("credit_bureau_a_1.totaloutstanddebtvalue_39A", "credit_bureau_a_1.totaloutstanddebtvalue_668A", "credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_dpd_303P"), drift=_RBRK, snap="cba_closed_regime_break"),
    _f("e08_static_recent6m_dpd_contract_ratio", "RES_G3", "P4", "float32", _MIT, _RECON, ("credit_bureau_a_2.pmts_dpd_1073P", "credit_bureau_a_2.pmts_dpd_303P"), drift=_RBRK, snap="cba_closed_regime_break"),
)

ALL_V2_CONTRACTS: tuple[FeatureContractV2, ...] = E27_D_CONTRACTS + E27_RES_ONLY_CONTRACTS
CONTRACTS_V2_BY_NAME: dict[str, FeatureContractV2] = {c.name: c for c in ALL_V2_CONTRACTS}

# Explicit audit record of excluded features & root gate reason (never silently dropped)
EXCLUDED_FEATURES_AUDIT_V2: dict[str, dict[str, Any]] = {
    "HARD_BLOCKED_CONFIRMED4": {"gate": "Gate1:HARD_BLOCKED", "columns": sorted(fc.CONFIRMED4), "reason": "DEC-EXP-010 locked exclusion."},
    "HARD_BLOCKED_TAX5": {"gate": "Gate1:HARD_BLOCKED + Gate3:TIME_EXTINCT", "columns": sorted(fc.TAX5), "reason": "R-P0-01 coverage drops to 0% in 2019-10."},
    "HARD_BLOCKED_OTHER1": {"gate": "Gate1:HARD_BLOCKED", "columns": ["other_1.*"], "reason": "0 rows in TRAIN_FIT/TRAIN_STOP."},
    "DQ_NEAR_DEAD_SCB_FOR4": {"gate": "Gate2:FAIL_CONSTANT_OR_NEAR_DEAD", "columns": ["formonth_206L", "forquarter_1017L", "foryear_818L", "for3years_584L"], "reason": "5/8/22/92 nonzero rows in 828,906 TRAIN_FIT (<=0.011%)."},
    "DQ_EXACT_DUPLICATES": {"gate": "Gate2:FAIL_EXACT_DUPLICATE", "columns": ["static_cb_0.days360_512L", "person_main_income_mean", "ap_pmtnum_mean_t0d", "has_d01/cba/cbb/debitcard/deposit"], "reason": "100.000% identical to retained feature."},
    "DQ_PROTECTED_ATTRIBUTES": {"gate": "Gate2:FAIL_PROTECTED_ATTRIBUTE", "columns": ["gender", "person_1.sex_738L"], "reason": "Protected demographic attribute excluded for fair lending."},
    "DRIFT_EXTINCT_OR_LATE_TURNON": {"gate": "Gate3:FAIL_TIME_EXTINCT_OR_LATE_TURNON", "columns": ["static_cb_0.pmt*", "static_cb_0.contractssum_5085716L", "static_0.4187*", "static_0.4525*", "static_0.maxannuity_4075009A", "has_d02_bureau_records", "cba_record_count"], "reason": "Source extinction or mid-2019 turn-on / PSI >= 0.32."},
    "PIT_UNRESOLVED_NO_TS": {"gate": "Gate1:UNRESOLVED_NO_TS", "columns": ["debitcard_1.*", "deposit_1.*", "applprev_2.*", "person_2.*", "static_0.disbursedcredamount_1113A"], "reason": "Frozen opening dates or missing dynamic balance/event timestamps."},
}

# =====================================================================================================================
# Canonical 6 Nested Profile Orders (E27-A 49 < E27-B0 == E27-B 68 < E27-C 75 < E27-D 199 < E27-D-RES 253)
# =====================================================================================================================
E27_A_COLUMNS: tuple[str, ...] = (
    # 8 static_0 terms (P6)
    "requested_credit_amount", "requested_annuity", "static_pmtnum_254L", "implied_repay_multiple",
    "static_card_type", "static_credit_type", "static_application_process_type", "static_init_tx_code",
    # 3 G2 capacity ratios (P1)
    "debt_service_ratio", "credit_to_income_ratio", "net_income_after_req_annuity",
    # 14 person_1 static (1 P1 + 13 P5)
    "main_monthly_income", "applicant_age", "income_source_type", "education_level", "marital_status",
    "employment_length", "person_applicant_children_max", "person_record_count",
    "person_contact_role_nunique", "person_relationship_415_nunique", "person_education_nunique",
    "person_reference_contact_observed_count", "person_remitter_observed_count", "person_main_income_missing_ratio",
    # 24 applprev_1 immutable events (22 P2 + 2 P5; all G3 except ap_cnt_365d_t0d)
    "d01_applprev_record_count",
    "d01_applprev_annuity_853A_nonnull_count", "d01_applprev_annuity_853A_sum",
    "d01_applprev_annuity_853A_avg", "d01_applprev_annuity_853A_min", "d01_applprev_annuity_853A_max",
    "d01_applprev_credamount_590A_nonnull_count", "d01_applprev_credamount_590A_sum",
    "d01_applprev_credamount_590A_avg", "d01_applprev_credamount_590A_min", "d01_applprev_credamount_590A_max",
    "rep_ap_non_approval_rate_t0d", "rep_ap_activated_cnt_t0d",
    "rep_ap_sched_rem_principal_sum_t0d", "rep_ap_sched_rem_principal_avg_t0d", "rep_ap_sched_rem_principal_max_t0d",
    "rep_ap_empl_tenure_days_t0d", "ap_empl_tenure_to_working_age_ratio_t0d",
    "ap_cnt_30d_t0d", "ap_cnt_90d_t0d", "ap_cnt_180d_t0d",
    "ap_recency_days_t0d", "ap_rel_tenure_days_t0d", "ap_inter_arrival_median_days",
)

E27_B_COLUMNS: tuple[str, ...] = E27_A_COLUMNS + (
    "p1_empl_tenure_t0d",
    "bureau_queries_past_30d", "bureau_total_queries", "bureau_risk_score", "ratio_query_intensity_30d",
    "cba_active_limit_observed_count", "cba_active_credit_limit_max", "cba_active_total_amount_max",
    "cba_active_outstanding_max", "cba_active_overdue_max",
    "cba_active_monthly_instalment_mean", "cba_active_monthly_instalment_max",
    "cba_contract_status_distinct_count", "cba_active_credit_purpose_distinct_count",
    "ratio_overdue_to_credit_limit",
    "ap_maxdpd_tol_t0d", "ap_actualdpd_max_t0d", "ap_currdebt_sum_t0d", "ap_currdebt_max_t0d",
)

E27_B0_COLUMNS: tuple[str, ...] = E27_B_COLUMNS

E27_C_COLUMNS: tuple[str, ...] = E27_B_COLUMNS + (
    "cba2_pmts_dpd_1073P_parent_max_max", "cba2_pmts_dpd_1073P_parent_mean_mean",
    "cba2_act_dpd_6m_max", "cba2_act_dpd_gt0_6m_share", "dpd_act_6m_to_lifetime_ratio",
    "cba2_act_clean_streak_recent_months", "cba2_act_dpd_gt0_month_share",
)

E27_D_COLUMNS: tuple[str, ...] = tuple(c.name for c in E27_D_CONTRACTS)
E27_D_RES_COLUMNS: tuple[str, ...] = tuple(c.name for c in ALL_V2_CONTRACTS)

# Date-sensitive columns in E27-A / E27-B0 that differ between offset=0d and offset=+14d
# (Stored in union parquet with `__t0` suffix for offset=0d; canonical names carry offset=+14d)
T0_SUFFIX: str = "__t0"
DATE_SENSITIVE_B0_COLUMNS: tuple[str, ...] = (
    # 24 applprev_1 immutable events (G3 in E27-A/B0)
    "d01_applprev_record_count",
    "d01_applprev_annuity_853A_nonnull_count", "d01_applprev_annuity_853A_sum",
    "d01_applprev_annuity_853A_avg", "d01_applprev_annuity_853A_min", "d01_applprev_annuity_853A_max",
    "d01_applprev_credamount_590A_nonnull_count", "d01_applprev_credamount_590A_sum",
    "d01_applprev_credamount_590A_avg", "d01_applprev_credamount_590A_min", "d01_applprev_credamount_590A_max",
    "rep_ap_non_approval_rate_t0d", "rep_ap_activated_cnt_t0d",
    "rep_ap_sched_rem_principal_sum_t0d", "rep_ap_sched_rem_principal_avg_t0d", "rep_ap_sched_rem_principal_max_t0d",
    "rep_ap_empl_tenure_days_t0d", "ap_empl_tenure_to_working_age_ratio_t0d",
    "ap_cnt_30d_t0d", "ap_cnt_90d_t0d", "ap_cnt_180d_t0d",
    "ap_recency_days_t0d", "ap_rel_tenure_days_t0d", "ap_inter_arrival_median_days",
    # 4 applprev_1 behavior/debt in E27-B0
    "ap_maxdpd_tol_t0d", "ap_actualdpd_max_t0d", "ap_currdebt_sum_t0d", "ap_currdebt_max_t0d",
    # 1 person_1 employment tenure in E27-B0
    "p1_empl_tenure_t0d",
    # 10 credit_bureau_a_1 Active in E27-B0
    "cba_active_limit_observed_count", "cba_active_credit_limit_max", "cba_active_total_amount_max",
    "cba_active_outstanding_max", "cba_active_overdue_max",
    "cba_active_monthly_instalment_mean", "cba_active_monthly_instalment_max",
    "cba_contract_status_distinct_count", "cba_active_credit_purpose_distinct_count",
    "ratio_overdue_to_credit_limit",
)


def get_e27_monotone_constraints(feature_order: Sequence[str]) -> list[int]:
    """Return LightGBM `monotone_constraints` aligned 1:1 with `feature_order`."""
    return [int(CONTRACTS_V2_BY_NAME[c].monotone_sign) for c in feature_order]


def get_e27_model_specs() -> dict[str, dict[str, Any]]:
    """Return exact DEC-EXP-027 model specs for all 6 authorized LightGBM configs."""
    return {
        "E27-A": {
            "profile_name": "e27_a_49",
            "title": "APP-Reconstructed-Strict",
            "track": "APPLICATION",
            "date_offset_days": 0,
            "features": E27_A_COLUMNS,
            "use_t0_variant": True,
            "use_monotone": True,
            "expected_monotone_nonzero": 6,
            "income_min_valid": 1000.0,
        },
        "E27-B0": {
            "profile_name": "e27_b0_68",
            "title": "APP-ProviderBacked-EventTime-T0",
            "track": "APPLICATION",
            "date_offset_days": 0,
            "offset_scope": (
                "Event-time offset=0d sensitivity control on 39 date-sensitive columns "
                "(applprev_1, person_1, credit_bureau_a_1); static_cb_0 is intentionally unmasked "
                "because 99.73% of non-TEST rows have responsedate_1012D in (T0, T0+14d] (0% > T0+14d)."
            ),
            "features": E27_B0_COLUMNS,
            "use_t0_variant": True,
            "use_monotone": True,
            "expected_monotone_nonzero": 6,
            "income_min_valid": 1000.0,
        },
        "E27-B": {
            "profile_name": "e27_b_68",
            "title": "APP-ProviderBacked-Clean",
            "track": "APPLICATION",
            "date_offset_days": DATASET_DATE_TRANSFORM_OFFSET_DAYS,
            "features": E27_B_COLUMNS,
            "use_t0_variant": False,
            "use_monotone": True,
            "expected_monotone_nonzero": 6,
            "income_min_valid": 1000.0,
        },
        "E27-C": {
            "profile_name": "e27_c_75",
            "title": "APP-ProviderBacked + Pure-Active-D2",
            "track": "APPLICATION",
            "date_offset_days": DATASET_DATE_TRANSFORM_OFFSET_DAYS,
            "features": E27_C_COLUMNS,
            "use_t0_variant": False,
            "use_monotone": True,
            "expected_monotone_nonzero": 6,
            "income_min_valid": 1000.0,
        },
        "E27-D": {
            "profile_name": "e27_d_199",
            "title": "APP-Extended-V2",
            "track": "APPLICATION",
            "date_offset_days": DATASET_DATE_TRANSFORM_OFFSET_DAYS,
            "features": E27_D_COLUMNS,
            "use_t0_variant": False,
            "use_monotone": True,
            "expected_monotone_nonzero": 8,
            "income_min_valid": 1000.0,
        },
        "E27-D-RES": {
            "profile_name": "e27_d_res_253",
            "title": "RES-Extended-V2",
            "track": "RESEARCH",
            "date_offset_days": DATASET_DATE_TRANSFORM_OFFSET_DAYS,
            "features": E27_D_RES_COLUMNS,
            "use_t0_variant": False,
            "use_monotone": True,
            "expected_monotone_nonzero": 8,
            "income_min_valid": 1000.0,
        },
    }


def get_union_exp027_parquet_columns() -> tuple[str, ...]:
    """Exact columns stored in union `X_<split>_exp027.parquet` (253 canonical + 39 `__t0` deltas + case_id = 293 cols)."""
    t0_cols = tuple(f"{c}{T0_SUFFIX}" for c in DATE_SENSITIVE_B0_COLUMNS)
    return ("case_id",) + E27_D_RES_COLUMNS + t0_cols


def validate_contract_v2() -> dict[str, Any]:
    """Fail-closed validation of all 6 profiles, Silver schemas, 3 gates, snapshots, and What-If monotonicity."""
    # 1. Uniqueness & exact cardinalities
    if len(E27_D_CONTRACTS) != 199:
        raise AssertionError(f"E27-D must have exactly 199 features, got {len(E27_D_CONTRACTS)}")
    if len(E27_RES_ONLY_CONTRACTS) != 54:
        raise AssertionError(f"RES-ONLY must have exactly 54 features, got {len(E27_RES_ONLY_CONTRACTS)}")
    all_names = [c.name for c in ALL_V2_CONTRACTS]
    if len(set(all_names)) != 253:
        raise AssertionError("Duplicate column name detected in ALL_V2_CONTRACTS")

    expected_card = {"E27-A": 49, "E27-B0": 68, "E27-B": 68, "E27-C": 75, "E27-D": 199, "E27-D-RES": 253}
    specs = get_e27_model_specs()
    for name, exp_n in expected_card.items():
        cols = specs[name]["features"]
        if len(cols) != exp_n or len(set(cols)) != exp_n:
            raise AssertionError(f"Cardinality/uniqueness mismatch on {name}: got {len(cols)} != {exp_n}")
        mc = get_e27_monotone_constraints(cols)
        nz = sum(1 for x in mc if x != 0)
        if nz != specs[name]["expected_monotone_nonzero"]:
            raise AssertionError(f"{name}: expected {specs[name]['expected_monotone_nonzero']} monotone constraints, got {nz}")

    # 2. Strict nested chain
    if not (set(E27_A_COLUMNS) < set(E27_B_COLUMNS) == set(E27_B0_COLUMNS) < set(E27_C_COLUMNS) < set(E27_D_COLUMNS) < set(E27_D_RES_COLUMNS)):
        raise AssertionError("Strict nested profile chain violated.")

    # 3. Hard-blocked, Silver schema, dependencies, 3-gate eligibility, and snapshot orthogonality
    blocked_feats = fc.CONFIRMED4 | fc.TAX5
    known = set(all_names)
    for c in ALL_V2_CONTRACTS:
        if c.name in blocked_feats:
            raise ValueError(f"Hard-blocked feature '{c.name}' present in V2 contract.")
        if c.pit_tier == PITEvidenceTier.VERIFIED:
            raise ValueError(f"PIT self-upgrade violation: '{c.name}' cannot be VERIFIED without availability_time (I1).")
        if c.dq_status != DQGateStatus.PASS:
            raise ValueError(f"DQ-failing feature '{c.name}' cannot appear in trainable V2 contract.")
        for src in c.source_columns:
            tbl, col = src.split(".", 1)
            if tbl not in _CANONICAL_SCHEMAS or col not in _CANONICAL_SCHEMAS[tbl]:
                raise ValueError(f"Invalid Silver source '{src}' in feature '{c.name}'.")
            if fc.blocked_source(src) or tbl == "other_1":
                raise ValueError(f"Hard-blocked source '{src}' in feature '{c.name}'.")
        for dep in c.derived_from:
            if dep not in known or dep == c.name:
                raise ValueError(f"Invalid derived_from '{dep}' in feature '{c.name}'.")
        if c.snapshot_scope is not None:
            if c.snapshot_scope not in DYNAMIC_SNAPSHOT_CONTROLS_V2:
                raise ValueError(f"Unknown snapshot_scope '{c.snapshot_scope}' on '{c.name}'.")

    # Application track gate enforcement (E27-D) — strict orthogonality to offset_days
    for c in E27_D_CONTRACTS:
        if c.pit_tier not in APPLICATION_ALLOWED_PIT_TIERS:
            raise ValueError(f"Application feature '{c.name}' fails Gate 1 PIT: {c.pit_tier.value}")
        if c.drift_status not in APPLICATION_ALLOWED_DRIFT_GATES:
            raise ValueError(f"Application feature '{c.name}' fails Gate 3 Drift: {c.drift_status.value}")
        if c.snapshot_scope is not None:
            for off in (0, DATASET_DATE_TRANSFORM_OFFSET_DAYS):
                if not check_dynamic_snapshot_eligibility(c.snapshot_scope, target_track="APPLICATION", dataset_offset_days=off):
                    raise ValueError(f"Application feature '{c.name}' blocked by dynamic snapshot control '{c.snapshot_scope}'.")

    # Research-Only features MUST fail Application eligibility under BOTH offset=0 and offset=14
    for c in E27_RES_ONLY_CONTRACTS:
        if c.pit_tier not in RESEARCH_ALLOWED_PIT_TIERS or c.drift_status not in RESEARCH_ALLOWED_DRIFT_GATES:
            raise ValueError(f"Research feature '{c.name}' fails Research gate.")
        if c.snapshot_scope is not None:
            for off in (0, DATASET_DATE_TRANSFORM_OFFSET_DAYS):
                if check_dynamic_snapshot_eligibility(c.snapshot_scope, target_track="APPLICATION", dataset_offset_days=off):
                    raise ValueError(f"Research-only feature '{c.name}' unexpectedly passed Application snapshot gate.")

    # 4. ODT / MIT exact partition check (193 MIT + 6 ODT = 199)
    odt_d = tuple(c.name for c in E27_D_CONTRACTS if c.transform_class == TransformClass.ODT)
    if set(odt_d) != set(ODT_EXTENDED_6) or len(odt_d) != 6:
        raise AssertionError(f"Expected 6 ODTs in E27-D matching ODT_EXTENDED_6, got {odt_d}")
    mit_d = [c.name for c in E27_D_CONTRACTS if c.transform_class in (TransformClass.MIT, TransformClass.MIT_MDT)]
    if len(mit_d) != 193:
        raise AssertionError(f"Expected 193 MIT features in E27-D, got {len(mit_d)}")
    odt_a = tuple(c for c in E27_A_COLUMNS if CONTRACTS_V2_BY_NAME[c].transform_class == TransformClass.ODT)
    if set(odt_a) != set(ODT_CORE_4):
        raise AssertionError(f"Expected 4 core ODTs in E27-A, got {odt_a}")

    # 5. What-If dependency graph completeness check
    graph_targets: set[str] = set()
    for node in WHATIF_DEPENDENCY_GRAPH.values():
        graph_targets.update(node["recomputes_model_features"])
    for c in ALL_V2_CONTRACTS:
        if c.monotone_sign != 0 and c.name not in graph_targets:
            raise AssertionError(f"Monotone feature '{c.name}' missing from WHATIF_DEPENDENCY_GRAPH.")

    return {
        "version": CONTRACT_V2_VERSION,
        "counts": expected_card,
        "e27_d_mit": len(mit_d),
        "e27_d_odt": len(odt_d),
        "e27_d_categories": [c.name for c in E27_D_CONTRACTS if c.dtype == "category"],
        "validated": True,
    }


def compute_contract_v2_sha256() -> str:
    payload = [
        {
            "name": c.name,
            "group": c.group,
            "pillar": c.pillar,
            "dtype": c.dtype,
            "transform_class": c.transform_class.value,
            "source_columns": list(c.source_columns),
            "derived_from": list(c.derived_from),
            "pit_tier": c.pit_tier.value,
            "dq_status": c.dq_status.value,
            "drift_status": c.drift_status.value,
            "monotone_sign": c.monotone_sign,
            "snapshot_scope": c.snapshot_scope,
            "version": c.version,
        }
        for c in ALL_V2_CONTRACTS
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def export_contract_v2_json() -> dict[str, Any]:
    """Serialize full DEC-EXP-027 V2 contract for dataset_manifest & Kaggle reproducibility."""
    summary = validate_contract_v2()
    specs = get_e27_model_specs()
    return {
        "contract_version": CONTRACT_V2_VERSION,
        "dec_id": DEC_ID_EXP027,
        "experiment_label": EXPERIMENT_LABEL_EXP027,
        "pit_certification": PIT_CERTIFICATION_EXP027,
        "promotion": PROMOTION_STATUS_EXP027,
        "contract_sha256": compute_contract_v2_sha256(),
        "summary": summary,
        "ac10_monitored_features": list(AC10_MONITORED_FEATURES),
        "ac10_psi_threshold": AC10_PSI_THRESHOLD,
        "preregistered_delong_pairs": [list(p) for p in PREREGISTERED_E27_DELONG_PAIRS],
        "inference_feature_log_schema": dict(INFERENCE_FEATURE_LOG_SCHEMA),
        "excluded_features_audit": EXCLUDED_FEATURES_AUDIT_V2,
        "profiles": {
            k: {
                "profile_name": v["profile_name"],
                "title": v["title"],
                "track": v["track"],
                "date_offset_days": v["date_offset_days"],
                "n_features": len(v["features"]),
                "features": list(v["features"]),
                "monotone_constraints": get_e27_monotone_constraints(v["features"]),
            }
            for k, v in specs.items()
        },
        "columns": [
            {
                **{
                    k: (v.value if isinstance(v, Enum) else list(v) if isinstance(v, tuple) else v)
                    for k, v in asdict(c).items()
                }
            }
            for c in ALL_V2_CONTRACTS
        ],
    }


# Fail-closed validation at import time (broken contract must never import)
validate_contract_v2()
