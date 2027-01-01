"""DEC-EXP-028 Multi-Representation Feature Store Contracts (PIT Policy V2, Batch FTI).

Pure Feature-layer contract module (G12-clean: zero imports from api/models/experiments; G15-clean).
Defines immutable MIT (Model-Independent Transformation) schemas, grains, PIT V2 predicates,
ordering/truncation policies, and SHA-256 locks for:
  - Tabular Feature Group (reused verified DEC-EXP-027 `E27-D` 199 cols + `case_anchor` 10 source cols)
  - Sequence Feature Group 1: `seq_applprev_pit_v2` (`creationdate < T0+14d`, K_MAX=20 -> 0% truncation)
  - Sequence Feature Group 2: `seq_cba2_active_monthly_pit_v2` (`cba2` Active `< M0`, L_MAX=24 months)
  - Set Feature Group: `set_bureau_contracts_active_pit_v2` (`cba1+cba2` Active + `cbb1+cbb2`, K_MAX=16)
  - Graph Feature Group: `graph_payment_months_active_pit_v2` (`PaymentMonth` Active `< M0`, M_MAX=12)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from credit_risk.features.pit_policy import DATASET_DATE_TRANSFORM_OFFSET_DAYS, compute_pit_policy_v2_hash
from credit_risk.features.pit_v2_contract import compute_contract_v2_sha256

DEC_ID_EXP028: str = "DEC-EXP-028"
EREL_V2_RELEASE_ID: str = "EREL_20270102_pit_v2"
REP_CONTRACT_VERSION: str = "E28-REP-V2.1"
EXPERIMENT_LABEL_EXP028: str = "POST-LOCKBOX EXPLORATORY"
PIT_CERTIFICATION_EXP028: str = "NONE"
PROMOTION_STATUS_EXP028: str = "NONE"

# Locked structural caps (verified empirically on TRAIN_FIT)
K_MAX_PREV: int = 20        # applprev_1 max=20 -> 0% truncation
L_MAX_MONTHLY: int = 24     # cba2 Active monthly timeline (covers 89% of all case-months)
K_MAX_CONTRACT: int = 16    # cba1 Active p99=5 -> >99.9% contract coverage
M_MAX_PAY: int = 12         # PaymentMonth 2-hop window per kept Active contract


class RepresentationType(str, Enum):
    TABULAR = "TABULAR"
    SEQUENCE = "SEQUENCE"
    SET = "SET"
    GRAPH = "GRAPH"


@dataclass(frozen=True)
class RepresentationFeatureGroupSpec:
    """Immutable Feature Store specification for one multi-representation MIT Feature Group."""

    name: str
    representation_type: RepresentationType
    filename: str
    grain: tuple[str, ...]
    parent_fk: tuple[str, ...]
    source_tables: tuple[str, ...]
    pit_rule: str
    date_offset_days: int
    ordering_policy: str
    truncation_cap: int | None
    columns: tuple[str, ...]
    dtypes: dict[str, str]
    active_only_guard: bool
    description: str


# 10 core numeric/ordinal E27-D columns feeding `case_anchor` for Sequence/Set/Graph models
CASE_ANCHOR_NUMERIC_COLS: tuple[str, ...] = (
    "requested_credit_amount",
    "requested_annuity",
    "main_monthly_income",
    "applicant_age",
    "debt_service_ratio",
    "credit_to_income_ratio",
    "net_income_after_req_annuity",
    "implied_repay_multiple",
    "static_pmtnum_254L",
    "bureau_total_queries",
)

# 1. Sequence FG 1: Internal Previous Applications (`applprev_1`, PIT V2 +14d, forbid_o4_sql_mask=True)
SEQ_APPLPREV_COLS: tuple[str, ...] = (
    "case_id",
    "event_idx",
    "num_group1",
    "cdays",
    "t0_eff_days",
    "days_before_t0_eff",
    "inter_event_days",
    "credamount",
    "annuity",
    "income",
    "tenor",
    "currdebt_pit",
    "actualdpd_pit",
    "maxdpdtol_pit",
    "has_valid_debt_obs",
    "is_approved_pit",
    "is_activated_pit",
    "status_declined",
    "status_closed",
    "status_active",
    "status_tender",
)

# 2. Sequence FG 2: Bureau A Active Monthly Payment Timeline (`cba2` Active `< M0`, L<=24)
SEQ_CBA2_MONTHLY_COLS: tuple[str, ...] = (
    "case_id",
    "m_ago",
    "delta_m_prev",
    "n_contracts_reported",
    "dpd_max",
    "dpd_mean",
    "dpd_gt0_share",
    "dpd_gt30_flag",
    "overdue_sum",
    "overdue_max",
)

# 3. Set FG: Active Credit Bureau Contracts (`cba1+cba2` Active + `cbb1+cbb2`, K<=16, 0 Closed RES-G3)
SET_CONTRACTS_ACTIVE_COLS: tuple[str, ...] = (
    "case_id",
    "contract_uid",
    "is_bureau_b",
    "days_since_start_t0d",
    "days_to_end_t0d",
    "exposure",
    "outstanding_debt",
    "d1_overdue_debt",
    "monthly_instalment",
    "utilization_ratio",
    "d1_dpdmax",
    "d1_num_overdue_instls",
    "has_d1_obs",
    "has_d2_obs",
    "d2_pit_months",
    "d2_min_m_ago",
    "d2_max_dpd",
    "d2_max_dpd_6m",
    "d2_max_overdue",
    "d2_dpd_gt0_share",
)

# 4. Graph Depth-2 Node/Edge FG: Active PaymentMonth nodes (`cba2` Active `< M0`, M<=12, FK -> kept contracts)
GRAPH_PAY_MONTHS_ACTIVE_COLS: tuple[str, ...] = (
    "case_id",
    "contract_uid",
    "m_ago",
    "pmts_dpd",
    "pmts_overdue",
    "is_dpd_gt0",
    "is_overdue_gt0",
)

# 5. Case-level structural metadata (degrees, truncation flags & no-history indicators, 1 row/case_id)
REP_CASE_META_COLS: tuple[str, ...] = (
    "case_id",
    "k_prev_raw",
    "k_prev_kept",
    "seq_prev_capped",
    "k_monthly_raw",
    "k_monthly_kept",
    "seq_monthly_capped",
    "k_contract_raw",
    "k_contract_kept",
    "set_contract_capped",
    "k_pay_months_kept",
)

FG_SEQ_APPLPREV_PIT_V2 = RepresentationFeatureGroupSpec(
    name="seq_applprev_pit_v2",
    representation_type=RepresentationType.SEQUENCE,
    filename="seq_applprev_pit_v2.parquet",
    grain=("case_id", "event_idx"),
    parent_fk=("case_id",),
    source_tables=("base", "applprev_1"),
    pit_rule="creationdate_885D < T0+14d (S1_PROVIDER_BACKED_PARENT_FILTERED); O4 4-date mask & verified_k strictly forbidden (forbid_o4_sql_mask=True, aligned 1-to-1 with E27-D); approvaldate/dateactivated < T0+14d",
    date_offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    ordering_policy="Chronological (creationdate_885D ASC, num_group1 ASC); never inferred from num_group1 alone",
    truncation_cap=K_MAX_PREV,
    columns=SEQ_APPLPREV_COLS,
    dtypes={
        "case_id": "int64",
        "event_idx": "int32",
        "num_group1": "int32",
        "cdays": "int32",
        "t0_eff_days": "int32",
        **{c: "float32" for c in SEQ_APPLPREV_COLS[5:]},
    },
    active_only_guard=False,
    description="MIT raw chronological internal application history under PIT Policy V2 (+14d).",
)

FG_SEQ_CBA2_MONTHLY_PIT_V2 = RepresentationFeatureGroupSpec(
    name="seq_cba2_active_monthly_pit_v2",
    representation_type=RepresentationType.SEQUENCE,
    filename="seq_cba2_active_monthly_pit_v2.parquet",
    grain=("case_id", "m_ago"),
    parent_fk=("case_id",),
    source_tables=("base", "credit_bureau_a_2"),
    pit_rule="Active slot only: pmts_year_1139T*12 + pmts_month_158T < m0 (fixed 0d month boundary, 0 Closed RES-G3)",
    date_offset_days=0,
    ordering_policy="Chronological oldest->newest (m_ago DESC, i.e., 24 down to 1)",
    truncation_cap=L_MAX_MONTHLY,
    columns=SEQ_CBA2_MONTHLY_COLS,
    dtypes={"case_id": "int64", "m_ago": "int16", **{c: "float32" for c in SEQ_CBA2_MONTHLY_COLS[2:]}},
    active_only_guard=True,
    description="MIT monthly Active Bureau A payment behavior sequence (< M0, last 24 months).",
)

FG_SET_BUREAU_CONTRACTS_ACTIVE_PIT_V2 = RepresentationFeatureGroupSpec(
    name="set_bureau_contracts_active_pit_v2",
    representation_type=RepresentationType.SET,
    filename="set_bureau_contracts_active_pit_v2.parquet",
    grain=("case_id", "contract_uid"),
    parent_fk=("case_id",),
    source_tables=("base", "credit_bureau_a_1", "credit_bureau_a_2", "credit_bureau_b_1", "credit_bureau_b_2"),
    pit_rule="Active-only: cba1 dateofcredstart_739D < T0+14d, cba2 < M0, cbb1 contractdate_551D < T0+14d, cbb2 < M0; 0 Closed RES-G3",
    date_offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    ordering_policy="Permutation-invariant set; deterministic cap K<=16 by (overdue DESC, exposure DESC, min_m_ago ASC, contract_uid ASC)",
    truncation_cap=K_MAX_CONTRACT,
    columns=SET_CONTRACTS_ACTIVE_COLS,
    dtypes={"case_id": "int64", "contract_uid": "int64", **{c: "float32" for c in SET_CONTRACTS_ACTIVE_COLS[2:]}},
    active_only_guard=True,
    description="MIT Active credit bureau contract set (Bureau A Active + Bureau B), strictly excluding Closed RES-G3.",
)

FG_GRAPH_PAYMENT_MONTHS_ACTIVE_PIT_V2 = RepresentationFeatureGroupSpec(
    name="graph_payment_months_active_pit_v2",
    representation_type=RepresentationType.GRAPH,
    filename="graph_payment_months_active_pit_v2.parquet",
    grain=("case_id", "contract_uid", "m_ago"),
    parent_fk=("case_id", "contract_uid"),
    source_tables=("base", "credit_bureau_a_2", "credit_bureau_b_2"),
    pit_rule="Active-only Depth-2 < M0, m_ago in [1..12], INNER JOIN kept BureauContract nodes (0 orphan edges, 0 cross-case edges)",
    date_offset_days=0,
    ordering_policy="Per-contract chronological oldest->newest (m_ago DESC, 12 down to 1)",
    truncation_cap=M_MAX_PAY,
    columns=GRAPH_PAY_MONTHS_ACTIVE_COLS,
    dtypes={
        "case_id": "int64",
        "contract_uid": "int64",
        "m_ago": "int16",
        **{c: "float32" for c in GRAPH_PAY_MONTHS_ACTIVE_COLS[3:]},
    },
    active_only_guard=True,
    description="MIT Depth-2 PaymentMonth node/edge table linked strictly to kept Active BureauContract nodes.",
)

FG_REP_CASE_META_PIT_V2 = RepresentationFeatureGroupSpec(
    name="rep_case_meta_pit_v2",
    representation_type=RepresentationType.TABULAR,
    filename="rep_case_meta_pit_v2.parquet",
    grain=("case_id",),
    parent_fk=("case_id",),
    source_tables=("base", "applprev_1", "credit_bureau_a_1", "credit_bureau_a_2", "credit_bureau_b_1", "credit_bureau_b_2"),
    pit_rule="Derived strictly from PIT V2 kept & raw counts per case_id (0 target columns)",
    date_offset_days=DATASET_DATE_TRANSFORM_OFFSET_DAYS,
    ordering_policy="case_id ASC (1:1 alignment with authorized cohort anchor)",
    truncation_cap=None,
    columns=REP_CASE_META_COLS,
    dtypes={
        "case_id": "int64",
        "k_prev_raw": "int32",
        "k_prev_kept": "int32",
        "seq_prev_capped": "float32",
        "k_monthly_raw": "int32",
        "k_monthly_kept": "int32",
        "seq_monthly_capped": "float32",
        "k_contract_raw": "int32",
        "k_contract_kept": "int32",
        "set_contract_capped": "float32",
        "k_pay_months_kept": "int32",
    },
    active_only_guard=True,
    description="Case-level representation degrees, truncation flags, and no-history/no-graph guardrail masks.",
)

ALL_REPRESENTATION_FGS: tuple[RepresentationFeatureGroupSpec, ...] = (
    FG_SEQ_APPLPREV_PIT_V2,
    FG_SEQ_CBA2_MONTHLY_PIT_V2,
    FG_SET_BUREAU_CONTRACTS_ACTIVE_PIT_V2,
    FG_GRAPH_PAYMENT_MONTHS_ACTIVE_PIT_V2,
    FG_REP_CASE_META_PIT_V2,
)
REPRESENTATION_FGS_BY_NAME: dict[str, RepresentationFeatureGroupSpec] = {fg.name: fg for fg in ALL_REPRESENTATION_FGS}

# Pre-registered Paired DeLong + Holm-Bonferroni family (m = 7 pairs)
PREREGISTERED_E28_DELONG_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    ("pair1_alg_tabm_vs_lr", "E28-B", "E28-A", "algorithm_level"),
    ("pair2_alg_tabm_vs_lgbm", "E28-B", "E27-D", "algorithm_level"),
    ("pair3_rep_lgbm_plus_gru_vs_lgbm", "E27-D+E28-C", "E27-D", "representation_level"),
    ("pair4_rep_lgbm_plus_deepsets_vs_lgbm", "E27-D+E28-D", "E27-D", "representation_level"),
    ("pair5_rep_lgbm_plus_gnn_vs_lgbm", "E27-D+E28-E", "E27-D", "representation_level"),
    ("pair6_pipe_multirep_stack_vs_lgbm", "E28-F", "E27-D", "pipeline_level"),
    ("pair7_pipe_multirep_stack_vs_tabonly", "E28-F", "E28-F-TabOnly", "pipeline_level"),
)


def compute_representation_contract_hash() -> str:
    """Deterministic SHA-256 locking all 5 representation FG contracts, caps, and PIT V2 dependencies."""
    payload = {
        "version": REP_CONTRACT_VERSION,
        "release_id": EREL_V2_RELEASE_ID,
        "pit_policy_v2_hash": compute_pit_policy_v2_hash(),
        "e27_contract_v2_sha256": compute_contract_v2_sha256(),
        "caps": {
            "k_max_prev": K_MAX_PREV,
            "l_max_monthly": L_MAX_MONTHLY,
            "k_max_contract": K_MAX_CONTRACT,
            "m_max_pay": M_MAX_PAY,
        },
        "case_anchor_numeric_cols": list(CASE_ANCHOR_NUMERIC_COLS),
        "delong_pairs": [list(p) for p in PREREGISTERED_E28_DELONG_PAIRS],
        "feature_groups": [
            {
                "name": fg.name,
                "type": fg.representation_type.value,
                "filename": fg.filename,
                "grain": list(fg.grain),
                "parent_fk": list(fg.parent_fk),
                "source_tables": list(fg.source_tables),
                "date_offset_days": fg.date_offset_days,
                "truncation_cap": fg.truncation_cap,
                "active_only_guard": fg.active_only_guard,
                "columns": list(fg.columns),
                "dtypes": fg.dtypes,
            }
            for fg in ALL_REPRESENTATION_FGS
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def export_representation_contracts_json() -> dict[str, Any]:
    return {
        "dec_id": DEC_ID_EXP028,
        "release_id": EREL_V2_RELEASE_ID,
        "version": REP_CONTRACT_VERSION,
        "experiment_label": EXPERIMENT_LABEL_EXP028,
        "pit_certification": PIT_CERTIFICATION_EXP028,
        "promotion": PROMOTION_STATUS_EXP028,
        "representation_contract_sha256": compute_representation_contract_hash(),
        "pit_policy_v2_hash": compute_pit_policy_v2_hash(),
        "e27_contract_v2_sha256": compute_contract_v2_sha256(),
        "case_anchor_numeric_cols": list(CASE_ANCHOR_NUMERIC_COLS),
        "preregistered_delong_pairs": [
            {"name": n, "model_a": a, "model_b": b, "level": lvl}
            for n, a, b, lvl in PREREGISTERED_E28_DELONG_PAIRS
        ],
        "feature_groups": {
            fg.name: {
                "representation_type": fg.representation_type.value,
                "filename": fg.filename,
                "grain": list(fg.grain),
                "parent_fk": list(fg.parent_fk),
                "source_tables": list(fg.source_tables),
                "pit_rule": fg.pit_rule,
                "date_offset_days": fg.date_offset_days,
                "ordering_policy": fg.ordering_policy,
                "truncation_cap": fg.truncation_cap,
                "active_only_guard": fg.active_only_guard,
                "columns": list(fg.columns),
                "dtypes": fg.dtypes,
                "description": fg.description,
            }
            for fg in ALL_REPRESENTATION_FGS
        },
    }
