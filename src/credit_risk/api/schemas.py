"""Pydantic data schemas for Decision Support API v1."""

from datetime import date
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RiskTier(str, Enum):
    """Credit risk tier classifications."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class DecisionAction(str, Enum):
    """Analyst review decision actions."""

    APPROVE = "APPROVE"
    REJECT = "REJECT"
    OVERRIDE = "OVERRIDE"
    ESCALATE = "ESCALATE"


class DecisionStatus(str, Enum):
    """Queue status derived from maker proposal + checker verdict (single source of truth)."""

    PENDING = "PENDING"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    OVERRIDE = "OVERRIDE"
    ESCALATE = "ESCALATE"
    REJECTED_BY_CHECKER = "REJECTED_BY_CHECKER"


class Recommendation(str, Enum):
    """Advisory model recommendation; never a human decision."""

    RECOMMEND_APPROVAL = "RECOMMEND_APPROVAL"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    RECOMMEND_DECLINE = "RECOMMEND_DECLINE"


# ---------------------------------------------------------------------------
# Legacy Schemas (Retained for Backward Compatibility)
# ---------------------------------------------------------------------------


class CaseSummary(BaseModel):
    """Brief representation of an application case in the queue (Legacy)."""

    case_id: int
    date_decision: str
    week_num: int
    risk_score: float = Field(..., description="Probability of default (0.0 to 1.0)")
    provenance: "ReplayProvenance | None" = None
    risk_tier: RiskTier
    recommendation: Recommendation
    decision_status: DecisionStatus = DecisionStatus.PENDING
    credit_amount: float | None = None
    annuity: float | None = None
    primary_income: float | None = None
    decision_action: str | None = None
    decision_analyst: str | None = None
    decided_at: str | None = None


class CaseListResponse(BaseModel):
    """Paginated list of case applications (Legacy)."""

    total: int
    page: int
    page_size: int
    total_pages: int
    cases: list[CaseSummary]


class SHAPFactor(BaseModel):
    """Single feature local SHAP contribution factor (Legacy)."""

    feature_name: str
    display_name: str
    feature_value: float | str | None = None
    shap_value: float = Field(..., description="Contribution in log-odds space")
    direction: str = Field(..., description="'RISK_INCREASING' or 'RISK_DECREASING'")
    importance_rank: int
    description: str


class ApplicantDetail(BaseModel):
    """Full applicant attributes and risk indicators (Legacy)."""

    case_id: int
    date_decision: str
    week_num: int
    risk_score: float
    provenance: "ReplayProvenance | None" = None
    risk_tier: RiskTier
    recommendation: Recommendation
    credit_amount: float | None = None
    annuity: float | None = None
    primary_income: float | None = None
    debt_to_income: float | None = None
    annuity_to_income: float | None = None
    employment_change_flag: float | None = None
    same_phone_count: float | None = None
    prev_applications_count: float | None = None
    credit_bureau_records: float | None = None
    active_overdue_max: float | None = None
    key_attributes: dict[str, Any] = Field(default_factory=dict)


class DecisionApprovalRecord(BaseModel):
    """Append-only checker verdict on a maker proposal (4-eyes control)."""

    approval_id: int
    decision_id: int
    checker_id: str
    verdict: Literal["CONFIRM", "REJECT"]
    notes: str | None = None
    created_at: str


class DecisionPackageRecord(BaseModel):
    """DI-02: immutable decision package stored 1:1 with a maker proposal (append-only `decision_packages`)."""

    package_id: int
    decision_id: int
    version: int
    schema_version: int
    package_sha256: str
    created_at: str
    content: dict[str, Any] | None = None  # parsed canonical JSON; None when it no longer parses (INTEGRITY_MISMATCH)


class AnalystDecisionRecord(BaseModel):
    """Persistent audit log of an analyst decision (analyst_id is the maker)."""

    decision_id: int
    case_id: int
    action: str
    reason_code: str
    analyst_id: str
    notes: str
    override_score: float | None = None
    created_at: str
    approval: DecisionApprovalRecord | None = None
    package: DecisionPackageRecord | None = None
    package_status: Literal["OK", "INTEGRITY_MISMATCH", "LEGACY_NO_PACKAGE"] = "LEGACY_NO_PACKAGE"


# --- DI-02 decision package input (client sends facts it owns; the server derives every authoritative value) ----------
VerificationItemCode = Literal["INCOME", "CIC", "RESIDENCE_PHONE", "FRAUD_CHECK"]
VerificationStatus = Literal["VERIFIED_PASS", "VERIFIED_FAIL", "NOT_VERIFIED", "DATA_UNAVAILABLE"]
VerificationSource = Literal[
    "DOCUMENT_REF_MAKER_ENTERED", "PHONE_CALL", "BUREAU_SNAPSHOT_VALIDATION", "INTERNAL_RECORD", "OTHER"
]


class VerificationItemInput(BaseModel):
    """One verification item; `status` has no default so a missing result is never read as verified."""

    item_code: VerificationItemCode
    status: VerificationStatus
    evidence_ref: str | None = Field(default=None, max_length=200, description="Reference typed by the Maker; not validated as a document")
    source: VerificationSource | None = None
    note: str | None = Field(default=None, max_length=500)


class CreditConditionInput(BaseModel):
    code: Literal["INCOME_DOC_BEFORE_DISBURSEMENT", "REDUCED_AMOUNT", "CO_BORROWER_OR_GUARANTOR", "BUREAU_REFRESH", "OTHER"]
    text: str = Field(..., min_length=3, max_length=300)
    verifier_role: Literal["maker", "checker"]
    due_days: int = Field(..., ge=1, le=90)


class ProposedTermsInput(BaseModel):
    """Proposed loan; annuity / DSR / PD fields sent by a client are ignored (extra keys are dropped)."""

    amount: float = Field(..., gt=0.0)
    term_months: int = Field(..., ge=1, le=120)
    annual_rate_assumed: float = Field(..., ge=0.01, le=1.0)
    existing_monthly_debt: float | None = Field(default=None, ge=0.0, description="None = unknown (never treated as 0)")
    existing_debt_source: Literal["MAKER_DECLARED", "DOCUMENT_REF"] | None = None


class DecisionPackageInput(BaseModel):
    verification: list[VerificationItemInput] = Field(..., max_length=8)
    proposed_terms: ProposedTermsInput
    conditions: list[CreditConditionInput] = Field(default_factory=list, max_length=10)
    deviation_reason: str | None = Field(default=None, max_length=500)
    include_whatif_annex: bool = False


class CaseDetailResponse(BaseModel):
    """Complete detail response for a single loan application (Legacy)."""

    applicant: ApplicantDetail
    base_value: float
    shap_factors: list[SHAPFactor]
    decision_history: list[AnalystDecisionRecord]
    latest_decision: AnalystDecisionRecord | None = None
    decision_status: DecisionStatus = DecisionStatus.PENDING


class SubmitApprovalRequest(BaseModel):
    """Checker verdict payload for a maker proposal."""

    checker_id: str = Field(..., min_length=2, max_length=100)
    verdict: Literal["CONFIRM", "REJECT"]
    notes: str | None = Field(default=None, max_length=2000)
    # DI-02: binds the verdict to the package version the client loaded; it does not prove the content was read (B4).
    package_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @field_validator("checker_id")
    @classmethod
    def _checker_not_blank(cls, v: str) -> str:
        if len(v.strip()) < 2:
            raise ValueError("checker_id must contain at least 2 non-blank characters")
        return v


class SubmitApprovalResponse(BaseModel):
    """Response returned after a checker verdict is stored."""

    success: bool
    decision_status: DecisionStatus
    record: DecisionApprovalRecord


class SubmitDecisionRequest(BaseModel):
    """Request payload to submit an analyst review decision."""

    action: DecisionAction
    reason_code: str = Field(..., min_length=2, max_length=100)
    analyst_id: str = Field(..., min_length=2, max_length=100)
    notes: str = Field(..., min_length=5, max_length=2000)
    override_score: float | None = Field(default=None, ge=0.0, le=1.0)
    package: DecisionPackageInput | None = None  # DI-02; required when APIConfig.require_decision_package


class StaffRosterResponse(BaseModel):
    """Maker and checker ids for the role switcher (never any secret)."""

    makers: list[str]
    checkers: list[str]


class QueueSummaryResponse(BaseModel):
    """Role desk KPIs for the logged-in user; counts match the dual queue (latest decision per VALIDATION case)."""

    username: str
    role: str
    total_cases: int
    pending_total: int
    pending_approval: int
    returned_to_me: int
    pending_approval_by_me: int
    approved_total: int
    rejected_total: int
    escalated_total: int


class StaffWorkloadResponse(BaseModel):
    """Per-staff case count for the current quota day (local calendar day in `timezone`)."""

    staff_id: str
    role: Literal["maker", "checker"]
    timezone: str
    window_start_utc: str
    window_end_utc: str
    today_count: int
    daily_limit: int
    remaining: int
    utilization_pct: float
    quota_exceeded: bool


class SubmitDecisionResponse(BaseModel):
    """Response returned upon saving analyst review decision."""

    success: bool
    decision_id: int
    message: str
    record: AnalystDecisionRecord


class MonitoringStabilityOverview(BaseModel):
    """Domain population and characteristic stability metrics."""

    slice_label: str
    mean_csi: float
    max_csi: float
    status: str
    total_features: int
    stable_count: int
    warning_count: int
    critical_count: int
    top_drifting_features: list[dict[str, Any]]
    temporal_trend: list[dict[str, Any]]
    reference_split: str | None = None
    reference_period: str | None = None
    evaluation_split: str | None = None
    evaluation_period: str | None = None
    test_rows: int | None = None


# ---------------------------------------------------------------------------
# API v1 Schemas (Dual-Model Comparator, TreeSHAP & What-If DSR Simulator)
# ---------------------------------------------------------------------------


class ReplayProvenance(BaseModel):
    """Historical replay lineage, without a PIT or deployment assertion."""

    dataset_source: str | None = None
    split: str = "VALIDATION"
    release: str | None = None
    model_identity: str | None = None
    protocol: str | None = None
    model_status: str = "UNAVAILABLE"
    artifact_ref: str | None = None
    pit_status: str = "NOT_VERIFIED"


class ModelScoreDetail(BaseModel):
    """Credit scoring details for a single model."""

    pd: float = Field(..., ge=0.0, le=1.0, description="Probability of Default (0.0 to 1.0)")
    raw_pd: float | None = Field(default=None, ge=0.0, le=1.0, description="Raw uncalibrated Probability of Default")
    calibrated_pd: float | None = Field(default=None, ge=0.0, le=1.0, description="Calibrated Probability of Default via Platt Scaling")
    score: int = Field(..., ge=300, le=850, description="Internal illustrative score (300 to 850)")
    risk_tier: RiskTier
    recommendation: Recommendation
    provenance: ReplayProvenance | None = None


class DualModelScore(BaseModel):
    """Head-to-head score comparison between Champion A and Challenger V4."""

    case_id: int | None = Field(default=None, description="Application case ID if linked to a specific case")
    champion: ModelScoreDetail
    challenger: ModelScoreDetail
    score_delta: int = Field(..., description="Challenger score minus Champion score")
    pd_delta: float = Field(..., description="Challenger PD minus Champion PD")
    recommendation_divergence: bool = Field(
        ..., description="True if Champion and Challenger recommend different actions"
    )


class DualCaseSummary(BaseModel):
    """Application summary in the underwriting queue with side-by-side scores."""

    case_id: int
    date_decision: str
    credit_amount: float | None = None
    annuity: float | None = None
    primary_income: float | None = None
    dsr: float | None = Field(default=None, description="Debt Service Ratio (%)")
    champion: ModelScoreDetail
    challenger: ModelScoreDetail
    recommendation_divergence: bool = False
    decision_status: DecisionStatus = DecisionStatus.PENDING
    decision_action: str | None = None
    decision_analyst: str | None = None
    decided_at: str | None = None


class DualCaseListResponse(BaseModel):
    """Paginated list of loan applications with dual-model scores."""

    total: int
    page: int
    page_size: int
    total_pages: int
    cases: list[DualCaseSummary]


class TreeSHAPFactor(BaseModel):
    """Individual feature contribution under TreeSHAP."""

    feature_name: str
    display_name_vi: str
    display_name_en: str
    feature_value: Any = None
    shap_value: float = Field(..., description="SHAP value in log-odds space")
    direction: str = Field(..., description="'RISK_INCREASING' or 'RISK_DECREASING'")
    importance_rank: int
    domain_group: str = Field(default="GENERAL")
    description_vi: str
    policy_flag: Literal["NONE", "SENSITIVE_DEMOGRAPHIC", "EXTINCT_TAX"] = "NONE"
    is_missing_value: bool = False


class CreditReasonCode(BaseModel):
    """Layer-1 business reason code: SHAP log-odds summed over one domain (never converted to a PD share)."""

    code: str
    label_vi: str
    kind: Literal["CREDIT_BEHAVIOUR", "NO_RECORD"]
    shap_sum: float = Field(..., description="Summed SHAP log-odds of the group")
    feature_count: int
    contributing_features_vi: list[str]


class DualTreeSHAPResponse(BaseModel):
    """TreeSHAP local explanation factors for an applicant."""

    case_id: int
    base_value: float
    top_risk_increasing: list[TreeSHAPFactor]
    top_risk_decreasing: list[TreeSHAPFactor]
    all_factors: list[TreeSHAPFactor]
    reason_codes_risk: list[CreditReasonCode] = Field(default_factory=list)
    reason_codes_protective: list[CreditReasonCode] = Field(default_factory=list)
    excluded_risk_share_pct: float = 0.0
    reason_code_disclosure_vi: str = ""


class ApplicantDetailW4(BaseModel):
    """Comprehensive applicant profile with Gold Wave 4 attributes."""

    case_id: int
    date_decision: str
    credit_amount: float | None = None
    annuity: float | None = None
    primary_income: float | None = None
    dsr: float | None = None
    credit_to_income: float | None = None
    applicant_age: float | None = None
    gender: str | None = None
    education_level: str | None = None
    marital_status: str | None = None
    num_dependents: float | None = None
    housing_type: str | None = None
    income_source_type: str | None = None
    employment_length: str | None = None
    bureau_active_credits_count: float | None = None
    bureau_total_debt: float | None = None
    cba_active_overdue_max: float | None = None
    d01_applprev_record_count: float | None = None
    has_debitcard: bool | None = None
    has_deposit: bool | None = None
    has_tax_records: bool | None = None
    attributes_by_group: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PolicyRuleTriggerSchema(BaseModel):
    """One policy rule that fired on the case (Wave 3 Slice 3B)."""

    code: str
    severity: Literal["HARD_BLOCK", "SENIOR_ONLY"]
    title_vi: str
    detail_vi: str
    threshold_desc: str


class PolicyEvaluationSchema(BaseModel):
    """Case-level policy guardrails plus the senior-checker requirement of the latest Maker proposal."""

    enforced: bool = Field(..., description="False: advisory only (CREDIT_RISK_ENFORCE_GUARDRAILS off), the API blocks nothing")
    blocks_straight_approve: bool
    requires_senior_checker: bool
    bureau_outage_detected: bool
    triggers: list[PolicyRuleTriggerSchema]
    summary_vi: str
    senior_checker_ids: list[str]
    latest_proposal_requires_senior: bool = False
    latest_proposal_senior_reasons: list[str] = Field(default_factory=list)


class DualCaseDetailResponse(BaseModel):
    """Full detail response with dual scores, TreeSHAP, and audit history."""

    applicant: ApplicantDetailW4
    dual_score: DualModelScore
    shap_explanation: DualTreeSHAPResponse
    decision_history: list[AnalystDecisionRecord]
    latest_decision: AnalystDecisionRecord | None = None
    decision_status: DecisionStatus = DecisionStatus.PENDING
    policy_guardrails: PolicyEvaluationSchema | None = None


class DSRSimulationRequest(BaseModel):
    """Request payload for What-If scenario DSR simulation."""

    case_id: int
    requested_credit_amount: float = Field(..., gt=0.0, description="Simulated loan principal amount")
    term_months: int = Field(..., ge=1, le=120, description="Simulated loan duration in months")
    annual_interest_rate: float = Field(
        default=0.18, ge=0.01, le=1.0, description="Annual nominal interest rate (0.01 to 1.0)"
    )
    verified_monthly_income: float = Field(..., gt=0.0, description="Verified monthly borrower income")
    existing_monthly_debt: float = Field(default=0.0, ge=0.0, description="Other active monthly debt payments")
    requested_annuity: float | None = Field(
        default=None, gt=0.0,
        description="Monthly installment to simulate as-is (e.g. the case's own annuity); None = derive it from amount, term and rate",
    )


class DSRSimulationResponse(BaseModel):
    """Response payload for What-If scenario DSR simulation."""

    case_id: int
    simulated_annuity: float
    simulated_dsr: float
    dsr_status: str = Field(..., description="'SAFE', 'CAUTION', or 'CRITICAL'")
    illustrative_safe_threshold: float = 40.0
    illustrative_caution_threshold: float = 60.0
    original_pd: float
    simulated_pd: float
    original_score: int
    simulated_score: int
    score_delta: int
    original_tier: RiskTier
    simulated_tier: RiskTier
    simulated_recommendation: Recommendation
    summary_vi: str


class GlobalFeatureGainItem(BaseModel):
    """Global feature importance gain and split count from LightGBM."""

    feature_name: str
    display_name_vi: str
    domain_code: str
    gain: float
    split_count: int


class MonthlyCohortMetric(BaseModel):
    """Reported monthly VALIDATION metrics; derivation may be unavailable."""

    month: str
    rows: int
    defaults: int
    default_rate_pct: float
    auc_champion: float
    auc_challenger: float
    auc_delta: float
    provenance_status: str = "UNAVAILABLE"


class BenchmarkOverviewResponse(BaseModel):
    """Audited head-to-head performance benchmark between Champion A and Challenger V4."""

    champion_roc_auc: float
    challenger_roc_auc: float
    auc_delta: float
    champion_gini: float
    challenger_gini: float
    gini_delta: float
    score_psi: float
    psi_status: str
    verdict: str
    protocol: str = "clean_3way"
    split: str = "VALIDATION"
    champion_provenance: ReplayProvenance | None = None
    challenger_provenance: ReplayProvenance | None = None
    parity_b_challenger_roc_auc: float | None = None
    parity_b_protocol: str | None = None
    validation_sample_size: int
    champion_predictors: int | None = None
    challenger_predictors: int | None = None
    champion_ks: float | None = None
    challenger_ks: float | None = None
    champion_brier: float | None = None
    challenger_brier: float | None = None
    champion_pr_auc: float | None = None
    challenger_pr_auc: float | None = None
    top_features: list[GlobalFeatureGainItem] = Field(default_factory=list)
    monthly_cohorts: list[MonthlyCohortMetric] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Verdelo Financial Analytics & Insights Schemas
# ---------------------------------------------------------------------------


class SplineTrendPoint(BaseModel):
    """Data point for smooth Bezier spline area forecast chart."""

    label: str
    actual_disbursed: float
    expected_loss: float
    projected_loss: float | None = None
    is_forecast: bool = False
    milestone: str | None = None


class MonthlyLossPoint(BaseModel):
    """One decision month of the serving-model book: amounts in original units, loss rates on the disbursed amount (LGD-free)."""

    month: str
    rows: int
    is_full_month: bool = Field(..., description="False for 2020-04 (only 01-09/04 is VALIDATION)")
    defaults: int
    disbursed_billion: float
    expected_loss_million_at_lgd1: float = Field(..., description="SUM(credit_amount * challenger_pd) / 1e6, LGD = 1")
    actual_loss_million_at_lgd1: float = Field(..., description="SUM(credit_amount * actual_default) / 1e6, LGD = 1")
    expected_loss_rate_pct: float = Field(..., description="SUM(credit_amount * pd) / SUM(credit_amount) * 100")
    actual_loss_rate_pct: float = Field(..., description="SUM(credit_amount * actual_default) / SUM(credit_amount) * 100")
    avg_pd_pct: float
    actual_default_rate_pct: float


class CutoffGridPoint(BaseModel):
    """Keep the `kept_cases` lowest-PD cases; amounts in original units at LGD = 1 (the UI scales by its LGD slider)."""

    retention_pct: int
    pd_cutoff: float = Field(..., description="Highest PD still kept")
    kept_cases: int
    rejected_cases: int
    kept_defaults: int
    caught_defaults: int
    bad_capture_rate_pct: float
    kept_default_rate_pct: float
    kept_exposure: float
    rejected_exposure: float
    kept_el_lgd1: float = Field(..., description="Model-specific estimate (own calibration): never used to rank models")
    kept_actual_loss_lgd1: float
    avoided_actual_loss_lgd1: float


class CutoffSimulationResponse(BaseModel):
    """Read-only retention-rate simulation, serving model vs Champion A, on the 3 full VALIDATION months."""

    months: list[str]
    total_cases: int
    total_defaults: int
    total_exposure: float
    total_actual_loss_lgd1: float
    default_lgd: float
    retention_rule: str
    challenger: list[CutoffGridPoint]
    champion: list[CutoffGridPoint]
    ranking_note_vi: str
    selection_bias_note_vi: str
    readonly_policy_note_vi: str


OverrideDirection = Literal[
    "LOW_SIDE_OVERRIDE", "HIGH_SIDE_OVERRIDE", "EXPLICIT_OVERRIDE_NEUTRAL", "ALIGNED_OR_MANUAL_REVIEW", "UNSCORED"
]


class OverrideReasonCount(BaseModel):
    """Historical override proposals sharing one reason code; share_pct of all historical overrides."""

    reason_code: str
    count: int
    share_pct: float


class OverrideMakerStat(BaseModel):
    """All historical proposals of one Maker (identity matched with normalize_id, as in the Wave 1C queue)."""

    analyst_id: str
    total_decisions: int
    scored_decisions: int
    override_decisions: int
    override_rate_pct: float = Field(..., description="override_decisions / scored_decisions * 100")
    returned_by_checker: int = Field(..., description="Proposals of this Maker with a Checker REJECT verdict")


class OverrideRecentItem(BaseModel):
    """One historical override proposal (newest first)."""

    decision_id: int
    case_id: int
    analyst_id: str
    action: str
    direction: OverrideDirection
    challenger_pd: float
    override_score: float | None = None
    model_recommendation: Recommendation
    reason_code: str
    decision_status: DecisionStatus
    checker_id: str | None = None
    created_at: str


class OverrideGovernanceResponse(BaseModel):
    """GET /api/v1/analytics/override-summary (risk_manager): override governance over the local SQLite audit log."""

    # Portfolio view: latest proposal per scored case_id
    latest_scored_cases: int
    latest_unscored_cases: int
    latest_override_cases: int
    latest_override_rate_pct: float
    latest_low_side: int
    latest_high_side: int
    latest_neutral: int
    latest_override_pending_approval: int
    latest_override_confirmed: int
    latest_override_rejected_by_checker: int
    # Historical view: every analyst_decisions row
    all_historical_decisions: int
    unscored_decisions: int
    historical_override_decisions: int
    checker_rejected_overrides: int
    reason_breakdown: list[OverrideReasonCount]
    makers: list[OverrideMakerStat]
    recent_overrides: list[OverrideRecentItem]
    thresholds_note_vi: str
    demo_audit_disclaimer_vi: str


class DualBarPeriod(BaseModel):
    """Period data for clustered dual-bar chart (Disbursed vs Recovered)."""

    period: str
    inflow_disbursed: float
    outflow_collections: float
    net_retained: float


class RiskTierBreakdown(BaseModel):
    """Portfolio distribution across internal risk tiers."""

    tier: RiskTier
    count: int
    percentage: float
    total_exposure: float
    avg_score: int
    color_token: str


class HeatmapDay(BaseModel):
    """Day-level underwriting activity for GitHub-style calendar heatmap."""

    day: int
    date_str: str
    application_count: int
    avg_pd: float
    intensity_level: int = Field(..., ge=0, le=4)


class NoticedInsight(BaseModel):
    """Structured AI/Quant Insight Card matching Verdelo 'Noticed' carousel."""

    id: str
    category: str
    category_color: str
    headline: str
    context_metrics: str
    detail_vi: str
    cta_label: str
    cta_target: str


class UnderwritingCapacity(BaseModel):
    """Real-time daily safe underwriting headroom widget."""

    daily_limit_billion: float
    current_approved_billion: float
    remaining_headroom_billion: float
    utilization_pct: float
    safe_status: str


class AlertItem(BaseModel):
    """Notification alert for Header dropdown drawer."""

    id: str
    category: str
    title: str
    description: str
    timestamp: str
    severity: str
    unread: bool = True


class ScoreDistributionBin(BaseModel):
    """Internal score distribution bucket for cutoff curve analysis."""

    score_range: str
    min_score: int
    max_score: int
    good_count: int
    bad_count: int
    total_count: int
    bad_rate_pct: float
    approval_share_pct: float


class MigrationCell(BaseModel):
    """Single cell in 4x4 Risk Migration Transition Matrix."""

    champion_tier: str
    challenger_tier: str
    count: int
    percentage: float
    total_exposure_billion: float
    migration_type: str


class SegmentRiskMetric(BaseModel):
    """Risk breakdown for a demographic/financial segment."""

    segment_category: str
    segment_name: str
    count: int
    percentage: float
    avg_pd: float
    avg_score: int
    avg_credit_amount_million: float
    avg_credit_amount: float | None = None  # original units, not divided by 1e6
    avg_dsr: float
    high_risk_share_pct: float


class RiskAnalyticsBucket(BaseModel):
    """Business risk analytics bucket (Liquidity, bureau, Anti-fraud)."""

    bucket_label: str
    count: int
    percentage: float
    predicted_pd_pct: float
    actual_default_pct: float
    secondary_metric_pct: float | None = None


class DecileCalibrationPoint(BaseModel):
    """10-decile model calibration and default lift data point."""

    decile: int
    count: int
    champion_pd_pct: float
    challenger_pd_pct: float
    actual_default_pct: float
    actual_defaults_count: int
    cumulative_bad_capture_pct: float


class PortfolioInsightsResponse(BaseModel):
    """Complete portfolio insights and analytics payload matching Verdelo UI."""

    total_portfolio_exposure_billion: float
    cumulative_expected_loss_pct: float | None
    assumed_lgd: float | None = Field(default=None, description="Assumed LGD used in EL = PD x EAD x LGD (not measured on this data)")
    spline_trend: list[SplineTrendPoint]
    dual_bar_data: list[DualBarPeriod]
    risk_distribution: list[RiskTierBreakdown]
    calendar_heatmap: list[HeatmapDay]
    noticed_insights: list[NoticedInsight]
    underwriting_capacity: UnderwritingCapacity | None = None
    alerts: list[AlertItem]
    avg_dsr: float | None = Field(default=None, description="Average portfolio DSR (%) when available")
    sample_case_score: DualModelScore | None = Field(default=None, description="Actual first case dual score from database")
    champion_provenance: ReplayProvenance | None = None
    challenger_provenance: ReplayProvenance | None = None
    score_distribution: list[ScoreDistributionBin] = Field(default_factory=list)
    migration_matrix: list[MigrationCell] = Field(default_factory=list)
    segment_risks: list[SegmentRiskMetric] = Field(default_factory=list)
    liquidity_tiers: list[RiskAnalyticsBucket] = Field(default_factory=list)
    bureau_velocity: list[RiskAnalyticsBucket] = Field(default_factory=list)
    antifraud_signals: list[RiskAnalyticsBucket] = Field(default_factory=list)
    decile_calibration: list[DecileCalibrationPoint] = Field(default_factory=list)
    monthly_loss_trend: list[MonthlyLossPoint] = Field(default_factory=list)



class LoginRequest(BaseModel):
    """Demo login payload (SPEC-UI-POLISH-AUTH-GRAPH-V1.1)."""

    username: str = Field(..., min_length=2, max_length=100)
    password: str = Field(..., min_length=1, max_length=200)


class AuthUser(BaseModel):
    """Logged-in staff member; never carries a password, hash or session token."""

    username: str
    display_name: str
    role: Literal["maker", "checker", "risk_manager"]
    daily_limit: int | None = Field(default=None, description="20 maker / 30 checker by default; None for the read-only risk_manager")


class LoginResponse(BaseModel):
    user: AuthUser


# ---------------------------------------------------------------------------
# Per-case PIT credit history (SPEC-WEB-UI-WAVE1-PA-A-V2, slice 1A)
# ---------------------------------------------------------------------------

CreditHistorySource = Literal["INTERNAL_APPL", "BUREAU_ACTIVE", "BUREAU_CLOSED"]
TriState = Literal["YES", "NO", "UNKNOWN"]


class CreditHistoryRecordItem(BaseModel):
    """One record before T0: a previous internal application or one bureau contract slot (raw units; None = not observed)."""

    source: CreditHistorySource
    num_group1: int
    priority_rank: int = Field(..., ge=1, description="1 = first to review (current overdue, then other active, recent declines, past delinquency)")
    priority_bucket: int = Field(..., ge=0, le=4)
    status: str
    days_before_t0: int | None = Field(default=None, gt=0, description="days between the start / creation date and T0; None = start date unknown")
    d2_min_months_ago: int | None = Field(default=None, ge=1)
    d2_months: int | None = None
    credit_amount: float | None = None
    annuity: float | None = None
    outstanding_debt: float | None = None
    current_overdue_amount: float | None = None
    current_dpd: float | None = None
    historical_max_dpd: float | None = None
    historical_max_overdue: float | None = None
    historical_max_dpd_6m: float | None = None
    is_currently_overdue: bool | None = None
    d1_merged_rows: int | None = None
    has_d2_obs: bool = False
    start_date: date | None = None
    end_date: date | None = None
    repayment_date: date | None = None


class CaseCreditHistoryResponse(BaseModel):
    """All PIT records of a VALIDATION case in underwriting priority order, plus reference rule signals (never added to the PD)."""

    case_id: int
    available: bool
    date_decision: str | None = None
    total_records: int = 0
    returned_records: int = 0
    truncated: bool = False
    internal_count: int = 0
    bureau_active_slots: int = 0
    bureau_closed_slots: int = 0
    d1_merged_slot_count: int = 0
    unknown_start_count: int = 0
    active_overdue_status: TriState = "UNKNOWN"
    has_historical_overdue: TriState = "UNKNOWN"
    recent_internal_rejections_90d: int = 0
    recent_internal_rejection_burst: bool = False
    recent_internal_velocity_90d: int = 0
    recent_bureau_velocity_90d: int = 0
    high_recent_internal_velocity: bool = False
    high_recent_bureau_velocity: bool = False
    snapshot_timing_note_vi: str = ""
    rule_signal_disclaimer_vi: str = ""
    records: list[CreditHistoryRecordItem] = Field(default_factory=list)
