export type RiskTier = 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
export type Recommendation = 'RECOMMEND_APPROVAL' | 'REVIEW_REQUIRED' | 'RECOMMEND_DECLINE';
export type DecisionAction = 'APPROVE' | 'REJECT' | 'OVERRIDE' | 'ESCALATE';

export interface ReplayProvenance {
  dataset_source: string | null;
  split: 'VALIDATION';
  release: string | null;
  model_identity: string | null;
  protocol: string | null;
  model_status: string;
  artifact_ref: string | null;
  pit_status: string;
}

// ---------------------------------------------------------------------------
// API v1 Types (Dual-Model Comparator, TreeSHAP & What-If DSR Simulator)
// ---------------------------------------------------------------------------

export interface ModelScoreDetail {
  pd: number;
  score: number;
  risk_tier: RiskTier;
  recommendation: Recommendation;
  provenance: ReplayProvenance | null;
}

export interface DualModelScore {
  case_id?: number | null;
  champion: ModelScoreDetail;
  challenger: ModelScoreDetail;
  score_delta: number;
  pd_delta: number;
  recommendation_divergence: boolean;
}

export interface DualCaseSummary {
  case_id: number;
  date_decision: string;
  credit_amount: number | null;
  annuity: number | null;
  primary_income: number | null;
  dsr: number | null;
  champion: ModelScoreDetail;
  challenger: ModelScoreDetail;
  recommendation_divergence: boolean;
  decision_status: string;
  decision_action: string | null;
  decision_analyst: string | null;
  decided_at: string | null;
}

export interface DualCaseListResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  cases: DualCaseSummary[];
}

export interface TreeSHAPFactor {
  feature_name: string;
  display_name_vi: string;
  display_name_en: string;
  feature_value: any;
  shap_value: number;
  direction: 'RISK_INCREASING' | 'RISK_DECREASING';
  importance_rank: number;
  domain_group: string;
  description_vi: string;
  policy_flag?: 'NONE' | 'SENSITIVE_DEMOGRAPHIC' | 'EXTINCT_TAX';
  is_missing_value?: boolean;
}

/** Layer-1 reason code: summed SHAP log-odds of one domain (not a PD share). */
export interface CreditReasonCode {
  code: string;
  label_vi: string;
  kind: 'CREDIT_BEHAVIOUR' | 'NO_RECORD';
  shap_sum: number;
  feature_count: number;
  contributing_features_vi: string[];
}

export interface DualTreeSHAPResponse {
  case_id: number;
  base_value: number;
  top_risk_increasing: TreeSHAPFactor[];
  top_risk_decreasing: TreeSHAPFactor[];
  all_factors: TreeSHAPFactor[];
  reason_codes_risk?: CreditReasonCode[];
  reason_codes_protective?: CreditReasonCode[];
  excluded_risk_share_pct?: number;
  reason_code_disclosure_vi?: string;
}

export interface ApplicantDetailW4 {
  case_id: number;
  date_decision: string;
  credit_amount: number | null;
  annuity: number | null;
  primary_income: number | null;
  dsr: number | null;
  credit_to_income: number | null;
  applicant_age: number | null;
  gender: string | null;
  education_level: string | null;
  marital_status: string | null;
  num_dependents: number | null;
  housing_type: string | null;
  income_source_type: string | null;
  employment_length: string | null;
  bureau_active_credits_count: number | null;
  bureau_total_debt: number | null;
  cba_active_overdue_max: number | null;
  d01_applprev_record_count: number | null;
  has_debitcard: boolean | null;
  has_deposit: boolean | null;
  has_tax_records: boolean | null;
  attributes_by_group: Record<string, Record<string, any>>;
}

/** Wave 3 Slice 3B: one policy rule that fired on the case. */
export interface PolicyRuleTrigger {
  code: 'ACTIVE_OVERDUE_BLOCK' | 'EXCESSIVE_DSR_BLOCK' | 'BUREAU_DATA_UNAVAILABLE' | 'HIGH_CREDIT_AMOUNT_SENIOR' | string;
  severity: 'HARD_BLOCK' | 'SENIOR_ONLY';
  title_vi: string;
  detail_vi: string;
  threshold_desc: string;
}

/** Case-level policy guardrails; `enforced` false means advisory only (the API blocks nothing). */
export interface PolicyEvaluation {
  enforced: boolean;
  blocks_straight_approve: boolean;
  requires_senior_checker: boolean;
  bureau_outage_detected: boolean;
  triggers: PolicyRuleTrigger[];
  summary_vi: string;
  senior_checker_ids: string[];
  latest_proposal_requires_senior: boolean;
  latest_proposal_senior_reasons: string[];
}

export interface DualCaseDetailResponse {
  applicant: ApplicantDetailW4;
  dual_score: DualModelScore;
  shap_explanation: DualTreeSHAPResponse;
  decision_history: AnalystDecisionRecord[];
  latest_decision: AnalystDecisionRecord | null;
  decision_status: string;
  policy_guardrails?: PolicyEvaluation | null;
}

export interface DSRSimulationRequest {
  case_id: number;
  requested_credit_amount: number;
  term_months: number;
  annual_interest_rate: number;
  verified_monthly_income: number;
  existing_monthly_debt: number;
  /** Installment to simulate as-is (the case's own annuity); omitted = derived from amount, term and rate. */
  requested_annuity?: number | null;
}

export interface DSRSimulationResponse {
  case_id: number;
  simulated_annuity: number;
  simulated_dsr: number;
  dsr_status: 'SAFE' | 'CAUTION' | 'CRITICAL';
  illustrative_safe_threshold: number;
  illustrative_caution_threshold: number;
  original_pd: number;
  simulated_pd: number;
  original_score: number;
  simulated_score: number;
  score_delta: number;
  original_tier: RiskTier;
  simulated_tier: RiskTier;
  simulated_recommendation: Recommendation;
  summary_vi: string;
}

export interface GlobalFeatureGainItem {
  feature_name: string;
  display_name_vi: string;
  domain_code: string;
  gain: number;
  split_count: number;
}

export interface MonthlyCohortMetric {
  month: string;
  rows: number;
  defaults: number;
  default_rate_pct: number;
  auc_champion: number;
  auc_challenger: number;
  auc_delta: number;
  provenance_status: string;
}

export interface BenchmarkOverview {
  champion_roc_auc: number;
  challenger_roc_auc: number;
  auc_delta: number;
  champion_gini: number;
  challenger_gini: number;
  gini_delta: number;
  score_psi: number;
  psi_status: string;
  verdict: string;
  protocol: string;
  split: 'VALIDATION';
  champion_provenance: ReplayProvenance | null;
  challenger_provenance: ReplayProvenance | null;
  parity_b_challenger_roc_auc: number | null;
  parity_b_protocol: string | null;
  validation_sample_size: number;
  champion_predictors: number | null;
  challenger_predictors: number | null;
  champion_ks?: number | null;
  challenger_ks?: number | null;
  champion_brier?: number | null;
  challenger_brier?: number | null;
  champion_pr_auc?: number | null;
  challenger_pr_auc?: number | null;
  top_features?: GlobalFeatureGainItem[];
  monthly_cohorts?: MonthlyCohortMetric[];
}

export interface HealthStatus {
  status: string;
  service: string;
  models: {
    champion: { loaded: boolean; version: string; predictors_count: number };
    challenger: { loaded: boolean; version: string; digest: string; predictors_count: number };
  };
  database: {
    gold_release: string;
    validation_records: number;
    audit_db_ready: boolean;
  };
}

// ---------------------------------------------------------------------------
// Legacy Types (Preserved for Backward Compatibility)
// ---------------------------------------------------------------------------

export interface CaseSummary {
  case_id: number;
  date_decision: string;
  week_num: number;
  risk_score: number;
  risk_tier: RiskTier;
  recommendation: Recommendation;
  decision_status: string;
  credit_amount: number | null;
  annuity: number | null;
  primary_income: number | null;
  decision_action: string | null;
  decision_analyst: string | null;
  decided_at: string | null;
}

export interface CaseListResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  cases: CaseSummary[];
}

export interface SHAPFactor {
  feature_name: string;
  display_name: string;
  feature_value: string | number | null;
  shap_value: number;
  direction: 'RISK_INCREASING' | 'RISK_DECREASING';
  importance_rank: number;
  description: string;
}

export interface ApplicantDetail {
  case_id: number;
  date_decision: string;
  week_num: number;
  risk_score: number;
  risk_tier: RiskTier;
  recommendation: Recommendation;
  credit_amount: number | null;
  annuity: number | null;
  primary_income: number | null;
  debt_to_income: number | null;
  annuity_to_income: number | null;
  employment_change_flag: number | null;
  same_phone_count: number | null;
  prev_applications_count: number | null;
  credit_bureau_records: number | null;
  active_overdue_max: number | null;
  key_attributes: Record<string, any>;
}

export interface DecisionApprovalRecord {
  approval_id: number;
  decision_id: number;
  checker_id: string;
  verdict: 'CONFIRM' | 'REJECT';
  notes?: string | null;
  created_at: string;
}

export interface AnalystDecisionRecord {
  decision_id: number;
  case_id: number;
  action: DecisionAction | string;
  reason_code: string;
  analyst_id: string;
  notes: string;
  override_score: number | null;
  created_at: string;
  approval?: DecisionApprovalRecord | null;
  /** DI-02: immutable decision package (null for proposals made before DI-02). */
  package?: DecisionPackageRecord | null;
  package_status?: PackageStatus;
}

// ------------------------------------------------------------------ DI-02 decision package (SPEC-DI02-DECISION-PACKAGE-V1 Rev 1)
export type PackageStatus = 'OK' | 'INTEGRITY_MISMATCH' | 'LEGACY_NO_PACKAGE';
export type VerificationItemCode = 'INCOME' | 'CIC' | 'RESIDENCE_PHONE' | 'FRAUD_CHECK';
export type VerificationStatus = 'VERIFIED_PASS' | 'VERIFIED_FAIL' | 'NOT_VERIFIED' | 'DATA_UNAVAILABLE';
export type VerificationSource =
  | 'DOCUMENT_REF_MAKER_ENTERED'
  | 'PHONE_CALL'
  | 'BUREAU_SNAPSHOT_VALIDATION'
  | 'INTERNAL_RECORD'
  | 'OTHER';
export type ConditionCode =
  | 'INCOME_DOC_BEFORE_DISBURSEMENT'
  | 'REDUCED_AMOUNT'
  | 'CO_BORROWER_OR_GUARANTOR'
  | 'BUREAU_REFRESH'
  | 'OTHER';

/** Maker-side draft: '' = no result chosen yet (never sent as a status). */
export interface VerificationDraftItem {
  item_code: VerificationItemCode;
  status: VerificationStatus | '';
  evidence_ref: string;
  source: VerificationSource | '';
  note: string;
}

export interface CreditCondition {
  code: ConditionCode;
  text: string;
  verifier_role: 'maker' | 'checker';
  due_days: number;
}

export interface ProposedTermsDraft {
  amount: number | null;
  term_months: number;
  annual_rate_assumed: number;
  /** null = unknown; never sent as 0. */
  existing_monthly_debt: number | null;
  existing_debt_source: 'MAKER_DECLARED' | 'DOCUMENT_REF' | null;
}

export interface DecisionPackageInput {
  verification: { item_code: VerificationItemCode; status: VerificationStatus; evidence_ref: string | null; source: VerificationSource | null; note: string | null }[];
  proposed_terms: ProposedTermsDraft & { amount: number };
  conditions: CreditCondition[];
  deviation_reason: string | null;
  include_whatif_annex: boolean;
}

export interface PackageVerificationItem {
  item_code: VerificationItemCode;
  status: VerificationStatus;
  evidence_ref: string | null;
  source: VerificationSource | null;
  note: string | null;
  verified_by: string;
  verified_at: string;
}

export interface PackageCreditTerms {
  original: { amount: number; annuity: number | null; income: number | null };
  proposed: {
    amount: number;
    term_months: number;
    annual_rate_assumed: number;
    annuity: number;
    income_basis: string;
    existing_monthly_debt: number | null;
    existing_debt_source: string | null;
  };
  dsr_loan_only: number | null;
  dsr_total: number | null;
  dsr_scope_note: string;
  conditions: CreditCondition[];
  deviation_reason: string | null;
}

export interface DecisionPackageContent {
  schema_version: number;
  data_context: string;
  case_id: number;
  decision_id: number;
  version: number;
  supersedes_decision_id: number | null;
  created_at: string;
  maker_id: string;
  model_snapshot: { model_id: string; pd: number; pd_serialized: number; risk_tier: string; recommendation: string };
  bundle_identity: { serving_version: string; candidate_id: string | null; gold_release_id: string | null; candidate_manifest_sha256: string; calibrator_params_sha256: string };
  policy_snapshot: {
    enforce_policy_guardrails: boolean;
    inputs_original: { credit_amount: number | null; dsr: number | null; cba_active_overdue_max: number | null; bureau_unavailable: boolean };
    inputs_proposed: { credit_amount: number; dsr: number | null };
    triggers_original: string[];
    triggers_proposed: string[];
    hard_block_codes: string[];
    requires_senior: boolean;
  };
  verification: PackageVerificationItem[];
  credit_terms: PackageCreditTerms;
  whatif_annex: { label: string; simulated_pd: number; simulated_tier: string; simulated_score: number; note_vi: string } | null;
}

export interface DecisionPackageRecord {
  package_id: number;
  decision_id: number;
  version: number;
  schema_version: number;
  package_sha256: string;
  created_at: string;
  content: DecisionPackageContent | null;
}

export type NavView = 'overview' | 'insights' | 'queue' | 'comparator' | 'monitoring' | 'research_lab';

// Research snapshot shapes (generated frontend/src/data/researchSnapshot.ts). Only ModelEvolutionSection and ResearchLabView
// import the snapshot itself; child components receive these typed slices as props (G12 isolation policy).
export interface ResearchGraphNode {
  id: string;
  labels: readonly string[];
  properties: Readonly<Record<string, number>>;
  /** Raw days between the event / contract start and T0 (always > 0); null = date unknown. Only in sampleGraphs. */
  days_before_t0?: number | null;
}

export interface ResearchGraphEdge {
  id: string;
  type: string;
  start: string;
  end: string;
  properties: { gat_attention_weight: number };
}

export interface ResearchGraph {
  case_id: number;
  nodes: readonly ResearchGraphNode[];
  relationships: readonly ResearchGraphEdge[];
  cypher_preview: readonly string[];
}

export interface ResearchRouterRow {
  router: string;
  capacity: number;
  routed: number;
  auto_roc_auc: number;
  wrong_decision_rate: number;
  auto_approve_bad_rate: number | null;
  routed_bad_rate: number | null;
  auc_signal_to_wrong: number;
}

export interface ResearchRouting {
  status: string;
  score_source: string;
  label: string;
  tau_reject: number;
  n_mature: number;
  zones: Readonly<Record<string, { approve_below: number; reject_above: number }>>;
  no_routing: { auto_roc_auc: number; wrong_decision_rate: number; auto_approve_bad_rate: number };
  routers: readonly ResearchRouterRow[];
}

export interface ResearchWarnings {
  sla: {
    target_bad_rate: number;
    prior_train_stop: number;
    prior_validation_mature: number;
    global: { bad_rate: number; ci95_low: number; ci95_high: number; violation: boolean };
    months_in_violation: readonly string[];
    months: readonly string[];
  };
  epistemic: { lr_deviance: number; lr_p_value: number; ood_auroc: Readonly<Record<string, number>> };
  week0: Readonly<Record<string, { ols_slope: number; theil_sen_slope: number; slope_without_week0: number; week0_gini: number }>>;
}

export type ResearchZone = 'AUTO_APPROVE' | 'MAKER_CHECKER_REVIEW' | 'AUTO_REJECT';

/** One VALIDATION ego-graph of scripts/extract_e08_sample_graphs.py (research only). */
export interface ResearchSampleCase {
  key: string;
  case_id: number;
  date_decision: string;
  target: number;
  pd: number;
  zone_by_capacity: Readonly<Record<string, string>>;
  k_prev: number;
  k_cba: number;
  graph: ResearchGraph;
}

export type StaffRole = 'maker' | 'checker';

/** Logged-in role: the two workflow roles plus the read-only Model Risk Manager (2nd line of defence). */
export type AppRole = StaffRole | 'risk_manager';

/** Server-side queue order (GET /api/v1/cases?sort_by=). */
export type QueueSortBy = 'case_id_asc' | 'pd_desc' | 'pd_asc' | 'amount_desc' | 'maker_priority' | 'checker_priority';

/** Filters handed to the queue by a desk KPI or an InsightsView drill-down. */
export interface QueueNavFilters {
  status?: string;
  riskTier?: string;
  /** Champion A tier: Risk Migration Matrix drill-down, risk_manager only. */
  championTier?: string;
  divergenceOnly?: boolean;
  label?: string;
}

export interface AuthUser {
  username: string;
  display_name: string;
  role: AppRole;
  daily_limit: number | null;
}

export interface StaffRoster {
  makers: string[];
  checkers: string[];
}

/** GET /api/v1/cases/queue-summary: desk KPIs for the session user (same counting as the dual queue). */
export interface QueueSummary {
  username: string;
  role: string;
  total_cases: number;
  pending_total: number;
  pending_approval: number;
  returned_to_me: number;
  pending_approval_by_me: number;
  approved_total: number;
  rejected_total: number;
  escalated_total: number;
}

export interface StaffWorkload {
  staff_id: string;
  role: StaffRole;
  timezone: string;
  window_start_utc: string;
  window_end_utc: string;
  today_count: number;
  daily_limit: number;
  remaining: number;
  utilization_pct: number;
  quota_exceeded: boolean;
}

export interface CaseDetailResponse {
  applicant: ApplicantDetail;
  base_value: number;
  shap_factors: SHAPFactor[];
  decision_history: AnalystDecisionRecord[];
  latest_decision: AnalystDecisionRecord | null;
}

export interface MonitoringStabilityOverview {
  slice_label: string;
  mean_csi: number;
  max_csi: number;
  status: string;
  total_features: number;
  stable_count: number;
  warning_count: number;
  critical_count: number;
  top_drifting_features: {
    feature: string;
    csi: number;
    status: string;
    missing_rate: number;
    baseline_missing_rate?: number | null;
    display_name_vi?: string | null; // Wave 3 Slice 3C, from FEATURE_METADATA_W4
    domain_vi?: string | null;
  }[];
  temporal_trend: {
    period: string;
    mean_csi: number;
    max_csi?: number;
    rows?: number;
    warning_count?: number;
    critical_count: number;
  }[];
  reference_split?: string | null;
  reference_period?: string | null;
  evaluation_split?: string | null;
  evaluation_period?: string | null;
  test_rows?: number | null;
}

export interface ModelInfo {
  model_version: string;
  algorithm: string;
  predictors_count: number;
  performance: {
    validation_roc_auc: number;
    validation_gini: number;
    validation_brier: number;
  };
  status: string;
  provenance: ReplayProvenance;
}

// ---------------------------------------------------------------------------
// Verdelo Insights & Financial Analytics Types
// ---------------------------------------------------------------------------

/** One decision month of the serving V5 book (original units; loss amounts at LGD = 1, rates on the disbursed amount). */
export interface MonthlyLossPoint {
  month: string;
  rows: number;
  is_full_month: boolean;
  defaults: number;
  disbursed_billion: number;
  expected_loss_million_at_lgd1: number;
  actual_loss_million_at_lgd1: number;
  expected_loss_rate_pct: number;
  actual_loss_rate_pct: number;
  avg_pd_pct: number;
  actual_default_rate_pct: number;
}

/** Keep the kept_cases lowest-PD cases; amounts in original units at LGD = 1. */
export interface CutoffGridPoint {
  retention_pct: number;
  pd_cutoff: number;
  kept_cases: number;
  rejected_cases: number;
  kept_defaults: number;
  caught_defaults: number;
  bad_capture_rate_pct: number;
  kept_default_rate_pct: number;
  kept_exposure: number;
  rejected_exposure: number;
  kept_el_lgd1: number;
  kept_actual_loss_lgd1: number;
  avoided_actual_loss_lgd1: number;
}

/** GET /api/v1/analytics/cutoff-simulation (risk_manager only, read-only). */
export interface CutoffSimulationResponse {
  months: string[];
  total_cases: number;
  total_defaults: number;
  total_exposure: number;
  total_actual_loss_lgd1: number;
  default_lgd: number;
  retention_rule: string;
  challenger: CutoffGridPoint[];
  champion: CutoffGridPoint[];
  ranking_note_vi: string;
  selection_bias_note_vi: string;
  readonly_policy_note_vi: string;
}

export type OverrideDirection =
  | 'LOW_SIDE_OVERRIDE' | 'HIGH_SIDE_OVERRIDE' | 'EXPLICIT_OVERRIDE_NEUTRAL' | 'ALIGNED_OR_MANUAL_REVIEW' | 'UNSCORED';

export interface OverrideReasonCount { reason_code: string; count: number; share_pct: number }

export interface OverrideMakerStat {
  analyst_id: string;
  total_decisions: number;
  scored_decisions: number;
  override_decisions: number;
  override_rate_pct: number;
  returned_by_checker: number;
}

export interface OverrideRecentItem {
  decision_id: number;
  case_id: number;
  analyst_id: string;
  action: string;
  direction: OverrideDirection;
  challenger_pd: number;
  override_score: number | null;
  model_recommendation: Recommendation;
  reason_code: string;
  decision_status: string;
  checker_id: string | null;
  created_at: string;
}

/** GET /api/v1/analytics/override-summary (risk_manager only, read-only over the local audit log). */
export interface OverrideGovernanceResponse {
  latest_scored_cases: number;
  latest_unscored_cases: number;
  latest_override_cases: number;
  latest_override_rate_pct: number;
  latest_low_side: number;
  latest_high_side: number;
  latest_neutral: number;
  latest_override_pending_approval: number;
  latest_override_confirmed: number;
  latest_override_rejected_by_checker: number;
  all_historical_decisions: number;
  unscored_decisions: number;
  historical_override_decisions: number;
  checker_rejected_overrides: number;
  reason_breakdown: OverrideReasonCount[];
  makers: OverrideMakerStat[];
  recent_overrides: OverrideRecentItem[];
  thresholds_note_vi: string;
  demo_audit_disclaimer_vi: string;
}

export interface SplineTrendPoint {
  label: string;
  actual_disbursed: number;
  expected_loss: number;
  projected_loss?: number | null;
  is_forecast: boolean;
  milestone?: string | null;
}

export interface DualBarPeriod {
  period: string;
  inflow_disbursed: number;
  outflow_collections: number;
  net_retained: number;
}

export interface RiskTierBreakdown {
  tier: RiskTier;
  count: number;
  percentage: number;
  total_exposure: number;
  avg_score: number;
  color_token: string;
}

export interface HeatmapDay {
  day: number;
  date_str: string;
  application_count: number;
  avg_pd: number;
  intensity_level: number;
}

export interface NoticedInsight {
  id: string;
  category: string;
  category_color: string;
  headline: string;
  context_metrics: string;
  detail_vi: string;
  cta_label: string;
  cta_target: string;
}

export interface UnderwritingCapacity {
  daily_limit_billion: number;
  current_approved_billion: number;
  remaining_headroom_billion: number;
  utilization_pct: number;
  safe_status: string;
}

export interface AlertItem {
  id: string;
  category: string;
  title: string;
  description: string;
  timestamp: string;
  severity: string;
  unread: boolean;
}

export interface ScoreDistributionBin {
  score_range: string;
  min_score: number;
  max_score: number;
  good_count: number;
  bad_count: number;
  total_count: number;
  bad_rate_pct: number;
  approval_share_pct: number;
}

export interface MigrationCell {
  champion_tier: string;
  challenger_tier: string;
  count: number;
  percentage: number;
  total_exposure_billion: number;
  migration_type: 'AGREED' | 'DOWNGRADE' | 'UPGRADE';
}

export interface SegmentRiskMetric {
  segment_category: 'AGE' | 'INCOME' | 'EDUCATION' | 'HOUSING';
  segment_name: string;
  count: number;
  percentage: number;
  avg_pd: number;
  avg_score: number;
  avg_credit_amount_million: number;
  avg_credit_amount?: number | null;
  avg_dsr: number;
  high_risk_share_pct: number;
}

export interface RiskAnalyticsBucket {
  bucket_label: string;
  count: number;
  percentage: number;
  predicted_pd_pct: number;
  actual_default_pct: number;
  secondary_metric_pct?: number | null;
}

export interface DecileCalibrationPoint {
  decile: number;
  count: number;
  champion_pd_pct: number;
  challenger_pd_pct: number;
  actual_default_pct: number;
  actual_defaults_count: number;
  cumulative_bad_capture_pct: number;
}

export interface PortfolioInsightsResponse {
  total_portfolio_exposure_billion: number;
  cumulative_expected_loss_pct: number | null;
  /** Assumed LGD behind EL = PD x EAD x LGD (not measured on this data). */
  assumed_lgd?: number | null;
  avg_dsr?: number | null;
  sample_case_score?: DualModelScore | null;
  champion_provenance: ReplayProvenance | null;
  challenger_provenance: ReplayProvenance | null;
  spline_trend: SplineTrendPoint[];
  dual_bar_data: DualBarPeriod[];
  risk_distribution: RiskTierBreakdown[];
  calendar_heatmap: HeatmapDay[];
  noticed_insights: NoticedInsight[];
  underwriting_capacity: UnderwritingCapacity | null;
  alerts: AlertItem[];
  score_distribution?: ScoreDistributionBin[];
  migration_matrix?: MigrationCell[];
  segment_risks?: SegmentRiskMetric[];
  liquidity_tiers?: RiskAnalyticsBucket[];
  bureau_velocity?: RiskAnalyticsBucket[];
  antifraud_signals?: RiskAnalyticsBucket[];
  decile_calibration?: DecileCalibrationPoint[];
  monthly_loss_trend?: MonthlyLossPoint[];
}


/** One-shot Lockbox TEST block of the research snapshot (DEC-FINAL-TEST-001); passed as props so no live view imports the snapshot. */
export interface LockboxMetrics {
  roc_auc: number | null;
  pr_auc: number | null;
  log_loss: number | null;
}

export interface LockboxConfirmatoryTest {
  model: string;
  reference: string;
  auc_a: number;
  auc_b: number;
  auc_diff: number;
  se: number;
  margin: number;
  p_one_sided: number;
  p_holm: number;
  reject_h0: boolean;
}

export interface LockboxTestSnapshot {
  decision: string;
  spec_id: string;
  label: string;
  rows: number;
  n_pos: number;
  default_rate: number;
  date_min: string;
  date_max: string;
  family_size: number;
  alpha: number;
  verdict: { Q1_superiority_e08_vs_v5: boolean; Q2_noninferiority_sr11_7_vs_v5: boolean; Q2_delong_only: boolean; Q2_business_gate: boolean };
  confirmatory: { Q1: LockboxConfirmatoryTest; Q2: LockboxConfirmatoryTest };
  q2_gate: {
    delta_pr_auc: number;
    ci_95_low: number;
    ci_95_high: number;
    n_boot: number;
    margin: number;
    pass: boolean;
    monotonicity_violations: number;
    monotonicity_pairs: number;
  };
  streams: readonly {
    id: string;
    label: string;
    validation: LockboxMetrics;
    test: LockboxMetrics & { mean_weekly_gini: number; theil_sen_slope: number; n_weeks: number };
  }[];
  champion_a: {
    label: string;
    validation_roc_auc: number;
    validation_pr_auc: number;
    test_roc_auc: number;
    test_pr_auc: number;
    test_log_loss: number;
  };
  shift: {
    default_rate_validation: number;
    default_rate_test: number;
    composition_pct: { v5: number; e08: number };
    rate_pct: { v5: number; e08: number };
    v5_rate_ratio_top_decile: number;
    v5_rate_ratio_d1_d6: readonly number[];
  };
  monthly_shift: readonly MonthlyShiftPoint[];
  monthly_shift_note_vi: string;
}

/** Post-hoc monthly diagnostic 2019-11..2020-10 (2020-04 mixes VALIDATION 01-09/04 and the Lockbox TEST 10-30/04). */
export interface MonthlyShiftPoint {
  month: string;
  period_band: 'TRAIN_STOP' | 'VALIDATION' | 'BOUNDARY_VAL_TEST' | 'LOCKBOX_TEST' | string;
  rows: number;
  n_pos: number;
  default_rate_pct: number;
  v5_auc: number;
  e08_auc: number;
  sr_auc: number;
}

/** Offline 4-model economic cut-off benchmark (SIMULATION_ONLY, never served by the API); same point shape as the 2A simulator. */
export interface EconomicAttributionPoint {
  retention_pct: number;
  v5_to_e08_extra_avoided_loss_lgd1: number;
  v5_to_p2_extra_avoided_loss_lgd1: number;
  p2_to_e08_extra_avoided_loss_lgd1: number;
  v5_to_e08_extra_caught_defaults: number;
  v5_to_p2_extra_caught_defaults: number;
  p2_to_e08_extra_caught_defaults: number;
  p2_share_of_avoided_loss_pct: number | null;
  p2_share_of_bad_capture_pct: number | null;
}

export interface EconomicBenchmarkSnapshot {
  status: string;
  serving_api_bound: boolean;
  months: readonly string[];
  total_cases: number;
  total_defaults: number;
  total_actual_loss_lgd1: number;
  default_lgd: number;
  retention_grid_pct: readonly number[];
  models: readonly { id: string; label: string; points: readonly CutoffGridPoint[] }[];
  attribution: {
    points: readonly EconomicAttributionPoint[];
    range_50_95: Record<'p2_share_of_avoided_loss_pct' | 'p2_share_of_bad_capture_pct',
      { min_pct: number; min_at_retention_pct: number; max_pct: number; max_at_retention_pct: number }>;
    note_vi: string;
  };
  ranking_note_vi: string;
  selection_bias_note_vi: string;
  readonly_policy_note_vi: string;
}

// Per-case PIT credit history (GET /api/v1/cases/{id}/credit-history, SPEC-WEB-UI-WAVE1-PA-A-V2 slice 1A)
export type CreditHistorySource = 'INTERNAL_APPL' | 'BUREAU_ACTIVE' | 'BUREAU_CLOSED';
export type TriState = 'YES' | 'NO' | 'UNKNOWN';

export interface CreditHistoryRecord {
  source: CreditHistorySource;
  num_group1: number;
  priority_rank: number;
  priority_bucket: number;
  status: string;
  days_before_t0: number | null;
  d2_min_months_ago: number | null;
  d2_months: number | null;
  credit_amount: number | null;
  annuity: number | null;
  outstanding_debt: number | null;
  current_overdue_amount: number | null;
  current_dpd: number | null;
  historical_max_dpd: number | null;
  historical_max_overdue: number | null;
  historical_max_dpd_6m: number | null;
  is_currently_overdue: boolean | null;
  d1_merged_rows: number | null;
  has_d2_obs: boolean;
  start_date: string | null;
  end_date: string | null;
  repayment_date: string | null;
}

export interface CaseCreditHistory {
  case_id: number;
  available: boolean;
  date_decision: string | null;
  total_records: number;
  returned_records: number;
  truncated: boolean;
  internal_count: number;
  bureau_active_slots: number;
  bureau_closed_slots: number;
  d1_merged_slot_count: number;
  unknown_start_count: number;
  active_overdue_status: TriState;
  has_historical_overdue: TriState;
  recent_internal_rejections_90d: number;
  recent_internal_rejection_burst: boolean;
  recent_internal_velocity_90d: number;
  recent_bureau_velocity_90d: number;
  high_recent_internal_velocity: boolean;
  high_recent_bureau_velocity: boolean;
  snapshot_timing_note_vi: string;
  rule_signal_disclaimer_vi: string;
  records: CreditHistoryRecord[];
}
