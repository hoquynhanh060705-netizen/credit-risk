import React, { useState, useEffect, useRef } from 'react';
import {
  X,
  User,
  Sliders,
  Layers,
  History,
  CheckCircle2,
  FileCheck,
  FileText,
  ShieldAlert,
  ChevronLeft,
  ChevronRight,
  ClipboardCheck,
  Network,
  FolderArchive,
} from 'lucide-react';
import type {
  AppRole, CreditCondition, DecisionPackageInput, DualCaseDetailResponse, PolicyEvaluation, ProposedTermsDraft, StaffWorkload,
  VerificationDraftItem,
} from '../types';
import { getDualCaseDetail, submitApprovalV1, submitDecisionV1 } from '../api';
import { makerLockReason, ROLE_LABEL } from '../utils/staffRole';
import { StaffQuotaBadge } from './StaffQuotaBadge';
import { useModalFocusTrap } from '../utils/useModalFocusTrap';
import { useAsyncActionLock } from '../utils/useAsyncActionLock';
import { DualModelCards, ServingScoreCard } from './DualModelCards';
import { ACTION_LABEL, REASON_LABEL, codeLabel, enumLabel, pdToScore } from '../utils/codeLabels';
import { DSRGauge } from './DSRGauge';
import { TreeSHAPWaterfall } from './TreeSHAPWaterfall';
import { CreditReasonCodesPanel } from './CreditReasonCodesPanel';
import { WhatIfSimulator } from './WhatIfSimulator';
import { CreditHistoryPanel } from './CreditHistoryPanel';
import { AuditTimeline } from './AuditTimeline';
import { AppraisalDossierModal } from './AppraisalDossierModal';
import { EvidencePanel, emptyEvidence, evidenceProblem } from './EvidencePanel';
import { ProposedTermsPanel } from './ProposedTermsPanel';
import { CheckerDiffPanel, DecisionPackageHistory } from './CheckerDiffPanel';

const DEFAULT_TERMS: ProposedTermsDraft = { amount: null, term_months: 24, annual_rate_assumed: 0.18, existing_monthly_debt: null, existing_debt_source: null };

interface CaseDetailModalProps {
  caseId: number | null;
  onClose: () => void;
  onDecisionSubmitted: () => void;
  onNextCase?: () => void;
  onPrevCase?: () => void;
  hasNextCase?: boolean;
  hasPrevCase?: boolean;
  role?: AppRole;
  staffId?: string;
  workload?: StaffWorkload | null;
}

const SENIOR_REASON_LABEL: Record<string, string> = {
  LOW_SIDE_OVERRIDE: 'Ngoại lệ hạ mức rủi ro: đề xuất cho vay hồ sơ mô hình khuyến nghị từ chối',
};

/** Wave 3 Slice 3B: server policy guardrails (hard blocks in red, the senior-checker requirement in amber). */
const PolicyGuardrailBanner: React.FC<{ policy: PolicyEvaluation }> = ({ policy }) => {
  const hard = policy.triggers.filter((t) => t.severity === 'HARD_BLOCK');
  const title = (code: string) => policy.triggers.find((t) => t.code === code)?.title_vi ?? SENIOR_REASON_LABEL[code] ?? code;
  return (
    <div className="mb-4 space-y-2" data-policy-enforced={policy.enforced ? 'true' : 'false'}>
      {hard.length > 0 && (
        <div role="alert" className="p-3 rounded-xl bg-rose-950/40 border border-rose-500/40 text-rose-200 text-xs space-y-1">
          <p className="font-bold flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-rose-300 shrink-0" />
            Policy Guardrail — {policy.enforced ? 'chặn duyệt thẳng' : 'chế độ tư vấn (máy chủ chưa bật chặn)'}
          </p>
          <ul className="list-disc pl-5 space-y-0.5">
            {hard.map((t) => (
              <li key={t.code}><strong>{t.title_vi}</strong>: {t.detail_vi} <span className="font-mono text-rose-300/80">({t.code})</span></li>
            ))}
          </ul>
          <p className="text-[11px] text-rose-200/80">Thẩm định viên chọn Chuyển cấp, Ghi nhận ngoại lệ có lý do, hoặc Từ chối.</p>
        </div>
      )}
      {(policy.requires_senior_checker || policy.latest_proposal_requires_senior) && (
        <div role="status" className="p-3 rounded-xl bg-amber-950/30 border border-amber-500/40 text-amber-200 text-xs space-y-1">
          <p className="font-bold flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0" />
            Thẩm quyền phê duyệt cấp cao ({policy.senior_checker_ids.join(', ')})
          </p>
          {policy.latest_proposal_requires_senior ? (
            <p>Đề xuất hiện tại cần Kiểm soát viên cấp cao ký duyệt: {policy.latest_proposal_senior_reasons.map(title).join('; ')}. Kiểm soát viên cấp 1 vẫn được Từ chối / trả hồ sơ.</p>
          ) : (
            <p>Mọi đề xuất cho vay (duyệt, ngoại lệ, chuyển cấp) trên hồ sơ này cần Kiểm soát viên cấp cao ký duyệt.</p>
          )}
        </div>
      )}
    </div>
  );
};

export const CaseDetailModal: React.FC<CaseDetailModalProps> = ({
  caseId,
  onClose,
  onDecisionSubmitted,
  onNextCase,
  onPrevCase,
  hasNextCase = false,
  hasPrevCase = false,
  role = 'risk_manager',
  staffId = '',
  workload = null,
}) => {
  const [data, setData] = useState<DualCaseDetailResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'overview' | 'history' | 'shap' | 'simulator' | 'audit' | 'package'>('overview');

  // Decision Form State
  const [action, setAction] = useState<string>('');
  const [reasonCode, setReasonCode] = useState<string>('');
  // Identity comes from the login session (read-only here); the API overrides it with the session user and re-checks 4-eyes + quota.
  const analystId = role === 'maker' ? staffId : '';
  const [notes, setNotes] = useState<string>('');
  // OVERRIDE: the maker enters an override PD in % (API field override_score is a PD in [0, 1]).
  const [overridePdPct, setOverridePdPct] = useState<string>('');
  const [submitSuccess, setSubmitSuccess] = useState<string | null>(null);

  // Checker (4-eyes) Form State
  const checkerId = role === 'checker' ? staffId : '';
  const readOnly = role === 'risk_manager'; // Line-2 audit: may read the checklist, never tick it
  const [checkerNotes, setCheckerNotes] = useState<string>('');

  // DI-02 decision package draft (CP1 evidence, CP2 proposed terms); stored only when the Maker submits.
  const [evidence, setEvidence] = useState<VerificationDraftItem[]>(emptyEvidence);
  const [terms, setTerms] = useState<ProposedTermsDraft>(DEFAULT_TERMS);
  const [conditions, setConditions] = useState<CreditCondition[]>([]);
  const [deviationReason, setDeviationReason] = useState<string>('');

  // Dossier Modal Preview State
  const [showDossierModal, setShowDossierModal] = useState<boolean>(false);
  const detailRequestRef = useRef(0);
  const currentCaseIdRef = useRef(caseId);
  currentCaseIdRef.current = caseId;

  const fetchDetail = (requestedCaseId: number) => {
    const requestId = ++detailRequestRef.current;
    setLoading(true);
    setError(null);
    setData(null);
    getDualCaseDetail(requestedCaseId)
      .then((res) => {
        if (detailRequestRef.current === requestId && currentCaseIdRef.current === requestedCaseId) setData(res);
      })
      .catch((err) => {
        if (detailRequestRef.current === requestId && currentCaseIdRef.current === requestedCaseId) setError(err.message);
      })
      .finally(() => {
        if (detailRequestRef.current === requestId && currentCaseIdRef.current === requestedCaseId) setLoading(false);
      });
  };

  useEffect(() => {
    detailRequestRef.current += 1;
    setData(null);
    setSubmitSuccess(null);
    setError(null);
    setAction('');
    setReasonCode('');
    setCheckerNotes('');
    setNotes('');
    setOverridePdPct('');
    setEvidence(emptyEvidence());
    setTerms(DEFAULT_TERMS);
    setConditions([]);
    setDeviationReason('');
    setShowDossierModal(false);
    setActiveTab('overview');
    if (caseId) fetchDetail(caseId);
    else setLoading(false);
    return () => { detailRequestRef.current += 1; };
  }, [caseId]);

  const visibleData = data?.applicant.case_id === caseId ? data : null;
  const applicant = visibleData?.applicant;
  const dualScore = visibleData?.dual_score;

  // The proposal starts from the requested amount of this case until the Maker edits it; it may only be lowered (server rule D3).
  const requestedAmount = applicant?.credit_amount ?? null;
  const proposedTerms: ProposedTermsDraft = terms.amount === null ? { ...terms, amount: requestedAmount } : terms;

  // Wave 3 Slice 3B: policy guardrails come from the server; they lock the form only when the server enforces them.
  const policy = visibleData?.policy_guardrails ?? null;
  const approveBlocked = Boolean(policy?.enforced && policy.blocks_straight_approve);
  const isSeniorChecker = Boolean(policy?.senior_checker_ids.some((id) => id.toLowerCase() === checkerId.trim().toLowerCase()));
  const confirmNeedsSenior = Boolean(policy?.enforced && policy.latest_proposal_requires_senior && !isSeniorChecker);

  // Maker-Checker state comes from the server; an unsigned proposal locks the Maker form.
  const latestDecision = visibleData?.latest_decision ?? null;
  const isPendingApproval = visibleData?.decision_status === 'PENDING_APPROVAL' && latestDecision !== null;
  const isRejectedByChecker = visibleData?.decision_status === 'REJECTED_BY_CHECKER' && latestDecision !== null;
  const checkerIsMaker =
    isPendingApproval &&
    checkerId.trim() !== '' &&
    checkerId.trim().toLowerCase() === latestDecision.analyst_id.trim().toLowerCase();
  // PENDING_APPROVAL, a CONFIRMed final action (APPROVE/REJECT/OVERRIDE; ESCALATE stays open) or a spent daily quota lock the Maker form.
  const makerQuotaExceeded = Boolean(workload && workload.role === 'maker' && workload.quota_exceeded);
  const checkerQuotaExceeded = Boolean(workload && workload.role === 'checker' && workload.quota_exceeded);
  const lockReason = makerLockReason(visibleData?.decision_status, latestDecision, makerQuotaExceeded);
  // DI-02: a package whose stored text no longer matches its SHA must never be signed (server answers 409 PACKAGE_INTEGRITY).
  const packageTampered = latestDecision?.package_status === 'INTEGRITY_MISMATCH';

  // Modal Focus Trap (WCAG 2.1 AA Keyboard Navigation & Escape)
  const modalRef = useModalFocusTrap(Boolean(caseId) && !showDossierModal, onClose);

  // Async Submit Action Lock (Chống bấm đúp & Race Condition)
  const { execute: handleSubmitDecision, isSubmitting: submitting } = useAsyncActionLock(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (!caseId || lockReason || role !== 'maker') return;
      if (action === 'APPROVE' && approveBlocked) {
        alert('Hồ sơ dính Policy Guardrail: không được duyệt thẳng. Hãy chọn Chuyển cấp, Ghi nhận ngoại lệ hoặc Từ chối.');
        return;
      }
      if (!action || !reasonCode || !analystId.trim() || notes.trim().length < 5) {
        alert('Vui lòng chọn hành động, mã lý do và nhập ghi chú ít nhất 5 ký tự.');
        return;
      }

      // DI-02 CP1: every item needs an explicit result; the server re-checks every rule (no client-side "select all").
      const problem = evidenceProblem(evidence, action);
      if (problem) {
        alert(problem);
        return;
      }
      if (proposedTerms.amount === null || !(proposedTerms.amount > 0)) {
        alert('Nhập số tiền của phương án đề xuất.');
        return;
      }
      if (requestedAmount !== null && proposedTerms.amount > requestedAmount) {
        alert('Số tiền đề xuất không được vượt số tiền đề nghị gốc.');
        return;
      }
      if (conditions.some((c) => c.text.trim().length < 3)) {
        alert('Mỗi điều kiện cấp tín dụng cần nội dung ít nhất 3 ký tự.');
        return;
      }

      const overridePd = action === 'OVERRIDE' && overridePdPct.trim() !== '' ? parseFloat(overridePdPct) / 100 : null;
      if (overridePd !== null && !(Number.isFinite(overridePd) && overridePd > 0 && overridePd <= 1)) {
        alert('PD can thiệp phải nằm trong khoảng 0,01% – 100%.');
        return;
      }

      const pkg: DecisionPackageInput = {
        verification: evidence.map((i) => ({
          item_code: i.item_code,
          status: i.status as Exclude<typeof i.status, ''>,
          evidence_ref: i.evidence_ref.trim() || null,
          source: i.source || null,
          note: i.note.trim() || null,
        })),
        proposed_terms: { ...proposedTerms, amount: proposedTerms.amount },
        conditions: conditions.map((c) => ({ ...c, text: c.text.trim() })),
        deviation_reason: deviationReason.trim() || null,
        include_whatif_annex: true,
      };

      try {
        const res = await submitDecisionV1(caseId, {
          action,
          reason_code: reasonCode,
          analyst_id: analystId.trim(),
          notes: notes.trim(),
          override_score: overridePd,
          package: pkg,
        });
        onDecisionSubmitted();
        if (currentCaseIdRef.current !== caseId) return;
        setSubmitSuccess(`Đề xuất '${res.record.action}' đã được ghi nhận, chờ Cấp trên phê duyệt.`);
        fetchDetail(caseId);
      } catch (err: any) {
        alert(err.message || 'Lỗi khi gửi quyết định.');
      }
    }
  );

  // Separate lock for the Checker so a pending Maker submit never blocks (or is blocked by) a verdict.
  const { execute: handleSubmitApproval, isSubmitting: approving } = useAsyncActionLock(
    async (verdict: 'CONFIRM' | 'REJECT') => {
      if (!caseId || !latestDecision || !isPendingApproval || role !== 'checker') return;
      if (checkerQuotaExceeded) {
        alert('Bạn đã dùng hết hạn mức ký duyệt trong ngày.');
        return;
      }
      if (checkerIsMaker) {
        alert('Checker không được trùng với Thẩm định viên đã gửi đề xuất (nguyên tắc 4 mắt).');
        return;
      }
      if (verdict === 'CONFIRM' && packageTampered) {
        alert('Hồ sơ quyết định không khớp mã SHA đã lưu: không được ký duyệt. Hãy từ chối để Thẩm định viên lập lại.');
        return;
      }
      if (verdict === 'CONFIRM' && confirmNeedsSenior) {
        alert('Đề xuất này cần Kiểm soát viên cấp cao ký duyệt; bạn chỉ có thể Từ chối / trả hồ sơ.');
        return;
      }
      if (verdict === 'REJECT' && checkerNotes.trim().length < 5) {
        alert('Từ chối cần ghi chú lý do ít nhất 5 ký tự.');
        return;
      }
      try {
        const res = await submitApprovalV1(
          latestDecision.decision_id,
          {
            checker_id: checkerId.trim(),
            verdict,
            notes: checkerNotes.trim() || null,
            package_sha256: latestDecision.package?.package_sha256 ?? null, // binds the verdict to this version (B4)
          }
        );
        onDecisionSubmitted();
        if (currentCaseIdRef.current !== caseId) return;
        setCheckerNotes('');
        setSubmitSuccess(`Checker đã ${verdict === 'CONFIRM' ? 'ký duyệt' : 'từ chối'} đề xuất #${res.record.decision_id}.`);
        fetchDetail(caseId);
      } catch (err: any) {
        alert(err.message || 'Lỗi khi gửi phán quyết của Checker.');
      }
    }
  );

  if (!caseId) return null;

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-black/80 backdrop-blur-md flex items-center justify-center p-3 sm:p-6 animate-in fade-in duration-200">
      <div
        ref={modalRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-label={`Chi tiết thẩm định hồ sơ #${caseId}`}
        className="verdelo-glass-panel rounded-2xl w-full max-w-6xl max-h-[92vh] flex flex-col overflow-hidden shadow-2xl border border-[#dcffec20] focus:outline-none"
      >
        {/* Modal Header */}
        <div className="px-6 py-4 border-b border-[#dcffec15] flex items-center justify-between bg-[#080d0b]">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
              <User className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold text-[#eef4ee]">Hồ Sơ Thẩm Định #{caseId}</h2>
                <span className="text-xs px-2 py-0.5 rounded font-mono bg-[#131b17] text-[#8a9d91] border border-[#dcffec10]">
                  {applicant?.date_decision}
                </span>
                {readOnly && dualScore?.recommendation_divergence && (
                  <span className="text-[10px] px-2 py-0.5 rounded-full font-bold bg-amber-500/20 text-amber-300 border border-amber-500/30">
                    BẤT ĐỒNG KHUYẾN NGHỊ
                  </span>
                )}
              </div>
              <p className="text-xs text-[#8a9d91]">
                Khách hàng: <span className="text-[#d7e2da]">{applicant?.applicant_age ? `${Math.round(applicant.applicant_age)} tuổi` : 'N/A'}</span> ·{' '}
                Giới tính: <span className="text-[#d7e2da]">{codeLabel(applicant?.gender)}</span> ·{' '}
                Học vấn: <span className="text-[#d7e2da]">{codeLabel(applicant?.education_level)}</span>
              </p>
            </div>
          </div>

          {/* Action buttons & Next/Prev Navigation */}
          <div className="flex items-center gap-2">
            {/* Dossier Preview Button */}
            <button
              onClick={() => setShowDossierModal(true)}
              className="px-3 py-1.5 rounded-xl bg-[#131b17] hover:border-emerald-400/70 text-emerald-400 border border-emerald-500/30 text-xs font-semibold flex items-center gap-1.5 transition-all cursor-pointer shadow focus-ring"
              title="Xem và in tờ trình thẩm định tín dụng khổ A4"
            >
              <FileText className="w-4 h-4 text-emerald-400" />
              <span className="hidden sm:inline">Tờ trình thẩm định A4</span>
            </button>

            {/* Next / Previous Case Buttons */}
            <div className="flex items-center bg-[#131b17] rounded-xl border border-[#dcffec15] p-0.5">
              <button
                onClick={onPrevCase}
                disabled={!hasPrevCase}
                className="p-1.5 rounded-lg text-[#8a9d91] hover:text-[#eef4ee] hover:bg-[#e1ffee0d] disabled:opacity-30 disabled:cursor-not-allowed transition-colors focus-ring"
                title="Hồ sơ trước"
                aria-label="Xem hồ sơ trước"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={onNextCase}
                disabled={!hasNextCase}
                className="p-1.5 rounded-lg text-[#8a9d91] hover:text-[#eef4ee] hover:bg-[#e1ffee0d] disabled:opacity-30 disabled:cursor-not-allowed transition-colors focus-ring"
                title="Hồ sơ tiếp theo"
                aria-label="Xem hồ sơ tiếp theo"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>

            <button
              onClick={onClose}
              className="p-2 rounded-xl text-[#8a9d91] hover:text-[#eef4ee] hover:bg-[#e1ffee0d] transition-colors cursor-pointer focus-ring"
              aria-label="Đóng cửa sổ thẩm định"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Modal Nav Tabs: scrolls horizontally instead of wrapping on narrow screens */}
        <div role="tablist" aria-label="Các phần của hồ sơ" className="px-6 border-b border-[#dcffec12] bg-[#0c1210]/60 flex items-center gap-2 text-xs overflow-x-auto shrink-0">
          {([
            ['overview', readOnly ? 'So sánh hai mô hình & Mã lý do' : 'Tổng quan & Mã lý do', null],
            ['history', 'Lịch sử hợp đồng (PIT)', Network],
            ['shap', 'Chi tiết SHAP (Kỹ thuật)', Layers],
            ['simulator', 'Giả Lập What-If', Sliders],
            ['audit', `Nhật Ký Kiểm Toán (${visibleData?.decision_history.length || 0})`, History],
            ['package', `Hồ sơ quyết định (${visibleData?.decision_history.filter((d) => d.package).length || 0})`, FolderArchive],
          ] as const).map(([tab, label, Icon]) => (
            <button
              key={tab}
              type="button"
              role="tab"
              aria-selected={activeTab === tab}
              onClick={() => setActiveTab(tab)}
              className={`py-3 px-3.5 border-b-2 font-semibold transition-all flex items-center gap-1.5 whitespace-nowrap shrink-0 ${
                activeTab === tab
                  ? 'border-emerald-400 text-emerald-300'
                  : 'border-transparent text-[#8a9d91] hover:text-[#eef4ee]'
              }`}
            >
              {Icon && <Icon className="w-3.5 h-3.5" />} {label}
            </button>
          ))}
        </div>

        {/* Modal Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {loading || (data !== null && visibleData === null) ? (
            <div className="py-16 text-center text-xs text-[#8a9d91]">
              <div className="w-8 h-8 border-2 border-emerald-500/20 border-t-emerald-400 rounded-full animate-spin mx-auto mb-3"></div>
              Đang tải các đặc điểm của hồ sơ lịch sử...
            </div>
          ) : error ? (
            <div className="p-8 text-center text-xs text-rose-300 bg-rose-950/20">{error}</div>
          ) : visibleData ? (
            <>
              {/* Tab 1: Overview */}
              {activeTab === 'overview' && (
                <div className="space-y-6">
                  {/* Champion A vs V5 comparison is a model-risk view; makers / checkers see one serving-model card */}
                  {readOnly ? <DualModelCards score={visibleData.dual_score} /> : <ServingScoreCard score={visibleData.dual_score} />}

                  {/* DSR Gauge */}
                  <DSRGauge
                    dsr={applicant?.dsr || null}
                    annuity={applicant?.annuity || null}
                    primaryIncome={applicant?.primary_income || null}
                  />

                  {/* Layer 1 reason codes; the full SHAP waterfall lives only on the technical tab */}
                  <CreditReasonCodesPanel shapData={visibleData.shap_explanation} onOpenShap={() => setActiveTab('shap')} />
                </div>
              )}

              {/* Tab: PIT credit history (all records before T0, priority order) */}
              {activeTab === 'history' && <CreditHistoryPanel key={caseId} caseId={caseId} />}

              {/* Tab 2: Full SHAP Studio */}
              {activeTab === 'shap' && <TreeSHAPWaterfall shapData={visibleData.shap_explanation} />}

              {/* Tab 3: What-If Simulator */}
              {activeTab === 'simulator' && (
                <WhatIfSimulator
                  key={caseId}
                  caseId={caseId}
                  initialAmount={applicant?.credit_amount ?? null}
                  initialAnnuity={applicant?.annuity ?? null}
                  initialIncome={applicant?.primary_income ?? null}
                  onUseAsProposal={
                    role === 'maker' && !lockReason
                      ? (t) => setTerms((prev) => ({
                          ...prev,
                          amount: t.amount,
                          term_months: t.term_months,
                          annual_rate_assumed: t.annual_rate_assumed,
                          existing_monthly_debt: t.existing_monthly_debt,
                          existing_debt_source: t.existing_monthly_debt === null ? null : prev.existing_debt_source ?? 'MAKER_DECLARED',
                        }))
                      : undefined
                  }
                />
              )}

              {/* Tab 4: Audit Timeline */}
              {activeTab === 'audit' && <AuditTimeline history={visibleData.decision_history} />}

              {/* Tab 5 (DI-02 CP4): every stored decision package of this case, newest first */}
              {activeTab === 'package' && <DecisionPackageHistory history={visibleData.decision_history} />}

              {/* DI-02 CP1/CP2: evidence and proposed terms are part of the immutable decision package; only the Maker edits them */}
              {role === 'maker' ? (
                <>
                  <EvidencePanel items={evidence} onChange={setEvidence} disabled={Boolean(lockReason)} />
                  <ProposedTermsPanel
                    original={{ amount: applicant?.credit_amount ?? null, annuity: applicant?.annuity ?? null, income: applicant?.primary_income ?? null }}
                    terms={proposedTerms}
                    onTermsChange={setTerms}
                    conditions={conditions}
                    onConditionsChange={setConditions}
                    deviationReason={deviationReason}
                    onDeviationReasonChange={setDeviationReason}
                    disabled={Boolean(lockReason)}
                  />
                </>
              ) : (
                <div role="note" className="verdelo-card p-4 border border-[#dcffec15] text-xs text-[#d7e2da] flex items-start gap-2">
                  <ClipboardCheck className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  <span>
                    Căn cứ xác minh và phương án cấp tín dụng của mỗi đề xuất được lưu bất biến trong <strong>hồ sơ quyết định</strong>{' '}
                    (tab Hồ sơ quyết định). Đề xuất lập trước DI-02 không có hồ sơ quyết định lưu kèm.
                  </span>
                </div>
              )}

              {/* Underwriting Action Form */}
              <div className="verdelo-card p-5 border border-emerald-500/20">
                <div className="flex items-center justify-between pb-3 border-b border-[#dcffec10] mb-3">
                  <div className="flex items-center gap-2">
                    <FileCheck className="w-5 h-5 text-emerald-400" />
                    <h3 className="font-semibold text-sm text-[#eef4ee]">Quyết Định Phê Duyệt Của Thẩm Định Viên</h3>
                  </div>

                  {policy && policy.triggers.length > 0 && (
                    <span className="px-2.5 py-1 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-300 text-[11px] font-semibold flex items-center gap-1.5">
                      <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
                      {policy.blocks_straight_approve ? 'Chặn duyệt thẳng' : 'Cần Kiểm soát viên cấp cao'}
                      {policy.enforced ? '' : ' · chế độ tư vấn'}
                    </span>
                  )}
                </div>

                {submitSuccess && (
                  <div className="mb-4 p-3 rounded-xl bg-emerald-950/60 border border-emerald-500/40 text-emerald-300 text-xs flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    {submitSuccess}
                  </div>
                )}

                {isPendingApproval && latestDecision && (
                  <div className="mb-4 p-3 rounded-xl bg-amber-950/30 border border-amber-500/40 text-amber-300 text-xs flex items-center gap-2">
                    <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0" />
                    Đề xuất #{latestDecision.decision_id} đang chờ Cấp trên duyệt
                  </div>
                )}

                {isRejectedByChecker && latestDecision?.approval && (
                  <div role="alert" className="mb-4 p-3 rounded-xl bg-rose-950/40 border border-rose-500/40 text-rose-300 text-xs">
                    <strong>Đề xuất #{latestDecision.decision_id} bị Checker {latestDecision.approval.checker_id} từ chối.</strong>{' '}
                    Lý do: {latestDecision.approval.notes || '(không có ghi chú)'}. Vui lòng lập đề xuất mới.
                  </div>
                )}

                <div className="mb-3 flex flex-wrap items-center gap-2 text-[11px] text-[#8a9d91]">
                  <span>Đăng nhập với vai trò <strong className="text-[#eef4ee]">{ROLE_LABEL[role]}</strong>:</span>
                  <span className="font-mono text-[#eef4ee]">{staffId || '—'}</span>
                  {role !== 'risk_manager' && <StaffQuotaBadge workload={workload} />}
                </div>

                {policy && (policy.triggers.length > 0 || policy.latest_proposal_requires_senior) && <PolicyGuardrailBanner policy={policy} />}

                {role === 'risk_manager' && (
                  <div role="status" className="mb-4 p-3 rounded-xl bg-sky-950/30 border border-sky-500/40 text-sky-200 text-xs flex items-center gap-2">
                    <ShieldAlert className="w-4 h-4 text-sky-300 shrink-0" />
                    Chế độ kiểm toán chỉ đọc (Tuyến 2 — SR 11-7): xem toàn bộ hồ sơ và lịch sử quyết định, không lập đề xuất và không ký duyệt.
                  </div>
                )}

                {role === 'maker' && lockReason && (
                  <div role="status" className="mb-4 p-3 rounded-xl bg-[#0c1210] border border-[#dcffec20] text-[#d7e2da] text-xs flex items-center gap-2">
                    <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0" />
                    Biểu mẫu Maker đang khóa: {lockReason}
                  </div>
                )}

                {role === 'checker' && !isPendingApproval && (
                  <div role="status" className="mb-4 p-3 rounded-xl bg-[#0c1210] border border-[#dcffec20] text-[#d7e2da] text-xs">
                    Hồ sơ này không có đề xuất nào đang chờ ký duyệt. Chỉ Thẩm định viên (Maker) được lập đề xuất.
                  </div>
                )}

                {role === 'maker' && (
                <form onSubmit={handleSubmitDecision} className="space-y-4">
                  <fieldset disabled={Boolean(lockReason)} className="space-y-4 min-w-0 border-0 p-0 m-0 disabled:opacity-50">
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="text-[11px] font-semibold text-[#8a9d91] block mb-1">Hành Động</label>
                      <select
                        value={action}
                        onChange={(e) => setAction(e.target.value)}
                        required
                        className="w-full bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-3 py-2 rounded-xl text-xs focus:outline-none focus:border-emerald-500/50"
                      >
                        <option value="" disabled>Chọn hành động của chuyên viên</option>
                        <option value="APPROVE" disabled={approveBlocked}>Chọn duyệt{approveBlocked ? ' (bị chặn bởi Policy Guardrail)' : ''}</option>
                        <option value="REJECT">Chọn từ chối</option>
                        <option value="OVERRIDE">Ghi nhận ngoại lệ</option>
                        <option value="ESCALATE">Chuyển cấp xem xét</option>
                      </select>
                    </div>

                    <div>
                      <label className="text-[11px] font-semibold text-[#8a9d91] block mb-1">Mã Lý Do Nghiệp Vụ</label>
                      <select
                        value={reasonCode}
                        onChange={(e) => setReasonCode(e.target.value)}
                        required
                        className="w-full bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-3 py-2 rounded-xl text-xs focus:outline-none focus:border-emerald-500/50"
                      >
                        <option value="" disabled>Chọn lý do sau khi kiểm tra hồ sơ</option>
                        <option value="LOW_DSR_STABLE_INCOME">Tỷ lệ trả nợ thấp, thu nhập ổn định</option>
                        <option value="EXCESSIVE_OVERDUE_CIC">Nợ quá hạn nhiều trong lịch sử tín dụng</option>
                        <option value="DSR_EXCEEDS_CEILING">Vượt ngưỡng tham khảo tỷ lệ trả nợ 60%</option>
                        <option value="DIVERGENCE_SENIOR_REVIEW">Hai mô hình khuyến nghị khác nhau, cần xem xét thêm</option>
                        <option value="SENIOR_POLICY_EXCEPTION">Ngoại lệ cần chuyên viên có thẩm quyền xem xét</option>
                      </select>
                    </div>

                    <div>
                      <span className="text-[11px] font-semibold text-[#8a9d91] block mb-1">Người lập đề xuất</span>
                      <span className="block px-3 py-2 text-xs font-mono text-[#eef4ee]" title="Lấy từ phiên đăng nhập; máy chủ ghi đè theo phiên">
                        {analystId || '—'}
                      </span>
                    </div>
                  </div>

                  {action === 'OVERRIDE' && (
                    <div>
                      <label htmlFor="override-pd" className="text-[11px] font-semibold text-amber-400 block mb-1">
                        PD can thiệp (%) — xác suất vỡ nợ do chuyên viên đề xuất thay cho mô hình
                      </label>
                      <input
                        id="override-pd"
                        type="number"
                        min="0.01"
                        max="100"
                        step="0.01"
                        value={overridePdPct}
                        onChange={(e) => setOverridePdPct(e.target.value)}
                        placeholder="Ví dụ: 3.50 (= 3,50%)"
                        className="w-full bg-[#0c1210] border border-amber-500/40 text-[#eef4ee] px-3 py-2 rounded-xl text-xs focus:outline-none focus:border-amber-400 font-mono"
                      />
                      <p className="mt-1 text-[11px] text-[#8a9d91]" aria-live="polite">
                        {(() => {
                          const v = parseFloat(overridePdPct);
                          return Number.isFinite(v) && v > 0 && v <= 100
                            ? <>Điểm nội bộ tương đương: <strong className="font-mono text-amber-300">{pdToScore(v / 100)}</strong> / 850</>
                            : 'Nhập PD từ 0,01 đến 100 để xem điểm nội bộ tương đương (300–850).';
                        })()}
                      </p>
                    </div>
                  )}

                  <div>
                    <label className="text-[11px] font-semibold text-[#8a9d91] block mb-1">Ghi Chú & Căn Cứ Thẩm Định</label>
                    <textarea
                      rows={2}
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      placeholder="Nhập chi tiết căn cứ phê duyệt hoặc từ chối để lưu vết kiểm toán..."
                      className="w-full bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] p-3 rounded-xl text-xs focus:outline-none focus:border-emerald-500/50"
                    />
                  </div>

                  {/* the A4 dossier button lives once, in the modal header */}
                  <div className="flex flex-col sm:flex-row sm:items-center justify-end gap-3 pt-2">
                    <button
                      type="submit"
                      disabled={submitting}
                      aria-busy={submitting}
                      className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-700 hover:from-emerald-500 hover:to-teal-600 text-white font-bold text-xs flex items-center justify-center gap-2 shadow-lg shadow-emerald-950/50 transition-all disabled:opacity-50 disabled:pointer-events-none cursor-pointer focus-ring"
                    >
                      {submitting ? (
                        <>
                          <div className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                          <span>Đang Lưu...</span>
                        </>
                      ) : (
                        <span>Xác Nhận & Ghi Vết Kiểm Toán</span>
                      )}
                    </button>
                  </div>
                  </fieldset>
                </form>
                )}

                {/* Checker (4-eyes) panel: only for an unsigned proposal, only in the Checker role */}
                {role === 'checker' && isPendingApproval && latestDecision && (
                  <div className="mt-5 pt-4 border-t border-[#dcffec10] space-y-3">
                    <div className="flex items-center gap-2">
                      <ClipboardCheck className="w-5 h-5 text-amber-400" />
                      <h3 className="font-semibold text-sm text-[#eef4ee]">Phê Duyệt Của Cấp Trên (Checker)</h3>
                    </div>
                    <p className="text-[11px] text-[#8a9d91]">
                      Người ký duyệt: <span className="font-mono text-[#eef4ee]">{checkerId || '—'}</span> · đã xác thực bằng phiên đăng nhập, không cần nhập lại token.
                    </p>
                    <section aria-label="Đề xuất của Thẩm định viên (Maker)" className="p-3 rounded-xl bg-[#0c1210] border border-amber-500/30 text-xs space-y-1.5">
                      <h4 className="font-semibold text-amber-300">Đề xuất của Thẩm định viên (Maker) #{latestDecision.decision_id}</h4>
                      <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1 text-[#d7e2da]">
                        <div><dt className="inline text-[#8a9d91]">Người lập: </dt><dd className="inline font-mono">{latestDecision.analyst_id}</dd></div>
                        <div><dt className="inline text-[#8a9d91]">Thời gian gửi: </dt><dd className="inline font-mono">{new Date(latestDecision.created_at).toLocaleString('vi-VN')}</dd></div>
                        <div>
                          <dt className="inline text-[#8a9d91]">Hành động: </dt>
                          <dd className="inline font-semibold">
                            {enumLabel(ACTION_LABEL, latestDecision.action)}
                            {latestDecision.override_score != null && (
                              <> · PD can thiệp {(latestDecision.override_score * 100).toFixed(2)}% (điểm {pdToScore(latestDecision.override_score)})</>
                            )}
                          </dd>
                        </div>
                        <div><dt className="inline text-[#8a9d91]">Mã lý do: </dt><dd className="inline">{enumLabel(REASON_LABEL, latestDecision.reason_code)}</dd></div>
                      </dl>
                      <p className="text-[#d7e2da]"><span className="text-[#8a9d91]">Ghi chú: </span>{latestDecision.notes || '(không có ghi chú)'}</p>
                    </section>
                    <CheckerDiffPanel proposal={latestDecision} history={visibleData.decision_history} />
                    {checkerIsMaker && (
                      <div role="alert" className="p-2.5 rounded-lg bg-rose-950/40 border border-rose-500/40 text-rose-300 text-[11px]">
                        Checker trùng với Thẩm định viên đã gửi đề xuất ({latestDecision.analyst_id}); hệ thống sẽ từ chối (4 mắt).
                      </div>
                    )}
                    <div>
                      <label className="text-[11px] font-semibold text-[#8a9d91] block mb-1">
                        Ghi chú (bắt buộc ít nhất 5 ký tự nếu từ chối)
                      </label>
                      <textarea
                        rows={2}
                        value={checkerNotes}
                        onChange={(e) => setCheckerNotes(e.target.value)}
                        className="w-full bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] p-3 rounded-xl text-xs focus:outline-none focus:border-amber-500/50"
                      />
                    </div>
                    <div className="flex flex-col sm:flex-row gap-3 justify-end">
                      <button
                        type="button"
                        onClick={() => handleSubmitApproval('REJECT')}
                        disabled={approving || checkerQuotaExceeded}
                        aria-busy={approving}
                        className="px-5 py-2.5 rounded-xl bg-rose-700/80 hover:bg-rose-600 text-white font-bold text-xs disabled:opacity-50 disabled:pointer-events-none cursor-pointer focus-ring"
                      >
                        Từ chối (REJECT)
                      </button>
                      <button
                        type="button"
                        onClick={() => handleSubmitApproval('CONFIRM')}
                        disabled={approving || checkerQuotaExceeded || confirmNeedsSenior || packageTampered}
                        title={packageTampered ? 'Hồ sơ quyết định không khớp mã SHA' : confirmNeedsSenior ? 'Cần Kiểm soát viên cấp cao ký duyệt' : undefined}
                        aria-busy={approving}
                        className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-700 hover:from-emerald-500 hover:to-teal-600 text-white font-bold text-xs disabled:opacity-50 disabled:pointer-events-none cursor-pointer focus-ring"
                      >
                        {approving ? 'Đang Lưu...' : 'Ký duyệt (CONFIRM)'}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </>
          ) : null}
        </div>
      </div>

      {/* Credit Appraisal Dossier Modal (Print / PDF View) */}
      {showDossierModal && visibleData && (
        <AppraisalDossierModal
          data={visibleData}
          caseId={caseId}
          role={role}
          onClose={() => setShowDossierModal(false)}
          draftEvidence={role === 'maker' ? evidence : null}
          draftTerms={role === 'maker' ? proposedTerms : null}
          draftConditions={conditions}
          history={visibleData.decision_history}
          decisionProposal={{
            action,
            reasonCode,
            analystId,
            notes,
            overrideScore: action === 'OVERRIDE' && parseFloat(overridePdPct) > 0 ? parseFloat(overridePdPct) / 100 : null,
          }}
        />
      )}
    </div>
  );
};
