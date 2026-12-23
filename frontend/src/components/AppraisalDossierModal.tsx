import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState } from 'react';
import {
  X,
  Printer,
  FileText,
} from 'lucide-react';
import type {
  AnalystDecisionRecord, AppRole, CreditCondition, CreditReasonCode, DualCaseDetailResponse, ProposedTermsDraft, VerificationDraftItem,
} from '../types';
import { formatOriginalAmount } from '../utils/currency';
import { ACTION_LABEL, REASON_LABEL, REC_LABEL, TIER_LABEL, enumLabel } from '../utils/codeLabels';
import { useModalFocusTrap } from '../utils/useModalFocusTrap';
import { VERIFICATION_ITEM_LABEL, VERIFICATION_SOURCE_LABEL, VERIFICATION_STATUS_LABEL, EVIDENCE_DISCLAIMER_VI } from './EvidencePanel';
import { CONDITION_LABEL, DSR_TOTAL_UNKNOWN_VI, amortizedAnnuity, dsrPct } from './ProposedTermsPanel';

// DI-02 CP4 (I03): the dossier states which version it shows. A stored proposal is rendered from its own package, never
// from today's live data; a draft carries a watermark; the What-If annex is labelled as a simulation.
type DossierSource = { kind: 'draft' } | { kind: 'decision'; id: number } | { kind: 'whatif'; id: number };

export const DRAFT_WATERMARK_VI = 'BẢN NHÁP – CHƯA PHẢI QUYẾT ĐỊNH';
export const WHATIF_WATERMARK_VI = 'PHỤ LỤC MÔ PHỎNG – KHÔNG PHẢI QUYẾT ĐỊNH';

const sourceKey = (s: DossierSource | null) => (s ? (s.kind === 'draft' ? 'draft' : `${s.kind}:${s.id}`) : '');
const parseSource = (v: string): DossierSource | null => {
  if (v === 'draft') return { kind: 'draft' };
  const [kind, id] = v.split(':');
  return kind === 'decision' || kind === 'whatif' ? { kind, id: Number(id) } : null;
};

interface AppraisalDossierModalProps {
  data: DualCaseDetailResponse;
  caseId: number;
  role: AppRole;
  onClose: () => void;
  /** Maker's unsaved draft (null for other roles). */
  draftEvidence: VerificationDraftItem[] | null;
  draftTerms: ProposedTermsDraft | null;
  draftConditions: CreditCondition[];
  /** Stored proposals of the case, newest first (each with its package when made after DI-02). */
  history: AnalystDecisionRecord[];
  /** Optional initial source; defaults to the latest stored proposal, else the draft. */
  initialSource?: string;
  decisionProposal: {
    action: string;
    reasonCode: string;
    analystId: string;
    supervisorId?: string;
    notes: string;
    overrideScore?: number | null;
  };
}

const ReasonList: React.FC<{ title: string; codes: CreditReasonCode[]; risk: boolean }> = ({ title, codes, risk }) => (
  <div className={`p-3 rounded-lg border ${risk ? 'border-rose-200 bg-rose-50/30' : 'border-emerald-200 bg-emerald-50/30'}`}>
    <span className={`font-bold text-[11px] block mb-1 ${risk ? 'text-rose-800' : 'text-emerald-800'}`}>{title}</span>
    {codes.length ? (
      <ul className="space-y-1.5 text-[11px] text-slate-700">
        {codes.map((c) => (
          <li key={c.code}>
            <div className="flex justify-between gap-2">
              <span>• {c.label_vi}{c.kind === 'NO_RECORD' ? ' (không có bản ghi)' : ''}</span>
              <span className={`font-mono font-semibold ${risk ? 'text-rose-700' : 'text-emerald-700'}`}>
                {c.shap_sum > 0 ? '+' : ''}{c.shap_sum.toFixed(3)}
              </span>
            </div>
            {c.contributing_features_vi.length > 0 && (
              <div className="pl-3 text-[10px] text-slate-500">{c.contributing_features_vi.join(' · ')}</div>
            )}
          </li>
        ))}
      </ul>
    ) : (
      <span className="text-[11px] text-slate-500">Không có.</span>
    )}
  </div>
);

export const AppraisalDossierModal: React.FC<AppraisalDossierModalProps> = ({
  data,
  caseId,
  role,
  onClose,
  draftEvidence,
  draftTerms,
  draftConditions,
  history,
  initialSource,
  decisionProposal,
}) => {
  const applicant = data.applicant;
  const dualScore = data.dual_score;
  const shap = data.shap_explanation;

  const hasDraft = draftEvidence !== null && draftTerms !== null;
  const defaultSource: DossierSource | null = history.length
    ? { kind: 'decision', id: history[0].decision_id }
    : hasDraft ? { kind: 'draft' } : null;
  const [source, setSource] = useState<DossierSource | null>(initialSource ? parseSource(initialSource) : defaultSource);
  const record = source && source.kind !== 'draft' ? history.find((h) => h.decision_id === source.id) ?? null : null;
  const pkg = record?.package?.content ?? null;
  const isDraft = source?.kind === 'draft';
  const isAnnex = source?.kind === 'whatif';

  // Values of section I/II: the stored package for a saved proposal, live data only for the draft or a legacy proposal.
  const origAmount = pkg ? pkg.credit_terms.original.amount : applicant?.credit_amount ?? null;
  const origAnnuity = pkg ? pkg.credit_terms.original.annuity : applicant?.annuity ?? null;
  const origIncome = pkg ? pkg.credit_terms.original.income : applicant?.primary_income ?? null;
  const origDsr = pkg ? pkg.policy_snapshot.inputs_original.dsr : applicant?.dsr ?? null;
  const servingScore = pkg
    ? { pd: pkg.model_snapshot.pd, risk_tier: pkg.model_snapshot.risk_tier, recommendation: pkg.model_snapshot.recommendation, score: null as number | null }
    : { pd: dualScore.challenger.pd, risk_tier: dualScore.challenger.risk_tier, recommendation: dualScore.challenger.recommendation, score: dualScore.challenger.score as number | null };
  const draftAnnuity = draftTerms?.amount ? amortizedAnnuity(draftTerms.amount, draftTerms.term_months, draftTerms.annual_rate_assumed) : null;
  // Section V/VI: the stored proposal (immutable audit row) or the on-screen draft.
  const shown = record
    ? { action: record.action, reasonCode: record.reason_code, analystId: record.analyst_id, notes: record.notes, overrideScore: record.override_score, supervisorId: record.approval?.checker_id }
    : isDraft
      ? decisionProposal
      : { action: '', reasonCode: '', analystId: '', notes: '', overrideScore: null, supervisorId: undefined };
  const currentDateStr = new Date().toLocaleDateString('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });

  const handlePrint = () => {
    window.print();
  };

  const getDsrStatus = (dsr: number | null) => {
    if (dsr === null) return { text: 'Chưa có dữ liệu', color: 'text-gray-500' };
    if (dsr <= 40) return { text: 'Dưới ngưỡng tham khảo 40%', color: 'text-emerald-700 font-bold' };
    if (dsr <= 60) return { text: 'Trong vùng tham khảo 40%–60%', color: 'text-amber-700 font-bold' };
    return { text: 'Trên ngưỡng tham khảo 60%', color: 'text-rose-700 font-bold' };
  };

  const dsrInfo = getDsrStatus(origDsr);
  const modalRef = useModalFocusTrap(true, onClose);

  return (
    <div className="fixed inset-0 z-[60] overflow-y-auto bg-black/85 backdrop-blur-md flex items-center justify-center p-2 sm:p-4">
      {/* Modal Container */}
      <div
        ref={modalRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-label={`Tờ trình thẩm định tín dụng hồ sơ #${caseId}`}
        className="bg-white text-slate-900 rounded-2xl w-full max-w-4xl max-h-[94vh] flex flex-col overflow-hidden shadow-2xl border border-slate-300 print:m-0 print:p-0 print:border-none print:shadow-none print:max-h-none print:w-full focus:outline-none"
      >
        {/* Top Control Bar (Screen only, hidden on print) */}
        <div className="px-6 py-3.5 bg-slate-900 text-white flex items-center justify-between border-b border-slate-800 print:hidden">
          <div className="flex items-center gap-2">
            <FileText className="w-4 h-4 text-emerald-400" />
            <span className="text-sm font-bold text-slate-100">
              Xem trước Tờ trình Thẩm định Tín dụng #{caseId}
            </span>
            <span className="text-[11px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono">
              Bản in chuẩn A4
            </span>
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="dossier-source" className="text-[11px] text-slate-300">Nội dung:</label>
            <select
              id="dossier-source"
              value={sourceKey(source)}
              onChange={(e) => setSource(parseSource(e.target.value))}
              className="bg-slate-800 border border-slate-600 text-slate-100 text-[11px] rounded-lg px-2 py-1 focus-ring"
            >
              {!source && <option value="">— Chưa có nội dung —</option>}
              {hasDraft && <option value="draft">Bản nháp hiện tại (chưa lưu)</option>}
              {history.map((h) => (
                <option key={`d${h.decision_id}`} value={`decision:${h.decision_id}`}>
                  Đề xuất #{h.decision_id}{h.package?.content ? ` · phiên bản ${h.package.content.version}` : ' · trước DI-02'}
                </option>
              ))}
              {history.filter((h) => h.package?.content?.whatif_annex).map((h) => (
                <option key={`w${h.decision_id}`} value={`whatif:${h.decision_id}`}>Phụ lục mô phỏng của đề xuất #{h.decision_id}</option>
              ))}
            </select>
            <button
              onClick={handlePrint}
              className="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold flex items-center gap-1.5 shadow transition-all cursor-pointer focus-ring"
            >
              <Printer className="w-3.5 h-3.5" />
              <span>In tờ trình / Xuất PDF</span>
            </button>
            <button
              onClick={onClose}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer focus-ring"
              aria-label="Đóng tờ trình"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Printable Dossier Content */}
        <div className="flex-1 overflow-y-auto p-8 sm:p-10 font-sans text-xs leading-relaxed space-y-6 print:overflow-visible print:p-6 print:text-black">
          {/* Header Quốc hiệu / Tiêu ngữ & Đơn vị */}
          <div className="border-b-2 border-slate-900 pb-4">
            <div className="flex justify-between items-start">
              <div>
                <div className="font-bold text-xs uppercase tracking-wider text-slate-800">
                  NGÂN HÀNG BÁN LẺ / TỔ CHỨC TÍN DỤNG
                </div>
                <div className="font-semibold text-[11px] text-slate-600">
                  KHỐI QUẢN TRỊ RỦI RO - PHÒNG THẨM ĐỊNH TÍN DỤNG CÁ NHÂN
                </div>
                <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                  Mã định danh hệ thống: HC-RISK-SYS-2024
                </div>
              </div>

              <div className="text-right">
                <div className="font-bold text-[11px] uppercase text-slate-900">
                  CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM
                </div>
                <div className="text-[10px] italic text-slate-700">
                  Độc lập - Tự do - Hạnh phúc
                </div>
                <div className="text-[10px] text-slate-500 mt-1 font-mono">
                  Ngày lập tờ trình: {currentDateStr}
                </div>
              </div>
            </div>

            <div className="text-center mt-5">
              <h1 className="text-base sm:text-lg font-black uppercase text-slate-900 tracking-wide">
                TỜ TRÌNH THẨM ĐỊNH & ĐỀ XUẤT PHÊ DUYỆT TÍN DỤNG
              </h1>
              <p className="text-[11px] text-slate-600 font-mono mt-0.5">
                Mã hồ sơ: <strong>#{caseId}</strong> · Ngày nộp đơn: <strong>{applicant?.date_decision}</strong>
              </p>
            </div>
          </div>

          {/* DI-02 CP4: which version this dossier shows (printed too) */}
          {isDraft && (
            <div data-dossier-source="draft" className="p-2.5 rounded border-2 border-dashed border-amber-500 bg-amber-50 text-center text-sm font-black tracking-widest text-amber-800">
              {DRAFT_WATERMARK_VI}
              <div className="text-[10px] font-normal tracking-normal text-amber-900">Nội dung đang nhập trên màn hình, chưa được lưu vào nhật ký kiểm toán.</div>
            </div>
          )}
          {isAnnex && (
            <div data-dossier-source="whatif" className="p-2.5 rounded border-2 border-dashed border-sky-500 bg-sky-50 text-center text-sm font-black tracking-widest text-sky-800">
              {WHATIF_WATERMARK_VI}
            </div>
          )}
          {record && (
            <div data-dossier-source="decision" className="p-2.5 rounded border border-slate-400 bg-slate-50 text-[11px] text-slate-800 font-mono">
              Đề xuất <strong>#{record.decision_id}</strong>
              {pkg ? <> · phiên bản <strong>{pkg.version}</strong></> : ' · lập trước DI-02 (không có hồ sơ quyết định)'}
              {' '}· người lập <strong>{record.analyst_id}</strong> · {new Date(record.created_at).toLocaleString('vi-VN')}
              {record.package && <> · SHA <strong>{record.package.package_sha256.slice(0, 8)}</strong></>}
              {record.package_status === 'INTEGRITY_MISMATCH' && <strong className="text-rose-700"> · HỒ SƠ KHÔNG KHỚP MÃ SHA</strong>}
              {' '}· {record.approval ? `Checker ${record.approval.checker_id}: ${record.approval.verdict === 'CONFIRM' ? 'đã ký duyệt' : 'từ chối'}` : 'chưa có phán quyết của Checker'}
            </div>
          )}

          {/* Mục I: Thông tin Khách hàng & Khoản vay */}
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 bg-slate-100 p-1.5 px-2.5 rounded border-l-4 border-emerald-600 mb-2.5">
              I. THÔNG TIN KHÁCH HÀNG & KHOẢN VAY ĐỀ NGHỊ
            </h2>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 p-3 rounded-lg border border-slate-200">
              <div>
                <span className="text-slate-500 block text-[10px]">Độ tuổi:</span>
                <span className="font-semibold text-slate-900">
                  {applicant?.applicant_age ? `${Math.round(applicant.applicant_age)} tuổi` : 'N/A'}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">Giới tính:</span>
                <span className="font-semibold text-slate-900">{applicant?.gender || 'N/A'}</span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">Trình độ học vấn:</span>
                <span className="font-semibold text-slate-900">{applicant?.education_level || 'N/A'}</span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">Tình trạng cư trú:</span>
                <span className="font-semibold text-slate-900">{applicant?.housing_type || 'N/A'}</span>
              </div>

              <div>
                <span className="text-slate-500 block text-[10px]">Số tiền vay đề nghị:</span>
                <span className="font-bold text-emerald-700 text-sm">
                  {formatOriginalAmount(origAmount)}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">Nghĩa vụ trả gốc lãi/tháng:</span>
                <span className="font-semibold text-slate-900">
                  {formatOriginalAmount(origAnnuity)}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">Thu nhập khai báo (chưa xác minh):</span>
                <span className="font-semibold text-slate-900">
                  {formatOriginalAmount(origIncome)}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">DSR khoản vay đề nghị gốc:</span>
                <span className={`font-mono text-xs ${dsrInfo.color}`}>
                  {origDsr !== null && origDsr !== undefined ? `${origDsr.toFixed(1)}%` : 'N/A'}
                </span>
              </div>
            </div>
            <div className="mt-1.5 px-3 text-[11px] text-slate-600 italic">
              * Đánh giá DSR: {dsrInfo.text}
            </div>
          </div>

          {/* Mục II: Champion A vs V5 is a model-risk (Line 2) view; makers / checkers see only the serving model */}
          {role === 'risk_manager' ? (
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 bg-slate-100 p-1.5 px-2.5 rounded border-l-4 border-emerald-600 mb-2.5">
              II. ĐỐI CHIẾU ĐÁNH GIÁ RỦI RO GIỮA HAI MÔ HÌNH (CHAMPION VS CHALLENGER)
            </h2>
            <table className="w-full border border-slate-300 text-center text-xs">
              <thead className="bg-slate-100 text-slate-800 font-semibold border-b border-slate-300">
                <tr>
                  <th className="py-2 px-3 text-left">Chỉ tiêu đánh giá</th>
                  <th className="py-2 px-3">Mô hình đối chứng lịch sử (Champion A)</th>
                  <th className="py-2 px-3 bg-emerald-50 text-emerald-900 font-bold">Mô hình ứng viên đối chiếu: {SERVING_MODEL_LABEL}</th>
                  <th className="py-2 px-3 text-right">Chênh lệch (Δ)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                <tr>
                  <td className="py-2 px-3 text-left font-medium">Điểm nội bộ minh họa</td>
                  <td className="py-2 px-3 font-mono">{dualScore.champion.score}</td>
                  <td className="py-2 px-3 font-mono font-bold text-emerald-800 bg-emerald-50/50">
                    {dualScore.challenger.score}
                  </td>
                  <td className="py-2 px-3 text-right font-mono font-semibold">
                    {dualScore.score_delta > 0 ? `+${dualScore.score_delta}` : dualScore.score_delta}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 px-3 text-left font-medium">Xác suất vỡ nợ dự báo (PD)</td>
                  <td className="py-2 px-3 font-mono">{(dualScore.champion.pd * 100).toFixed(2)}%</td>
                  <td className="py-2 px-3 font-mono font-bold text-emerald-800 bg-emerald-50/50">
                    {(dualScore.challenger.pd * 100).toFixed(2)}%
                  </td>
                  <td className="py-2 px-3 text-right font-mono font-semibold">
                    {(dualScore.pd_delta * 100).toFixed(2)}%
                  </td>
                </tr>
                <tr>
                  <td className="py-2 px-3 text-left font-medium">Phân tầng rủi ro nội bộ</td>
                  <td className="py-2 px-3 font-semibold">{enumLabel(TIER_LABEL, dualScore.champion.risk_tier)}</td>
                  <td className="py-2 px-3 font-semibold text-emerald-800 bg-emerald-50/50">
                    {enumLabel(TIER_LABEL, dualScore.challenger.risk_tier)}
                  </td>
                  <td className="py-2 px-3 text-right text-slate-500">
                    {dualScore.champion.risk_tier === dualScore.challenger.risk_tier ? 'Trùng khớp' : 'Dịch chuyển tầng'}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 px-3 text-left font-medium">Khuyến nghị mô hình (tham khảo)</td>
                  <td className="py-2 px-3 font-semibold">{enumLabel(REC_LABEL, dualScore.champion.recommendation)}</td>
                  <td className="py-2 px-3 font-semibold text-emerald-800 bg-emerald-50/50">
                    {enumLabel(REC_LABEL, dualScore.challenger.recommendation)}
                  </td>
                  <td className="py-2 px-3 text-right">
                    {dualScore.recommendation_divergence ? (
                      <span className="text-amber-700 font-bold">Bất đồng khuyến nghị</span>
                    ) : (
                      <span className="text-emerald-700 font-bold">Đồng thuận</span>
                    )}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          ) : (
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 bg-slate-100 p-1.5 px-2.5 rounded border-l-4 border-emerald-600 mb-2.5">
              II. ĐÁNH GIÁ RỦI RO CỦA MÔ HÌNH PHỤC VỤ: {SERVING_MODEL_LABEL}{pkg ? ' — TẠI THỜI ĐIỂM ĐỀ XUẤT' : ''}
            </h2>
            <table className="w-full border border-slate-300 text-xs">
              <tbody className="divide-y divide-slate-200">
                {([
                  ['Điểm nội bộ minh họa', servingScore.score !== null ? String(servingScore.score) : 'Không lưu trong hồ sơ quyết định (xem PD)'],
                  ['Xác suất vỡ nợ dự báo (PD)', `${(servingScore.pd * 100).toFixed(2)}%`],
                  ['Phân tầng rủi ro nội bộ', enumLabel(TIER_LABEL, servingScore.risk_tier)],
                  ['Khuyến nghị mô hình (tham khảo)', enumLabel(REC_LABEL, servingScore.recommendation)],
                ] as const).map(([label, value]) => (
                  <tr key={label}>
                    <td className="py-2 px-3 text-left font-medium w-1/2">{label}</td>
                    <td className="py-2 px-3 font-mono font-bold text-emerald-800 bg-emerald-50/50">{value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          )}

          {/* Mục III: Layer-1 reason codes (demographic and TIME_EXTINCT tax features excluded) */}
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 bg-slate-100 p-1.5 px-2.5 rounded border-l-4 border-emerald-600 mb-2.5">
              III. GIẢI TRÌNH RỦI RO — MÃ LÝ DO TÍN DỤNG (LỚP 1)
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <ReasonList title="Lý do tăng rủi ro (cần lưu ý):" codes={shap.reason_codes_risk ?? []} risk />
              <ReasonList title="Yếu tố giảm rủi ro (điểm cộng):" codes={shap.reason_codes_protective ?? []} risk={false} />
            </div>
            <p className="mt-2 p-2 rounded border border-amber-300 bg-amber-50 text-[11px] text-amber-900">
              <strong>Công bố minh bạch ({(shap.excluded_risk_share_pct ?? 0).toFixed(1)}%):</strong> {shap.reason_code_disclosure_vi}
            </p>
          </div>

          {/* Mục IV (DI-02): verification as stored in the package, or the Maker's draft; never "verified" unless VERIFIED_PASS */}
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 bg-slate-100 p-1.5 px-2.5 rounded border-l-4 border-emerald-600 mb-2.5">
              IV. CĂN CỨ XÁC MINH HỒ SƠ & PHÒNG CHỐNG GIAN LẬN
            </h2>
            {pkg || isDraft ? (
              <>
                <table className="w-full border border-slate-300 text-[11px]">
                  <thead className="bg-slate-100 text-slate-700">
                    <tr><th className="text-left p-1.5">Hạng mục</th><th className="text-left p-1.5">Kết quả</th><th className="text-left p-1.5">Mã tham chiếu</th><th className="text-left p-1.5">Nguồn</th>{pkg && <th className="text-left p-1.5">Người / thời điểm</th>}</tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {(pkg ? pkg.verification : draftEvidence ?? []).map((v) => (
                      <tr key={v.item_code}>
                        <td className="p-1.5 font-medium">{VERIFICATION_ITEM_LABEL[v.item_code].title}</td>
                        <td className={`p-1.5 ${v.status === 'VERIFIED_PASS' ? 'text-emerald-700 font-bold' : v.status === 'VERIFIED_FAIL' ? 'text-rose-700 font-bold' : 'text-amber-700'}`}>
                          {v.status ? VERIFICATION_STATUS_LABEL[v.status] : 'Chưa chọn kết quả'}
                        </td>
                        <td className="p-1.5 font-mono">{v.evidence_ref || '—'}</td>
                        <td className="p-1.5">{v.source ? VERIFICATION_SOURCE_LABEL[v.source] : '—'}</td>
                        {pkg && 'verified_by' in v && <td className="p-1.5 font-mono">{v.verified_by} · {new Date(v.verified_at).toLocaleString('vi-VN')}</td>}
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-1.5 text-[10px] text-slate-600 italic">{EVIDENCE_DISCLAIMER_VI}</p>
              </>
            ) : (
              <p className="p-2 rounded border border-slate-200 text-[11px] text-slate-700 italic">
                {record ? 'Đề xuất lập trước DI-02: không có căn cứ xác minh được lưu kèm; căn cứ chính thức là mã lý do và ghi chú của đề xuất.' : 'Chưa có nội dung để hiển thị.'}
              </p>
            )}
          </div>

          {/* Mục IV-b (DI-02 CP2): proposed credit terms vs the original request */}
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 bg-slate-100 p-1.5 px-2.5 rounded border-l-4 border-emerald-600 mb-2.5">
              IV-b. PHƯƠNG ÁN CẤP TÍN DỤNG ĐỀ XUẤT
            </h2>
            {pkg ? (
              <div className="text-[11px] space-y-1">
                <p>Số tiền <strong>{formatOriginalAmount(pkg.credit_terms.proposed.amount)}</strong> · kỳ hạn <strong>{pkg.credit_terms.proposed.term_months} tháng</strong> · lãi suất giả định <strong>{(pkg.credit_terms.proposed.annual_rate_assumed * 100).toFixed(1)}%/năm</strong> · trả góp <strong>{formatOriginalAmount(pkg.credit_terms.proposed.annuity)}</strong>/tháng</p>
                <p>DSR khoản vay: <strong>{pkg.credit_terms.dsr_loan_only ?? '—'}%</strong> · DSR tổng: <strong>{pkg.credit_terms.dsr_total !== null ? `${pkg.credit_terms.dsr_total}%` : DSR_TOTAL_UNKNOWN_VI}</strong></p>
                <p>Điều kiện: {pkg.credit_terms.conditions.length ? pkg.credit_terms.conditions.map((c) => `${CONDITION_LABEL[c.code] ?? c.code}: ${c.text} (người kiểm tra: ${c.verifier_role === 'checker' ? 'Kiểm soát viên' : 'Thẩm định viên'}, hạn ${c.due_days} ngày)`).join('; ') : 'không có'}</p>
                {pkg.credit_terms.deviation_reason && <p>Lý do khác đề nghị gốc: {pkg.credit_terms.deviation_reason}</p>}
                <p className="text-[10px] text-slate-600 italic">{pkg.credit_terms.dsr_scope_note}</p>
              </div>
            ) : isDraft && draftTerms ? (
              <div className="text-[11px] space-y-1">
                <p>Số tiền <strong>{formatOriginalAmount(draftTerms.amount)}</strong> · kỳ hạn <strong>{draftTerms.term_months} tháng</strong> · lãi suất giả định <strong>{(draftTerms.annual_rate_assumed * 100).toFixed(1)}%/năm</strong> · trả góp xem trước <strong>{draftAnnuity !== null ? formatOriginalAmount(Math.round(draftAnnuity * 100) / 100) : '—'}</strong></p>
                <p>DSR khoản vay (xem trước): <strong>{draftAnnuity !== null ? `${dsrPct(draftAnnuity, origIncome) ?? '—'}%` : '—'}</strong> · DSR tổng: <strong>{draftTerms.existing_monthly_debt === null || draftAnnuity === null ? DSR_TOTAL_UNKNOWN_VI : `${dsrPct(draftAnnuity + draftTerms.existing_monthly_debt, origIncome) ?? '—'}%`}</strong></p>
                <p>Điều kiện: {draftConditions.length ? draftConditions.map((c) => `${CONDITION_LABEL[c.code]}: ${c.text}`).join('; ') : 'không có'}</p>
              </div>
            ) : (
              <p className="p-2 rounded border border-slate-200 text-[11px] text-slate-700 italic">{record ? 'Đề xuất lập trước DI-02: không có phương án cấp tín dụng được lưu.' : 'Chưa có nội dung để hiển thị.'}</p>
            )}
          </div>

          {/* Phụ lục What-If (DI-02): a simulation stored beside the proposal, never the decision PD */}
          {isAnnex && pkg?.whatif_annex && (
            <div className="border-2 border-dashed border-sky-500 rounded-lg p-3 bg-sky-50 text-[11px] text-sky-900">
              <h2 className="text-xs font-bold uppercase tracking-wider mb-1">PHỤ LỤC MÔ PHỎNG (KHÔNG PHẢI QUYẾT ĐỊNH)</h2>
              <p>PD mô phỏng theo phương án đề xuất: <strong>{(pkg.whatif_annex.simulated_pd * 100).toFixed(2)}%</strong> · nhóm {enumLabel(TIER_LABEL, pkg.whatif_annex.simulated_tier)} · điểm {pkg.whatif_annex.simulated_score}</p>
              <p className="italic">{pkg.whatif_annex.note_vi} PD tại thời điểm đề xuất: {(pkg.model_snapshot.pd * 100).toFixed(2)}%.</p>
            </div>
          )}

          {/* Mục V: Đề xuất & Quyết định Phê duyệt */}
          <div className="border border-slate-300 rounded-lg p-3.5 bg-slate-50">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 mb-2">
              V. Ý KIẾN THẨM ĐỊNH & ĐỀ XUẤT CỦA CHUYÊN VIÊN
            </h2>
            <div className="grid grid-cols-2 gap-3 mb-2 text-[11px]">
              <div>
                <span className="text-slate-500">Đề xuất hành động:</span>{' '}
                <strong className="text-slate-900">{shown.action ? enumLabel(ACTION_LABEL, shown.action) : 'Chưa chọn'}</strong>
              </div>
              <div>
                <span className="text-slate-500">Mã lý do:</span>{' '}
                <strong className="text-slate-900">{shown.reasonCode ? enumLabel(REASON_LABEL, shown.reasonCode) : 'Chưa chọn'}</strong>
              </div>
            </div>
            {shown.overrideScore && (
              <div className="mb-2 text-[11px]">
                <span className="text-amber-800 font-semibold">PD can thiệp:</span>{' '}
                <strong className="font-mono">{(shown.overrideScore * 100).toFixed(2)}%</strong>
              </div>
            )}
            <div className="text-[11px]">
              <span className="text-slate-500 block mb-0.5">Nội dung giải trình thẩm định:</span>
              <p className="p-2 rounded bg-white border border-slate-200 text-slate-800 italic">
                "{shown.notes || 'Không có ghi chú thêm.'}"
              </p>
            </div>
          </div>

          {/* Mục VI: Ký tên & Dấu kiểm toán (Signature Block) */}
          <div className="pt-6 border-t border-slate-300">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-900 mb-3">VI. XÁC NHẬN & KÝ DUYỆT</h2>
            <div className="grid grid-cols-2 text-center text-xs">
              <div>
                <div className="font-bold text-slate-900 uppercase">CHUYÊN VIÊN THẨM ĐỊNH</div>
                <div className="text-[10px] text-slate-500 italic">(Ký và ghi rõ họ tên)</div>
                <div className="h-16 flex items-end justify-center font-sans text-sm font-semibold text-emerald-800">
                  Chưa ghi nhận chữ ký
                </div>
                <div className="font-mono text-[11px] font-bold text-slate-800">
                  {shown.analystId}
                </div>
              </div>

              <div>
                <div className="font-bold text-slate-900 uppercase">CẤP CÓ THẨM QUYỀN PHÊ DUYỆT</div>
                <div className="text-[10px] text-slate-500 italic">(Ký duyệt theo hạn mức)</div>
                <div className="h-16 flex items-end justify-center font-sans text-sm font-semibold text-slate-700">
                  {record?.approval
                    ? `[${record.approval.verdict === 'CONFIRM' ? 'Đã ký duyệt' : 'Đã từ chối'} trên bản phát lại · ${new Date(record.approval.created_at).toLocaleString('vi-VN')}]`
                    : '[Đề xuất trong bản phát lại; chưa xác nhận phê chuẩn]'}
                </div>
                <div className="font-mono text-[11px] font-bold text-slate-800">
                  {shown.supervisorId || 'Chưa xác định người xem xét'}
                </div>
              </div>
            </div>

            <div className="text-center text-[10px] text-slate-400 font-mono mt-8 border-t border-dashed border-slate-200 pt-2">
              Hồ sơ lịch sử dùng để kiểm tra mô hình (đơn vị gốc; tiền tệ chưa xác định). Thông tin tại thời điểm xét hồ sơ chưa được xác minh đầy đủ.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
