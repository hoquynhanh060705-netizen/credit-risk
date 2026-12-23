import React from 'react';
import { Scale, Plus, Trash2 } from 'lucide-react';
import type { ConditionCode, CreditCondition, ProposedTermsDraft } from '../types';
import { formatOriginalAmount } from '../utils/currency';

// DI-02 CP2: original request vs proposed terms. Annuity and DSR shown here are a preview; the server recomputes both.
export const CONDITION_LABEL: Record<ConditionCode, string> = {
  INCOME_DOC_BEFORE_DISBURSEMENT: 'Bổ sung chứng từ thu nhập trước giải ngân',
  REDUCED_AMOUNT: 'Giảm số tiền so với đề nghị',
  CO_BORROWER_OR_GUARANTOR: 'Có người đồng vay / bảo lãnh',
  BUREAU_REFRESH: 'Cập nhật lại thông tin tín dụng trước giải ngân',
  OTHER: 'Điều kiện khác',
};

export const DSR_TOTAL_UNKNOWN_VI = 'Chưa biết nghĩa vụ nợ khác: chưa đủ dữ liệu để kết luận tổng DSR.';

export const amortizedAnnuity = (amount: number, term: number, rate: number): number => {
  const r = rate / 12;
  return r > 0 ? (amount * (r * (1 + r) ** term)) / ((1 + r) ** term - 1) : amount / term;
};

/** DSR in %, null when income is unknown (never a fake 100 %). */
export const dsrPct = (obligation: number, income: number | null): number | null =>
  income !== null && income > 0 ? Math.round((obligation / income) * 10000) / 100 : null;

/** Loan-only DSR wording: limited to the DSR reference band, never "safe" for the whole case. */
export const dsrBandLabel = (dsr: number | null): string => {
  if (dsr === null) return 'Chưa đủ dữ liệu';
  if (dsr <= 40) return 'DSR khoản vay: trong ngưỡng tham khảo (≤ 40%)';
  if (dsr <= 60) return 'DSR khoản vay: vùng cần thận trọng (40–60%)';
  return 'DSR khoản vay: vượt ngưỡng tham khảo 60%';
};

interface ProposedTermsPanelProps {
  original: { amount: number | null; annuity: number | null; income: number | null };
  terms: ProposedTermsDraft;
  onTermsChange: (t: ProposedTermsDraft) => void;
  conditions: CreditCondition[];
  onConditionsChange: (c: CreditCondition[]) => void;
  deviationReason: string;
  onDeviationReasonChange: (v: string) => void;
  disabled?: boolean;
}

const field = 'w-full bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-2.5 py-1.5 rounded-lg text-[11px] focus:outline-none focus:border-emerald-500/50';

export const ProposedTermsPanel: React.FC<ProposedTermsPanelProps> = ({
  original, terms, onTermsChange, conditions, onConditionsChange, deviationReason, onDeviationReasonChange, disabled = false,
}) => {
  const set = (patch: Partial<ProposedTermsDraft>) => onTermsChange({ ...terms, ...patch });
  const amountOk = terms.amount !== null && terms.amount > 0;
  const annuity = amountOk ? amortizedAnnuity(terms.amount as number, terms.term_months, terms.annual_rate_assumed) : null;
  const dsrLoan = annuity !== null ? dsrPct(annuity, original.income) : null;
  const debtKnown = terms.existing_monthly_debt !== null;
  const dsrTotal = annuity !== null && debtKnown ? dsrPct(annuity + (terms.existing_monthly_debt as number), original.income) : null;
  const exceeds = amountOk && original.amount !== null && (terms.amount as number) > original.amount;

  return (
    <section aria-label="Phương án cấp tín dụng đề xuất" className="verdelo-card p-5 border border-[#dcffec15]">
      <div className="flex items-center gap-2 pb-3 border-b border-[#dcffec10] mb-3">
        <Scale className="w-4 h-4 text-emerald-400" />
        <h3 className="font-bold text-sm text-[#eef4ee]">Phương án cấp tín dụng đề xuất</h3>
      </div>
      <fieldset disabled={disabled} className="space-y-4 min-w-0 border-0 p-0 m-0">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <div className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec10]">
            <div className="text-[10px] uppercase tracking-wider text-[#8a9d91] mb-1">Đề nghị gốc của hồ sơ (chỉ đọc)</div>
            <dl className="space-y-1 text-[#d7e2da]">
              <div><dt className="inline text-[#8a9d91]">Số tiền: </dt><dd className="inline font-mono">{formatOriginalAmount(original.amount)}</dd></div>
              <div><dt className="inline text-[#8a9d91]">Trả góp/tháng: </dt><dd className="inline font-mono">{formatOriginalAmount(original.annuity)}</dd></div>
              <div><dt className="inline text-[#8a9d91]">Thu nhập khai báo: </dt><dd className="inline font-mono">{formatOriginalAmount(original.income)}</dd></div>
            </dl>
          </div>
          <div className="p-3 rounded-xl bg-[#0c1210] border border-emerald-500/20 grid grid-cols-1 sm:grid-cols-3 gap-2">
            <div className="sm:col-span-3 text-[10px] uppercase tracking-wider text-emerald-300">Phương án đề xuất</div>
            <div>
              <label htmlFor="pt-amount" className="text-[10px] text-[#8a9d91] block mb-0.5">Số tiền</label>
              <input id="pt-amount" type="number" min="0" step="any" value={terms.amount ?? ''} onChange={(e) => set({ amount: e.target.value === '' ? null : parseFloat(e.target.value) })} className={`${field} font-mono`} />
            </div>
            <div>
              <label htmlFor="pt-term" className="text-[10px] text-[#8a9d91] block mb-0.5">Kỳ hạn (tháng)</label>
              <input id="pt-term" type="number" min="1" max="120" step="1" value={terms.term_months} onChange={(e) => set({ term_months: parseInt(e.target.value, 10) || 1 })} className={`${field} font-mono`} />
            </div>
            <div>
              <label htmlFor="pt-rate" className="text-[10px] text-[#8a9d91] block mb-0.5">Lãi suất năm giả định (%)</label>
              <input id="pt-rate" type="number" min="1" max="100" step="0.1" value={Math.round(terms.annual_rate_assumed * 1000) / 10} onChange={(e) => set({ annual_rate_assumed: (parseFloat(e.target.value) || 0) / 100 })} className={`${field} font-mono`} />
            </div>
          </div>
        </div>
        {exceeds && <p role="alert" className="text-[11px] text-rose-300">Số tiền đề xuất không được vượt số tiền đề nghị gốc.</p>}

        <div className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec10] text-xs space-y-2">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-[#8a9d91]">Nghĩa vụ nợ khác hàng tháng:</span>
            <label className="flex items-center gap-1.5 text-[#d7e2da]">
              <input type="radio" name="pt-debt" checked={!debtKnown} onChange={() => set({ existing_monthly_debt: null, existing_debt_source: null })} className="accent-emerald-500" />
              Chưa biết
            </label>
            <label className="flex items-center gap-1.5 text-[#d7e2da]">
              <input type="radio" name="pt-debt" checked={debtKnown} onChange={() => set({ existing_monthly_debt: 0, existing_debt_source: 'MAKER_DECLARED' })} className="accent-emerald-500" />
              Đã biết
            </label>
            {debtKnown && (
              <>
                <input aria-label="Nghĩa vụ nợ khác hàng tháng" type="number" min="0" step="any" value={terms.existing_monthly_debt ?? 0} onChange={(e) => set({ existing_monthly_debt: Math.max(0, parseFloat(e.target.value) || 0) })} className={`${field} font-mono w-36`} />
                <select aria-label="Nguồn nghĩa vụ nợ khác" value={terms.existing_debt_source ?? 'MAKER_DECLARED'} onChange={(e) => set({ existing_debt_source: e.target.value as 'MAKER_DECLARED' | 'DOCUMENT_REF' })} className={`${field} w-48`}>
                  <option value="MAKER_DECLARED">Khách hàng khai báo</option>
                  <option value="DOCUMENT_REF">Theo chứng từ (mã tham chiếu)</option>
                </select>
              </>
            )}
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2" aria-live="polite">
            <div className="p-2 rounded-lg bg-[#131b17]">
              <div className="text-[10px] text-[#8a9d91]">Trả góp đề xuất (xem trước)</div>
              <div className="font-mono text-emerald-300">{annuity !== null ? formatOriginalAmount(Math.round(annuity * 100) / 100) : '—'}</div>
            </div>
            <div className="p-2 rounded-lg bg-[#131b17]">
              <div className="text-[10px] text-[#8a9d91]">DSR khoản vay (xem trước)</div>
              <div className="font-mono text-amber-300">{dsrLoan !== null ? `${dsrLoan}%` : '—'}</div>
              <div className="text-[10px] text-[#8a9d91]">{dsrBandLabel(dsrLoan)}</div>
            </div>
            <div className="p-2 rounded-lg bg-[#131b17]">
              <div className="text-[10px] text-[#8a9d91]">DSR tổng (xem trước)</div>
              <div className="font-mono text-[#eef4ee]">{dsrTotal !== null ? `${dsrTotal}%` : '—'}</div>
              {!debtKnown && <div className="text-[10px] text-amber-300">{DSR_TOTAL_UNKNOWN_VI}</div>}
            </div>
          </div>
          <p className="text-[10px] text-[#8a9d91]">Số liệu xem trước; máy chủ tính lại trả góp và DSR khi lưu đề xuất. Chính sách DSR hiện hành chỉ áp dụng cho DSR khoản vay.</p>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#8a9d91]">Điều kiện cấp tín dụng</span>
            <button type="button" onClick={() => onConditionsChange([...conditions, { code: 'INCOME_DOC_BEFORE_DISBURSEMENT', text: '', verifier_role: 'checker', due_days: 7 }])} className="flex items-center gap-1 text-[11px] text-emerald-300 hover:text-emerald-200 cursor-pointer focus-ring">
              <Plus className="w-3.5 h-3.5" /> Thêm điều kiện
            </button>
          </div>
          {conditions.length === 0 && <p className="text-[11px] text-[#8a9d91]">Không có điều kiện kèm theo.</p>}
          {conditions.map((c, idx) => (
            <div key={idx} className="grid grid-cols-1 sm:grid-cols-[1.2fr_2fr_0.8fr_0.6fr_auto] gap-2 items-end">
              <select aria-label={`Loại điều kiện ${idx + 1}`} value={c.code} onChange={(e) => onConditionsChange(conditions.map((x, i) => (i === idx ? { ...x, code: e.target.value as ConditionCode } : x)))} className={field}>
                {(Object.keys(CONDITION_LABEL) as ConditionCode[]).map((k) => <option key={k} value={k}>{CONDITION_LABEL[k]}</option>)}
              </select>
              <input aria-label={`Nội dung điều kiện ${idx + 1}`} value={c.text} maxLength={300} placeholder="Nội dung cụ thể" onChange={(e) => onConditionsChange(conditions.map((x, i) => (i === idx ? { ...x, text: e.target.value } : x)))} className={field} />
              <select aria-label={`Người kiểm tra điều kiện ${idx + 1}`} value={c.verifier_role} onChange={(e) => onConditionsChange(conditions.map((x, i) => (i === idx ? { ...x, verifier_role: e.target.value as 'maker' | 'checker' } : x)))} className={field}>
                <option value="checker">Kiểm soát viên</option>
                <option value="maker">Thẩm định viên</option>
              </select>
              <input aria-label={`Hạn hoàn tất điều kiện ${idx + 1} (ngày)`} type="number" min="1" max="90" value={c.due_days} onChange={(e) => onConditionsChange(conditions.map((x, i) => (i === idx ? { ...x, due_days: Math.min(90, Math.max(1, parseInt(e.target.value, 10) || 1)) } : x)))} className={`${field} font-mono`} />
              <button type="button" aria-label={`Xóa điều kiện ${idx + 1}`} onClick={() => onConditionsChange(conditions.filter((_, i) => i !== idx))} className="p-1.5 rounded-lg text-[#8a9d91] hover:text-rose-300 cursor-pointer focus-ring">
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>

        <div>
          <label htmlFor="pt-deviation" className="text-[11px] font-semibold text-[#8a9d91] block mb-1">Lý do khác đề nghị gốc (nếu có)</label>
          <input id="pt-deviation" value={deviationReason} maxLength={500} onChange={(e) => onDeviationReasonChange(e.target.value)} className={field} />
        </div>
      </fieldset>
    </section>
  );
};
