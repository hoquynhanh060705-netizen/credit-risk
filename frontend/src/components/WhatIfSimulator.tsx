import React, { useState } from 'react';
import { Sliders, RefreshCw, Sparkles, AlertCircle, RotateCcw } from 'lucide-react';
import type { DSRSimulationResponse } from '../types';
import { simulateDSR } from '../api';
import { formatOriginalAmount } from '../utils/currency';
import { useAsyncActionLock } from '../utils/useAsyncActionLock';
import { REC_LABEL, enumLabel } from '../utils/codeLabels';
import { DSR_TOTAL_UNKNOWN_VI } from './ProposedTermsPanel';

interface WhatIfSimulatorProps {
  caseId: number;
  initialAmount: number | null;
  initialAnnuity: number | null;
  initialIncome: number | null;
  /** DI-02: Maker only. Copies the scenario into the proposal form; nothing is submitted and the server recomputes. */
  onUseAsProposal?: (t: { amount: number; term_months: number; annual_rate_assumed: number; existing_monthly_debt: number | null }) => void;
}

// DI-02 I01: the status describes the DSR reference band only, never the whole case.
const DSR_BAND_LABEL: Record<string, string> = {
  SAFE: 'Trong ngưỡng tham khảo DSR',
  CAUTION: 'Vùng thận trọng của DSR',
  CRITICAL: 'Vượt ngưỡng tham khảo DSR 60%',
};

const DEFAULT_TERM = 24;
const DEFAULT_RATE = 0.18;
const positive = (v: number | null | undefined): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0;

/** Slider + exact number box: the slider never snaps the real value (min 0 and step 500 keep round amounts reachable). */
const AmountField: React.FC<{ label: string; value: number | null; max: number; onChange: (v: number | null) => void }> = ({ label, value, max, onChange }) => (
  <div>
    <div className="flex items-center justify-between gap-2 text-xs mb-1">
      <label className="text-[#8a9d91]">{label}</label>
      <input
        type="number"
        min="0"
        step="any"
        aria-label={label}
        value={value ?? ''}
        placeholder="Nhập giá trị"
        onChange={(e) => onChange(e.target.value === '' ? null : parseFloat(e.target.value))}
        className="w-32 bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-2 py-1 rounded-lg text-xs font-mono text-right focus:outline-none focus:border-emerald-500/50"
      />
    </div>
    <input
      type="range"
      min="0"
      max={max}
      step="500"
      value={value ?? 0}
      aria-label={`${label} (thanh trượt)`}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full accent-emerald-400 cursor-pointer"
    />
    <div className="text-[10px] text-[#8a9d91] text-right font-mono">{positive(value) ? formatOriginalAmount(value) : '—'}</div>
  </div>
);

export const WhatIfSimulator: React.FC<WhatIfSimulatorProps> = ({ caseId, initialAmount, initialAnnuity, initialIncome, onUseAsProposal }) => {
  const [creditAmount, setCreditAmount] = useState<number | null>(positive(initialAmount) ? initialAmount : null);
  const [monthlyIncome, setMonthlyIncome] = useState<number | null>(positive(initialIncome) ? initialIncome : null);
  const [termMonths, setTermMonths] = useState<number>(DEFAULT_TERM);
  const [interestRate, setInterestRate] = useState<number>(DEFAULT_RATE);
  // Start from the case's own installment; any change to the loan (amount, term, rate, preset) switches to the amortization formula.
  const [useOriginalAnnuity, setUseOriginalAnnuity] = useState<boolean>(positive(initialAnnuity));
  // DI-02 I01: other monthly debt is unknown by default; unknown is sent as 0 only to compute the loan-only DSR, never shown as a total.
  const [existingDebt, setExistingDebt] = useState<number | null>(null);
  const [simulatedDebtKnown, setSimulatedDebtKnown] = useState<boolean>(false);
  const [copied, setCopied] = useState<boolean>(false);

  const [result, setResult] = useState<DSRSimulationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const missingSource = !positive(initialAmount) || !positive(initialIncome);
  const isFormValid = positive(creditAmount) && positive(monthlyIncome);
  const amountMax = Math.max(300000, Math.ceil(((initialAmount ?? 0) * 2) / 500) * 500);
  const incomeMax = Math.max(150000, Math.ceil(((initialIncome ?? 0) * 2) / 500) * 500);

  const presets = [
    { name: 'Vay Tiền Mặt Chuẩn', rate: 0.18, term: 24, desc: '18%/năm · 24T' },
    { name: 'Ưu Đãi Khách Thân Thiết', rate: 0.14, term: 36, desc: '14%/năm · 36T' },
    { name: 'Vay Nhanh Rủi Ro Cao', rate: 0.24, term: 12, desc: '24%/năm · 12T' },
  ];

  const changeLoan = (fn: () => void) => {
    fn();
    setUseOriginalAnnuity(false);
  };

  const restoreOriginal = () => {
    setCreditAmount(positive(initialAmount) ? initialAmount : null);
    setMonthlyIncome(positive(initialIncome) ? initialIncome : null);
    setTermMonths(DEFAULT_TERM);
    setInterestRate(DEFAULT_RATE);
    setUseOriginalAnnuity(positive(initialAnnuity));
    setExistingDebt(null);
    setResult(null);
    setError(null);
    setCopied(false);
  };

  const runSimulation = async () => {
    if (!positive(creditAmount) || !positive(monthlyIncome)) return;
    setError(null);
    try {
      const res = await simulateDSR({
        case_id: caseId,
        requested_credit_amount: creditAmount,
        term_months: termMonths,
        annual_interest_rate: interestRate,
        verified_monthly_income: monthlyIncome,
        existing_monthly_debt: existingDebt ?? 0,
        requested_annuity: useOriginalAnnuity && positive(initialAnnuity) ? initialAnnuity : null,
      });
      setResult(res);
      setSimulatedDebtKnown(existingDebt !== null);
      setCopied(false);
    } catch (err: any) {
      setError(err.message || 'Lỗi khi giả lập kịch bản');
    }
  };

  const { execute: handleSimulate, isSubmitting: loading } = useAsyncActionLock(runSimulation);

  return (
    <div className="verdelo-card p-5">
      <div className="flex items-center justify-between gap-2 mb-4">
        <div className="flex items-center gap-2">
          <Sliders className="w-5 h-5 text-emerald-400" />
          <h3 className="font-semibold text-sm text-[#eef4ee]">Mô phỏng điều chỉnh khoản vay và DSR</h3>
        </div>
        <button
          type="button"
          onClick={restoreOriginal}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-[#dcffec15] text-[11px] text-[#d7e2da] hover:border-emerald-500/40 cursor-pointer focus-ring"
        >
          <RotateCcw className="w-3.5 h-3.5" /> Khôi phục gốc
        </button>
      </div>

      {missingSource && (
        <div className="mb-4 p-3 rounded-xl bg-amber-950/40 border border-amber-500/30 text-amber-200 text-xs flex items-center gap-2" role="alert">
          <AlertCircle className="w-4 h-4 text-amber-400 shrink-0" />
          <span>Hồ sơ thiếu dữ liệu gốc (số tiền vay / thu nhập), vui lòng nhập giá trị giả định để mô phỏng.</span>
        </div>
      )}

      {/* Installment mode */}
      <div className="mb-4 p-3 rounded-xl bg-[#0c1210]/60 border border-[#dcffec10] text-xs text-[#d7e2da]" aria-live="polite">
        {useOriginalAnnuity && positive(initialAnnuity) ? (
          <span>
            Đang dùng <strong className="text-emerald-300">trả góp gốc của hồ sơ</strong>: {formatOriginalAmount(initialAnnuity)}/tháng. Chỉnh số
            tiền vay, kỳ hạn, lãi suất hoặc chọn gói mẫu để tính lại trả góp theo công thức niên kim.
          </span>
        ) : (
          <span>
            Trả góp tính theo công thức niên kim với <strong>{termMonths} tháng</strong> và lãi suất giả định{' '}
            <strong>{(interestRate * 100).toFixed(1)}%/năm</strong>.
          </span>
        )}
      </div>

      {/* Presets */}
      <div className="mb-4">
        <span className="text-[11px] font-semibold text-[#8a9d91] uppercase tracking-wider block mb-2">Gói vay mẫu</span>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
          {presets.map((p) => {
            const isSelected = !useOriginalAnnuity && interestRate === p.rate && termMonths === p.term;
            return (
              <button
                key={p.name}
                type="button"
                aria-pressed={isSelected}
                onClick={() => changeLoan(() => { setInterestRate(p.rate); setTermMonths(p.term); })}
                className={`p-2.5 rounded-xl text-left border transition-all cursor-pointer ${
                  isSelected
                    ? 'bg-emerald-500/20 border-emerald-400 text-emerald-300'
                    : 'bg-[#0c1210]/60 border-[#dcffec10] text-[#d7e2da] hover:border-[#dcffec25]'
                }`}
              >
                <div className="text-xs font-bold leading-tight">{p.name}</div>
                <div className="text-[10px] text-[#8a9d91] mt-0.5 font-mono">{p.desc}</div>
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mb-4">
        <AmountField label="Số tiền vay đề xuất" value={creditAmount} max={amountMax} onChange={(v) => changeLoan(() => setCreditAmount(v))} />
        <AmountField label="Thu nhập hàng tháng (khai báo)" value={monthlyIncome} max={incomeMax} onChange={setMonthlyIncome} />

        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-[#8a9d91]">Kỳ hạn vay:</span>
            <span className="font-mono font-bold text-emerald-400">{termMonths} tháng</span>
          </div>
          <input
            type="range"
            min="6"
            max="60"
            step="6"
            value={termMonths}
            aria-label="Kỳ hạn vay (tháng)"
            onChange={(e) => changeLoan(() => setTermMonths(parseInt(e.target.value, 10)))}
            className="w-full accent-emerald-400 cursor-pointer"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-[#8a9d91]">Lãi suất năm (giả định):</span>
            <span className="font-mono font-bold text-amber-300">{(interestRate * 100).toFixed(1)}% / năm</span>
          </div>
          <input
            type="range"
            min="0.08"
            max="0.36"
            step="0.01"
            value={interestRate}
            aria-label="Lãi suất năm"
            onChange={(e) => changeLoan(() => setInterestRate(parseFloat(e.target.value)))}
            className="w-full accent-amber-400 cursor-pointer"
          />
        </div>
      </div>

      <div className="mb-4 p-3 rounded-xl bg-[#0c1210]/60 border border-[#dcffec10] text-xs text-[#d7e2da] flex flex-wrap items-center gap-3">
        <span className="text-[#8a9d91]">Nghĩa vụ nợ khác hàng tháng:</span>
        <label className="flex items-center gap-1.5">
          <input type="radio" name="whatif-debt" checked={existingDebt === null} onChange={() => setExistingDebt(null)} className="accent-emerald-500" />
          Chưa biết
        </label>
        <label className="flex items-center gap-1.5">
          <input type="radio" name="whatif-debt" checked={existingDebt !== null} onChange={() => setExistingDebt(0)} className="accent-emerald-500" />
          Nhập giá trị
        </label>
        {existingDebt !== null && (
          <input
            type="number"
            min="0"
            step="any"
            aria-label="Nghĩa vụ nợ khác hàng tháng"
            value={existingDebt}
            onChange={(e) => setExistingDebt(Math.max(0, parseFloat(e.target.value) || 0))}
            className="w-32 bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-2 py-1 rounded-lg text-xs font-mono text-right focus:outline-none focus:border-emerald-500/50"
          />
        )}
      </div>

      {!isFormValid && !missingSource && (
        <div className="mb-4 p-3 rounded-xl bg-rose-950/40 border border-rose-500/30 text-rose-300 text-xs flex items-center gap-2" role="alert">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>Số tiền vay và thu nhập mô phỏng phải lớn hơn 0.</span>
        </div>
      )}

      <button
        type="button"
        onClick={() => handleSimulate()}
        disabled={loading || !isFormValid}
        aria-busy={loading}
        className="w-full py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-700 hover:from-emerald-500 hover:to-teal-600 text-white font-bold text-sm flex items-center justify-center gap-2 shadow-lg shadow-emerald-950/50 transition-all disabled:opacity-50 disabled:pointer-events-none cursor-pointer focus-ring"
      >
        <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
        {loading ? 'Đang tính toán mô phỏng...' : 'Kích hoạt mô phỏng kịch bản DSR'}
      </button>

      {error && <div className="mt-3 p-2.5 rounded-lg bg-rose-950/60 text-rose-300 text-xs border border-rose-500/30" role="alert">{error}</div>}

      {result && (
        <div className="mt-4 p-4 rounded-xl bg-[#0c1210] border border-emerald-500/30 animate-in fade-in duration-300">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3 pb-2 border-b border-[#dcffec10]">
            <div className="flex items-center gap-2 text-emerald-400 text-xs font-bold uppercase">
              <Sparkles className="w-4 h-4" /> Kết quả sau điều chỉnh
            </div>
            <span
              className={`px-2 py-0.5 rounded text-[10px] font-bold whitespace-nowrap ${
                result.dsr_status === 'SAFE'
                  ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                  : result.dsr_status === 'CAUTION'
                  ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                  : 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
              }`}
            >
              {DSR_BAND_LABEL[result.dsr_status] ?? result.dsr_status} ({simulatedDebtKnown ? 'DSR tổng' : 'DSR khoản vay'} {result.simulated_dsr}%)
            </span>
          </div>
          {!simulatedDebtKnown && (
            <p role="note" className="mb-3 text-[11px] text-amber-300">
              DSR {result.simulated_dsr}% chỉ gồm trả góp của khoản vay mô phỏng. {DSR_TOTAL_UNKNOWN_VI}
            </p>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center mb-3">
            <div className="p-2 rounded-lg bg-[#131b17]">
              <div className="text-[10px] text-[#8a9d91]">Trả góp mô phỏng</div>
              <div className="text-xs font-bold text-emerald-400 mt-0.5 font-mono">{formatOriginalAmount(result.simulated_annuity)}</div>
            </div>
            <div className="p-2 rounded-lg bg-[#131b17]">
              <div className="text-[10px] text-[#8a9d91]">{simulatedDebtKnown ? 'DSR tổng mô phỏng' : 'DSR khoản vay mô phỏng'}</div>
              <div className="text-xs font-bold text-amber-300 mt-0.5 font-mono">{result.simulated_dsr}%</div>
            </div>
            <div className="p-2 rounded-lg bg-[#131b17]">
              <div className="text-[10px] text-[#8a9d91]">Điểm nội bộ mô phỏng</div>
              <div className="text-xs font-bold text-emerald-300 mt-0.5 font-mono">
                {result.simulated_score}{' '}
                <span className="text-[10px] text-emerald-400">({result.score_delta >= 0 ? `+${result.score_delta}` : result.score_delta})</span>
              </div>
            </div>
            <div className="p-2 rounded-lg bg-[#131b17]">
              <div className="text-[10px] text-[#8a9d91]">Khuyến nghị mô phỏng</div>
              <div className="text-xs font-bold text-emerald-400 mt-0.5">{enumLabel(REC_LABEL, result.simulated_recommendation)}</div>
            </div>
          </div>

          <p className="text-xs text-[#d7e2da] leading-relaxed bg-[#131b17] p-2.5 rounded-lg border border-[#dcffec08]">{result.summary_vi}</p>

          {onUseAsProposal && (
            <div className="mt-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <p className="text-[11px] text-[#8a9d91]">
                Kết quả mô phỏng không phải quyết định. Chỉ khi bạn chọn, kịch bản được chép vào phương án đề xuất; máy chủ tính lại khi lưu.
              </p>
              <button
                type="button"
                disabled={useOriginalAnnuity || !positive(creditAmount)}
                title={useOriginalAnnuity ? 'Chọn kỳ hạn và lãi suất trước khi dùng làm phương án' : undefined}
                onClick={() => {
                  if (!positive(creditAmount)) return;
                  onUseAsProposal({ amount: creditAmount, term_months: termMonths, annual_rate_assumed: interestRate, existing_monthly_debt: existingDebt });
                  setCopied(true);
                }}
                className="px-3 py-1.5 rounded-lg border border-emerald-500/40 text-emerald-300 text-[11px] font-semibold hover:border-emerald-400 disabled:opacity-50 disabled:pointer-events-none cursor-pointer focus-ring"
              >
                Dùng làm phương án đề xuất
              </button>
            </div>
          )}
          {copied && <p role="status" className="mt-2 text-[11px] text-emerald-300">Đã chép kịch bản vào phương án đề xuất (chưa gửi).</p>}
        </div>
      )}
    </div>
  );
};
