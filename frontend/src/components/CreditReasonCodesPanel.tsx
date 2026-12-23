import React from 'react';
import { ListChecks, TrendingUp, TrendingDown, ShieldAlert } from 'lucide-react';
import type { CreditReasonCode, DualTreeSHAPResponse } from '../types';

const HIGH_EXCLUDED_SHARE_PCT = 30;

const CodeRow: React.FC<{ c: CreditReasonCode; risk: boolean }> = ({ c, risk }) => (
  <li className="p-3 rounded-xl bg-[#0c1210]/40 border border-[#dcffec0a]">
    <div className="flex items-start justify-between gap-3 text-xs">
      <div className="min-w-0">
        <span className="font-semibold text-[#eef4ee]">{c.label_vi}</span>{' '}
        <span
          className={`ml-1 text-[10px] px-1.5 py-0.5 rounded border whitespace-nowrap ${
            c.kind === 'NO_RECORD' ? 'border-cyan-500/30 text-cyan-300' : 'border-emerald-500/20 text-emerald-300'
          }`}
        >
          {c.kind === 'NO_RECORD' ? 'Không có bản ghi / dữ liệu' : 'Hành vi tín dụng'}
        </span>
      </div>
      <span
        className={`font-mono font-bold shrink-0 ${risk ? 'text-rose-300' : 'text-emerald-300'}`}
        title="Tổng log-odds SHAP của nhóm (không phải % PD)"
      >
        {c.shap_sum > 0 ? '+' : ''}
        {c.shap_sum.toFixed(3)}
      </span>
    </div>
    {c.contributing_features_vi.length > 0 && (
      <p className="text-[11px] text-[#8a9d91] mt-1">
        Biến chính ({c.feature_count} biến trong nhóm): {c.contributing_features_vi.join(' · ')}
      </p>
    )}
  </li>
);

/** Layer 1: business reason codes without demographic / TIME_EXTINCT tax features, plus the excluded-share disclosure. */
export const CreditReasonCodesPanel: React.FC<{ shapData: DualTreeSHAPResponse; onOpenShap?: () => void }> = ({ shapData, onOpenShap }) => {
  const risk = shapData.reason_codes_risk ?? [];
  const protective = shapData.reason_codes_protective ?? [];
  const share = shapData.excluded_risk_share_pct ?? 0;
  const high = share >= HIGH_EXCLUDED_SHARE_PCT;

  return (
    <div className="verdelo-card p-5 space-y-4">
      <div className="flex items-center gap-2">
        <ListChecks className="w-5 h-5 text-emerald-400" />
        <h3 className="font-semibold text-sm text-[#eef4ee]">Mã lý do tín dụng (Lớp 1 — nghiệp vụ)</h3>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section aria-label="Nhóm lý do tăng rủi ro">
          <h4 className="text-xs font-semibold text-rose-300 flex items-center gap-1.5 mb-2">
            <TrendingUp className="w-3.5 h-3.5" /> Lý do tăng rủi ro
          </h4>
          {risk.length ? (
            <ul className="space-y-2">{risk.map((c) => <CodeRow key={c.code} c={c} risk />)}</ul>
          ) : (
            <p className="text-xs text-[#8a9d91]">Không có nhóm lý do tăng rủi ro.</p>
          )}
        </section>
        <section aria-label="Nhóm yếu tố giảm rủi ro">
          <h4 className="text-xs font-semibold text-emerald-300 flex items-center gap-1.5 mb-2">
            <TrendingDown className="w-3.5 h-3.5" /> Yếu tố giảm rủi ro
          </h4>
          {protective.length ? (
            <ul className="space-y-2">{protective.map((c) => <CodeRow key={c.code} c={c} risk={false} />)}</ul>
          ) : (
            <p className="text-xs text-[#8a9d91]">Không có nhóm yếu tố giảm rủi ro.</p>
          )}
        </section>
      </div>

      <div
        role="note"
        className={`p-3 rounded-xl border text-xs flex items-start gap-2 ${
          high ? 'bg-amber-950/40 border-amber-500/40 text-amber-200' : 'bg-[#0c1210]/40 border-[#dcffec15] text-[#d7e2da]'
        }`}
      >
        <ShieldAlert className={`w-4 h-4 shrink-0 mt-0.5 ${high ? 'text-amber-300' : 'text-emerald-400'}`} />
        <div>
          <p className="font-semibold">
            Tỷ trọng rủi ro từ biến bị loại khỏi mã lý do: <span className="font-mono">{share.toFixed(1)}%</span>
            {high && ' — cao, nên xem chi tiết kỹ thuật'}
          </p>
          <p className="mt-0.5">{shapData.reason_code_disclosure_vi}</p>
          {high && onOpenShap && (
            <button type="button" onClick={onOpenShap} className="mt-1.5 underline font-semibold cursor-pointer focus-ring rounded">
              Xem tab Chi tiết SHAP (kỹ thuật)
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
