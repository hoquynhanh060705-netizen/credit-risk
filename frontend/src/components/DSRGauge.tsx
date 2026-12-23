import React from 'react';
import { Gauge, ShieldCheck, AlertTriangle, AlertOctagon } from 'lucide-react';
import { formatOriginalAmount } from '../utils/currency';

interface DSRGaugeProps {
  dsr: number | null;
  annuity: number | null;
  primaryIncome: number | null;
}

export const DSRGauge: React.FC<DSRGaugeProps> = ({ dsr, annuity, primaryIncome }) => {
  const dsrValue = dsr !== null ? dsr : 0;
  const clampedDsr = Math.min(Math.max(dsrValue, 0), 100);

  // Status & Color calculation
  let statusText = 'DSR khoản vay: trong ngưỡng tham khảo';
  let statusDesc = 'DSR ở mức tham khảo thấp (≤ 40%); cần chuyên viên đánh giá.';
  let badgeColor = 'bg-emerald-950/60 text-[#8ee9b7] border-emerald-500/30';
  let barColor = 'bg-[#8ee9b7]';
  let StatusIcon = ShieldCheck;

  if (dsrValue > 60) {
    statusText = 'VƯỢT TRẦN NGUY CƠ';
    statusDesc = 'DSR vượt ngưỡng tham khảo 60%; cần chuyên viên đánh giá.';
    badgeColor = 'bg-rose-950/60 text-rose-300 border-rose-500/40';
    barColor = 'bg-rose-500';
    StatusIcon = AlertOctagon;
  } else if (dsrValue > 40) {
    statusText = 'VÙNG THẬN TRỌNG';
    statusDesc = 'Áp lực trả nợ ở mức trung bình cao (40% - 60%), cần thẩm định viên xem xét chi phí sinh hoạt.';
    badgeColor = 'bg-amber-950/60 text-[#f2c770] border-amber-500/30';
    barColor = 'bg-[#f2c770]';
    StatusIcon = AlertTriangle;
  }

  // Disposable income calculation
  const disposableIncome =
    primaryIncome !== null && annuity !== null ? Math.max(primaryIncome - annuity, 0) : null;

  return (
    <div className="verdelo-card p-5">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <Gauge className="w-5 h-5 text-emerald-400" />
          <h3 className="font-semibold text-sm text-[#eef4ee]">DSR tham khảo (ngưỡng minh họa 40%/60%)</h3>
        </div>
        <span className={`px-2.5 py-1 rounded-lg text-xs font-bold border flex items-center gap-1.5 ${badgeColor}`}>
          <StatusIcon className="w-3.5 h-3.5" />
          {statusText}
        </span>
      </div>

      {/* Progress Bar & Markers */}
      <div className="space-y-2 my-4">
        <div className="flex justify-between items-baseline text-xs">
          <span className="text-[#8a9d91]">Tỷ lệ Gánh nặng Nợ hiện tại:</span>
          <span className="font-mono font-extrabold text-2xl text-[#eef4ee]">
            {dsr !== null ? `${dsr.toFixed(1)}%` : 'N/A'}
          </span>
        </div>

        {/* Multi-segmented gauge bar */}
        <div className="relative h-3 w-full bg-[#101713] rounded-full overflow-hidden border border-[#dcffec15]">
          {/* 40% Safe zone marker */}
          <div className="absolute left-[40%] top-0 bottom-0 w-0.5 bg-[#8a9d91]/50 z-10"></div>
          {/* 60% Critical ceiling marker */}
          <div className="absolute left-[60%] top-0 bottom-0 w-0.5 bg-rose-500 z-10"></div>

          {/* Filled bar */}
          <div
            className={`h-full transition-all duration-500 rounded-full ${barColor}`}
            style={{ width: `${clampedDsr}%` }}
          ></div>
        </div>

        {/* Markers Labels */}
        <div className="flex justify-between text-[10px] text-[#8a9d91] font-mono px-0.5">
          <span>0%</span>
          <span className="text-emerald-400">40% (tham khảo)</span>
          <span className="text-rose-400">60% (tham khảo)</span>
          <span>100%</span>
        </div>
      </div>

      <p className="text-xs text-[#d7e2da] leading-relaxed mb-4">{statusDesc}</p>

      {/* Financial Capacity Breakdown */}
      <div className="grid grid-cols-3 gap-2.5 pt-3 border-t border-[#dcffec10] text-center font-mono">
        <div className="p-2.5 rounded-xl bg-[#0c1210]/60 border border-[#dcffec08]">
          <div className="text-[10px] text-[#8a9d91] uppercase">Thu Nhập Hàng Tháng</div>
          <div className="text-sm font-bold text-[#eef4ee] mt-0.5">
            {formatOriginalAmount(primaryIncome)}
          </div>
        </div>
        <div className="p-2.5 rounded-xl bg-[#0c1210]/60 border border-[#dcffec08]">
          <div className="text-[10px] text-[#8a9d91] uppercase">Trả Góp Niên Kim</div>
          <div className="text-sm font-bold text-amber-300 mt-0.5">
            {formatOriginalAmount(annuity)}
          </div>
        </div>
        <div className="p-2.5 rounded-xl bg-[#0c1210]/60 border border-[#dcffec08]">
          <div className="text-[10px] text-[#8a9d91] uppercase">Thu Nhập Khả Dụng</div>
          <div className="text-sm font-bold text-emerald-400 mt-0.5">
            {formatOriginalAmount(disposableIncome)}
          </div>
        </div>
      </div>
    </div>
  );
};
