import React from 'react';
import type { RiskAnalyticsBucket } from '../types';

interface LiquidityTierChartProps {
  data?: RiskAnalyticsBucket[];
}

// The badge number is the tier number in the label ("Tầng 3: ..."), and rows are listed Tầng 1 -> 4, so badge and name always agree.
const tierNo = (label: string): number | null => {
  const m = /Tầng\s*(\d+)/.exec(label);
  return m ? Number(m[1]) : null;
};

export const LiquidityTierChart: React.FC<LiquidityTierChartProps> = ({ data }) => {
  if (!data || data.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-slate-400">
        Đang tải dữ liệu đệm thanh khoản và thâm niên quan hệ tín dụng...
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-6 backdrop-blur-xl shadow-xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
        <div>
          <div className="flex items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]" />
            <h3 className="text-base font-semibold text-white tracking-wide">
              Đệm Thanh Khoản & Thâm Niên Quan Hệ Tín Dụng
            </h3>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
              Đệm thanh khoản · thâm niên · nhãn kết quả quan sát
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Đối chiếu tỷ lệ nhãn mục tiêu quan sát và xác suất vỡ nợ dự báo theo các nhóm đệm tài chính trong hồ sơ lịch sử.
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-mono">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-cyan-400" />
            <span className="text-slate-300">Xác suất dự báo</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-amber-400" />
            <span className="text-slate-300">Nợ Xấu Thực Tế</span>
          </div>
        </div>
      </div>

      <div className="space-y-4">
        {[...data].sort((a, b) => (tierNo(a.bucket_label) ?? 99) - (tierNo(b.bucket_label) ?? 99)).map((tier, idx) => {
          const maxVal = 6.0;
          const pdWidth = Math.min(100, (tier.predicted_pd_pct / maxVal) * 100);
          const actWidth = Math.min(100, (tier.actual_default_pct / maxVal) * 100);

          return (
            <div
              key={idx}
              className="group p-4 rounded-xl border border-white/5 bg-slate-800/40 hover:bg-slate-800/70 hover:border-emerald-500/30 transition-all duration-200"
            >
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-2.5">
                <div className="flex items-center gap-2.5">
                  <span className="flex items-center justify-center h-6 w-6 rounded-lg bg-white/5 font-mono text-xs font-semibold text-slate-300 border border-white/10">
                    {tierNo(tier.bucket_label) ?? idx + 1}
                  </span>
                  <span className="text-sm font-medium text-slate-200 group-hover:text-emerald-300 transition-colors">
                    {tier.bucket_label}
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs font-mono text-slate-400">
                    {tier.count.toLocaleString('vi-VN')} hồ sơ ({tier.percentage}%)
                  </span>
                </div>
              </div>

              {/* Progress Comparison Bars */}
              <div className="space-y-2 mt-3">
                {/* Challenger Predicted PD Bar */}
                <div className="flex items-center gap-3">
                  <span className="w-20 text-[11px] font-mono text-cyan-300 text-right">Xác suất dự báo</span>
                  <div className="flex-1 h-3 rounded-full bg-slate-950/60 overflow-hidden p-0.5 border border-white/5">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-blue-500 transition-all duration-500"
                      style={{ width: `${pdWidth}%` }}
                    />
                  </div>
                  <span className="w-14 text-xs font-mono font-semibold text-cyan-300 text-right">
                    {tier.predicted_pd_pct.toFixed(2)}%
                  </span>
                </div>

                {/* Actual Default Rate Bar */}
                <div className="flex items-center gap-3">
                  <span className="w-20 text-[11px] font-mono text-amber-300 text-right">Thực Tế</span>
                  <div className="flex-1 h-3 rounded-full bg-slate-950/60 overflow-hidden p-0.5 border border-white/5">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-amber-500 to-rose-500 transition-all duration-500"
                      style={{ width: `${actWidth}%` }}
                    />
                  </div>
                  <span className="w-14 text-xs font-mono font-semibold text-amber-300 text-right">
                    {tier.actual_default_pct.toFixed(2)}%
                  </span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

    </div>
  );
};
