import React from 'react';
import type { RiskAnalyticsBucket } from '../types';

interface BureauVelocityChartProps {
  data?: RiskAnalyticsBucket[];
}

export const BureauVelocityChart: React.FC<BureauVelocityChartProps> = ({ data }) => {
  const queryRangeLabel = (label: string) => {
    if (label.startsWith('0 lượt')) return '0 lượt tra cứu';
    if (label.startsWith('1 - 2 lượt') || label.startsWith('1-2 lượt') || label.startsWith('1–2 lượt')) return '1–2 lượt tra cứu';
    if (label.startsWith('3 - 5 lượt') || label.startsWith('3-5 lượt') || label.startsWith('3–5 lượt')) return '3–5 lượt tra cứu';
    if (label.startsWith('Trên 5 lượt')) return 'Trên 5 lượt tra cứu';
    return label;
  };

  if (!data || data.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-slate-400">
        Đang tải dữ liệu số lượt tra cứu tín dụng và nợ quá hạn...
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-6 backdrop-blur-xl shadow-xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
        <div>
          <div className="flex items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.8)]" />
            <h3 className="text-base font-semibold text-white tracking-wide">
              Số lượt tra cứu thông tin tín dụng trong 30 ngày
            </h3>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
              Số lượt tra cứu · nợ quá hạn · kết quả quan sát
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Tỷ lệ nợ xấu ghi nhận trong dữ liệu lịch sử theo từng nhóm số lượt tra cứu; chỉ mô tả các nhóm, không xác định nguyên nhân.
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-mono">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" />
            <span className="text-slate-300">Nợ Xấu Thực Tế</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-indigo-400" />
            <span className="text-slate-300">Tỷ lệ có nợ quá hạn trong lịch sử tín dụng</span>
          </div>
        </div>
      </div>

      {/* Grid of 4 Velocity Buckets */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {data.map((b, idx) => {
          const isSpike = b.actual_default_pct > 10.0;
          return (
            <div
              key={idx}
              className={`p-4 rounded-xl border transition-all duration-200 relative overflow-hidden flex flex-col justify-between ${
                isSpike
                  ? 'border-rose-500/40 bg-rose-950/20 shadow-[0_0_15px_rgba(244,63,94,0.15)]'
                  : 'border-white/5 bg-slate-800/40 hover:bg-slate-800/60'
              }`}
            >
              <div>
                <span className="text-xs font-mono font-medium text-slate-300 block mb-1">
                  {queryRangeLabel(b.bucket_label)}
                </span>
                <span className="text-[11px] font-mono text-slate-400 block mb-3">
                  {b.count.toLocaleString('vi-VN')} hồ sơ ({b.percentage}%)
                </span>

                <div className="space-y-3">
                  {/* Default Rate Highlight */}
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-slate-400">Nợ xấu thực tế</span>
                      <span
                        className={`font-mono font-bold ${
                          b.actual_default_pct > 8.0 ? 'text-rose-400 text-sm' : 'text-slate-200'
                        }`}
                      >
                        {b.actual_default_pct.toFixed(2)}%
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-950 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${
                          b.actual_default_pct > 8.0
                            ? 'bg-gradient-to-r from-amber-500 to-rose-500'
                            : 'bg-emerald-500'
                        }`}
                        style={{ width: `${Math.min(100, (b.actual_default_pct / 15.0) * 100)}%` }}
                      />
                    </div>
                  </div>

                  {/* Overdue Share */}
                  {b.secondary_metric_pct !== undefined && b.secondary_metric_pct !== null && (
                    <div>
                      <div className="flex justify-between text-[11px] text-slate-400 mb-1">
                        <span>Tỷ lệ có nợ quá hạn trong lịch sử tín dụng</span>
                        <span className="font-mono text-indigo-300 font-semibold">
                          {b.secondary_metric_pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 rounded-full bg-slate-950 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-indigo-500 transition-all duration-500"
                          style={{ width: `${Math.min(100, (b.secondary_metric_pct / 10.0) * 100)}%` }}
                        />
                      </div>
                    </div>
                  )}
                </div>
              </div>

              <div className="mt-4 pt-3 border-t border-white/5 flex items-center justify-between text-[11px] font-mono text-slate-400">
                <span>Xác suất vỡ nợ dự báo:</span>
                <span className="text-cyan-300 font-semibold">{b.predicted_pd_pct.toFixed(2)}%</span>
              </div>
            </div>
          );
        })}
      </div>

    </div>
  );
};
