import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React from 'react';
import type { MonthlyCohortMetric } from '../types';

interface MonthlyCohortAUCChartProps {
  cohorts?: MonthlyCohortMetric[];
}

export const MonthlyCohortAUCChart: React.FC<MonthlyCohortAUCChartProps> = ({ cohorts }) => {
  if (!cohorts || cohorts.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-slate-400">
        Dữ liệu chưa khả dụng
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-6 backdrop-blur-xl shadow-xl">
      <div className="flex flex-col gap-3 mb-6">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-blue-400 shadow-[0_0_8px_rgba(96,165,250,0.8)]" />
            <h3 className="text-base font-semibold text-white tracking-wide">
              Khả năng phân biệt rủi ro và tỷ lệ nhãn mục tiêu theo tháng
            </h3>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-500/20 text-blue-300 border border-blue-500/30">
              Hồ sơ lịch sử dùng để kiểm tra mô hình
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            ROC-AUC đo khả năng phân biệt rủi ro. Các giá trị theo tháng lấy từ báo cáo kiểm tra theo cách chia dữ liệu A; không chứng minh hiệu quả vận hành.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs font-mono">
          <div className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-blue-400" />
            <span className="text-slate-300">Champion A</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            <span className="text-emerald-300 font-semibold">{SERVING_MODEL_LABEL}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            <span className="text-amber-300 font-semibold">Nợ Xấu Thực Tế</span>
          </div>
        </div>
      </div>

      {/* Cohort Cards */}
      {/* the panel sits in a half-width column: two cards per row keep numbers inside the card */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {cohorts.map((c) => {
          return (
            <div
              key={c.month}
              className="p-4 rounded-xl border border-white/5 bg-slate-800/40 hover:bg-slate-800/60 transition-all duration-200"
            >
              <div className="flex flex-wrap items-center justify-between gap-1.5 mb-2">
                <span className="text-sm font-mono font-bold text-white whitespace-nowrap">Tháng {c.month}</span>
                <span className="whitespace-nowrap text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                  +{c.auc_delta.toFixed(4)} AUC
                </span>
              </div>

              <div className="text-[11px] font-mono text-slate-400 mb-3">
                {c.rows.toLocaleString('vi-VN')} hồ sơ • {c.defaults.toLocaleString('vi-VN')} nợ xấu
              </div>

              <div className="space-y-2.5 pt-2 border-t border-white/5">
                {/* Challenger AUC */}
                <div>
                  <div className="flex justify-between gap-2 text-xs mb-1">
                    <span className="text-emerald-300 font-medium">{SERVING_MODEL_LABEL}</span>
                    <span className="font-mono font-bold text-emerald-400 whitespace-nowrap">{c.auc_challenger.toFixed(4)}</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-950 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-emerald-500"
                      style={{ width: `${(c.auc_challenger / 0.85) * 100}%` }}
                    />
                  </div>
                </div>

                {/* Champion AUC */}
                <div>
                  <div className="flex justify-between gap-2 text-xs mb-1">
                    <span className="text-slate-400">Champion A</span>
                    <span className="font-mono text-slate-300 whitespace-nowrap">{c.auc_champion.toFixed(4)}</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-950 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-blue-400/60"
                      style={{ width: `${(c.auc_champion / 0.85) * 100}%` }}
                    />
                  </div>
                </div>

                {/* Actual Default Rate */}
                <div className="pt-2 flex items-center justify-between gap-2 text-xs">
                  <span className="text-slate-400">Tỷ lệ nợ xấu thực tế:</span>
                  <span className="text-amber-400 font-bold font-mono whitespace-nowrap">{c.default_rate_pct.toFixed(2)}%</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-5 p-3.5 rounded-xl border border-blue-500/20 bg-blue-500/5 text-xs text-slate-300 flex items-start gap-2.5">
        <svg className="w-4 h-4 text-blue-400 mt-0.5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
        <div>
          <span className="font-semibold text-blue-300">Chênh lệch ROC-AUC theo tháng:</span>{' '}
          <strong className="text-white">{Math.min(...cohorts.map(c => c.auc_delta)).toFixed(4)} đến {Math.max(...cohorts.map(c => c.auc_delta)).toFixed(4)}</strong> trên {cohorts.length} tháng có dữ liệu.
        </div>
      </div>
    </div>
  );
};
