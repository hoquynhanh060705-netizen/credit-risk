import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React from 'react';
import type { GlobalFeatureGainItem } from '../types';

interface GlobalFeatureImportanceChartProps {
  features?: GlobalFeatureGainItem[];
}

export const GlobalFeatureImportanceChart: React.FC<GlobalFeatureImportanceChartProps> = ({ features }) => {
  if (!features || features.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-slate-400">
        Dữ liệu chưa khả dụng
      </div>
    );
  }

  const domainColorMap: Record<string, { bg: string; text: string; border: string; name: string }> = {
    D01: { bg: 'bg-blue-500/20', text: 'text-blue-300', border: 'border-blue-500/30', name: 'Khoản Vay Cũ' },
    D02: { bg: 'bg-amber-500/20', text: 'text-amber-300', border: 'border-amber-500/30', name: 'Tra Cứu bureau' },
    D03: { bg: 'bg-purple-500/20', text: 'text-purple-300', border: 'border-purple-500/30', name: 'Nhân Khẩu' },
    D05: { bg: 'bg-cyan-500/20', text: 'text-cyan-300', border: 'border-cyan-500/30', name: 'Dư Nợ bureau' },
    D07: { bg: 'bg-rose-500/20', text: 'text-rose-300', border: 'border-rose-500/30', name: 'Chống Gian Lận' },
    D08: { bg: 'bg-emerald-500/20', text: 'text-emerald-300', border: 'border-emerald-500/30', name: 'Thanh Khoản & Thuế' },
    D09: { bg: 'bg-indigo-500/20', text: 'text-indigo-300', border: 'border-indigo-500/30', name: 'Chỉ Số Tài Chính' },
    GEN: { bg: 'bg-slate-500/20', text: 'text-slate-300', border: 'border-slate-500/30', name: 'Chung' },
  };

  const maxGain = Math.max(...features.map((f) => f.gain), 1);

  return (
    <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-6 backdrop-blur-xl shadow-xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-purple-400 shadow-[0_0_8px_rgba(192,132,252,0.8)]" />
            <h3 className="text-base font-semibold text-white tracking-wide">
              Top 12 Đặc Trưng Quyết Định Mô Hình Theo 9 Miền Nghiệp Vụ
            </h3>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30">
              Global Feature Gain
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Mức độ đóng góp thông tin (Total Gain) và số lượt phân nhánh (Splits) trong cấu trúc cây của mô hình {SERVING_MODEL_LABEL}.
          </p>
        </div>
      </div>

      {/* Feature List */}
      <div className="space-y-3">
        {features.map((f, idx) => {
          const domainMeta = domainColorMap[f.domain_code] || domainColorMap.GEN;
          const widthPct = (f.gain / maxGain) * 100;

          return (
            <div
              key={f.feature_name}
              className="p-3 rounded-xl border border-white/5 bg-slate-800/30 hover:bg-slate-800/60 transition-colors"
            >
              {/* name column shrinks (min-w-0) and wraps by word; the numbers keep their own column and never wrap */}
              <div className="flex items-start justify-between gap-3 mb-1.5">
                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline gap-2">
                    <span className="shrink-0 text-xs font-mono font-bold text-slate-500">#{idx + 1}</span>
                    <span className="text-sm font-medium text-slate-200">{f.display_name_vi}</span>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-1.5 pl-6">
                    <span className="text-[11px] font-mono text-slate-400 break-all">{f.feature_name}</span>
                    <span
                      className={`text-[10px] font-mono px-2 py-0.5 rounded-full border whitespace-nowrap ${domainMeta.bg} ${domainMeta.text} ${domainMeta.border}`}
                    >
                      {f.domain_code} · {domainMeta.name}
                    </span>
                  </div>
                </div>
                <div className="shrink-0 text-right text-xs font-mono whitespace-nowrap leading-5">
                  <div className="text-purple-300 font-bold">Gain: {f.gain.toLocaleString('vi-VN', { maximumFractionDigits: 0 })}</div>
                  <div className="text-slate-400">
                    Splits: <strong className="text-white">{f.split_count}</strong>
                  </div>
                </div>
              </div>

              {/* Gain Progress Bar */}
              <div className="h-2 rounded-full bg-slate-950 overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-purple-500 via-indigo-500 to-cyan-400 transition-all duration-500"
                  style={{ width: `${widthPct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-5 p-3.5 rounded-xl border border-purple-500/20 bg-purple-500/5 text-xs text-slate-300 flex items-start gap-2.5">
        <svg className="w-4 h-4 text-purple-400 mt-0.5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
        </svg>
        <div>
          <span className="font-semibold text-purple-300">Tính đa dạng của 9 miền Gold Wave 4:</span> Khác với Champion A chủ yếu phụ thuộc vào biến nhân khẩu đơn lẻ, {SERVING_MODEL_LABEL} lấy tín hiệu từ nhiều miền, lớn nhất là:{' '}
          <strong className="text-white">D05 (Bureau nguồn A)</strong>, <strong className="text-white">D03 (Hồ sơ khai báo)</strong>, và{' '}
          <strong className="text-white">D07 (Thông tin đơn vay)</strong>.
        </div>
      </div>
    </div>
  );
};
