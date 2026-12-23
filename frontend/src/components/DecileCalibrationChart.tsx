import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState } from 'react';
import type { DecileCalibrationPoint } from '../types';

interface DecileCalibrationChartProps {
  data?: DecileCalibrationPoint[];
}

export const DecileCalibrationChart: React.FC<DecileCalibrationChartProps> = ({ data }) => {
  const [activeDecile, setActiveDecile] = useState<number | null>(null);

  if (!data || data.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-slate-400">
        Dữ liệu chưa khả dụng
      </div>
    );
  }

  // Dimensions for SVG canvas
  const svgWidth = 800;
  const svgHeight = 280;
  const padding = { top: 30, right: 30, bottom: 40, left: 50 };
  const chartWidth = svgWidth - padding.left - padding.right;
  const chartHeight = svgHeight - padding.top - padding.bottom;

  const maxVal = 20.0; // Max percentage for Y-axis (Actual D10 is 16.15%)
  const getY = (val: number) => padding.top + chartHeight - (val / maxVal) * chartHeight;
  const getX = (idx: number) => padding.left + (idx / (data.length - 1)) * chartWidth;

  // Build SVG path strings
  const championPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${getX(i)} ${getY(d.champion_pd_pct)}`)
    .join(' ');

  const challengerPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${getX(i)} ${getY(d.challenger_pd_pct)}`)
    .join(' ');

  const actualPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${getX(i)} ${getY(d.actual_default_pct)}`)
    .join(' ');

  const activePoint = activeDecile !== null ? data.find((d) => d.decile === activeDecile) : null;

  return (
    <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-6 backdrop-blur-xl shadow-xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.8)]" />
            <h3 className="text-base font-semibold text-white tracking-wide">
              Đường Cong Hiệu Chuẩn & Bắt Nợ Xấu 10 Phân Vị
            </h3>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
              10-Decile Lift & Calibration
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            So sánh độ khớp phân tầng rủi ro giữa Champion A, {SERVING_MODEL_LABEL} và Nợ Xấu Thực Tế qua 10 phân vị (D1 → D10).
          </p>
        </div>

        {/* Legend */}
        <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
          <div className="flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-blue-400 border-b border-dashed border-blue-300" />
            <span className="text-slate-300">Champion A</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-1 w-4 bg-emerald-400 rounded-full" />
            <span className="text-emerald-300 font-semibold">{SERVING_MODEL_LABEL}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="h-1 w-4 bg-amber-400 rounded-full" />
            <span className="text-amber-300 font-semibold">Thực Tế (y_true)</span>
          </div>
        </div>
      </div>

      {/* SVG Calibration Chart */}
      <div className="relative w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          className="w-full h-auto min-w-[650px] overflow-visible"
        >
          {/* Y Axis Grid Lines */}
          {[0, 5, 10, 15, 20].map((val) => {
            const y = getY(val);
            return (
              <g key={val}>
                <line
                  x1={padding.left}
                  y1={y}
                  x2={svgWidth - padding.right}
                  y2={y}
                  stroke="rgba(255,255,255,0.06)"
                  strokeDasharray="4 4"
                />
                <text
                  x={padding.left - 10}
                  y={y + 4}
                  textAnchor="end"
                  className="text-[10px] font-mono fill-slate-500"
                >
                  {val}%
                </text>
              </g>
            );
          })}

          {/* Decile Bad Capture Bars (Background) */}
          {data.map((d, i) => {
            const x = getX(i) - 14;
            const barH = (d.actual_defaults_count / 3700) * (chartHeight * 0.7);
            const y = padding.top + chartHeight - barH;
            const isHovered = activeDecile === d.decile;

            return (
              <g key={`bar-${d.decile}`}>
                <rect
                  x={x}
                  y={y}
                  width={28}
                  height={barH}
                  rx={4}
                  fill={isHovered ? 'rgba(245, 158, 11, 0.4)' : 'rgba(245, 158, 11, 0.15)'}
                  className="cursor-pointer transition-colors duration-200"
                  onMouseEnter={() => setActiveDecile(d.decile)}
                  onMouseLeave={() => setActiveDecile(null)}
                />
                <text
                  x={getX(i)}
                  y={svgHeight - 15}
                  textAnchor="middle"
                  className={`text-[11px] font-mono cursor-pointer transition-colors ${
                    isHovered ? 'fill-amber-400 font-bold' : 'fill-slate-400'
                  }`}
                  onMouseEnter={() => setActiveDecile(d.decile)}
                  onMouseLeave={() => setActiveDecile(null)}
                >
                  D{d.decile}
                </text>
              </g>
            );
          })}

          {/* Curves */}
          <path
            d={championPath}
            fill="none"
            stroke="#60a5fa"
            strokeWidth={2}
            strokeDasharray="5 5"
            strokeLinecap="round"
          />
          <path
            d={challengerPath}
            fill="none"
            stroke="#10b981"
            strokeWidth={3}
            strokeLinecap="round"
          />
          <path
            d={actualPath}
            fill="none"
            stroke="#f59e0b"
            strokeWidth={2.5}
            strokeLinecap="round"
          />

          {/* Points on Actual Path */}
          {data.map((d, i) => {
            const isHovered = activeDecile === d.decile;
            return (
              <g
                key={`dot-${d.decile}`}
                className="cursor-pointer"
                onMouseEnter={() => setActiveDecile(d.decile)}
                onMouseLeave={() => setActiveDecile(null)}
              >
                <circle
                  cx={getX(i)}
                  cy={getY(d.actual_default_pct)}
                  r={isHovered ? 6 : 4}
                  fill="#f59e0b"
                  stroke="#1e293b"
                  strokeWidth={2}
                  className="transition-all duration-200"
                />
                <circle
                  cx={getX(i)}
                  cy={getY(d.challenger_pd_pct)}
                  r={isHovered ? 5 : 3.5}
                  fill="#10b981"
                  stroke="#1e293b"
                  strokeWidth={2}
                  className="transition-all duration-200"
                />
              </g>
            );
          })}
        </svg>
      </div>

      {/* Interactive Tooltip Card */}
      {activePoint ? (
        <div className="mt-4 p-4 rounded-xl border border-amber-500/30 bg-amber-950/20 backdrop-blur-md flex flex-wrap items-center justify-between gap-4 animate-in fade-in">
          <div>
            <span className="text-xs font-mono font-bold text-amber-300 block">
              PHÂN VỊ D{activePoint.decile} ({activePoint.count.toLocaleString('vi-VN')} hồ sơ)
            </span>
            <span className="text-xs text-slate-300">
              Số ca nợ xấu thực tế tóm gọn:{' '}
              <strong className="text-white">{activePoint.actual_defaults_count.toLocaleString('vi-VN')} ca</strong>{' '}
              (Bắt nợ xấu lũy kế:{' '}
              <strong className="text-emerald-400">{activePoint.cumulative_bad_capture_pct}%</strong>)
            </span>
          </div>
          <div className="flex items-center gap-6 text-xs font-mono">
            <div>
              <span className="text-slate-400 block text-[10px]">CHAMPION A</span>
              <span className="text-blue-300 font-bold">{activePoint.champion_pd_pct.toFixed(2)}%</span>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px]">{SERVING_MODEL_LABEL}</span>
              <span className="text-emerald-300 font-bold text-sm">{activePoint.challenger_pd_pct.toFixed(2)}%</span>
            </div>
            <div>
              <span className="text-slate-400 block text-[10px]">THỰC TẾ</span>
              <span className="text-amber-400 font-bold text-sm">{activePoint.actual_default_pct.toFixed(2)}%</span>
            </div>
          </div>
        </div>
      ) : (
        <div className="mt-4 p-3 rounded-xl border border-white/5 bg-slate-800/30 text-xs text-slate-400 text-center font-mono">
          Di chuột vào các cột phân vị D1–D10 để xem chi tiết mức độ hiệu chuẩn và tỷ lệ nợ xấu bắt được.
        </div>
      )}

      {/* Lift Summary Callout */}
      <div className="mt-4 p-3.5 rounded-xl border border-cyan-500/20 bg-cyan-500/5 text-xs text-slate-300 flex items-start gap-2.5">
        <svg className="w-4 h-4 text-cyan-400 mt-0.5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
        </svg>
        <div>
          <span className="font-semibold text-cyan-300">Tỷ lệ nợ xấu theo phân vị:</span>{' '}
          <strong className="text-white">D1 {data[0].actual_default_pct.toFixed(2)}% · D{data.length} {data[data.length - 1].actual_default_pct.toFixed(2)}%</strong>.{' '}
          Hai phân vị cuối ghi nhận{' '}
          <strong className="text-amber-300">{data.slice(-2).reduce((sum, point) => sum + point.actual_defaults_count, 0).toLocaleString('vi-VN')}</strong> ca trên{' '}
          <strong className="text-white">{data.reduce((sum, point) => sum + point.actual_defaults_count, 0).toLocaleString('vi-VN')}</strong> ca trong dữ liệu phân vị.
        </div>
      </div>
    </div>
  );
};
