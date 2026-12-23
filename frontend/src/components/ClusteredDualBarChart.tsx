import React, { useState } from 'react';
import { BarChart2 } from 'lucide-react';
import type { DualBarPeriod } from '../types';

interface ClusteredDualBarChartProps {
  data: DualBarPeriod[];
}

export const ClusteredDualBarChart: React.FC<ClusteredDualBarChartProps> = ({ data }) => {
  const [activeRange, setActiveRange] = useState<'month' | 'quarter' | 'year'>('month');
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  if (!data || data.length === 0) return null;

  const maxVal = Math.max(...data.map((d) => Math.max(d.inflow_disbursed, d.outflow_collections))) * 1.2;

  const totalInflow = data.reduce((acc, d) => acc + d.inflow_disbursed, 0);
  const totalOutflow = data.reduce((acc, d) => acc + d.outflow_collections, 0);
  const totalNet = totalInflow - totalOutflow;

  return (
    <div className="rounded-2xl bg-[#131b17] border border-[#dcffec15] p-5 shadow-xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-[#dcffec10] gap-3">
        <div>
          <div className="flex items-center gap-2">
            <BarChart2 className="w-5 h-5 text-emerald-400" />
            <h3 className="font-bold text-sm text-[#eef4ee]">Doanh số giải ngân và thu hồi nợ</h3>
          </div>
          <p className="text-xs text-[#8a9d91] mt-0.5">
            So sánh doanh số cấp tín dụng mới và dòng tiền thu hồi nợ theo từng kỳ
          </p>
          <p className="text-xs text-[#8a9d91] mt-0.5">Đơn vị mọi giá trị trên biểu đồ: tỷ đơn vị dữ liệu gốc (tiền tệ chưa xác định).</p>
        </div>

        {/* Aggregated KPI ribbon & Range pills */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 px-3 py-1 rounded-xl bg-[#0c1210] border border-[#dcffec10] text-xs font-mono">
            <span className="text-[#8a9d91]">Chênh lệch thu chi:</span>
            <strong className="text-emerald-400">+{totalNet.toLocaleString('vi-VN', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} tỷ đơn vị dữ liệu gốc</strong>
          </div>

          <div className="flex items-center p-0.5 rounded-xl bg-[#0c1210] border border-[#dcffec12] text-xs">
            <button
              onClick={() => setActiveRange('month')}
              className={`px-2.5 py-1 rounded-lg font-medium transition-all ${
                activeRange === 'month' ? 'bg-emerald-500/20 text-emerald-300 font-bold' : 'text-[#8a9d91] hover:text-[#eef4ee]'
              }`}
            >
              Tháng
            </button>
            <button
              onClick={() => setActiveRange('quarter')}
              className={`px-2.5 py-1 rounded-lg font-medium transition-all ${
                activeRange === 'quarter' ? 'bg-emerald-500/20 text-emerald-300 font-bold' : 'text-[#8a9d91] hover:text-[#eef4ee]'
              }`}
            >
              Quý
            </button>
            <button
              onClick={() => setActiveRange('year')}
              className={`px-2.5 py-1 rounded-lg font-medium transition-all ${
                activeRange === 'year' ? 'bg-emerald-500/20 text-emerald-300 font-bold' : 'text-[#8a9d91] hover:text-[#eef4ee]'
              }`}
            >
              Năm
            </button>
          </div>
        </div>
      </div>

      {/* Clustered Columns Canvas */}
      <div className="mt-6">
        <div className="h-56 flex items-end justify-between gap-4 px-2 sm:px-6 relative">
          {/* Horizontal background grid lines */}
          <div className="absolute inset-0 flex flex-col justify-between pointer-events-none opacity-20">
            <div className="border-b border-[#dcffec20] w-full" />
            <div className="border-b border-[#dcffec20] w-full" />
            <div className="border-b border-[#dcffec20] w-full" />
            <div className="border-b border-[#dcffec20] w-full" />
          </div>

          {data.map((item, idx) => {
            const inHeight = (item.inflow_disbursed / maxVal) * 100;
            const outHeight = (item.outflow_collections / maxVal) * 100;
            const isHovered = hoveredIdx === idx;

            return (
              <div
                key={item.period}
                className="flex-1 flex flex-col items-center h-full justify-end relative group cursor-pointer z-10"
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
              >
                {/* Tooltip */}
                {isHovered && (
                  <div className="absolute -top-16 p-2 rounded-xl bg-[#0c1210] border border-emerald-500/40 text-[11px] font-mono shadow-2xl z-30 pointer-events-none whitespace-nowrap">
                    <div className="font-bold text-[#eef4ee] mb-0.5">{item.period}</div>
                    <div className="text-emerald-400">Giải ngân: {item.inflow_disbursed.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc</div>
                    <div className="text-slate-400">Thu hồi: {item.outflow_collections.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc</div>
                    <div className="text-amber-300">Ròng: +{item.net_retained.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc</div>
                  </div>
                )}

                {/* Bars group */}
                <div className="w-full flex items-end justify-center gap-1.5 sm:gap-2.5 h-full pb-2">
                  {/* Inflow bar */}
                  <div className="w-4 sm:w-7 flex flex-col items-center justify-end h-full">
                    <span className="text-[10px] font-mono text-emerald-400/80 mb-1 opacity-0 group-hover:opacity-100 transition-opacity">
                      {item.inflow_disbursed.toLocaleString('vi-VN')}
                    </span>
                    <div
                      className="w-full rounded-t-lg bg-gradient-to-t from-emerald-600 to-emerald-400 transition-all duration-500 group-hover:brightness-110 shadow-lg shadow-emerald-950/40"
                      style={{ height: `${Math.max(inHeight, 4)}%` }}
                    />
                  </div>

                  {/* Outflow bar */}
                  <div className="w-4 sm:w-7 flex flex-col items-center justify-end h-full">
                    <span className="text-[10px] font-mono text-slate-400 mb-1 opacity-0 group-hover:opacity-100 transition-opacity">
                      {item.outflow_collections.toLocaleString('vi-VN')}
                    </span>
                    <div
                      className="w-full rounded-t-lg bg-gradient-to-t from-slate-700 to-slate-500 transition-all duration-500 group-hover:brightness-110"
                      style={{ height: `${Math.max(outHeight, 4)}%` }}
                    />
                  </div>
                </div>

                {/* X Axis Label */}
                <span className="text-xs font-mono text-[#8a9d91] font-semibold border-t border-[#dcffec10] w-full text-center pt-2">
                  {item.period}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Legend */}
      <div className="flex items-center justify-center gap-6 mt-4 pt-3 border-t border-[#dcffec08] text-xs font-mono">
        <div className="flex items-center gap-2">
          <span className="w-3 h-3 rounded bg-emerald-400"></span>
          <span className="text-[#eef4ee]">Giải ngân mới</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="w-3 h-3 rounded bg-slate-500"></span>
          <span className="text-[#8a9d91]">Thu hồi vốn và lãi</span>
        </div>
      </div>
    </div>
  );
};
