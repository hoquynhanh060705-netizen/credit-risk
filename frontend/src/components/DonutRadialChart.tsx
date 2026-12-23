import React, { useState } from 'react';
import { PieChart } from 'lucide-react';
import type { RiskTierBreakdown } from '../types';

interface DonutRadialChartProps {
  data: RiskTierBreakdown[];
  /** Drill-down: open the queue on this Challenger tier. */
  onSelectTier?: (tier: string, label: string) => void;
}

export const DonutRadialChart: React.FC<DonutRadialChartProps> = ({ data, onSelectTier }) => {
  const [hoveredTier, setHoveredTier] = useState<string | null>(null);

  const tierLabel = (tier: string) => {
    switch (tier) {
      case 'LOW': return 'Rủi ro thấp';
      case 'MEDIUM': return 'Rủi ro vừa';
      case 'HIGH': return 'Rủi ro cao';
      case 'CRITICAL': return 'Rủi ro rất cao';
      default: return 'Chưa rõ nhóm rủi ro';
    }
  };

  if (!data || data.length === 0) return null;

  // Donut SVG parameters
  const size = 200;
  const strokeWidth = 26;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;

  let cumulativeOffset = 0;
  const segments = data.map((d) => {
    const strokeDasharray = `${(d.percentage / 100) * circumference} ${circumference}`;
    const strokeDashoffset = -cumulativeOffset;
    cumulativeOffset += (d.percentage / 100) * circumference;
    return {
      ...d,
      strokeDasharray,
      strokeDashoffset,
    };
  });

  const activeSegment = hoveredTier ? data.find((d) => d.tier === hoveredTier) : data[0];

  return (
    <div className="rounded-2xl bg-[#131b17] border border-[#dcffec15] p-5 shadow-xl">
      <div className="flex items-center justify-between pb-3 border-b border-[#dcffec10] mb-4">
        <div className="flex items-center gap-2">
          <PieChart className="w-5 h-5 text-emerald-400" />
          <h3 className="font-bold text-sm text-[#eef4ee]">Phân bổ số hồ sơ theo hạng rủi ro</h3>
        </div>
        <span className="text-[11px] font-mono text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
          Phân tầng nội bộ
        </span>
      </div>

      <div className="flex flex-col md:flex-row items-center justify-between gap-6">
        {/* SVG Donut */}
        <div className="relative flex items-center justify-center shrink-0">
          <svg width={size} height={size} className="transform -rotate-90">
            {/* Background ring */}
            <circle
              cx={size / 2}
              cy={size / 2}
              r={radius}
              stroke="#0c1210"
              strokeWidth={strokeWidth}
              fill="transparent"
            />
            {/* Segment arcs */}
            {segments.map((seg) => {
              const isHovered = hoveredTier === seg.tier;
              return (
                <circle
                  key={seg.tier}
                  cx={size / 2}
                  cy={size / 2}
                  r={radius}
                  stroke={seg.color_token}
                  strokeWidth={isHovered ? strokeWidth + 4 : strokeWidth}
                  strokeDasharray={seg.strokeDasharray}
                  strokeDashoffset={seg.strokeDashoffset}
                  fill="transparent"
                  className="transition-all duration-300 cursor-pointer"
                  onMouseEnter={() => setHoveredTier(seg.tier)}
                  onMouseLeave={() => setHoveredTier(null)}
                  onClick={() => onSelectTier?.(seg.tier, tierLabel(seg.tier))}
                />
              );
            })}
          </svg>

          {/* Central metric */}
          <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none text-center">
            <span className="text-[10px] font-mono text-[#8a9d91] uppercase tracking-wider">
              {activeSegment ? tierLabel(activeSegment.tier) : 'Chưa rõ nhóm rủi ro'}
            </span>
            <span className="text-2xl font-black font-mono text-[#eef4ee]">
              {activeSegment ? `${activeSegment.percentage}%` : '72.6%'}
            </span>
            <span className="text-[10px] font-mono text-emerald-400">
              Điểm nội bộ {activeSegment?.avg_score ?? 'N/A'}
            </span>
          </div>
        </div>

        {/* Legend table */}
        <div className="flex-1 w-full space-y-2">
          {data.map((item) => {
            const isHovered = hoveredTier === item.tier;
            return (
              <button
                type="button"
                key={item.tier}
                onMouseEnter={() => setHoveredTier(item.tier)}
                onMouseLeave={() => setHoveredTier(null)}
                onClick={() => onSelectTier?.(item.tier, tierLabel(item.tier))}
                aria-label={onSelectTier ? `Xem ${item.count.toLocaleString('vi-VN')} hồ sơ nhóm ${tierLabel(item.tier)} trong hàng đợi` : undefined}
                className={`w-full text-left p-2.5 rounded-xl border transition-all cursor-pointer flex items-center justify-between focus-ring ${
                  isHovered
                    ? 'bg-[#18231e] border-emerald-500/40 shadow-lg'
                    : 'bg-[#0c1210] border-[#dcffec08] hover:border-[#dcffec20]'
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <span
                    className="w-3 h-3 rounded-full shrink-0 shadow-sm"
                    style={{ backgroundColor: item.color_token }}
                  />
                  <div>
                    <div className="text-xs font-bold text-[#eef4ee]">
                      {tierLabel(item.tier)}
                    </div>
                    <div className="text-[10px] text-[#8a9d91] font-mono">
                      {item.count.toLocaleString('vi-VN')} hồ sơ · Điểm nội bộ {item.avg_score}
                    </div>
                  </div>
                </div>

                <div className="text-right">
                  <div className="text-xs font-mono font-bold text-emerald-400">
                    {item.percentage}%
                  </div>
                  <div className="text-[10px] text-[#8a9d91] font-mono">
                    {item.total_exposure.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
