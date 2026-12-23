import React, { useState, useMemo } from 'react';
import {
  Users,
  DollarSign,
  GraduationCap,
  Briefcase,
} from 'lucide-react';
import type { SegmentRiskMetric } from '../types';

interface SegmentRiskBarChartProps {
  data?: SegmentRiskMetric[];
}

export const SegmentRiskBarChart: React.FC<SegmentRiskBarChartProps> = ({
  data = [],
}) => {
  const [activeCategory, setActiveCategory] = useState<'AGE' | 'INCOME' | 'EDUCATION' | 'HOUSING'>('INCOME');

  const allSegments = data;

  const currentSegments = useMemo(() => {
    return allSegments.filter((s) => s.segment_category === activeCategory);
  }, [allSegments, activeCategory]);

  if (data.length === 0) {
    return <div className="verdelo-card p-6">Dữ liệu chưa khả dụng</div>;
  }

  return (
    <div className="verdelo-card p-6 border border-[#dcffec15] shadow-xl space-y-6">
      {/* Header & Sub-selector */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-[#dcffec10] gap-3">
        <div>
          <h2 className="text-base font-bold text-[#eef4ee] flex items-center gap-2">
            <Users className="w-5 h-5 text-emerald-400" />
            Phân Tích Rủi Ro Tập Trung Theo Phân Khúc (Concentration Risk Breakdown)
          </h2>
          <p className="text-xs text-[#8a9d91] mt-1">
            Theo dõi tỷ lệ nợ xấu và chỉ số DSR thực tế trên từng nhóm nhân khẩu học và phân khúc thu nhập.
          </p>
        </div>

        {/* 4 Segment Category Pills */}
        <div className="flex items-center p-1 rounded-xl bg-[#0c1210] border border-[#dcffec15] text-xs self-start sm:self-auto">
          <button
            onClick={() => setActiveCategory('INCOME')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-semibold transition-all cursor-pointer ${
              activeCategory === 'INCOME'
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                : 'text-[#8a9d91] hover:text-[#eef4ee]'
            }`}
          >
            <DollarSign className="w-3.5 h-3.5" /> Thu nhập
          </button>
          <button
            onClick={() => setActiveCategory('AGE')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-semibold transition-all cursor-pointer ${
              activeCategory === 'AGE'
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                : 'text-[#8a9d91] hover:text-[#eef4ee]'
            }`}
          >
            <Users className="w-3.5 h-3.5" /> Nhóm tuổi
          </button>
          <button
            onClick={() => setActiveCategory('EDUCATION')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-semibold transition-all cursor-pointer ${
              activeCategory === 'EDUCATION'
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                : 'text-[#8a9d91] hover:text-[#eef4ee]'
            }`}
          >
            <GraduationCap className="w-3.5 h-3.5" /> Học vấn
          </button>
          <button
            onClick={() => setActiveCategory('HOUSING')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-semibold transition-all cursor-pointer ${
              activeCategory === 'HOUSING'
                ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                : 'text-[#8a9d91] hover:text-[#eef4ee]'
            }`}
          >
            <Briefcase className="w-3.5 h-3.5" /> Nguồn thu & Nghề nghiệp
          </button>
        </div>
      </div>

      {/* Horizontal Segment Breakdown Rows */}
      <div className="space-y-4">
        {currentSegments.map((seg) => {
          const pdPct = (seg.avg_pd * 100).toFixed(2);
          const isHighRisk = seg.avg_pd >= 0.06;

          return (
            <div
              key={seg.segment_name}
              className="p-4 rounded-xl bg-[#0c1210] border border-[#dcffec10] hover:border-emerald-500/30 transition-all space-y-3"
            >
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-bold text-sm text-[#eef4ee]">{seg.segment_name}</span>
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-slate-300">
                    {seg.count.toLocaleString('vi-VN')} hồ sơ ({seg.percentage}%)
                  </span>
                  {isHighRisk && (
                    <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-rose-500/20 text-rose-300 border border-rose-500/30">
                      VÙNG RỦI RO CAO
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-4 text-xs font-mono">
                  <div>
                    <span className="text-[#8a9d91]">PD Bình quân: </span>
                    <strong className={isHighRisk ? 'text-rose-400' : 'text-emerald-400'}>
                      {pdPct}%
                    </strong>
                  </div>
                  <div>
                    <span className="text-[#8a9d91]">Điểm nội bộ: </span>
                    <strong className="text-[#d7e2da]">{seg.avg_score}</strong>
                  </div>
                  <div>
                    <span className="text-[#8a9d91]">DSR: </span>
                    <strong className={seg.avg_dsr > 40 ? 'text-amber-400' : 'text-emerald-400'}>
                      {seg.avg_dsr}%
                    </strong>
                  </div>
                </div>
              </div>

              {/* Progress bar visualizing PD level */}
              <div>
                <div className="h-2 w-full bg-[#18231e] rounded-full overflow-hidden flex">
                  <div
                    style={{ width: `${Math.min(seg.avg_pd * 500, 100)}%` }}
                    className={`h-full rounded-full transition-all ${
                      isHighRisk ? 'bg-gradient-to-r from-amber-500 to-rose-500' : 'bg-gradient-to-r from-teal-500 to-emerald-400'
                    }`}
                  />
                </div>
              </div>

              {/* Segment Strategic Insight */}
              <div className="flex items-center justify-between text-[11px] text-[#8a9d91] pt-1">
                <span>
                  Khoản vay trung bình: <strong>{seg.avg_credit_amount != null ? `${seg.avg_credit_amount.toLocaleString('vi-VN')} (đơn vị gốc)` : `${seg.avg_credit_amount_million} triệu (đơn vị gốc)`}</strong> · Tỷ lệ nợ nhóm 3-5: <strong>{seg.high_risk_share_pct}%</strong>
                </span>

                <span className="text-emerald-400 font-semibold">
                  {isHighRisk ? 'Kiểm soát hạn mức + Thẩm định thu nhập' : 'Phân khúc rủi ro thấp hơn (PD < 6%)'}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
