import React from 'react';
import { ShieldCheck } from 'lucide-react';
import type { UnderwritingCapacity } from '../types';

interface UnderwritingCapacityWidgetProps {
  capacity: UnderwritingCapacity;
  collapsed: boolean;
}

export const UnderwritingCapacityWidget: React.FC<UnderwritingCapacityWidgetProps> = ({
  capacity,
  collapsed,
}) => {
  const pct = Math.min(Math.max(capacity.utilization_pct, 0), 100);

  if (collapsed) {
    return (
      <div
        className="p-2.5 mx-2 rounded-2xl bg-[#0c1210] border border-[#dcffec15] flex flex-col items-center gap-1.5"
        title={`Hạn mức giải ngân trong ngày: đã dùng ${capacity.utilization_pct}%`}
      >
        {/* Mini Vertical Liquid Capsule */}
        <div className="w-3.5 h-12 rounded-full bg-[#131b17] border border-emerald-500/30 p-0.5 flex items-end overflow-hidden">
          <div
            className="w-full rounded-full bg-gradient-to-t from-emerald-600 to-emerald-400 liquid-capsule-fill"
            style={{ height: `${pct}%` }}
          />
        </div>
        <span className="text-[10px] font-mono text-emerald-300 font-bold">{pct}%</span>
      </div>
    );
  }

  return (
    <div className="p-3.5 mx-3 rounded-2xl bg-[#0c1210] border border-[#dcffec15] shadow-lg">
      <div className="flex items-center justify-between mb-2.5">
        <div className="flex items-center gap-1.5 text-xs text-[#8a9d91]">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          <span className="font-semibold text-[#d7e2da]" title="Khác với hạn mức số hồ sơ/nhân viên (Hồ sơ hôm nay: X / 25)">
            Hạn mức giải ngân toàn hệ thống (theo số tiền)
          </span>
        </div>
        <span className="text-[9px] font-bold px-1.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
          {capacity.safe_status}
        </span>
      </div>

      {/* Verdelo Liquid Capsule + Metrics Layout */}
      <div className="flex items-center gap-3">
        {/* Vertical Liquid Capsule Meter */}
        <div className="w-6 h-16 rounded-full bg-[#14201a] border border-emerald-500/30 p-0.5 flex items-end shrink-0 relative overflow-hidden shadow-inner">
          {/* 80% warning tick */}
          <div className="absolute bottom-[80%] left-0 right-0 border-t border-dashed border-amber-400/50 z-10" />
          <div
            className="w-full rounded-full bg-gradient-to-t from-teal-600 via-emerald-500 to-emerald-300 liquid-capsule-fill shadow-sm"
            style={{ height: `${pct}%` }}
          />
        </div>

        <div className="flex-1 min-w-0">
          <div className="text-[10px] text-[#8a9d91] uppercase tracking-wider">Dư địa còn lại</div>
          <div className="flex items-baseline gap-1.5 mt-0.5">
            <span className="text-lg font-extrabold font-mono text-[#eef4ee]">
              {capacity.remaining_headroom_billion.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc
            </span>
            <span className="text-[10px] font-mono text-[#8a9d91]">
              / {capacity.daily_limit_billion.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc
            </span>
          </div>

          <div className="flex justify-between text-[10px] font-mono text-[#8a9d91] mt-1.5 pt-1.5 border-t border-[#dcffec10]">
            <span>Đã duyệt: {capacity.current_approved_billion.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc</span>
            <span className="text-emerald-400 font-bold">{capacity.utilization_pct}%</span>
          </div>
        </div>
      </div>
    </div>
  );
};
