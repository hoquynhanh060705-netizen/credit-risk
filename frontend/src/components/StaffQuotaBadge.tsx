import React from 'react';
import { twMerge } from 'tailwind-merge';
import type { StaffWorkload } from '../types';

/** Per-staff daily case load ("Tải duyệt hôm nay: X / 20 hồ sơ (trần tối đa)"): amber from 80 %, red and blocking at the limit. */
export const StaffQuotaBadge: React.FC<{ workload: StaffWorkload | null; className?: string }> = ({ workload, className = '' }) => {
  if (!workload) {
    return <span className={twMerge('text-[11px] text-[#8a9d91]', className)}>Tải duyệt hôm nay: —</span>;
  }
  const tone = workload.quota_exceeded
    ? 'bg-rose-950/50 text-rose-200 border-rose-500/50'
    : workload.utilization_pct >= 80
      ? 'bg-amber-950/50 text-amber-200 border-amber-500/50'
      : 'bg-[#131b17] text-[#d7e2da] border-[#dcffec15]';
  return (
    <span
      role="status"
      // twMerge: a caller's display class (e.g. "hidden lg:inline-flex" in the header) must win over the default inline-flex
      className={twMerge('inline-flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-semibold whitespace-nowrap', tone, className)}
      title={`Trần số hồ sơ mỗi nhân viên được xử lý trong ngày (${workload.timezone}); chuẩn ngành bán lẻ khoảng 15–30 hồ sơ/ngày. Khác với hạn mức giải ngân theo số tiền.`}
    >
      Tải duyệt hôm nay: <span className="font-mono">{workload.today_count} / {workload.daily_limit}</span> hồ sơ (trần tối đa)
      {workload.quota_exceeded && <span className="ml-1">· hết hạn mức</span>}
    </span>
  );
};
