import React from 'react';
import type { ScoreDistributionBin } from '../types';

interface ScoreDistributionCutoffChartProps {
  data?: ScoreDistributionBin[];
}

export const ScoreDistributionCutoffChart: React.FC<ScoreDistributionCutoffChartProps> = ({ data = [] }) => {
  if (data.length === 0) {
    return <div className="verdelo-card p-6">Dữ liệu phân phối điểm chưa khả dụng</div>;
  }

  const maxCount = Math.max(1, ...data.map((bin) => bin.total_count));
  const total = data.reduce((sum, bin) => sum + bin.total_count, 0);

  return (
    <section className="verdelo-card p-6 border border-[#dcffec15] shadow-xl" aria-label="Phân phối điểm nội bộ">
      <h3 className="font-bold text-base text-[#eef4ee]">Số hồ sơ lịch sử theo khoảng điểm nội bộ</h3>
      <p className="text-xs text-[#8a9d91] mt-1">
        {total.toLocaleString('vi-VN')} hồ sơ lịch sử dùng để kiểm tra mô hình. Mỗi cột cho biết số hồ sơ trong một khoảng điểm.
        Biểu đồ không đặt ngưỡng chính sách hoặc suy ra quyết định phê duyệt.
      </p>
      <div className="mt-6 grid gap-3" style={{ gridTemplateColumns: `repeat(${data.length}, minmax(0, 1fr))` }}>
        {data.map((bin) => (
          <div key={bin.score_range} className="min-w-0 text-center">
            <div className="h-40 flex items-end justify-center" title={`${bin.total_count.toLocaleString('vi-VN')} hồ sơ trong khoảng điểm ${bin.score_range}`}>
              <div className="w-full max-w-12 rounded-t bg-emerald-500/75" style={{ height: `${Math.max(3, bin.total_count / maxCount * 100)}%` }} />
            </div>
            <div className="border-t border-[#dcffec15] pt-2 text-[10px] text-[#8a9d91] truncate">{bin.score_range}</div>
            <div className="text-xs font-mono text-[#eef4ee]">{bin.total_count.toLocaleString('vi-VN')}</div>
          </div>
        ))}
      </div>
    </section>
  );
};
