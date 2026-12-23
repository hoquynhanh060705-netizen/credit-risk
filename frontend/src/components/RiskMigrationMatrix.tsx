import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState } from 'react';
import {
  Grid,
  ShieldAlert,
  Sparkles,
  CheckCircle2,
  ArrowRight,
} from 'lucide-react';
import type { MigrationCell } from '../types';

interface RiskMigrationMatrixProps {
  data?: MigrationCell[];
  /** Open the queue on exactly this (champion_tier, challenger_tier) cell. */
  onOpenCell?: (cell: MigrationCell) => void;
}

export const RiskMigrationMatrix: React.FC<RiskMigrationMatrixProps> = ({
  data = [],
  onOpenCell,
}) => {
  const [selectedCell, setSelectedCell] = useState<MigrationCell | null>(null);

  const tiers = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'];

  const tierLabel = (tier: string) => {
    switch (tier) {
      case 'LOW': return 'Rủi ro thấp';
      case 'MEDIUM': return 'Rủi ro vừa';
      case 'HIGH': return 'Rủi ro cao';
      case 'CRITICAL': return 'Rủi ro rất cao';
      default: return 'Chưa rõ nhóm rủi ro';
    }
  };

  const matrixData = data;

  const getCell = (c1: string, c2: string) => {
    return matrixData.find((m) => m.champion_tier === c1 && m.challenger_tier === c2);
  };

  // Summaries
  const agreedTotal = matrixData.filter((m) => m.migration_type === 'AGREED').reduce((s, m) => s + m.count, 0);
  const downgradeTotal = matrixData.filter((m) => m.migration_type === 'DOWNGRADE').reduce((s, m) => s + m.count, 0);
  const upgradeTotal = matrixData.filter((m) => m.migration_type === 'UPGRADE').reduce((s, m) => s + m.count, 0);
  const totalCount = matrixData.reduce((s, m) => s + m.count, 0);

  const agreedPct = totalCount > 0 ? (agreedTotal / totalCount) * 100 : 0;
  const downgradePct = totalCount > 0 ? (downgradeTotal / totalCount) * 100 : 0;
  const upgradePct = totalCount > 0 ? (upgradeTotal / totalCount) * 100 : 0;

  if (data.length === 0) {
    return <div className="verdelo-card p-6">Dữ liệu chưa khả dụng</div>;
  }

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="verdelo-card p-6 border border-[#dcffec15] shadow-xl">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-[#dcffec10] gap-2">
          <div>
            <div className="flex items-center gap-2">
              <Grid className="w-5 h-5 text-emerald-400" />
              <h2 className="text-base font-bold text-[#eef4ee]">
                Bảng thay đổi nhóm rủi ro giữa hai mô hình
              </h2>
            </div>
            <p className="text-xs text-[#8a9d91] mt-1">
              Phân tích sự dịch chuyển phân loại giữa Champion A (trục dọc) và {SERVING_MODEL_LABEL} (trục ngang) trên {totalCount.toLocaleString('vi-VN')} hồ sơ kiểm định.
            </p>
          </div>

          <span className="px-2.5 py-1 rounded-full text-xs font-mono font-bold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 self-start sm:self-auto">
            SO SÁNH NHÓM RỦI RO TRÊN HỒ SƠ LỊCH SỬ
          </span>
        </div>

        {/* 3 Impact Summary Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 my-5">
          <div className="p-4 rounded-xl bg-[#0c1210] border border-[#dcffec10]">
            <div className="flex items-center justify-between text-[#8a9d91] text-xs">
              <span>Đồng thuận phân tầng</span>
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-2xl font-black font-mono text-[#eef4ee]">
                {agreedPct.toFixed(1)}%
              </span>
              <span className="text-xs text-[#8a9d91] font-mono">
                ({agreedTotal.toLocaleString('vi-VN')} ca)
              </span>
            </div>
            <p className="text-[11px] text-[#8a9d91] mt-1">Nằm trên đường chéo chính, xếp cùng nhóm rủi ro.</p>
          </div>

          <div className="p-4 rounded-xl bg-rose-950/20 border border-rose-500/30">
            <div className="flex items-center justify-between text-rose-300 text-xs">
              <span>Challenger xếp vào nhóm rủi ro cao hơn</span>
              <ShieldAlert className="w-4 h-4 text-rose-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-2xl font-black font-mono text-rose-400">
                {downgradePct.toFixed(1)}%
              </span>
              <span className="text-xs text-rose-300 font-mono">
                ({downgradeTotal.toLocaleString('vi-VN')} ca)
              </span>
            </div>
            <p className="text-[11px] text-rose-300/80 mt-1">
              Hai mô hình xếp khác nhóm rủi ro trên cùng hồ sơ lịch sử; số liệu chưa giải thích nguyên nhân.
            </p>
          </div>

          <div className="p-4 rounded-xl bg-teal-950/20 border border-teal-500/30">
            <div className="flex items-center justify-between text-teal-300 text-xs">
              <span>Chuyển sang nhóm rủi ro thấp hơn</span>
              <Sparkles className="w-4 h-4 text-teal-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-2xl font-black font-mono text-teal-400">
                {upgradePct.toFixed(1)}%
              </span>
              <span className="text-xs text-teal-300 font-mono">
                ({upgradeTotal.toLocaleString('vi-VN')} ca)
              </span>
            </div>
            <p className="text-[11px] text-teal-300/80 mt-1">
              Hai mô hình xếp một số hồ sơ vào nhóm rủi ro khác nhau; cần chuyên viên kiểm tra nguyên nhân.
            </p>
          </div>
        </div>

        {/* 4x4 Heatmap Matrix Table */}
        <div className="overflow-x-auto my-6">
          <table className="w-full text-center border-collapse">
            <thead>
              <tr>
                <th className="p-3 text-left text-xs font-semibold text-[#8a9d91] bg-[#0c1210] border border-[#dcffec10]">
                  Champion A ↓ \ {SERVING_MODEL_LABEL} →
                </th>
                {tiers.map((t) => (
                  <th
                    key={t}
                    className="p-3 text-xs font-bold text-emerald-300 bg-[#0c1210] border border-[#dcffec10]"
                  >
                    {tierLabel(t)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tiers.map((champTier) => (
                <tr key={champTier}>
                  <td className="p-3 text-left font-bold text-xs text-[#eef4ee] bg-[#0c1210] border border-[#dcffec10]">
                    {tierLabel(champTier)}
                  </td>
                  {tiers.map((challTier) => {
                    const cell = getCell(champTier, challTier);
                    if (!cell) return <td key={challTier} className="p-3 border border-[#dcffec10]">-</td>;

                    const isAgreed = cell.migration_type === 'AGREED';
                    const isDowngrade = cell.migration_type === 'DOWNGRADE';

                    const bgStyle = isAgreed
                      ? 'bg-emerald-950/40 hover:bg-emerald-900/50 text-[#eef4ee] border-emerald-500/20'
                      : isDowngrade
                      ? 'bg-rose-950/30 hover:bg-rose-900/40 text-rose-300 border-rose-500/20'
                      : 'bg-teal-950/30 hover:bg-teal-900/40 text-teal-300 border-teal-500/20';

                    return (
                      <td
                        key={challTier}
                        onClick={() => setSelectedCell(cell)}
                        className={`p-3 border transition-all cursor-pointer ${bgStyle} ${
                          selectedCell === cell ? 'ring-2 ring-emerald-400' : ''
                        }`}
                      >
                        <div className="font-mono font-bold text-sm">
                          {cell.count.toLocaleString('vi-VN')}
                        </div>
                        <div className="text-[10px] opacity-80 mt-0.5">
                          {cell.percentage}% · {cell.total_exposure_billion} tỷ đơn vị dữ liệu gốc
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Selected Cell Drill-Down Card */}
        {selectedCell && (
          <div className="p-4 rounded-xl bg-[#0c1210] border border-emerald-500/30 flex flex-col sm:flex-row sm:items-center justify-between gap-4 animate-in fade-in">
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-xs text-[#eef4ee]">Chi tiết ô đã chọn:</span>
                <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-slate-800 text-slate-300">
                  Champion: {tierLabel(selectedCell.champion_tier)}
                </span>
                <ArrowRight className="w-3.5 h-3.5 text-[#8a9d91]" />
                <span className="px-2 py-0.5 rounded text-[11px] font-mono bg-emerald-500/20 text-emerald-300 font-bold">
                  Challenger: {tierLabel(selectedCell.challenger_tier)}
                </span>
              </div>
              <p className="text-xs text-[#8a9d91] mt-1">
                Gồm <strong>{selectedCell.count.toLocaleString('vi-VN')}</strong> hồ sơ ({selectedCell.percentage}% danh mục), tổng số tiền vay được đề nghị: <strong>{selectedCell.total_exposure_billion} tỷ đơn vị dữ liệu gốc</strong>.
                {selectedCell.migration_type === 'DOWNGRADE' && (
                  <span className="text-rose-400 ml-1">
                    Challenger xếp nhóm này vào mức rủi ro cao hơn Champion; cần chuyên viên xem xét sự khác biệt.
                  </span>
                )}
                {selectedCell.migration_type === 'UPGRADE' && (
                  <span className="text-teal-400 ml-1">
                    Challenger xếp nhóm này vào mức rủi ro thấp hơn Champion; số liệu không quyết định hạn mức.
                  </span>
                )}
              </p>
            </div>

            {onOpenCell && (
              <button
                onClick={() => onOpenCell(selectedCell)}
                className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-xs shrink-0 cursor-pointer shadow"
              >
                Xem nhóm này trong danh sách hồ sơ →
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
