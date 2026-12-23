import React, { useState, useEffect } from 'react';
import {
  PieChart,
  Calendar,
  Layers,
  RefreshCw,
  TrendingUp,
  ShieldCheck,
  AlertCircle,
  Grid,
  Users,
  SlidersHorizontal,
  Scale,
} from 'lucide-react';
import type { AppRole, PortfolioInsightsResponse, QueueNavFilters } from '../types';
import { getPortfolioInsights } from '../api';
import { TIER_LABEL, enumLabel } from '../utils/codeLabels';
import { DonutRadialChart } from './DonutRadialChart';
import { CalendarActivityHeatmap } from './CalendarActivityHeatmap';
import { RiskMigrationMatrix } from './RiskMigrationMatrix';
import { MonthlyLossTrendChart } from './MonthlyLossTrendChart';
import { CutoffSimulatorPanel } from './CutoffSimulatorPanel';
import { OverrideGovernancePanel } from './OverrideGovernancePanel';
import { SegmentRiskBarChart } from './SegmentRiskBarChart';
import { LiquidityTierChart } from './LiquidityTierChart';
import { BureauVelocityChart } from './BureauVelocityChart';
import { AntiFraudSignalsChart } from './AntiFraudSignalsChart';

interface InsightsViewProps {
  onNavigate?: (view: 'queue' | 'comparator' | 'monitoring' | 'overview') => void;
  role?: AppRole;
  /** Open the queue with these filters. Every chart drill-down sends status 'ALL' so the queue total equals the chart count. */
  onDrillDown?: (filters: QueueNavFilters) => void;
  /** Open one case read-only (override governance table). */
  onSelectCase?: (caseId: number) => void;
}

export const InsightsView: React.FC<InsightsViewProps> = ({ onNavigate, role = 'risk_manager', onDrillDown, onSelectCase }) => {
  // Champion A vs V5 migration is a model-risk comparison; makers / checkers do not get that tab.
  const showMigration = role === 'risk_manager';
  const [data, setData] = useState<PortfolioInsightsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const [activeTab, setActiveTab] = useState<
    'risk_breakdown' | 'gold_w4_deepdive' | 'migration' | 'segment_risk' | 'activity' | 'cutoff' | 'override'
  >('gold_w4_deepdive');

  const loadData = () => {
    setLoading(true);
    setError(false);
    getPortfolioInsights()
      .then(setData)
      .catch(() => { setData(null); setError(true); })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="py-24 text-center bg-[#131b17] rounded-2xl border border-[#dcffec10]">
        <RefreshCw className="w-8 h-8 animate-spin text-emerald-400 mx-auto mb-2" />
        <p className="text-sm font-medium text-[#8a9d91]">Đang tổng hợp số liệu danh mục tín dụng từ cơ sở dữ liệu...</p>
      </div>
    );
  }

  if (error || !data) {
    return <div className="py-24 text-center text-[#d7e2da]">
      <p>Dữ liệu chưa khả dụng</p>
      <button type="button" onClick={loadData} className="mt-3 text-emerald-400">Thử lại</button>
    </div>;
  }

  const lowTier = data.risk_distribution.find((r) => r.tier === 'LOW');
  const mediumTier = data.risk_distribution.find((r) => r.tier === 'MEDIUM');
  const lowRiskPct = lowTier ? lowTier.percentage : null;
  const mediumRiskPct = mediumTier ? mediumTier.percentage : null;
  const highAndCriticalRiskPct = (
    data.risk_distribution
      .filter((r) => r.tier === 'HIGH' || r.tier === 'CRITICAL')
      .reduce((sum, r) => sum + r.percentage, 0)
  ).toFixed(1);

  type TabId = typeof activeTab;
  type Tab = [TabId, string, React.ComponentType<{ className?: string }>];
  // risk_manager sees 7 tabs: short labels keep them on one row at 1280px (the bar still scrolls when narrower)
  const managerTabs: Tab[] = showMigration ? [
    ['migration', 'Ma trận dịch chuyển', Grid],
    ['cutoff', 'Ngưỡng cắt & EL', SlidersHorizontal],
    ['override', 'Quản trị ngoại lệ', Scale],
  ] : [];
  const tabs: Tab[] = [
    ['risk_breakdown', 'Cơ cấu rủi ro', PieChart],
    ['gold_w4_deepdive', 'Đặc điểm hồ sơ', ShieldCheck],
    ...managerTabs,
    ['segment_risk', 'Phân khúc rủi ro', Users],
    ['activity', 'Lưu lượng ngày', Calendar],
  ];

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold text-[#eef4ee] tracking-tight">
              Phân tích danh mục tín dụng chuyên sâu
            </h1>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
              PHÂN TÍCH HỒ SƠ LỊCH SỬ
            </span>
          </div>
          <p className="text-xs text-[#8a9d91] mt-1">
            Tổng hợp từ {data.risk_distribution.reduce((sum, row) => sum + row.count, 0).toLocaleString('vi-VN')} hồ sơ lịch sử: cơ cấu rủi ro nội bộ, thay đổi nhóm rủi ro và phân khúc khách hàng.
          </p>
          <p className="text-xs text-amber-200 mt-2">
            Chỉ phân tích hồ sơ lịch sử để tham khảo. Thông tin có sẵn tại thời điểm xét hồ sơ chưa được xác minh đầy đủ; kết quả không cho phép triển khai mô hình.
          </p>
          <details className="text-xs text-[#8a9d91] mt-2">
            <summary className="cursor-pointer focus-ring">Thông tin nguồn và phiên bản</summary>
            <p className="mt-1">Nguồn: {data.challenger_provenance?.dataset_source ?? 'chưa rõ'} · bản dữ liệu: {data.challenger_provenance?.release ?? 'chưa rõ'} · mô hình: {data.challenger_provenance?.model_identity ?? 'chưa rõ'}.</p>
          </details>
        </div>
      </div>

      {/* Sub-tabs: own full-width row, one line at 1280px, scrolls instead of wrapping on narrower screens */}
      <div role="tablist" aria-label="Các phần phân tích danh mục"
        className="flex flex-nowrap items-center gap-1 p-1 rounded-xl bg-[#131b17] border border-[#dcffec15] text-xs overflow-x-auto">
        {tabs.map(([id, label, Icon]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={activeTab === id}
            onClick={() => setActiveTab(id)}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg font-semibold transition-all cursor-pointer whitespace-nowrap shrink-0 focus-ring ${
              activeTab === id ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30' : 'text-[#8a9d91] hover:text-[#eef4ee] border border-transparent'
            }`}
          >
            <Icon className="w-3.5 h-3.5" /> {label}
          </button>
        ))}
      </div>

      {/* Tab 2: Risk Breakdown */}
      {activeTab === 'risk_breakdown' && (
        <div className="space-y-6">
          {data.monthly_loss_trend && data.monthly_loss_trend.length > 0 && (
            <MonthlyLossTrendChart data={data.monthly_loss_trend} lgd={data.assumed_lgd ?? 0.45} />
          )}
          <DonutRadialChart
            data={data.risk_distribution}
            onSelectTier={onDrillDown && ((tier, label) => onDrillDown({ riskTier: tier, status: 'ALL', label: `Biểu đồ phân tầng: ${label}` }))}
          />

          {/* Risk migration table */}
          <div className="rounded-2xl bg-[#131b17] border border-[#dcffec15] p-5 shadow-xl">
            <h3 className="font-bold text-sm text-[#eef4ee] mb-3 flex items-center gap-2">
              <Layers className="w-4 h-4 text-emerald-400" />
              Bảng Phân Tách Chi Tiết 4 Tầng Rủi Ro Tín Dụng
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-[#0c1210] border-b border-[#dcffec10] text-[#8a9d91]">
                  <tr>
                    <th className="py-2.5 px-3">Tầng Rủi Ro</th>
                    <th className="py-2.5 px-3">Số Lượng Hồ Sơ</th>
                    <th className="py-2.5 px-3">Tỷ Trọng (%)</th>
                    <th className="py-2.5 px-3">Tổng số tiền vay được đề nghị (tỷ đơn vị dữ liệu gốc)</th>
                    <th className="py-2.5 px-3">Điểm nội bộ TB</th>
                    <th className="py-2.5 px-3">Gợi ý xem xét của chuyên viên</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#dcffec08] text-[#d7e2da]">
                  {data.risk_distribution.map((r) => (
                    <tr key={r.tier} className="hover:bg-[#18231e] transition-colors">
                      <td className="py-3 px-3 font-bold font-sans flex items-center gap-2">
                        <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: r.color_token }} />
                        {r.tier === 'LOW' ? 'Rủi ro thấp' : r.tier === 'MEDIUM' ? 'Rủi ro vừa' : r.tier === 'HIGH' ? 'Rủi ro cao' : r.tier === 'CRITICAL' ? 'Rủi ro rất cao' : 'Chưa rõ nhóm rủi ro'}
                      </td>
                      <td className="py-3 px-3">{r.count.toLocaleString('vi-VN')}</td>
                      <td className="py-3 px-3 text-emerald-400 font-bold">{r.percentage}%</td>
                      <td className="py-3 px-3">{r.total_exposure.toLocaleString('vi-VN')} tỷ đơn vị dữ liệu gốc</td>
                      <td className="py-3 px-3 font-bold">{r.avg_score}</td>
                      <td className="py-3 px-3 font-sans">
                        {r.tier === 'LOW' ? (
                          <span className="text-emerald-400 font-semibold">Xem xét hồ sơ rủi ro thấp</span>
                        ) : r.tier === 'MEDIUM' ? (
                          <span className="text-amber-300 font-semibold">Cần chuyên viên thẩm định</span>
                        ) : r.tier === 'HIGH' ? (
                          <span className="text-orange-400 font-semibold">Cần chuyên viên thẩm định sâu</span>
                        ) : (
                          <span className="text-rose-400 font-semibold">Xem xét khả năng từ chối</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Portfolio Strategy Callout Cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="p-4 rounded-xl bg-[#131b17] border border-[#dcffec10]">
              <div className="flex items-center gap-2 text-emerald-400 mb-2">
                <ShieldCheck className="w-4 h-4" />
                <h4 className="text-xs font-bold uppercase tracking-wider">Nhóm rủi ro thấp ({lowRiskPct == null ? 'Dữ liệu chưa khả dụng' : `${lowRiskPct}%`})</h4>
              </div>
              <p className="text-xs text-[#8a9d91] leading-relaxed">
                {lowRiskPct == null ? 'Dữ liệu chưa khả dụng' : `${lowRiskPct}% thuộc nhóm rủi ro thấp.`}
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[#131b17] border border-[#dcffec10]">
              <div className="flex items-center gap-2 text-amber-300 mb-2">
                <AlertCircle className="w-4 h-4" />
                <h4 className="text-xs font-bold uppercase tracking-wider">Vùng biên rủi ro ({mediumRiskPct}%)</h4>
              </div>
              <p className="text-xs text-[#8a9d91] leading-relaxed">
                Các hồ sơ trong nhóm này cần thẩm định viên kiểm tra kỹ thông tin lịch sử tín dụng và tỷ số nợ trên thu nhập (DSR) trước khi cấp hạn mức.
              </p>
              {onDrillDown && (
                <button
                  onClick={() => onDrillDown({ riskTier: 'MEDIUM', status: 'ALL', label: 'Vùng biên rủi ro (nhóm Vừa)' })}
                  className="mt-3 text-xs text-amber-300 hover:text-amber-200 font-semibold flex items-center gap-1 cursor-pointer"
                >
                  <span>Chuyển tới hàng đợi thẩm định{mediumTier ? ` (${mediumTier.count.toLocaleString('vi-VN')} hồ sơ)` : ''}</span> →
                </button>
              )}
            </div>

            <div className="p-4 rounded-xl bg-[#131b17] border border-[#dcffec10]">
              <div className="flex items-center gap-2 text-rose-400 mb-2">
                <TrendingUp className="w-4 h-4" />
                <h4 className="text-xs font-bold uppercase tracking-wider">Kiểm soát tổn thất ({highAndCriticalRiskPct}%)</h4>
              </div>
              <p className="text-xs text-[#8a9d91] leading-relaxed">
                {highAndCriticalRiskPct}% thuộc nhóm rủi ro cao hoặc nghiêm trọng.
              </p>
              {onNavigate && (
                <button
                  onClick={() => onNavigate('comparator')}
                  className="mt-3 text-xs text-rose-400 hover:text-rose-300 font-semibold flex items-center gap-1 cursor-pointer"
                >
                  <span>Xem đối đầu 2 mô hình</span> →
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Tab: Gold Wave 4 Deep Dive Business Analytics */}
      {activeTab === 'gold_w4_deepdive' && (
        <div className="space-y-6">
          {/* Chart 1: Liquidity & Relationship Buffer Tiers */}
          <LiquidityTierChart data={data.liquidity_tiers} />

          {/* Chart 2: bureau Query Velocity & Overdue Risk */}
          <BureauVelocityChart data={data.bureau_velocity} />

          {/* Chart 3: Anti-Fraud & Rejection Signals */}
          <AntiFraudSignalsChart data={data.antifraud_signals} />
        </div>
      )}

      {/* Cut-off & EL simulator: model-risk view, risk_manager only (API returns 403 to other roles) */}
      {showMigration && activeTab === 'cutoff' && <CutoffSimulatorPanel />}

      {/* Override governance: risk_manager only (API returns 403 to other roles) */}
      {showMigration && activeTab === 'override' && <OverrideGovernancePanel onSelectCase={onSelectCase} />}

      {/* Tab 3: Risk Migration Matrix 4x4 */}
      {showMigration && activeTab === 'migration' && (
        <RiskMigrationMatrix
          data={data.migration_matrix}
          onOpenCell={onDrillDown && ((cell) => onDrillDown({
            championTier: cell.champion_tier, riskTier: cell.challenger_tier, status: 'ALL',
            label: `Ma trận dịch chuyển: ${enumLabel(TIER_LABEL, cell.champion_tier)} → ${enumLabel(TIER_LABEL, cell.challenger_tier)}`,
          }))}
        />
      )}

      {/* Tab 4: Demographic & Financial Segment Risks */}
      {activeTab === 'segment_risk' && (
        <SegmentRiskBarChart data={data.segment_risks} />
      )}

      {/* Tab 5: Activity & Calendar Heatmap */}
      {activeTab === 'activity' && (
        <div className="space-y-6">
          <CalendarActivityHeatmap data={data.calendar_heatmap} />

        </div>
      )}
    </div>
  );
};
