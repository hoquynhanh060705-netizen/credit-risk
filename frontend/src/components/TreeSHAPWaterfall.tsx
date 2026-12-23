import React, { useState } from 'react';
import { TrendingUp, TrendingDown, Layers } from 'lucide-react';
import type { DualTreeSHAPResponse, TreeSHAPFactor } from '../types';
import { formatFeatureValue } from '../utils/codeLabels';

const DOMAIN_LABEL_VI: Record<string, string> = {
  D01_APPLPREV: 'Lịch sử đơn vay nội bộ',
  D02_BUREAU_SUMMARY: 'Tổng hợp Bureau',
  D03_PROFILE: 'Hồ sơ khai báo',
  D04_BUREAU_B: 'Bureau (nguồn B)',
  D05_BUREAU_A: 'Bureau (nguồn A)',
  D06_PERSON: 'Nhân thân & liên hệ',
  D07_STATIC_APP: 'Thông tin đơn vay',
  D08_CASHFLOW_LIQUIDITY: 'Dòng tiền & thanh khoản',
  D09_FINANCIAL_RATIOS: 'Tỷ số tài chính',
};

const POLICY_BADGE: Record<string, string> = {
  SENSITIVE_DEMOGRAPHIC: 'Nhân khẩu học — không dùng làm lý do từ chối',
  EXTINCT_TAX: 'Biến thuế TIME_EXTINCT',
};

interface TreeSHAPWaterfallProps {
  shapData: DualTreeSHAPResponse;
}

export const TreeSHAPWaterfall: React.FC<TreeSHAPWaterfallProps> = ({ shapData }) => {
  const [activeTab, setActiveTab] = useState<'all' | 'increasing' | 'decreasing'>('all');

  // Split all_factors by sign so Tất cả = Tăng + Giảm (top_risk_* are capped at 8 each by the API).
  const increasing = shapData.all_factors.filter((f) => f.shap_value > 0);
  const decreasing = shapData.all_factors.filter((f) => f.shap_value <= 0);
  const factorsToDisplay = activeTab === 'increasing' ? increasing : activeTab === 'decreasing' ? decreasing : shapData.all_factors;
  const basePd = 1 / (1 + Math.exp(-shapData.base_value));

  // Find max absolute SHAP value for scaling bars
  const maxShap = Math.max(...shapData.all_factors.map((f) => Math.abs(f.shap_value)), 0.1);

  return (
    <div className="verdelo-card p-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="w-5 h-5 text-emerald-400" />
            <h3 className="font-semibold text-sm text-[#eef4ee]">Các yếu tố ảnh hưởng đến điểm rủi ro</h3>
          </div>
          <p className="text-xs text-[#8a9d91] mt-0.5">
            Điểm xuất phát của mô hình (log-odds):{' '}
            <span className="font-mono text-[#d7e2da]" title="Mức rủi ro trung bình trước khi cộng các yếu tố của hồ sơ">
              {shapData.base_value.toFixed(4)} ≈ PD {(basePd * 100).toFixed(2)}%
            </span>
          </p>
        </div>

        {/* Tab Filter */}
        <div className="flex items-center bg-[#0c1210] p-1 rounded-xl border border-[#dcffec10] text-xs">
          <button
            onClick={() => setActiveTab('all')}
            className={`px-3 py-1 rounded-lg transition-all ${
              activeTab === 'all'
                ? 'bg-emerald-500/20 text-emerald-300 font-semibold'
                : 'text-[#8a9d91] hover:text-[#eef4ee]'
            }`}
          >
            Tất Cả ({shapData.all_factors.length})
          </button>
          <button
            onClick={() => setActiveTab('increasing')}
            className={`px-3 py-1 rounded-lg transition-all flex items-center gap-1 ${
              activeTab === 'increasing'
                ? 'bg-rose-500/20 text-rose-300 font-semibold'
                : 'text-[#8a9d91] hover:text-[#eef4ee]'
            }`}
          >
            <TrendingUp className="w-3.5 h-3.5 text-rose-400" /> Tăng Rủi Ro ({increasing.length})
          </button>
          <button
            onClick={() => setActiveTab('decreasing')}
            className={`px-3 py-1 rounded-lg transition-all flex items-center gap-1 ${
              activeTab === 'decreasing'
                ? 'bg-emerald-500/20 text-emerald-300 font-semibold'
                : 'text-[#8a9d91] hover:text-[#eef4ee]'
            }`}
          >
            <TrendingDown className="w-3.5 h-3.5 text-emerald-400" /> Giảm Rủi Ro ({decreasing.length})
          </button>
        </div>
      </div>

      {/* Factor Bars */}
      <div className="space-y-3">
        {factorsToDisplay.length === 0 ? (
          <div className="text-center py-8 text-xs text-[#8a9d91]">Không có đặc trưng phù hợp trong nhóm này.</div>
        ) : (
          factorsToDisplay.map((f: TreeSHAPFactor, idx: number) => {
            const isRiskIncreasing = f.direction === 'RISK_INCREASING';
            const widthPct = Math.min((Math.abs(f.shap_value) / maxShap) * 100, 100);

            return (
              <div
                key={f.feature_name}
                className="p-3 rounded-xl bg-[#0c1210]/40 border border-[#dcffec0a] hover:border-[#dcffec18] transition-colors"
              >
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="font-mono text-[10px] text-[#7d9386] w-4">#{idx + 1}</span>
                    <span className="font-semibold text-[#eef4ee]">{f.display_name_vi}</span>
                    <span className="text-[10px] px-1.5 py-0.2 rounded bg-[#14211a] text-emerald-400/80 border border-emerald-500/15">
                      {DOMAIN_LABEL_VI[f.domain_group] ?? f.domain_group}
                    </span>
                    {f.policy_flag && POLICY_BADGE[f.policy_flag] && (
                      <span className="text-[10px] px-1.5 py-0.2 rounded font-semibold bg-amber-950/40 text-amber-300 border border-amber-500/40">
                        {POLICY_BADGE[f.policy_flag]}
                      </span>
                    )}
                    {f.is_missing_value && (
                      <span className="text-[10px] px-1.5 py-0.2 rounded border border-cyan-500/30 text-cyan-300">Không có dữ liệu</span>
                    )}
                  </div>
                  <div className="flex items-center gap-3 font-mono">
                    <span className="text-[#8a9d91]">
                      Giá trị: <strong className="text-[#d7e2da]">{formatFeatureValue(f.feature_value)}</strong>
                    </span>
                    <span
                      className={`font-bold ${
                        isRiskIncreasing ? 'text-rose-400' : 'text-emerald-400'
                      }`}
                    >
                      {f.shap_value > 0 ? `+${f.shap_value.toFixed(4)}` : f.shap_value.toFixed(4)}
                    </span>
                  </div>
                </div>

                {/* Contribution bar */}
                <div className="h-2 w-full bg-[#101713] rounded-full overflow-hidden flex">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isRiskIncreasing ? 'bg-gradient-to-r from-orange-500 to-rose-500' : 'bg-gradient-to-r from-teal-500 to-emerald-400'
                    }`}
                    style={{ width: `${Math.max(widthPct, 4)}%` }}
                  ></div>
                </div>

                {/* Description */}
                <p className="text-[11px] text-[#8a9d91] mt-1.5 leading-relaxed">{f.description_vi}</p>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
