import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState, useEffect } from 'react';
import {
  Layers,
  Sparkles,
  Cpu,
} from 'lucide-react';
import { LiveServingBadge } from './LiveServingBadge';
import type { BenchmarkOverview, PortfolioInsightsResponse } from '../types';
import { getBenchmarkOverview, getPortfolioInsights } from '../api';
import { DecileCalibrationChart } from './DecileCalibrationChart';
import { GlobalFeatureImportanceChart } from './GlobalFeatureImportanceChart';
import { MonthlyCohortAUCChart } from './MonthlyCohortAUCChart';
import { EconomicBenchmarkSection, LockboxTestSection, ModelEvolutionSection } from './ModelEvolutionSection';
import { aucDeltaNote, fmtDelta } from '../utils/metricDelta';

export const ComparatorView: React.FC = () => {
  const [benchmark, setBenchmark] = useState<BenchmarkOverview | null>(null);
  const [insights, setInsights] = useState<PortfolioInsightsResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const loadData = () => {
    setLoading(true);
    Promise.all([getBenchmarkOverview(), getPortfolioInsights()])
      .then(([bench, portfolio]) => { setBenchmark(bench); setInsights(portfolio); })
      .catch(() => { setBenchmark(null); setInsights(null); })
      .finally(() => setLoading(false));
  };
  useEffect(() => { loadData(); }, []);

  if (loading) return <div className="p-6">Đang tải dữ liệu...</div>;
  if (!benchmark || !insights) return <div className="p-6">
    <p>Dữ liệu chưa khả dụng</p>
    <button type="button" onClick={loadData}>Thử lại</button>
  </div>;

  return (
    <div className="space-y-6">
      {/* Title Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold text-[#eef4ee] tracking-tight">
              Đối chiếu Mô hình Chuẩn cũ và Mô hình Đang vận hành
            </h1>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
              KẾT QUẢ KIỂM TRA CHÍNH · CÁCH CHIA DỮ LIỆU A
            </span>
          </div>
          <p className="text-xs text-[#8a9d91] mt-1">
            So sánh khả năng phân biệt rủi ro của Champion A và {SERVING_MODEL_LABEL} trên {benchmark.validation_sample_size.toLocaleString('vi-VN')} hồ sơ lịch sử dùng để kiểm tra mô hình.
          </p>
          <p className="text-xs text-amber-200 mt-2">
            Kết quả chính và số liệu theo tháng dùng cách chia dữ liệu A.{benchmark.parity_b_challenger_roc_auc != null && ' Cách chia B chỉ để đối chiếu bổ sung.'} Thông tin tại thời điểm xét hồ sơ chưa được xác minh đầy đủ; chưa cho phép triển khai mô hình.
          </p>
          <details className="text-xs text-[#8a9d91] mt-2">
            <summary className="cursor-pointer focus-ring">Thông tin nguồn và phiên bản</summary>
            <p className="mt-1">Nguồn: {benchmark.challenger_provenance?.dataset_source ?? 'chưa rõ'} · bản dữ liệu: {benchmark.challenger_provenance?.release ?? 'chưa rõ'} · mô hình: {benchmark.challenger_provenance?.model_identity ?? 'chưa rõ'}.</p>
            {benchmark.parity_b_challenger_roc_auc != null && <p>Kết quả bổ sung theo cách chia B: AUC {benchmark.parity_b_challenger_roc_auc.toFixed(6)}.</p>}
          </details>
        </div>
      </div>

      {/* Head-to-Head Comparison Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Champion A Card */}
        <div className="relative rounded-2xl bg-[#131b17] border border-[#dcffec15] p-6 shadow-xl overflow-hidden">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-slate-800/80 border border-slate-700/60 flex items-center justify-center text-slate-300">
                <Cpu className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-base font-bold text-[#eef4ee]">Mô hình Chuẩn cũ</h3>
                <p className="text-xs text-[#8a9d91] font-mono">mã: Champion A</p>
              </div>
            </div>
            <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-300 border border-slate-700">
              Mô hình đối chứng lịch sử
            </span>
          </div>

          <div className="grid grid-cols-3 gap-3 my-6">
            <div className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec08]">
              <span className="text-[11px] text-[#8a9d91] block">AUC (khả năng phân biệt, kết quả chính)</span>
              <span className="text-xl font-bold font-mono text-[#d7e2da]">
                {benchmark.champion_roc_auc.toFixed(4)}
              </span>
            </div>
            <div className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec08]">
              <span className="text-[11px] text-[#8a9d91] block">Hệ số Gini</span>
              <span className="text-xl font-bold font-mono text-[#d7e2da]">
                {((benchmark.champion_roc_auc - 0.5) * 2).toFixed(4)}
              </span>
            </div>
            <div className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec08]">
              <span className="text-[11px] text-[#8a9d91] block">Số biến số</span>
              <span className="text-xl font-bold font-mono text-[#d7e2da]">
                {benchmark.champion_predictors ?? 'Dữ liệu chưa khả dụng'}
              </span>
            </div>
          </div>

          <div className="space-y-2 text-xs text-[#8a9d91] border-t border-[#dcffec10] pt-4">
            <div className="flex justify-between py-1">
              <span>Kiến trúc mô hình:</span>
              <span className="text-[#eef4ee] font-medium">LightGBM (thiết lập gốc)</span>
            </div>
            <div className="flex justify-between py-1">
              <span>Độ trễ trung bình suy luận:</span>
              <span className="text-[#eef4ee] font-medium font-mono">Dữ liệu chưa khả dụng</span>
            </div>
            <div className="flex justify-between py-1">
              <span>Thông tin có sẵn tại thời điểm xét hồ sơ:</span>
              <span className="text-amber-400 font-medium">Chưa xác minh đầy đủ</span>
            </div>
          </div>
        </div>

        {/* Serving model card */}
        <div className="relative rounded-2xl bg-gradient-to-br from-[#13221b] to-[#131b17] border-2 border-emerald-500/40 p-6 shadow-xl overflow-hidden">
          <div className="absolute top-0 right-0 w-32 h-32 bg-emerald-500/10 rounded-full blur-2xl pointer-events-none" />
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center text-emerald-400">
                <Sparkles className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-base font-bold text-[#eef4ee] flex items-center gap-2">
                  Mô hình Đang vận hành (LightGBM {benchmark.challenger_predictors ?? '—'} biến)
                  <LiveServingBadge />
                </h3>
                <p className="text-xs text-emerald-400/80 font-mono">mã: {SERVING_MODEL_LABEL}</p>
              </div>
            </div>
            <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
              Đang phục vụ trên API hỗ trợ thẩm định — chưa thay thế chính thức hệ thống lõi
            </span>
          </div>

          <div className="grid grid-cols-3 gap-3 my-6">
            <div className="p-3 rounded-xl bg-[#0c1210] border border-emerald-500/20">
              <span className="text-[11px] text-emerald-300/80 block">AUC (kết quả chính)</span>
              <div className="flex items-baseline gap-1">
                <span className="text-xl font-bold font-mono text-emerald-400">
                  {benchmark.challenger_roc_auc.toFixed(4)}
                </span>
                <span className="text-[11px] font-bold text-emerald-400" title={aucDeltaNote(benchmark.champion_roc_auc, benchmark.challenger_roc_auc)}>
                  ({fmtDelta(benchmark.auc_delta)} điểm AUC)
                </span>
              </div>
            </div>
            <div className="p-3 rounded-xl bg-[#0c1210] border border-emerald-500/20">
              <span className="text-[11px] text-emerald-300/80 block">Hệ số Gini</span>
              <span className="text-xl font-bold font-mono text-emerald-400">
                {((benchmark.challenger_roc_auc - 0.5) * 2).toFixed(4)}
              </span>
            </div>
            <div className="p-3 rounded-xl bg-[#0c1210] border border-emerald-500/20">
              <span className="text-[11px] text-emerald-300/80 block">Số biến số</span>
              <span className="text-xl font-bold font-mono text-emerald-400">
                {benchmark.challenger_predictors ?? 'Dữ liệu chưa khả dụng'}
              </span>
            </div>
          </div>

          <div className="space-y-2 text-xs text-[#8a9d91] border-t border-[#dcffec10] pt-4">
            <div className="flex justify-between py-1">
              <span>Kiến trúc mô hình:</span>
              <span className="text-emerald-300 font-medium">LightGBM (thiết lập đã điều chỉnh)</span>
            </div>
            <div className="flex justify-between py-1">
              <span>Độ trễ trung bình suy luận:</span>
              <span className="text-emerald-300 font-medium font-mono">Dữ liệu chưa khả dụng</span>
            </div>
            <div className="flex justify-between py-1">
              <span>Kết quả xác nhận độc lập:</span>
              <a href="#lockbox-test-title" className="text-emerald-300 font-medium underline focus-ring">Xem mục LOCKBOX TEST bên dưới</a>
            </div>
          </div>
        </div>
      </div>

      {/* Detailed Technical Comparison Table */}
      <div className="rounded-2xl bg-[#131b17] border border-[#dcffec12] p-6 shadow-xl">
        <h3 className="text-base font-bold text-[#eef4ee] mb-4 flex items-center gap-2">
          <Layers className="w-4 h-4 text-emerald-400" />
          Bảng Ma Trận Kỹ Thuật Chi Tiết
        </h3>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#dcffec15] text-[#8a9d91]">
                <th className="pb-3 font-semibold">Chỉ số / Tiêu chuẩn</th>
                <th className="pb-3 font-semibold">Mô hình Chuẩn cũ (Champion A)</th>
                <th className="pb-3 font-semibold text-emerald-400">Mô hình Đang vận hành · {SERVING_MODEL_LABEL}, {benchmark.challenger_predictors ?? '—'} biến</th>
                <th className="pb-3 font-semibold">Chênh lệch (Δ)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#dcffec08] text-[#d7e2da]">
              {([
                ['ROC-AUC', benchmark.champion_roc_auc, benchmark.challenger_roc_auc],
                ['Gini', benchmark.champion_gini, benchmark.challenger_gini],
                ['KS', benchmark.champion_ks, benchmark.challenger_ks],
                ['Brier', benchmark.champion_brier, benchmark.challenger_brier],
                ['PR-AUC', benchmark.champion_pr_auc, benchmark.challenger_pr_auc],
              ] as const).map(([label, champion, challenger]) => (
                <tr key={label}>
                  <td className="py-3">{label}</td>
                  <td className="py-3 font-mono">{champion == null ? 'Dữ liệu chưa khả dụng' : champion.toFixed(4)}</td>
                  <td className="py-3 font-mono">{challenger == null ? 'Dữ liệu chưa khả dụng' : challenger.toFixed(4)}</td>
                  <td className="py-3 font-mono" title={label === 'ROC-AUC' ? aucDeltaNote(benchmark.champion_roc_auc, benchmark.challenger_roc_auc) : undefined}>
                    {champion == null || challenger == null ? '?' : fmtDelta(challenger - champion)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* One-shot Lockbox TEST (DEC-FINAL-TEST-001): read-only result, data passed as props from the research snapshot */}
      <LockboxTestSection />

      {/* 4-model economic cut-off benchmark (SIMULATION_ONLY, VALIDATION 01-03/2020): research snapshot via props, never the API */}
      <EconomicBenchmarkSection />

      {/* Chart 4: 10-Decile Lift & Calibration Curve */}
      <DecileCalibrationChart data={insights?.decile_calibration} />

      {/* Chart 5 & 6 Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Chart 5: Global Feature Importance */}
        <GlobalFeatureImportanceChart features={benchmark?.top_features} />

        {/* Chart 6: Monthly Cohort AUC Trend */}
        <MonthlyCohortAUCChart cohorts={benchmark?.monthly_cohorts} />
      </div>

      {/* Research ladder E01 -> E10 (static, SHA-verified snapshot; never used for live scoring) */}
      <ModelEvolutionSection />
    </div>
  );
};
