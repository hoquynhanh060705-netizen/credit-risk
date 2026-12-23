import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState, useEffect } from 'react';
import { AlertTriangle, CheckCircle, ShieldCheck, RefreshCw, BarChart2, Layers, Clock } from 'lucide-react';
import type { BenchmarkOverview, MonitoringStabilityOverview, MonthlyCohortMetric } from '../types';
import { getBenchmarkOverview, getMonitoringStability } from '../api';
import { MonthlyCohortAUCChart } from './MonthlyCohortAUCChart';
import { LAG_SCENARIOS, monthState, shouldProposeRetrain, viMonth, type LagMonthState, type LagScenario } from '../utils/labelLag';

// Same thresholds as credit_risk.mlops.stability.StabilityThresholds (0.10 / 0.25); every badge is derived from the value.
const csiLevel = (v: number) =>
  v < 0.1 ? { label: 'Ít thay đổi', text: 'text-emerald-400', bar: 'bg-emerald-500' }
  : v < 0.25 ? { label: 'Có thay đổi (0.10–0.25)', text: 'text-amber-400', bar: 'bg-amber-500' }
  : { label: 'Thay đổi nhiều (≥ 0.25)', text: 'text-rose-400', bar: 'bg-rose-500' };

const EARLY_SHIFT_MONTH = '2020-04'; // VALIDATION ends on 2020-04-09: this month holds only its first 9 days
const LOW_SAMPLE_DEFAULTS = 200;

/** Early-warning note bound to the VALIDATION month cohorts the API already returns (no quarantined data). */
const EarlyShiftCallout: React.FC<{ cohorts: MonthlyCohortMetric[] }> = ({ cohorts }) => {
  const apr = cohorts.find((c) => c.month === EARLY_SHIFT_MONTH);
  const before = cohorts.filter((c) => c.month < EARLY_SHIFT_MONTH);
  if (!apr || before.length === 0) return null;
  const priorRows = before.reduce((a, c) => a + c.rows, 0);
  const priorRate = (before.reduce((a, c) => a + c.defaults, 0) / priorRows) * 100;
  const aucs = before.map((c) => c.auc_challenger);
  const vi = (v: number, d: number) => v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });
  return (
    <div role="note" className="rounded-2xl border border-amber-500/40 bg-amber-950/30 p-5 text-xs text-amber-100 leading-relaxed">
      <h3 className="text-sm font-bold text-amber-100 flex flex-wrap items-center gap-2">
        <AlertTriangle className="w-4 h-4 text-amber-300" aria-hidden="true" />
        Tín hiệu dịch chuyển sớm (04/2020 — VALIDATION)
        {apr.defaults < LOW_SAMPLE_DEFAULTS && (
          <span className="px-1.5 py-0.5 rounded border border-dashed border-amber-400/60 text-[10px] font-semibold">ít mẫu: {apr.defaults} ca vỡ nợ</span>
        )}
      </h3>
      <p className="mt-2">
        Ngay 9 ngày đầu tháng 4/2020 chỉ có <strong className="font-mono">{apr.rows.toLocaleString('vi-VN')}</strong> hồ sơ, tỷ lệ nợ xấu thực tế{' '}
        <strong className="font-mono">{vi(apr.default_rate_pct, 2)}%</strong> ({apr.defaults} ca), so với <span className="font-mono">{vi(priorRate, 2)}%</span> của{' '}
        {before.length} tháng trước. ROC-AUC của {SERVING_MODEL_LABEL} còn <strong className="font-mono">{apr.auc_challenger.toFixed(4)}</strong>{' '}
        (các tháng trước: {Math.min(...aucs).toFixed(4)}–{Math.max(...aucs).toFixed(4)}).
      </p>
      <p className="mt-1.5 text-amber-200/90">
        Hệ thống giám sát đã thấy dấu hiệu đứt gãy ngay đầu tháng 4, trước khi mở tập kiểm tra cách ly. Đây chỉ là tín hiệu cảnh báo trên một mẫu nhỏ, chưa đủ để kết luận.
      </p>
    </div>
  );
};

const STATE_NOTE: Record<Exclude<LagMonthState, 'MATURED'>, string> = {
  LABEL_PENDING: 'Đang chờ nhãn đáo hạn',
  NOT_YET_OBSERVED: 'Chưa xảy ra tại mốc quan sát',
};

/** Wave 3 Slice 3C: AUC only for months with matured labels (<= T - L); CSI warnings stay visible for every month <= T. */
const LabelLagPanel: React.FC<{
  scenario: LagScenario;
  onChange: (key: string) => void;
  cohorts: MonthlyCohortMetric[];
  trend: MonitoringStabilityOverview['temporal_trend'];
}> = ({ scenario, onChange, cohorts, trend }) => {
  const { asOf, lag } = scenario;
  const matured = cohorts.filter((c) => monthState(c.month, asOf, lag) === 'MATURED');
  const hidden = cohorts.filter((c) => monthState(c.month, asOf, lag) !== 'MATURED');
  const observed = trend.filter((t) => monthState(t.period, asOf, lag) !== 'NOT_YET_OBSERVED');
  const warnings = observed.map((t) => t.warning_count ?? 0);
  const propose = shouldProposeRetrain(observed.map((t) => monthState(t.period, asOf, lag)), warnings);
  return (
    <div className="space-y-4">
      <fieldset className="bg-[#131b17] p-5 rounded-2xl border border-[#dcffec12] shadow-lg">
        <legend className="sr-only">Giả lập độ trễ nhãn</legend>
        <h3 className="text-sm font-bold text-[#eef4ee] flex items-center gap-2">
          <Clock className="w-4 h-4 text-emerald-400" aria-hidden="true" />
          Giả lập độ trễ nhãn thực tế (Label Lag Window)
        </h3>
        <p className="text-xs text-[#8a9d91] mt-1">
          Nhãn vỡ nợ chỉ đáo hạn sau một thời gian: đứng ở cuối tháng T với độ trễ L tháng, CSI đầu vào có ngay cho mọi tháng ≤ T,
          còn AUC chỉ đo được cho các tháng ≤ T − L. Thẻ KPI và bảng đặc trưng bên dưới vẫn là tổng hợp toàn giai đoạn 01–04/2020.
        </p>
        <div role="radiogroup" aria-label="Mốc giả lập độ trễ nhãn" className="mt-3 flex flex-wrap gap-2">
          {LAG_SCENARIOS.map((s) => (
            <button
              key={s.key}
              type="button"
              role="radio"
              aria-checked={s.key === scenario.key}
              onClick={() => onChange(s.key)}
              className={`px-3 py-1.5 rounded-xl text-xs font-semibold border transition-colors cursor-pointer focus-ring ${
                s.key === scenario.key ? 'bg-emerald-500/20 border-emerald-500/50 text-emerald-200' : 'bg-[#0c1210] border-[#dcffec15] text-[#8a9d91] hover:text-[#eef4ee]'
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>
        {hidden.length > 0 && (
          <ul className="mt-3 flex flex-wrap gap-2 text-[11px]" aria-label="Các tháng chưa có AUC">
            {hidden.map((c) => {
              const st = monthState(c.month, asOf, lag) as Exclude<LagMonthState, 'MATURED'>;
              return (
                <li key={c.month} className={`px-2 py-1 rounded-lg border border-dashed ${st === 'LABEL_PENDING' ? 'border-amber-500/50 text-amber-200' : 'border-[#dcffec25] text-[#8a9d91]'}`}>
                  {viMonth(c.month)}: {STATE_NOTE[st]}{st === 'LABEL_PENDING' ? ` — Label Lag ${lag} tháng` : ''}
                </li>
              );
            })}
          </ul>
        )}
      </fieldset>

      {matured.length > 0 ? <MonthlyCohortAUCChart cohorts={matured} /> : <p className="text-xs text-[#8a9d91]">Chưa có tháng nào đủ nhãn để đo AUC.</p>}
      {scenario.lag === 0 && scenario.asOf >= EARLY_SHIFT_MONTH && <EarlyShiftCallout cohorts={cohorts} />}

      {propose && (
        <div role="alert" className="rounded-2xl border border-rose-500/40 bg-rose-950/30 p-5 text-xs text-rose-100 leading-relaxed">
          <h3 className="text-sm font-bold flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-300" aria-hidden="true" />
            Đề xuất kích hoạt quy trình tái huấn luyện, chờ phê duyệt (Human-in-the-Loop Retrain Proposal — SR 11-7)
          </h3>
          <p className="mt-2">
            Tại cuối {viMonth(asOf)}, {hidden.filter((c) => monthState(c.month, asOf, lag) === 'LABEL_PENDING').length} / {observed.length} tháng đã quan sát
            chưa có nhãn để đo AUC, trong khi số đặc trưng CSI cần xem xét tăng{' '}
            <strong className="font-mono">{warnings.join(' → ')}</strong> ({observed.map((t) => viMonth(t.period)).join(', ')}).
          </p>
          <p className="mt-1.5 text-rose-200/90">
            Đây chỉ là khuyến nghị quản trị gửi Quản trị Rủi ro Mô hình: hệ thống không tự huấn luyện lại, không đổi mô hình đang vận hành hay ngưỡng phục vụ.
          </p>
        </div>
      )}
    </div>
  );
};

export const MonitoringView: React.FC = () => {
  const [data, setData] = useState<MonitoringStabilityOverview | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lagKey, setLagKey] = useState(LAG_SCENARIOS[0].key);
  const scenario = LAG_SCENARIOS.find((s) => s.key === lagKey) ?? LAG_SCENARIOS[0];

  const loadStability = () => {
    setLoading(true);
    setError(null);
    Promise.all([getMonitoringStability(), getBenchmarkOverview()])
      .then(([stab, bench]) => {
        setData(stab);
        setBenchmark(bench);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadStability();
  }, []);

  return (
    <div className="space-y-6">
      {/* Title */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold text-[#eef4ee] tracking-tight">
              Theo dõi mức thay đổi phân phối dữ liệu
            </h1>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
              BÁO CÁO LỊCH SỬ
            </span>
          </div>
          <p className="text-xs text-[#8a9d91] mt-1">
            So sánh phân phối điểm và đặc điểm hồ sơ giữa các nhóm dữ liệu lịch sử. <strong className="text-[#d7e2da]">PSI</strong> đo độ ổn định của điểm dự báo tổng thể (&lt; 0,10 là ổn định); <strong className="text-[#d7e2da]">CSI</strong> đo biến động của từng đặc trưng đầu vào — một vài đặc trưng có thể dịch chuyển mạnh trong khi điểm tổng thể vẫn ổn định.
          </p>
          {data?.reference_split && (
            <p className="text-xs text-emerald-200/90 mt-1">
              Mốc tham chiếu: tập huấn luyện {data.reference_split} ({data.reference_period}) · Tập đánh giá: {data.evaluation_split} ({data.evaluation_period}),
              cùng giai đoạn với biểu đồ AUC theo tháng bên dưới. Không dùng tập kiểm tra cách ly.
            </p>
          )}
        </div>
        <button
          onClick={loadStability}
          disabled={loading}
          className="flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-[#eef4ee] bg-[#131b17] hover:bg-[#1a2520] border border-[#dcffec15] rounded-xl transition-colors cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 text-emerald-400 ${loading ? 'animate-spin' : ''}`} />
          Làm mới chỉ số
        </button>
      </div>

      {loading ? (
        <div className="py-24 text-center bg-[#131b17] rounded-2xl border border-[#dcffec10]">
          <RefreshCw className="w-8 h-8 animate-spin text-emerald-400 mx-auto mb-2" />
          <p className="text-sm font-medium text-[#8a9d91]">Đang tính toán phân phối ổn định quần thể...</p>
        </div>
      ) : error || !data ? (
        <div className="py-12 text-center text-rose-400 bg-[#131b17] rounded-2xl border border-rose-500/20">
          <AlertTriangle className="w-8 h-8 mx-auto mb-2 text-rose-400" />
          <p className="text-sm font-semibold">Dữ liệu chưa khả dụng</p>
        </div>
      ) : (
        <>
          {/* Key Stability KPIs */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-[#131b17] p-5 rounded-2xl border border-[#dcffec12] shadow-lg">
              <span className="text-[11px] font-semibold text-[#8a9d91] uppercase tracking-wider">Trạng thái dịch chuyển</span>
              <div className="flex items-center gap-2 mt-2">
                <span className={`text-2xl font-black ${
                  data.status === 'STABLE' ? 'text-emerald-400' :
                  data.status === 'MODERATE_SHIFT' ? 'text-amber-400' : 'text-rose-400'
                }`}>
                  {data.status === 'STABLE' ? 'Ít thay đổi' : data.status === 'MODERATE_SHIFT' ? 'Có thay đổi' : 'Cần kiểm tra'}
                </span>
                {data.status === 'STABLE' && <CheckCircle className="w-5 h-5 text-emerald-400" />}
              </div>
              <p className="text-xs text-[#8a9d91] mt-1">Đánh giá theo CSI trung bình: <span className="font-mono">{data.slice_label}</span></p>
            </div>

            <div className="bg-[#131b17] p-5 rounded-2xl border border-[#dcffec12] shadow-lg">
              <span className="text-[11px] font-semibold text-[#8a9d91] uppercase tracking-wider">CSI trung bình của đặc điểm</span>
              <div className="flex items-baseline gap-2 mt-2">
                <span className="text-2xl font-black font-mono text-[#eef4ee]">{data.mean_csi.toFixed(4)}</span>
                <span className={`text-xs font-semibold ${csiLevel(data.mean_csi).text}`}>{csiLevel(data.mean_csi).label}</span>
              </div>
              <p className="text-xs text-[#8a9d91] mt-1">Chỉ số ổn định trung bình</p>
            </div>

            <div className="bg-[#131b17] p-5 rounded-2xl border border-[#dcffec12] shadow-lg">
              <span className="text-[11px] font-semibold text-[#8a9d91] uppercase tracking-wider">CSI cao nhất của đặc điểm</span>
              <div className="flex items-baseline gap-2 mt-2">
                <span className={`text-2xl font-black font-mono ${csiLevel(data.max_csi).text}`}>{data.max_csi.toFixed(4)}</span>
                <span className={`text-xs font-semibold ${csiLevel(data.max_csi).text}`}>{csiLevel(data.max_csi).label}</span>
              </div>
              <p className="text-xs text-[#8a9d91] mt-1">Biến thay đổi nhiều nhất: <span className="text-[#d7e2da]">{data.top_drifting_features[0]?.display_name_vi ?? data.top_drifting_features[0]?.feature ?? '—'}</span></p>
            </div>

            <div className="bg-[#131b17] p-5 rounded-2xl border border-[#dcffec12] shadow-lg">
              <span className="text-[11px] font-semibold text-[#8a9d91] uppercase tracking-wider">Phân bổ sức khỏe biến</span>
              <div className="flex flex-wrap items-center gap-2 mt-2 text-xs font-bold">
                <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">{data.stable_count} ít thay đổi</span>
                <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300">{data.warning_count} cần xem xét</span>
                <span className="px-2 py-0.5 rounded bg-rose-500/20 text-rose-300">{data.critical_count} thay đổi nhiều</span>
              </div>
              <p className="text-xs text-[#8a9d91] mt-1">{data.total_features} đặc trưng được theo dõi</p>
            </div>
          </div>

          {/* Chart 6: Temporal OOT Cohort AUC Trend */}
          {benchmark && (benchmark.monthly_cohorts?.length ?? 0) > 0
            ? <LabelLagPanel scenario={scenario} onChange={setLagKey} cohorts={benchmark.monthly_cohorts ?? []} trend={data.temporal_trend} />
            : <p>Dữ liệu chưa khả dụng</p>}

          {/* Temporal Cohort Trend & Thresholds */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-8 bg-[#131b17] p-6 rounded-2xl border border-[#dcffec12] shadow-lg">
              <h3 className="text-sm font-bold text-[#eef4ee] mb-1 flex items-center gap-2">
                <BarChart2 className="w-4 h-4 text-emerald-400" />
                Xu Hướng Dịch Chuyển Theo Tháng Quyết Định
              </h3>
              <p className="text-xs text-[#8a9d91] mb-6">
                CSI trung bình của từng tháng {data.evaluation_split ?? ''} so với mốc {data.reference_split ?? 'tham chiếu'}:
              </p>

              <div className="space-y-4">
                {data.temporal_trend.map((t) => monthState(t.period, scenario.asOf, scenario.lag) === 'NOT_YET_OBSERVED' ? (
                  <p key={t.period} className="text-xs text-[#8a9d91] border border-dashed border-[#dcffec20] rounded-lg px-3 py-2">
                    Tháng {t.period}: {STATE_NOTE.NOT_YET_OBSERVED} (cuối {viMonth(scenario.asOf)}).
                  </p>
                ) : (
                  <div key={t.period} className="space-y-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-[#eef4ee] font-semibold">
                        Tháng {t.period}{t.rows != null && <span className="font-normal text-[#8a9d91]"> · {t.rows.toLocaleString('vi-VN')} hồ sơ</span>}
                      </span>
                      <span className="font-mono text-[#8a9d91]">
                        CSI trung bình: <strong className={csiLevel(t.mean_csi).text}>{t.mean_csi.toFixed(4)}</strong>
                        {t.warning_count != null && <> · {t.warning_count} cần xem xét</>} ({t.critical_count} đặc điểm thay đổi nhiều)
                      </span>
                    </div>
                    <div className="w-full bg-[#0c1210] h-2.5 rounded-full overflow-hidden border border-[#dcffec08]">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${csiLevel(t.mean_csi).bar}`}
                        style={{ width: `${Math.min(t.mean_csi * 400, 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="lg:col-span-4 bg-[#131b17] p-6 rounded-2xl border border-[#dcffec12] shadow-lg space-y-4">
              <h3 className="text-sm font-bold text-[#eef4ee] flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                Theo dõi rủi ro tham khảo
              </h3>

              <div className="space-y-3 text-xs">
                <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-[#d7e2da]">
                  <span className="font-bold text-emerald-300 block mb-0.5">PSI / CSI &lt; 0.10 — ỔN ĐỊNH</span>
                  <span>Phân phối điểm thay đổi ít theo ngưỡng tham khảo; không suy ra độ tin cậy của từng dự báo.</span>
                </div>

                <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/20 text-[#d7e2da]">
                  <span className="font-bold text-amber-300 block mb-0.5">0.10 &le; PSI / CSI &lt; 0.25 — CẢNH BÁO NHẸ</span>
                  <span>Có sự thay đổi phân phối ở một số đặc trưng; cần rà soát các biến cảnh báo.</span>
                </div>

                <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/20 text-[#d7e2da]">
                  <span className="font-bold text-rose-300 block mb-0.5">PSI / CSI &ge; 0.25 — DỊCH CHUYỂN NGHIÊM TRỌNG</span>
                  <span>Phân phối thay đổi nhiều theo ngưỡng tham khảo; cần chuyên viên kiểm tra nguyên nhân.</span>
                </div>
              </div>
            </div>
          </div>

          {/* Top Drifting Features Table */}
          <div className="bg-[#131b17] rounded-2xl border border-[#dcffec12] shadow-lg overflow-hidden">
            <div className="p-5 border-b border-[#dcffec10] flex items-center justify-between">
              <div>
                <h3 className="text-sm font-bold text-[#eef4ee] flex items-center gap-2">
                  <Layers className="w-4 h-4 text-emerald-400" />
                  Các đặc điểm thay đổi phân phối nhiều nhất (theo CSI)
                </h3>
                <p className="text-xs text-[#8a9d91]">So với mốc {data.reference_split ?? 'tham chiếu'}; tỷ lệ thiếu ghi dạng mốc → tập đánh giá. Thiếu 100% ở tập đánh giá nghĩa là nguồn dữ liệu của biến không còn được cung cấp, không phải khách hàng thay đổi hành vi.</p>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#0e1612] border-b border-[#dcffec10] text-[#8a9d91] font-semibold">
                  <tr>
                    <th className="py-3 px-4">Tên đặc trưng</th>
                    <th className="py-3 px-4">Chỉ số CSI</th>
                    <th className="py-3 px-4">Tỷ lệ dữ liệu thiếu</th>
                    <th className="py-3 px-4">Trạng thái ổn định</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#dcffec08] text-[#d7e2da]">
                  {data.top_drifting_features.map((f) => (
                    <tr key={f.feature} className="hover:bg-[#18231e] transition-colors">
                      <td className="py-3 px-4">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="font-medium text-[#eef4ee]">{f.display_name_vi ?? f.feature}</span>
                          {f.domain_vi && <span className="px-1.5 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/25 text-[10px] text-emerald-300">{f.domain_vi}</span>}
                        </div>
                        {f.display_name_vi && <div className="font-mono text-[10px] text-[#8a9d91] mt-0.5">{f.feature}</div>}
                      </td>
                      <td className={`py-3 px-4 font-mono font-bold ${csiLevel(f.csi).text}`}>
                        {f.csi.toFixed(4)}
                      </td>
                      <td className="py-3 px-4 text-[#8a9d91] font-mono whitespace-nowrap">
                        {f.baseline_missing_rate != null && `${(f.baseline_missing_rate * 100).toFixed(1)}% → `}{(f.missing_rate * 100).toFixed(1)}%
                        {f.missing_rate === 1 && (f.baseline_missing_rate ?? 1) < 1 && <span className="ml-1.5 text-rose-300 font-sans">nguồn dữ liệu mất</span>}
                      </td>
                      <td className="py-3 px-4">
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                          f.status === 'STABLE' ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30' :
                          f.status === 'MODERATE_SHIFT' ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30' :
                          'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                        }`}>
                          {f.status === 'STABLE' ? 'Ít thay đổi' : f.status === 'MODERATE_SHIFT' ? 'Có thay đổi' : 'Cần kiểm tra'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
