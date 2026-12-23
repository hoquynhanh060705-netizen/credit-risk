import React, { useState } from 'react';
import { AlertTriangle, GitBranch } from 'lucide-react';
import type { ResearchRouting, ResearchRouterRow, ResearchWarnings } from '../types';

type CapacityKey = 'capacity_10pct' | 'capacity_20pct';
const CAPACITY: Record<CapacityKey, number> = { capacity_10pct: 0.1, capacity_20pct: 0.2 };
const ROUTER_LABEL: Record<string, string> = {
  grey_zone_pd: 'Vùng xám quanh ngưỡng PD',
  mondrian_conformal_min_p: 'Mondrian Conformal',
  ensemble_disagreement: 'Bất đồng giữa các mô hình',
  random_routing: 'Ngẫu nhiên (đối chứng)',
};
// Validated on #131b17 (dataviz validator): lightness/chroma/contrast PASS, CVD 7.9 WARN -> every zone also carries a text label.
const ZONE_COLOR = { approve: '#059669', review: '#d97706', reject: '#e11d48' };
const BAND_MAX = 0.2;

const pct = (v: number | null | undefined, d = 2) => (v == null ? '—' : `${(v * 100).toFixed(d)}%`);

function routerRows(routing: ResearchRouting, cap: CapacityKey): ResearchRouterRow[] {
  const c = CAPACITY[cap];
  return Object.keys(ROUTER_LABEL).flatMap((name) => routing.routers.filter((r) => r.router === name && r.capacity === c));
}

interface MakerCheckerRoutingPanelProps {
  routing: ResearchRouting;
  warnings: ResearchWarnings;
  initialCapacity?: CapacityKey;
}

export const MakerCheckerRoutingPanel: React.FC<MakerCheckerRoutingPanelProps> = ({ routing: R, warnings: WARN, initialCapacity = 'capacity_10pct' }) => {
  const [cap, setCap] = useState<CapacityKey>(initialCapacity);
  const zone = R.zones[cap];
  const rows = routerRows(R, cap);
  const grey = rows[0];
  const worst = Math.max(...rows.map((r) => r.wrong_decision_rate), R.no_routing.wrong_decision_rate);
  const x = (v: number) => `${(Math.min(v, BAND_MAX) / BAND_MAX) * 100}%`;

  return (
    <section aria-labelledby="routing-title" className="rounded-2xl bg-[#131b17] border border-[#dcffec12] p-5 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3">
        <div>
          <h3 id="routing-title" className="text-sm font-bold text-[#eef4ee] flex items-center gap-2">
            <GitBranch className="w-4 h-4 text-amber-400" /> Mô phỏng phân luồng 3 vùng Maker–Checker
            <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-amber-950/60 text-amber-300 border border-amber-500/40">CHẾ ĐỘ MÔ PHỎNG (SIMULATION_ONLY)</span>
          </h3>
          <p className="text-[11px] font-mono text-amber-300 mt-1">score_source: {R.score_source} ({R.label} / {R.status})</p>
          <p className="text-xs text-[#8a9d91] mt-1">
            Mô phỏng trên {R.n_mature.toLocaleString('vi-VN')} hồ sơ VALIDATION đã đủ thời gian quan sát. Ngưỡng từ chối cơ sở {pct(R.tau_reject)}.
          </p>
        </div>
        <div role="group" aria-label="Công suất duyệt tay" className="flex rounded-xl border border-[#dcffec15] overflow-hidden shrink-0">
          {(Object.keys(CAPACITY) as CapacityKey[]).map((k) => (
            <button key={k} type="button" aria-pressed={cap === k} onClick={() => setCap(k)}
              className={`px-4 py-2 text-xs font-semibold cursor-pointer focus-ring ${cap === k ? 'bg-amber-500/20 text-amber-200' : 'bg-[#0c1210] text-[#b9c8bf] hover:text-[#eef4ee]'}`}>
              Duyệt tay {CAPACITY[k] * 100}%
            </button>
          ))}
        </div>
      </div>

      {/* 3-zone risk spectrum (axis 0-20% PD); widths animate when the review capacity changes */}
      <figure aria-label="Thanh phổ rủi ro 3 vùng theo xác suất vỡ nợ">
        <div className="relative h-9 rounded-lg overflow-hidden flex gap-[2px] bg-[#131b17]">
          <div style={{ width: x(zone.approve_below), backgroundColor: ZONE_COLOR.approve }} title="AUTO_APPROVE"
            className="flex items-center justify-center text-[10px] font-bold text-white px-1 truncate transition-[width] duration-500 ease-out">Xanh: Tự duyệt</div>
          <div style={{ width: `calc(${x(zone.reject_above)} - ${x(zone.approve_below)})`, backgroundColor: ZONE_COLOR.review }} title="MAKER_CHECKER_REVIEW"
            className="flex items-center justify-center text-[10px] font-bold text-white px-1 truncate transition-[width] duration-500 ease-out">Vàng: Duyệt tay 4 mắt</div>
          <div style={{ backgroundColor: ZONE_COLOR.reject }} title="AUTO_REJECT" className="flex-1 flex items-center justify-center text-[10px] font-bold text-white px-1 truncate">Đỏ: Tự từ chối</div>
        </div>
        <figcaption className="mt-1.5 grid grid-cols-3 text-[11px] text-[#d7e2da] font-mono">
          <span>PD &lt; {pct(zone.approve_below)}</span>
          <span className="text-center">{pct(zone.approve_below)} – {pct(zone.reject_above)}</span>
          <span className="text-right">PD &gt; {pct(zone.reject_above)}</span>
        </figcaption>
      </figure>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        {[
          { label: 'Auto ROC-AUC', value: grey.auto_roc_auc.toFixed(4), base: R.no_routing.auto_roc_auc.toFixed(4) },
          { label: 'Tỷ lệ quyết định sai', value: pct(grey.wrong_decision_rate), base: pct(R.no_routing.wrong_decision_rate) },
          { label: 'Bad rate nhóm tự duyệt', value: pct(grey.auto_approve_bad_rate), base: pct(R.no_routing.auto_approve_bad_rate) },
          { label: 'Số hồ sơ chuyển duyệt tay', value: grey.routed.toLocaleString('vi-VN'), base: '0' },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec0d]">
            <div className="text-[10px] uppercase tracking-wider text-[#8a9d91] font-semibold">{k.label}</div>
            <div className="text-xl font-extrabold font-mono text-[#eef4ee] mt-1">{k.value}</div>
            <div className="text-[10px] text-[#7d9386] mt-0.5">Không phân luồng: {k.base}</div>
          </div>
        ))}
      </div>

      {/* H3a: one measure, one series; the no-routing value is a reference line */}
      <figure aria-label="Tỷ lệ quyết định sai theo chiến lược phân luồng" className="space-y-2">
        <div className="text-xs font-semibold text-[#d7e2da]">Tỷ lệ quyết định sai trên phần tự động ở cùng công suất {CAPACITY[cap] * 100}% (thấp hơn là tốt hơn)</div>
        {rows.map((r) => (
          <div key={r.router} className="grid grid-cols-[minmax(0,12rem)_1fr_4rem] items-center gap-3">
            <span className="text-[11px] text-[#d7e2da] truncate">{ROUTER_LABEL[r.router]}</span>
            <div className="relative h-4 rounded-sm bg-[#0c1210]">
              <div className="absolute inset-y-0 left-0 rounded-r-[4px] bg-[#4b8f74]" style={{ width: `${(r.wrong_decision_rate / worst) * 100}%` }}
                title={`${ROUTER_LABEL[r.router]} · sai QĐ ${pct(r.wrong_decision_rate)} · AUC tự động ${r.auto_roc_auc.toFixed(4)} · AUC(tín hiệu→sai) ${r.auc_signal_to_wrong.toFixed(3)}`} />
              <div className="absolute inset-y-[-3px] w-px bg-[#eef4ee]/60" style={{ left: `${(R.no_routing.wrong_decision_rate / worst) * 100}%` }} aria-hidden="true" />
            </div>
            <span className="text-[11px] font-mono text-[#eef4ee] text-right">{pct(r.wrong_decision_rate)}</span>
          </div>
        ))}
        <figcaption className="text-[10px] text-[#7d9386]">Vạch dọc: không phân luồng ({pct(R.no_routing.wrong_decision_rate)}).</figcaption>
      </figure>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <article className="p-3 rounded-xl bg-rose-950/25 border border-rose-500/30 space-y-1">
          <h4 className="text-xs font-bold text-rose-200 flex items-center gap-1.5"><AlertTriangle className="w-3.5 h-3.5" /> Dịch chuyển tỷ lệ vỡ nợ & vi phạm SLA ≤ {pct(WARN.sla.target_bad_rate, 0)}</h4>
          <p className="text-[11px] text-[#d7e2da] leading-relaxed">
            Tỷ lệ vỡ nợ gốc tăng từ {pct(WARN.sla.prior_train_stop)} (TRAIN_STOP) lên {pct(WARN.sla.prior_validation_mature)}, nên ngưỡng đặt trước cho bad rate thực tế {pct(WARN.sla.global.bad_rate)}
            {' '}(CI 95% Clopper-Pearson [{pct(WARN.sla.global.ci95_low)}, {pct(WARN.sla.global.ci95_high)}]); vi phạm ở {WARN.sla.months_in_violation.length}/{WARN.sla.months.length} tháng trưởng thành.
          </p>
        </article>
        <article className="p-3 rounded-xl bg-amber-950/25 border border-amber-500/30 space-y-1">
          <h4 className="text-xs font-bold text-amber-200 flex items-center gap-1.5"><AlertTriangle className="w-3.5 h-3.5" /> Bất đồng mô hình ≠ phát hiện thiếu lịch sử</h4>
          <p className="text-[11px] text-[#d7e2da] leading-relaxed">
            Bất đồng có tín hiệu về sai số hiệu chuẩn (LR deviance {WARN.epistemic.lr_deviance}, p = {WARN.epistemic.lr_p_value}), nhưng AUROC phát hiện hồ sơ thiếu lịch sử / không có hàng xóm đồ thị chỉ
            {' '}{WARN.epistemic.ood_auroc.NO_HISTORY_TOTAL.toFixed(2)} / {WARN.epistemic.ood_auroc.NO_GRAPH_NEIGHBORS.toFixed(2)}: các mô hình cùng co về mức trung bình nên đồng thuận giả tạo.
          </p>
        </article>
        <article className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec15] space-y-1">
          <h4 className="text-xs font-bold text-[#eef4ee] flex items-center gap-1.5"><AlertTriangle className="w-3.5 h-3.5 text-[#8a9d91]" /> Độ nhạy Tuần 0 (01–07/01/2020)</h4>
          <p className="text-[11px] text-[#d7e2da] leading-relaxed">
            Tuần 0 có Gini {WARN.week0.ens_e10_gated_lr.week0_gini.toFixed(4)}, cao bất thường. Độ dốc Gini theo tuần {WARN.week0.ens_e10_gated_lr.ols_slope.toFixed(5)}/tuần;
            bỏ Tuần 0 còn {WARN.week0.ens_e10_gated_lr.slope_without_week0.toFixed(5)}/tuần, gần như phẳng.
          </p>
        </article>
      </div>
    </section>
  );
};
