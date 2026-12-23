import React, { useState } from 'react';
import { Coins, ShieldAlert } from 'lucide-react';
import { asPastServing } from '../utils/servingModel';
import type { CutoffGridPoint, EconomicBenchmarkSnapshot } from '../types';

/** 4-model economic cut-off benchmark (SIMULATION_ONLY). Data comes through props from ModelEvolutionSection, never from the API. */

// Colour only repeats the label in the legend / readout; Champion A is also dashed.
const STYLE: Record<string, { cls: string; dash?: string; short: string }> = {
  champion_a: { cls: 'text-[#8a9d91]', dash: '5 4', short: 'Champion A' },
  v5_clean_platt: { cls: 'text-emerald-400', short: 'V5 Clean' },
  p2_lgbm_seq: { cls: 'text-sky-300', short: 'P2/E09 LightGBM' },
  e08_ens_p2_gnn_tabm: { cls: 'text-amber-300', short: 'E08 Hybrid' },
};
type Metric = 'capture' | 'loss';
const W = 900, H = 300, PAD = { l: 56, r: 24, t: 14, b: 38 };
const X0 = 50, X1 = 100;
const vi = (v: number, d = 2) => v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });
const sign = (v: number, d = 2) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${vi(Math.abs(v), d)}`;

export const EconomicBenchmarkPanel: React.FC<{ data: EconomicBenchmarkSnapshot }> = ({ data }) => {
  const [retention, setRetention] = useState(85);
  const [lgdPct, setLgdPct] = useState(45);
  const [metric, setMetric] = useState<Metric>('loss');

  const idx = data.retention_grid_pct.indexOf(retention);
  const lgd = lgdPct / 100;
  const m = (v: number) => (v * lgd) / 1e6; // original units at LGD = 1 -> million at the chosen LGD
  const value = (p: CutoffGridPoint) => (metric === 'capture' ? p.bad_capture_rate_pct : m(p.avoided_actual_loss_lgd1));
  const unit = metric === 'capture' ? '%' : ' triệu';
  const at = (id: string) => data.models.find((x) => x.id === id)!.points[idx];
  const a = data.attribution.points[idx];

  // chart scale: 4 integer ticks (max is a multiple of 4 x a power of ten)
  const raw = Math.max(...data.models.flatMap((x) => x.points.map(value)));
  const tick4 = 4 * 10 ** Math.floor(Math.log10(Math.max(raw / 4, 1)));
  const maxY = metric === 'capture' ? 100 : Math.ceil(raw / tick4) * tick4; // a capture rate never exceeds 100%
  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  const x = (r: number) => PAD.l + ((r - X0) / (X1 - X0)) * plotW;
  const y = (v: number) => PAD.t + plotH * (1 - v / maxY);
  const pick = (e: React.MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    setRetention(Math.min(X1, Math.max(X0, Math.round((X0 + ((e.clientX - box.left) / box.width) * (X1 - X0)) / 5) * 5)));
  };

  const shareLoss = a.p2_share_of_avoided_loss_pct, shareCapture = a.p2_share_of_bad_capture_pct;
  const none = '— (100% giữ lại)';
  const rng = data.attribution.range_50_95.p2_share_of_avoided_loss_pct;

  return (
    <section aria-labelledby="econ-bench-title" className="rounded-2xl bg-[#131b17] border border-[#dcffec12] p-5 sm:p-6 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
        <div>
          <h2 id="econ-bench-title" className="text-base font-bold text-[#eef4ee] flex items-center gap-2">
            <Coins className="w-5 h-5 text-emerald-400" aria-hidden="true" /> Đối chứng kinh tế 4 mô hình: Champion A → V5 Clean → P2/E09 LightGBM → E08 Hybrid
          </h2>
          <p className="text-xs text-[#8a9d91] mt-1 max-w-3xl leading-relaxed">
            Mỗi mô hình giữ lại cùng một tỷ lệ hồ sơ có PD thấp nhất, rồi so vỡ nợ và tổn thất thực tế. {data.total_cases.toLocaleString('vi-VN')} hồ sơ ·{' '}
            {data.total_defaults.toLocaleString('vi-VN')} ca vỡ nợ · 3 tháng đủ ngày 01–03/2020 (VALIDATION). Cùng quy tắc với giả lập ngưỡng cắt của V5.
          </p>
        </div>
        <span className="px-2.5 py-1 rounded-full text-[11px] font-bold bg-amber-500/15 text-amber-300 border border-amber-500/50 whitespace-nowrap self-start">
          {data.status} · KHÔNG PHỤC VỤ API
        </span>
      </div>

      {/* Controls: instant, computed locally from the pinned snapshot */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="space-y-2">
          <label htmlFor="econ-retention" className="flex justify-between text-xs text-[#d7e2da]">
            <span>Tỷ lệ giữ lại danh mục</span><strong className="font-mono text-[#eef4ee]">{retention}%</strong>
          </label>
          <input id="econ-retention" type="range" min={X0} max={X1} step={5} value={retention} onChange={(e) => setRetention(Number(e.target.value))}
            className="w-full accent-emerald-500 cursor-pointer" />
        </div>
        <div className="space-y-2">
          <label htmlFor="econ-lgd" className="flex justify-between text-xs text-[#d7e2da]">
            <span>Giả định LGD (tỷ lệ tổn thất khi vỡ nợ)</span><strong className="font-mono text-[#eef4ee]">{lgdPct}%</strong>
          </label>
          <input id="econ-lgd" type="range" min={10} max={100} step={5} value={lgdPct} onChange={(e) => setLgdPct(Number(e.target.value))}
            className="w-full accent-emerald-500 cursor-pointer" />
        </div>
      </div>

      {/* Chart: realised metrics only (never expected loss) */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div role="group" aria-label="Chỉ số trên biểu đồ" className="flex flex-wrap gap-2">
            {([['loss', 'Tổn thất thực tế tránh được (triệu)'], ['capture', 'Tỷ lệ bắt được nợ xấu (%)']] as const).map(([k, label]) => (
              <button key={k} type="button" aria-pressed={metric === k} onClick={() => setMetric(k)}
                className={`px-2.5 py-1 rounded-lg border text-[11px] cursor-pointer focus-ring ${metric === k
                  ? 'border-emerald-500/50 bg-emerald-500/20 text-emerald-300 font-semibold' : 'border-[#dcffec20] text-[#d7e2da] hover:border-emerald-500/40'}`}>
                {label}
              </button>
            ))}
          </div>
          <ul className="flex flex-wrap gap-x-4 gap-y-1 text-[11px]" aria-label={`Giá trị tại mức giữ lại ${retention}%`}>
            {data.models.map((md) => (
              <li key={md.id} className={`flex items-center gap-1.5 ${STYLE[md.id].cls}`}>
                <svg width="18" height="6" aria-hidden="true"><line x1="0" x2="18" y1="3" y2="3" stroke="currentColor" strokeWidth={2.5} strokeDasharray={STYLE[md.id].dash} /></svg>
                <span className="font-semibold">{STYLE[md.id].short}</span>
                <span className="font-mono">{vi(value(md.points[idx]), metric === 'capture' ? 1 : 2)}{unit}</span>
              </li>
            ))}
          </ul>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img"
          aria-label={`${metric === 'capture' ? 'Tỷ lệ bắt được nợ xấu' : 'Tổn thất thực tế tránh được'} theo tỷ lệ giữ lại, 4 mô hình; ở ${retention}%: `
            + data.models.map((md) => `${STYLE[md.id].short} ${vi(value(md.points[idx]))}${unit}`).join(', ')}>
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t} className="text-[#8a9d91]">
              <line x1={PAD.l} x2={W - PAD.r} y1={y(maxY * t)} y2={y(maxY * t)} stroke="currentColor" strokeOpacity={0.18} />
              <text x={PAD.l - 6} y={y(maxY * t) + 3} textAnchor="end" fontSize="10" fill="currentColor">{vi(maxY * t, 0)}{metric === 'capture' ? '%' : ''}</text>
            </g>
          ))}
          {data.retention_grid_pct.filter((r) => r % 10 === 0).map((r) => (
            <text key={r} x={x(r)} y={H - PAD.b + 14} textAnchor="middle" fontSize="10" className="text-[#8a9d91]" fill="currentColor">{r}%</text>
          ))}
          <text x={PAD.l + plotW / 2} y={H - 4} textAnchor="middle" fontSize="10" className="text-[#8a9d91]" fill="currentColor">
            Tỷ lệ giữ lại danh mục{metric === 'loss' ? ` · triệu, LGD ${lgdPct}%` : ''}
          </text>
          <line x1={x(retention)} x2={x(retention)} y1={PAD.t} y2={PAD.t + plotH} className="text-[#d7e2da]" stroke="currentColor" strokeWidth={1.5} strokeDasharray="3 3" />
          {data.models.map((md) => (
            <g key={md.id} className={STYLE[md.id].cls}>
              <path d={md.points.map((p, i) => `${i ? 'L' : 'M'}${x(p.retention_pct)},${y(value(p))}`).join(' ')} fill="none" stroke="currentColor"
                strokeWidth={md.id === 'e08_ens_p2_gnn_tabm' ? 2.5 : 2} strokeDasharray={STYLE[md.id].dash} />
              <circle cx={x(retention)} cy={y(value(md.points[idx]))} r={4.5} fill="currentColor" stroke="var(--card-strong, #0c1210)" strokeWidth={2} />
            </g>
          ))}
          <rect x={PAD.l} y={PAD.t} width={plotW} height={plotH} fill="transparent" className="cursor-crosshair" onClick={pick} />
        </svg>
      </div>

      {/* Realised metrics at the chosen retention */}
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <caption className="text-left text-[11px] text-[#8a9d91] pb-1">
            Ở mức giữ lại {retention}% ({at('v5_clean_platt').kept_cases.toLocaleString('vi-VN')} hồ sơ) — xếp hạng chỉ bằng vỡ nợ thực tế
          </caption>
          <thead className="text-[#8a9d91]">
            <tr>
              <th scope="col" className="py-1.5 text-left font-semibold">Mô hình</th>
              <th scope="col" className="py-1.5 text-right font-semibold">Bắt được nợ xấu</th>
              <th scope="col" className="py-1.5 text-right font-semibold">Vỡ nợ phần giữ lại</th>
              <th scope="col" className="py-1.5 text-right font-semibold">Tổn thất tránh được (triệu)</th>
              <th scope="col" className="py-1.5 text-right font-semibold">Ngưỡng PD</th>
            </tr>
          </thead>
          <tbody className="font-mono text-[#d7e2da]">
            {data.models.map((md) => {
              const p = md.points[idx];
              return (
                <tr key={md.id} className="border-t border-[#dcffec10]">
                  <th scope="row" className="py-1.5 text-left font-sans font-semibold text-[#eef4ee]">{md.label}</th>
                  <td className="py-1.5 text-right">{vi(p.bad_capture_rate_pct)}% <span className="text-[#8a9d91]">({p.caught_defaults.toLocaleString('vi-VN')})</span></td>
                  <td className="py-1.5 text-right">{vi(p.kept_default_rate_pct)}%</td>
                  <td className="py-1.5 text-right text-[#eef4ee] font-semibold">{vi(m(p.avoided_actual_loss_lgd1))}</td>
                  <td className="py-1.5 text-right">{vi(p.pd_cutoff * 100)}%</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* ROI: data (Depth-2) vs architecture (Hybrid) */}
      <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/30 p-4 space-y-3">
        <h3 className="text-sm font-bold text-[#eef4ee]">Giá trị đầu tư: Dữ liệu Depth-2 so với Kiến trúc Hybrid (V5 Clean → E08, giữ lại {retention}%)</h3>
        <dl className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div className="rounded-lg bg-[#0c1210] border border-[#dcffec12] p-3">
            <dt className="text-[#8a9d91]">Tổng tổn thất thực tế tránh được thêm (V5 → E08)</dt>
            <dd className="font-mono text-base font-bold text-[#eef4ee] mt-1">{sign(m(a.v5_to_e08_extra_avoided_loss_lgd1))} triệu</dd>
            <dd className="text-[#8a9d91]">{sign(a.v5_to_e08_extra_caught_defaults, 0)} ca nợ xấu bắt thêm · LGD {lgdPct}%</dd>
          </div>
          <div className="rounded-lg bg-[#0c1210] border border-[#dcffec12] p-3">
            <dt className="text-sky-300 font-semibold">P2/E09 LightGBM thuần (dữ liệu Depth-2)</dt>
            <dd className="font-mono text-base font-bold text-[#eef4ee] mt-1">{shareLoss == null ? none : `${vi(shareLoss, 1)}%`}</dd>
            <dd className="text-[#d7e2da]">
              {sign(m(a.v5_to_p2_extra_avoided_loss_lgd1))} triệu · {shareCapture == null ? none : `${vi(shareCapture, 1)}% nợ xấu bắt thêm`}
            </dd>
            <dd className="text-[#8a9d91] mt-1">Không cần PyTorch; giữ được TreeSHAP và ràng buộc đơn điệu SR 11-7.</dd>
          </div>
          <div className="rounded-lg bg-[#0c1210] border border-[#dcffec12] p-3">
            <dt className="text-amber-300 font-semibold">Phần tăng thêm của E08 Hybrid (GATv2 + TabM + ghép mô hình)</dt>
            <dd className="font-mono text-base font-bold text-[#eef4ee] mt-1">{shareLoss == null ? none : `${vi(100 - shareLoss, 1)}%`}</dd>
            <dd className="text-[#d7e2da]">
              {sign(m(a.p2_to_e08_extra_avoided_loss_lgd1))} triệu · {sign(a.p2_to_e08_extra_caught_defaults, 0)} ca nợ xấu
            </dd>
            <dd className="text-[#8a9d91] mt-1">Của toàn bộ kiến trúc, không quy riêng cho mạng đồ thị.</dd>
          </div>
        </dl>
        <p className="text-[11px] text-[#d7e2da] leading-relaxed">
          Trên dải giữ lại 50–95%, P2 chiếm {vi(rng.min_pct, 1)}% (ở {rng.min_at_retention_pct}%) đến {vi(rng.max_pct, 1)}% (ở {rng.max_at_retention_pct}%) phần tổn thất
          tránh được thêm từ V5 → E08. {data.attribution.note_vi}
        </p>
      </div>

      <div role="note" className="rounded-xl border border-[#dcffec15] p-4 text-xs text-[#d7e2da] flex items-start gap-2">
        <ShieldAlert className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" aria-hidden="true" />
        <ul className="space-y-1 list-disc pl-4">
          <li>{asPastServing(data.readonly_policy_note_vi)}</li>
          <li>{data.selection_bias_note_vi}</li>
          <li>{data.ranking_note_vi}</li>
        </ul>
      </div>
    </section>
  );
};
