import { SERVING_MODEL_LABEL, SERVING_MODEL_SHORT } from '../utils/servingModel';
import React, { useEffect, useState } from 'react';
import { SlidersHorizontal, ShieldAlert } from 'lucide-react';
import type { CutoffGridPoint, CutoffSimulationResponse } from '../types';
import { getCutoffSimulation } from '../api';

const PRESETS: [number, string][] = [[95, 'Mở rộng'], [85, 'Cân bằng'], [75, 'Thận trọng']];
const W = 900, H = 300, PAD = { l: 48, r: 130, t: 14, b: 38 };
const X0 = 50, X1 = 100;
const vi = (v: number, d = 2) => v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });
const sign = (v: number, d = 2) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${vi(Math.abs(v), d)}`;

/** Trade-off curves: x = retention %, y = bad capture %, one line per model, cursor synced with the slider. */
const TradeoffChart: React.FC<{ v5: CutoffGridPoint[]; ch: CutoffGridPoint[]; retention: number; onPick: (r: number) => void }> = ({ v5, ch, retention, onPick }) => {
  const pts = (c: CutoffGridPoint[]) => c.filter((p) => p.retention_pct >= X0);
  const maxY = Math.ceil(Math.max(...pts(v5).map((p) => p.bad_capture_rate_pct), ...pts(ch).map((p) => p.bad_capture_rate_pct)) / 20) * 20; // 4 round steps
  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  const x = (r: number) => PAD.l + ((r - X0) / (X1 - X0)) * plotW;
  const y = (v: number) => PAD.t + plotH * (1 - v / maxY);
  const path = (c: CutoffGridPoint[]) => pts(c).map((p, i) => `${i ? 'L' : 'M'}${x(p.retention_pct)},${y(p.bad_capture_rate_pct)}`).join(' ');
  const at = (c: CutoffGridPoint[]) => c[retention - 1];
  const pick = (e: React.MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    onPick(Math.round(X0 + ((e.clientX - box.left) / box.width) * (X1 - X0)));
  };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img"
      aria-label={`Đường đánh đổi: tỷ lệ bắt nợ xấu theo tỷ lệ giữ lại. Ở ${retention}%: ${SERVING_MODEL_SHORT} ${vi(at(v5).bad_capture_rate_pct)}%, Champion A ${vi(at(ch).bad_capture_rate_pct)}%`}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(maxY * t)} y2={y(maxY * t)} className="text-[#8a9d91]" stroke="currentColor" strokeOpacity={0.18} />
          <text x={PAD.l - 6} y={y(maxY * t) + 3} textAnchor="end" fontSize="10" className="text-[#8a9d91]" fill="currentColor">{Math.round(maxY * t)}%</text>
        </g>
      ))}
      {[50, 60, 70, 80, 90, 100].map((r) => (
        <text key={r} x={x(r)} y={H - PAD.b + 14} textAnchor="middle" fontSize="10" className="text-[#8a9d91]" fill="currentColor">{r}%</text>
      ))}
      <text x={PAD.l + plotW / 2} y={H - 4} textAnchor="middle" fontSize="10" className="text-[#8a9d91]" fill="currentColor">Tỷ lệ giữ lại danh mục</text>
      <path d={path(ch)} fill="none" className="text-[#8a9d91]" stroke="currentColor" strokeWidth={2} strokeDasharray="5 4" />
      <path d={path(v5)} fill="none" className="text-emerald-400" stroke="currentColor" strokeWidth={2} />
      {/* direct labels at the left end (curves converge to 0 at 100%) */}
      <text x={x(X0) + 6} y={y(pts(v5)[0].bad_capture_rate_pct) - 10} fontSize="11" className="text-[#d7e2da]" fill="currentColor">{SERVING_MODEL_SHORT}</text>
      <text x={x(X0) + 6} y={y(pts(ch)[0].bad_capture_rate_pct) + 22} fontSize="11" className="text-[#d7e2da]" fill="currentColor">Champion A</text>
      {/* cursor synced with the slider */}
      <line x1={x(retention)} x2={x(retention)} y1={PAD.t} y2={PAD.t + plotH} className="text-amber-300" stroke="currentColor" strokeWidth={1.5} />
      <circle cx={x(retention)} cy={y(at(v5).bad_capture_rate_pct)} r={4.5} className="text-emerald-400" fill="currentColor" stroke="var(--card-strong, #0c1210)" strokeWidth={2} />
      <circle cx={x(retention)} cy={y(at(ch).bad_capture_rate_pct)} r={4.5} className="text-[#8a9d91]" fill="currentColor" stroke="var(--card-strong, #0c1210)" strokeWidth={2} />
      <text x={W - PAD.r + 8} y={PAD.t + 10} fontSize="10" className="text-[#d7e2da]" fill="currentColor">Giữ lại {retention}%</text>
      <text x={W - PAD.r + 8} y={PAD.t + 26} fontSize="10" className="text-emerald-400" fill="currentColor">{SERVING_MODEL_SHORT}: {vi(at(v5).bad_capture_rate_pct, 1)}%</text>
      <text x={W - PAD.r + 8} y={PAD.t + 42} fontSize="10" className="text-[#8a9d91]" fill="currentColor">Ch. A: {vi(at(ch).bad_capture_rate_pct, 1)}%</text>
      <rect x={PAD.l} y={PAD.t} width={plotW} height={plotH} fill="transparent" className="cursor-crosshair" onClick={pick} />
    </svg>
  );
};

/** Read-only cut-off & EL simulator (risk_manager): one API call, every slider move is computed locally. */
export const CutoffSimulatorPanel: React.FC = () => {
  const [data, setData] = useState<CutoffSimulationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retention, setRetention] = useState(85);
  const [lgdPct, setLgdPct] = useState(45);

  useEffect(() => {
    let alive = true;
    getCutoffSimulation()
      .then((d) => { if (alive) setData(d); })
      .catch((e: Error) => { if (alive) setError(e.message || 'Không tải được dữ liệu giả lập'); });
    return () => { alive = false; };
  }, []);

  if (error) return <div className="verdelo-card p-6 text-xs text-rose-300">{error}</div>;
  if (!data) return <div className="verdelo-card p-10 text-center text-xs text-[#8a9d91]">Đang tải dữ liệu giả lập ngưỡng cắt...</div>;

  const v5 = data.challenger[retention - 1], ch = data.champion[retention - 1];
  const lgd = lgdPct / 100;
  const m = (v: number) => (v * lgd) / 1e6; // original units at LGD = 1 -> million at the chosen LGD
  const rows: [string, number, number, string, boolean][] = [
    // label, V5, Champion A, unit, higher is better
    ['Tỷ lệ bắt được nợ xấu', v5.bad_capture_rate_pct, ch.bad_capture_rate_pct, '%', true],
    ['Tỷ lệ vỡ nợ phần giữ lại', v5.kept_default_rate_pct, ch.kept_default_rate_pct, '%', false],
    ['Tổn thất thực tế giữ lại', m(v5.kept_actual_loss_lgd1), m(ch.kept_actual_loss_lgd1), 'triệu', false],
    ['Tổn thất thực tế tránh được', m(v5.avoided_actual_loss_lgd1), m(ch.avoided_actual_loss_lgd1), 'triệu', true],
  ];
  const saving = m(v5.avoided_actual_loss_lgd1 - ch.avoided_actual_loss_lgd1);

  return (
    <div className="space-y-4">
      <div className="verdelo-card p-5 space-y-4">
        <div>
          <h3 className="font-semibold text-sm text-[#eef4ee] flex items-center gap-2">
            <SlidersHorizontal className="w-4 h-4 text-emerald-400" /> Giả lập ngưỡng cắt & tổn thất: {SERVING_MODEL_LABEL} so với Champion A
          </h3>
          <p className="text-xs text-[#8a9d91] mt-0.5">
            Giữ lại cùng một tỷ lệ hồ sơ có PD thấp nhất ở mỗi mô hình, rồi so tổn thất thực tế. {data.total_cases.toLocaleString('vi-VN')} hồ sơ ·{' '}
            {data.total_defaults.toLocaleString('vi-VN')} ca vỡ nợ · 3 tháng đủ ngày 01–03/2020.
          </p>
        </div>

        {/* Controls: instant, no API call */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="space-y-2">
            <label htmlFor="cutoff-retention" className="flex justify-between text-xs text-[#d7e2da]">
              <span>Tỷ lệ giữ lại danh mục</span><strong className="font-mono text-[#eef4ee]">{retention}%</strong>
            </label>
            <input id="cutoff-retention" type="range" min={50} max={100} step={1} value={retention} onChange={(e) => setRetention(Number(e.target.value))}
              className="w-full accent-emerald-500 cursor-pointer" />
            <div className="flex flex-wrap gap-2">
              {PRESETS.map(([r, label]) => (
                <button key={r} type="button" onClick={() => setRetention(r)} aria-pressed={retention === r}
                  className={`px-2.5 py-1 rounded-lg border text-[11px] cursor-pointer focus-ring ${retention === r
                    ? 'border-emerald-500/50 bg-emerald-500/20 text-emerald-300 font-semibold' : 'border-[#dcffec20] text-[#d7e2da] hover:border-emerald-500/40'}`}>
                  {r}% {label}
                </button>
              ))}
            </div>
          </div>
          <div className="space-y-2">
            <label htmlFor="cutoff-lgd" className="flex justify-between text-xs text-[#d7e2da]">
              <span>Giả định LGD (tỷ lệ tổn thất khi vỡ nợ)</span><strong className="font-mono text-[#eef4ee]">{lgdPct}%</strong>
            </label>
            <input id="cutoff-lgd" type="range" min={10} max={100} step={5} value={lgdPct} onChange={(e) => setLgdPct(Number(e.target.value))}
              className="w-full accent-emerald-500 cursor-pointer" />
            <p className="text-[11px] text-[#8a9d91]">Mặc định 45% (mức tham chiếu Basel IRB cơ bản); LGD không đo được trên dữ liệu này.</p>
          </div>
        </div>

        {/* Primary comparison: realized-default metrics only */}
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <caption className="text-left text-[11px] text-[#8a9d91] pb-1">
              Ở mức giữ lại {retention}% ({v5.kept_cases.toLocaleString('vi-VN')} hồ sơ) — chỉ dùng vỡ nợ thực tế để so sánh hai mô hình
            </caption>
            <thead className="text-[#8a9d91]">
              <tr><th className="py-1.5 text-left font-semibold">Chỉ số</th><th className="py-1.5 text-right font-semibold">{SERVING_MODEL_LABEL}</th>
                <th className="py-1.5 text-right font-semibold">Champion A</th><th className="py-1.5 text-right font-semibold">Chênh lệch ({SERVING_MODEL_SHORT} − A)</th></tr>
            </thead>
            <tbody className="font-mono text-[#d7e2da]">
              {rows.map(([label, a, b, unit, higherBetter]) => {
                const d = a - b, good = higherBetter ? d > 0 : d < 0;
                return (
                  <tr key={label} className="border-t border-[#dcffec10]">
                    <td className="py-1.5 font-sans">{label}{unit === 'triệu' && <span className="text-[#8a9d91]"> (triệu, LGD {lgdPct}%)</span>}</td>
                    <td className="py-1.5 text-right text-[#eef4ee] font-semibold">{vi(a)}{unit === '%' ? '%' : ''}</td>
                    <td className="py-1.5 text-right">{vi(b)}{unit === '%' ? '%' : ''}</td>
                    <td className={`py-1.5 text-right font-semibold ${d === 0 ? '' : good ? 'text-emerald-300' : 'text-rose-300'}`}>
                      {sign(d)}{unit === '%' ? ' điểm %' : ''} {d !== 0 && <span className="font-sans text-[10px]">({good ? `${SERVING_MODEL_SHORT} tốt hơn` : 'A tốt hơn'})</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="p-3 rounded-xl border border-emerald-500/30 bg-emerald-950/30 text-xs text-[#d7e2da]">
          <strong className="text-emerald-300">Chênh lệch tiết kiệm:</strong> ở cùng mức giữ lại {retention}%, {SERVING_MODEL_LABEL} tránh được{' '}
          <strong className="font-mono">{sign(saving)}</strong> triệu tổn thất thực tế so với Champion A (LGD {lgdPct}%).
        </div>

        <TradeoffChart v5={data.challenger} ch={data.champion} retention={retention} onPick={(r) => setRetention(Math.min(100, Math.max(50, r)))} />

        {/* Secondary: model-specific EL, never a ranking */}
        <div className="p-3 rounded-xl border border-[#dcffec15] text-xs text-[#d7e2da] space-y-1">
          <p className="font-semibold">Tổn thất dự kiến (EL) của phần giữ lại — ước tính riêng theo hiệu chỉnh của từng mô hình, không dùng để xếp hạng giữa hai mô hình</p>
          <p className="font-mono">{SERVING_MODEL_LABEL}: {vi(m(v5.kept_el_lgd1))} triệu · Champion A: {vi(m(ch.kept_el_lgd1))} triệu (LGD {lgdPct}%)</p>
          <p className="text-[#8a9d91]">Ngưỡng PD tương ứng: {SERVING_MODEL_SHORT} {vi(v5.pd_cutoff * 100)}% · Champion A {vi(ch.pd_cutoff * 100)}%. {data.ranking_note_vi}</p>
        </div>
      </div>

      <div role="note" className="verdelo-card p-4 text-xs text-[#d7e2da] flex items-start gap-2">
        <ShieldAlert className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" />
        <ul className="space-y-1 list-disc pl-4">
          <li>{data.readonly_policy_note_vi}</li>
          <li>{data.selection_bias_note_vi}</li>
        </ul>
      </div>
    </div>
  );
};
