import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState } from 'react';
import { BarChart3 } from 'lucide-react';
import type { MonthlyLossPoint } from '../types';

interface Props {
  data: MonthlyLossPoint[];
  /** Assumed LGD from the API (0.45); loss rates are amount-based x LGD, so they do not depend on the month size. */
  lgd: number;
}

const W = 900, H = 280, PAD = { l: 56, r: 56, t: 16, b: 42 };
const vi = (v: number, d = 2) => v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });
const monthLabel = (m: string) => `${m.slice(5)}/${m.slice(0, 4)}`;
// axis max = 4 equal steps of a "nice" size (1, 1.5, 2, 2.5, 3, 5 x 10^k) so tick labels stay round
const niceMax = (v: number) => {
  const raw = (v * 1.1) / 4 || 1, mag = 10 ** Math.floor(Math.log10(raw));
  return 4 * mag * ([1, 1.5, 2, 2.5, 3, 5, 10].find((m) => m * mag >= raw) ?? 10);
};

/** Disbursement (left axis, bars) and expected vs realized loss rate on the disbursed amount (right axis, lines). */
export const MonthlyLossTrendChart: React.FC<Props> = ({ data, lgd }) => {
  const [hover, setHover] = useState<number | null>(null);
  if (!data.length) return null;

  // rates from the unrounded amounts (rounded 2dp rate x LGD would shift April by 0.02 pp)
  const rows = data.map((p) => {
    const disbursedM = p.disbursed_billion * 1e3;
    return {
      ...p,
      elRate: disbursedM > 0 ? (p.expected_loss_million_at_lgd1 / disbursedM) * 100 * lgd : 0,
      lossRate: disbursedM > 0 ? (p.actual_loss_million_at_lgd1 / disbursedM) * 100 * lgd : 0,
      elM: p.expected_loss_million_at_lgd1 * lgd,
      lossM: p.actual_loss_million_at_lgd1 * lgd,
    };
  });
  const maxB = niceMax(Math.max(...rows.map((r) => r.disbursed_billion)));
  const maxR = niceMax(Math.max(...rows.map((r) => Math.max(r.elRate, r.lossRate))));
  const plotW = W - PAD.l - PAD.r, plotH = H - PAD.t - PAD.b;
  const slot = plotW / rows.length;
  const cx = (i: number) => PAD.l + slot * (i + 0.5);
  const yB = (v: number) => PAD.t + plotH * (1 - v / maxB);
  const yR = (v: number) => PAD.t + plotH * (1 - v / maxR);
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const line = (key: 'elRate' | 'lossRate') => rows.map((r, i) => `${i ? 'L' : 'M'}${cx(i)},${yR(r[key])}`).join(' ');
  const partial = rows.find((r) => !r.is_full_month);
  const h = hover === null ? null : rows[hover];
  const lgdPct = Math.round(lgd * 100);

  return (
    <div className="verdelo-card p-5 space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="font-semibold text-sm text-[#eef4ee] flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-emerald-400" /> Giải ngân và tỷ lệ tổn thất theo tháng (mô hình đang vận hành: {SERVING_MODEL_LABEL})
          </h3>
          <p className="text-xs text-[#8a9d91] mt-0.5">
            Tỷ lệ tổn thất = tổn thất / số tiền giải ngân của tháng, giả định LGD {lgdPct}% — không phụ thuộc quy mô tháng.
          </p>
        </div>
        {/* Legend: identity never by colour alone (bar / dashed line / solid line) */}
        <ul className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[#d7e2da]" aria-label="Chú giải">
          <li className="flex items-center gap-1.5"><span className="inline-block w-3 h-3 rounded-sm bg-emerald-500/50" /> Giải ngân (trục trái, tỷ)</li>
          <li className="flex items-center gap-1.5">
            <svg width="20" height="8" aria-hidden="true" className="text-amber-300"><line x1="0" y1="4" x2="20" y2="4" stroke="currentColor" strokeWidth="2" strokeDasharray="4 3" /></svg>
            Tỷ lệ tổn thất dự kiến EL (trục phải)
          </li>
          <li className="flex items-center gap-1.5">
            <svg width="20" height="8" aria-hidden="true" className="text-rose-400"><line x1="0" y1="4" x2="20" y2="4" stroke="currentColor" strokeWidth="2" /></svg>
            Tỷ lệ tổn thất thực tế (trục phải)
          </li>
        </ul>
      </div>

      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img"
          aria-label="Biểu đồ giải ngân theo tháng và tỷ lệ tổn thất dự kiến so với thực tế">
          {/* recessive grid + both axes */}
          {ticks.map((t) => (
            <g key={t}>
              <line x1={PAD.l} x2={W - PAD.r} y1={PAD.t + plotH * (1 - t)} y2={PAD.t + plotH * (1 - t)} className="text-[#8a9d91]" stroke="currentColor" strokeOpacity={0.18} />
              <text x={PAD.l - 6} y={PAD.t + plotH * (1 - t) + 3} textAnchor="end" fontSize="10" className="text-[#8a9d91]" fill="currentColor">{vi(maxB * t, 1)}</text>
              <text x={W - PAD.r + 6} y={PAD.t + plotH * (1 - t) + 3} fontSize="10" className="text-[#8a9d91]" fill="currentColor">{vi(maxR * t, 1)}%</text>
            </g>
          ))}
          <text x={12} y={PAD.t + plotH / 2} fontSize="10" textAnchor="middle" transform={`rotate(-90 12 ${PAD.t + plotH / 2})`} className="text-[#8a9d91]" fill="currentColor">Giải ngân (tỷ đơn vị gốc)</text>
          <text x={W - 10} y={PAD.t + plotH / 2} fontSize="10" textAnchor="middle" transform={`rotate(90 ${W - 10} ${PAD.t + plotH / 2})`} className="text-[#8a9d91]" fill="currentColor">Tỷ lệ tổn thất (%)</text>

          {rows.map((r, i) => {
            const bw = Math.min(56, slot * 0.5), x = cx(i) - bw / 2, y = yB(r.disbursed_billion);
            return (
              <g key={r.month}>
                <rect x={x} y={y} width={bw} height={Math.max(PAD.t + plotH - y, 1)} rx={4} className="text-emerald-500" fill="currentColor"
                  fillOpacity={r.is_full_month ? 0.45 : 0.12} stroke={r.is_full_month ? 'none' : 'currentColor'} strokeDasharray="4 3" strokeWidth={1.5} />
                <text x={cx(i)} y={H - PAD.b + 16} textAnchor="middle" fontSize="11" className="text-[#d7e2da]" fill="currentColor">{monthLabel(r.month)}</text>
                {!r.is_full_month && (
                  <text x={cx(i)} y={H - PAD.b + 30} textAnchor="middle" fontSize="9.5" className="text-amber-300" fill="currentColor">9 ngày đầu tháng</text>
                )}
              </g>
            );
          })}

          <path d={line('elRate')} fill="none" className="text-amber-300" stroke="currentColor" strokeWidth={2} strokeDasharray="5 4" />
          <path d={line('lossRate')} fill="none" className="text-rose-400" stroke="currentColor" strokeWidth={2} />
          {rows.map((r, i) => (
            <g key={`pt-${r.month}`}>
              <circle cx={cx(i)} cy={yR(r.elRate)} r={4} className="text-amber-300" fill="currentColor" stroke="var(--card-strong, #0c1210)" strokeWidth={2} />
              <circle cx={cx(i)} cy={yR(r.lossRate)} r={4} className="text-rose-400" fill="currentColor" stroke="var(--card-strong, #0c1210)" strokeWidth={2} />
            </g>
          ))}
          {/* direct labels on the last full month only (selective, never on every point) */}
          {(() => {
            const i = rows.findIndex((r) => !r.is_full_month) - 1;
            const k = i >= 0 ? i : rows.length - 1;
            return (
              <>
                <text x={cx(k) + 8} y={yR(rows[k].lossRate) - 6} fontSize="10" className="text-[#d7e2da]" fill="currentColor">{vi(rows[k].lossRate)}% thực tế</text>
                <text x={cx(k) + 8} y={yR(rows[k].elRate) + 14} fontSize="10" className="text-[#d7e2da]" fill="currentColor">{vi(rows[k].elRate)}% dự kiến</text>
              </>
            );
          })()}

          {/* hover hit areas larger than the marks */}
          {rows.map((r, i) => (
            <rect key={`hit-${r.month}`} x={PAD.l + slot * i} y={PAD.t} width={slot} height={plotH} fill="transparent"
              onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} onFocus={() => setHover(i)} onBlur={() => setHover(null)}
              tabIndex={0} aria-label={`${monthLabel(r.month)}: giải ngân ${vi(r.disbursed_billion, 4)} tỷ, tỷ lệ EL ${vi(r.elRate)}%, tỷ lệ tổn thất thực tế ${vi(r.lossRate)}%`} />
          ))}
          {hover !== null && <line x1={cx(hover)} x2={cx(hover)} y1={PAD.t} y2={PAD.t + plotH} className="text-[#8a9d91]" stroke="currentColor" strokeOpacity={0.5} pointerEvents="none" />}
        </svg>

        {h && (
          <div role="tooltip" className="absolute top-2 pointer-events-none rounded-lg border border-[#dcffec20] bg-[#0c1210] px-3 py-2 text-[11px] text-[#d7e2da] shadow-lg"
            style={{ left: `${Math.min(Math.max(((cx(hover!) / W) * 100) - 14, 0), 62)}%` }}>
            <div className="font-semibold text-[#eef4ee]">{monthLabel(h.month)}{!h.is_full_month && ' · 9 ngày đầu tháng'}</div>
            <div>{h.rows.toLocaleString('vi-VN')} hồ sơ · {h.defaults.toLocaleString('vi-VN')} ca vỡ nợ</div>
            <div>Giải ngân: <span className="font-mono">{vi(h.disbursed_billion, 4)}</span> tỷ</div>
            <div>EL (LGD {lgdPct}%): <span className="font-mono">{vi(h.elM, 1)}</span> triệu · {vi(h.elRate)}%</div>
            <div>Tổn thất thực tế (LGD {lgdPct}%): <span className="font-mono">{vi(h.lossM, 1)}</span> triệu · {vi(h.lossRate)}%</div>
          </div>
        )}
      </div>

      {/* Table view (exact values; also the non-visual reading of the chart) */}
      <div className="overflow-x-auto">
        <table className="w-full text-[11px] text-[#d7e2da]">
          <caption className="sr-only">Số liệu theo tháng</caption>
          <thead className="text-[#8a9d91]">
            <tr className="text-left">
              <th className="py-1 pr-3 font-semibold">Tháng</th><th className="py-1 pr-3 font-semibold text-right">Hồ sơ</th>
              <th className="py-1 pr-3 font-semibold text-right">Giải ngân (tỷ)</th>
              <th className="py-1 pr-3 font-semibold text-right">EL (triệu)</th><th className="py-1 pr-3 font-semibold text-right">Tổn thất thực tế (triệu)</th>
              <th className="py-1 pr-3 font-semibold text-right">Tỷ lệ EL</th><th className="py-1 font-semibold text-right">Tỷ lệ thực tế</th>
            </tr>
          </thead>
          <tbody className="font-mono">
            {rows.map((r) => (
              <tr key={r.month} className="border-t border-[#dcffec10]">
                <td className="py-1 pr-3 font-sans">{monthLabel(r.month)}{!r.is_full_month && <span className="text-amber-300"> · 9 ngày</span>}</td>
                <td className="py-1 pr-3 text-right">{r.rows.toLocaleString('vi-VN')}</td>
                <td className="py-1 pr-3 text-right">{vi(r.disbursed_billion, 4)}</td>
                <td className="py-1 pr-3 text-right">{vi(r.elM, 1)}</td><td className="py-1 pr-3 text-right">{vi(r.lossM, 1)}</td>
                <td className="py-1 pr-3 text-right">{vi(r.elRate)}%</td><td className="py-1 text-right">{vi(r.lossRate)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="text-[11px] text-[#8a9d91] space-y-1">
        {partial && (
          <p>
            <span className="text-amber-300 font-semibold">{monthLabel(partial.month)}:</span> chỉ gồm 9 ngày đầu tháng
            ({partial.rows.toLocaleString('vi-VN')} hồ sơ, {partial.defaults.toLocaleString('vi-VN')} ca vỡ nợ) của tập kiểm tra — cột giải ngân nhỏ vì ít ngày, không phải vì danh mục co lại.
          </p>
        )}
        <p>
          Ở cả 3 tháng đủ ngày, tỷ lệ EL của mô hình đang vận hành thấp hơn tỷ lệ tổn thất thực tế: tỷ lệ vỡ nợ của giai đoạn huấn luyện/hiệu chỉnh (TRAIN_STOP)
          thấp hơn 01–03/2020, nên mô hình dự báo thấp hơn thực tế.
        </p>
      </div>
    </div>
  );
};
