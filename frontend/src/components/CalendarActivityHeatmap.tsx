import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState } from 'react';
import { Calendar, Pin, X } from 'lucide-react';
import type { HeatmapDay } from '../types';

interface CalendarActivityHeatmapProps {
  data: HeatmapDay[];
}

type Mode = 'volume' | 'pd';

const LOW_SAMPLE = 200; // below this a daily PD average is noise, so it is never coloured
const daysOfWeek = ['T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'CN'];

// Volume: 5 emerald steps by quintile of application_count (the old max-based scale put 65/100 days on one step).
const VOLUME_STEPS = [
  { cls: 'bg-[#0f1f18] border-emerald-900/60', dark: false },
  { cls: 'bg-[#064e3b] border-emerald-800', dark: false },
  { cls: 'bg-[#047857] border-emerald-600', dark: false },
  { cls: 'bg-[#10b981] border-emerald-400', dark: true },
  { cls: 'bg-[#6ee7b7] border-emerald-200', dark: true },
];
const VOLUME_LABELS = ['20% ngày ít nhất', '', '', '', '20% ngày nhiều nhất'];

// PD: diverging 5 steps on the deviation (percentage points) from the weighted period mean.
const PD_STEPS = [
  { cls: 'bg-[#0e4a5c] border-cyan-500/60', dark: false, label: '< −0,35' },
  { cls: 'bg-[#123640] border-cyan-700/60', dark: false, label: '−0,35 … −0,15' },
  { cls: 'bg-[#1b2621] border-[#dcffec20]', dark: false, label: '−0,15 … +0,15' },
  { cls: 'bg-[#a8480a] border-amber-400/70', dark: false, label: '+0,15 … +0,35' },
  { cls: 'bg-[#f87171] border-rose-300', dark: true, label: '> +0,35' },
];
const pdStep = (deltaPp: number) => (deltaPp < -0.35 ? 0 : deltaPp < -0.15 ? 1 : deltaPp <= 0.15 ? 2 : deltaPp <= 0.35 ? 3 : 4);

const pp = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toLocaleString('vi-VN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} điểm %`;
const pct = (v: number, digits = 2) => `${(v * 100).toLocaleString('vi-VN', { minimumFractionDigits: digits, maximumFractionDigits: digits })}%`;

export const CalendarActivityHeatmap: React.FC<CalendarActivityHeatmapProps> = ({ data }) => {
  const [mode, setMode] = useState<Mode>('volume');
  const [hoveredDay, setHoveredDay] = useState<HeatmapDay | null>(null);
  const [pinnedDate, setPinnedDate] = useState<string | null>(null);

  if (!data || data.length === 0) return null;

  // Quintile cut points of application_count over the days that have data.
  const counts = data.map((d) => d.application_count).sort((a, b) => a - b);
  const q = (p: number) => counts[Math.min(counts.length - 1, Math.floor(p * counts.length))];
  const cuts = [q(0.2), q(0.4), q(0.6), q(0.8)];
  const volumeStep = (n: number) => cuts.filter((c) => n >= c).length;

  // Weighted mean PD of the whole period: Σ(count × pd) / Σ count.
  const totalCount = data.reduce((a, d) => a + d.application_count, 0);
  const meanPd = totalCount ? data.reduce((a, d) => a + d.application_count * d.avg_pd, 0) / totalCount : 0;
  const deltaPp = (d: HeatmapDay) => (d.avg_pd - meanPd) * 100;

  // One calendar per month; leading blanks put day 1 under its real weekday (Monday-first, UTC so SSR matches the browser).
  const byDate = new Map(data.map((d) => [d.date_str, d]));
  const months = [...new Set(data.map((d) => d.date_str.slice(0, 7)))].sort();
  const calendars = months.map((ym) => {
    const [y, m] = ym.split('-').map(Number);
    const lead = (new Date(Date.UTC(y, m - 1, 1)).getUTCDay() + 6) % 7;
    const lastDay = Math.max(...data.filter((d) => d.date_str.startsWith(ym)).map((d) => d.day));
    const cells = Array.from({ length: lastDay }, (_, i) => {
      const date = `${ym}-${String(i + 1).padStart(2, '0')}`;
      return { date, item: byDate.get(date) ?? null };
    });
    return { ym, label: `Tháng ${String(m).padStart(2, '0')}/${y}`, lead, cells };
  });

  const pinned = pinnedDate ? byDate.get(pinnedDate) ?? null : null;
  const detail = pinned ?? hoveredDay;

  const modeBtn = (id: Mode, label: string) => (
    <button
      type="button"
      aria-pressed={mode === id}
      onClick={() => setMode(id)}
      className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold cursor-pointer focus-ring ${
        mode === id ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40' : 'text-[#8a9d91] border border-transparent hover:text-[#eef4ee]'
      }`}
    >
      {label}
    </button>
  );

  return (
    <div className="rounded-2xl bg-[#131b17] border border-[#dcffec15] p-5 shadow-xl">
      <div className="flex flex-col sm:flex-row sm:items-start justify-between pb-4 border-b border-[#dcffec10] gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Calendar className="w-5 h-5 text-emerald-400" aria-hidden="true" />
            <h3 className="font-bold text-sm text-[#eef4ee]">
              {mode === 'volume' ? 'Số lượng hồ sơ nộp theo ngày' : 'PD dự báo trung bình theo ngày'}
            </h3>
          </div>
          <p className="text-xs text-[#8a9d91] mt-0.5 max-w-xl">
            {mode === 'volume'
              ? 'Màu chia theo 5 nhóm ngũ phân vị số hồ sơ: mỗi bậc màu chứa khoảng 20% số ngày.'
              : <>So với PD trung bình có trọng số cả kỳ <strong className="text-[#d7e2da] font-mono">{pct(meanPd)}</strong>. Đây là PD dự báo của mô hình {SERVING_MODEL_LABEL}, không phải tỷ lệ vỡ nợ thực tế.</>}
          </p>
        </div>
        <div role="group" aria-label="Chế độ tô màu" className="flex gap-1 shrink-0 p-1 rounded-xl bg-[#0c1210] border border-[#dcffec12]">
          {modeBtn('volume', 'Lưu lượng hồ sơ')}
          {modeBtn('pd', 'PD dự báo trung bình')}
        </div>
      </div>

      {/* Legend for the active mode */}
      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[10px] font-mono text-[#8a9d91]">
        {mode === 'volume' ? (
          <>
            {VOLUME_STEPS.map((s, i) => (
              <span key={i} className="flex items-center gap-1">
                <span className={`heatmap-cell w-3.5 h-3.5 rounded-sm border ${s.cls}`} aria-hidden="true" />
                {i === 0 ? `< ${cuts[0].toLocaleString('vi-VN')}` : i === 4 ? `≥ ${cuts[3].toLocaleString('vi-VN')}` : `${cuts[i - 1].toLocaleString('vi-VN')}–${cuts[i].toLocaleString('vi-VN')}`}
                {VOLUME_LABELS[i] && <span className="font-sans text-[#7d9386]">({VOLUME_LABELS[i]})</span>}
              </span>
            ))}
            <span className="font-sans">hồ sơ / ngày</span>
          </>
        ) : (
          <>
            {PD_STEPS.map((s) => (
              <span key={s.label} className="flex items-center gap-1">
                <span className={`heatmap-cell w-3.5 h-3.5 rounded-sm border ${s.cls}`} aria-hidden="true" />
                {s.label}
              </span>
            ))}
            <span className="font-sans">điểm % so với trung bình</span>
            <span className="flex items-center gap-1">
              <span className="w-3.5 h-3.5 rounded-sm border border-dashed border-[#8a9d91]" aria-hidden="true" />
              <span className="font-sans">ít mẫu (&lt; {LOW_SAMPLE} hồ sơ, không tô màu)</span>
            </span>
          </>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-x-6 gap-y-5 mt-4">
        {calendars.map((cal) => (
          <section key={cal.ym} aria-label={cal.label}>
            <h4 className="text-xs font-semibold text-[#d7e2da] mb-2">{cal.label}</h4>
            <div className="grid grid-cols-7 gap-1.5 text-center text-[10px] font-mono text-[#8a9d91] font-semibold" aria-hidden="true">
              {daysOfWeek.map((d) => (
                <div key={d}>{d}</div>
              ))}
            </div>
            <div className="grid grid-cols-7 gap-1.5 mt-1.5">
              {Array.from({ length: cal.lead }, (_, i) => <div key={`lead-${i}`} aria-hidden="true" />)}
              {cal.cells.map(({ date, item }) => {
                const day = Number(date.slice(8));
                if (!item) {
                  return (
                    <div key={date} className="h-10 rounded-lg border border-dashed border-[#dcffec10] flex items-center justify-center text-[10px] font-mono text-[#7d9386]" title={`${date}: không có hồ sơ`}>
                      {day}
                    </div>
                  );
                }
                const lowSample = item.application_count < LOW_SAMPLE;
                const isPinned = pinnedDate === item.date_str;
                const isHovered = hoveredDay?.date_str === item.date_str;
                const step = mode === 'volume'
                  ? VOLUME_STEPS[volumeStep(item.application_count)]
                  : lowSample ? { cls: 'bg-[#0c1210] border-dashed border-[#8a9d91]', dark: false } : PD_STEPS[pdStep(deltaPp(item))];
                const sub = mode === 'volume'
                  ? item.application_count < 1000 ? String(item.application_count) : `${(item.application_count / 1000).toFixed(1)}k`
                  : lowSample ? 'ít mẫu' : `${(item.avg_pd * 100).toFixed(1)}%`;
                return (
                  <button
                    key={date}
                    type="button"
                    aria-pressed={isPinned}
                    aria-label={`${date}: ${item.application_count.toLocaleString('vi-VN')} hồ sơ, PD dự báo ${pct(item.avg_pd)}${lowSample ? ', ít mẫu' : ''}${isPinned ? ', đang ghim' : ''}`}
                    onClick={() => setPinnedDate(isPinned ? null : item.date_str)}
                    onMouseEnter={() => setHoveredDay(item)}
                    onMouseLeave={() => setHoveredDay(null)}
                    onFocus={() => setHoveredDay(item)}
                    onBlur={() => setHoveredDay(null)}
                    className={`heatmap-cell relative h-10 rounded-lg border flex flex-col items-center justify-center cursor-pointer transition-all duration-200 focus-ring ${step.cls} ${
                      isPinned ? 'ring-2 ring-white z-10' : isHovered ? 'scale-105 ring-2 ring-emerald-400 z-10' : ''
                    }`}
                  >
                    {isPinned && <Pin className="absolute top-0.5 right-0.5 w-2.5 h-2.5 text-white" aria-hidden="true" />}
                    <span className={`text-[11px] font-bold font-mono ${step.dark ? 'text-slate-950' : 'text-[#eef4ee]'}`}>{day}</span>
                    <span className={`text-[9px] font-mono leading-none ${step.dark ? 'text-slate-900 font-semibold' : 'text-[#eef4ee]'}`}>{sub}</span>
                  </button>
                );
              })}
            </div>
          </section>
        ))}
      </div>

      {/* Detail panel: the pinned day stays put; otherwise the hovered / focused day */}
      <div className="mt-4 p-3 rounded-xl bg-[#0c1210] border border-[#dcffec10] text-xs" aria-live="polite">
        {detail ? (
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
            <span className="font-mono font-bold text-[#eef4ee] flex items-center gap-1.5">
              {pinned && <Pin className="w-3.5 h-3.5 text-emerald-300" aria-hidden="true" />}
              {detail.date_str}
            </span>
            <span className="text-[#d7e2da]">Số hồ sơ: <strong className="font-mono">{detail.application_count.toLocaleString('vi-VN')}</strong></span>
            <span className="text-[#d7e2da]">PD dự báo trung bình · {SERVING_MODEL_LABEL}: <strong className="font-mono">{pct(detail.avg_pd)}</strong></span>
            <span className="text-[#d7e2da]">
              So với trung bình cả kỳ: <strong className={`font-mono ${deltaPp(detail) > 0.15 ? 'text-amber-300' : deltaPp(detail) < -0.15 ? 'text-cyan-300' : 'text-[#eef4ee]'}`}>{pp(deltaPp(detail))}</strong>
            </span>
            {detail.application_count < LOW_SAMPLE && (
              <span className="px-1.5 py-0.5 rounded border border-dashed border-amber-400/60 text-amber-200 text-[10px] font-semibold">Ít mẫu (&lt; {LOW_SAMPLE} hồ sơ)</span>
            )}
            {pinned && (
              <button type="button" onClick={() => setPinnedDate(null)}
                className="ml-auto px-2 py-0.5 rounded-lg border border-[#dcffec20] text-[11px] text-[#d7e2da] hover:text-rose-300 hover:border-rose-500/40 flex items-center gap-1 cursor-pointer focus-ring">
                <X className="w-3 h-3" aria-hidden="true" /> Bỏ ghim
              </button>
            )}
          </div>
        ) : (
          <p className="text-[#8a9d91] text-center">Di chuột hoặc dùng phím Tab để xem một ngày; bấm vào ô để ghim ngày đó.</p>
        )}
      </div>
    </div>
  );
};
