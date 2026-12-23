import React, { useEffect, useMemo, useState } from 'react';
import { History, Network, Info, X, AlertTriangle } from 'lucide-react';
import type { CaseCreditHistory, CreditHistoryRecord, TriState } from '../types';
import { getCaseCreditHistory } from '../api';

/** Tab "Lịch sử hợp đồng (PIT)": every record before T0 of one VALIDATION case, in underwriting priority order (server-side). */

type Category = 'overdue' | 'declined' | 'active' | 'closed';
type Filter = 'all' | 'overdue' | 'active' | 'declined' | 'internal' | 'bureau';
type Mode = 'timeline' | 'graph';

const DEFAULT_VISIBLE = 30;

const CATEGORY: Record<Category, { label: string; color: string; chip: string }> = {
  overdue: { label: 'Đang quá hạn', color: '#f43f5e', chip: 'bg-rose-500/20 text-rose-300 border-rose-500/40' },
  declined: { label: 'Bị từ chối', color: '#f59e0b', chip: 'bg-amber-500/20 text-amber-300 border-amber-500/40' },
  active: { label: 'Đang mở', color: '#10b981', chip: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' },
  closed: { label: 'Đã đóng / khác', color: '#7d8f86', chip: 'bg-[#1b2621] text-[#d7e2da] border-[#dcffec20]' },
};

const STATUS_LABEL: Record<string, string> = {
  DECLINED: 'Bị từ chối',
  APPROVED_ACTIVE: 'Đã giải ngân — đang hoạt động',
  APPROVED_CLOSED: 'Đã tất toán',
  APPROVED_CLOSURE_UNVERIFIED: 'Đã đóng (chưa có ngày thanh toán cuối)',
  TENDER: 'Hồ sơ chào giá (tender)',
  OTHER: 'Khác',
  ACTIVE: 'Đang mở',
  CLOSED: 'Đã đóng',
};

const FILTERS: { key: Filter; label: string }[] = [
  { key: 'all', label: 'Tất cả' },
  { key: 'overdue', label: 'Đang quá hạn' },
  { key: 'active', label: 'Đang mở' },
  { key: 'declined', label: 'Bị từ chối' },
  { key: 'internal', label: 'Nội bộ' },
  { key: 'bureau', label: 'Bureau' },
];

const isInternal = (r: CreditHistoryRecord) => r.source === 'INTERNAL_APPL';
const isActive = (r: CreditHistoryRecord) => r.source === 'BUREAU_ACTIVE' || r.status === 'APPROVED_ACTIVE';
const categoryOf = (r: CreditHistoryRecord): Category =>
  r.is_currently_overdue === true ? 'overdue' : isInternal(r) && r.status === 'DECLINED' ? 'declined' : isActive(r) ? 'active' : 'closed';
const keyOf = (r: CreditHistoryRecord) => `${r.source}:${r.num_group1}`;
const sourceLabel = (r: CreditHistoryRecord) =>
  isInternal(r) ? 'Hồ sơ nội bộ trước đây' : r.source === 'BUREAU_ACTIVE' ? 'Hợp đồng Bureau — slot đang mở' : 'Hợp đồng Bureau — slot đã đóng';
const amount = (v: number | null) => (v == null ? '—' : v.toLocaleString('vi-VN', { maximumFractionDigits: 0 }));
const days = (d: number | null) => (d == null ? 'Không rõ ngày mở' : d < 365 ? `${d} ngày trước T0` : `${d} ngày (~${(d / 365).toFixed(1)} năm) trước T0`);

function matches(r: CreditHistoryRecord, f: Filter): boolean {
  switch (f) {
    case 'overdue': return r.is_currently_overdue === true;
    case 'active': return isActive(r);
    case 'declined': return isInternal(r) && r.status === 'DECLINED';
    case 'internal': return isInternal(r);
    case 'bureau': return !isInternal(r);
    default: return true;
  }
}

const TRI: Record<TriState, { text: string; cls: string }> = {
  YES: { text: 'Có', cls: 'bg-rose-500/20 text-rose-300 border-rose-500/40' },
  NO: { text: 'Không', cls: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' },
  UNKNOWN: { text: 'Không rõ (thiếu dữ liệu)', cls: 'bg-[#1b2621] text-[#d7e2da] border-[#dcffec20]' },
};

const SignalBadge: React.FC<{ label: string; value: string; cls: string; title?: string }> = ({ label, value, cls, title }) => (
  <span title={title} className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-semibold whitespace-nowrap ${cls}`}>
    <span className="font-normal opacity-90">{label}:</span> {value}
  </span>
);

// ------------------------------------------------------------------------------------------------ timeline (lanes before T0)
const TW = 760, TOP = 34, X0 = 120, X1 = 730, UNKNOWN_X = 62, LANE_HEAD = 30, LANE_PAD = 12, MIN_LANE_H = 88;
// greedy beeswarm: a dot goes to the first row whose last dot is >= GAP away; rows are unbounded and the lane grows, so no dot covers another
const DOT_R = 4.5, GAP = 2 * DOT_R + 2, ROW_STEP = 2 * DOT_R + 1;

const Timeline: React.FC<{ records: CreditHistoryRecord[]; selected: string | null; onSelect: (k: string) => void }> = ({ records, selected, onSelect }) => {
  const maxDays = Math.max(365, ...records.map((r) => r.days_before_t0 ?? 0));
  // log scale: recent months stay readable next to 20-year-old contracts; T0 is the right edge
  const xOf = (d: number) => X1 - (Math.log1p(d) / Math.log1p(maxDays)) * (X1 - X0);
  const ticks = [[30, '30 ngày'], [90, '90 ngày'], [365, '1 năm'], [1095, '3 năm'], [3650, '10 năm']].filter(([d]) => (d as number) <= maxDays) as [number, string][];
  let top = TOP;
  const lanes = [
    { title: 'Hồ sơ nội bộ trước đây', recs: records.filter(isInternal) },
    { title: 'Hợp đồng Bureau bên ngoài', recs: records.filter((r) => !isInternal(r)) },
  ].map((lane) => {
    const rowsLastX: number[] = [];
    const placed = [...lane.recs]
      .sort((p, q) => (p.days_before_t0 ?? -1) - (q.days_before_t0 ?? -1))
      .map((r) => {
        const x = r.days_before_t0 == null ? UNKNOWN_X : xOf(r.days_before_t0);
        let row = rowsLastX.findIndex((lx) => Math.abs(x - lx) >= GAP);
        if (row === -1) row = rowsLastX.length;
        rowsLastX[row] = x;
        return { r, x, row };
      });
    const height = Math.max(MIN_LANE_H, LANE_HEAD + rowsLastX.length * ROW_STEP + LANE_PAD);
    const out = { ...lane, placed, top, height };
    top += height + 8;
    return out;
  });
  const height = top + 22;
  return (
    <svg viewBox={`0 0 ${TW} ${height}`} className="w-full h-auto" role="img" aria-label="Dòng thời gian các hợp đồng trước ngày xét hồ sơ T0">
      <line x1={X1} y1={TOP - 14} x2={X1} y2={height - 26} stroke="#f43f5e" strokeWidth={1.5} strokeDasharray="4 3" />
      <text x={X1} y={TOP - 18} textAnchor="end" className="fill-[#d7e2da] text-[10px] font-semibold">T0 (ngày xét hồ sơ)</text>
      <text x={UNKNOWN_X} y={TOP - 18} textAnchor="middle" className="fill-[#8a9d91] text-[9px]">Không rõ ngày mở</text>
      {ticks.map(([d, label]) => (
        <g key={d}>
          <line x1={xOf(d)} y1={TOP - 6} x2={xOf(d)} y2={height - 26} stroke="#8a9d91" strokeOpacity={0.25} strokeDasharray="2 4" />
          <text x={xOf(d)} y={height - 12} textAnchor="middle" className="fill-[#8a9d91] text-[9px]">{label}</text>
        </g>
      ))}
      {lanes.map((lane) => (
        <g key={lane.title}>
          <rect x={8} y={lane.top} width={TW - 16} height={lane.height} rx={8} fill="#8a9d91" fillOpacity={0.06} />
          <text x={14} y={lane.top + 14} className="fill-[#d7e2da] text-[10px] font-semibold">{lane.title} ({lane.recs.length})</text>
          {lane.recs.length === 0 && <text x={X0} y={lane.top + 50} className="fill-[#8a9d91] text-[10px]">Không có bản ghi trong bộ lọc hiện tại</text>}
          {lane.placed.map(({ r, x, row }) => {
            const k = keyOf(r);
            const cat = categoryOf(r);
            return (
              <circle key={k} cx={x} cy={lane.top + LANE_HEAD + DOT_R + row * ROW_STEP} r={k === selected ? DOT_R + 1.5 : DOT_R} fill={CATEGORY[cat].color}
                stroke={k === selected ? '#eef4ee' : '#0c1210'} strokeWidth={k === selected ? 2 : 1} className="cursor-pointer" role="button" tabIndex={0}
                aria-label={`${sourceLabel(r)} #${r.num_group1}: ${STATUS_LABEL[r.status] ?? r.status}, ${days(r.days_before_t0)}`}
                onClick={() => onSelect(k)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(k); } }}>
                <title>{`${sourceLabel(r)} #${r.num_group1} · ${CATEGORY[cat].label} · ${days(r.days_before_t0)}`}</title>
              </circle>
            );
          })}
        </g>
      ))}
    </svg>
  );
};

// ------------------------------------------------------------------------------------------------ node-edge graph (hub and spoke)
const GW = 760, GH = 440, CX = 380, CY = 220;

const Graph: React.FC<{ caseId: number; records: CreditHistoryRecord[]; selected: string | null; onSelect: (k: string) => void }> = ({ caseId, records, selected, onSelect }) => {
  const maxAmt = Math.max(1, ...records.map((r) => r.credit_amount ?? 0));
  // internal on the left arc, bureau on the right; active / overdue on the inner ring, the rest outside
  const groups: { recs: CreditHistoryRecord[]; from: number; to: number; radius: number }[] = [
    { recs: records.filter((r) => isInternal(r) && isActive(r)), from: 115, to: 245, radius: 120 },
    { recs: records.filter((r) => isInternal(r) && !isActive(r)), from: 105, to: 255, radius: 190 },
    { recs: records.filter((r) => !isInternal(r) && isActive(r)), from: -65, to: 65, radius: 120 },
    { recs: records.filter((r) => !isInternal(r) && !isActive(r)), from: -75, to: 75, radius: 190 },
  ];
  const nodes = groups.flatMap((g) => {
    const n = g.recs.length;
    const arc = (((g.to - g.from) * Math.PI) / 180) * g.radius;
    const cap = Math.max(3, Math.min(13, arc / Math.max(n, 1) / 2.2)); // nodes shrink on a crowded arc instead of overlapping
    return g.recs.map((r, i) => {
      const th = ((g.from + ((i + 0.5) * (g.to - g.from)) / n) * Math.PI) / 180;
      const size = Math.min(cap, 4 + 9 * Math.sqrt((r.credit_amount ?? 0) / maxAmt));
      return { r, x: CX + g.radius * Math.cos(th), y: CY - g.radius * Math.sin(th), size };
    });
  });
  return (
    <svg viewBox={`0 0 ${GW} ${GH}`} className="w-full h-auto" role="img" aria-label={`Sơ đồ nút-cạnh: hồ sơ ${caseId} và các hợp đồng trước T0`}>
      <text x={40} y={22} className="fill-[#d7e2da] text-[11px] font-semibold">← Hồ sơ nội bộ trước đây</text>
      <text x={GW - 40} y={22} textAnchor="end" className="fill-[#d7e2da] text-[11px] font-semibold">Hợp đồng Bureau bên ngoài →</text>
      <text x={CX} y={GH - 10} textAnchor="middle" className="fill-[#8a9d91] text-[9px]">Vòng trong: đang mở · vòng ngoài: đã đóng / từ chối / khác · kích thước nút ~ số tiền</text>
      {nodes.map(({ r, x, y }) => (
        <line key={`e-${keyOf(r)}`} x1={CX} y1={CY} x2={x} y2={y} stroke={CATEGORY[categoryOf(r)].color} strokeOpacity={keyOf(r) === selected ? 0.9 : 0.35}
          strokeWidth={keyOf(r) === selected ? 2.5 : 1.2} strokeDasharray={isActive(r) ? undefined : '4 3'} />
      ))}
      <circle cx={CX} cy={CY} r={30} fill="#064e3b" stroke="#34d399" strokeWidth={2} />
      <text x={CX} y={CY + 4} textAnchor="middle" className="fill-[#eef4ee] text-[10px] font-semibold">#{caseId}</text>
      {nodes.map(({ r, x, y, size }) => {
        const k = keyOf(r);
        const cat = categoryOf(r);
        return (
          <circle key={k} cx={x} cy={y} r={k === selected ? size + 2 : size} fill={CATEGORY[cat].color} stroke={k === selected ? '#eef4ee' : '#0c1210'}
            strokeWidth={k === selected ? 2.5 : 1} className="cursor-pointer" role="button" tabIndex={0}
            aria-label={`${sourceLabel(r)} #${r.num_group1}: ${STATUS_LABEL[r.status] ?? r.status}, số tiền ${amount(r.credit_amount)}`}
            onClick={() => onSelect(k)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onSelect(k); } }}>
            <title>{`${sourceLabel(r)} #${r.num_group1} · ${CATEGORY[cat].label} · ${amount(r.credit_amount)}`}</title>
          </circle>
        );
      })}
    </svg>
  );
};

// ------------------------------------------------------------------------------------------------ detail drawer
const Field: React.FC<{ label: string; value: React.ReactNode }> = ({ label, value }) => (
  <div className="flex justify-between gap-3 py-1 border-b border-[#dcffec08]">
    <dt className="text-[#8a9d91]">{label}</dt>
    <dd className="text-[#eef4ee] font-mono text-right">{value}</dd>
  </div>
);

const Detail: React.FC<{ r: CreditHistoryRecord; onClose: () => void }> = ({ r, onClose }) => {
  const cat = categoryOf(r);
  return (
    <section aria-label="Chi tiết hợp đồng" className="p-4 rounded-xl bg-[#0c1210] border border-[#dcffec20] text-xs">
      <div className="flex items-start justify-between gap-2 mb-2">
        <div>
          <h4 className="font-semibold text-[#eef4ee]">{sourceLabel(r)} #{r.num_group1}</h4>
          <span className={`inline-block mt-1 px-2 py-0.5 rounded border text-[10px] font-semibold ${CATEGORY[cat].chip}`}>{STATUS_LABEL[r.status] ?? r.status}</span>
          {(r.d1_merged_rows ?? 0) > 1 && (
            <span className="inline-block mt-1 ml-1.5 px-2 py-0.5 rounded border text-[10px] font-semibold bg-amber-500/20 text-amber-300 border-amber-500/40">
              Ghép từ {r.d1_merged_rows} dòng dữ liệu
            </span>
          )}
        </div>
        <button type="button" onClick={onClose} aria-label="Đóng chi tiết hợp đồng" className="p-1 rounded-lg text-[#8a9d91] hover:text-[#eef4ee] cursor-pointer focus-ring">
          <X className="w-4 h-4" />
        </button>
      </div>
      <dl className="grid grid-cols-1 md:grid-cols-2 gap-x-6">
        <Field label="Thứ tự ưu tiên xem xét" value={`#${r.priority_rank}`} />
        <Field label="Thời điểm bắt đầu" value={r.start_date ? `${r.start_date} · ${days(r.days_before_t0)}` : days(r.days_before_t0)} />
        <Field label="Ngày kết thúc theo hợp đồng" value={r.end_date ?? '—'} />
        <Field label="Ngày thanh toán cuối (slot đóng)" value={r.repayment_date ?? '—'} />
        <Field label="Số tiền / hạn mức" value={amount(r.credit_amount)} />
        <Field label="Trả góp hằng tháng" value={amount(r.annuity)} />
        <Field label="Dư nợ" value={amount(r.outstanding_debt)} />
        <Field label="Đang quá hạn hiện tại" value={r.is_currently_overdue == null ? (isActive(r) ? 'Không rõ (thiếu số liệu)' : 'Không áp dụng (không phải khoản đang mở)') : r.is_currently_overdue ? 'Có' : 'Không'} />
        <Field label="Số tiền quá hạn hiện tại" value={amount(r.current_overdue_amount)} />
        <Field label="Số ngày quá hạn hiện tại" value={r.current_dpd ?? '—'} />
        <Field label="Số ngày quá hạn lớn nhất (lịch sử)" value={r.historical_max_dpd ?? '—'} />
        <Field label="Số tiền quá hạn lớn nhất (lịch sử)" value={amount(r.historical_max_overdue)} />
        <Field label="Số ngày quá hạn lớn nhất 6 tháng" value={r.historical_max_dpd_6m ?? '—'} />
        <Field label="Số tháng có lịch sử thanh toán" value={r.has_d2_obs ? `${r.d2_months} tháng (gần nhất ${r.d2_min_months_ago} tháng trước T0)` : '—'} />
      </dl>
      <p className="mt-2 text-[11px] text-[#8a9d91]">Số tiền theo đơn vị gốc của bộ dữ liệu (tiền tệ chưa xác định).</p>
    </section>
  );
};

// ------------------------------------------------------------------------------------------------ panel
export const CreditHistoryPanel: React.FC<{ caseId: number }> = ({ caseId }) => {
  const [data, setData] = useState<CaseCreditHistory | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<Mode>('timeline');
  const [filter, setFilter] = useState<Filter>('all');
  const [showAll, setShowAll] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);

  // The parent mounts the panel with key={caseId}, so every case starts from fresh state; the effect only fetches.
  useEffect(() => {
    let alive = true;
    getCaseCreditHistory(caseId)
      .then((res) => { if (alive) setData(res); })
      .catch((err: Error) => { if (alive) setError(err.message); });
    return () => { alive = false; };
  }, [caseId]);

  const filtered = useMemo(() => (data ? data.records.filter((r) => matches(r, filter)) : []), [data, filter]);
  const visible = showAll ? filtered : filtered.slice(0, DEFAULT_VISIBLE);
  const selectedRecord = data?.records.find((r) => keyOf(r) === selected) ?? null;

  if (error) {
    return <div role="alert" className="verdelo-card p-5 text-xs text-rose-300">Không tải được lịch sử hợp đồng: {error}</div>;
  }
  if (!data) {
    return <div className="verdelo-card p-5 text-xs text-[#8a9d91]" aria-busy="true">Đang tải lịch sử hợp đồng…</div>;
  }
  if (!data.available) {
    return (
      <div role="status" className="verdelo-card p-5 text-xs text-[#d7e2da]">
        Chỉ mục lịch sử hợp đồng chưa được dựng trên máy chủ (scripts/build_validation_credit_history_index.py). Các tab khác vẫn dùng được.
      </div>
    );
  }

  return (
    <div className="verdelo-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <History className="w-5 h-5 text-emerald-400" />
          <h3 className="font-semibold text-sm text-[#eef4ee]">Lịch sử hợp đồng trước T0 ({data.date_decision})</h3>
        </div>
        {data.total_records > 0 && (
          <div role="group" aria-label="Chế độ hiển thị" className="flex rounded-xl border border-[#dcffec15] bg-[#0c1210] p-0.5 text-[11px] font-semibold">
            {([['timeline', 'Dòng thời gian theo T0', History], ['graph', 'Sơ đồ nút-cạnh', Network]] as const).map(([m, label, Icon]) => (
              <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg whitespace-nowrap cursor-pointer focus-ring ${mode === m ? 'bg-emerald-500/20 text-emerald-300' : 'text-[#8a9d91] hover:text-[#eef4ee]'}`}>
                <Icon className="w-3.5 h-3.5" /> {label}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* counts + reference rule signals (never part of the PD) */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center">
        {[['Tổng bản ghi', data.total_records], ['Hồ sơ nội bộ', data.internal_count], ['Slot Bureau đang mở', data.bureau_active_slots], ['Slot Bureau đã đóng', data.bureau_closed_slots]].map(([label, n]) => (
          <div key={label as string} className="p-2 rounded-lg bg-[#131b17] border border-[#dcffec10]">
            <div className="text-[10px] text-[#8a9d91]">{label}</div>
            <div className="text-sm font-bold font-mono text-[#eef4ee]">{(n as number).toLocaleString('vi-VN')}</div>
          </div>
        ))}
      </div>
      <div className="flex flex-wrap gap-2">
        <SignalBadge label="Đang quá hạn hiện tại" value={TRI[data.active_overdue_status].text} cls={TRI[data.active_overdue_status].cls}
          title="Chỉ xét hợp đồng / khoản vay đang mở, theo số liệu kỳ gần nhất" />
        <SignalBadge label="Từng quá hạn (lịch sử)" value={TRI[data.has_historical_overdue].text}
          cls={data.has_historical_overdue === 'YES' ? 'bg-amber-500/20 text-amber-300 border-amber-500/40' : TRI[data.has_historical_overdue].cls} />
        <SignalBadge label="Từ chối nội bộ 90 ngày" value={`${data.recent_internal_rejections_90d}`}
          cls={data.recent_internal_rejection_burst ? 'bg-amber-500/20 text-amber-300 border-amber-500/40' : TRI.UNKNOWN.cls} />
        <SignalBadge label="Nội bộ 90 ngày" value={`${data.recent_internal_velocity_90d} hồ sơ`}
          cls={data.high_recent_internal_velocity ? 'bg-amber-500/20 text-amber-300 border-amber-500/40' : TRI.UNKNOWN.cls} />
        <SignalBadge label="Bureau 90 ngày" value={`${data.recent_bureau_velocity_90d} hợp đồng mới`}
          cls={data.high_recent_bureau_velocity ? 'bg-amber-500/20 text-amber-300 border-amber-500/40' : TRI.UNKNOWN.cls} />
      </div>
      <div className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec10] text-[11px] text-[#d7e2da] space-y-1">
        <p className="flex items-start gap-1.5"><Info className="w-3.5 h-3.5 mt-0.5 shrink-0 text-emerald-400" /> {data.rule_signal_disclaimer_vi}</p>
        <p className="pl-5">{data.snapshot_timing_note_vi}</p>
        {data.unknown_start_count > 0 && <p className="pl-5">{data.unknown_start_count} bản ghi không rõ ngày mở được xếp vào cột "Không rõ ngày mở" (không suy đoán ngày).</p>}
      </div>

      {data.total_records === 0 ? (
        <div role="status" className="p-4 rounded-xl bg-[#131b17] border border-[#dcffec15] text-xs text-[#d7e2da] flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <span>Không có bản ghi lịch sử trước T0 (MNAR — không đồng nghĩa rủi ro thấp). Khách hàng có thể chưa từng vay, hoặc dữ liệu không được cung cấp.</span>
        </div>
      ) : (
        <>
          <div role="group" aria-label="Lọc bản ghi" className="flex flex-wrap gap-1.5">
            {FILTERS.map((f) => {
              const n = data.records.filter((r) => matches(r, f.key)).length;
              return (
                <button key={f.key} type="button" aria-pressed={filter === f.key} onClick={() => { setFilter(f.key); setShowAll(false); }}
                  className={`px-2.5 py-1 rounded-full border text-[11px] font-semibold whitespace-nowrap cursor-pointer focus-ring ${filter === f.key ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' : 'border-[#dcffec15] text-[#d7e2da] hover:border-emerald-500/30'}`}>
                  {f.label} ({n})
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#d7e2da]" aria-label="Chú giải màu">
            {(Object.keys(CATEGORY) as Category[]).map((c) => (
              <span key={c} className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full" style={{ background: CATEGORY[c].color }} />{CATEGORY[c].label}</span>
            ))}
          </div>

          <div className="rounded-xl bg-[#0c1210]/40 border border-[#dcffec10] p-2">
            {visible.length === 0 ? (
              <p className="p-4 text-xs text-[#8a9d91]">Không có bản ghi trong bộ lọc này.</p>
            ) : mode === 'timeline' ? (
              <Timeline records={visible} selected={selected} onSelect={setSelected} />
            ) : (
              <Graph caseId={data.case_id} records={visible} selected={selected} onSelect={setSelected} />
            )}
          </div>

          {selectedRecord && <Detail r={selectedRecord} onClose={() => setSelected(null)} />}

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <caption className="sr-only">Danh sách bản ghi theo thứ tự ưu tiên thẩm định</caption>
              <thead className="text-[10px] uppercase text-[#8a9d91]">
                <tr>
                  <th className="py-2 px-2">#</th><th className="py-2 px-2">Nguồn</th><th className="py-2 px-2">Trạng thái</th>
                  <th className="py-2 px-2 text-right">Trước T0</th><th className="py-2 px-2 text-right">Số tiền</th><th className="py-2 px-2 text-right">Quá hạn hiện tại</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#dcffec08]">
                {visible.map((r) => {
                  const k = keyOf(r);
                  const cat = categoryOf(r);
                  return (
                    <tr key={k} onClick={() => setSelected(k)} aria-selected={k === selected}
                      className={`cursor-pointer hover:bg-[#121c17]/60 ${k === selected ? 'bg-emerald-500/10' : ''}`}>
                      <td className="py-1.5 px-2 font-mono text-[#8a9d91]">{r.priority_rank}</td>
                      <td className="py-1.5 px-2 text-[#d7e2da]">
                        <button type="button" onClick={(e) => { e.stopPropagation(); setSelected(k); }} className="text-left hover:underline cursor-pointer focus-ring">
                          {isInternal(r) ? 'Nội bộ' : 'Bureau'} #{r.num_group1}
                        </button>
                      </td>
                      <td className="py-1.5 px-2"><span className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold whitespace-nowrap ${CATEGORY[cat].chip}`}>{STATUS_LABEL[r.status] ?? r.status}</span></td>
                      <td className="py-1.5 px-2 text-right font-mono text-[#d7e2da] whitespace-nowrap">{r.days_before_t0 == null ? 'Không rõ' : `${r.days_before_t0} ngày`}</td>
                      <td className="py-1.5 px-2 text-right font-mono text-[#d7e2da]">{amount(r.credit_amount)}</td>
                      <td className="py-1.5 px-2 text-right font-mono whitespace-nowrap">
                        {r.is_currently_overdue == null ? <span className="text-[#8a9d91]">{isActive(r) ? 'Không rõ' : 'Không áp dụng'}</span>
                          : r.is_currently_overdue ? <span className="text-rose-300">{(r.current_dpd ?? 0) > 0 ? `${r.current_dpd} ngày` : r.current_overdue_amount ? `Có · ${amount(r.current_overdue_amount)}` : 'Có'}</span>
                          : <span className="text-emerald-300">Không</span>}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {filtered.length > DEFAULT_VISIBLE && (
            <button type="button" onClick={() => setShowAll((v) => !v)}
              className="w-full py-2 rounded-xl border border-[#dcffec15] text-xs font-semibold text-[#d7e2da] hover:border-emerald-500/40 cursor-pointer focus-ring">
              {showAll ? `Thu gọn (hiện ${DEFAULT_VISIBLE} bản ghi ưu tiên đầu)` : `Xem toàn bộ (${filtered.length} bản ghi)`}
            </button>
          )}
        </>
      )}
    </div>
  );
};
