import React, { useState } from 'react';
import { Copy, Check, Share2, Sparkles } from 'lucide-react';
import type { ResearchGraphEdge, ResearchGraphNode, ResearchSampleCase } from '../types';
import { largestRemainderPercent } from '../utils/staffRole';

// SPEC-UI-POLISH-AUTH-GRAPH-V1.1 WS-GRAPH: 4 VALIDATION sample cases x 3 views (concentric rings, risk-flow Sankey, < T0 timeline).
// Data arrives through props only (test_ui_research_isolation: only the two research views import the snapshot).

export type GraphMode = 'concentric' | 'sankey' | 'timeline';
type Kind = 'PrevApplication' | 'BureauContract';

const MODES: readonly { id: GraphMode; label: string }[] = [
  { id: 'concentric', label: 'Vòng Đồng tâm Rủi ro' },
  { id: 'sankey', label: 'Luồng Rủi ro (Sankey)' },
  { id: 'timeline', label: 'Trục Thời gian (< T0)' },
];
const CASE_LABEL: Record<string, string> = {
  e08_original: 'Hồ sơ gốc E08',
  grey_zone: 'Vùng xám (cần duyệt 4 mắt)',
  high_risk_default: 'Rủi ro cao (vỡ nợ thực tế)',
  no_history: 'Khách hàng mới (không lịch sử)',
};
const ZONE: Record<string, { label: string; color: string }> = {
  AUTO_APPROVE: { label: 'Tự duyệt', color: '#10b981' },
  MAKER_CHECKER_REVIEW: { label: 'Duyệt tay 4 mắt', color: '#f59e0b' },
  AUTO_REJECT: { label: 'Tự từ chối', color: '#f43f5e' },
};
const BRANCH: Record<Kind, { label: string; rel: string; color: string }> = {
  PrevApplication: { label: 'Nội bộ Home Credit', rel: 'HAS_PREV_APPLICATION', color: '#34d399' },
  BureauContract: { label: 'Bureau ngoài', rel: 'HAS_BUREAU_CONTRACT', color: '#fbbf24' },
};
const KINDS: readonly Kind[] = ['PrevApplication', 'BureauContract'];

// Plain-language meaning of the normalised attributes (z-score / log1p / 0-1 flags) of the technical inspector tier.
const PROPERTY_HELP: Record<string, string> = {
  gnn_logit: 'Logit rủi ro GNN của hồ sơ (càng cao càng rủi ro)',
  requested_credit_amount: 'Số tiền vay đề nghị (z-score)',
  requested_annuity: 'Khoản trả góp đề nghị (z-score)',
  main_monthly_income: 'Thu nhập tháng chính (z-score)',
  debt_service_ratio: 'Tỷ lệ trả nợ trên thu nhập DSR (z-score)',
  credit_to_income_ratio: 'Tỷ lệ khoản vay trên thu nhập (z-score)',
  bureau_total_queries: 'Số lần tra cứu tín dụng (z-score)',
  applicant_age: 'Tuổi người vay (z-score)',
  employment_length: 'Thâm niên công tác (z-score)',
  rank: 'Thứ tự trong nhánh (0 = đầu tiên)',
  log_days_before_t0: 'Số ngày trước T0 (z-score của log1p)',
  log_credamount: 'Số tiền vay của hồ sơ trước (z-score của log)',
  log_actualdpd_pit: 'Số ngày quá hạn thực tế tại T0 (z-score của log1p)',
  log_days_since_start: 'Số ngày từ lúc mở hợp đồng tới T0 (z-score của log1p)',
  log_credit_exposure: 'Mức tín dụng được cấp (z-score của log1p)',
  log_outstanding_debt: 'Dư nợ còn lại (z-score của log1p)',
  log_d2_max_dpd_6m: 'Số ngày quá hạn lớn nhất 6 tháng gần nhất (z-score của log1p)',
};

const W = 720;
const H = 440;
const CX = W / 2;
const CY = H / 2;
const r1 = (v: number) => Math.round(v * 10) / 10; // coordinates; a NaN would stay NaN so the QA scan can catch it

interface NodeInfo {
  node: ResearchGraphNode;
  kind: Kind;
  rank: number;
  alpha: number;
  pct: number;
  open: boolean;
  declined: boolean;
  overdue: boolean;
  recent6m: boolean;
  highUtil: boolean;
  warning: boolean;
  days: number | null;
}

function describe(nodes: readonly ResearchGraphNode[], rels: readonly ResearchGraphEdge[]): NodeInfo[] {
  const relOf = new Map(rels.map((e) => [e.end, e]));
  const pct = new Map<string, number>();
  for (const kind of KINDS) {
    const group = rels.filter((e) => e.type === BRANCH[kind].rel);
    largestRemainderPercent(group.map((e) => e.properties.gat_attention_weight), 1).forEach((p, i) => pct.set(group[i].id, p));
  }
  return nodes.slice(1).map((node) => {
    const p = node.properties;
    const kind = node.labels[0] as Kind;
    const rel = relOf.get(node.id);
    const prev = kind === 'PrevApplication';
    const declined = prev && p.status_declined === 1;
    // applprev DPD is z-scored log1p(dpd): any real overdue day sits ~10 sd above the (mostly zero) mean
    const overdue = prev ? (p.log_actualdpd_pit ?? 0) > 1 : p.has_any_overdue === 1;
    const recent6m = !prev && p.has_recent_6m_dpd_gt0 === 1;
    return {
      node, kind, declined, overdue, recent6m,
      rank: p.rank ?? 0,
      alpha: rel?.properties.gat_attention_weight ?? 0,
      pct: rel ? pct.get(rel.id) ?? 0 : 0,
      open: prev ? p.status_active_pit === 1 : p.is_active_slot === 1,
      highUtil: !prev && p.is_high_utilization === 1,
      warning: declined || overdue || recent6m,
      days: node.days_before_t0 ?? null,
    };
  });
}

const nodeName = (n: NodeInfo) => `${n.kind === 'PrevApplication' ? 'Hồ sơ vay trước' : 'Hợp đồng bureau'} #${n.rank + 1}`;
const level = (z: number | undefined) => (z === undefined ? null : z > 0.5 ? 'Cao hơn trung bình' : z < -0.5 ? 'Thấp hơn trung bình' : 'Gần mức trung bình');

function businessTags(n: NodeInfo): string[] {
  const tags = [n.open ? 'Đang hoạt động' : 'Đã đóng'];
  if (n.declined) tags.push('Bị từ chối');
  if (n.overdue) tags.push(n.kind === 'PrevApplication' ? 'Có nợ quá hạn tại T0' : 'Từng quá hạn');
  if (n.recent6m) tags.push('Quá hạn 6 tháng gần nhất');
  if (n.highUtil) tags.push('Hạn mức sử dụng cao');
  const amount = level(n.node.properties[n.kind === 'PrevApplication' ? 'log_credamount' : 'log_credit_exposure']);
  if (amount) tags.push(`Số tiền: ${amount.toLowerCase()}`);
  return tags;
}

function summarize(c: ResearchSampleCase, infos: NodeInfo[]): string[] {
  const zone = ZONE[c.zone_by_capacity.capacity_20pct] ?? ZONE.MAKER_CHECKER_REVIEW;
  const lines = [
    `PD mô phỏng (ens_e10_gated_lr) ${(c.pd * 100).toFixed(2)}% → vùng "${zone.label}" ở công suất duyệt tay 20%. Kết quả thực tế của hồ sơ: ${c.target === 1 ? 'vỡ nợ' : 'không vỡ nợ'}.`,
  ];
  if (infos.length === 0) {
    lines.push('Khách hàng chưa có hồ sơ vay nội bộ lẫn hợp đồng bureau trước ngày xét (k_prev = 0, k_cba = 0). Mô hình xử lý an toàn theo cơ chế MNAR: '
      + 'việc thiếu lịch sử được xem là một tín hiệu riêng, không điền giá trị giả, và điểm dựa vào thông tin hồ sơ hiện tại.');
    return lines;
  }
  const counts = KINDS.map((k) => `${infos.filter((n) => n.kind === k).length} ${k === 'PrevApplication' ? 'hồ sơ vay nội bộ' : 'hợp đồng bureau'}`);
  lines.push(`Đồ thị có ${counts.join(' và ')}. Trọng số chú ý được chuẩn hóa riêng trong từng nhánh (mỗi nhánh 100%), nên chỉ so sánh trong cùng nhánh.`);
  const top = [...infos].sort((a, b) => b.pct - a.pct || a.rank - b.rank).slice(0, 2);
  lines.push(`Ảnh hưởng lớn nhất: ${top.map((n) => `${nodeName(n)} (${n.pct.toFixed(1)}% nhánh ${BRANCH[n.kind].label}; ${businessTags(n).slice(0, 3).join(', ').toLowerCase()})`).join(' và ')}.`);
  const warn = infos.filter((n) => n.warning);
  const warnByBranch = KINDS.map((k) => {
    const g = warn.filter((n) => n.kind === k);
    return g.length ? `nhánh ${BRANCH[k].label} chiếm ${g.reduce((a, n) => a + n.pct, 0).toFixed(1)}% trọng số của nhánh (${g.length} hợp đồng)` : null;
  }).filter(Boolean);
  lines.push(warn.length
    ? `Có ${warn.length} hợp đồng mang cảnh báo (bị từ chối / quá hạn): ${warnByBranch.join('; ')}.`
    : 'Không có hợp đồng nào bị từ chối hay quá hạn trước T0.');
  return lines;
}

// ------------------------------------------------------------------ the three views
const EmptyNote: React.FC<{ x: number; y: number; text: string }> = ({ x, y, text }) => (
  <text x={x} y={y} textAnchor="middle" className="fill-[#8a9d91] text-[11px]">{text}</text>
);

const WarnDot: React.FC<{ x: number; y: number }> = ({ x, y }) => <circle cx={r1(x)} cy={r1(y)} r={4} fill="#f43f5e" stroke="#0c1210" strokeWidth={1.5} />;

interface ViewProps {
  c: ResearchSampleCase;
  shown: NodeInfo[];
  all: NodeInfo[];
  selectedId: string;
  onSelect: (id: string) => void;
}

function selectable(id: string, label: string, selectedId: string, onSelect: (id: string) => void) {
  return {
    role: 'button', tabIndex: 0, 'aria-pressed': id === selectedId, 'aria-label': label, className: 'cursor-pointer focus:outline-none',
    onClick: () => onSelect(id),
    onKeyDown: (ev: React.KeyboardEvent) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); onSelect(id); } },
  } as const;
}

const CaseNode: React.FC<{ c: ResearchSampleCase; x: number; y: number; selectedId: string; onSelect: (id: string) => void }> = ({ c, x, y, selectedId, onSelect }) => {
  const zone = ZONE[c.zone_by_capacity.capacity_20pct] ?? ZONE.MAKER_CHECKER_REVIEW;
  const id = c.graph.nodes[0].id;
  return (
    <g {...selectable(id, `Khách hàng hồ sơ ${c.case_id}`, selectedId, onSelect)}>
      <circle cx={r1(x)} cy={r1(y)} r={38} fill="none" stroke={zone.color} strokeOpacity={0.45} strokeWidth={8} />
      <circle cx={r1(x)} cy={r1(y)} r={28} fill="#064e3b" stroke={id === selectedId ? '#eef4ee' : '#34d399'} strokeWidth={id === selectedId ? 3 : 2} />
      <text x={r1(x)} y={r1(y + 4)} textAnchor="middle" className="fill-[#eef4ee] text-[10px] font-semibold pointer-events-none">{c.case_id}</text>
    </g>
  );
};

const NODE_R = 14;
const ARC_GAP = 2 * NODE_R + 8; // min distance between neighbours on one ring (diameter + breathing room)
const LABEL_TOP_K = 10; // per branch (cases keep <= 20 per branch); every other node keeps its % in <title>

const ConcentricView: React.FC<ViewProps> = ({ c, shown, selectedId, onSelect }) => {
  const RADII = [90, 150, 200];
  const ringOf = (a: number) => (a >= 0.2 ? 0 : a >= 0.05 ? 1 : 2);
  const span: Record<Kind, [number, number]> = { PrevApplication: [110, 250], BureauContract: [-70, 70] };
  // Angles are spread per ring (not per branch), so a crowded branch never stacks two nodes on one ring.
  const placed = KINDS.flatMap((kind) => {
    const group = shown.filter((n) => n.kind === kind).sort((a, b) => b.alpha - a.alpha || a.rank - b.rank);
    const labelled = new Set(group.slice(0, LABEL_TOP_K).map((n) => n.node.id));
    const [lo, hi] = span[kind];
    const spanRad = ((hi - lo) * Math.PI) / 180;
    return RADII.flatMap((base, ring) => {
      const onRing = group.filter((n) => ringOf(n.alpha) === ring);
      const r = Math.min(Math.max(base, (onRing.length * ARC_GAP) / spanRad), 205); // widen a crowded ring
      return onRing.map((n, i) => {
        const th = ((lo + ((i + 0.5) * (hi - lo)) / onRing.length) * Math.PI) / 180;
        const cos = Math.cos(th);
        const lr = r + NODE_R + 6; // label sits outside the node, on the same ray
        return {
          n, x: CX + r * cos, y: CY + r * Math.sin(th), lx: CX + lr * cos, ly: CY + lr * Math.sin(th),
          anchor: (cos > 0.2 ? 'start' : cos < -0.2 ? 'end' : 'middle') as 'start' | 'end' | 'middle',
          showLabel: labelled.has(n.node.id),
        };
      });
    });
  });
  return (
    <>
      {RADII.map((r, i) => (
        <g key={r}>
          <circle cx={CX} cy={CY} r={r} fill="none" stroke="#dcffec" strokeOpacity={0.08} strokeDasharray="3 5" />
          <text x={CX} y={CY - r - 4} textAnchor="middle" className="fill-[#7d9386] text-[9px]">{['α ≥ 20%', 'α 5–20%', 'α < 5%'][i]}</text>
        </g>
      ))}
      <text x={60} y={24} className="fill-[#8a9d91] text-[11px]">← {BRANCH.PrevApplication.label}</text>
      <text x={W - 60} y={24} textAnchor="end" className="fill-[#8a9d91] text-[11px]">{BRANCH.BureauContract.label} →</text>
      {placed.map(({ n, x, y }) => {
        const muted = !n.warning && n.alpha < 0.05;
        return (
          <line key={`e-${n.node.id}`} x1={CX} y1={CY} x2={r1(x)} y2={r1(y)} stroke={BRANCH[n.kind].color} strokeOpacity={muted ? 0.2 : 0.35 + 0.65 * n.alpha}
            strokeWidth={r1(1.5 + 10 * n.alpha)} strokeDasharray={n.open ? undefined : '6 4'} strokeLinecap="round">
            <title>{`${nodeName(n)} · trọng số chú ý ${n.pct.toFixed(1)}% · ${n.open ? 'đang mở (nét liền)' : 'đã đóng (nét đứt)'}`}</title>
          </line>
        );
      })}
      <CaseNode c={c} x={CX} y={CY} selectedId={selectedId} onSelect={onSelect} />
      {placed.map(({ n, x, y, lx, ly, anchor, showLabel }) => {
        const muted = !n.warning && n.alpha < 0.05;
        const active = n.node.id === selectedId;
        return (
          <g key={n.node.id} {...selectable(n.node.id, nodeName(n), selectedId, onSelect)}>
            <title>{`${nodeName(n)} · ${n.pct.toFixed(1)}%`}</title>
            {/* only the node is dimmed for a low-weight contract; its % label keeps full contrast */}
            <g opacity={muted ? 0.55 : 1}>
              <circle cx={r1(x)} cy={r1(y)} r={NODE_R} fill="#16211c" stroke={active ? '#eef4ee' : BRANCH[n.kind].color} strokeWidth={active ? 3 : 1.5} />
              <text x={r1(x)} y={r1(y + 3.5)} textAnchor="middle" className="fill-[#eef4ee] text-[9px] font-semibold pointer-events-none">#{n.rank + 1}</text>
            </g>
            {(showLabel || active) && (
              <text x={r1(lx)} y={r1(ly + 3.5)} textAnchor={anchor} className="fill-[#d7e2da] text-[9px] font-mono pointer-events-none">{n.pct.toFixed(1)}%</text>
            )}
            {n.warning && <WarnDot x={x + 10} y={y - 10} />}
          </g>
        );
      })}
    </>
  );
};

// Sankey: contracts are stacked with a fixed gap and a minimum height; the column titles own a reserved header strip.
const SK = { contract: 110, branch: 380, customer: 620, HEADER: 40, THICK: 120, MIN_H: 6, GAP: 4, BR_GAP: 36, LABEL_STEP: 11, EMPTY_H: 60 };

function sankeyLayout(shown: NodeInfo[], all: NodeInfo[]) {
  let y = SK.HEADER;
  const branches = KINDS.map((kind) => {
    const has = all.some((n) => n.kind === kind);
    const top = y;
    let cur = top;
    let lastLabel = -Infinity;
    const items = shown.filter((n) => n.kind === kind).map((n) => {
      const raw = (n.pct / 100) * SK.THICK;
      const h = Math.max(SK.MIN_H, raw);
      const labelY = Math.max(cur + h / 2 + 3, lastLabel + SK.LABEL_STEP); // labels never closer than one text line
      lastLabel = labelY;
      const item = { n, y0: cur, h, raw, labelY };
      cur += h + SK.GAP;
      return item;
    });
    const stackH = items.length ? cur - SK.GAP - top : 0;
    const bandH = has ? Math.max(stackH, SK.THICK, items.length ? lastLabel - top + 4 : 0) : SK.EMPTY_H;
    y = top + bandH + SK.BR_GAP;
    return { kind, has, top, bandH, bTop: top + (bandH - SK.THICK) / 2, items };
  });
  const bottom = y - SK.BR_GAP;
  return { branches, mid: (SK.HEADER + bottom) / 2, height: Math.max(H, bottom + 24) };
}

const SankeyView: React.FC<ViewProps> = ({ c, shown, all, selectedId, onSelect }) => {
  const { branches, mid } = sankeyLayout(shown, all);
  const present = branches.filter((b) => b.has).map((b) => b.kind);
  const outThick = 64;
  const custTop = mid - (outThick * Math.max(present.length, 1)) / 2;
  const ribbon = (x1: number, a1: number, b1: number, x2: number, a2: number, b2: number) => {
    const m = (x1 + x2) / 2;
    return `M${r1(x1)} ${r1(a1)} C${r1(m)} ${r1(a1)} ${r1(m)} ${r1(a2)} ${r1(x2)} ${r1(a2)} L${r1(x2)} ${r1(b2)} C${r1(m)} ${r1(b2)} ${r1(m)} ${r1(b1)} ${r1(x1)} ${r1(b1)} Z`;
  };
  return (
    <>
      <text x={SK.contract} y={22} textAnchor="middle" className="fill-[#8a9d91] text-[11px]">Từng hợp đồng</text>
      <text x={SK.branch + 10} y={22} textAnchor="middle" className="fill-[#8a9d91] text-[11px]">2 nhánh tổng</text>
      <text x={SK.customer + 10} y={22} textAnchor="middle" className="fill-[#8a9d91] text-[11px]">Khách hàng</text>
      {branches.map(({ kind, has, top, bandH, bTop, items }) => {
        if (!has) {
          return <EmptyNote key={kind} x={SK.branch} y={top + bandH / 2} text={`Không có ${kind === 'PrevApplication' ? 'hồ sơ vay nội bộ' : 'hợp đồng bureau'} trước T0`} />;
        }
        let acc = 0;
        const oi = present.indexOf(kind);
        return (
          <g key={kind}>
            {items.map(({ n, y0, h, raw, labelY }) => {
              const a2 = bTop + acc;
              acc += raw;
              const active = n.node.id === selectedId;
              return (
                <g key={n.node.id} {...selectable(n.node.id, nodeName(n), selectedId, onSelect)}>
                  <path d={ribbon(SK.contract + 10, y0, y0 + h, SK.branch, a2, a2 + raw)} fill={BRANCH[kind].color}
                    fillOpacity={n.warning ? 0.75 : 0.35} stroke={active ? '#eef4ee' : 'none'}>
                    <title>{`${nodeName(n)} → ${BRANCH[kind].label}: ${n.pct.toFixed(1)}%`}</title>
                  </path>
                  <rect x={SK.contract} y={r1(y0)} width={10} height={r1(h)} fill={BRANCH[kind].color} />
                  <text x={SK.contract - 6} y={r1(labelY)} textAnchor="end" className="fill-[#d7e2da] text-[9px] font-mono">
                    #{n.rank + 1} {n.pct.toFixed(1)}%
                  </text>
                  {n.warning && <WarnDot x={SK.contract + 5} y={y0 + h / 2} />}
                </g>
              );
            })}
            <rect x={SK.branch} y={r1(bTop)} width={20} height={SK.THICK} fill={BRANCH[kind].color} fillOpacity={0.85} />
            <text x={SK.branch + 10} y={r1(bTop - 6)} textAnchor="middle" className="fill-[#d7e2da] text-[10px]">
              {BRANCH[kind].label} · <tspan className="font-mono">100.0%</tspan>
            </text>
            <path d={ribbon(SK.branch + 20, bTop, bTop + SK.THICK, SK.customer, custTop + oi * outThick, custTop + (oi + 1) * outThick)}
              fill={BRANCH[kind].color} fillOpacity={0.2} />
          </g>
        );
      })}
      <rect x={SK.customer} y={r1(custTop)} width={20} height={r1(outThick * Math.max(present.length, 1))} rx={3} fill="#064e3b" stroke="#34d399" />
      <g {...selectable(c.graph.nodes[0].id, `Khách hàng hồ sơ ${c.case_id}`, selectedId, onSelect)}>
        <text x={SK.customer + 28} y={r1(mid + 4)} className="fill-[#d7e2da] text-[10px] font-semibold">#{c.case_id}</text>
      </g>
    </>
  );
};

const TICKS: readonly [number, string][] = [[7, '1 tuần'], [30, '1 tháng'], [90, '3 tháng'], [365, '1 năm'], [730, '2 năm'], [1825, '5 năm'], [3650, '10 năm']];

// Timeline: greedy lane packing per side (sort by x, first lane whose last node is ≥ MIN_DX away); deterministic for SSR.
const TL = { T0X: 640, X0: 110, UNKNOWN_X: 45, TOP: 44, FIRST: 50, STEP: 38, MIN_DX: 38, UNKNOWN_STEP: 30 };

function timelineLayout(shown: NodeInfo[], all: NodeInfo[]) {
  const dated = all.filter((n) => n.days !== null);
  const maxD = Math.max(30, ...dated.map((n) => n.days as number));
  const xOf = (d: number) => TL.T0X - (Math.log1p(d) / Math.log1p(maxD)) * (TL.T0X - TL.X0); // log scale: recent months stay readable
  const sides = KINDS.map((kind) => {
    const lastX: number[] = [];
    const packed = shown.filter((n) => n.kind === kind && n.days !== null)
      .map((n) => ({ n, x: xOf(n.days as number) }))
      .sort((a, b) => a.x - b.x || a.n.rank - b.n.rank)
      .map((it) => {
        let lane = lastX.findIndex((lx) => it.x - lx >= TL.MIN_DX);
        if (lane === -1) lane = lastX.push(it.x) - 1;
        else lastX[lane] = it.x;
        return { ...it, lane };
      });
    const unknown = shown.filter((n) => n.kind === kind && n.days === null);
    const extent = Math.max(
      TL.FIRST + (Math.max(lastX.length, 1) - 1) * TL.STEP + 22,
      unknown.length ? 45 + (unknown.length - 1) * TL.UNKNOWN_STEP + 22 : 0,
      120,
    );
    return { kind, packed, unknown, extent };
  });
  const cy = TL.TOP + sides[0].extent;
  return { cy, xOf, maxD, sides, height: Math.max(H, cy + sides[1].extent + 30) };
}

const TimelineView: React.FC<ViewProps> = ({ c, shown, all, selectedId, onSelect }) => {
  const { cy, xOf, maxD, sides, height } = timelineLayout(shown, all);
  const placed = sides.flatMap(({ kind, packed, unknown }) => {
    const sign = kind === 'PrevApplication' ? -1 : 1;
    return [
      ...packed.map(({ n, x, lane }) => ({ n, x, y: cy + sign * (TL.FIRST + lane * TL.STEP) })),
      ...unknown.map((n, i) => ({ n, x: TL.UNKNOWN_X, y: cy + sign * (45 + i * TL.UNKNOWN_STEP) })),
    ];
  });
  return (
    <>
      {/* T0 caption in the header strip, right-aligned so it is never clipped by the viewBox */}
      <text x={TL.T0X} y={16} textAnchor="end" className="fill-rose-300 text-[10px] font-semibold">Ngày xét hồ sơ (T0)</text>
      <text x={TL.T0X} y={30} textAnchor="end" className="fill-[#8a9d91] text-[9px]">{c.date_decision}</text>
      <text x={TL.X0} y={24} className="fill-[#8a9d91] text-[11px]">↑ {BRANCH.PrevApplication.label}</text>
      <text x={TL.X0} y={height - 12} className="fill-[#8a9d91] text-[11px]">↓ {BRANCH.BureauContract.label}</text>
      <line x1={TL.X0} y1={r1(cy)} x2={TL.T0X} y2={r1(cy)} stroke="#4b6358" strokeWidth={1.5} />
      {TICKS.filter(([d]) => d <= maxD).map(([d, label]) => (
        <g key={d}>
          <line x1={r1(xOf(d))} y1={r1(cy - 4)} x2={r1(xOf(d))} y2={r1(cy + 4)} stroke="#4b6358" />
          <text x={r1(xOf(d))} y={r1(cy + 16)} textAnchor="middle" className="fill-[#7d9386] text-[9px]">{label}</text>
        </g>
      ))}
      <line x1={TL.T0X} y1={36} x2={TL.T0X} y2={r1(height - 30)} stroke="#f43f5e" strokeWidth={2} />
      <line x1={TL.UNKNOWN_X + 30} y1={36} x2={TL.UNKNOWN_X + 30} y2={r1(height - 30)} stroke="#dcffec" strokeOpacity={0.12} strokeDasharray="4 4" />
      <text x={TL.UNKNOWN_X} y={r1(cy + 4)} textAnchor="middle" className="fill-[#7d9386] text-[9px]">Không rõ ngày</text>
      {all.length === 0 && <EmptyNote x={(TL.X0 + TL.T0X) / 2} y={r1(cy - 24)} text="Không có sự kiện nào trước T0 để đặt lên trục thời gian" />}
      {placed.map(({ n, x, y }) => {
        const active = n.node.id === selectedId;
        const r = 7 + 10 * n.alpha;
        return (
          <g key={n.node.id} {...selectable(n.node.id, nodeName(n), selectedId, onSelect)}>
            {n.days !== null && <line x1={r1(x)} y1={r1(cy)} x2={r1(x)} y2={r1(y)} stroke={BRANCH[n.kind].color} strokeOpacity={0.35} />}
            <circle cx={r1(x)} cy={r1(y)} r={r1(r)} fill="#16211c" stroke={active ? '#eef4ee' : BRANCH[n.kind].color}
              strokeWidth={active ? 3 : 1.5} strokeDasharray={n.open ? undefined : '3 2'}>
              <title>{`${nodeName(n)} · ${n.days === null ? 'không rõ ngày' : `${n.days} ngày trước T0`} · ${n.pct.toFixed(1)}%`}</title>
            </circle>
            <text x={r1(x)} y={r1(y + 3)} textAnchor="middle" className="fill-[#eef4ee] text-[8px] pointer-events-none">#{n.rank + 1}</text>
            {n.warning && <WarnDot x={x + r - 2} y={y - r + 2} />}
          </g>
        );
      })}
    </>
  );
};

// ------------------------------------------------------------------ viewer
interface HeteroEgoGraphViewerProps {
  cases: readonly ResearchSampleCase[];
  initialMode?: GraphMode;
  initialCaseIndex?: number;
}

export const HeteroEgoGraphViewer: React.FC<HeteroEgoGraphViewerProps> = ({ cases, initialMode = 'concentric', initialCaseIndex = 0 }) => {
  const [caseIdx, setCaseIdx] = useState(Math.min(Math.max(initialCaseIndex, 0), cases.length - 1));
  const [mode, setMode] = useState<GraphMode>(initialMode);
  const [warnOnly, setWarnOnly] = useState(false);
  const [selectedId, setSelectedId] = useState<string>(cases[caseIdx]?.graph.nodes[0].id ?? '');
  const [copied, setCopied] = useState(false);
  if (cases.length === 0) return null;

  const c = cases[caseIdx];
  const { nodes, relationships, cypher_preview: cypher } = c.graph;
  const all = describe(nodes, relationships);
  const shown = warnOnly ? all.filter((n) => n.warning) : all;
  const selectedInfo = all.find((n) => n.node.id === selectedId) ?? null;
  const selectedNode = selectedInfo?.node ?? nodes[0];
  const branchTotal = (kind: Kind) => {
    const group = all.filter((n) => n.kind === kind);
    return group.length ? `${group.reduce((a, n) => a + n.pct, 0).toFixed(1)}%` : '— (không có nút)';
  };
  const cypherText = cypher.join('\n');
  const View = mode === 'concentric' ? ConcentricView : mode === 'sankey' ? SankeyView : TimelineView;
  const viewH = mode === 'sankey' ? sankeyLayout(shown, all).height : mode === 'timeline' ? timelineLayout(shown, all).height : H;

  const pickCase = (i: number) => {
    setCaseIdx(i);
    setSelectedId(cases[i].graph.nodes[0].id);
  };
  const copyCypher = () => {
    navigator.clipboard?.writeText(cypherText).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }).catch(() => setCopied(false));
  };
  const btn = (on: boolean) =>
    `px-3 py-1.5 rounded-full text-xs font-semibold border cursor-pointer focus-ring transition-colors ${
      on ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/50' : 'bg-[#0c1210] text-[#b9c8bf] border-[#dcffec15] hover:border-emerald-500/30'
    }`;

  return (
    <section aria-labelledby="ego-graph-title" className="rounded-2xl bg-[#131b17] border border-[#dcffec12] p-5 space-y-4">
      <div>
        <h3 id="ego-graph-title" className="text-sm font-bold text-[#eef4ee] flex items-center gap-2">
          <Share2 className="w-4 h-4 text-emerald-400" /> Đồ thị quan hệ hợp đồng của hồ sơ #{c.case_id}
        </h3>
        <p className="text-xs text-[#8a9d91] mt-1 leading-relaxed">
          Mạng GATv2 dị thể (E08) đọc {all.length} nút quanh hồ sơ; trọng số chú ý cho biết mạng dựa vào nút đó bao nhiêu khi chấm điểm.
          Tổng mỗi nhánh: nội bộ <strong className="text-[#eef4ee] font-mono">{branchTotal('PrevApplication')}</strong>,
          bureau <strong className="text-[#eef4ee] font-mono">{branchTotal('BureauContract')}</strong>.
        </p>
      </div>

      <div role="group" aria-label="Chọn hồ sơ mẫu" className="flex flex-wrap gap-2">
        {cases.map((sc, i) => (
          <button key={sc.case_id} type="button" aria-pressed={i === caseIdx} onClick={() => pickCase(i)} className={btn(i === caseIdx)}>
            {CASE_LABEL[sc.key] ?? sc.key} · #{sc.case_id}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <div role="group" aria-label="Chế độ đồ thị" className="flex flex-wrap gap-2">
          {MODES.map((m) => (
            <button key={m.id} type="button" aria-pressed={mode === m.id} onClick={() => setMode(m.id)} className={btn(mode === m.id)}>{m.label}</button>
          ))}
        </div>
        <label className="ml-auto flex items-center gap-2 text-xs text-[#d7e2da] cursor-pointer">
          <input type="checkbox" checked={warnOnly} onChange={(e) => setWarnOnly(e.target.checked)} className="accent-rose-400" />
          Chỉ hiện hợp đồng có cảnh báo
        </label>
      </div>

      <div className="rounded-xl border border-emerald-500/25 bg-emerald-950/20 p-3">
        <div className="text-xs font-bold text-emerald-200 flex items-center gap-1.5 mb-1"><Sparkles className="w-3.5 h-3.5" /> Tóm tắt nhận định AI</div>
        <ul className="list-disc pl-4 space-y-0.5 text-xs text-[#d7e2da] leading-relaxed">
          {summarize(c, all).map((line) => <li key={line}>{line}</li>)}
        </ul>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[1fr_19rem] gap-4">
        <div className="space-y-2">
          <svg viewBox={`0 0 ${W} ${r1(viewH)}`} className="w-full h-auto rounded-xl bg-[#0c1210] border border-[#dcffec0d]" role="img" data-graph-mode={mode}
            aria-label={`${MODES.find((m) => m.id === mode)?.label}: hồ sơ ${c.case_id}, ${all.length} hợp đồng liên quan`}>
            <View c={c} shown={shown} all={all} selectedId={selectedNode.id} onSelect={setSelectedId} />
          </svg>
          {all.length === 0 && (
            <p role="status" className="text-xs text-[#8a9d91]">Hồ sơ này không có cạnh nào: đồ thị chỉ còn nút khách hàng (ca rỗng MNAR).</p>
          )}
          {warnOnly && all.length > 0 && shown.length === 0 && (
            <p role="status" className="text-xs text-[#8a9d91]">Không có hợp đồng nào mang cảnh báo trong hồ sơ này.</p>
          )}
          <p className="text-[10px] text-[#7d9386]">
            Nét liền = hợp đồng đang mở · nét đứt = đã đóng · chấm đỏ = bị từ chối / quá hạn · vòng màu quanh khách hàng = vùng phân luồng ở công suất 20%.
            {warnOnly && ' Đang lọc: % vẫn tính trên toàn nhánh.'}
          </p>
        </div>

        <aside aria-live="polite" className="rounded-xl bg-[#0c1210] border border-[#dcffec0d] p-3 max-h-[30rem] overflow-y-auto space-y-3">
          <div>
            <div className="text-xs font-bold text-[#eef4ee]">{selectedInfo ? nodeName(selectedInfo) : `Khách hàng hồ sơ #${c.case_id}`}</div>
            <div className="text-[10px] text-[#7d9386] font-mono">{selectedNode.id}</div>
          </div>
          {/* Tier 1: business reading */}
          <div className="flex flex-wrap gap-1.5">
            {(selectedInfo
              ? [...businessTags(selectedInfo), selectedInfo.days === null ? 'Không rõ ngày bắt đầu' : `${selectedInfo.days} ngày trước T0`, `Trọng số ${selectedInfo.pct.toFixed(1)}%`]
              : [`PD mô phỏng ${(c.pd * 100).toFixed(2)}%`, ...(['requested_credit_amount', 'main_monthly_income', 'debt_service_ratio'] as const)
                .map((k) => `${PROPERTY_HELP[k].replace(/ \(.*\)$/, '')}: ${(level(selectedNode.properties[k]) ?? '—').toLowerCase()}`)]
            ).map((t) => (
              <span key={t} className={`px-2 py-0.5 rounded-full text-[10px] border ${/từ chối|quá hạn/i.test(t) ? 'border-rose-500/50 text-rose-200 bg-rose-950/40' : 'border-[#dcffec20] text-[#d7e2da]'}`}>{t}</span>
            ))}
          </div>
          {/* Tier 2: technical values (collapsed) */}
          <details className="rounded-lg border border-[#dcffec0d] px-2 py-1.5">
            <summary className="text-[11px] font-semibold text-[#b9c8bf] cursor-pointer">Chi tiết kỹ thuật (z-score / log1p) & Cypher</summary>
            <dl className="space-y-1.5 mt-2">
              {Object.entries(selectedNode.properties).filter(([k]) => !k.startsWith('obs_') && !k.startsWith('log1p_k')).map(([k, v]) => (
                <div key={k} className="text-[11px]">
                  <dt className="flex justify-between gap-2">
                    <span className="font-mono text-[#b9c8bf] truncate">{k}</span>
                    <span className="font-mono text-[#eef4ee]">{Number(v.toFixed(4))}</span>
                  </dt>
                  {PROPERTY_HELP[k] && <dd className="text-[10px] text-[#8a9d91]">{PROPERTY_HELP[k]}</dd>}
                </div>
              ))}
            </dl>
            <div className="flex justify-between items-center mt-3 mb-1">
              <span className="text-[11px] font-semibold text-[#b9c8bf]">Cypher Preview (Neo4j)</span>
              <button type="button" onClick={copyCypher}
                className="px-2 py-0.5 rounded-lg text-[10px] font-semibold border border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/10 flex items-center gap-1 cursor-pointer focus-ring">
                {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />} {copied ? 'Đã sao chép' : 'Sao chép'}
              </button>
            </div>
            <pre className="text-[10px] leading-relaxed font-mono text-[#b9c8bf] whitespace-pre-wrap break-all">{cypherText}</pre>
          </details>
        </aside>
      </div>
    </section>
  );
};
