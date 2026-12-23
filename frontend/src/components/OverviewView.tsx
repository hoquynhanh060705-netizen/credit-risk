import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState, useEffect } from 'react';
import {
  Users,
  TrendingUp,
  Award,
  ArrowRight,
  Activity,
  Sparkles,
  Inbox,
  Undo2,
  Hourglass,
  Gauge,
  CheckCircle2,
  XCircle,
  ListChecks,
  BookOpen,
  ShieldCheck,
} from 'lucide-react';
import { LiveServingBadge } from './LiveServingBadge';
import type { AppRole, BenchmarkOverview, DualCaseSummary, PortfolioInsightsResponse, QueueSummary, StaffWorkload } from '../types';
import { getBenchmarkOverview, getDualCases, getPortfolioInsights, getQueueSummary } from '../api';
import { DualModelCards } from './DualModelCards';
import { NoticedCarousel } from './NoticedCarousel';
import { aucDeltaNote, fmtDelta } from '../utils/metricDelta';

interface OverviewViewProps {
  onOpenQueue: (status?: string) => void;
  onNavigate?: (view: 'queue' | 'comparator' | 'monitoring' | 'overview' | 'insights') => void;
  role?: AppRole;
  workload?: StaffWorkload | null;
  staffId?: string;
  /** Opens CaseDetailModal straight from a desk table row. */
  onSelectCase?: (caseId: number) => void;
  /** Bumped by App after a decision / approval so KPIs and desk tables reload. */
  refreshTick?: number;
}

/** Maker / checker get an operations desk; only risk_manager sees model-monitoring numbers. */
export const OverviewView: React.FC<OverviewViewProps> = ({ role = 'risk_manager', workload = null, staffId = '', onSelectCase, refreshTick = 0, onOpenQueue, onNavigate }) =>
  role === 'risk_manager' ? <PortfolioOverview onOpenQueue={onOpenQueue} onNavigate={onNavigate} />
    : <OperationsDesk role={role} staffId={staffId} workload={workload} refreshTick={refreshTick} onOpenQueue={onOpenQueue} onSelectCase={onSelectCase} />;

interface KpiCardProps {
  label: string;
  value: React.ReactNode;
  hint: string;
  icon: React.ElementType;
  tone?: 'default' | 'alert';
  onClick?: () => void;
}

const KpiCard: React.FC<KpiCardProps> = ({ label, value, hint, icon: Icon, tone = 'default', onClick }) => {
  const alert = tone === 'alert';
  const body = (
    <>
      <div className={`flex items-center justify-between ${alert ? 'text-rose-200' : 'text-[#8a9d91]'}`}>
        <span className="text-[11px] font-semibold uppercase tracking-wider">{label}</span>
        <Icon className={`w-4 h-4 ${alert ? 'text-rose-300' : 'text-emerald-400'}`} aria-hidden="true" />
      </div>
      <div className={`mt-2 text-2xl sm:text-3xl font-extrabold font-mono ${alert ? 'text-rose-100' : 'text-[#eef4ee]'}`}>{value}</div>
      <p className={`text-xs mt-1 ${alert ? 'text-rose-200/80' : 'text-[#8a9d91]'}`}>{hint}</p>
    </>
  );
  const cls = `p-4 rounded-2xl border shadow-lg text-left w-full ${alert ? 'bg-rose-950/40 border-rose-500/50' : 'bg-[#131b17] border-[#dcffec12]'}`;
  return onClick ? (
    <button type="button" onClick={onClick} className={`${cls} cursor-pointer hover:border-emerald-500/40 focus-ring transition-colors`}>{body}</button>
  ) : (
    <div className={cls}>{body}</div>
  );
};

const fmt = (n: number) => n.toLocaleString('vi-VN');
const plainAmount = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? 'N/A' : v.toLocaleString('vi-VN'));
const sameStaff = (a: string | null | undefined, b: string) => !!a && a.normalize('NFKC').toLowerCase().trim() === b.normalize('NFKC').toLowerCase().trim();
const TIER: Record<string, { label: string; cls: string }> = {
  LOW: { label: 'Thấp', cls: 'text-[#8ee9b7] border-emerald-500/30 bg-emerald-950/50' },
  MEDIUM: { label: 'Vừa', cls: 'text-[#f2c770] border-amber-500/30 bg-amber-950/50' },
  HIGH: { label: 'Cao', cls: 'text-[#f6a38e] border-orange-500/30 bg-orange-950/50' },
  CRITICAL: { label: 'Rất cao', cls: 'text-rose-300 border-rose-500/30 bg-rose-950/50' },
};
const ACTION_LABEL: Record<string, string> = { APPROVE: 'Duyệt', REJECT: 'Từ chối', OVERRIDE: 'Duyệt ngoại lệ', ESCALATE: 'Chuyển cấp trên' };
const PRIORITY_ROWS = 6;

/** Fetch keyed by `key`: loading = no result for the current key yet (no synchronous setState inside the effect). */
function useKeyedCases(key: string, load: () => Promise<DualCaseSummary[]>) {
  const [res, setRes] = useState<{ key: string; rows: DualCaseSummary[] | null } | null>(null);
  useEffect(() => {
    let alive = true;
    load().then((rows) => { if (alive) setRes({ key, rows }); }).catch(() => { if (alive) setRes({ key, rows: null }); });
    return () => { alive = false; };
    // `load` is rebuilt every render; `key` carries everything it depends on
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { loading: res?.key !== key, rows: res?.key === key ? res.rows : null };
}

const Panel: React.FC<{ title: string; icon: React.ElementType; children: React.ReactNode; action?: React.ReactNode; className?: string }> = ({ title, icon: Icon, children, action, className = '' }) => (
  <section aria-label={title} className={`rounded-2xl bg-[#131b17] border border-[#dcffec12] p-5 ${className}`}>
    <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
      <h2 className="text-sm font-bold text-[#eef4ee] flex items-center gap-2"><Icon className="w-4 h-4 text-emerald-400" aria-hidden="true" /> {title}</h2>
      {action}
    </div>
    {children}
  </section>
);

const TableState: React.FC<{ loading: boolean; failed: boolean; empty: boolean; emptyText: string; onRetry: () => void }> = ({ loading, failed, empty, emptyText, onRetry }) =>
  loading ? <p role="status" className="py-8 text-center text-xs text-[#8a9d91]">Đang tải hồ sơ...</p>
  : failed ? (
    <p role="alert" className="py-8 text-center text-xs text-rose-300">
      Không tải được danh sách hồ sơ. <button type="button" onClick={onRetry} className="underline cursor-pointer focus-ring">Thử lại</button>
    </p>
  ) : empty ? <p role="status" className="py-8 text-center text-xs text-[#8a9d91]">{emptyText}</p> : null;

const openBtn = 'px-2.5 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-emerald-200 text-[11px] font-semibold hover:bg-emerald-500/25 cursor-pointer focus-ring whitespace-nowrap';

const MakerPriorityTable: React.FC<{ staffId: string; returnedToMe: number; refreshTick: number; onSelectCase?: (id: number) => void }> = ({ staffId, returnedToMe, refreshTick, onSelectCase }) => {
  const [tab, setTab] = useState<'returned' | 'divergence'>(returnedToMe > 0 ? 'returned' : 'divergence');
  const [retry, setRetry] = useState(0);
  const { loading, rows } = useKeyedCases(`${tab}:${refreshTick}:${retry}`, () =>
    tab === 'returned'
      // shortcut: scans the first 100 returned cases for this maker's own; add an analyst filter to /cases if returns ever exceed that.
      ? getDualCases({ status: 'REJECTED_BY_CHECKER', page: 1, pageSize: 100 }).then((r) => r.cases.filter((c) => sameStaff(c.decision_analyst, staffId)).slice(0, PRIORITY_ROWS))
      : getDualCases({ status: 'PENDING', divergenceOnly: true, page: 1, pageSize: PRIORITY_ROWS }).then((r) => r.cases));
  const tabBtn = (id: typeof tab, label: string) => (
    <button type="button" aria-pressed={tab === id} onClick={() => setTab(id)}
      className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold cursor-pointer focus-ring ${tab === id ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40' : 'text-[#8a9d91] border border-transparent hover:text-[#eef4ee]'}`}>
      {label}
    </button>
  );
  return (
    <Panel title="Hồ sơ cần ưu tiên xử lý ngay" icon={ListChecks} className="lg:col-span-2"
      action={<div role="group" aria-label="Chọn danh sách ưu tiên" className="flex gap-1">{tabBtn('returned', `Bị trả lại (${fmt(returnedToMe)})`)}{tabBtn('divergence', 'Lệch hạng chờ xử lý')}</div>}>
      <p className="text-[11px] text-[#8a9d91] mb-2">
        {tab === 'returned' ? 'Đề xuất của bạn bị kiểm soát viên trả lại: cần lập lại đề xuất.' : 'Hồ sơ chưa có đề xuất mà hai mô hình xếp hạng rủi ro khác nhau: nên thẩm định kỹ.'}
        {' '}Số tiền vay theo đơn vị tiền tệ gốc của bộ dữ liệu.
      </p>
      <TableState loading={loading} failed={!loading && rows === null} empty={!loading && rows?.length === 0} onRetry={() => setRetry((n) => n + 1)}
        emptyText={tab === 'returned' ? 'Không có hồ sơ nào của bạn bị trả lại.' : 'Không có hồ sơ lệch hạng nào đang chờ lập đề xuất.'} />
      {rows && rows.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-[#8a9d91] border-b border-[#dcffec12]">
              <tr>
                <th className="py-2 pr-3 font-semibold">Mã hồ sơ</th>
                <th className="py-2 pr-3 font-semibold text-right">Số tiền vay</th>
                <th className="py-2 pr-3 font-semibold text-right">PD</th>
                <th className="py-2 pr-3 font-semibold">Hạng rủi ro</th>
                <th className="py-2 font-semibold text-right"><span className="sr-only">Thao tác</span></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#dcffec0a]">
              {rows.map((c) => {
                const tier = TIER[c.challenger.risk_tier] ?? { label: 'Chưa rõ', cls: 'text-[#8a9d91] border-[#dcffec15]' };
                return (
                  <tr key={c.case_id}>
                    <td className="py-2 pr-3 font-mono font-bold text-[#eef4ee]">#{c.case_id}</td>
                    <td className="py-2 pr-3 font-mono text-right text-[#d7e2da] tabular-nums">{plainAmount(c.credit_amount)}</td>
                    <td className="py-2 pr-3 font-mono text-right text-[#eef4ee] tabular-nums">{(c.challenger.pd * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3">
                      <span className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold ${tier.cls}`}>{tier.label}</span>
                      {c.recommendation_divergence && <span className="ml-1.5 px-1.5 py-0.5 rounded border border-amber-500/40 bg-amber-950/50 text-amber-200 text-[10px] font-semibold">Lệch hạng</span>}
                    </td>
                    <td className="py-2 text-right">
                      <button type="button" onClick={() => onSelectCase?.(c.case_id)} className={openBtn} aria-label={`Thẩm định hồ sơ #${c.case_id}`}>Thẩm định</button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
};

const CheckerApprovalTable: React.FC<{ pendingApproval: number; refreshTick: number; onSelectCase?: (id: number) => void }> = ({ pendingApproval, refreshTick, onSelectCase }) => {
  const [retry, setRetry] = useState(0);
  const { loading, rows } = useKeyedCases(`approval:${refreshTick}:${retry}`, () =>
    getDualCases({ status: 'PENDING_APPROVAL', page: 1, pageSize: PRIORITY_ROWS }).then((r) => r.cases));
  return (
    <Panel title="Hàng đợi chờ ký duyệt 4 mắt" icon={ListChecks} className="lg:col-span-2"
      action={<span className="text-[11px] text-[#8a9d91]">{Math.min(PRIORITY_ROWS, pendingApproval)} / {fmt(pendingApproval)} hồ sơ</span>}>
      <TableState loading={loading} failed={!loading && rows === null} empty={!loading && rows?.length === 0} onRetry={() => setRetry((n) => n + 1)}
        emptyText="Không có đề xuất nào đang chờ ký duyệt." />
      {rows && rows.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-[#8a9d91] border-b border-[#dcffec12]">
              <tr>
                <th className="py-2 pr-3 font-semibold">Mã hồ sơ</th>
                <th className="py-2 pr-3 font-semibold">Người lập (Maker)</th>
                <th className="py-2 pr-3 font-semibold">Đề xuất</th>
                <th className="py-2 pr-3 font-semibold text-right">PD</th>
                <th className="py-2 font-semibold text-right"><span className="sr-only">Thao tác</span></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#dcffec0a]">
              {rows.map((c) => {
                const override = c.decision_action === 'OVERRIDE';
                return (
                  <tr key={c.case_id}>
                    <td className="py-2 pr-3 font-mono font-bold text-[#eef4ee]">#{c.case_id}</td>
                    <td className="py-2 pr-3 font-mono text-[#d7e2da]">{c.decision_analyst ?? '—'}</td>
                    <td className="py-2 pr-3">
                      {override ? (
                        <span className="px-1.5 py-0.5 rounded border border-rose-500/50 bg-rose-950/50 text-rose-200 text-[10px] font-bold" title="Thẩm định viên đi ngược khuyến nghị của mô hình: cần kiểm tra lý do kỹ hơn">
                          Duyệt ngoại lệ (OVERRIDE)
                        </span>
                      ) : (
                        <span className="text-[#d7e2da]">{c.decision_action ? ACTION_LABEL[c.decision_action] ?? c.decision_action : '—'}</span>
                      )}
                    </td>
                    <td className="py-2 pr-3 font-mono text-right text-[#eef4ee] tabular-nums">{(c.challenger.pd * 100).toFixed(1)}%</td>
                    <td className="py-2 text-right">
                      <button type="button" onClick={() => onSelectCase?.(c.case_id)} className={openBtn} aria-label={`Kiểm duyệt hồ sơ #${c.case_id}`}>Kiểm duyệt</button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
};

const WorkloadProgress: React.FC<{ workload: StaffWorkload | null }> = ({ workload }) => {
  if (!workload) return <p className="text-xs text-[#8a9d91]">Chưa tải được hạn mức trong ngày.</p>;
  const pct = Math.min(100, workload.utilization_pct);
  const tone = pct >= 100 ? { bar: 'bg-rose-500', text: 'text-rose-300' } : pct >= 75 ? { bar: 'bg-amber-500', text: 'text-amber-300' } : { bar: 'bg-emerald-500', text: 'text-emerald-300' };
  return (
    <div>
      <div className="flex items-baseline justify-between text-xs">
        <span className="text-[#d7e2da] font-semibold">Tải duyệt hôm nay</span>
        <span className={`font-mono font-bold ${tone.text}`}>{workload.today_count} / {workload.daily_limit} hồ sơ</span>
      </div>
      <div className="mt-1.5 h-2.5 w-full rounded-full bg-[#0c1210] border border-[#dcffec10] overflow-hidden"
        role="progressbar" aria-label="Tải duyệt hôm nay" aria-valuemin={0} aria-valuemax={workload.daily_limit} aria-valuenow={workload.today_count}>
        <div className={`h-full rounded-full ${tone.bar}`} style={{ width: `${pct}%` }} />
      </div>
      <p className="mt-1.5 text-[11px] text-[#8a9d91]">
        {workload.quota_exceeded ? 'Đã đạt trần trong ngày: không thể xử lý thêm hồ sơ.' : `Còn ${workload.remaining} hồ sơ.`} Đặt lại lúc 00:00 ({workload.timezone}).
      </p>
    </div>
  );
};

const quickBtn = 'w-full flex items-center justify-between px-3 py-2 rounded-xl bg-[#0c1210] border border-[#dcffec12] text-xs text-[#d7e2da] hover:border-emerald-500/40 hover:text-[#eef4ee] cursor-pointer focus-ring';

interface DeskProps {
  role: 'maker' | 'checker';
  staffId: string;
  workload: StaffWorkload | null;
  refreshTick: number;
  onOpenQueue: (status?: string) => void;
  onSelectCase?: (caseId: number) => void;
}

const OperationsDesk: React.FC<DeskProps> = ({ role, staffId, workload, refreshTick, onOpenQueue, onSelectCase }) => {
  const [summary, setSummary] = useState<QueueSummary | null>(null);
  const [failed, setFailed] = useState(false);
  const [reloadTick, setReloadTick] = useState(0);
  useEffect(() => {
    let alive = true;
    getQueueSummary()
      .then((s) => { if (alive) { setSummary(s); setFailed(false); } })
      .catch(() => { if (alive) setFailed(true); });
    return () => { alive = false; };
  }, [reloadTick, refreshTick]);

  if (failed) return (
    <div className="p-6 space-y-2">
      <p>Không tải được số liệu hàng đợi.</p>
      <button type="button" onClick={() => setReloadTick((t) => t + 1)} className="text-emerald-300 underline cursor-pointer focus-ring">Thử lại</button>
    </div>
  );
  if (!summary) return <div className="p-6">Đang tải bàn làm việc...</div>;

  const load = workload ? `${workload.today_count} / ${workload.daily_limit}` : '—';
  const loadHint = workload ? (workload.quota_exceeded ? 'Đã hết hạn mức hồ sơ hôm nay' : `Còn ${workload.remaining} hồ sơ trong ngày`) : 'Chưa tải được hạn mức';
  const cards: KpiCardProps[] = role === 'maker' ? [
    { label: 'Chờ lập đề xuất', value: fmt(summary.pending_total), hint: 'Hồ sơ chưa có đề xuất nào', icon: Inbox, onClick: () => onOpenQueue('PENDING') },
    { label: 'Bị trả lại của tôi', value: fmt(summary.returned_to_me), hint: summary.returned_to_me > 0 ? 'Kiểm soát viên đã trả lại, cần lập lại đề xuất' : 'Không có hồ sơ bị trả lại', icon: Undo2,
      tone: summary.returned_to_me > 0 ? 'alert' : 'default', onClick: () => onOpenQueue('REJECTED_BY_CHECKER') },
    { label: 'Đề xuất của tôi chờ duyệt', value: fmt(summary.pending_approval_by_me), hint: 'Đang chờ kiểm soát viên ký 4 mắt', icon: Hourglass },
    { label: 'Tải duyệt hôm nay', value: load, hint: loadHint, icon: Gauge, tone: workload?.quota_exceeded ? 'alert' : 'default' },
  ] : [
    { label: 'Hồ sơ chờ phê duyệt', value: fmt(summary.pending_approval), hint: 'Đề xuất của thẩm định viên chờ ký 4 mắt', icon: Hourglass, onClick: () => onOpenQueue('PENDING_APPROVAL') },
    { label: 'Tải duyệt hôm nay', value: load, hint: loadHint, icon: Gauge, tone: workload?.quota_exceeded ? 'alert' : 'default' },
    { label: 'Đã phê duyệt', value: fmt(summary.approved_total), hint: 'Duyệt hoặc duyệt ngoại lệ đã được ký', icon: CheckCircle2 },
    { label: 'Đã từ chối / trả lại', value: fmt(summary.rejected_total), hint: 'Từ chối đã ký và đề xuất bị trả lại', icon: XCircle },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-6 rounded-2xl bg-gradient-to-r from-[#101b15] via-[#0d1612] to-[#0a100d] border border-[#dcffec15]">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#eef4ee] tracking-tight">
            {role === 'maker' ? 'Bàn làm việc thẩm định' : 'Bàn làm việc kiểm soát 4 mắt'}
          </h1>
          <p className="text-sm text-[#8a9d91] mt-1 max-w-2xl leading-relaxed">
            {role === 'maker'
              ? 'Ưu tiên xử lý hồ sơ bị trả lại trước, sau đó lập đề xuất cho hồ sơ mới.'
              : 'Kiểm tra đề xuất của thẩm định viên trước khi ký duyệt. Không ký đề xuất do chính mình lập.'}
            {' '}Tổng {fmt(summary.total_cases)} hồ sơ trong tập kiểm tra.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onOpenQueue()}
          className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-700 hover:from-emerald-500 hover:to-teal-600 text-white font-bold text-xs flex items-center gap-2 shrink-0 cursor-pointer focus-ring"
        >
          <span>Mở hàng đợi của tôi</span>
          <ArrowRight className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {cards.map((c) => <KpiCard key={c.label} {...c} />)}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-start">
        {role === 'maker' ? (
          <MakerPriorityTable staffId={staffId} returnedToMe={summary.returned_to_me} refreshTick={refreshTick} onSelectCase={onSelectCase} />
        ) : (
          <CheckerApprovalTable pendingApproval={summary.pending_approval} refreshTick={refreshTick} onSelectCase={onSelectCase} />
        )}
        <div className="space-y-4">
          <Panel title={role === 'maker' ? 'Tiến độ & lối tắt' : 'Tiến độ trong ngày'} icon={Gauge}>
            <WorkloadProgress workload={workload} />
            {role === 'maker' && (
              <div className="mt-4 space-y-2">
                <button type="button" onClick={() => onOpenQueue('PENDING')} className={quickBtn}>Hồ sơ chờ lập đề xuất <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" /></button>
                <button type="button" onClick={() => onOpenQueue('REJECTED_BY_CHECKER')} className={quickBtn}>Hồ sơ bị trả lại <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" /></button>
                <button type="button" onClick={() => onOpenQueue('ALL')} className={quickBtn}>Toàn bộ hàng đợi <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" /></button>
              </div>
            )}
          </Panel>
          {role === 'maker' ? (
            <Panel title="Tra cứu nhanh" icon={BookOpen}>
              <p className="text-[11px] font-semibold text-[#d7e2da] mb-1.5">Ngưỡng DSR tham khảo (tỷ lệ trả nợ trên thu nhập)</p>
              <ul className="space-y-1 text-[11px]">
                <li className="flex justify-between"><span className="text-[#8ee9b7] font-semibold">≤ 40%</span><span className="text-[#d7e2da]">An toàn</span></li>
                <li className="flex justify-between"><span className="text-[#f2c770] font-semibold">40% – 60%</span><span className="text-[#d7e2da]">Cảnh báo</span></li>
                <li className="flex justify-between"><span className="text-rose-400 font-semibold">&gt; 60%</span><span className="text-[#d7e2da]">Rủi ro cao</span></li>
              </ul>
              <p className="text-[11px] font-semibold text-[#d7e2da] mt-3 mb-1">Quy trình 4 mắt</p>
              <ol className="list-decimal pl-4 space-y-0.5 text-[11px] text-[#8a9d91]">
                <li>Thẩm định viên (Maker) lập đề xuất kèm lý do.</li>
                <li>Kiểm soát viên (Checker) khác người lập ký duyệt hoặc trả lại.</li>
                <li>Đề xuất bị trả lại quay về hàng đợi của người lập.</li>
              </ol>
            </Panel>
          ) : (
            <Panel title="Nguyên tắc kiểm soát 4 mắt" icon={ShieldCheck}>
              <ul className="list-disc pl-4 space-y-1 text-[11px] text-[#8a9d91] leading-relaxed">
                <li>Tách biệt nhiệm vụ: người lập đề xuất không được tự ký duyệt (nguyên tắc kiểm soát nội bộ theo Thông tư 13/2018/TT-NHNN).</li>
                <li>Đề xuất <strong className="text-rose-200">Duyệt ngoại lệ (OVERRIDE)</strong> đi ngược khuyến nghị của mô hình: cần kiểm tra lý do kỹ hơn.</li>
                <li>Mọi quyết định được ghi vào nhật ký kiểm toán chỉ ghi thêm (append-only), không sửa hay xóa.</li>
              </ul>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
};

const PortfolioOverview: React.FC<Pick<OverviewViewProps, 'onOpenQueue' | 'onNavigate'>> = ({ onOpenQueue, onNavigate }) => {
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
      {/* Hero Header Section */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 p-6 rounded-2xl bg-gradient-to-r from-[#101b15] via-[#0d1612] to-[#0a100d] border border-[#dcffec15] shadow-2xl">
        <div>
          <div className="text-xs font-mono text-emerald-400 font-semibold tracking-wider uppercase mb-1 flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            Hệ thống hỗ trợ quyết định tín dụng
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-[#eef4ee] tracking-tight">
            Tổng quan thẩm định rủi ro
          </h1>
          <p className="text-sm text-[#8a9d91] mt-1 max-w-2xl leading-relaxed">
            Tập hồ sơ lịch sử dùng để kiểm tra mô hình gồm {benchmark.validation_sample_size.toLocaleString('vi-VN')} hồ sơ.{' '}
            {SERVING_MODEL_LABEL} đạt ROC-AUC {benchmark.challenger_roc_auc.toFixed(4)} (khả năng phân biệt hồ sơ rủi ro), cao hơn Champion A {fmtDelta(benchmark.auc_delta)} điểm AUC.
          </p>
          <p className="text-xs text-amber-200 mt-2">
            Kết quả kiểm tra chính theo cách chia dữ liệu A. Chưa xác minh đầy đủ thông tin tại thời điểm xét hồ sơ; chưa cho phép triển khai mô hình.
          </p>
          <details className="text-xs text-[#8a9d91] mt-2">
            <summary className="cursor-pointer focus-ring">Thông tin nguồn và phiên bản</summary>
            <p className="mt-1">Nguồn: {benchmark.challenger_provenance?.dataset_source ?? 'chưa rõ'} · bản dữ liệu: {benchmark.challenger_provenance?.release ?? 'chưa rõ'} · mô hình: {benchmark.challenger_provenance?.model_identity ?? 'chưa rõ'}.</p>
          </details>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={() => onOpenQueue()}
            className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-700 hover:from-emerald-500 hover:to-teal-600 text-white font-bold text-xs flex items-center gap-2 shadow-lg shadow-emerald-950/50 transition-all cursor-pointer"
          >
            <span>Xem hồ sơ lịch sử</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Top 4 Real KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* KPI 1 */}
        <div className="p-4 rounded-2xl bg-[#131b17] border border-[#dcffec12] shadow-lg">
          <div className="flex items-center justify-between text-[#8a9d91]">
            <span className="text-[11px] font-semibold uppercase tracking-wider">Hồ sơ kiểm định</span>
            <Users className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-extrabold font-mono text-[#eef4ee]">
              {benchmark.validation_sample_size.toLocaleString('vi-VN')}
            </span>
          </div>
          <p className="text-xs text-[#8a9d91] mt-1 font-mono">Hồ sơ lịch sử dành cho kiểm tra mô hình</p>
        </div>

        {/* KPI 2 */}
        <div className="p-4 rounded-2xl bg-[#131b17] border border-[#dcffec12] shadow-lg">
          <div className="flex items-center justify-between text-[#8a9d91]">
            <span className="text-[11px] font-semibold uppercase tracking-wider">DSR trung bình (tỷ lệ trả nợ trên thu nhập)</span>
            <Activity className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-extrabold font-mono text-emerald-400">
              {insights.avg_dsr != null ? `${insights.avg_dsr.toFixed(1)}%` : 'Dữ liệu chưa khả dụng'}
            </span>
          </div>
          <p className="text-xs text-[#8a9d91] mt-1 font-mono">Trung bình trên hồ sơ có dữ liệu DSR</p>
        </div>

        {/* KPI 3 */}
        <div className="p-4 rounded-2xl bg-[#131b17] border border-[#dcffec12] shadow-lg">
          <div className="flex items-center justify-between text-[#8a9d91]">
            <span className="text-[11px] font-semibold uppercase tracking-wider">ROC-AUC {SERVING_MODEL_LABEL}</span>
            <TrendingUp className="w-4 h-4 text-emerald-400" />
          </div>
          <LiveServingBadge className="mt-1.5" />
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-extrabold font-mono text-[#eef4ee]">
              {benchmark.challenger_roc_auc.toFixed(4)}
            </span>
            <span className="text-xs font-bold text-emerald-400 font-mono" title={aucDeltaNote(benchmark.champion_roc_auc, benchmark.challenger_roc_auc)}>
              {fmtDelta(benchmark.auc_delta)} điểm AUC
            </span>
          </div>
          <p className="text-xs text-[#8a9d91] mt-1 font-mono">Kết quả kiểm tra chính, chưa cho phép triển khai</p>
        </div>

        {/* KPI 4 */}
        <div className="p-4 rounded-2xl bg-[#131b17] border border-[#dcffec12] shadow-lg">
          <div className="flex items-center justify-between text-[#8a9d91]">
            <span className="text-[11px] font-semibold uppercase tracking-wider">Mức thay đổi phân phối điểm (PSI)</span>
            <Activity className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl sm:text-3xl font-extrabold font-mono text-[#eef4ee]">
              {benchmark.score_psi.toFixed(4)}
            </span>
            <span className={`text-xs font-bold font-mono ${benchmark.psi_status === 'STABLE' ? 'text-emerald-400' : 'text-amber-400'}`}>
              {benchmark.psi_status === 'STABLE' ? 'Ổn định' : benchmark.psi_status === 'MODERATE_SHIFT' ? 'Có dịch chuyển' : 'Dữ liệu chưa khả dụng'}
            </span>
          </div>
          <p className="text-xs text-[#8a9d91] mt-1">PSI đo độ ổn định của <strong className="text-[#d7e2da]">điểm dự báo tổng thể</strong> (&lt; 0,10 là ổn định); biến động của từng đặc trưng đầu vào (CSI) xem ở trang Theo dõi độ ổn định.</p>
        </div>
      </div>

      {/* "Noticed" AI Insights Carousel matching Verdelo */}
      {insights.noticed_insights.length > 0 && (
        <NoticedCarousel
          insights={insights.noticed_insights}
          onNavigate={(target) => {
            if (onNavigate) {
              onNavigate(target);
            } else if (target === 'queue') {
              onOpenQueue();
            }
          }}
        />
      )}

      {/* Live Head-to-Head Comparison Preview Card */}
      <div className="rounded-2xl bg-[#131b17] border border-[#dcffec12] p-5 shadow-xl">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-[#dcffec10] gap-2">
          <div>
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-emerald-400" />
              <h3 className="font-bold text-sm text-[#eef4ee]">So sánh kết quả hai mô hình</h3>
            </div>
            <p className="text-xs text-[#8a9d91] mt-0.5">
              Đối chiếu nhóm rủi ro và xác suất vỡ nợ dự báo trên hồ sơ lịch sử {insights?.sample_case_score?.case_id ? `#${insights.sample_case_score.case_id}` : 'từ cơ sở dữ liệu'}
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono text-emerald-400">
            <Award className="w-4 h-4" />
            <span>{SERVING_MODEL_LABEL}: Gini (mức phân biệt rủi ro) {benchmark.challenger_gini.toFixed(4)} ({fmtDelta(benchmark.gini_delta)})</span>
          </div>
        </div>

        <div className="mt-4">
          {insights.sample_case_score ? <DualModelCards score={insights.sample_case_score} /> : <p>Dữ liệu chưa khả dụng</p>}
        </div>
      </div>

      {/* Bank Audit Benchmark Table */}
      <div className="rounded-2xl bg-[#131b17] border border-[#dcffec12] p-5 shadow-xl">
        <div className="flex items-center justify-between pb-3 border-b border-[#dcffec10] mb-3">
          <div>
            <h3 className="font-semibold text-sm text-[#eef4ee]">Chỉ số kiểm định mô hình</h3>
            <p className="text-xs text-[#8a9d91] mt-0.5">{benchmark.validation_sample_size.toLocaleString('vi-VN')} hồ sơ lịch sử dùng để kiểm tra mô hình</p>
          </div>
          <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
            ĐỐI CHIẾU LỊCH SỬ · CHƯA CHO PHÉP TRIỂN KHAI
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono">
            <thead>
              <tr className="border-b border-[#dcffec10] text-[#8a9d91] text-left">
                <th className="pb-2">Thước Đo</th>
                <th className="pb-2">Champion A</th>
                <th className="pb-2 text-emerald-300">{SERVING_MODEL_LABEL}</th>
                <th className="pb-2 text-right">Chênh Lệch (Δ)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#dcffec08]">
              {([
                ['ROC-AUC', benchmark.champion_roc_auc, benchmark.challenger_roc_auc],
                ['Gini (mức phân biệt rủi ro)', benchmark.champion_gini, benchmark.challenger_gini],
                ['Brier (sai lệch xác suất dự báo)', benchmark.champion_brier, benchmark.challenger_brier],
                ['KS (độ tách biệt nhóm kết quả)', benchmark.champion_ks, benchmark.challenger_ks],
              ] as const).map(([label, champion, challenger]) => (
                <tr key={label}>
                  <td className="py-2.5">{label}</td>
                  <td className="py-2.5">{champion == null ? 'Dữ liệu chưa khả dụng' : champion.toFixed(4)}</td>
                  <td className="py-2.5">{challenger == null ? 'Dữ liệu chưa khả dụng' : challenger.toFixed(4)}</td>
                  <td className="py-2.5 text-right">{champion == null || challenger == null ? '?' : fmtDelta(challenger - champion)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
