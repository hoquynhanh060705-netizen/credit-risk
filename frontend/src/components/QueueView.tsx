import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState, useEffect } from 'react';
import {
  Filter,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Eye,
  SearchX,
  ArrowDownUp,
  X,
} from 'lucide-react';
import type { AppRole, DualCaseSummary, QueueNavFilters, QueueSortBy } from '../types';
import { getDualCases } from '../api';
import { defaultQueueStatuses } from '../utils/staffRole';

interface QueueViewProps {
  onSelectCase: (caseId: number, currentCaseIds?: number[]) => void;
  externalSearch?: string;
  role?: AppRole;
  staffId?: string;
  /** Opened from a desk KPI: start on that status instead of the role worklist. */
  initialStatus?: string;
  /** Opened from a drill-down (InsightsView charts) or a desk KPI; wins over initialStatus. */
  initialFilters?: QueueNavFilters;
}

// Role default order: Maker = own returned > others returned > pending by PD; Checker = awaiting 4-eyes first; Line 2 = highest PD.
const roleDefaultSort = (role: AppRole): QueueSortBy =>
  role === 'maker' ? 'maker_priority' : role === 'checker' ? 'checker_priority' : 'pd_desc';
const SORT_LABELS: [QueueSortBy, string][] = [
  ['pd_desc', 'PD cao nhất'],
  ['amount_desc', 'Số tiền vay lớn nhất'],
  ['pd_asc', 'PD thấp nhất'],
  ['case_id_asc', 'Mã hồ sơ tăng dần'],
];

// Pseudo status: the active role's worklist (Maker: PENDING + REJECTED_BY_CHECKER; Checker: PENDING_APPROVAL), sent as repeated `status`.
const ROLE_WORKLIST = 'ROLE_WORKLIST';
const worklistLabel = (role: AppRole) =>
  role === 'maker' ? 'Cần lập đề xuất (chưa quyết định / bị trả lại)' : role === 'checker' ? 'Chờ ký duyệt 4 mắt' : 'Toàn bộ hồ sơ (kiểm toán chỉ đọc)';
// Unit stated once in the table caption (SPEC-UI-CLEANUP-POLISH-V1 M5); utils/currency.ts keeps the long label for other views.
const plainAmount = (v: number | null | undefined) => (v == null || !Number.isFinite(v) ? 'N/A' : v.toLocaleString('vi-VN'));
const sameStaff = (a: string, b: string) => a.normalize('NFKC').toLowerCase().trim() === b.normalize('NFKC').toLowerCase().trim();

const statusLabels: Record<string, string> = {
  PENDING: 'Chưa ghi nhận quyết định',
  APPROVE: 'Đã ghi nhận: duyệt',
  REJECT: 'Đã ghi nhận: từ chối',
  OVERRIDE: 'Đã ghi nhận: ngoại lệ',
  ESCALATE: 'Đã ghi nhận: chuyển cấp',
  PENDING_APPROVAL: 'Chờ duyệt',
  REJECTED_BY_CHECKER: 'Bị từ chối',
};

const statusLabel = (value: string | null | undefined) => value ? statusLabels[value] ?? 'Trạng thái chưa rõ' : 'Trạng thái chưa rõ';

const tierLabel = (value: string | null | undefined) => {
  switch (value) {
    case 'LOW': return 'Thấp';
    case 'MEDIUM': return 'Vừa';
    case 'HIGH': return 'Cao';
    case 'CRITICAL': return 'Rất cao';
    default: return 'Nhóm chưa rõ';
  }
};

export const QueueView: React.FC<QueueViewProps> = ({ onSelectCase, externalSearch, role = 'maker', staffId = '', initialStatus, initialFilters }) => {
  const [cases, setCases] = useState<DualCaseSummary[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [page, setPage] = useState<number>(1);
  const pageSize = 20;
  const [totalPages, setTotalPages] = useState<number>(1);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
  // Champion A comparison is a model-risk view; makers / checkers see only the serving model.
  const showModelComparison = role === 'risk_manager';
  const defaultSort = roleDefaultSort(role);
  const [riskTier, setRiskTier] = useState<string>(initialFilters?.riskTier ?? 'ALL');
  const [status, setStatus] = useState<string>(initialFilters?.status ?? initialStatus ?? ROLE_WORKLIST);
  const [search, setSearch] = useState<string>(externalSearch || '');
  const [divergenceOnly, setDivergenceOnly] = useState<boolean>(showModelComparison && Boolean(initialFilters?.divergenceOnly));
  const [championTier, setChampionTier] = useState<string>((showModelComparison && initialFilters?.championTier) || 'ALL');
  const [sortBy, setSortBy] = useState<QueueSortBy>(defaultSort);
  const [sourceLabel, setSourceLabel] = useState<string | undefined>(initialFilters?.label);
  const filtersActive = status !== ROLE_WORKLIST || riskTier !== 'ALL' || championTier !== 'ALL' || divergenceOnly;

  const resetFilters = () => {
    setRiskTier('ALL');
    setStatus(ROLE_WORKLIST);
    setChampionTier('ALL');
    setDivergenceOnly(false);
    setSortBy(defaultSort);
    setSourceLabel(undefined);
    setSearch('');
    setPage(1);
  };

  useEffect(() => {
    if (externalSearch !== undefined) {
      setSearch(externalSearch);
    }
  }, [externalSearch]);

  const fetchCases = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await getDualCases({
        page,
        pageSize,
        riskTier,
        status: status === ROLE_WORKLIST ? defaultQueueStatuses(role) : status,
        search: search.trim() || undefined,
        divergenceOnly,
        sortBy,
        championTier: showModelComparison ? championTier : undefined,
      });
      setCases(res.cases);
      setTotal(res.total);
      setTotalPages(res.total_pages);
    } catch (err: any) {
      setError(err.message || 'Lỗi khi tải danh sách hồ sơ');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchCases();
  }, [page, pageSize, riskTier, status, search, divergenceOnly, role, sortBy, championTier]);

  const getTierBadge = (tier: string) => {
    switch (tier) {
      case 'LOW':
        return 'text-[#8ee9b7] bg-emerald-950/60 border-emerald-500/30';
      case 'MEDIUM':
        return 'text-[#f2c770] bg-amber-950/60 border-amber-500/30';
      case 'HIGH':
        return 'text-[#f6a38e] bg-orange-950/60 border-orange-500/30';
      case 'CRITICAL':
        return 'text-rose-400 bg-rose-950/60 border-rose-500/30';
      default:
        return 'text-slate-400 bg-slate-800 border-slate-700';
    }
  };

  const getDsrBadge = (dsr: number | null) => {
    if (dsr == null) return <span className="text-[#8a9d91]">Chưa có dữ liệu</span>;
    if (dsr <= 40) return <span className="text-[#8ee9b7] font-bold">{dsr.toFixed(1)}%</span>;
    if (dsr <= 60) return <span className="text-[#f2c770] font-bold">{dsr.toFixed(1)}%</span>;
    return <span className="text-rose-400 font-bold">{dsr.toFixed(1)}%</span>;
  };

  return (
    <div className="space-y-4">
      {/* Filters & Control Bar */}
      <div className="verdelo-card p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Risk Tier Filter */}
          <div className="flex items-center gap-1.5 text-xs text-[#8a9d91]">
            <Filter className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
            <label htmlFor="queue-tier" className="sr-only">Phân tầng rủi ro</label>
            <select
              id="queue-tier"
              title="Phân tầng rủi ro"
              value={riskTier}
              onChange={(e) => {
                setRiskTier(e.target.value);
                setSourceLabel(undefined);
                setPage(1);
              }}
              className="w-[9.5rem] truncate bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-2.5 py-1.5 rounded-lg text-xs focus:outline-none focus:border-emerald-500/50"
            >
              <option value="ALL">Tất cả nhóm rủi ro</option>
              <option value="LOW">Rủi ro thấp (&lt; 3%)</option>
              <option value="MEDIUM">Rủi ro vừa (từ 3% đến dưới 8%)</option>
              <option value="HIGH">Rủi ro cao (từ 8% đến dưới 15%)</option>
              <option value="CRITICAL">Rủi ro rất cao (từ 15% trở lên)</option>
            </select>
          </div>

          {/* Decision Status Filter */}
          <div className="flex items-center gap-1.5 text-xs text-[#8a9d91]">
            <label htmlFor="queue-status" className="sr-only">Trạng thái</label>
            <select
              id="queue-status"
              title="Trạng thái"
              value={status}
              onChange={(e) => {
                setStatus(e.target.value);
                setSourceLabel(undefined);
                setPage(1);
              }}
              className="w-[14rem] truncate bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-2.5 py-1.5 rounded-lg text-xs focus:outline-none focus:border-emerald-500/50"
            >
              <option value={ROLE_WORKLIST}>{worklistLabel(role)}</option>
              <option value="ALL">Tất Cả Trạng Thái</option>
              {Object.keys(statusLabels).map((code) => <option key={code} value={code}>{statusLabel(code)}</option>)}
            </select>
          </div>

          {/* Sort order (server-side) */}
          <div className="flex items-center gap-1.5 text-xs text-[#8a9d91]">
            <ArrowDownUp className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
            <label htmlFor="queue-sort" className="sr-only">Sắp xếp</label>
            <select
              id="queue-sort"
              title={defaultSort === 'pd_desc' ? 'Sắp xếp (ưu tiên theo vai trò: PD cao nhất)' : 'Sắp xếp'}
              value={sortBy}
              onChange={(e) => {
                setSortBy(e.target.value as QueueSortBy);
                setPage(1);
              }}
              className="w-[11rem] truncate bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-2.5 py-1.5 rounded-lg text-xs focus:outline-none focus:border-emerald-500/50"
            >
              <option value={defaultSort}>Ưu tiên theo vai trò</option>
              {SORT_LABELS.filter(([value]) => value !== defaultSort).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </div>

          {/* Divergence Only Toggle */}
          {showModelComparison && <label title="Chỉ hiện ca hai mô hình lệch khuyến nghị" className="flex items-center gap-2 text-xs text-[#d7e2da] cursor-pointer pl-2 border-l border-[#dcffec12] whitespace-nowrap">
            <input
              type="checkbox"
              checked={divergenceOnly}
              onChange={(e) => {
                setDivergenceOnly(e.target.checked);
                setSourceLabel(undefined);
                setPage(1);
              }}
              className="accent-amber-400 rounded cursor-pointer"
            />
            <span className="flex items-center gap-1 text-amber-300 font-medium">
              <AlertTriangle className="w-3.5 h-3.5" /> Chỉ ca lệch
            </span>
          </label>}
        </div>

        {/* Counter */}
        <div className="text-xs font-mono text-[#8a9d91] whitespace-nowrap lg:text-right" data-testid="queue-total">
          <span className="sr-only">Tìm thấy </span><strong className="text-emerald-400">{total.toLocaleString('vi-VN')}</strong> hồ sơ
        </div>
      </div>

      {/* Active filter chips (drill-down / KPI / manual) with a one-click reset to the role default */}
      {filtersActive && (
        <div role="status" aria-label="Bộ lọc đang áp dụng" className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-[#8a9d91]">Đang lọc:</span>
          {sourceLabel && (
            <span className="px-2 py-0.5 rounded-lg border border-emerald-500/30 text-emerald-300 font-semibold">{sourceLabel}</span>
          )}
          {championTier !== 'ALL' && (
            <span className="px-2 py-0.5 rounded-lg border border-[#dcffec20] text-[#d7e2da]">Champion A: {tierLabel(championTier)}</span>
          )}
          {riskTier !== 'ALL' && (
            <span className="px-2 py-0.5 rounded-lg border border-[#dcffec20] text-[#d7e2da]">
              {showModelComparison ? SERVING_MODEL_LABEL : 'Nhóm rủi ro'}: {tierLabel(riskTier)}
            </span>
          )}
          {status !== ROLE_WORKLIST && (
            <span className="px-2 py-0.5 rounded-lg border border-[#dcffec20] text-[#d7e2da]">
              Trạng thái: {status === 'ALL' ? 'Tất cả' : statusLabel(status)}
            </span>
          )}
          {divergenceOnly && <span className="px-2 py-0.5 rounded-lg border border-amber-500/30 text-amber-300">Chỉ ca lệch khuyến nghị</span>}
          <button
            type="button"
            onClick={resetFilters}
            className="px-2.5 py-1 rounded-lg border border-[#dcffec20] text-[#d7e2da] hover:text-[#eef4ee] hover:border-emerald-500/40 flex items-center gap-1 cursor-pointer focus-ring"
          >
            <X className="w-3.5 h-3.5" /> Xóa bộ lọc
          </button>
        </div>
      )}

      {/* Main Table */}
      <div className="verdelo-card overflow-hidden">
        {loading ? (
          <div className="p-12 text-center text-xs text-[#8a9d91]">
            <div className="w-8 h-8 border-2 border-emerald-500/20 border-t-emerald-400 rounded-full animate-spin mx-auto mb-3"></div>
            Đang tải danh sách hồ sơ lịch sử...
          </div>
        ) : error ? (
          <div className="p-8 text-center text-xs text-rose-300 bg-rose-950/20">{error}</div>
        ) : cases.length === 0 ? (
          <div className="p-12 text-center flex flex-col items-center justify-center">
            <div className="w-12 h-12 rounded-2xl bg-[#0c1210] border border-[#dcffec15] flex items-center justify-center text-emerald-400 mb-3 shadow-inner">
              <SearchX className="w-6 h-6" />
            </div>
            <h4 className="text-sm font-bold text-[#eef4ee] mb-1">
              Không tìm thấy hồ sơ phù hợp
            </h4>
            <p className="text-xs text-[#8a9d91] max-w-sm mb-4 leading-relaxed">
              Không có hồ sơ nào khớp với điều kiện lọc hiện tại. Thử đổi từ khóa tìm kiếm hoặc đặt lại các bộ lọc phân tầng rủi ro.
            </p>
            <button
              onClick={() => {
                setSearch('');
                setRiskTier('ALL');
                setStatus('ALL');
                setDivergenceOnly(false);
                setPage(1);
              }}
              className="px-4 py-2 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 border border-emerald-500/30 text-xs font-semibold flex items-center gap-1.5 transition-all cursor-pointer focus-ring"
            >
              <span>Xóa bộ lọc & Đặt lại</span>
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono text-left">
              <caption className="text-left px-4 py-2 text-[#8a9d91]">
                PD là xác suất vỡ nợ do mô hình dự báo; các tỷ lệ trong ngoặc là PD. Số tiền vay: đơn vị tiền tệ gốc của bộ dữ liệu (chưa công bố mã tiền tệ).
              </caption>
              <thead>
                <tr className="border-b border-[#dcffec12] bg-[#0c1210]/60 text-[#8a9d91]">
                  <th className="py-3 px-4 font-semibold">Mã Hồ Sơ</th>
                  <th className="py-3 px-3 font-semibold">Ngày Quyết Định</th>
                  <th className="py-3 px-3 font-semibold text-right whitespace-nowrap">Số tiền vay</th>
                  <th className="py-3 px-3 font-semibold text-right">DSR (tỷ lệ trả nợ trên thu nhập)</th>
                  {showModelComparison && <th className="py-3 px-3 font-semibold text-right text-slate-400">Champion A · điểm (PD %)</th>}
                  <th className="py-3 px-3 font-semibold text-right text-emerald-400">{showModelComparison ? `${SERVING_MODEL_LABEL} · điểm (PD %)` : 'Điểm rủi ro (PD %)'}</th>
                  {showModelComparison && <th className="py-3 px-3 font-semibold text-center">Độ Lệch</th>}
                  <th className="py-3 px-3 font-semibold">Trạng Thái</th>
                  <th className="py-3 px-4 font-semibold text-right whitespace-nowrap">Thao Tác</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#dcffec08]">
                {cases.map((c) => (
                  <tr
                    key={c.case_id}
                    className="hover:bg-[#121c17]/60 transition-colors cursor-pointer group"
                    onClick={() => onSelectCase(c.case_id, cases.map((item) => item.case_id))}
                  >
                    <td className="py-3 px-4 font-bold text-[#eef4ee] group-hover:text-emerald-400 transition-colors">
                      #{c.case_id}
                    </td>
                    <td className="py-3 px-3 text-[#8a9d91] whitespace-nowrap">{c.date_decision}</td>
                    <td className="py-3 px-3 text-[#d7e2da] text-right tabular-nums">
                      {plainAmount(c.credit_amount)}
                    </td>
                    <td className="py-3 px-3 text-right tabular-nums">{getDsrBadge(c.dsr)}</td>
                    {showModelComparison && <td className="py-3 px-3 text-right tabular-nums">
                      <div className="leading-tight inline-block text-right">
                        <span className="font-bold text-[#d7e2da]">{c.champion.score}</span>
                        <span className="text-[10px] text-[#8a9d91] ml-1">({(c.champion.pd * 100).toFixed(1)}%)</span>
                      </div>
                    </td>}
                    <td className="py-3 px-3 text-right tabular-nums">
                      <div className="leading-tight inline-flex items-center justify-end gap-1.5">
                        <span className="font-bold text-emerald-300">{c.challenger.score}</span>
                        <span className="text-[10px] text-emerald-400/80">({(c.challenger.pd * 100).toFixed(1)}%)</span>
                        <span className={`text-[9px] px-1 rounded border whitespace-nowrap ${getTierBadge(c.challenger.risk_tier)}`}>
                          {tierLabel(c.challenger.risk_tier)}
                        </span>
                      </div>
                    </td>
                    {showModelComparison && <td className="py-3 px-3 text-center">
                      {c.recommendation_divergence ? (
                        <span
                          className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-950 text-amber-300 border border-amber-500/30"
                          title="Hai mô hình đề xuất phân loại khác nhau!"
                        >
                          <AlertTriangle className="w-3 h-3 text-amber-400" /> Lệch
                        </span>
                      ) : (
                        <span className="text-[#7d9386]">•</span>
                      )}
                    </td>}
                    <td className="py-3 px-3">
                      <span
                        className={`inline-block whitespace-nowrap px-2 py-0.5 rounded text-[10px] font-bold ${
                          c.decision_status === 'APPROVE'
                            ? 'bg-emerald-500/20 text-[#8ee9b7]'
                            : c.decision_status === 'REJECT' || c.decision_status === 'REJECTED_BY_CHECKER'
                            ? 'bg-rose-500/20 text-[#f6a38e]'
                            : c.decision_status === 'PENDING_APPROVAL'
                            ? 'bg-amber-500/20 text-[#f2c770]'
                            : 'bg-[#1b2621] text-[#8a9d91]'
                        }`}
                      >
                        {statusLabel(c.decision_status)}
                      </span>
                      {role === 'checker' && c.decision_status === 'PENDING_APPROVAL' && c.decision_analyst && staffId && sameStaff(c.decision_analyst, staffId) && (
                        <span className="ml-1.5 px-1.5 py-0.5 rounded text-[10px] font-bold bg-rose-950/60 text-rose-300 border border-rose-500/30 whitespace-nowrap"
                          title="Bạn là người lập đề xuất này; nguyên tắc 4 mắt không cho tự duyệt">
                          Không thể tự duyệt (4 mắt)
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectCase(c.case_id, cases.map((item) => item.case_id));
                        }}
                        className="p-1.5 rounded-lg bg-[#0c1210] border border-[#dcffec15] text-[#8a9d91] hover:text-emerald-400 hover:border-emerald-500/40 transition-colors focus-ring"
                        title="Xem chi tiết & Thẩm định"
                        aria-label={`Xem chi tiết hồ sơ #${c.case_id}`}
                      >
                        <Eye className="w-4 h-4" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Pagination Bar */}
        <div className="p-3.5 border-t border-[#dcffec12] bg-[#0c1210]/40 flex items-center justify-between text-xs text-[#8a9d91]">
          <div>
            Trang <strong className="text-[#eef4ee]">{page}</strong> / {totalPages.toLocaleString('vi-VN')}
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setPage((p) => Math.max(p - 1, 1))}
              disabled={page <= 1}
              className="p-1.5 rounded-lg bg-[#131b17] border border-[#dcffec12] text-[#d7e2da] hover:text-[#eef4ee] disabled:opacity-40 cursor-pointer focus-ring"
              aria-label="Trang trước"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              onClick={() => setPage((p) => Math.min(p + 1, totalPages))}
              disabled={page >= totalPages}
              className="p-1.5 rounded-lg bg-[#131b17] border border-[#dcffec12] text-[#d7e2da] hover:text-[#eef4ee] disabled:opacity-40 cursor-pointer focus-ring"
              aria-label="Trang sau"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
