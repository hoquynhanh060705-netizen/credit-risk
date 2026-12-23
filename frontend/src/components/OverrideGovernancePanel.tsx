import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useEffect, useState } from 'react';
import { ShieldAlert, Scale, Inbox } from 'lucide-react';
import type { OverrideDirection, OverrideGovernanceResponse } from '../types';
import { getOverrideSummary } from '../api';
import { ACTION_LABEL, REASON_LABEL, REC_LABEL, enumLabel } from '../utils/codeLabels';

const DIRECTION: Partial<Record<OverrideDirection, [string, string]>> = {
  LOW_SIDE_OVERRIDE: ['Nới lỏng', 'bg-rose-950/40 border-rose-500/40 text-rose-300'],
  HIGH_SIDE_OVERRIDE: ['Siết chặt', 'bg-sky-950/40 border-sky-500/40 text-sky-200'],
  EXPLICIT_OVERRIDE_NEUTRAL: ['Cùng vùng', 'border-[#dcffec30] text-[#d7e2da]'],
};
const STATUS: Record<string, [string, string]> = {
  PENDING_APPROVAL: ['Chờ Checker duyệt', 'text-amber-300'],
  REJECTED_BY_CHECKER: ['Checker trả lại', 'text-rose-300'],
};
const pct = (v: number) => `${v.toLocaleString('vi-VN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`;
const n = (v: number) => v.toLocaleString('vi-VN');

/** Override governance (risk_manager): low/high-side overrides from the local audit log, read-only. */
export const OverrideGovernancePanel: React.FC<{ onSelectCase?: (caseId: number) => void }> = ({ onSelectCase }) => {
  const [data, setData] = useState<OverrideGovernanceResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    getOverrideSummary()
      .then((d) => { if (alive) setData(d); })
      .catch((e: Error) => { if (alive) setError(e.message || 'Không tải được số liệu quản trị ngoại lệ'); });
    return () => { alive = false; };
  }, []);

  if (error) return <div className="verdelo-card p-6 text-xs text-rose-300">{error}</div>;
  if (!data) return <div className="verdelo-card p-10 text-center text-xs text-[#8a9d91]">Đang tải nhật ký ngoại lệ...</div>;

  const banner = (
    <div role="note" className="p-3 rounded-xl border border-amber-500/40 bg-amber-950/30 text-xs text-amber-100 flex items-start gap-2">
      <ShieldAlert className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" aria-hidden="true" />
      <span><strong>Nhật ký tương tác demo cục bộ.</strong> {data.demo_audit_disclaimer_vi}</span>
    </div>
  );

  if (data.historical_override_decisions === 0) {
    return (
      <div className="space-y-4">
        {banner}
        <div className="verdelo-card p-8 text-center space-y-2">
          <Inbox className="w-8 h-8 text-[#8a9d91] mx-auto" aria-hidden="true" />
          <p className="text-sm font-semibold text-[#eef4ee]">Chưa ghi nhận ngoại lệ nào</p>
          <p className="text-xs text-[#8a9d91] max-w-xl mx-auto">
            Nhật ký hiện có {n(data.all_historical_decisions)} quyết định
            {data.unscored_decisions > 0 && ` (${n(data.unscored_decisions)} quyết định trên hồ sơ không có điểm mô hình)`}; không quyết định nào
            đi ngược khuyến nghị của {SERVING_MODEL_LABEL} hoặc ghi nhận ngoại lệ PD. {data.thresholds_note_vi}
          </p>
        </div>
      </div>
    );
  }

  const kpis: [string, string, string][] = [
    ['Tỷ lệ ngoại lệ (theo hồ sơ mới nhất)', pct(data.latest_override_rate_pct),
      `${n(data.latest_override_cases)}/${n(data.latest_scored_cases)} hồ sơ có điểm${data.latest_unscored_cases ? ` · ${n(data.latest_unscored_cases)} hồ sơ không điểm báo riêng` : ''}`],
    ['Nới lỏng (low-side)', n(data.latest_low_side), 'Duyệt hồ sơ mô hình khuyến nghị từ chối'],
    ['Siết chặt (high-side)', n(data.latest_high_side), 'Từ chối hồ sơ mô hình khuyến nghị duyệt'],
    ['Chờ Checker duyệt', n(data.latest_override_pending_approval),
      `${n(data.latest_override_confirmed)} đã xác nhận · ${n(data.latest_override_rejected_by_checker)} đang bị trả lại`],
    ['Ngoại lệ bị Checker trả lại (lịch sử)', n(data.checker_rejected_overrides),
      `Trên ${n(data.historical_override_decisions)} đề xuất ngoại lệ / ${n(data.all_historical_decisions)} quyết định`],
  ];
  const maxReason = Math.max(...data.reason_breakdown.map((r) => r.count), 1);

  return (
    <div className="space-y-4">
      {banner}

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        {kpis.map(([label, value, hint]) => (
          <div key={label} className="verdelo-card p-4">
            <p className="text-[11px] font-semibold text-[#8a9d91]">{label}</p>
            <p className="text-2xl font-bold font-mono text-[#eef4ee] mt-1">{value}</p>
            <p className="text-[11px] text-[#8a9d91] mt-1">{hint}</p>
          </div>
        ))}
      </div>
      <p className="text-[11px] text-[#8a9d91]">
        Tỷ lệ và hướng ngoại lệ tính trên quyết định mới nhất của mỗi hồ sơ; ngoại lệ cùng vùng: {n(data.latest_neutral)}. {data.thresholds_note_vi}
      </p>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="verdelo-card p-5">
          <h3 className="font-semibold text-sm text-[#eef4ee] flex items-center gap-2 mb-3">
            <Scale className="w-4 h-4 text-emerald-400" aria-hidden="true" /> Đề xuất ngoại lệ theo mã lý do (lịch sử)
          </h3>
          <ul className="space-y-3">
            {data.reason_breakdown.map((r) => (
              <li key={r.reason_code} className="text-xs">
                <div className="flex justify-between gap-3 text-[#d7e2da]">
                  <span>{enumLabel(REASON_LABEL, r.reason_code)}</span>
                  <span className="font-mono shrink-0">{n(r.count)} · {pct(r.share_pct)}</span>
                </div>
                <div className="h-2 mt-1 rounded-full bg-[#101713]" role="img" aria-label={`${enumLabel(REASON_LABEL, r.reason_code)}: ${n(r.count)} đề xuất`}>
                  <div className="h-2 rounded-full bg-emerald-500" style={{ width: `${(r.count / maxReason) * 100}%` }} />
                </div>
              </li>
            ))}
          </ul>
        </div>

        <div className="verdelo-card p-5">
          <h3 className="font-semibold text-sm text-[#eef4ee] mb-3">Theo thẩm định viên (Maker) — toàn bộ lịch sử</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="text-[#8a9d91]">
                <tr>
                  <th className="py-1.5 text-left font-semibold">Maker</th>
                  <th className="py-1.5 text-right font-semibold">Đề xuất</th>
                  <th className="py-1.5 text-right font-semibold">Ngoại lệ</th>
                  <th className="py-1.5 text-right font-semibold">Tỷ lệ</th>
                  <th className="py-1.5 text-right font-semibold">Bị trả lại</th>
                </tr>
              </thead>
              <tbody className="font-mono text-[#d7e2da]">
                {data.makers.map((m) => (
                  <tr key={m.analyst_id} className="border-t border-[#dcffec10]">
                    <td className="py-1.5 font-sans">{m.analyst_id}</td>
                    <td className="py-1.5 text-right">{n(m.total_decisions)}</td>
                    <td className="py-1.5 text-right">{n(m.override_decisions)}</td>
                    <td className="py-1.5 text-right text-[#eef4ee] font-semibold">{pct(m.override_rate_pct)}</td>
                    <td className="py-1.5 text-right">{n(m.returned_by_checker)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[11px] text-[#8a9d91] mt-2">Tỷ lệ ngoại lệ = đề xuất ngoại lệ / đề xuất trên hồ sơ có điểm mô hình. Bị trả lại = mọi đề xuất bị Checker từ chối.</p>
        </div>
      </div>

      <div className="verdelo-card p-5">
        <h3 className="font-semibold text-sm text-[#eef4ee] mb-3">Danh sách ngoại lệ gần nhất ({n(data.recent_overrides.length)})</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="text-[#8a9d91]">
              <tr>
                <th className="py-1.5 pr-3 text-left font-semibold">Mã hồ sơ</th>
                <th className="py-1.5 pr-3 text-left font-semibold">Hướng</th>
                <th className="py-1.5 pr-3 text-left font-semibold">Quyết định · lý do</th>
                <th className="py-1.5 pr-3 text-right font-semibold">PD mô hình</th>
                <th className="py-1.5 pr-3 text-right font-semibold">PD can thiệp</th>
                <th className="py-1.5 pr-3 text-left font-semibold">Maker</th>
                <th className="py-1.5 pr-3 text-left font-semibold">Kiểm soát 4 mắt</th>
                <th className="py-1.5 text-left font-semibold">Thời điểm</th>
              </tr>
            </thead>
            <tbody className="text-[#d7e2da]">
              {data.recent_overrides.map((r) => {
                const [dirLabel, dirClass] = DIRECTION[r.direction] ?? [r.direction, ''];
                const [stLabel, stClass] = STATUS[r.decision_status] ?? ['Checker đã xác nhận', 'text-emerald-300'];
                return (
                  <tr key={r.decision_id} className="border-t border-[#dcffec10] align-top">
                    <td className="py-1.5 pr-3 font-mono">
                      {onSelectCase ? (
                        <button type="button" onClick={() => onSelectCase(r.case_id)}
                          className="text-emerald-300 underline underline-offset-2 hover:text-emerald-200 cursor-pointer focus-ring"
                          aria-label={`Mở hồ sơ ${r.case_id}`}>
                          {r.case_id}
                        </button>
                      ) : r.case_id}
                    </td>
                    <td className="py-1.5 pr-3">
                      <span className={`inline-block px-2 py-0.5 rounded-full border text-[11px] font-semibold whitespace-nowrap ${dirClass}`}>{dirLabel}</span>
                    </td>
                    <td className="py-1.5 pr-3">
                      {enumLabel(ACTION_LABEL, r.action)}
                      <span className="block text-[11px] text-[#8a9d91]">{enumLabel(REASON_LABEL, r.reason_code)} · {enumLabel(REC_LABEL, r.model_recommendation)}</span>
                    </td>
                    <td className="py-1.5 pr-3 text-right font-mono">{pct(r.challenger_pd * 100)}</td>
                    <td className="py-1.5 pr-3 text-right font-mono">{r.override_score == null ? '—' : pct(r.override_score * 100)}</td>
                    <td className="py-1.5 pr-3">{r.analyst_id}</td>
                    <td className={`py-1.5 pr-3 font-semibold whitespace-nowrap ${stClass}`}>
                      {stLabel}{r.checker_id && <span className="block font-normal text-[11px] text-[#8a9d91]">{r.checker_id}</span>}
                    </td>
                    <td className="py-1.5 font-mono whitespace-nowrap">{new Date(r.created_at).toLocaleString('vi-VN')}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
