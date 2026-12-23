import React from 'react';
import { History, Shield, CheckCircle, XCircle, AlertCircle, ArrowUpRight } from 'lucide-react';
import type { AnalystDecisionRecord } from '../types';

interface AuditTimelineProps {
  history: AnalystDecisionRecord[];
}

export const AuditTimeline: React.FC<AuditTimelineProps> = ({ history }) => {
  const getActionBadge = (action: string) => {
    switch (action) {
      case 'APPROVE':
        return {
          icon: CheckCircle,
          label: 'PHÊ DUYỆT (APPROVE)',
          style: 'bg-emerald-500/20 text-[#8ee9b7] border-emerald-500/30',
        };
      case 'REJECT':
        return {
          icon: XCircle,
          label: 'TỪ CHỐI (REJECT)',
          style: 'bg-rose-500/20 text-[#f6a38e] border-rose-500/30',
        };
      case 'OVERRIDE':
        return {
          icon: ArrowUpRight,
          label: 'NGOẠI LỆ (OVERRIDE)',
          style: 'bg-amber-500/20 text-[#f2c770] border-amber-500/30',
        };
      case 'ESCALATE':
        return {
          icon: AlertCircle,
          label: 'CHUYỂN CẤP (ESCALATE)',
          style: 'bg-purple-500/20 text-purple-300 border-purple-500/30',
        };
      default:
        return {
          icon: Shield,
          label: action,
          style: 'bg-slate-800 text-slate-300 border-slate-700',
        };
    }
  };

  // An unsigned proposal must never look like a final decision (4-eyes control).
  const getApprovalBadge = (rec: AnalystDecisionRecord) => {
    if (!rec.approval) {
      return {
        label: `Đề xuất: ${rec.action}`,
        style: 'bg-amber-500/20 text-[#f2c770] border-amber-500/30',
        note: 'Chờ cấp trên phê duyệt',
      };
    }
    if (rec.approval.verdict === 'CONFIRM') {
      const labelMap: Record<string, string> = {
        APPROVE: 'ĐÃ PHÊ DUYỆT (APPROVE)',
        REJECT: 'ĐÃ XÁC NHẬN TỪ CHỐI (REJECT)',
        OVERRIDE: 'ĐÃ DUYỆT CAN THIỆP (OVERRIDE)',
        ESCALATE: 'ĐÃ DUYỆT CHUYỂN CẤP (ESCALATE)',
      };
      const isApprove = rec.action === 'APPROVE';
      return {
        label: labelMap[rec.action] || `ĐÃ XÁC NHẬN: ${rec.action}`,
        style: isApprove
          ? 'bg-emerald-500/20 text-[#8ee9b7] border-emerald-500/30'
          : 'bg-rose-500/20 text-[#f6a38e] border-rose-500/30',
        note: null,
      };
    }
    return { label: 'TỪ CHỐI BỞI CHECKER', style: 'bg-rose-500/20 text-[#f6a38e] border-rose-500/30', note: null };
  };

  return (
    <div className="verdelo-card p-5">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2">
          <History className="w-5 h-5 text-emerald-400" />
          <h3 className="font-semibold text-sm text-[#eef4ee]">Nhật Ký Kiểm Toán Thẩm Định (Immutable Audit Trail)</h3>
        </div>
        <span className="text-[11px] text-[#8a9d91]" title="Lưu trong SQLite, chế độ append-only">Chỉ ghi thêm, không sửa / xóa</span>
      </div>

      {history.length === 0 ? (
        <div className="p-6 text-center text-xs text-[#8a9d91] bg-[#0c1210]/40 rounded-xl border border-[#dcffec0a]">
          Chưa có quyết định phê duyệt nào được ghi nhận cho hồ sơ này (Trạng thái: PENDING).
        </div>
      ) : (
        <div className="relative pl-6 space-y-4 before:content-[''] before:absolute before:left-2.5 before:top-2 before:bottom-2 before:w-0.5 before:bg-[#dcffec15]">
          {history.map((rec, index) => {
            const badge = getActionBadge(rec.action);
            const approvalBadge = getApprovalBadge(rec);
            const Icon = badge.icon;
            const isLatest = index === 0;

            return (
              <div key={rec.decision_id} className="relative group">
                {/* Node icon */}
                <span
                  className={`absolute -left-6 top-1 w-5 h-5 rounded-full flex items-center justify-center border ${
                    isLatest ? 'bg-emerald-500/30 border-emerald-400 text-emerald-300' : 'bg-[#0c1210] border-slate-700 text-[#8a9d91]'
                  }`}
                >
                  <Icon className="w-3 h-3" />
                </span>

                <div
                  className={`p-3.5 rounded-xl border transition-all ${
                    isLatest
                      ? 'bg-[#121c17] border-emerald-500/30 shadow-md'
                      : 'bg-[#0c1210]/60 border-[#dcffec0a]'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs mb-1.5 flex-wrap gap-2">
                    <div className="flex items-center gap-2">
                      <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${approvalBadge.style}`}>
                        {approvalBadge.label}
                      </span>
                      {rec.approval && (
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${badge.style}`}>
                          {badge.label}
                        </span>
                      )}
                      {isLatest && (
                        <span className="px-1.5 py-0.2 rounded text-[9px] font-bold bg-emerald-500/20 text-emerald-300">
                          HIỆN HÀNH
                        </span>
                      )}
                    </div>
                    <span className="text-[11px] text-[#8a9d91] font-mono">
                      {new Date(rec.created_at).toLocaleString('vi-VN')}
                    </span>
                  </div>

                  <div className="text-xs text-[#eef4ee] mb-1">
                    <span className="text-[#8a9d91]">Thẩm định viên:</span>{' '}
                    <strong className="font-mono text-emerald-400">{rec.analyst_id}</strong>
                    <span className="mx-2 text-[#7d9386]">•</span>
                    <span className="text-[#8a9d91]">Mã lý do:</span>{' '}
                    <span className="font-mono text-amber-300">{rec.reason_code}</span>
                  </div>

                  {approvalBadge.note && (
                    <div className="text-xs text-[#f2c770] mb-1">{approvalBadge.note}</div>
                  )}

                  {rec.approval && (
                    <div className="text-xs text-[#eef4ee] mb-1">
                      <span className="text-[#8a9d91]">Cấp trên (Checker):</span>{' '}
                      <strong className="font-mono text-emerald-400">{rec.approval.checker_id}</strong>
                      <span className="mx-2 text-[#7d9386]">•</span>
                      <span className="font-mono text-[#8a9d91]">
                        {new Date(rec.approval.created_at).toLocaleString('vi-VN')}
                      </span>
                      {rec.approval.notes && <span className="block mt-1 text-[#d7e2da]">"{rec.approval.notes}"</span>}
                    </div>
                  )}

                  {rec.notes && (
                    <p className="text-xs text-[#d7e2da] mt-1.5 p-2 rounded-lg bg-[#0c1210]/80 border border-[#dcffec08] leading-relaxed">
                      "{rec.notes}"
                    </p>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
