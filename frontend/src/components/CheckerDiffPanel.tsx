import React from 'react';
import { ShieldAlert, ShieldCheck, FileClock } from 'lucide-react';
import type { AnalystDecisionRecord, DecisionPackageContent, PackageStatus } from '../types';
import { formatOriginalAmount } from '../utils/currency';
import { ACTION_LABEL, REASON_LABEL, TIER_LABEL, enumLabel } from '../utils/codeLabels';
import { VERIFICATION_ITEM_LABEL, VERIFICATION_SOURCE_LABEL, VERIFICATION_STATUS_LABEL, EVIDENCE_DISCLAIMER_VI } from './EvidencePanel';
import { CONDITION_LABEL, DSR_TOTAL_UNKNOWN_VI } from './ProposedTermsPanel';

// DI-02 CP4: every historical value comes from the stored package of that proposal, never from today's live data.
export const SHA_BINDING_NOTE_VI =
  'Mã SHA gắn phán quyết với đúng phiên bản hồ sơ quyết định này; nó không chứng minh nội dung đã được đọc hay chất lượng kiểm soát.';

export const PackageStatusBadge: React.FC<{ status: PackageStatus | undefined; sha?: string | null }> = ({ status, sha }) => {
  if (status === 'OK') {
    return (
      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
        <ShieldCheck className="w-3 h-3" /> Hồ sơ quyết định toàn vẹn · SHA {sha?.slice(0, 8)}
      </span>
    );
  }
  if (status === 'INTEGRITY_MISMATCH') {
    return (
      <span role="alert" className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-rose-500/20 text-rose-200 border border-rose-500/50">
        <ShieldAlert className="w-3 h-3" /> Hồ sơ quyết định không khớp mã SHA: không được ký duyệt
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-[#131b17] text-[#8a9d91] border border-[#dcffec20]">
      <FileClock className="w-3 h-3" /> Đề xuất trước DI-02: không có hồ sơ quyết định lưu kèm
    </span>
  );
};

const pct = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${v}%`);

type Col = { label: string; c: DecisionPackageContent | null; original?: boolean };

/** Original request (as stored in the package) vs current proposal vs previous version. */
const TermsTable: React.FC<{ cols: Col[] }> = ({ cols }) => {
  const rows: [string, (c: DecisionPackageContent, original: boolean) => React.ReactNode][] = [
    ['Số tiền', (c, o) => formatOriginalAmount(o ? c.credit_terms.original.amount : c.credit_terms.proposed.amount)],
    ['Kỳ hạn', (c, o) => (o ? '—' : `${c.credit_terms.proposed.term_months} tháng`)],
    ['Lãi suất năm giả định', (c, o) => (o ? '—' : `${(c.credit_terms.proposed.annual_rate_assumed * 100).toFixed(1)}%`)],
    ['Trả góp/tháng', (c, o) => formatOriginalAmount(o ? c.credit_terms.original.annuity : c.credit_terms.proposed.annuity)],
    ['DSR khoản vay', (c, o) => pct(o ? c.policy_snapshot.inputs_original.dsr : c.credit_terms.dsr_loan_only)],
    ['Nghĩa vụ nợ khác', (c, o) => (o ? '—' : c.credit_terms.proposed.existing_monthly_debt === null ? 'Chưa biết' : formatOriginalAmount(c.credit_terms.proposed.existing_monthly_debt))],
    ['DSR tổng', (c, o) => (o ? '—' : c.credit_terms.dsr_total === null ? DSR_TOTAL_UNKNOWN_VI : pct(c.credit_terms.dsr_total))],
    ['Điều kiện', (c, o) => (o ? '—' : c.credit_terms.conditions.length ? c.credit_terms.conditions.map((x) => `${CONDITION_LABEL[x.code] ?? x.code}: ${x.text} (${x.verifier_role === 'checker' ? 'Kiểm soát viên' : 'Thẩm định viên'}, ${x.due_days} ngày)`).join('; ') : 'Không có')],
  ];
  return (
    <table className="w-full text-[11px] border border-[#dcffec15]">
      <thead className="bg-[#0c1210] text-[#8a9d91]">
        <tr>
          <th scope="col" className="text-left p-1.5">Chỉ tiêu</th>
          {cols.map((col) => <th key={col.label} scope="col" className="text-left p-1.5">{col.label}</th>)}
        </tr>
      </thead>
      <tbody className="divide-y divide-[#dcffec10] text-[#d7e2da]">
        {rows.map(([label, fn]) => (
          <tr key={label}>
            <th scope="row" className="text-left p-1.5 font-medium text-[#8a9d91]">{label}</th>
            {cols.map((col) => <td key={col.label} className="p-1.5 font-mono">{col.c ? fn(col.c, Boolean(col.original)) : '—'}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  );
};

/** Stored package of one proposal: terms, verification, policy and model snapshot. */
export const PackageDetail: React.FC<{ record: AnalystDecisionRecord; previous?: AnalystDecisionRecord | null }> = ({ record, previous = null }) => {
  const c = record.package?.content ?? null;
  if (!c) {
    return <PackageStatusBadge status={record.package_status} />;
  }
  const prev = previous?.package?.content ?? null;
  const cols: Col[] = [
    { label: 'Đề nghị gốc (lưu trong hồ sơ)', c, original: true },
    { label: `Đề xuất #${record.decision_id} · v${c.version}`, c },
    ...(prev ? [{ label: `Phiên bản trước #${previous?.decision_id} · v${prev.version}`, c: prev }] : []),
  ];
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#8a9d91]">
        <PackageStatusBadge status={record.package_status} sha={record.package?.package_sha256} />
        <span>Phiên bản {c.version}{c.supersedes_decision_id ? ` · thay cho đề xuất #${c.supersedes_decision_id}` : ''}</span>
        <span>· Người lập <span className="font-mono text-[#eef4ee]">{c.maker_id}</span></span>
        <span>· {new Date(c.created_at).toLocaleString('vi-VN')}</span>
      </div>
      <TermsTable cols={cols} />
      {c.credit_terms.deviation_reason && <p className="text-[11px] text-[#d7e2da]"><span className="text-[#8a9d91]">Lý do khác đề nghị gốc: </span>{c.credit_terms.deviation_reason}</p>}
      <p className="text-[10px] text-[#8a9d91]">{c.credit_terms.dsr_scope_note}</p>

      <table className="w-full text-[11px] border border-[#dcffec15]">
        <caption className="text-left text-[11px] font-semibold text-[#eef4ee] pb-1">Căn cứ xác minh đã lưu</caption>
        <thead className="bg-[#0c1210] text-[#8a9d91]">
          <tr><th scope="col" className="text-left p-1.5">Hạng mục</th><th scope="col" className="text-left p-1.5">Kết quả</th><th scope="col" className="text-left p-1.5">Mã tham chiếu</th><th scope="col" className="text-left p-1.5">Nguồn</th><th scope="col" className="text-left p-1.5">Người / thời điểm</th></tr>
        </thead>
        <tbody className="divide-y divide-[#dcffec10] text-[#d7e2da]">
          {c.verification.map((v) => (
            <tr key={v.item_code}>
              <th scope="row" className="text-left p-1.5 font-medium">{VERIFICATION_ITEM_LABEL[v.item_code]?.title ?? v.item_code}</th>
              <td className={`p-1.5 ${v.status === 'VERIFIED_PASS' ? 'text-emerald-300' : v.status === 'VERIFIED_FAIL' ? 'text-rose-300' : 'text-amber-300'}`}>{VERIFICATION_STATUS_LABEL[v.status]}</td>
              <td className="p-1.5 font-mono">{v.evidence_ref || '—'}</td>
              <td className="p-1.5">{v.source ? VERIFICATION_SOURCE_LABEL[v.source] : '—'}</td>
              <td className="p-1.5 font-mono">{v.verified_by} · {new Date(v.verified_at).toLocaleString('vi-VN')}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-[10px] text-amber-200/80">{EVIDENCE_DISCLAIMER_VI}</p>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] text-[#d7e2da]">
        <div className="p-2 rounded-lg bg-[#0c1210] border border-[#dcffec10]">
          <span className="text-[#8a9d91]">PD tại thời điểm đề xuất: </span>
          <span className="font-mono">{(c.model_snapshot.pd * 100).toFixed(2)}%</span> · {enumLabel(TIER_LABEL, c.model_snapshot.risk_tier)}
        </div>
        <div className="p-2 rounded-lg bg-[#0c1210] border border-[#dcffec10]">
          <span className="text-[#8a9d91]">Quy tắc chính sách: </span>
          {[...c.policy_snapshot.triggers_original, ...c.policy_snapshot.triggers_proposed.filter((t) => !c.policy_snapshot.triggers_original.includes(t))].join(', ') || 'không kích hoạt'}
          {c.policy_snapshot.requires_senior ? ' · cần Kiểm soát viên cấp cao' : ''}
        </div>
      </div>
      {c.whatif_annex && (
        <p className="p-2 rounded-lg border border-sky-500/30 bg-sky-950/30 text-[11px] text-sky-200">
          <strong>MÔ PHỎNG</strong> · PD mô phỏng {(c.whatif_annex.simulated_pd * 100).toFixed(2)}% ({enumLabel(TIER_LABEL, c.whatif_annex.simulated_tier)}). {c.whatif_annex.note_vi}
        </p>
      )}
    </div>
  );
};

/** Checker view of the pending proposal: diff vs the original and the previous version, plus the B4 binding note. */
export const CheckerDiffPanel: React.FC<{ proposal: AnalystDecisionRecord; history: AnalystDecisionRecord[] }> = ({ proposal, history }) => {
  const supersedes = proposal.package?.content?.supersedes_decision_id ?? null;
  const previous = supersedes ? history.find((h) => h.decision_id === supersedes) ?? null : null;
  return (
    <section aria-label="Đối chiếu hồ sơ quyết định" className="p-3 rounded-xl bg-[#0c1210]/60 border border-amber-500/30 space-y-2">
      <h4 className="font-semibold text-amber-300 text-xs">Đối chiếu hồ sơ quyết định của đề xuất #{proposal.decision_id}</h4>
      <PackageDetail record={proposal} previous={previous} />
      {proposal.package && <p className="text-[10px] text-[#8a9d91]">{SHA_BINDING_NOTE_VI}</p>}
    </section>
  );
};

/** Case Workspace tab: every proposal of the case, newest first, with its stored package. */
export const DecisionPackageHistory: React.FC<{ history: AnalystDecisionRecord[] }> = ({ history }) => {
  if (!history.length) return <p className="text-xs text-[#8a9d91]">Hồ sơ chưa có đề xuất nào.</p>;
  return (
    <div className="space-y-4">
      {history.map((h) => {
        const supersedes = h.package?.content?.supersedes_decision_id ?? null;
        const previous = supersedes ? history.find((x) => x.decision_id === supersedes) ?? null : null;
        return (
          <article key={h.decision_id} className="verdelo-card p-4 border border-[#dcffec15] space-y-2">
            <header className="flex flex-wrap items-center gap-2 text-xs">
              <strong className="text-[#eef4ee]">Đề xuất #{h.decision_id}</strong>
              <span className="text-[#8a9d91]">{enumLabel(ACTION_LABEL, h.action)} · {enumLabel(REASON_LABEL, h.reason_code)}</span>
              <span className="text-[#8a9d91]">· {h.approval ? `Checker ${h.approval.checker_id}: ${h.approval.verdict === 'CONFIRM' ? 'ký duyệt' : 'từ chối'}` : 'chưa có phán quyết'}</span>
            </header>
            <PackageDetail record={h} previous={previous} />
          </article>
        );
      })}
    </div>
  );
};
