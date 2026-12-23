import React from 'react';
import { ClipboardCheck } from 'lucide-react';
import type { VerificationDraftItem, VerificationItemCode, VerificationSource, VerificationStatus } from '../types';

// DI-02 CP1: one explicit result per item. No "select all", no default result: an empty choice is never "verified".
export const VERIFICATION_ITEM_LABEL: Record<VerificationItemCode, { title: string; hint: string }> = {
  INCOME: { title: '1. Xác minh nguồn thu nhập & việc làm', hint: 'Sao kê tài khoản nhận lương 3 tháng gần nhất hoặc hợp đồng lao động.' },
  CIC: { title: '2. Kiểm tra thông tin lịch sử tín dụng', hint: 'Đối chiếu nợ quá hạn và khoản vay mới trong dữ liệu lịch sử tín dụng.' },
  RESIDENCE_PHONE: { title: '3. Xác minh nơi cư trú & số tham chiếu', hint: 'Gọi điện xác nhận nhân thân và số điện thoại người liên hệ.' },
  FRAUD_CHECK: { title: '4. Kiểm tra dấu hiệu gian lận', hint: 'Giấy tờ tùy thân và thiết bị không nằm trong danh sách cảnh báo gian lận.' },
};

export const VERIFICATION_STATUS_LABEL: Record<VerificationStatus, string> = {
  VERIFIED_PASS: 'Đã kiểm tra – đạt',
  VERIFIED_FAIL: 'Đã kiểm tra – không đạt',
  NOT_VERIFIED: 'Chưa kiểm tra',
  DATA_UNAVAILABLE: 'Không có dữ liệu để kiểm tra',
};

export const VERIFICATION_SOURCE_LABEL: Record<VerificationSource, string> = {
  DOCUMENT_REF_MAKER_ENTERED: 'Mã chứng từ do chuyên viên nhập',
  PHONE_CALL: 'Cuộc gọi xác minh',
  BUREAU_SNAPSHOT_VALIDATION: 'Bản ghi lịch sử tín dụng (dữ liệu VALIDATION)',
  INTERNAL_RECORD: 'Hồ sơ nội bộ',
  OTHER: 'Nguồn khác',
};

export const EVIDENCE_DISCLAIMER_VI =
  'Mã tham chiếu do chuyên viên nhập; hệ thống không lưu hay xác thực chứng từ. Trạng thái "đã kiểm tra" là khai báo của chuyên viên trên hồ sơ lịch sử.';

export const VERIFICATION_ITEMS: VerificationItemCode[] = ['INCOME', 'CIC', 'RESIDENCE_PHONE', 'FRAUD_CHECK'];

export const emptyEvidence = (): VerificationDraftItem[] =>
  VERIFICATION_ITEMS.map((item_code) => ({ item_code, status: '', evidence_ref: '', source: '', note: '' }));

/** First client-side problem (the server re-checks every rule); null when the draft can be sent. */
export function evidenceProblem(items: VerificationDraftItem[], action: string): string | null {
  const missing = items.filter((i) => i.status === '');
  if (missing.length) return `Chưa chọn kết quả cho: ${missing.map((i) => VERIFICATION_ITEM_LABEL[i.item_code].title).join('; ')}.`;
  const noRef = items.find((i) => (i.status === 'VERIFIED_PASS' || i.status === 'VERIFIED_FAIL') && (!i.evidence_ref.trim() || !i.source));
  if (noRef) return `${VERIFICATION_ITEM_LABEL[noRef.item_code].title}: kết quả "đã kiểm tra" cần mã tham chiếu và nguồn.`;
  const income = items.find((i) => i.item_code === 'INCOME');
  if ((action === 'APPROVE' || action === 'OVERRIDE') && income?.status !== 'VERIFIED_PASS') {
    return 'Duyệt hoặc ghi nhận ngoại lệ cần mục thu nhập ở trạng thái "Đã kiểm tra – đạt".';
  }
  return null;
}

interface EvidencePanelProps {
  items: VerificationDraftItem[];
  onChange: (items: VerificationDraftItem[]) => void;
  disabled?: boolean;
}

const field = 'w-full bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-2.5 py-1.5 rounded-lg text-[11px] focus:outline-none focus:border-emerald-500/50';

export const EvidencePanel: React.FC<EvidencePanelProps> = ({ items, onChange, disabled = false }) => {
  const update = (code: VerificationItemCode, patch: Partial<VerificationDraftItem>) =>
    onChange(items.map((i) => (i.item_code === code ? { ...i, ...patch } : i)));
  const done = items.filter((i) => i.status !== '').length;

  return (
    <section aria-label="Căn cứ xác minh hồ sơ" className="verdelo-card p-5 border border-[#dcffec15]">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-3 border-b border-[#dcffec10] mb-3 gap-2">
        <div className="flex items-center gap-2">
          <ClipboardCheck className="w-4 h-4 text-emerald-400" />
          <h3 className="font-bold text-sm text-[#eef4ee]">Căn cứ xác minh hồ sơ & phòng chống gian lận</h3>
        </div>
        <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full border bg-[#0c1210] text-[#d7e2da] border-[#dcffec20]">
          Đã ghi kết quả {done}/{items.length} mục
        </span>
      </div>
      <p role="note" className="mb-3 text-[11px] text-amber-200/90">{EVIDENCE_DISCLAIMER_VI}</p>
      <div className="space-y-3">
        {items.map((item) => {
          const verified = item.status === 'VERIFIED_PASS' || item.status === 'VERIFIED_FAIL';
          const id = `ev-${item.item_code}`;
          return (
            <fieldset key={item.item_code} disabled={disabled} className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec10] min-w-0">
              <legend className="sr-only">{VERIFICATION_ITEM_LABEL[item.item_code].title}</legend>
              <div className="mb-2">
                <span className="font-semibold text-xs text-[#eef4ee] block">{VERIFICATION_ITEM_LABEL[item.item_code].title}</span>
                <span className="text-[11px] text-[#8a9d91]">{VERIFICATION_ITEM_LABEL[item.item_code].hint}</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-2">
                <div>
                  <label htmlFor={`${id}-status`} className="text-[10px] text-[#8a9d91] block mb-0.5">Kết quả</label>
                  <select id={`${id}-status`} value={item.status} onChange={(e) => update(item.item_code, { status: e.target.value as VerificationStatus | '' })} className={field}>
                    <option value="">— Chọn kết quả —</option>
                    {(Object.keys(VERIFICATION_STATUS_LABEL) as VerificationStatus[]).map((s) => (
                      <option key={s} value={s}>{VERIFICATION_STATUS_LABEL[s]}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor={`${id}-ref`} className="text-[10px] text-[#8a9d91] block mb-0.5">Mã tham chiếu{verified ? ' (bắt buộc)' : ''}</label>
                  <input id={`${id}-ref`} value={item.evidence_ref} maxLength={200} onChange={(e) => update(item.item_code, { evidence_ref: e.target.value })} placeholder="VD: SAO-KE-LUONG-03T" className={`${field} font-mono`} />
                </div>
                <div>
                  <label htmlFor={`${id}-src`} className="text-[10px] text-[#8a9d91] block mb-0.5">Nguồn{verified ? ' (bắt buộc)' : ''}</label>
                  <select id={`${id}-src`} value={item.source} onChange={(e) => update(item.item_code, { source: e.target.value as VerificationSource | '' })} className={field}>
                    <option value="">— Chọn nguồn —</option>
                    {(Object.keys(VERIFICATION_SOURCE_LABEL) as VerificationSource[]).map((s) => (
                      <option key={s} value={s}>{VERIFICATION_SOURCE_LABEL[s]}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label htmlFor={`${id}-note`} className="text-[10px] text-[#8a9d91] block mb-0.5">Ghi chú</label>
                  <input id={`${id}-note`} value={item.note} maxLength={500} onChange={(e) => update(item.item_code, { note: e.target.value })} className={field} />
                </div>
              </div>
            </fieldset>
          );
        })}
      </div>
    </section>
  );
};
