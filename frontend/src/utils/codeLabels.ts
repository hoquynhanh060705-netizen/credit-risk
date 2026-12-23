// Vietnamese labels for the categorical codes of categorical_vocabulary_v2.json (SPEC-UI-CLEANUP-POLISH-V1 M6).
// Codes with a clear meaning are translated; anonymised Home Credit codes (P97_36_170, a55475b1) are kept and annotated.
const CODE_LABELS: Record<string, string> = {
  EMPLOYED: 'Làm công ăn lương',
  PRIVATE_SECTOR_EMPLOYEE: 'Nhân viên khu vực tư nhân',
  SALARIED_GOVT: 'Công chức / Nhà nước',
  SELFEMPLOYED: 'Kinh doanh tự do',
  RETIRED_PENSIONER: 'Hưu trí',
  HANDICAPPED: 'Hưởng trợ cấp khuyết tật',
  HANDICAPPED_2: 'Hưởng trợ cấp khuyết tật (nhóm 2)',
  HANDICAPPED_3: 'Hưởng trợ cấp khuyết tật (nhóm 3)',
  OTHER: 'Khác',
  LESS_ONE: 'Dưới 1 năm',
  MORE_ONE: 'Từ 1 đến 5 năm',
  MORE_FIVE: 'Trên 5 năm',
  DIVORCED: 'Ly hôn',
  LIVING_WITH_PARTNER: 'Sống chung',
  MARRIED: 'Đã kết hôn',
  SINGLE: 'Độc thân',
  WIDOWED: 'Góa',
  INSTANT: 'Thẻ phát hành ngay',
  PERSONALIZED: 'Thẻ cá nhân hóa',
  CAL: 'Vay tiền mặt (CAL)',
  COL: 'Vay tiêu dùng tại điểm bán (COL)',
  REL: 'Hạn mức tuần hoàn (REL)',
  F: 'Nữ',
  M: 'Nam',
};

/** Vietnamese labels for the API enums (risk tier, recommendation, DSR status), so no raw English code reaches the UI. */
export const TIER_LABEL: Record<string, string> = {
  LOW: 'Rủi ro thấp', MEDIUM: 'Rủi ro vừa', HIGH: 'Rủi ro cao', CRITICAL: 'Rủi ro rất cao',
};
export const REC_LABEL: Record<string, string> = {
  RECOMMEND_APPROVAL: 'Khuyến nghị xem xét duyệt', REVIEW_REQUIRED: 'Thẩm định thủ công', RECOMMEND_DECLINE: 'Khuyến nghị xem xét từ chối',
};
export const DSR_STATUS_LABEL: Record<string, string> = { SAFE: 'An toàn', CAUTION: 'Cảnh báo', CRITICAL: 'Rủi ro cao' };
export const enumLabel = (map: Record<string, string>, code: string | null | undefined): string => (code ? map[code] ?? code : 'N/A');
export const ACTION_LABEL: Record<string, string> = {
  APPROVE: 'Đề xuất duyệt', REJECT: 'Đề xuất từ chối', OVERRIDE: 'Ghi nhận ngoại lệ', ESCALATE: 'Chuyển cấp xem xét',
};
export const REASON_LABEL: Record<string, string> = {
  LOW_DSR_STABLE_INCOME: 'Tỷ lệ trả nợ thấp, thu nhập ổn định',
  EXCESSIVE_OVERDUE_CIC: 'Nợ quá hạn nhiều trong lịch sử tín dụng',
  DSR_EXCEEDS_CEILING: 'Vượt ngưỡng tham khảo tỷ lệ trả nợ 60%',
  DIVERGENCE_SENIOR_REVIEW: 'Hai mô hình khuyến nghị khác nhau, cần xem xét thêm',
  SENIOR_POLICY_EXCEPTION: 'Ngoại lệ cần chuyên viên có thẩm quyền xem xét',
};

/** Same PD -> internal 300-850 score as the API (repository._calculate_fico_score). */
export function pdToScore(pd: number): number {
  const p = Math.min(Math.max(pd, 1e-6), 1 - 1e-6);
  return Math.max(300, Math.min(850, Math.round(515.0416 + 28.8539008 * Math.log((1 - p) / p))));
}

const ANONYMISED = /^(P\d+_\d+_\d+|[0-9a-f]{8})$/;
export const ANONYMISED_NOTE = 'Mã danh mục ẩn danh (Home Credit)';

export function codeLabel(code: string | null | undefined): string {
  if (code == null || code === '') return 'N/A';
  if (CODE_LABELS[code]) return CODE_LABELS[code];
  return ANONYMISED.test(code) ? `${code} · ${ANONYMISED_NOTE.toLowerCase()}` : code;
}

/** Readable feature value: booleans as Có / Không, long floats rounded, category codes translated. */
export function formatFeatureValue(value: unknown): string {
  if (value === null || value === undefined || value === '') return 'Không có dữ liệu';
  if (typeof value === 'boolean') return value ? 'Có' : 'Không';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return 'N/A';
    return value.toLocaleString('vi-VN', { maximumFractionDigits: Number.isInteger(value) ? 0 : 4 });
  }
  const text = String(value);
  if (text === 'true' || text === 'false') return text === 'true' ? 'Có' : 'Không';
  const num = Number(text);
  if (text.trim() !== '' && Number.isFinite(num)) return formatFeatureValue(num);
  return codeLabel(text);
}
