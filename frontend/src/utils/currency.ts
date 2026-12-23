/** Display source values without assuming a currency or conversion factor. */
export function formatOriginalAmount(amount: number | null | undefined): string {
  if (amount === null || amount === undefined || !Number.isFinite(amount)) return 'N/A';
  return `${amount.toLocaleString('vi-VN')} đơn vị gốc (tiền tệ chưa xác định)`;
}
