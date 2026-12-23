/**
 * Wave 3 Slice 3C: label-lag replay over the VALIDATION months (YYYY-MM).
 * Standing at the end of month T with a label lag of L months:
 *   - CSI (inputs, known at scoring time) is visible for every month <= T;
 *   - AUC (needs matured default labels) is visible only for months <= T - L;
 *   - months in (T - L, T] are observed but their labels have not matured; months > T have not happened yet.
 */
export type LagMonthState = 'MATURED' | 'LABEL_PENDING' | 'NOT_YET_OBSERVED';

export interface LagScenario {
  key: string;
  asOf: string; // T, YYYY-MM
  lag: number; // L, months
  label: string;
}

export const LAG_SCENARIOS: LagScenario[] = [
  { key: 'full', asOf: '2020-04', lag: 0, label: 'Hậu kiểm đầy đủ (T = 04/2020, trễ nhãn 0 tháng)' },
  { key: 't03_l1', asOf: '2020-03', lag: 1, label: 'Đứng tại cuối 03/2020, trễ nhãn 1 tháng' },
  { key: 't03_l2', asOf: '2020-03', lag: 2, label: 'Đứng tại cuối 03/2020, trễ nhãn 2 tháng' },
];

/** YYYY-MM shifted by k months (k may be negative). */
export const shiftMonth = (ym: string, k: number): string => {
  const [y, m] = ym.split('-').map(Number);
  const idx = y * 12 + (m - 1) + k;
  return `${Math.floor(idx / 12)}-${String((idx % 12) + 1).padStart(2, '0')}`;
};

export const monthState = (month: string, asOf: string, lag: number): LagMonthState =>
  month > asOf ? 'NOT_YET_OBSERVED' : month <= shiftMonth(asOf, -lag) ? 'MATURED' : 'LABEL_PENDING';

/** "2020-03" -> "03/2020" */
export const viMonth = (ym: string): string => `${ym.slice(5, 7)}/${ym.slice(0, 4)}`;

/**
 * Human-in-the-loop retrain proposal (never an automatic retrain): fires when most observed months are still blind on
 * AUC (pending > matured) while the CSI warning count rose from the first to the last observed month.
 */
export const shouldProposeRetrain = (states: LagMonthState[], observedWarnings: number[]): boolean => {
  const pending = states.filter((s) => s === 'LABEL_PENDING').length;
  const matured = states.filter((s) => s === 'MATURED').length;
  return pending > matured && observedWarnings.length >= 2 && observedWarnings[observedWarnings.length - 1] > observedWarnings[0];
};
