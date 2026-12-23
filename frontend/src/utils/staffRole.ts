// Role rules for the logged-in user (SPEC-UI-POLISH-AUTH-GRAPH-V1.1, WS-AUTH). The identity comes from the HttpOnly session cookie:
// nothing about the user or any token is written to web storage (neither local nor session storage).
import type { AppRole, NavView } from '../types';

export const ROLE_LABEL: Record<AppRole, string> = {
  maker: 'Thẩm định viên (Maker)',
  checker: 'Kiểm soát viên (Checker)',
  risk_manager: 'Quản trị Rủi ro Mô hình',
};

const WORKFLOW_VIEWS: readonly NavView[] = ['overview', 'insights', 'queue'];
const ALL_VIEWS: readonly NavView[] = ['overview', 'insights', 'queue', 'comparator', 'monitoring', 'research_lab'];

/** Tabs per role: makers / checkers work the queue; the read-only risk manager (2nd line, SR 11-7) sees all 6. */
export const ROLE_VIEWS: Record<AppRole, readonly NavView[]> = { maker: WORKFLOW_VIEWS, checker: WORKFLOW_VIEWS, risk_manager: ALL_VIEWS };

export function isViewAllowed(role: AppRole, view: NavView): boolean {
  return ROLE_VIEWS[role].includes(view);
}

/** A view outside the role's tabs falls back to the overview. */
export function allowedView(role: AppRole, view: NavView): NavView {
  return isViewAllowed(role, view) ? view : 'overview';
}

// Demo accounts for the thesis defence quick-fill (shortcut: shared demo password; the server only stores PBKDF2 hashes).
export const DEMO_PASSWORD = 'demo@2026';
export const DEMO_ACCOUNTS: readonly { username: string; role: AppRole }[] = [
  { username: 'maker_01', role: 'maker' },
  { username: 'checker_a', role: 'checker' },
  { username: 'risk_manager', role: 'risk_manager' },
];

/** Queue filter a role opens with: the Maker's worklist, or proposals waiting for a 4-eyes signature. */
export function defaultQueueStatuses(role: AppRole): string[] {
  if (role === 'risk_manager') return []; // audit view: every status
  return role === 'maker' ? ['PENDING', 'REJECTED_BY_CHECKER'] : ['PENDING_APPROVAL'];
}

// ESCALATE + CONFIRM only hands the case to a higher level; a final proposal must still be possible (U1-R2).
export const FINAL_ACTIONS = ['APPROVE', 'REJECT', 'OVERRIDE'];

export interface LatestDecisionLike {
  action: string;
  approval?: { verdict: string } | null;
}

export function isFinalized(latest: LatestDecisionLike | null | undefined): boolean {
  return Boolean(latest && latest.approval?.verdict === 'CONFIRM' && FINAL_ACTIONS.includes(latest.action));
}

/** Why the Maker form is locked, or null when a new proposal may be filed. Mirrors the API's 409 / 429 checks. */
export function makerLockReason(
  decisionStatus: string | undefined,
  latest: LatestDecisionLike | null | undefined,
  quotaExceeded = false
): string | null {
  if (decisionStatus === 'PENDING_APPROVAL' && latest) return 'Đề xuất trước đang chờ Checker ký duyệt.';
  if (isFinalized(latest)) return 'Hồ sơ đã có quyết định cuối được Checker xác nhận; không thể lập đề xuất mới.';
  if (quotaExceeded) return 'Bạn đã dùng hết hạn mức hồ sơ trong ngày.';
  return null;
}

/** Largest-remainder rounding: percentages with `decimals` places that always sum to exactly 100. */
export function largestRemainderPercent(weights: number[], decimals = 1): number[] {
  const scale = 10 ** decimals;
  const total = weights.reduce((a, b) => a + b, 0);
  if (weights.length === 0 || total <= 0) return weights.map(() => 0);
  const raw = weights.map((w) => (w / total) * 100 * scale);
  const floors = raw.map(Math.floor);
  let missing = 100 * scale - floors.reduce((a, b) => a + b, 0);
  const order = raw.map((r, i) => [r - floors[i], i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  for (const [, i] of order) {
    if (missing <= 0) break;
    floors[i] += 1;
    missing -= 1;
  }
  return floors.map((f) => f / scale);
}
