import type {
  BenchmarkOverview,
  CaseCreditHistory,
  CaseDetailResponse,
  CaseListResponse,
  DSRSimulationRequest,
  DSRSimulationResponse,
  DualCaseDetailResponse,
  DualCaseListResponse,
  HealthStatus,
  ModelInfo,
  MonitoringStabilityOverview,
  AnalystDecisionRecord,
  DecisionPackageInput,
  AuthUser,
  DecisionApprovalRecord,
  PortfolioInsightsResponse,
  StaffRole,
  StaffRoster,
  StaffWorkload,
  QueueSummary,
  QueueSortBy,
  CutoffSimulationResponse,
  OverrideGovernanceResponse,
} from './types';

const BASE_URL = '/api';
export const DEFAULT_API_SLA_TIMEOUT_MS = 5000;

let _cachedPortfolioInsights: PortfolioInsightsResponse | null = null;
let _cachedBenchmarkOverview: BenchmarkOverview | null = null;

// Messages shown to staff are Vietnamese; the HTTP status is kept so a failure can still be traced.
const HTTP_STATUS_VI: Record<number, string> = {
  401: 'phiên đăng nhập đã hết hạn',
  403: 'không có quyền truy cập',
  404: 'không tìm thấy dữ liệu',
  409: 'trạng thái hồ sơ đã thay đổi',
  422: 'dữ liệu gửi lên không hợp lệ',
  429: 'đã vượt hạn mức trong ngày',
  500: 'lỗi máy chủ',
  503: 'nguồn dữ liệu tạm thời không khả dụng',
};

function httpError(what: string, res: Response): Error {
  return new Error(`Không ${what} (${HTTP_STATUS_VI[res.status] ?? 'lỗi kết nối'}, mã ${res.status}).`);
}

export function clearClientApiCache(): void {
  _cachedPortfolioInsights = null;
  _cachedBenchmarkOverview = null;
}

export async function fetchWithTimeout(
  url: string,
  options: RequestInit = {},
  timeoutMs: number = DEFAULT_API_SLA_TIMEOUT_MS
): Promise<Response> {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    // same-origin: the HttpOnly session cookie travels through the Vite /api proxy; no token ever touches JS or web storage.
    return await fetch(url, { credentials: 'same-origin', ...options, signal: controller.signal });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(`Truy vấn vượt quá cam kết SLA (${timeoutMs}ms): ${url}`);
    }
    throw err;
  } finally {
    clearTimeout(id);
  }
}

// ===========================================================================
// API v1 Client Functions (Dual-Model, TreeSHAP & What-If Simulator)
// ===========================================================================

// ===========================================================================
// Auth (SPEC-UI-POLISH-AUTH-GRAPH-V1.1): HttpOnly cookie session
// ===========================================================================

export async function login(username: string, password: string): Promise<AuthUser> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/auth/login`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  if (res.status === 401) throw new Error('Sai tên đăng nhập hoặc mật khẩu.');
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(errorDetail(err, `Đăng nhập thất bại (mã ${res.status}).`));
  }
  return (await res.json()).user;
}

export async function logout(): Promise<void> {
  await fetchWithTimeout(`${BASE_URL}/v1/auth/logout`, { method: 'POST' });
}

/** Current session user, or null when there is none (401). */
export async function getMe(): Promise<AuthUser | null> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/auth/me`);
  if (res.status === 401) return null;
  if (!res.ok) throw httpError('kiểm tra được phiên đăng nhập', res);
  return res.json();
}

export async function getHealthStatus(): Promise<HealthStatus> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/health`);
  if (!res.ok) {
    throw httpError('tải được trạng thái hệ thống', res);
  }
  return res.json();
}

export async function getBenchmarkOverview(forceRefresh = false): Promise<BenchmarkOverview> {
  if (!forceRefresh && _cachedBenchmarkOverview) {
    return _cachedBenchmarkOverview;
  }
  const res = await fetchWithTimeout(`${BASE_URL}/v1/models/benchmark`);
  if (!res.ok) {
    throw httpError('tải được chỉ số kiểm định mô hình', res);
  }
  const data: BenchmarkOverview = await res.json();
  _cachedBenchmarkOverview = data;
  return data;
}

export async function getDualCases(params: {
  page?: number;
  pageSize?: number;
  riskTier?: string;
  status?: string | string[];
  search?: string;
  divergenceOnly?: boolean;
  sortBy?: QueueSortBy;
  championTier?: string;
}): Promise<DualCaseListResponse> {
  const query = new URLSearchParams();
  if (params.page) query.set('page', params.page.toString());
  if (params.pageSize) query.set('page_size', params.pageSize.toString());
  if (params.riskTier && params.riskTier !== 'ALL') query.set('risk_tier', params.riskTier);
  // Repeated `status` params are OR-ed by the API (e.g. the Maker worklist PENDING + REJECTED_BY_CHECKER).
  for (const st of Array.isArray(params.status) ? params.status : params.status ? [params.status] : []) {
    if (st !== 'ALL') query.append('status', st);
  }
  if (params.search) query.set('search', params.search);
  if (params.divergenceOnly) query.set('divergence_only', 'true');
  if (params.sortBy) query.set('sort_by', params.sortBy);
  if (params.championTier && params.championTier !== 'ALL') query.set('champion_tier', params.championTier);

  const res = await fetchWithTimeout(`${BASE_URL}/v1/cases?${query.toString()}`);
  if (!res.ok) {
    throw httpError('tải được danh sách hồ sơ', res);
  }
  return res.json();
}

export async function getStaffRoster(): Promise<StaffRoster> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/staff/roster`);
  if (!res.ok) throw httpError('tải được danh sách nhân viên', res);
  return res.json();
}

export async function getStaffWorkload(role: StaffRole, staffId: string): Promise<StaffWorkload> {
  const query = new URLSearchParams({ role, staff_id: staffId });
  const res = await fetchWithTimeout(`${BASE_URL}/v1/staff/workload?${query.toString()}`);
  if (!res.ok) throw httpError('tải được hạn mức trong ngày', res);
  return res.json();
}

export async function getQueueSummary(): Promise<QueueSummary> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/cases/queue-summary`);
  if (!res.ok) throw httpError('tải được số liệu hàng đợi', res);
  return res.json();
}

export async function getDualCaseDetail(caseId: number): Promise<DualCaseDetailResponse> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/cases/${caseId}`);
  if (!res.ok) {
    throw httpError(`tải được hồ sơ #${caseId}`, res);
  }
  return res.json();
}

/** All PIT records (< T0) of a VALIDATION case in underwriting priority order + reference rule signals (never part of the PD). */
export async function getCaseCreditHistory(caseId: number): Promise<CaseCreditHistory> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/cases/${caseId}/credit-history`);
  if (!res.ok) {
    throw httpError(`tải được lịch sử hợp đồng của hồ sơ #${caseId}`, res);
  }
  return res.json();
}

export async function simulateDSR(payload: DSRSimulationRequest): Promise<DSRSimulationResponse> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/simulate/dsr`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(errorDetail(err, `Không chạy được giả lập What-If (mã ${res.status}).`));
  }
  return res.json();
}

// FastAPI 422 puts a list of {msg, ...} objects in `detail`; flatten so the UI never shows "[object Object]".
function errorDetail(err: { detail?: unknown }, fallback: string): string {
  const d = err.detail;
  if (Array.isArray(d)) {
    return d.map((e) => (e && typeof e === 'object' && 'msg' in e ? String(e.msg) : String(e))).join('; ');
  }
  return typeof d === 'string' && d ? d : fallback;
}

// The checker is authenticated by the session cookie; the server overrides checker_id with the session user.
export async function submitApprovalV1(
  decisionId: number,
  // DI-02: package_sha256 binds the verdict to the package version the Checker loaded (not proof the content was read).
  payload: { checker_id: string; verdict: 'CONFIRM' | 'REJECT'; notes?: string | null; package_sha256?: string | null }
): Promise<{ success: boolean; decision_status: string; record: DecisionApprovalRecord }> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const res = await fetchWithTimeout(`${BASE_URL}/v1/decisions/${decisionId}/approval`, {
    method: 'POST',
    headers,
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(errorDetail(err, `Không gửi được kết quả kiểm duyệt (mã ${res.status}).`));
  }
  return res.json();
}

export async function submitDecisionV1(
  caseId: number,
  payload: {
    action: string;
    reason_code: string;
    analyst_id: string;
    notes: string;
    override_score?: number | null;
    package?: DecisionPackageInput | null;
  }
): Promise<{ success: boolean; decision_id: number; record: AnalystDecisionRecord }> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/cases/${caseId}/decision`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(errorDetail(err, `Không gửi được đề xuất (mã ${res.status}).`));
  }
  return res.json();
}

// ===========================================================================
// Legacy Client Functions (Preserved for Backward Compatibility)
// ===========================================================================

export async function getCases(params: {
  page?: number;
  pageSize?: number;
  riskTier?: string;
  status?: string;
  search?: string;
}): Promise<CaseListResponse> {
  const query = new URLSearchParams();
  if (params.page) query.set('page', params.page.toString());
  if (params.pageSize) query.set('page_size', params.pageSize.toString());
  if (params.riskTier && params.riskTier !== 'ALL') query.set('risk_tier', params.riskTier);
  if (params.status && params.status !== 'ALL') query.set('status', params.status);
  if (params.search) query.set('search', params.search);

  const res = await fetchWithTimeout(`${BASE_URL}/cases?${query.toString()}`);
  if (!res.ok) {
    throw httpError('tải được danh sách hồ sơ', res);
  }
  return res.json();
}

export async function getCaseDetail(caseId: number): Promise<CaseDetailResponse> {
  const res = await fetchWithTimeout(`${BASE_URL}/cases/${caseId}`);
  if (!res.ok) {
    throw httpError(`tải được hồ sơ #${caseId}`, res);
  }
  return res.json();
}

export async function submitDecision(
  caseId: number,
  payload: {
    action: string;
    reason_code: string;
    analyst_id: string;
    notes: string;
    override_score?: number | null;
  }
): Promise<{ success: boolean; decision_id: number; record: AnalystDecisionRecord }> {
  const res = await fetchWithTimeout(`${BASE_URL}/cases/${caseId}/decision`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(errorDetail(err, `Không gửi được đề xuất (mã ${res.status}).`));
  }
  return res.json();
}

export async function getMonitoringStability(): Promise<MonitoringStabilityOverview> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/monitoring/stability`);
  if (!res.ok) {
    throw httpError('tải được báo cáo độ ổn định', res);
  }
  return res.json();
}

export async function getModelInfo(): Promise<ModelInfo> {
  const res = await fetchWithTimeout(`${BASE_URL}/model/info`);
  if (!res.ok) {
    throw httpError('tải được thông tin mô hình', res);
  }
  return res.json();
}

/** Read-only cut-off simulator data (risk_manager only); fetched once, the sliders never call the API again. */
export async function getCutoffSimulation(): Promise<CutoffSimulationResponse> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/analytics/cutoff-simulation`);
  if (!res.ok) throw httpError('tải được dữ liệu giả lập ngưỡng cắt', res);
  return res.json();
}

/** Override governance summary (risk_manager only); never cached: the audit log changes with every decision. */
export async function getOverrideSummary(): Promise<OverrideGovernanceResponse> {
  const res = await fetchWithTimeout(`${BASE_URL}/v1/analytics/override-summary`);
  if (!res.ok) throw httpError('tải được số liệu quản trị ngoại lệ', res);
  return res.json();
}

export async function getPortfolioInsights(forceRefresh = false): Promise<PortfolioInsightsResponse> {
  if (!forceRefresh && _cachedPortfolioInsights) {
    return _cachedPortfolioInsights;
  }
  const res = await fetchWithTimeout(`${BASE_URL}/v1/analytics/portfolio-insights`);
  if (!res.ok) {
    throw httpError('tải được phân tích danh mục', res);
  }
  const data: PortfolioInsightsResponse = await res.json();
  _cachedPortfolioInsights = data;
  return data;
}

