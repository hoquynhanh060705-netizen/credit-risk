// AC-UI2-05 / AC-UI2-06 (SPEC-UI-POLISH-AUTH-GRAPH-V1.1): automated SSR / logic QA for the login gate, the role-gated navigation, the Vietnamese
// 6-generation comparator, and the 3-view graph viewer on the 4 VALIDATION sample cases (+ a one-branch-empty fixture).
// Supersedes the RoleSwitcher checks (06.2.x) of qa_ui_e08_e10_workflow_ssr.mjs (B2).
//   node scripts/qa/qa_ui_polish_auth_graph_ssr.mjs
import { createServer } from '../../frontend/node_modules/vite/dist/node/index.js';
import React from '../../frontend/node_modules/react/index.js';
import { renderToStaticMarkup } from '../../frontend/node_modules/react-dom/server.node.js';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { readFileSync, readdirSync, statSync } from 'node:fs';

const repo = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const root = resolve(repo, 'frontend');

// Recording web storage: every write is kept so we can prove no token / identity is ever persisted (AC-UI2-06).
const writes = [];
const recording = (name) => {
  const mem = new Map();
  return { getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => { writes.push([name, k, String(v)]); mem.set(k, String(v)); }, removeItem: (k) => mem.delete(k) };
};
globalThis.localStorage = recording('localStorage');
globalThis.sessionStorage = recording('sessionStorage');

const vite = await createServer({ root, server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
let failures = 0;
let total = 0;
const check = (name, ok, detail = '') => {
  total++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${!ok && detail ? ` -> ${detail}` : ''}`);
  if (!ok) failures++;
};
const between = (html, open, close) => {
  const i = html.indexOf(open);
  return i < 0 ? '' : html.slice(i, html.indexOf(close, i) + close.length);
};

try {
  const mods = await Promise.all([
    '/src/App.tsx', '/src/components/LoginView.tsx', '/src/components/Header.tsx', '/src/components/Sidebar.tsx', '/src/components/MobileBottomNav.tsx',
    '/src/components/CommandPaletteModal.tsx', '/src/components/CaseDetailModal.tsx', '/src/components/ModelEvolutionSection.tsx', '/src/components/LiveServingBadge.tsx',
    '/src/components/HeteroEgoGraphViewer.tsx', '/src/components/MakerCheckerRoutingPanel.tsx', '/src/utils/staffRole.ts', '/src/data/researchSnapshot.ts',
  ].map((m) => vite.ssrLoadModule(m)));
  const [{ App }, { LoginView }, { Header }, { Sidebar }, { MobileBottomNav }, { CommandPaletteModal }, { CaseDetailModal }, { ModelEvolutionSection },
    { LiveServingBadge }, { HeteroEgoGraphViewer }, { MakerCheckerRoutingPanel }, S, { RESEARCH_SNAPSHOT: SNAP }] = mods;
  const h = React.createElement;
  const noop = () => {};
  const src = (rel) => readFileSync(resolve(root, 'src', rel), 'utf8');

  // ------------------------------------------------------------ AC-UI2-05.1 comparator: Vietnamese badges, 6 generations, 16-experiment appendix
  const evo = renderToStaticMarkup(h(ModelEvolutionSection));
  const badgeSrc = ['components/ModelEvolutionSection.tsx', 'components/LiveServingBadge.tsx', 'components/ComparatorView.tsx'].map(src).join('\n');
  check('05.1 no English status badge text (LIVE SERVING / POST-PROBE / RESEARCH / BASELINE) rendered or in the comparator sources',
    !/LIVE SERVING|POST-PROBE|>RESEARCH<|>BASELINE<|>LIVE_SERVING<|>POST_PROBE</.test(evo) && !/LIVE SERVING|POST-PROBE|label: 'RESEARCH'|label: 'BASELINE'/.test(badgeSrc));
  check('05.1 Vietnamese status labels rendered', ['Đang vận hành', 'Thử nghiệm mở rộng', 'Thử nghiệm nội bộ', 'Mốc đối chứng cũ', 'Số liệu hậu kiểm thăm dò'].every((t) => evo.includes(t)));
  const live = renderToStaticMarkup(h(LiveServingBadge));
  check('05.1 shared LiveServingBadge reads "Đang vận hành"', live.includes('Đang vận hành') && !/LIVE|SERVING/.test(live));
  const gens = SNAP.generations;
  const ladder = Object.fromEntries(SNAP.ladder.map((m) => [m.id, m]));
  check('05.1 exactly 6 generations bound to ladder ids', gens.length === 6
    && gens.map((g) => g.id).join() === 'champion_a,v5_platt,e05_ensemble,ens_seq_tabm,p2_ens_tabm,e10_gated'
    && gens.every((g) => g.roc_auc === ladder[g.id].roc_auc && g.pr_auc === ladder[g.id].pr_auc && g.status === ladder[g.id].status));
  const main = evo.slice(0, evo.indexOf('<details'));
  check('05.1 main view lists the 6 generations (outside <details>)', (main.match(/Thế hệ \d — /g) || []).length === 6 && gens.every((g) => main.includes(g.roc_auc.toFixed(4))));
  check('05.1 generation 6 shows 0.8227 → 0.8242 and PR-AUC 0.2003 / 0.1991',
    main.includes('0.8227 → 0.8242') && main.includes('0.2003 / 0.1991') && gens[5].stepping_stone.id === 'e08_ens');
  const appendix = between(evo, '<details', '</details>');
  check('05.1 16-experiment appendix sits in a closed <details>', SNAP.ladder.length === 16 && !/<details[^>]*\sopen/.test(appendix)
    && appendix.includes('Xem phụ lục chi tiết toàn bộ 16 thí nghiệm') && (appendix.match(/<tr>/g) || []).length === 17);
  check('05.1 data enums untouched in the snapshot', ladder.v5_platt.status === 'LIVE_SERVING' && ladder.e10_gated.status === 'POST_PROBE' && ladder.champion_a.status === 'BASELINE');

  // ------------------------------------------------------------ AC-UI2-05.2 graph viewer: 12 combinations + one-branch-empty fixture
  const cases = SNAP.sampleGraphs.cases;
  check('05.2 4 sample cases (42347, grey zone, high-risk default, no history)', cases.length === 4 && cases[0].case_id === 42347
    && cases.map((c) => c.key).join() === 'e08_original,grey_zone,high_risk_default,no_history');
  check('05.2 SNAP.graph unchanged (42347, 10 nodes / 9 edges)', SNAP.graph.case_id === 42347 && SNAP.graph.nodes.length === 10 && SNAP.graph.relationships.length === 9);
  const days = cases.flatMap((c) => c.graph.nodes.slice(1).map((n) => n.days_before_t0));
  check('05.2 every days_before_t0 is null or a positive integer (strictly before T0)', days.length > 0 && days.every((d) => d === null || (Number.isInteger(d) && d > 0)));
  check('05.2 grey case PD inside [6.57%, 11.86%] and high-risk case PD > 13.87% with target 1',
    cases[1].pd >= 0.0657 && cases[1].pd <= 0.1186 && cases[2].pd > 0.1387 && cases[2].target === 1 && cases[1].k_prev >= 2 && cases[1].k_cba >= 2 && cases[2].k_prev >= 2 && cases[2].k_cba >= 2);
  check('05.2 no-history case is an empty graph', cases[3].k_prev === 0 && cases[3].k_cba === 0 && cases[3].graph.nodes.length === 1 && cases[3].graph.relationships.length === 0);

  const MODES = ['concentric', 'sankey', 'timeline'];
  const render = (cs, mode, i) => renderToStaticMarkup(h(HeteroEgoGraphViewer, { cases: cs, initialMode: mode, initialCaseIndex: i }));
  for (const [i, c] of cases.entries()) {
    for (const mode of MODES) {
      const html = render(cases, mode, i);
      const ok = html.includes(`data-graph-mode="${mode}"`) && !/NaN|Infinity/.test(html) && html.includes(`hồ sơ #${c.case_id}`);
      check(`05.2 ${c.key} × ${mode}: renders, 0 NaN / Infinity`, ok, ok ? '' : (html.match(/.{60}(NaN|Infinity).{20}/) || [''])[0]);
    }
    const html = render(cases, 'concentric', i);
    for (const type of ['HAS_PREV_APPLICATION', 'HAS_BUREAU_CONTRACT']) {
      const w = c.graph.relationships.filter((e) => e.type === type).map((e) => e.properties.gat_attention_weight);
      if (!w.length) continue;
      const shown = S.largestRemainderPercent(w, 1);
      const sum = Math.round(shown.reduce((a, b) => a + b, 0) * 10) / 10;
      check(`05.2 ${c.key} ${type}: displayed % sum to exactly 100.0% and every % is shown`, sum === 100 && shown.every((p) => html.includes(`${p.toFixed(1)}%`)));
    }
  }
  const empty = render(cases, 'sankey', 3);
  check('05.2 empty MNAR case: clear Vietnamese empty-state messages', empty.includes('ca rỗng MNAR') && empty.includes('cơ chế MNAR')
    && empty.includes('Không có hồ sơ vay nội bộ trước T0') && empty.includes('Không có hợp đồng bureau trước T0'));
  check('05.2 empty MNAR case: timeline shows its empty note', render(cases, 'timeline', 3).includes('Không có sự kiện nào trước T0'));

  // fixture: 42347 with the bureau branch removed and one prev date unknown (one-branch-empty + "Không rõ ngày" lane)
  const base = cases[0];
  const prevIds = new Set(base.graph.nodes.filter((n) => n.labels[0] === 'PrevApplication').map((n) => n.id));
  const fixture = {
    ...base, key: 'fixture_one_branch', k_cba: 0,
    graph: {
      ...base.graph,
      nodes: base.graph.nodes.filter((n, i) => i === 0 || prevIds.has(n.id)).map((n, i) => (i === 1 ? { ...n, days_before_t0: null } : n)),
      relationships: base.graph.relationships.filter((e) => prevIds.has(e.end)),
    },
  };
  for (const mode of MODES) {
    const html = render([fixture], mode, 0);
    check(`05.2 fixture k_prev > 0, k_cba = 0 × ${mode}: renders, 0 NaN / Infinity`, fixture.graph.nodes.length > 1 && html.includes(`data-graph-mode="${mode}"`) && !/NaN|Infinity/.test(html) && html.includes('— (không có nút)'));
  }
  check('05.2 fixture: Sankey explains the empty bureau branch', render([fixture], 'sankey', 0).includes('Không có hợp đồng bureau trước T0'));
  check('05.2 fixture: Timeline puts the undated node in the "Không rõ ngày" lane', render([fixture], 'timeline', 0).includes('Không rõ ngày') && render([fixture], 'timeline', 0).includes('không rõ ngày'));
  const viewerSrc = src('components/HeteroEgoGraphViewer.tsx');
  check('05.2 viewer gets data through props only (no researchSnapshot import)', !/researchSnapshot/.test(viewerSrc));
  check('05.2 viewer offers the warning filter, AI summary and 2-tier inspector', ['Chỉ hiện hợp đồng có cảnh báo', 'Tóm tắt nhận định AI', 'Chi tiết kỹ thuật (z-score / log1p) &amp; Cypher']
    .every((t) => render(cases, 'concentric', 2).includes(t)));
  for (const cap of ['capacity_10pct', 'capacity_20pct']) {
    const panel = renderToStaticMarkup(h(MakerCheckerRoutingPanel, { routing: SNAP.routing, warnings: SNAP.warnings, initialCapacity: cap }));
    check(`05.2 ${cap}: 3-colour spectrum labelled and marked SIMULATION_ONLY`, ['Xanh: Tự duyệt', 'Vàng: Duyệt tay 4 mắt', 'Đỏ: Tự từ chối', 'CHẾ ĐỘ MÔ PHỎNG (SIMULATION_ONLY)'].every((t) => panel.includes(t)));
  }

  // ------------------------------------------------------------ AC-UI2-05.3 login gate, header, role-gated navigation
  const login = renderToStaticMarkup(h(LoginView, { onLoggedIn: noop }));
  const demo = between(login, '<details', '</details>');
  check('05.3 LoginView: login form + collapsed "Tài khoản demo bảo vệ đồ án"', login.includes('Đăng nhập') && login.includes('type="password"')
    && demo.includes('Tài khoản demo bảo vệ đồ án') && !/<details[^>]*\sopen/.test(demo) && ['maker_01', 'checker_a', 'risk_manager'].every((u) => demo.includes(u)));
  check('05.3 App before /auth/me answers: no data view rendered (login gate)', (() => {
    const app = renderToStaticMarkup(h(App));
    return app.includes('Đang kiểm tra phiên đăng nhập') && !app.includes('Hồ sơ lịch sử');
  })());
  const wl = (role, count, limit) => ({ staff_id: 'x', role, timezone: 'Asia/Ho_Chi_Minh', window_start_utc: '', window_end_utc: '', today_count: count,
    daily_limit: limit, remaining: limit - count, utilization_pct: (100 * count) / limit, quota_exceeded: count >= limit });
  const header = (user, workload) => renderToStaticMarkup(h(Header, { onSearchCase: noop, searchValue: '', user, workload, onLogout: noop }));
  const hm = header({ username: 'maker_01', display_name: 'Thẩm định viên 01', role: 'maker', daily_limit: 20 }, wl('maker', 3, 20));
  const hc = header({ username: 'checker_a', display_name: 'Kiểm soát viên A', role: 'checker', daily_limit: 30 }, wl('checker', 7, 30));
  const hr = header({ username: 'risk_manager', display_name: 'Quản trị Rủi ro Mô hình', role: 'risk_manager', daily_limit: null }, null);
  check('05.3 Header: no role-switch dropdown left', [hm, hc, hr].every((x) => !x.includes('<select') && !x.includes('Vai trò thẩm định')));
  check('05.3 Header maker: name, role badge, "Tải duyệt hôm nay: 3 / 20 hồ sơ (trần tối đa)", logout',
    hm.includes('Thẩm định viên 01') && hm.includes('Thẩm định viên (Maker)') && /Tải duyệt hôm nay: <span[^>]*>3 \/ 20<\/span> hồ sơ \(trần tối đa\)/.test(hm) && hm.includes('Đăng xuất'));
  check('05.3 Header checker: dynamic limit 30', /7 \/ 30<\/span> hồ sơ \(trần tối đa\)/.test(hc));
  check('05.3 Header risk_manager: no daily load badge, logout present', !hr.includes('Tải duyệt hôm nay') && hr.includes('Đăng xuất') && hr.includes('Quản trị Rủi ro Mô hình'));
  const TABS = ['Tổng quan', 'Phân tích danh mục', 'Hồ sơ lịch sử', 'Đối chiếu mô hình', 'Theo dõi độ ổn định', 'Phân tích mạng tín dụng'];
  const side = (role) => renderToStaticMarkup(h(Sidebar, { currentView: 'overview', onViewChange: noop, collapsed: false, onToggleCollapse: noop, ...(role ? { role } : {}) }));
  check('05.3 Sidebar default (rendered alone) = risk_manager: all 6 tabs', TABS.every((t) => side().includes(t)));
  for (const role of ['maker', 'checker']) {
    const html = side(role);
    check(`05.3 Sidebar ${role}: only the 3 workflow tabs`, TABS.slice(0, 3).every((t) => html.includes(t)) && TABS.slice(3).every((t) => !html.includes(t)));
  }
  const pal = (role) => renderToStaticMarkup(h(CommandPaletteModal, { isOpen: true, onClose: noop, onNavigate: noop, onSelectCaseId: noop, onSearchInQueue: noop, theme: 'smoke', onToggleTheme: noop, role }));
  check('05.3 Command palette hides research / comparator / monitoring for a maker', !/Phân tích mạng tín dụng|Đối chiếu mô hình|Theo dõi mức thay đổi/.test(pal('maker')) && pal('risk_manager').includes('Phân tích mạng tín dụng'));
  const mob = renderToStaticMarkup(h(MobileBottomNav, { currentView: 'overview', onViewChange: noop, onOpenCommandPalette: noop, theme: 'smoke', onToggleTheme: noop, role: 'checker' }));
  check('05.3 Mobile nav hides "So sánh" for a checker', !mob.includes('So sánh') && mob.includes('Hồ sơ'));
  check('05.3 navigating to a forbidden tab falls back to overview', S.allowedView('maker', 'research_lab') === 'overview' && S.allowedView('checker', 'comparator') === 'overview'
    && S.allowedView('risk_manager', 'research_lab') === 'research_lab' && S.allowedView('maker', 'queue') === 'queue');
  const modalSrc = src('components/CaseDetailModal.tsx');
  check('05.3 CaseDetailModal: no X-Checker-Token / analyst id input, read-only audit banner for risk_manager',
    !/checkerToken|X-Checker-Token|placeholder="Nhập token/.test(modalSrc) && modalSrc.includes("{role === 'risk_manager' && (")
    && modalSrc.includes('Chế độ kiểm toán chỉ đọc (Tuyến 2 — SR 11-7)') && modalSrc.includes("{role === 'maker' && (") && modalSrc.includes("{role === 'checker' && isPendingApproval"));
  for (const role of ['maker', 'checker', 'risk_manager']) {
    renderToStaticMarkup(h(CaseDetailModal, { caseId: 42347, onClose: noop, onDecisionSubmitted: noop, role, staffId: role === 'checker' ? 'checker_a' : 'maker_01', workload: null }));
  }
  check('05.3 CaseDetailModal SSR renders for maker / checker / risk_manager', true);

  // ------------------------------------------------------------ AC-UI2-06 no token in web storage
  const files = [];
  const walk = (d) => readdirSync(d).forEach((f) => { const p = resolve(d, f); statSync(p).isDirectory() ? walk(p) : /\.tsx?$/.test(f) && files.push(p); });
  walk(resolve(root, 'src'));
  const allSrc = files.map((p) => readFileSync(p, 'utf8')).join('\n');
  const keys = [...allSrc.matchAll(/localStorage\.setItem\(\s*['"]([^'"]+)['"]/g)].map((m) => m[1]);
  check('06 frontend/src never touches sessionStorage, document.cookie or a token in localStorage',
    !/sessionStorage\s*[.[]/.test(allSrc) && !/document\.cookie/.test(allSrc) && !/(local|session)Storage\.setItem\([^)]*[Tt]oken/.test(allSrc)
    && keys.every((k) => ['verdelo_theme', 'verdelo_glass_opacity'].includes(k)), JSON.stringify(keys));
  check('06 the API client sends the HttpOnly cookie (credentials same-origin) and never reads an access token',
    src('api.ts').includes("credentials: 'same-origin'") && !/access_token|Authorization/.test(src('api.ts')));
  check('06 rendering the app writes no identity / token to web storage', writes.every(([store, k]) => store === 'localStorage' && ['verdelo_theme', 'verdelo_glass_opacity'].includes(k)), JSON.stringify(writes));
} catch (err) {
  console.log(`FAIL unexpected exception: ${err?.stack || err}`);
  failures++;
} finally {
  await vite.close();
}
console.log(failures ? `\n${failures} of ${total} check(s) FAILED` : `\nALL ${total} CHECKS PASS`);
process.exit(failures ? 1 : 0);
