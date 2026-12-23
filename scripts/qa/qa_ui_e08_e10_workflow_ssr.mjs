// AC-UI-06 (SPEC-UI-E08-E10-WORKFLOW-V1.2): automated SSR / logic QA for the research tab and the Maker-Checker role switcher.
//   node scripts/qa/qa_ui_e08_e10_workflow_ssr.mjs        -> exit 0 only if every check passes
// Renders real components through Vite's SSR loader (same technique as docs/handoffs/qa_ui_clarity_r2_ssr.mjs); no browser, no API.
import { createServer } from '../../frontend/node_modules/vite/dist/node/index.js';
import React from '../../frontend/node_modules/react/index.js';
import { renderToStaticMarkup } from '../../frontend/node_modules/react-dom/server.node.js';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { readFileSync, readdirSync, statSync } from 'node:fs';

const repo = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const root = resolve(repo, 'frontend');

// Recording storage: every write is kept so we can prove the checker token is never persisted.
const writes = [];
const mem = new Map();
const recordingStore = {
  getItem: (k) => (mem.has(k) ? mem.get(k) : null),
  setItem: (k, v) => { writes.push([k, String(v)]); mem.set(k, String(v)); },
};
globalThis.localStorage = recordingStore;

const vite = await createServer({ root, server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
let failures = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${!ok && detail ? ` -> ${detail}` : ''}`);
  if (!ok) failures++;
};
const pct2 = (v) => `${(v * 100).toFixed(2)}%`;

try {
  const [{ ResearchLabView }, { MakerCheckerRoutingPanel }, { CaseDetailModal }, { Sidebar }, { MobileBottomNav }, { CommandPaletteModal }, S, { RESEARCH_SNAPSHOT: SNAP }] =
    await Promise.all([
      vite.ssrLoadModule('/src/components/ResearchLabView.tsx'),
      vite.ssrLoadModule('/src/components/MakerCheckerRoutingPanel.tsx'),
      vite.ssrLoadModule('/src/components/CaseDetailModal.tsx'),
      vite.ssrLoadModule('/src/components/Sidebar.tsx'),
      vite.ssrLoadModule('/src/components/MobileBottomNav.tsx'),
      vite.ssrLoadModule('/src/components/CommandPaletteModal.tsx'),
      vite.ssrLoadModule('/src/utils/staffRole.ts'),
      vite.ssrLoadModule('/src/data/researchSnapshot.ts'),
    ]);
  const h = React.createElement;
  const noop = () => {};

  // ---------------------------------------------------------------- AC-UI-06.1 research tab
  const lab = renderToStaticMarkup(h(ResearchLabView));
  check('06.1 banner SIMULATION_ONLY rendered', lab.includes('CHẾ ĐỘ MÔ PHỎNG NGHIÊN CỨU (SIMULATION_ONLY)') && lab.includes('API giữ nguyên V5 Clean theo G12'));
  check('06.1 score_source ens_e10_gated_lr rendered', lab.includes('score_source: ens_e10_gated_lr'));
  check('06.1 graph of case_id 42347 rendered', lab.includes('hồ sơ #42347') && SNAP.graph.case_id === 42347);
  check('06.1 graph has 10 nodes / 9 edges', SNAP.graph.nodes.length === 10 && SNAP.graph.relationships.length === 9);

  for (const type of ['HAS_PREV_APPLICATION', 'HAS_BUREAU_CONTRACT']) {
    const edges = SNAP.graph.relationships.filter((e) => e.type === type);
    const shown = S.largestRemainderPercent(edges.map((e) => e.properties.gat_attention_weight), 1);
    const sum = Math.round(shown.reduce((a, b) => a + b, 0) * 10) / 10;
    const naive = Math.round(edges.reduce((a, e) => a + Math.round(e.properties.gat_attention_weight * 1000) / 10, 0) * 10) / 10;
    check(`06.1 ${type} displayed attention sums to exactly 100.0% (naive rounding gives ${naive.toFixed(1)}%)`, sum === 100 && shown.every((p) => lab.includes(`${p.toFixed(1)}%`)));
  }
  check('06.1 branch totals printed as 100.0% twice', (lab.match(/>100\.0%</g) || []).length >= 2);
  check('06.1 largest-remainder handles a 3-way tie', JSON.stringify(S.largestRemainderPercent([1, 1, 1], 1)) === JSON.stringify([33.4, 33.3, 33.3]));

  const policy = JSON.parse(readFileSync(resolve(repo, 'models/challenger_v5/e10_routing/routing_policy_e10.json'), 'utf8'));
  const audit = JSON.parse(readFileSync(resolve(repo, 'reports/experiments/e10_skew_fix_and_routing_audit.json'), 'utf8'));
  for (const [cap, frac] of [['capacity_10pct', 0.1], ['capacity_20pct', 0.2]]) {
    const html = renderToStaticMarkup(h(MakerCheckerRoutingPanel, { routing: SNAP.routing, warnings: SNAP.warnings, initialCapacity: cap }));
    const z = policy.zones_by_capacity[cap];
    const grey = audit.h3a.ens_e10_gated_lr.rows.find((r) => r.router === 'grey_zone_pd' && r.capacity === frac);
    check(`06.1 ${cap}: 3-zone band matches routing_policy_e10.json`,
      html.includes(`PD &lt; ${pct2(z.AUTO_APPROVE.pd_lt)}`) && html.includes(`PD &gt; ${pct2(z.AUTO_REJECT.pd_gt)}`) && html.includes(`${pct2(z.MAKER_CHECKER_REVIEW.pd_ge)} – ${pct2(z.MAKER_CHECKER_REVIEW.pd_le)}`));
    check(`06.1 ${cap}: KPIs match the E10 audit (routed ${grey.routed}, wrong ${pct2(grey.wrong_decision_rate)}, AUC ${grey.auto_roc_auc.toFixed(4)})`,
      html.includes(grey.routed.toLocaleString('vi-VN')) && html.includes(pct2(grey.wrong_decision_rate)) && html.includes(grey.auto_roc_auc.toFixed(4)) && html.includes(pct2(grey.auto_approve_bad_rate)));
    check(`06.1 ${cap}: 4 routers compared`, ['Vùng xám quanh ngưỡng PD', 'Mondrian Conformal', 'Bất đồng giữa các mô hình', 'Ngẫu nhiên (đối chứng)'].every((x) => html.includes(x)));
  }
  check('06.1 policy itself is SIMULATION_ONLY / not serving-bound', policy.status === 'SIMULATION_ONLY' && policy.serving_api_bound === false && SNAP.routing.serving_api_bound === false);

  const sidebar = renderToStaticMarkup(h(Sidebar, { currentView: 'research_lab', onViewChange: noop, collapsed: false, onToggleCollapse: noop }));
  const palette = renderToStaticMarkup(h(CommandPaletteModal, { isOpen: true, onClose: noop, onNavigate: noop, onSelectCaseId: noop, onSearchInQueue: noop, theme: 'smoke', onToggleTheme: noop }));
  check('06.1 tab 6 labelled "Phân tích mạng tín dụng" in Sidebar and Command Palette',
    [sidebar, palette].every((x) => x.includes('Phân tích mạng tín dụng') && x.includes('Đồ thị quan hệ hợp đồng &amp; phân luồng')));
  const mobileSrc = readFileSync(resolve(root, 'src/components/MobileBottomNav.tsx'), 'utf8');
  check('06.1 tab 6 reachable from MobileBottomNav', mobileSrc.includes("onViewChange('research_lab')") && mobileSrc.includes('Phân tích mạng tín dụng'));
  renderToStaticMarkup(h(MobileBottomNav, { currentView: 'research_lab', onViewChange: noop, onOpenCommandPalette: noop, theme: 'smoke', onToggleTheme: noop }));
  const srcFiles = [];
  const walk = (d) => readdirSync(d).forEach((f) => { const p = resolve(d, f); statSync(p).isDirectory() ? walk(p) : /\.tsx?$/.test(f) && srcFiles.push(p); });
  walk(resolve(root, 'src'));
  const allSrc = srcFiles.map((p) => readFileSync(p, 'utf8')).join('\n');
  check('06.1 no UI text names the tab "Phòng Lab E08/E10"', !/Phòng Lab/i.test(allSrc));
  check('AC-UI-01 no "Challenger V4" left in frontend/src (case-insensitive)', !/challenger v4/i.test(allSrc));

  // ---------------------------------------------------------------- AC-UI-06.2 Maker lock
  // The RoleSwitcher / localStorage identity checks of 06.2 are superseded by scripts/qa/qa_ui_polish_auth_graph_ssr.mjs
  // (SPEC-UI-POLISH-AUTH-GRAPH-V1.1, B2: login session in an HttpOnly cookie replaces the role switcher).
  check('06.2 role worklists', S.defaultQueueStatuses('maker').join() === 'PENDING,REJECTED_BY_CHECKER' && S.defaultQueueStatuses('checker').join() === 'PENDING_APPROVAL');

  check('06.2 no source writes a token to web storage', !/(local|session)Storage\.setItem\([^)]*[Tt]oken/.test(allSrc) && !/setItem\([^)]*checkerToken/.test(allSrc));

  const cases = [
    ['PENDING_APPROVAL', { action: 'APPROVE', approval: null }, true],
    ['APPROVE', { action: 'APPROVE', approval: { verdict: 'CONFIRM' } }, true],
    ['REJECT', { action: 'REJECT', approval: { verdict: 'CONFIRM' } }, true],
    ['OVERRIDE', { action: 'OVERRIDE', approval: { verdict: 'CONFIRM' } }, true],
    ['ESCALATE', { action: 'ESCALATE', approval: { verdict: 'CONFIRM' } }, false],
    ['REJECTED_BY_CHECKER', { action: 'APPROVE', approval: { verdict: 'REJECT' } }, false],
    ['PENDING', null, false],
  ];
  check('06.2 Maker form lock: CONFIRM + APPROVE/REJECT/OVERRIDE locked, ESCALATE + CONFIRM / checker REJECT / no decision open',
    cases.every(([status, latest, locked]) => Boolean(S.makerLockReason(status, latest)) === locked));
  check('06.2 Maker form lock: spent daily quota locks the form', Boolean(S.makerLockReason('PENDING', null, true)));
  const modalSrc = readFileSync(resolve(root, 'src/components/CaseDetailModal.tsx'), 'utf8');
  check('06.2 CaseDetailModal wires the lock and hides the wrong role panel',
    modalSrc.includes('makerLockReason(visibleData?.decision_status, latestDecision, makerQuotaExceeded)') && modalSrc.includes('disabled={Boolean(lockReason)}')
    && modalSrc.includes("{role === 'maker' && (") && modalSrc.includes("{role === 'checker' && isPendingApproval && latestDecision && ("));
  for (const role of ['maker', 'checker']) {
    renderToStaticMarkup(h(CaseDetailModal, { caseId: 42347, onClose: noop, onDecisionSubmitted: noop, role, staffId: role === 'maker' ? 'maker_01' : 'checker_a', workload: null }));
  }
  check('06.2 CaseDetailModal SSR renders in both roles without a hooks-order error', true);
} catch (err) {
  console.log(`FAIL unexpected exception: ${err?.stack || err}`);
  failures++;
} finally {
  await vite.close();
}
console.log(failures ? `\n${failures} check(s) FAILED` : '\nALL CHECKS PASS');
process.exit(failures ? 1 : 0);
