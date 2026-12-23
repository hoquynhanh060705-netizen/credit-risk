// AC12 (SPEC-DI02-DECISION-PACKAGE-V1 Rev 1): SSR / source QA of the DI-02 UI on fixtures (no API, no data store).
//   node scripts/qa/qa_di02_decision_package_ssr.mjs        -> exit 0 only if every check passes
import { createServer } from '../../frontend/node_modules/vite/dist/node/index.js';
import React from '../../frontend/node_modules/react/index.js';
import { renderToStaticMarkup } from '../../frontend/node_modules/react-dom/server.node.js';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { readFileSync } from 'node:fs';

const repo = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const root = resolve(repo, 'frontend');
const vite = await createServer({ root, server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
let failures = 0;
let total = 0;
const check = (name, ok, detail = '') => {
  total++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name}${!ok && detail ? ` -> ${detail}` : ''}`);
  if (!ok) failures++;
};
const src = (rel) => readFileSync(resolve(root, 'src', rel), 'utf8');
// SSR escapes quotes and separates adjacent text nodes with <!-- -->; compare against the rendered form.
const esc = (s) => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const flat = (html) => html.replace(/<!-- -->/g, '');

// ---------------------------------------------------------------------------------------------------------- fixtures
const SHA = 'abcdef0123456789'.repeat(4);
const content = (over = {}) => ({
  schema_version: 1, data_context: 'VALIDATION_HISTORICAL_REPLAY', case_id: 42, decision_id: 7, version: 2,
  supersedes_decision_id: 5, created_at: '2026-12-05T01:02:03+00:00', maker_id: 'maker_01',
  model_snapshot: { model_id: 'V5_CLEAN_PLATT', pd: 0.0826, pd_serialized: 0.0826, risk_tier: 'HIGH', recommendation: 'REVIEW_REQUIRED' },
  bundle_identity: { serving_version: 'v', candidate_id: 'c', gold_release_id: 'g', candidate_manifest_sha256: SHA, calibrator_params_sha256: SHA },
  policy_snapshot: { enforce_policy_guardrails: true, inputs_original: { credit_amount: 100000, dsr: 27.4, cba_active_overdue_max: 0, bureau_unavailable: false },
    inputs_proposed: { credit_amount: 77777, dsr: 12.5 }, triggers_original: [], triggers_proposed: [], hard_block_codes: [], requires_senior: false },
  verification: [
    { item_code: 'INCOME', status: 'VERIFIED_PASS', evidence_ref: 'SAO-KE-LUONG-03T', source: 'DOCUMENT_REF_MAKER_ENTERED', note: null, verified_by: 'maker_01', verified_at: '2026-12-05T01:02:03+00:00' },
    { item_code: 'CIC', status: 'NOT_VERIFIED', evidence_ref: null, source: null, note: null, verified_by: 'maker_01', verified_at: '2026-12-05T01:02:03+00:00' },
    { item_code: 'RESIDENCE_PHONE', status: 'DATA_UNAVAILABLE', evidence_ref: null, source: null, note: null, verified_by: 'maker_01', verified_at: '2026-12-05T01:02:03+00:00' },
    { item_code: 'FRAUD_CHECK', status: 'VERIFIED_FAIL', evidence_ref: 'BL-01', source: 'INTERNAL_RECORD', note: null, verified_by: 'maker_01', verified_at: '2026-12-05T01:02:03+00:00' },
  ],
  credit_terms: {
    original: { amount: 100000, annuity: 12594.4, income: 46000 },
    proposed: { amount: 77777, term_months: 36, annual_rate_assumed: 0.14, annuity: 2658.21, income_basis: 'x', existing_monthly_debt: null, existing_debt_source: null },
    dsr_loan_only: 5.78, dsr_total: null, dsr_scope_note: 'scope note', conditions: [], deviation_reason: null,
  },
  whatif_annex: { label: 'SIMULATION_ONLY', simulated_pd: 0.0612, simulated_tier: 'MEDIUM', simulated_score: 604, note_vi: 'annex note' },
  ...over,
});
const record = (over = {}) => ({
  decision_id: 7, case_id: 42, action: 'APPROVE', reason_code: 'LOW_DSR_STABLE_INCOME', analyst_id: 'maker_01', notes: 'ghi chú đề xuất',
  override_score: null, created_at: '2026-12-05T01:02:03+00:00', approval: null,
  package: { package_id: 3, decision_id: 7, version: 2, schema_version: 1, package_sha256: SHA, created_at: '2026-12-05T01:02:03+00:00', content: content() },
  package_status: 'OK', ...over,
});
const legacy = record({ decision_id: 5, package: null, package_status: 'LEGACY_NO_PACKAGE' });
const detail = {
  applicant: { case_id: 42, date_decision: '2020-01-04', credit_amount: 999999, annuity: 1, primary_income: 2, dsr: 88.8, applicant_age: 38, gender: null, education_level: null, housing_type: null },
  dual_score: { champion: { pd: 0.1, score: 500, risk_tier: 'HIGH', recommendation: 'REVIEW_REQUIRED' }, challenger: { pd: 0.5, score: 400, risk_tier: 'CRITICAL', recommendation: 'RECOMMEND_DECLINE' }, score_delta: 0, pd_delta: 0, recommendation_divergence: false },
  shap_explanation: { reason_codes_risk: [], reason_codes_protective: [], excluded_risk_share_pct: 0, reason_code_disclosure_vi: '' },
  decision_history: [], latest_decision: null, decision_status: 'PENDING',
};

try {
  const [{ EvidencePanel, emptyEvidence, evidenceProblem, EVIDENCE_DISCLAIMER_VI }, PT, CD, A4, { WhatIfSimulator }] = await Promise.all([
    '/src/components/EvidencePanel.tsx', '/src/components/ProposedTermsPanel.tsx', '/src/components/CheckerDiffPanel.tsx',
    '/src/components/AppraisalDossierModal.tsx', '/src/components/WhatIfSimulator.tsx',
  ].map((m) => vite.ssrLoadModule(m)));
  const h = React.createElement;
  const noop = () => {};

  // ---------------------------------------------------------------------------- CP1 evidence: no select-all, no default result
  const ev = renderToStaticMarkup(h(EvidencePanel, { items: emptyEvidence(), onChange: noop }));
  check('12.1 EvidencePanel has no "Chọn tất cả" / "Bỏ chọn tất cả"', !/Chọn tất cả|Bỏ chọn tất cả/.test(ev));
  check('12.1 CaseDetailModal source has no select-all for the official verification step',
    !/Chọn tất cả|toggleAllChecklist|verificationChecklist/.test(src('components/CaseDetailModal.tsx')));
  check('12.1 four items, each defaulting to the empty "— Chọn kết quả —" option', (ev.match(/— Chọn kết quả —/g) || []).length === 4
    && !/<option value="VERIFIED_PASS" selected/.test(ev));
  check('12.1 disclaimer: reference typed by the Maker, not validated', ev.includes(esc(EVIDENCE_DISCLAIMER_VI)));
  check('12.1 evidenceProblem: empty draft is blocked; APPROVE needs VERIFIED_PASS income',
    evidenceProblem(emptyEvidence(), 'REJECT') !== null
    && evidenceProblem(emptyEvidence().map((i) => ({ ...i, status: 'NOT_VERIFIED' })), 'APPROVE')?.includes('thu nhập')
    && evidenceProblem(emptyEvidence().map((i) => ({ ...i, status: 'NOT_VERIFIED' })), 'REJECT') === null);

  // ---------------------------------------------------------------------------- CP2 terms / DSR wording
  const terms = { amount: 50000, term_months: 24, annual_rate_assumed: 0.18, existing_monthly_debt: null, existing_debt_source: null };
  const pt = renderToStaticMarkup(h(PT.ProposedTermsPanel, { original: { amount: 100000, annuity: 5000, income: 20000 }, terms, onTermsChange: noop,
    conditions: [], onConditionsChange: noop, deviationReason: '', onDeviationReasonChange: noop }));
  check('12.2 unknown other debt shows "chưa đủ dữ liệu để kết luận tổng DSR"', pt.includes(PT.DSR_TOTAL_UNKNOWN_VI));
  check('12.2 loan-only DSR wording never says "an toàn"', !/an toàn|AN TOÀN/i.test(pt) && [10, 50, 70].every((d) => !/an toàn/i.test(PT.dsrBandLabel(d))));
  check('12.2 dsrPct keeps unknown income null (never a fake 100%)', PT.dsrPct(100, null) === null && PT.dsrPct(100, 0) === null && PT.dsrPct(20, 100) === 20);
  const wi = renderToStaticMarkup(h(WhatIfSimulator, { caseId: 42, initialAmount: 100000, initialAnnuity: 5000, initialIncome: 20000 }));
  check('12.2 What-If offers "Chưa biết" for other debt and no longer hard-codes existingDebt = 0',
    wi.includes('Chưa biết') && !/const existingDebt = 0/.test(src('components/WhatIfSimulator.tsx')));
  check('12.2 What-If status labels are scoped to DSR (no "An toàn" label)', !/DSR_STATUS_LABEL|'An toàn'/.test(src('components/WhatIfSimulator.tsx')));
  check('12.2 What-If copies into the proposal only through an explicit button', /Dùng làm phương án đề xuất/.test(src('components/WhatIfSimulator.tsx'))
    && !wi.includes('Dùng làm phương án đề xuất'));

  // ---------------------------------------------------------------------------- CP4 checker diff
  const diff = renderToStaticMarkup(h(CD.CheckerDiffPanel, { proposal: record(), history: [record(), legacy] }));
  check('12.4 Checker diff shows SHA8, version, the B4 binding note and stored values', diff.includes(SHA.slice(0, 8)) && diff.includes('v2')
    && diff.includes(CD.SHA_BINDING_NOTE_VI) && diff.includes('SAO-KE-LUONG-03T') && diff.includes('77.777'));
  check('12.4 Checker diff uses the package original (100.000), not live data (999.999)', diff.includes('100.000') && !diff.includes('999.999'));
  check('12.4 unknown statuses are shown as such, never as verified', diff.includes('Chưa kiểm tra') && diff.includes('Không có dữ liệu để kiểm tra'));
  const legacyDiff = renderToStaticMarkup(h(CD.CheckerDiffPanel, { proposal: legacy, history: [legacy] }));
  check('12.4 legacy proposal: "Đề xuất trước DI-02" and no binding note', legacyDiff.includes('Đề xuất trước DI-02') && !legacyDiff.includes(CD.SHA_BINDING_NOTE_VI));
  const bad = renderToStaticMarkup(h(CD.CheckerDiffPanel, { proposal: record({ package_status: 'INTEGRITY_MISMATCH' }), history: [] }));
  check('12.4 INTEGRITY_MISMATCH is an alert that forbids signing', bad.includes('role="alert"') && bad.includes('không được ký duyệt'));
  check('12.4 CaseDetailModal disables CONFIRM on a tampered package and sends package_sha256',
    /packageTampered/.test(src('components/CaseDetailModal.tsx')) && /package_sha256: latestDecision\.package\?\.package_sha256/.test(src('components/CaseDetailModal.tsx')));

  // ---------------------------------------------------------------------------- CP4 A4 dossier sources
  const base = { data: detail, caseId: 42, role: 'maker', onClose: noop, draftConditions: [],
    decisionProposal: { action: 'REJECT', reasonCode: 'X', analystId: 'maker_01', notes: 'nháp' } };
  const draftA4 = renderToStaticMarkup(h(A4.AppraisalDossierModal, { ...base, draftEvidence: emptyEvidence(), draftTerms: terms, history: [], initialSource: 'draft' }));
  check('12.5 A4 draft carries the watermark "BẢN NHÁP – CHƯA PHẢI QUYẾT ĐỊNH"', draftA4.includes(A4.DRAFT_WATERMARK_VI) && draftA4.includes('data-dossier-source="draft"'));
  check('12.5 A4 draft shows "Chưa chọn kết quả", never "đã kiểm tra – đạt"', draftA4.includes('Chưa chọn kết quả') && !draftA4.includes('Đã kiểm tra – đạt'));
  const decA4 = flat(renderToStaticMarkup(h(A4.AppraisalDossierModal, { ...base, draftEvidence: null, draftTerms: null, role: 'checker', history: [record(), legacy], initialSource: 'decision:7' })));
  const banner = decA4.slice(decA4.indexOf('data-dossier-source="decision"'), decA4.indexOf('</div>', decA4.indexOf('data-dossier-source="decision"')));
  check('12.5 A4 proposal #7 shows id, version, maker and SHA8', banner.includes('<strong>#7</strong>') && banner.includes('phiên bản <strong>2</strong>')
    && banner.includes('người lập <strong>maker_01</strong>') && banner.includes(`SHA <strong>${SHA.slice(0, 8)}</strong>`), banner.slice(0, 300));
  check('12.5 A4 proposal uses its package (PD 8.26%, amount 100.000), not live data (PD 50%, 999.999)',
    decA4.includes('8.26%') && decA4.includes('100.000') && !decA4.includes('50.00%') && !decA4.includes('999.999') && !decA4.includes(A4.DRAFT_WATERMARK_VI));
  const legacyA4 = renderToStaticMarkup(h(A4.AppraisalDossierModal, { ...base, draftEvidence: null, draftTerms: null, role: 'checker', history: [legacy], initialSource: 'decision:5' }));
  check('12.5 A4 legacy proposal states that no package was stored', legacyA4.includes('lập trước DI-02'));
  const annexA4 = renderToStaticMarkup(h(A4.AppraisalDossierModal, { ...base, draftEvidence: null, draftTerms: null, role: 'checker', history: [record()], initialSource: 'whatif:7' }));
  check('12.5 A4 What-If annex is labelled as a simulation', annexA4.includes(A4.WHATIF_WATERMARK_VI) && annexA4.includes('PHỤ LỤC MÔ PHỎNG (KHÔNG PHẢI QUYẾT ĐỊNH)'));

  // ---------------------------------------------------------------------------- I01 label on the overview DSR gauge
  check('12.6 "VÙNG AN TOÀN" no longer appears as a DSR label (DSRGauge.tsx)', !src('components/DSRGauge.tsx').includes('VÙNG AN TOÀN'),
    'DSRGauge.tsx is outside the DI-02 file allowlist; needs Human approval');
} catch (err) {
  failures++;
  console.log(`FAIL unexpected error -> ${err?.stack || err}`);
} finally {
  await vite.close();
}
console.log(`\n${total - failures}/${total} checks passed`);
process.exit(failures ? 1 : 0);
