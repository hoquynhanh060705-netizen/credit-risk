import React from 'react';
import { Lock, ShieldCheck, Info, Activity } from 'lucide-react';
import { asPastServing } from '../utils/servingModel';
import type { LockboxConfirmatoryTest, LockboxTestSnapshot, MonthlyShiftPoint } from '../types';

/** One-shot Lockbox TEST result (DEC-FINAL-TEST-001). Data comes through props (from ModelEvolutionSection), never from a live view. */

const f4 = (v: number | null) => (v == null ? '—' : v.toFixed(4));
const signed = (v: number, d = 4) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(d)}`;
const pctVi = (v: number, d = 2) => `${(v * 100).toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d })}%`;
const ratioVi = (v: number) => v.toLocaleString('vi-VN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const Verdict: React.FC<{ ok: boolean }> = ({ ok }) => (
  <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border whitespace-nowrap ${
    ok ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' : 'bg-rose-500/15 text-rose-300 border-rose-500/40'}`}>
    {ok ? 'XÁC NHẬN (CONFIRMED)' : 'KHÔNG XÁC NHẬN'}
  </span>
);

const TestCard: React.FC<{ q: string; title: string; test: LockboxConfirmatoryTest; ok: boolean; children?: React.ReactNode }> = ({ q, title, test, ok, children }) => (
  <div className="rounded-xl bg-[#0c1210] border border-[#dcffec12] p-4 space-y-2">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h4 className="text-sm font-bold text-[#eef4ee]"><span className="font-mono text-emerald-300 mr-1.5">{q}</span>{title}</h4>
      <Verdict ok={ok} />
    </div>
    <dl className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
      <div><dt className="text-[#8a9d91]">ROC-AUC</dt><dd className="font-mono text-[#eef4ee]">{test.auc_a.toFixed(4)} vs {test.auc_b.toFixed(4)}</dd></div>
      <div><dt className="text-[#8a9d91]">ΔAUC</dt><dd className="font-mono text-[#eef4ee]">{signed(test.auc_diff)}</dd></div>
      <div><dt className="text-[#8a9d91]">{test.margin > 0 ? `Biên không thua kém` : 'Giả thuyết'}</dt>
        <dd className="font-mono text-[#eef4ee]">{test.margin > 0 ? `ΔAUC > −${test.margin}` : 'ΔAUC > 0'}</dd></div>
      <div><dt className="text-[#8a9d91]">p (Holm)</dt><dd className="font-mono text-[#eef4ee]">{test.p_holm.toExponential(2)}</dd></div>
    </dl>
    {children}
  </div>
);

// 12-month COVID shift chart: period bands (fill colour only repeats the text label above them) and two tracks sharing the month axis.
const BANDS: Record<string, { label: string; fill: string }> = {
  TRAIN_STOP: { label: 'TRAIN_STOP', fill: 'text-[#8a9d91]' },
  VALIDATION: { label: 'VALIDATION', fill: 'text-emerald-400' },
  BOUNDARY_VAL_TEST: { label: 'Giao', fill: 'text-amber-300' },
  LOCKBOX_TEST: { label: 'LOCKBOX TEST', fill: 'text-cyan-300' },
};
const AUC_LINES: [key: 'e08_auc' | 'v5_auc' | 'sr_auc', label: string, cls: string, dash?: string][] = [
  ['e08_auc', 'E08 Hybrid', 'text-amber-300'],
  ['v5_auc', 'V5 Clean', 'text-emerald-400'],
  ['sr_auc', 'V5-SR11-7-Clean', 'text-rose-300', '5 4'],
];
const CW = 900, CH = 380, CP = { l: 52, r: 128, t: 34, b: 30 }, GAP = 34;
const monthVi = (m: string) => `${m.slice(5)}/${m.slice(2, 4)}`;
const num = (v: number, d: number) => v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });

const CovidShiftChart: React.FC<{ months: readonly MonthlyShiftPoint[] }> = ({ months }) => {
  const slot = (CW - CP.l - CP.r) / months.length;
  const x = (i: number) => CP.l + (i + 0.5) * slot;
  const trackH = (CH - CP.t - CP.b - GAP) / 2;
  const top = CP.t, bot = CP.t + trackH + GAP;
  const drMax = Math.ceil(Math.max(...months.map((m) => m.default_rate_pct)));
  const aucs = months.flatMap((m) => [m.e08_auc, m.v5_auc, m.sr_auc]);
  const aMin = Math.floor(Math.min(...aucs) * 50) / 50, aMax = Math.ceil(Math.max(...aucs) * 50) / 50; // 0.02 steps
  const yDr = (v: number) => top + trackH * (1 - v / drMax);
  const yAuc = (v: number) => bot + trackH * (1 - (v - aMin) / (aMax - aMin));
  const line = (vals: number[], y: (v: number) => number) => vals.map((v, i) => `${i ? 'L' : 'M'}${x(i)},${y(v)}`).join(' ');
  // contiguous runs of the same band -> one label each
  const runs: { band: string; from: number; to: number }[] = [];
  months.forEach((m, i) => (runs.at(-1)?.band === m.period_band ? (runs[runs.length - 1].to = i) : runs.push({ band: m.period_band, from: i, to: i })));
  const april = months.findIndex((m) => m.period_band === 'BOUNDARY_VAL_TEST');
  const cut = CP.l + (april + 9 / 30) * slot; // VALIDATION ends 09/04, the Lockbox TEST starts 10/04
  const last = months.length - 1;
  return (
    <svg viewBox={`0 0 ${CW} ${CH}`} className="w-full h-auto" role="img"
      aria-label={`Dịch chuyển COVID-19 theo tháng ${monthVi(months[0].month)}–${monthVi(months[last].month)}: tỷ lệ vỡ nợ ${num(months[0].default_rate_pct, 2)}% → ${num(months[last].default_rate_pct, 2)}%; ROC-AUC E08 cao hơn V5 Clean ở cả 12 tháng`}>
      {runs.map((r) => (
        <g key={r.band + r.from} className={BANDS[r.band]?.fill}>
          <rect x={CP.l + r.from * slot} y={CP.t - 22} width={(r.to - r.from + 1) * slot} height={CH - CP.t - CP.b + 22} fill="currentColor" fillOpacity={r.band === 'BOUNDARY_VAL_TEST' ? 0.16 : 0.07} />
          <text x={CP.l + (r.from + (r.to - r.from + 1) / 2) * slot} y={CP.t - 9} textAnchor="middle" fontSize="10" fontWeight={700} fill="currentColor">{BANDS[r.band]?.label ?? r.band}</text>
        </g>
      ))}
      {april >= 0 && (
        <g className="text-amber-300">
          <line x1={cut} x2={cut} y1={CP.t - 22} y2={CH - CP.b} stroke="currentColor" strokeWidth={1.5} strokeDasharray="4 3" />
          <text x={cut + 4} y={bot - 8} fontSize="10" fontWeight={700} fill="currentColor">04/2020 Giao VAL–TEST</text>
        </g>
      )}
      {/* track 1: realised default rate */}
      {[0, 0.5, 1].map((t) => (
        <g key={`dr${t}`} className="text-[#8a9d91]">
          <line x1={CP.l} x2={CW - CP.r} y1={yDr(drMax * t)} y2={yDr(drMax * t)} stroke="currentColor" strokeOpacity={0.2} />
          <text x={CP.l - 6} y={yDr(drMax * t) + 3} textAnchor="end" fontSize="10" fill="currentColor">{num(drMax * t, 1)}%</text>
        </g>
      ))}
      <text x={CW - CP.r + 8} y={top + 12} fontSize="10" fontWeight={700} className="text-[#d7e2da]" fill="currentColor">Tỷ lệ vỡ nợ</text>
      <text x={CW - CP.r + 8} y={top + 26} fontSize="10" className="text-[#8a9d91]" fill="currentColor">thực tế (%)</text>
      <path d={line(months.map((m) => m.default_rate_pct), yDr)} fill="none" className="text-[#eef4ee]" stroke="currentColor" strokeWidth={2} />
      {months.map((m, i) => (
        <g key={`p${m.month}`} className="text-[#eef4ee]">
          <title>{`${monthVi(m.month)}: ${m.rows.toLocaleString('vi-VN')} hồ sơ, ${m.n_pos.toLocaleString('vi-VN')} ca vỡ nợ, tỷ lệ ${num(m.default_rate_pct, 2)}%`}</title>
          <circle cx={x(i)} cy={yDr(m.default_rate_pct)} r={i === april ? 4.5 : 3.5} fill={i === april ? 'var(--card-strong, #0c1210)' : 'currentColor'} stroke="currentColor" strokeWidth={1.5} />
          <text x={x(i)} y={yDr(m.default_rate_pct) - 8} textAnchor="middle" fontSize="10" fill="currentColor">{num(m.default_rate_pct, 2)}</text>
        </g>
      ))}
      {/* track 2: monthly ROC-AUC of the 3 models */}
      {[0, 0.5, 1].map((t) => (
        <g key={`a${t}`} className="text-[#8a9d91]">
          <line x1={CP.l} x2={CW - CP.r} y1={yAuc(aMin + (aMax - aMin) * t)} y2={yAuc(aMin + (aMax - aMin) * t)} stroke="currentColor" strokeOpacity={0.2} />
          <text x={CP.l - 6} y={yAuc(aMin + (aMax - aMin) * t) + 3} textAnchor="end" fontSize="10" fill="currentColor">{(aMin + (aMax - aMin) * t).toFixed(2)}</text>
        </g>
      ))}
      {AUC_LINES.map(([k, label, cls, dash], j) => (
        <g key={k} className={cls}>
          <path d={line(months.map((m) => m[k]), yAuc)} fill="none" stroke="currentColor" strokeWidth={2} strokeDasharray={dash} />
          {months.map((m, i) => (
            <circle key={m.month} cx={x(i)} cy={yAuc(m[k])} r={2.5} fill="currentColor"><title>{`${label} ${monthVi(m.month)}: ROC-AUC ${m[k].toFixed(4)}`}</title></circle>
          ))}
          <text x={CW - CP.r + 8} y={bot + 12 + j * 15} fontSize="10" fontWeight={700} fill="currentColor">{label} {months[last][k].toFixed(3)}</text>
        </g>
      ))}
      <text x={CW - CP.r + 8} y={bot + 12 + 3 * 15} fontSize="10" className="text-[#8a9d91]" fill="currentColor">ROC-AUC theo tháng</text>
      {months.map((m, i) => (
        <text key={`x${m.month}`} x={x(i)} y={CH - CP.b + 16} textAnchor="middle" fontSize="10" className="text-[#8a9d91]" fill="currentColor">{monthVi(m.month)}</text>
      ))}
    </svg>
  );
};

export const LockboxTestPanel: React.FC<{ data: LockboxTestSnapshot }> = ({ data }) => {
  const { confirmatory: c, q2_gate: g, shift: s, champion_a: ch } = data;
  const gateDistance = g.ci_95_low - g.margin; // how far the lower CI bound sits above the pre-registered PR-AUC margin
  return (
    <section aria-labelledby="lockbox-test-title" className="rounded-2xl bg-[#131b17] border-2 border-emerald-500/30 p-5 sm:p-6 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
        <div>
          <h2 id="lockbox-test-title" className="text-base font-bold text-[#eef4ee] flex items-center gap-2">
            <Lock className="w-5 h-5 text-emerald-400" aria-hidden="true" />
            Kết quả Kiểm chứng Độc lập Một Lần ({data.label} — {data.rows.toLocaleString('vi-VN')} hồ sơ, 04–10/2020)
          </h2>
          <p className="text-xs text-[#8a9d91] mt-1 max-w-3xl leading-relaxed">
            Tập kiểm tra cách ly ({data.date_min} → {data.date_max}, {data.n_pos.toLocaleString('vi-VN')} ca vỡ nợ) chỉ được mở nhãn đúng một lần, sau khi dự đoán mù của
            6 mô hình đã được niêm phong SHA-256 và commit. Hai giả thuyết được đăng ký trước, hiệu chỉnh Holm (m = {data.family_size}, α = {data.alpha}).
            Sau kết quả này không huấn luyện lại, không chỉnh ngưỡng, không đổi mô hình phục vụ.
          </p>
        </div>
        <span className="px-2.5 py-1 rounded-full text-[11px] font-bold bg-emerald-500/15 text-emerald-300 border border-emerald-500/40 whitespace-nowrap self-start">
          Đã khóa sổ · {data.decision}
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <TestCard q="Q1" title="E08 vượt trội V5 Clean (kiểm định cặp DeLong một phía)" test={c.Q1} ok={data.verdict.Q1_superiority_e08_vs_v5} />
        <TestCard q="Q2" title="V5-SR11-7-Clean không thua kém V5 Clean" test={c.Q2} ok={data.verdict.Q2_noninferiority_sr11_7_vs_v5}>
          <ul className="text-[11px] text-[#d7e2da] space-y-1 leading-relaxed">
            <li>
              Đơn điệu SR 11-7 trên dữ liệu TEST (không dùng nhãn): <strong className="font-mono">{g.monotonicity_violations}/{g.monotonicity_pairs.toLocaleString('vi-VN')}</strong> cặp vi phạm.
            </li>
            <li>
              ΔPR-AUC {signed(g.delta_pr_auc)}, khoảng tin cậy 95% ({g.n_boot.toLocaleString('vi-VN')} lần bootstrap) [{signed(g.ci_95_low, 5)}; {signed(g.ci_95_high, 5)}]:
              cận dưới ≥ {signed(g.margin, 3)} nên đạt cổng nghiệp vụ.
            </li>
            <li className="text-amber-200">
              Lưu ý trung thực: cả khoảng tin cậy nằm dưới 0, tức PR-AUC của SR11-7 thấp hơn V5 có ý nghĩa thống kê; nó chỉ nằm trong biên cho phép
              (cận dưới cách biên {gateDistance.toFixed(5)}).
            </li>
          </ul>
        </TestCard>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-xs text-left">
          <caption className="sr-only">ROC-AUC, PR-AUC, LogLoss trên VALIDATION và LOCKBOX TEST của 6 luồng dự đoán</caption>
          <thead className="text-[#8a9d91]">
            <tr className="border-b border-[#dcffec12]">
              <th scope="col" rowSpan={2} className="py-2 pr-3 font-semibold align-bottom">Luồng dự đoán</th>
              <th scope="colgroup" colSpan={3} className="py-1 px-2 font-semibold text-center border-l border-[#dcffec12]">VALIDATION (01–04/2020)</th>
              <th scope="colgroup" colSpan={5} className="py-1 px-2 font-semibold text-center text-emerald-300 border-l border-[#dcffec12]">LOCKBOX TEST (04–10/2020)</th>
            </tr>
            <tr className="border-b border-[#dcffec12]">
              {['ROC-AUC', 'PR-AUC', 'LogLoss'].map((h, i) => (
                <th key={`v-${h}`} scope="col" className={`py-2 px-2 font-semibold text-right ${i === 0 ? 'border-l border-[#dcffec12]' : ''}`}>{h}</th>
              ))}
              {['ROC-AUC', 'PR-AUC', 'LogLoss', 'Gini TB tuần', 'Độ dốc Theil-Sen'].map((h, i) => (
                <th key={`t-${h}`} scope="col" className={`py-2 px-2 font-semibold text-right ${i === 0 ? 'border-l border-[#dcffec12]' : ''}`}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-[#dcffec0a] text-[#d7e2da] font-mono">
            {data.streams.map((r) => (
              <tr key={r.id}>
                <th scope="row" className="py-2 pr-3 font-sans font-semibold text-[#eef4ee] whitespace-nowrap">{asPastServing(r.label)}</th>
                <td className="py-2 px-2 text-right border-l border-[#dcffec12]">{f4(r.validation.roc_auc)}</td>
                <td className="py-2 px-2 text-right">{f4(r.validation.pr_auc)}</td>
                <td className="py-2 px-2 text-right">{f4(r.validation.log_loss)}</td>
                <td className="py-2 px-2 text-right border-l border-[#dcffec12] text-[#eef4ee]">{f4(r.test.roc_auc)}</td>
                <td className="py-2 px-2 text-right">{f4(r.test.pr_auc)}</td>
                <td className="py-2 px-2 text-right">{f4(r.test.log_loss)}</td>
                <td className="py-2 px-2 text-right">{f4(r.test.mean_weekly_gini)}</td>
                <td className="py-2 px-2 text-right">{signed(r.test.theil_sen_slope, 5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2 text-[11px] text-[#8a9d91] leading-relaxed">
          Gini trung bình theo tuần và độ dốc Theil-Sen chỉ tính trên TEST theo định nghĩa đăng ký trước ({data.streams[0]?.test.n_weeks} tuần thuộc các tháng có ≥ 10.000 hồ sơ);
          báo cáo VALIDATION dùng định nghĩa tuần khác nên không đặt cạnh nhau. VALIDATION của V5-SR11-7-Clean chỉ ghi ROC-AUC (kiểm tra hợp lệ, DEC-EXP-009);
          số liệu VALIDATION của E10 là kết quả hậu kiểm thăm dò.
        </p>
      </div>

      <div className="rounded-xl bg-[#0c1210] border border-[#dcffec12] p-4">
        <h4 className="text-xs font-bold text-[#eef4ee] flex items-center gap-1.5">
          <ShieldCheck className="w-4 h-4 text-[#8a9d91]" aria-hidden="true" /> Mốc tham chiếu lịch sử: Champion A (không thuộc họ kiểm định một lần)
        </h4>
        <p className="text-[11px] text-[#8a9d91] mt-1">Đã chấm trên tập này từ trước, không bảo đảm thông tin tại thời điểm xét hồ sơ (non-PIT); chỉ để tham khảo, không so sánh thống kê.</p>
        <dl className="mt-2 grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs font-mono">
          <div><dt className="font-sans text-[#8a9d91]">VAL ROC-AUC</dt><dd className="text-[#d7e2da]">{f4(ch.validation_roc_auc)}</dd></div>
          <div><dt className="font-sans text-[#8a9d91]">VAL PR-AUC</dt><dd className="text-[#d7e2da]">{f4(ch.validation_pr_auc)}</dd></div>
          <div><dt className="font-sans text-[#8a9d91]">TEST ROC-AUC</dt><dd className="text-[#d7e2da]">{f4(ch.test_roc_auc)}</dd></div>
          <div><dt className="font-sans text-[#8a9d91]">TEST PR-AUC</dt><dd className="text-[#d7e2da]">{f4(ch.test_pr_auc)}</dd></div>
          <div><dt className="font-sans text-[#8a9d91]">TEST LogLoss</dt><dd className="text-[#d7e2da]">{f4(ch.test_log_loss)}</dd></div>
        </dl>
      </div>

      <div className="rounded-xl bg-[#0c1210] border border-[#dcffec12] p-4 space-y-3">
        <div>
          <h3 className="text-sm font-bold text-[#eef4ee] flex items-center gap-1.5">
            <Activity className="w-4 h-4 text-emerald-400" aria-hidden="true" /> Dịch chuyển COVID-19 qua 12 tháng (11/2019 → 10/2020)
          </h3>
          <p className="text-[11px] text-[#8a9d91] mt-0.5 leading-relaxed">
            Trên: tỷ lệ vỡ nợ thực tế theo tháng. Dưới: ROC-AUC theo tháng của E08 Hybrid, V5 Clean và V5-SR11-7-Clean. Rê chuột lên điểm để xem số hồ sơ.
          </p>
        </div>
        <CovidShiftChart months={data.monthly_shift} />
        <div className="overflow-x-auto">
          <table className="w-full text-[11px] font-mono text-right">
            <caption className="sr-only">Số hồ sơ, ca vỡ nợ, tỷ lệ vỡ nợ và ROC-AUC theo tháng</caption>
            <thead className="text-[#8a9d91]">
              <tr className="border-b border-[#dcffec12]">
                <th scope="col" className="py-1 pr-2 text-left font-sans font-semibold">Tháng</th>
                {data.monthly_shift.map((m) => (
                  <th key={m.month} scope="col" className={`py-1 px-1 font-semibold ${m.period_band === 'BOUNDARY_VAL_TEST' ? 'text-amber-300' : ''}`}>{monthVi(m.month)}</th>
                ))}
              </tr>
            </thead>
            <tbody className="text-[#d7e2da] divide-y divide-[#dcffec0a]">
              {([
                ['Hồ sơ', (m: MonthlyShiftPoint) => m.rows.toLocaleString('vi-VN')],
                ['Vỡ nợ', (m: MonthlyShiftPoint) => m.n_pos.toLocaleString('vi-VN')],
                ['Tỷ lệ vỡ nợ', (m: MonthlyShiftPoint) => `${num(m.default_rate_pct, 2)}%`],
                ['AUC E08', (m: MonthlyShiftPoint) => m.e08_auc.toFixed(3)],
                ['AUC V5', (m: MonthlyShiftPoint) => m.v5_auc.toFixed(3)],
                ['AUC SR11-7', (m: MonthlyShiftPoint) => m.sr_auc.toFixed(3)],
              ] as const).map(([label, cell]) => (
                <tr key={label}>
                  <th scope="row" className="py-1 pr-2 text-left font-sans font-semibold text-[#eef4ee] whitespace-nowrap">{label}</th>
                  {data.monthly_shift.map((m) => <td key={m.month} className="py-1 px-1 whitespace-nowrap">{cell(m)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-[11px] text-amber-200 leading-relaxed">{data.monthly_shift_note_vi}</p>
      </div>

      <div role="note" className="rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-xs text-amber-100 leading-relaxed flex gap-2.5">
        <Info className="w-4 h-4 text-amber-300 shrink-0 mt-0.5" aria-hidden="true" />
        <p>
          <strong>Đọc kết quả cho đúng:</strong> ROC-AUC tuyệt đối trên TEST cao hơn VALIDATION ở mọi mô hình, kể cả Champion A, do dịch chuyển giai đoạn COVID-19
          (04–10/2020): tỷ lệ vỡ nợ {pctVi(s.default_rate_validation)} → {pctVi(s.default_rate_test)}. Khoảng 1/3 mức giảm đến từ cơ cấu hồ sơ <span className="font-mono">P(X)</span> sạch hơn
          (V5: {pctVi(s.composition_pct.v5, 1)}; E08: {pctVi(s.composition_pct.e08, 1)}), khoảng 2/3 từ tỷ lệ vỡ nợ trong cùng mức điểm <span className="font-mono">P(y|X)</span> giảm
          không đều (nhóm điểm thấp và trung bình còn ×{ratioVi(s.v5_rate_ratio_d1_d6[0])}–{ratioVi(s.v5_rate_ratio_d1_d6[1])}, nhóm rủi ro cao nhất còn
          ×{ratioVi(s.v5_rate_ratio_top_decile)}). Vì vậy kết luận dựa trên kiểm định cặp Q1/Q2 trên cùng hồ sơ, không dựa trên mức tăng tuyệt đối.
        </p>
      </div>
    </section>
  );
};
