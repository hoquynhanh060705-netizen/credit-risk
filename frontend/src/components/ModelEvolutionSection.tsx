import React, { useState } from 'react';
import { TrendingUp } from 'lucide-react';
import { RESEARCH_SNAPSHOT } from '../data/researchSnapshot';
import { LockboxTestPanel } from './LockboxTestPanel';
import { EconomicBenchmarkPanel } from './EconomicBenchmarkPanel';
import { SERVING_MODEL_LABEL, asPastServing } from '../utils/servingModel';

/** The one-shot Lockbox TEST block; lives here so the comparator never imports the research snapshot itself (G12 importer allowlist). */
export const LockboxTestSection: React.FC = () => <LockboxTestPanel data={RESEARCH_SNAPSHOT.lockbox_test} />;

/** SIMULATION_ONLY 4-model economic cut-off benchmark (Slice 2C); same importer rule as the Lockbox block. */
export const EconomicBenchmarkSection: React.FC = () => <EconomicBenchmarkPanel data={RESEARCH_SNAPSHOT.economic_benchmark} />;

const FAMILIES = ['Tất cả', 'GBDT', 'Deep Tabular', 'Sequence', 'Graph', 'Ensemble'] as const;
type Family = (typeof FAMILIES)[number];

// Data keeps the enum (LIVE_SERVING / POST_PROBE / RESEARCH / BASELINE); only the display is Vietnamese. Color only repeats the text.
const STATUS: Record<string, { label: string; hint?: string; bar: string; pill: string }> = {
  LIVE_SERVING: { label: 'Phục vụ trước đây', bar: '#059669', pill: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' },
  POST_PROBE: { label: 'Thử nghiệm mở rộng', hint: 'Số liệu hậu kiểm thăm dò', bar: '#d97706', pill: 'bg-amber-500/15 text-amber-300 border-amber-500/40' },
  RESEARCH: { label: 'Thử nghiệm nội bộ', bar: '#4b6358', pill: 'bg-[#1b2621] text-[#b9c8bf] border-[#dcffec20]' },
  BASELINE: { label: 'Mốc đối chứng cũ', bar: '#3a4842', pill: 'bg-[#1b2621] text-[#8a9d91] border-[#dcffec15]' },
};

const AXIS_MIN = 0.75;
const AXIS_MAX = 0.83;
const pct = (v: number) => `${Math.max(0, Math.min(100, ((v - AXIS_MIN) / (AXIS_MAX - AXIS_MIN)) * 100))}%`;

const StatusPill: React.FC<{ status: string }> = ({ status }) => (
  <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border whitespace-nowrap ${STATUS[status].pill}`} title={STATUS[status].hint}>
    {STATUS[status].label}
  </span>
);

export const ModelEvolutionSection: React.FC = () => {
  const [family, setFamily] = useState<Family>('Tất cả');
  const rows = RESEARCH_SNAPSHOT.ladder.filter((m) => family === 'Tất cả' || m.family === family);

  return (
    <section aria-labelledby="model-evolution-title" className="rounded-2xl bg-[#131b17] border border-[#dcffec12] p-5 sm:p-6 space-y-5">
      <div>
        <h2 id="model-evolution-title" className="text-base font-bold text-[#eef4ee] flex items-center gap-2">
          <TrendingUp className="w-5 h-5 text-emerald-400" /> Tiến hóa mô hình qua 6 thế hệ tiêu biểu
        </h2>
        <p className="text-xs text-[#8a9d91] mt-1 max-w-3xl leading-relaxed">
          Số liệu trên tập kiểm tra theo thời gian VALIDATION (226.794 hồ sơ, 01/2020–04/2020), đóng gói tĩnh từ các báo cáo kiểm toán đã khóa SHA-256.
          API hiện phục vụ <strong className="text-emerald-300">{SERVING_MODEL_LABEL}</strong>; các thế hệ dưới đây là kết quả nghiên cứu, không dùng để chấm điểm.
        </p>
      </div>

      {/* Main view: the 6 representative generations (each bound to one ladder id by the snapshot generator) */}
      <ol className="space-y-2" aria-label="6 thế hệ mô hình tiêu biểu">
        {RESEARCH_SNAPSHOT.generations.map((g) => (
          <li key={g.id} className="grid grid-cols-1 sm:grid-cols-[minmax(0,1fr)_13rem_auto] items-center gap-2 sm:gap-4 rounded-xl bg-[#0c1210] border border-[#dcffec0d] px-4 py-3">
            <div className="min-w-0">
              <div className="text-sm font-semibold text-[#eef4ee]">
                Thế hệ {g.generation} — {g.title}
              </div>
              <div className="text-[10px] font-mono text-[#7d9386]">mã: {g.code}</div>
              {g.stepping_stone && (
                <div className="text-[11px] text-[#8a9d91] mt-0.5">
                  Bước đệm {g.stepping_stone.id} ({STATUS[g.stepping_stone.status].label}): ROC-AUC {g.stepping_stone.roc_auc.toFixed(4)} → {g.roc_auc.toFixed(4)} ·
                  PR-AUC {g.stepping_stone.pr_auc.toFixed(4)} / {g.pr_auc.toFixed(4)}
                </div>
              )}
            </div>
            <div className="flex items-center gap-2">
              <div className="relative h-3 flex-1 rounded-sm bg-[#131b17]" aria-hidden="true">
                <div className="absolute inset-y-0 left-0 rounded-r-[4px]" style={{ width: pct(g.roc_auc), backgroundColor: STATUS[g.status].bar }} />
              </div>
              <span className="text-xs font-mono text-[#eef4ee]" title={`PR-AUC ${g.pr_auc.toFixed(4)} · LogLoss ${g.log_loss.toFixed(4)}`}>
                {g.roc_auc.toFixed(4)}
              </span>
            </div>
            <div className="flex flex-col items-start sm:items-end gap-0.5">
              <StatusPill status={g.status} />
              {STATUS[g.status].hint && <span className="text-[10px] text-amber-300/80">{STATUS[g.status].hint}</span>}
            </div>
          </li>
        ))}
      </ol>
      <p className="text-[10px] text-[#7d9386]">
        Thanh ROC-AUC bắt đầu tại {AXIS_MIN.toFixed(2)} để thấy rõ chênh lệch nhỏ giữa các thế hệ; độ dài thanh không tỷ lệ với 0.
      </p>

      {/* Appendix: all 16 experiments, closed by default */}
      <details className="rounded-xl border border-[#dcffec12] bg-[#0c1210]/50 px-4 py-3">
        <summary className="cursor-pointer text-xs font-semibold text-emerald-300 focus-ring">
          Xem phụ lục chi tiết toàn bộ {RESEARCH_SNAPSHOT.ladder.length} thí nghiệm
        </summary>
        <div className="pt-4 space-y-4">
          <div role="group" aria-label="Lọc theo họ mô hình" className="flex flex-wrap gap-2">
            {FAMILIES.map((f) => (
              <button
                key={f}
                type="button"
                aria-pressed={family === f}
                onClick={() => setFamily(f)}
                className={`px-3 py-1.5 rounded-full text-xs font-semibold border cursor-pointer focus-ring transition-colors ${
                  family === f ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/50' : 'bg-[#0c1210] text-[#b9c8bf] border-[#dcffec15] hover:border-emerald-500/30'
                }`}
              >
                {f}
              </button>
            ))}
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <caption className="sr-only">Bảng chỉ số VALIDATION của từng thí nghiệm</caption>
              <thead className="text-[#8a9d91] border-b border-[#dcffec12]">
                <tr>
                  <th className="py-2 pr-3 font-semibold">Thí nghiệm</th>
                  <th className="py-2 pr-3 font-semibold">Họ</th>
                  <th className="py-2 pr-3 font-semibold text-right">ROC-AUC</th>
                  <th className="py-2 pr-3 font-semibold text-right">PR-AUC</th>
                  <th className="py-2 pr-3 font-semibold text-right">LogLoss</th>
                  <th className="py-2 pr-3 font-semibold">Trạng thái</th>
                  <th className="py-2 font-semibold">Bài học</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#dcffec0a]">
                {rows.map((m) => (
                  <tr key={m.id}>
                    <td className="py-2 pr-3 text-[#eef4ee] font-medium">{m.label}</td>
                    <td className="py-2 pr-3 text-[#b9c8bf]">{m.family}</td>
                    <td className="py-2 pr-3 font-mono text-right text-[#eef4ee]">{m.roc_auc.toFixed(4)}</td>
                    <td className="py-2 pr-3 font-mono text-right text-[#d7e2da]">{m.pr_auc.toFixed(4)}</td>
                    <td className="py-2 pr-3 font-mono text-right text-[#d7e2da]">{m.log_loss.toFixed(4)}</td>
                    <td className="py-2 pr-3"><StatusPill status={m.status} /></td>
                    <td className="py-2 text-[#8a9d91] min-w-[16rem]">{asPastServing(m.lesson)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </section>
  );
};
