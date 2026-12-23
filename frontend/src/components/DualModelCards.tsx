import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState } from 'react';
import {
  ShieldCheck,
  Award,
  AlertTriangle,
  Cpu,
  RotateCw,
  Eye,
  EyeOff,
  Lock,
} from 'lucide-react';
import { LiveServingBadge } from './LiveServingBadge';
import type { DualModelScore } from '../types';

interface DualModelCardsProps {
  score: DualModelScore;
}

const getTierColor = (tier: string) => {
  switch (tier) {
    case 'LOW':
      return 'text-[#8ee9b7] bg-emerald-950/60 border-emerald-500/30';
    case 'MEDIUM':
      return 'text-[#f2c770] bg-amber-950/60 border-amber-500/30';
    case 'HIGH':
      return 'text-[#f6a38e] bg-orange-950/60 border-orange-500/30';
    case 'CRITICAL':
      return 'text-rose-400 bg-rose-950/60 border-rose-500/30';
    default:
      return 'text-slate-300 bg-slate-800 border-slate-700';
  }
};

const getTierLabel = (tier: string) => {
  switch (tier) {
    case 'LOW': return 'Rủi ro thấp';
    case 'MEDIUM': return 'Rủi ro vừa';
    case 'HIGH': return 'Rủi ro cao';
    case 'CRITICAL': return 'Rủi ro rất cao';
    default: return 'Chưa rõ nhóm rủi ro';
  }
};

const getRecBadge = (rec: string) => {
  switch (rec) {
    case 'RECOMMEND_APPROVAL':
      return {
        text: 'KHUYẾN NGHỊ XEM XÉT DUYỆT',
        color: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40',
      };
    case 'REVIEW_REQUIRED':
      return {
        text: 'THẨM ĐỊNH THỦ CÔNG',
        color: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
      };
    case 'RECOMMEND_DECLINE':
      return {
        text: 'KHUYẾN NGHỊ XEM XÉT TỪ CHỐI',
        color: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
      };
    default:
      return {
        text: rec,
        color: 'bg-slate-800 text-slate-300 border-slate-700',
      };
  }
};

/** Maker / checker view: the serving model only (no Champion A comparison, no 3D flip). */
export const ServingScoreCard: React.FC<{ score: DualModelScore }> = ({ score }) => {
  const m = score.challenger;
  const rec = getRecBadge(m.recommendation);
  return (
    <section aria-label="Kết quả chấm điểm" className="rounded-2xl bg-gradient-to-br from-[#13221b] to-[#131b17] border border-emerald-500/30 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-bold text-[#eef4ee] flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-emerald-400" aria-hidden="true" /> Kết quả chấm điểm
        </h3>
        <LiveServingBadge />
      </div>
      <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div>
          <div className="text-[11px] text-[#8a9d91]">Điểm rủi ro</div>
          <div className="text-2xl font-extrabold font-mono text-[#eef4ee]">{m.score}</div>
        </div>
        <div>
          <div className="text-[11px] text-[#8a9d91]">Xác suất vỡ nợ (PD)</div>
          <div className="text-2xl font-extrabold font-mono text-[#eef4ee]">{(m.pd * 100).toFixed(2)}%</div>
        </div>
        <div>
          <div className="text-[11px] text-[#8a9d91]">Nhóm rủi ro</div>
          <span className={`inline-block mt-1 px-2 py-0.5 rounded border text-xs font-semibold ${getTierColor(m.risk_tier)}`}>{getTierLabel(m.risk_tier)}</span>
        </div>
        <div>
          <div className="text-[11px] text-[#8a9d91]">Khuyến nghị tham khảo</div>
          <span className={`inline-block mt-1 px-2 py-0.5 rounded border text-[11px] font-bold ${rec.color}`}>{rec.text}</span>
        </div>
      </div>
      <p className="mt-3 text-[11px] text-[#8a9d91]">Điểm chỉ để tham khảo; quyết định thuộc về chuyên viên.</p>
    </section>
  );
};

export const DualModelCards: React.FC<DualModelCardsProps> = ({ score }) => {
  const [flipChampion, setFlipChampion] = useState<boolean>(false);
  const [flipChallenger, setFlipChallenger] = useState<boolean>(false);
  const [maskSensitive, setMaskSensitive] = useState<boolean>(false);

  const champRec = getRecBadge(score.champion.recommendation);
  const chalRec = getRecBadge(score.challenger.recommendation);

  const calcLogOdds = (pd: number) => {
    const safePd = Math.min(Math.max(pd, 0.0001), 0.9999);
    return Math.log((1 - safePd) / safePd).toFixed(3);
  };

  return (
    <div className="space-y-4">
      {/* Top Toolbar for 3D Cards (Masking + Flip Both) */}
      <div className="flex items-center justify-between text-xs">
        <span className="text-[#8a9d91] font-mono text-[11px]">
          Thẻ so sánh hai mô hình (bấm <strong>"Lật mặt sau"</strong> để xem thông số mô hình)
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setMaskSensitive(!maskSensitive)}
            className="px-2.5 py-1 rounded-full bg-[#131b17] hover:bg-[#1b2621] border border-[#dcffec15] text-[#d7e2da] text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer"
            title="Ẩn/Hiện điểm số và xác suất vỡ nợ nhạy cảm"
          >
            {maskSensitive ? (
              <>
                <Eye className="w-3.5 h-3.5 text-emerald-400" /> Hiện điểm số
              </>
            ) : (
              <>
                <EyeOff className="w-3.5 h-3.5 text-[#8a9d91]" /> Che số nhạy cảm
              </>
            )}
          </button>
          <button
            type="button"
            onClick={() => {
              const nextState = !(flipChampion && flipChallenger);
              setFlipChampion(nextState);
              setFlipChallenger(nextState);
            }}
            className="px-2.5 py-1 rounded-full bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-300 text-[11px] font-semibold flex items-center gap-1.5 transition-colors cursor-pointer"
          >
            <RotateCw className="w-3.5 h-3.5" /> Lật cả 2 thẻ 3D
          </button>
        </div>
      </div>

      {/* Divergence Alert Banner if recommendations differ */}
      {score.recommendation_divergence && (
        <div className="p-3.5 rounded-xl bg-amber-950/40 border border-amber-500/40 flex items-center gap-3 text-amber-300 text-xs">
          <AlertTriangle className="w-5 h-5 shrink-0 text-amber-400" />
          <div className="leading-relaxed">
            <strong className="font-semibold text-amber-200">CẢNH BÁO ĐỘ LỆCH KHUYẾN NGHỊ:</strong>{' '}
            Champion A đề xuất <span className="underline font-bold">{champRec.text}</span> nhưng{' '}
            {SERVING_MODEL_LABEL} phân loại <span className="underline font-bold">{chalRec.text}</span>. Cần
            chuyên viên kiểm tra nguyên nhân từ dữ liệu hồ sơ lịch sử.
          </div>
        </div>
      )}

      {/* Two 3D Flip Bank-Card Style Displays */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* ==================== CARD 1: CHAMPION A ==================== */}
        <div className="perspective-1000 h-52">
          <div
            className={`relative w-full h-full transform-style-3d ${
              flipChampion ? 'rotate-y-180' : ''
            }`}
          >
            {/* FRONT FACE */}
            <div
              aria-hidden={flipChampion}
              className="absolute inset-0 backface-hidden overflow-hidden rounded-2xl p-5 bg-gradient-to-br from-[#121a16] via-[#101713] to-[#0a100d] border border-slate-800 shadow-xl flex flex-col justify-between"
            >
              <div className="absolute -right-6 -bottom-6 opacity-5 pointer-events-none">
                <Cpu className="w-40 h-40 text-slate-400" />
              </div>

              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <div className="w-8 h-6 rounded bg-slate-700/60 border border-slate-600 flex items-center justify-center">
                    <div className="w-4 h-3 border border-amber-400/60 rounded-xs"></div>
                  </div>
                  <span className="text-xs font-mono tracking-wider text-slate-300 uppercase font-semibold">
                    Champion A
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-slate-800 text-slate-300 border border-slate-700">
                    108 biến đầu vào · mô hình đối chứng
                  </span>
                  <button
                    type="button"
                    tabIndex={flipChampion ? -1 : 0}
                    onClick={() => setFlipChampion(true)}
                    className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 border border-slate-700 transition-colors cursor-pointer"
                    title="Lật mặt sau xem thông số kỹ thuật Champion A"
                  >
                    <RotateCw className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Scores */}
              <div className="my-2 flex items-baseline justify-between">
                <div>
                  <div className="text-[11px] text-[#8a9d91] uppercase tracking-wider">
                    Điểm nội bộ minh họa
                  </div>
                  <div className="text-3xl font-extrabold font-mono text-[#eef4ee] tracking-tight">
                    {maskSensitive ? '•••' : score.champion.score}
                    <span className="text-xs font-normal text-[#8a9d91] ml-1">/ 850</span>
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[11px] text-[#8a9d91] uppercase tracking-wider">
                    Xác suất vỡ nợ dự báo (PD)
                  </div>
                  <div className="text-xl font-bold font-mono text-slate-200">
                    {maskSensitive ? '•.••%' : `${(score.champion.pd * 100).toFixed(2)}%`}
                  </div>
                </div>
              </div>

              {/* Tier & Recommendation */}
              <div className="pt-3 border-t border-slate-800/80 flex items-center justify-between gap-2">
                <span
                  className={`px-2.5 py-1 rounded-lg text-xs font-bold border ${getTierColor(
                    score.champion.risk_tier
                  )}`}
                >
                  Nhóm: {getTierLabel(score.champion.risk_tier)}
                </span>
                <span className={`px-2.5 py-1 rounded-lg text-xs font-semibold border ${champRec.color}`}>
                  {champRec.text}
                </span>
              </div>
            </div>

            {/* BACK FACE (Rotated 180deg) */}
            <div
              aria-hidden={!flipChampion}
              className="absolute inset-0 backface-hidden rotate-y-180 overflow-hidden rounded-2xl bg-gradient-to-br from-[#0e1512] via-[#111915] to-[#080d0b] border border-slate-700 shadow-xl flex flex-col justify-between"
            >
              {/* Magnetic Stripe */}
              <div className="w-full h-8 bg-black/85 mt-3 flex items-center justify-between px-5 border-y border-slate-800">
                <span className="text-[10px] font-mono text-slate-400 tracking-widest">
                  Thông số mô hình · Champion A
                </span>
                <button
                  type="button"
                  tabIndex={!flipChampion ? -1 : 0}
                  onClick={() => setFlipChampion(false)}
                  className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-slate-200 font-mono flex items-center gap-1 cursor-pointer"
                >
                  <RotateCw className="w-3 h-3" /> Mặt trước
                </button>
              </div>

              {/* Technical Audit Specs */}
              <div className="px-5 py-2 grid grid-cols-3 gap-2 font-mono text-[11px]">
                <div className="p-2 rounded-lg bg-black/40 border border-slate-800">
                  <span className="text-[9px] text-slate-400 block" title="Log của tỷ số xác suất không vỡ nợ trên xác suất vỡ nợ">Log tỷ số xác suất</span>
                  <strong className="text-slate-200">
                    {maskSensitive ? '•••' : calcLogOdds(score.champion.pd)}
                  </strong>
                </div>
                <div className="p-2 rounded-lg bg-black/40 border border-slate-800">
                  <span className="text-[9px] text-slate-400 block">Tập kiểm tra</span>
                  <strong className="text-slate-200">Hồ sơ lịch sử</strong>
                </div>
                <div className="p-2 rounded-lg bg-black/40 border border-slate-800">
                  <span className="text-[9px] text-slate-400 block">Trạng thái mô hình</span>
                  <strong className="text-slate-200">{score.champion.provenance ? 'Bản mô hình lịch sử' : 'Chưa rõ'}</strong>
                </div>
              </div>

              {/* Footer Cutoffs */}
              <div className="px-5 pb-3.5 flex items-center justify-between text-[10px] font-mono text-slate-400 border-t border-slate-800/80 pt-2">
                <span>Khuyến nghị mô hình chỉ để chuyên viên tham khảo</span>
                <span className="flex items-center gap-1 text-slate-300">
                  <Lock className="w-3 h-3" /> Dữ liệu lịch sử
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* ==================== CARD 2: SERVING MODEL ==================== */}
        <div className="perspective-1000 h-52">
          <div
            className={`relative w-full h-full transform-style-3d ${
              flipChallenger ? 'rotate-y-180' : ''
            }`}
          >
            {/* FRONT FACE */}
            <div
              aria-hidden={flipChallenger}
              className="absolute inset-0 backface-hidden overflow-hidden rounded-2xl p-5 bg-gradient-to-br from-[#0c2419] via-[#0b1d14] to-[#07130d] border border-emerald-500/40 shadow-2xl shadow-emerald-950/50 flex flex-col justify-between"
            >
              <div className="absolute -right-6 -bottom-6 opacity-10 pointer-events-none">
                <ShieldCheck className="w-40 h-40 text-emerald-400" />
              </div>

              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <div className="w-8 h-6 rounded bg-emerald-950/80 border border-emerald-500/60 flex items-center justify-center">
                    <div className="w-4 h-3 border border-emerald-400 rounded-xs"></div>
                  </div>
                  <span className="text-xs font-mono tracking-wider text-emerald-300 uppercase font-bold">
                    {SERVING_MODEL_LABEL}
                  </span>
                  <LiveServingBadge />
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-400/40 flex items-center gap-1">
                    <Award className="w-3 h-3 text-emerald-400" /> Kiểm tra lịch sử
                  </span>
                  <button
                    type="button"
                    tabIndex={flipChallenger ? -1 : 0}
                    onClick={() => setFlipChallenger(true)}
                    className="p-1.5 rounded-lg bg-emerald-950/80 hover:bg-emerald-900 text-emerald-300 border border-emerald-500/40 transition-colors cursor-pointer"
                    title={`Lật mặt sau xem thông số kiểm toán ${SERVING_MODEL_LABEL}`}
                  >
                    <RotateCw className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Scores */}
              <div className="my-2 flex items-baseline justify-between">
                <div>
                  <div className="text-[11px] text-emerald-300/80 uppercase tracking-wider">
                    Điểm nội bộ minh họa
                  </div>
                  <div className="text-3xl font-extrabold font-mono text-emerald-300 tracking-tight flex items-baseline gap-2">
                    {maskSensitive ? '•••' : score.challenger.score}
                    <span className="text-xs font-normal text-emerald-400/70">/ 850</span>
                    {!maskSensitive && (
                      <span
                        className={`text-xs font-bold px-1.5 py-0.5 rounded ${
                          score.score_delta >= 0
                            ? 'bg-emerald-950 text-emerald-400 border border-emerald-500/30'
                            : 'bg-rose-950 text-rose-400'
                        }`}
                      >
                        {score.score_delta >= 0 ? `+${score.score_delta}` : score.score_delta}
                      </span>
                    )}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[11px] text-emerald-300/80 uppercase tracking-wider">
                    Xác suất vỡ nợ dự báo (PD)
                  </div>
                  <div className="text-xl font-bold font-mono text-emerald-200">
                    {maskSensitive ? '•.••%' : `${(score.challenger.pd * 100).toFixed(2)}%`}
                    {!maskSensitive && (
                      <span className="text-xs font-normal text-emerald-400 ml-1">
                        ({score.pd_delta <= 0 ? '' : '+'}
                        {(score.pd_delta * 100).toFixed(2)}%)
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Tier & Recommendation */}
              <div className="pt-3 border-t border-emerald-500/20 flex items-center justify-between gap-2">
                <span
                  className={`px-2.5 py-1 rounded-lg text-xs font-bold border ${getTierColor(
                    score.challenger.risk_tier
                  )}`}
                >
                  Nhóm: {getTierLabel(score.challenger.risk_tier)}
                </span>
                <span className={`px-2.5 py-1 rounded-lg text-xs font-semibold border ${chalRec.color}`}>
                  {chalRec.text}
                </span>
              </div>
            </div>

            {/* BACK FACE (Rotated 180deg) */}
            <div
              aria-hidden={!flipChallenger}
              className="absolute inset-0 backface-hidden rotate-y-180 overflow-hidden rounded-2xl bg-gradient-to-br from-[#071911] via-[#0b2217] to-[#06120c] border border-emerald-500/50 shadow-2xl flex flex-col justify-between"
            >
              {/* Magnetic Stripe */}
              <div className="w-full h-8 bg-black/85 mt-3 flex items-center justify-between px-5 border-y border-emerald-500/30">
                <span className="text-[10px] font-mono text-emerald-400 tracking-widest font-semibold">
                  Bản đặc trưng 4
                </span>
                <button
                  type="button"
                  tabIndex={!flipChallenger ? -1 : 0}
                  onClick={() => setFlipChallenger(false)}
                  className="px-2 py-0.5 rounded bg-emerald-950 hover:bg-emerald-900 text-[10px] text-emerald-300 border border-emerald-500/40 font-mono flex items-center gap-1 cursor-pointer"
                >
                  <RotateCw className="w-3 h-3" /> Mặt trước
                </button>
              </div>

              {/* Technical Audit Specs */}
              <div className="px-5 py-2 grid grid-cols-3 gap-2 font-mono text-[11px]">
                <div className="p-2 rounded-lg bg-black/45 border border-emerald-500/25">
                  <span className="text-[9px] text-emerald-400/80 block" title="Log của tỷ số xác suất không vỡ nợ trên xác suất vỡ nợ">Log tỷ số xác suất</span>
                  <strong className="text-emerald-200">
                    {maskSensitive ? '•••' : calcLogOdds(score.challenger.pd)}
                  </strong>
                </div>
                <div className="p-2 rounded-lg bg-black/45 border border-emerald-500/25">
                  <span className="text-[9px] text-emerald-400/80 block">Tập kiểm tra</span>
                  <strong className="text-emerald-300">Hồ sơ lịch sử</strong>
                </div>
                <div className="p-2 rounded-lg bg-black/45 border border-emerald-500/25">
                  <span className="text-[9px] text-emerald-400/80 block">Trạng thái mô hình</span>
                  <strong className="text-emerald-300">{score.challenger.provenance ? 'Bản mô hình lịch sử' : 'Chưa rõ'}</strong>
                </div>
              </div>

              {/* Footer Cutoffs */}
              <div className="px-5 pb-3.5 flex items-center justify-between text-[10px] font-mono text-emerald-300/80 border-t border-emerald-500/20 pt-2">
                <span>Công thức điểm nội bộ: 515.04 + 28.85 × ln(Odds)</span>
                <span className="flex items-center gap-1 text-emerald-300 font-bold">
                  <ShieldCheck className="w-3.5 h-3.5" /> Chưa xác minh đầy đủ dữ liệu tại thời điểm xét hồ sơ
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
