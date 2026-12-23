import React, { useState } from 'react';
import { Sparkles, ChevronLeft, ChevronRight, ArrowRight } from 'lucide-react';
import type { NoticedInsight } from '../types';

interface NoticedCarouselProps {
  insights: NoticedInsight[];
  onNavigate: (view: 'queue' | 'comparator' | 'monitoring' | 'overview') => void;
}

export const NoticedCarousel: React.FC<NoticedCarouselProps> = ({ insights, onNavigate }) => {
  const [currentIndex, setCurrentIndex] = useState(0);

  if (!insights || insights.length === 0) return null;

  const current = insights[currentIndex];

  const handlePrev = () => {
    setCurrentIndex((prev) => (prev === 0 ? insights.length - 1 : prev - 1));
  };

  const handleNext = () => {
    setCurrentIndex((prev) => (prev === insights.length - 1 ? 0 : prev + 1));
  };

  const getBadgeStyle = (color: string) => {
    switch (color) {
      case 'emerald':
        return 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40';
      case 'amber':
        return 'bg-amber-500/20 text-amber-300 border-amber-500/40';
      case 'blue':
        return 'bg-sky-500/20 text-sky-300 border-sky-500/40';
      default:
        return 'bg-purple-500/20 text-purple-300 border-purple-500/40';
    }
  };

  return (
    <div className="rounded-2xl bg-[#131b17] border border-[#dcffec15] p-5 shadow-xl relative overflow-hidden flex flex-col justify-between">
      {/* Glow background accent */}
      <div className="absolute top-0 right-0 w-48 h-48 bg-emerald-500/10 rounded-full blur-3xl pointer-events-none" />

      {/* Header */}
      <div>
        <div className="flex items-center justify-between pb-3 border-b border-[#dcffec10]">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded-lg bg-emerald-500/20 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
              <Sparkles className="w-4 h-4" />
            </div>
            <div>
              <h3 className="font-bold text-sm text-[#eef4ee]">Cảnh báo & phân tích danh mục</h3>
              <p className="text-[11px] text-[#8a9d91]">Ghi chú từ dữ liệu hồ sơ lịch sử; chỉ để tham khảo</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs font-mono text-[#8a9d91]">
              {currentIndex + 1} / {insights.length}
            </span>
            <div className="flex items-center gap-1">
              <button
                onClick={handlePrev}
                className="w-7 h-7 rounded-lg bg-[#0c1210] hover:bg-[#1a2520] border border-[#dcffec12] flex items-center justify-center text-[#d7e2da] hover:text-emerald-400 transition-colors cursor-pointer"
                title="Lùi lại"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={handleNext}
                className="w-7 h-7 rounded-lg bg-[#0c1210] hover:bg-[#1a2520] border border-[#dcffec12] flex items-center justify-center text-[#d7e2da] hover:text-emerald-400 transition-colors cursor-pointer"
                title="Tiếp theo"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>

        {/* Card Content */}
        <div className="py-4 space-y-3 min-h-[140px]">
          <div className="flex items-center gap-2">
            <span className={`px-2 py-0.5 rounded text-[10px] font-bold border uppercase tracking-wider ${getBadgeStyle(current.category_color)}`}>
              {current.category}
            </span>
          </div>

          <h4 className="text-base font-extrabold text-[#eef4ee] leading-snug">
            {current.headline}
          </h4>

          <div className="p-3 rounded-xl bg-[#0c1210] border border-[#dcffec08] text-xs text-[#d7e2da] space-y-1">
            <p className="font-mono text-emerald-300 font-semibold">{current.context_metrics}</p>
            <p className="text-[#8a9d91] leading-relaxed">{current.detail_vi}</p>
          </div>
        </div>
      </div>

      {/* Footer Navigation & CTA */}
      <div className="pt-3 border-t border-[#dcffec10] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        {/* Step indicator pills */}
        <div className="flex items-center gap-1.5">
          {insights.map((ins, i) => (
            <button
              key={ins.id}
              onClick={() => setCurrentIndex(i)}
              className={`h-2 rounded-full transition-all cursor-pointer ${
                i === currentIndex ? 'w-6 bg-emerald-400' : 'w-2 bg-[#dcffec20] hover:bg-[#dcffec40]'
              }`}
              title={`Ghi chú ${i + 1}`}
            />
          ))}
        </div>

        <button
          onClick={() => onNavigate(current.cta_target as any)}
          className="text-xs font-bold text-emerald-400 hover:text-emerald-300 flex items-center gap-1.5 cursor-pointer self-end sm:self-auto"
        >
          <span>{current.cta_label}</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
};
