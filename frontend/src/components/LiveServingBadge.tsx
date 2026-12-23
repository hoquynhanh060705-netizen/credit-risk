import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React from 'react';

/** Marks numbers that come from the FastAPI serving path (serving model + Platt), as opposed to research snapshots. */
export const LiveServingBadge: React.FC<{ className?: string }> = ({ className = '' }) => (
  <span
    className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[9px] font-bold tracking-wide bg-emerald-500/20 text-emerald-300 border border-emerald-400/40 whitespace-nowrap ${className}`}
    title={`Điểm thật do API FastAPI trả về (${SERVING_MODEL_LABEL} + Platt)`}
  >
    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" aria-hidden="true" />
    Đang vận hành
  </span>
);
