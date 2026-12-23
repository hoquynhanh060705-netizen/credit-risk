import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React from 'react';
import { FlaskConical } from 'lucide-react';
import { HeteroEgoGraphViewer } from './HeteroEgoGraphViewer';
import { MakerCheckerRoutingPanel } from './MakerCheckerRoutingPanel';
import { RESEARCH_SNAPSHOT } from '../data/researchSnapshot';

/** Tab 6 "Phân tích mạng tín dụng": E08 graph + E10 routing, research data only (SIMULATION_ONLY, never live scoring, G12). */
export const ResearchLabView: React.FC = () => (
  <div className="space-y-6">
    <div>
      <h1 className="text-xl font-bold text-[#eef4ee]">Phân tích mạng tín dụng</h1>
      <p className="text-sm text-[#8a9d91]">Đồ thị quan hệ hợp đồng & phân luồng</p>
    </div>
    <div role="alert" className="rounded-xl border-2 border-amber-500/60 bg-amber-950/40 px-4 py-3 text-sm text-amber-100 flex items-start gap-3">
      <FlaskConical className="w-5 h-5 text-amber-300 shrink-0 mt-0.5" />
      <span>
        <strong>CHẾ ĐỘ MÔ PHỎNG NGHIÊN CỨU (SIMULATION_ONLY)</strong> — Không dùng cho chấm điểm trực tiếp (API phục vụ {SERVING_MODEL_LABEL}, tách biệt theo G12).
        Ngưỡng và số liệu ở đây đến từ mô hình nghiên cứu, không áp dụng cho điểm PD trong hàng đợi hồ sơ.
      </span>
    </div>
    <HeteroEgoGraphViewer cases={RESEARCH_SNAPSHOT.sampleGraphs.cases} />
    <MakerCheckerRoutingPanel routing={RESEARCH_SNAPSHOT.routing} warnings={RESEARCH_SNAPSHOT.warnings} />
  </div>
);
