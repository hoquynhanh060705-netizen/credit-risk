import React from 'react';
import type { RiskAnalyticsBucket } from '../types';

interface AntiFraudSignalsChartProps {
  data?: RiskAnalyticsBucket[];
}

const MIN_N = 100;

export const AntiFraudSignalsChart: React.FC<AntiFraudSignalsChartProps> = ({ data }) => {
  const signalLabel = (label: string) => {
    switch (label) {
      case 'Cảnh báo Gian lận cao (Từ chối >=2 hoặc Trùng SĐT >2)':
        return 'Từ hai hồ sơ bị từ chối hoặc một số điện thoại gắn với hơn hai người';
      case 'Cảnh báo Nhẹ (Từ chối 1 lần / Trùng SĐT = 2)':
        return 'Một hồ sơ bị từ chối hoặc một số điện thoại gắn với hai người';
      case 'Lịch sử Trễ hạn Nội bộ (DPD > 5 ngày)':
        return 'Có khoản trả chậm trên 5 ngày trong lịch sử nội bộ';
      case 'Hồ sơ Chuẩn (Không phát hiện cảnh báo)':
        return 'Không thuộc ba nhóm điều kiện nêu trên';
      default:
        return 'Nhóm tín hiệu chưa phân loại';
    }
  };

  if (!data || data.length === 0) {
    return (
      <div className="p-6 text-center text-xs text-slate-400">
        Chưa có dữ liệu tín hiệu rủi ro lịch sử (không đồng nghĩa với hồ sơ sạch)
      </div>
    );
  }
  // A rate on fewer than MIN_N cases is too noisy to be called "the highest": only groups with enough cases compete.
  const reliable = data.filter((d) => d.count >= MIN_N);
  const highestObserved = (reliable.length ? reliable : data).reduce((highest, item) =>
    item.actual_default_pct > highest.actual_default_pct ? item : highest
  );

  return (
    <div className="rounded-2xl border border-white/10 bg-slate-900/60 p-6 backdrop-blur-xl shadow-xl">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
        <div>
          <div className="flex items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-rose-500 shadow-[0_0_8px_rgba(244,63,94,0.8)]" />
            <h3 className="text-base font-semibold text-white tracking-wide">
              Tín hiệu rủi ro lịch sử và hồ sơ bị từ chối
            </h3>
            <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30">
              Tín hiệu lịch sử · kết quả quan sát
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Tỷ lệ quan sát trong các nhóm hồ sơ lịch sử dùng để kiểm tra mô hình; các tín hiệu này không xác nhận hành vi gian lận.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {data.map((item, idx) => {
          const isSmall = item.count < MIN_N;
          const isExtreme = item.actual_default_pct > 20.0;
          const isHigh = item.actual_default_pct > 6.0;

          return (
            <div
              key={idx}
              className={`p-4 rounded-xl border transition-all duration-200 ${
                isExtreme
                  ? 'border-rose-500/50 bg-rose-950/30'
                  : isHigh
                  ? 'border-amber-500/30 bg-amber-950/15'
                  : 'border-white/5 bg-slate-800/40 hover:bg-slate-800/60'
              }`}
            >
              <div className="flex items-start justify-between gap-2 mb-3">
                <div>
                  <h4
                    className={`text-sm font-semibold ${
                      isExtreme ? 'text-rose-400' : isHigh ? 'text-amber-300' : 'text-slate-200'
                    }`}
                  >
                    {signalLabel(item.bucket_label)}
                  </h4>
                  <span className="text-xs font-mono text-slate-400">
                    {item.count.toLocaleString('vi-VN')} hồ sơ ({item.count > 0 && item.percentage < 0.1 ? '< 0.1' : item.percentage}%)
                  </span>
                  {isSmall && (
                    <span className="block mt-1 text-[11px] text-amber-300">Cỡ mẫu nhỏ (n={item.count}) — độ tin cậy thấp, không dùng để so sánh nhóm.</span>
                  )}
                </div>
                <div className="text-right">
                  <span className="text-[10px] font-mono uppercase text-slate-400 block">Nợ xấu thực tế</span>
                  <span
                    className={`text-lg font-mono font-bold ${
                      isExtreme ? `text-rose-400${isSmall ? '' : ' animate-pulse'}` : isHigh ? 'text-amber-400' : 'text-emerald-400'
                    }`}
                  >
                    {item.actual_default_pct.toFixed(2)}%
                  </span>
                </div>
              </div>

              {/* Visual meter */}
              <div className="space-y-1.5 mt-2">
                <div className="h-2 rounded-full bg-slate-950 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      isExtreme
                        ? 'bg-rose-500'
                        : isHigh
                        ? 'bg-gradient-to-r from-amber-500 to-rose-500'
                        : 'bg-emerald-500'
                    }`}
                    style={{ width: `${Math.min(100, (item.actual_default_pct / 30.0) * 100)}%` }}
                  />
                </div>
                <div className="flex justify-between text-[11px] font-mono text-slate-400">
                  <span>PD Mô Hình: {item.predicted_pd_pct.toFixed(2)}%</span>
                  <span>Độ Lệch: {(item.actual_default_pct - item.predicted_pd_pct).toFixed(2)}%</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-5 p-3.5 rounded-xl border border-rose-500/20 bg-rose-500/5 text-xs text-slate-300 flex items-start gap-2.5">
        <svg className="w-4 h-4 text-rose-400 mt-0.5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
        </svg>
        <div>
          <span className="font-semibold text-rose-300">
            Nhóm có tỷ lệ quan sát cao nhất{reliable.length ? ` (chỉ xét nhóm có từ ${MIN_N} hồ sơ)` : ' (mọi nhóm đều có cỡ mẫu nhỏ)'}:
          </span>{' '}
          {signalLabel(highestObserved.bucket_label)} (n={highestObserved.count.toLocaleString('vi-VN')}) ghi nhận{' '}
          <strong className="text-rose-400 font-bold">{highestObserved.actual_default_pct.toFixed(2)}%</strong> trong nhóm hồ sơ lịch sử dùng để kiểm tra mô hình.
          Chỉ số mô tả dữ liệu lịch sử; chuyên viên cần kiểm tra từng hồ sơ trước khi quyết định.
        </div>
      </div>
    </div>
  );
};
