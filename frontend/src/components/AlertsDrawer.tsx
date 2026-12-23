import React, { useState, useEffect } from 'react';
import {
  Bell,
  AlertTriangle,
  AlertCircle,
  Info,
  Check,
  X,
  ArrowRight,
  ShieldAlert,
} from 'lucide-react';
import type { AlertItem } from '../types';
import { useModalFocusTrap } from '../utils/useModalFocusTrap';

interface AlertsDrawerProps {
  alerts: AlertItem[];
  onNavigate?: (view: 'overview' | 'insights' | 'queue' | 'comparator' | 'monitoring') => void;
}

export const AlertsDrawer: React.FC<AlertsDrawerProps> = ({
  alerts: initialAlerts,
  onNavigate,
}) => {
  const [isOpen, setIsOpen] = useState(false);
  const [alerts, setAlerts] = useState<AlertItem[]>(initialAlerts);
  const [activeCategory, setActiveCategory] = useState<string>('ALL');
  const focusTrapRef = useModalFocusTrap(isOpen, () => setIsOpen(false));

  const unreadCount = alerts.filter((a) => a.unread).length;

  useEffect(() => {
    setAlerts(initialAlerts);
  }, [initialAlerts]);

  const handleMarkAllRead = () => {
    setAlerts((prev) => prev.map((a) => ({ ...a, unread: false })));
  };

  const handleSelectAlert = (item: AlertItem) => {
    setAlerts((prev) =>
      prev.map((a) => (a.id === item.id ? { ...a, unread: false } : a))
    );
    if (onNavigate) {
      if (item.category === 'PSI') {
        onNavigate('monitoring');
      } else if (item.category === 'DIVERGENCE' || item.category === 'DSR') {
        onNavigate('queue');
      } else {
        onNavigate('insights');
      }
    }
    setIsOpen(false);
  };

  const getSeverityIcon = (severity: string) => {
    switch (severity) {
      case 'critical':
        return <AlertTriangle className="w-4 h-4 text-rose-400" />;
      case 'warning':
        return <AlertCircle className="w-4 h-4 text-amber-400" />;
      default:
        return <Info className="w-4 h-4 text-emerald-400" />;
    }
  };

  const categoryLabel = (category: string) => {
    switch (category) {
      case 'ALL': return 'Tất cả';
      case 'DSR': return 'Tỷ lệ trả nợ / thu nhập';
      case 'DIVERGENCE': return 'Khuyến nghị khác nhau';
      case 'PSI': return 'Thay đổi phân phối điểm';
      default: return category;
    }
  };

  const filteredAlerts = alerts.filter((a) =>
    activeCategory === 'ALL' ? true : a.category === activeCategory
  );

  return (
    <>
      {/* Bell Button */}
      <button
        onClick={() => setIsOpen(true)}
        className="relative p-2.5 rounded-xl bg-[#131b17] hover:bg-[#1a2520] border border-[#dcffec15] text-[#d7e2da] hover:text-emerald-400 transition-colors cursor-pointer"
        title="Ngăn kéo Cảnh báo Rủi ro (Alerts Drawer)"
        aria-label="Mở ngăn kéo thông báo rủi ro"
      >
        <Bell className="w-4 h-4" />
        {unreadCount > 0 && (
          <span className="absolute -top-1 -right-1 flex h-4 w-4">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
            <span className="relative inline-flex rounded-full h-4 w-4 bg-emerald-500 text-[9px] font-bold text-slate-950 items-center justify-center font-mono">
              {unreadCount}
            </span>
          </span>
        )}
      </button>

      {/* Slide-over Drawer Backdrop & Panel */}
      {isOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/65 backdrop-blur-sm flex justify-end animate-in fade-in duration-200"
          onClick={() => setIsOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Ngăn kéo thông báo rủi ro"
        >
          <div
            ref={focusTrapRef}
            tabIndex={-1}
            className="verdelo-glass-panel w-full max-w-md h-full border-l border-emerald-500/30 shadow-2xl flex flex-col justify-between p-5 focus:outline-none"
            onClick={(e) => e.stopPropagation()}
          >
            <div>
              {/* Drawer Header */}
              <div className="flex items-center justify-between pb-4 border-b border-[#dcffec15]">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-xl bg-emerald-500/20 border border-emerald-500/30 text-emerald-400">
                    <ShieldAlert className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="font-bold text-base text-[#eef4ee]">Cảnh Báo Rủi Ro Danh Mục</h3>
                      {unreadCount > 0 && (
                        <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/20 text-emerald-300 font-mono border border-emerald-500/30">
                          {unreadCount} chưa đọc
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-[#8a9d91]">
                      Thông báo từ dữ liệu hồ sơ lịch sử; chỉ để tham khảo
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => setIsOpen(false)}
                  className="p-2 rounded-xl text-[#8a9d91] hover:text-[#eef4ee] hover:bg-[#131b17] transition-colors cursor-pointer"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              {/* Filter Chips & Mark All Read */}
              <div className="flex items-center justify-between gap-2 my-3.5">
                <div className="flex items-center gap-1.5 overflow-x-auto">
                  {['ALL', 'DSR', 'DIVERGENCE', 'PSI'].map((cat) => (
                    <button
                      key={cat}
                      onClick={() => setActiveCategory(cat)}
                      className={`px-2.5 py-1 rounded-full text-[10px] font-bold font-mono transition-all cursor-pointer ${
                        activeCategory === cat
                          ? 'bg-emerald-500/25 text-emerald-300 border border-emerald-400/40'
                          : 'bg-[#131b17] text-[#8a9d91] hover:text-[#eef4ee] border border-[#dcffec10]'
                      }`}
                    >
                      {categoryLabel(cat)}
                    </button>
                  ))}
                </div>
                {unreadCount > 0 && (
                  <button
                    onClick={handleMarkAllRead}
                    className="text-[11px] text-emerald-400 hover:text-emerald-300 font-semibold flex items-center gap-1 shrink-0 cursor-pointer"
                  >
                    <Check className="w-3.5 h-3.5" /> Đã đọc hết
                  </button>
                )}
              </div>

              {/* Alert Cards List */}
              <div className="space-y-2.5 max-h-[calc(100vh-220px)] overflow-y-auto pr-1">
                {filteredAlerts.length === 0 ? (
                  <div className="py-12 text-center text-xs text-[#8a9d91]">
                    Không có cảnh báo nào trong phân mục này.
                  </div>
                ) : (
                  filteredAlerts.map((item) => (
                    <div
                      key={item.id}
                      onClick={() => handleSelectAlert(item)}
                      className={`p-4 rounded-2xl border transition-all cursor-pointer group ${
                        item.unread
                          ? 'bg-[#131b17]/90 border-emerald-500/30 hover:border-emerald-400'
                          : 'bg-[#0c1210]/60 border-[#dcffec10] hover:border-[#dcffec25]'
                      }`}
                    >
                      <div className="flex items-start gap-3">
                        <div className="p-2 rounded-xl bg-[#0c1210] border border-[#dcffec12] shrink-0 mt-0.5">
                          {getSeverityIcon(item.severity)}
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[10px] font-mono font-bold uppercase tracking-wider text-emerald-400">
                              {categoryLabel(item.category)}
                            </span>
                            <span className="text-[10px] text-[#8a9d91] font-mono">
                              {item.timestamp}
                            </span>
                          </div>
                          <h5 className="text-xs font-bold text-[#eef4ee] mt-0.5 group-hover:text-emerald-300 transition-colors">
                            {item.title}
                          </h5>
                          <p className="text-[11px] text-[#8a9d91] mt-1 leading-relaxed">
                            {item.description}
                          </p>
                          <div className="mt-2.5 flex items-center justify-between">
                            <span className="text-[11px] font-semibold text-emerald-400 flex items-center gap-1 group-hover:translate-x-0.5 transition-transform">
                              Kiểm tra trong hệ thống <ArrowRight className="w-3 h-3" />
                            </span>
                            {item.unread && (
                              <span className="w-2 h-2 rounded-full bg-emerald-400 shadow-sm shadow-emerald-400/80" />
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>

            {/* Drawer Footer */}
            <div className="pt-3 border-t border-[#dcffec12] flex items-center justify-between text-[11px] text-[#8a9d91] font-mono">
              <span>Chỉ số tham khảo nội bộ</span>
              <span className="text-emerald-400">Chưa xác minh đầy đủ dữ liệu tại thời điểm xét hồ sơ</span>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
