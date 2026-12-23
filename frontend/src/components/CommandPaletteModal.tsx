import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React, { useState, useEffect, useRef } from 'react';
import {
  Search,
  LayoutDashboard,
  Sparkles,
  Users,
  GitCompare,
  Activity,
  Sun,
  Moon,
  ArrowRight,
  FileSearch,
  Network,
  X,
} from 'lucide-react';
import type { AppRole, NavView } from '../types';
import { isViewAllowed } from '../utils/staffRole';
import { useModalFocusTrap } from '../utils/useModalFocusTrap';

const NAV_ACTION_VIEW: Record<string, NavView> = {
  'nav-overview': 'overview',
  'nav-insights': 'insights',
  'nav-queue': 'queue',
  'nav-comparator': 'comparator',
  'nav-monitoring': 'monitoring',
  'nav-research-lab': 'research_lab',
};

interface CommandPaletteModalProps {
  isOpen: boolean;
  onClose: () => void;
  onNavigate: (view: NavView) => void;
  onSelectCaseId: (caseId: number) => void;
  onSearchInQueue: (search: string) => void;
  theme: 'smoke' | 'daylight';
  onToggleTheme: () => void;
  role?: AppRole;
}

export const CommandPaletteModal: React.FC<CommandPaletteModalProps> = ({
  isOpen,
  onClose,
  onNavigate,
  onSelectCaseId,
  onSearchInQueue,
  theme,
  onToggleTheme,
  role = 'risk_manager',
}) => {
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const focusTrapRef = useModalFocusTrap(isOpen, onClose);

  useEffect(() => {
    if (isOpen) {
      setQuery('');
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [isOpen]);

  if (!isOpen) return null;

  const trimmed = query.trim().replace(/^#/, '');
  const numericCaseId = /^\d+$/.test(trimmed) ? parseInt(trimmed, 10) : null;

  const baseActions = [
    ...(numericCaseId
      ? [
          {
            id: `open-case-${numericCaseId}`,
            group: 'Tra cứu Hồ sơ trực tiếp',
            label: `Mở chi tiết và giải thích điểm hồ sơ #${numericCaseId}`,
            sublabel: 'Xem đặc điểm hồ sơ và thử thay đổi tỷ lệ nghĩa vụ trả nợ trên thu nhập',
            icon: FileSearch,
            action: () => {
              onSelectCaseId(numericCaseId);
              onClose();
            },
          },
          {
            id: `queue-search-${numericCaseId}`,
            group: 'Tra cứu Hồ sơ trực tiếp',
            label: `Tìm hồ sơ #${numericCaseId}`,
            sublabel: 'Mở danh sách hồ sơ và lọc theo mã',
            icon: Search,
            action: () => {
              onSearchInQueue(String(numericCaseId));
              onNavigate('queue');
              onClose();
            },
          },
        ]
      : []),
    {
      id: 'nav-overview',
      group: 'Điều hướng Phân hệ',
      label: 'Tổng quan thẩm định rủi ro',
      sublabel: 'Chỉ số từ các hồ sơ lịch sử dùng để kiểm tra mô hình',
      icon: LayoutDashboard,
      action: () => {
        onNavigate('overview');
        onClose();
      },
    },
    {
      id: 'nav-insights',
      group: 'Điều hướng Phân hệ',
      label: 'Phân tích danh mục chuyên sâu',
      sublabel: 'Nhóm rủi ro, đặc điểm hồ sơ và thay đổi phân loại',
      icon: Sparkles,
      action: () => {
        onNavigate('insights');
        onClose();
      },
    },
    {
      id: 'nav-queue',
      group: 'Điều hướng Phân hệ',
      label: 'Danh sách hồ sơ lịch sử để xem xét',
      sublabel: 'Danh sách hồ sơ lịch sử, có phân trang và tìm theo mã hồ sơ',
      icon: Users,
      action: () => {
        onNavigate('queue');
        onClose();
      },
    },
    {
      id: 'nav-comparator',
      group: 'Điều hướng Phân hệ',
      label: `Đối chiếu mô hình Champion A vs ${SERVING_MODEL_LABEL}`,
      sublabel: 'So sánh kết quả kiểm tra chính; kết quả đối chiếu bổ sung được ghi riêng',
      icon: GitCompare,
      action: () => {
        onNavigate('comparator');
        onClose();
      },
    },
    {
      id: 'nav-monitoring',
      group: 'Điều hướng Phân hệ',
      label: 'Theo dõi mức thay đổi phân phối dữ liệu',
      sublabel: 'Xem các chỉ số ổn định do API trả về cho tập phát lại lịch sử',
      icon: Activity,
      action: () => {
        onNavigate('monitoring');
        onClose();
      },
    },
    {
      id: 'nav-research-lab',
      group: 'Điều hướng Phân hệ',
      label: 'Phân tích mạng tín dụng',
      sublabel: 'Đồ thị quan hệ hợp đồng & phân luồng (MÔ PHỎNG · SIMULATION_ONLY)',
      icon: Network,
      action: () => {
        onNavigate('research_lab');
        onClose();
      },
    },
    {
      id: 'toggle-theme',
      group: 'Giao diện & Hệ thống (Verdelo Liquid Glass)',
      label:
        theme === 'smoke'
          ? 'Chuyển sang giao diện Daylight (Kính mờ Sáng)'
          : 'Chuyển sang giao diện Smoke (Kính mờ Tối)',
      sublabel: 'Đổi bảng màu Liquid Glass đạt chuẩn tương phản WCAG 2.1 AA',
      icon: theme === 'smoke' ? Sun : Moon,
      action: () => {
        onToggleTheme();
        onClose();
      },
    },
  ];

  // Navigation entries of tabs outside the logged-in role are dropped (id `nav-<view>`).
  const roleActions = baseActions.filter((item) => !item.id.startsWith('nav-') || isViewAllowed(role, NAV_ACTION_VIEW[item.id] ?? 'overview'));

  const filteredActions = roleActions.filter((item) => {
    if (!query.trim()) return true;
    const q = query.toLowerCase();
    return (
      item.label.toLowerCase().includes(q) ||
      item.sublabel.toLowerCase().includes(q) ||
      item.group.toLowerCase().includes(q)
    );
  });

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelectedIndex((prev) => (prev + 1) % Math.max(filteredActions.length, 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelectedIndex((prev) =>
        prev - 1 < 0 ? Math.max(filteredActions.length - 1, 0) : prev - 1
      );
    } else if (e.key === 'Enter' && filteredActions[selectedIndex]) {
      e.preventDefault();
      filteredActions[selectedIndex].action();
    } else if (e.key === 'Escape') {
      onClose();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-md flex items-start justify-center pt-16 sm:pt-24 p-4 animate-in fade-in duration-150"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Bảng lệnh tìm kiếm nhanh Command Palette"
    >
      <div
        ref={focusTrapRef}
        tabIndex={-1}
        className="verdelo-glass-panel w-full max-w-2xl rounded-3xl overflow-hidden border border-emerald-500/30 shadow-2xl focus:outline-none"
        onClick={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        {/* Top Search Input */}
        <div className="p-4 border-b border-[#dcffec15] flex items-center gap-3 bg-[#0c1210]/80">
          <Search className="w-5 h-5 text-emerald-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIndex(0);
            }}
            placeholder="Nhập mã hồ sơ (VD: 42347) hoặc tên chức năng, phân hệ..."
            className="w-full bg-transparent text-sm text-[#eef4ee] placeholder-[#8a9d91] focus:outline-none font-mono"
          />
          {query && (
            <button
              onClick={() => setQuery('')}
              className="p-1 rounded-lg text-[#8a9d91] hover:text-[#eef4ee] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          )}
          <span className="px-2 py-0.5 rounded-lg text-[10px] font-mono bg-[#131b17] text-[#8a9d91] border border-[#dcffec15] shrink-0">
            ESC
          </span>
        </div>

        {/* Results List */}
        <div className="max-h-96 overflow-y-auto p-2 divide-y divide-[#dcffec08]">
          {filteredActions.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#8a9d91]">
              Không tìm thấy lệnh hoặc mã hồ sơ phù hợp với "{query}".
            </div>
          ) : (
            filteredActions.map((item, idx) => {
              const Icon = item.icon;
              const isSelected = idx === selectedIndex;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={item.action}
                  onMouseEnter={() => setSelectedIndex(idx)}
                  className={`w-full p-3 rounded-2xl flex items-center justify-between gap-3 text-left transition-all cursor-pointer ${
                    isSelected
                      ? 'bg-emerald-500/20 border border-emerald-500/40 text-[#eef4ee]'
                      : 'hover:bg-[#131b17]/60 text-[#d7e2da] border border-transparent'
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div
                      className={`p-2 rounded-xl border shrink-0 ${
                        isSelected
                          ? 'bg-emerald-500/25 border-emerald-400/40 text-emerald-300'
                          : 'bg-[#0c1210] border-[#dcffec12] text-[#8a9d91]'
                      }`}
                    >
                      <Icon className="w-4 h-4" />
                    </div>
                    <div className="truncate">
                      <div className="text-[10px] font-mono uppercase tracking-wider text-emerald-400/80">
                        {item.group}
                      </div>
                      <div className="text-xs font-bold text-[#eef4ee] truncate">{item.label}</div>
                      <div className="text-[11px] text-[#8a9d91] truncate">{item.sublabel}</div>
                    </div>
                  </div>
                  <ArrowRight
                    className={`w-4 h-4 shrink-0 transition-transform ${
                      isSelected ? 'text-emerald-400 translate-x-0.5' : 'text-[#7d9386]'
                    }`}
                  />
                </button>
              );
            })
          )}
        </div>

        {/* Footer Hints */}
        <div className="px-4 py-2.5 bg-[#0c1210]/90 border-t border-[#dcffec12] flex items-center justify-between text-[11px] text-[#8a9d91] font-mono">
          <div className="flex items-center gap-3">
            <span>↑↓ Di chuyển</span>
            <span>↵ Chọn thực thi</span>
            <span>ESC Đóng</span>
          </div>
          <span className="text-emerald-400">Dữ liệu lịch sử · chỉ để tham khảo</span>
        </div>
      </div>
    </div>
  );
};
