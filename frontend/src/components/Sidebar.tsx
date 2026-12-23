import { SERVING_MODEL_LABEL } from '../utils/servingModel';
import React from 'react';
import {
  LayoutDashboard,
  Users,
  GitCompare,
  Activity,
  ShieldCheck,
  ChevronLeft,
  ChevronRight,
  Sparkles,
  Network,
} from 'lucide-react';
import type { AppRole, NavView } from '../types';
import { isViewAllowed } from '../utils/staffRole';

interface SidebarProps {
  currentView: NavView;
  onViewChange: (view: NavView) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  /** Logged-in role; rendered alone (tests) it defaults to the read-only risk manager, who sees all 6 tabs. */
  role?: AppRole;
}

export const Sidebar: React.FC<SidebarProps> = ({
  currentView,
  onViewChange,
  collapsed,
  onToggleCollapse,
  role = 'risk_manager',
}) => {
  const allNavItems = [
    {
      id: 'overview' as const,
      label: 'Tổng quan',
      sublabel: 'Chỉ số hoạt động',
      icon: LayoutDashboard,
    },
    {
      id: 'insights' as const,
      label: 'Phân tích danh mục',
      sublabel: 'Nhóm rủi ro và đặc điểm hồ sơ',
      icon: Sparkles,
      badge: 'MỚI',
    },
    {
      id: 'queue' as const,
      label: 'Hồ sơ lịch sử',
      sublabel: 'Hồ sơ lịch sử để chuyên viên xem xét',
      icon: Users,
    },
    {
      id: 'comparator' as const,
      label: 'Đối chiếu mô hình',
      sublabel: `Champion A vs ${SERVING_MODEL_LABEL}`,
      icon: GitCompare,
    },
    {
      id: 'monitoring' as const,
      label: 'Theo dõi độ ổn định',
      sublabel: 'Mức thay đổi phân phối dữ liệu',
      icon: Activity,
    },
    {
      id: 'research_lab' as const,
      label: 'Phân tích mạng tín dụng',
      sublabel: 'Đồ thị quan hệ hợp đồng & phân luồng',
      icon: Network,
      badge: 'MÔ PHỎNG',
    },
  ];
  const navItems = allNavItems.filter((item) => isViewAllowed(role, item.id));

  return (
    <aside
      className={`hidden md:flex fixed top-0 left-0 bottom-0 z-40 bg-[#080d0b]/90 backdrop-blur-xl border-r border-[#dcffec12] transition-all duration-300 flex-col ${
        collapsed ? 'w-20' : 'w-64'
      }`}
    >
      {/* Brand Header */}
      <div className="h-18 px-4 flex items-center justify-between border-b border-[#dcffec10]">
        <div className="flex items-center gap-3 overflow-hidden">
          <div className="w-10 h-10 rounded-2xl bg-gradient-to-tr from-emerald-600 via-emerald-500 to-teal-400 flex items-center justify-center text-slate-950 font-black shadow-lg shadow-emerald-950/50 shrink-0">
            <ShieldCheck className="w-6 h-6 text-slate-950" />
          </div>
          {!collapsed && (
            <div className="truncate">
              <span className="font-extrabold text-sm tracking-tight text-[#eef4ee] block">
                HOME CREDIT
              </span>
              <span className="text-[10px] text-emerald-400 font-mono tracking-wider">
                HỖ TRỢ THẨM ĐỊNH TÍN DỤNG
              </span>
            </div>
          )}
        </div>
        <button
          onClick={onToggleCollapse}
          className="p-1.5 rounded-lg text-[#8a9d91] hover:text-[#eef4ee] hover:bg-[#e1ffee0d] transition-colors cursor-pointer"
          title={collapsed ? 'Mở rộng menu' : 'Thu gọn menu'}
        >
          {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>

      {/* Serving-model context: a model-risk detail, shown to risk_manager only */}
      {role === 'risk_manager' && (!collapsed ? (
        <div className="mx-4 my-3 px-3 py-2 rounded-xl bg-emerald-950/30 border border-emerald-500/20 flex items-center gap-2.5">
          <span className="relative inline-flex rounded-full h-2 w-2 bg-amber-400 shrink-0" aria-hidden="true"></span>
          <div className="min-w-0">
            <div className="text-[11px] font-semibold text-emerald-300">Mô hình đang vận hành: {SERVING_MODEL_LABEL}</div>
            <div className="text-[10px] text-emerald-400/70">Phục vụ qua API · chưa thay Mô hình Chuẩn cũ</div>
          </div>
        </div>
      ) : (
        <div className="my-3 flex justify-center">
          <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-amber-400" title={`Mô hình ${SERVING_MODEL_LABEL} đang vận hành qua API, chưa thay Mô hình Chuẩn cũ`}></span>
        </div>
      ))}

      {/* Navigation Sections */}
      <nav className="flex-1 px-3 py-2 space-y-1.5 overflow-y-auto">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = currentView === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onViewChange(item.id)}
              className={`w-full flex items-center gap-3 px-3.5 py-3 rounded-xl text-left transition-all cursor-pointer ${
                isActive
                  ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-semibold shadow-inner'
                  : 'text-[#d7e2da] hover:text-[#eef4ee] hover:bg-[#e1ffee0a]'
              }`}
              title={collapsed ? item.label : undefined}
            >
              <Icon className={`w-5 h-5 shrink-0 ${isActive ? 'text-emerald-400' : 'text-[#8a9d91]'}`} />
              {!collapsed && (
                <div className="flex-1 min-w-0 flex items-center justify-between">
                  {/* wraps instead of truncating ("Phân tích mạng tín dụng" no longer becomes "Phân tích mạng tí...") */}
                  <div className="min-w-0">
                    <div className="text-sm leading-tight break-words">{item.label}</div>
                    <div className="text-[11px] text-[#8a9d91] font-normal leading-tight">{item.sublabel}</div>
                  </div>
                  {item.badge && (
                    <span className="ml-2 shrink-0 whitespace-nowrap px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-950/60 text-emerald-300 border border-emerald-500/20">
                      {item.badge}
                    </span>
                  )}
                </div>
              )}
            </button>
          );
        })}
      </nav>

      {/* Footer Info */}
      <div className="p-3 border-t border-[#dcffec10] text-[11px] text-[#8a9d91]">
        {!collapsed ? (
          <div className="px-2 space-y-1">
            <div className="text-[#d7e2da] font-medium">Hồ sơ lịch sử để kiểm tra mô hình</div>
            <div className="text-[10px] text-[#7d9386] font-mono truncate">Chưa dùng cho quyết định vận hành</div>
          </div>
        ) : (
          <div className="text-center font-mono text-[10px] text-[#7d9386]">LS</div>
        )}
      </div>
    </aside>
  );
};
