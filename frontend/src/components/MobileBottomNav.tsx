import React, { useState } from 'react';
import {
  LayoutDashboard,
  Sparkles,
  Users,
  GitCompare,
  MoreHorizontal,
  Activity,
  Search,
  Sun,
  Moon,
  Network,
  X,
} from 'lucide-react';

import type { AppRole, NavView } from '../types';
import { isViewAllowed } from '../utils/staffRole';

interface MobileBottomNavProps {
  currentView: NavView;
  onViewChange: (view: NavView) => void;
  onOpenCommandPalette: () => void;
  theme: 'smoke' | 'daylight';
  onToggleTheme: () => void;
  role?: AppRole;
}

export const MobileBottomNav: React.FC<MobileBottomNavProps> = ({
  currentView,
  onViewChange,
  onOpenCommandPalette,
  theme,
  onToggleTheme,
  role = 'risk_manager',
}) => {
  const [sheetOpen, setSheetOpen] = useState(false);

  const primaryTabs = [
    { id: 'overview' as const, label: 'Tổng quan', icon: LayoutDashboard },
    { id: 'insights' as const, label: 'Phân tích', icon: Sparkles },
    { id: 'queue' as const, label: 'Hồ sơ', icon: Users },
    { id: 'comparator' as const, label: 'So sánh', icon: GitCompare },
  ].filter((t) => isViewAllowed(role, t.id));

  return (
    <>
      {/* Fixed Bottom Navigation Bar (Visible on Mobile < 768px) */}
      <nav
        aria-label="Điều hướng di động"
        className="md:hidden fixed bottom-0 left-0 right-0 z-40 h-16 px-2 bg-[#080d0b]/95 backdrop-blur-2xl border-t border-[#dcffec18] flex items-center justify-around shadow-2xl"
      >
        {primaryTabs.map((t) => {
          const Icon = t.icon;
          const isActive = currentView === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => {
                onViewChange(t.id);
                setSheetOpen(false);
              }}
              className={`flex flex-col items-center justify-center py-1 px-3 rounded-xl transition-all cursor-pointer ${
                isActive ? 'text-emerald-400 font-bold' : 'text-[#8a9d91] hover:text-[#eef4ee]'
              }`}
            >
              <Icon className="w-5 h-5" />
              <span className="text-[10px] mt-0.5">{t.label}</span>
            </button>
          );
        })}

        {/* "More" Sheet Trigger */}
        <button
          type="button"
          onClick={() => setSheetOpen(!sheetOpen)}
          className={`flex flex-col items-center justify-center py-1 px-3 rounded-xl transition-all cursor-pointer ${
            sheetOpen || currentView === 'monitoring'
              ? 'text-emerald-400 font-bold'
              : 'text-[#8a9d91] hover:text-[#eef4ee]'
          }`}
        >
          <MoreHorizontal className="w-5 h-5" />
          <span className="text-[10px] mt-0.5">Thêm</span>
        </button>
      </nav>

      {/* Fluid Bottom Sheet Drawer for Mobile Quick Actions */}
      {sheetOpen && (
        <div
          className="md:hidden fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-end animate-in fade-in duration-150"
          onClick={() => setSheetOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Menu mở rộng trên di động"
        >
          <div
            className="verdelo-glass-panel w-full rounded-t-3xl p-5 pb-8 border-t border-emerald-500/30 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Pill Handle */}
            <div className="w-10 h-1 rounded-full bg-[#8a9d91]/40 mx-auto" />

            <div className="flex items-center justify-between">
              <span className="text-sm font-bold text-[#eef4ee]">Thao tác nhanh & Phân hệ</span>
              <button
                type="button"
                onClick={() => setSheetOpen(false)}
                className="p-1.5 rounded-xl bg-[#131b17] text-[#8a9d91] hover:text-[#eef4ee]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {isViewAllowed(role, 'research_lab') && (
            <button
              type="button"
              onClick={() => {
                onViewChange('research_lab');
                setSheetOpen(false);
              }}
              className="w-full mb-2.5 p-3 rounded-2xl bg-[#131b17] border border-amber-500/30 text-left flex items-center gap-3"
            >
              <Network className="w-4 h-4 text-amber-400 shrink-0" />
              <span className="flex-1">
                <span className="block text-xs font-semibold text-[#eef4ee]">Phân tích mạng tín dụng</span>
                <span className="block text-[10px] text-[#8a9d91]">Đồ thị quan hệ hợp đồng & phân luồng</span>
              </span>
              <span className="px-2 py-0.5 rounded-full text-[9px] font-bold bg-amber-950/60 text-amber-300 border border-amber-500/30">MÔ PHỎNG</span>
            </button>
            )}

            {/* 3 Quick Action Pills matching Verdelo Mobile Sheet */}
            <div className="grid grid-cols-3 gap-2.5 text-center">
              <button
                type="button"
                onClick={() => {
                  setSheetOpen(false);
                  onOpenCommandPalette();
                }}
                className="p-3 rounded-2xl bg-[#131b17] border border-[#dcffec15] text-xs font-semibold text-[#eef4ee] flex flex-col items-center gap-1.5"
              >
                <Search className="w-4 h-4 text-emerald-400" />
                <span>Tìm nhanh</span>
              </button>

              {isViewAllowed(role, 'monitoring') && (
              <button
                type="button"
                onClick={() => {
                  onViewChange('monitoring');
                  setSheetOpen(false);
                }}
                className="p-3 rounded-2xl bg-[#131b17] border border-[#dcffec15] text-xs font-semibold text-[#eef4ee] flex flex-col items-center gap-1.5"
              >
                <Activity className="w-4 h-4 text-emerald-400" />
                <span>Mức thay đổi dữ liệu</span>
              </button>
              )}

              <button
                type="button"
                onClick={() => {
                  onToggleTheme();
                  setSheetOpen(false);
                }}
                className="p-3 rounded-2xl bg-[#131b17] border border-[#dcffec15] text-xs font-semibold text-[#eef4ee] flex flex-col items-center gap-1.5"
              >
                {theme === 'smoke' ? (
                  <Sun className="w-4 h-4 text-amber-400" />
                ) : (
                  <Moon className="w-4 h-4 text-emerald-400" />
                )}
                <span>{theme === 'smoke' ? 'Chế độ Sáng' : 'Chế độ Tối'}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
