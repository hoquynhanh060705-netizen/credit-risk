import React, { useState, useEffect, useRef } from 'react';
import {
  Search,
  Sun,
  Moon,
  SlidersHorizontal,
  Command,
  LogOut,
} from 'lucide-react';
import type { AuthUser, BenchmarkOverview, AlertItem, StaffWorkload } from '../types';
import { getBenchmarkOverview } from '../api';
import { AlertsDrawer } from './AlertsDrawer';
import { StaffQuotaBadge } from './StaffQuotaBadge';
import { ROLE_LABEL } from '../utils/staffRole';
import { aucDeltaNote, fmtDelta } from '../utils/metricDelta';

interface HeaderProps {
  onSearchCase: (caseId: string) => void;
  searchValue: string;
  alerts?: AlertItem[];
  onOpenCommandPalette?: () => void;
  theme?: 'smoke' | 'daylight';
  onToggleTheme?: () => void;
  glassOpacity?: number;
  onChangeGlassOpacity?: (val: number) => void;
  onNavigate?: (view: 'overview' | 'insights' | 'queue' | 'comparator' | 'monitoring') => void;
  user?: AuthUser | null;
  workload?: StaffWorkload | null;
  onLogout?: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  onSearchCase,
  searchValue,
  alerts = [],
  onOpenCommandPalette,
  theme = 'smoke',
  onToggleTheme,
  glassOpacity = 62,
  onChangeGlassOpacity,
  onNavigate,
  user = null,
  workload = null,
  onLogout,
}) => {
  const [benchmark, setBenchmark] = useState<BenchmarkOverview | null>(null);
  const [showAppearance, setShowAppearance] = useState<boolean>(false);
  const appearanceRef = useRef<HTMLDivElement>(null);

  // Model AUCs are a risk-manager concern; makers / checkers work from the queue and never load the benchmark.
  const showModelStrip = user?.role === 'risk_manager';
  useEffect(() => {
    if (!showModelStrip) return;
    getBenchmarkOverview().then(setBenchmark).catch(() => setBenchmark(null));
  }, [showModelStrip]);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (appearanceRef.current && !appearanceRef.current.contains(e.target as Node)) {
        setShowAppearance(false);
      }
    };
    if (showAppearance) {
      document.addEventListener('mousedown', handleClickOutside);
    }
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [showAppearance]);

  return (
    <header className="h-18 px-4 sm:px-6 bg-[#0c1210]/80 backdrop-blur-xl border-b border-[#dcffec12] sticky top-0 z-30 flex items-center justify-between gap-3">
      {/* Search Bar & Command Palette Trigger (⌘K) */}
      <div className="flex items-center gap-2 flex-1 min-w-[12rem] max-w-md">
        <div className="relative flex-1">
          <Search className="w-4 h-4 text-[#8a9d91] absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={searchValue}
            onChange={(e) => onSearchCase(e.target.value)}
            placeholder="Tìm mã hồ sơ…"
            aria-label="Tìm mã hồ sơ (ví dụ 42347)"
            className="w-full pl-10 pr-14 py-2 rounded-xl bg-[#131b17] border border-[#dcffec15] text-sm text-[#eef4ee] placeholder-[#8a9d91] focus:outline-none focus:border-emerald-500/50 transition-colors font-mono"
          />
          {onOpenCommandPalette && (
            <button
              type="button"
              onClick={onOpenCommandPalette}
              className="absolute right-2 top-1/2 -translate-y-1/2 px-2 py-0.5 rounded-lg text-[10px] font-mono text-emerald-300 bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 flex items-center gap-1 transition-colors cursor-pointer"
              title="Mở bảng lệnh nhanh (Ctrl+K / ⌘K)"
            >
              <Command className="w-3 h-3" /> K
            </button>
          )}
        </div>
      </div>

      {/* Model Performance Pills & System Controls */}
      <div className="flex items-center gap-2.5">
        {/* Historical benchmark values from the API (risk_manager only) */}
        {showModelStrip && (
          <div className="hidden xl:flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#131b17] border border-[#dcffec12] text-xs whitespace-nowrap" title="ROC-AUC đo khả năng phân biệt rủi ro trên tập VALIDATION; kết quả chính theo cách chia dữ liệu A.">
            <span className="flex items-center gap-1.5 text-[#8a9d91]">
              <span className="w-1.5 h-1.5 rounded-full bg-slate-400" aria-hidden="true"></span>
              AUC cũ: <strong className="text-[#d7e2da] font-mono">{benchmark ? benchmark.champion_roc_auc.toFixed(4) : '—'}</strong>
            </span>
            <span className="text-[#7d9386]" aria-hidden="true">|</span>
            <span className="flex items-center gap-1.5 text-emerald-400 font-semibold">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" aria-hidden="true"></span>
              <span title={benchmark?.challenger_predictors ? `Mô hình đang vận hành, ${benchmark.challenger_predictors} biến` : 'Mô hình đang vận hành'}>AUC vận hành:</span>{' '}
              <strong className="font-mono">{benchmark ? benchmark.challenger_roc_auc.toFixed(4) : '—'}</strong>
            </span>
            {benchmark ? (
              <span className="text-[10px] px-1 rounded bg-emerald-500/20 text-emerald-300 font-mono" title={aucDeltaNote(benchmark.champion_roc_auc, benchmark.challenger_roc_auc)}>
                {fmtDelta(benchmark.auc_delta)}
              </span>
            ) : (
              <button type="button" className="text-[10px] underline cursor-pointer" onClick={() => getBenchmarkOverview().then(setBenchmark).catch(() => setBenchmark(null))}>Thử lại</button>
            )}
          </div>
        )}

        {/* Daily case load of the logged-in maker / checker (hidden for the read-only risk manager) */}
        {user && user.role !== 'risk_manager' && <StaffQuotaBadge workload={workload} className="hidden lg:inline-flex" />}

        {/* Verdelo Appearance & Theme Switcher (Smoke / Daylight + Frosted Glass Opacity) */}
        <div className="relative" ref={appearanceRef}>
          <div className="flex items-center bg-[#131b17] rounded-xl border border-[#dcffec15] p-0.5">
            {onToggleTheme && (
              <button
                type="button"
                onClick={onToggleTheme}
                className="p-2 rounded-lg text-[#d7e2da] hover:text-emerald-400 transition-colors cursor-pointer"
                title={
                  theme === 'smoke'
                    ? 'Đang dùng giao diện Smoke (Tối) — Bấm để chuyển sang Daylight (Sáng)'
                    : 'Đang dùng giao diện Daylight (Sáng) — Bấm để chuyển sang Smoke (Tối)'
                }
                aria-label="Chuyển đổi giao diện Sáng / Tối"
              >
                {theme === 'smoke' ? (
                  <Moon className="w-4 h-4 text-emerald-400" />
                ) : (
                  <Sun className="w-4 h-4 text-amber-500" />
                )}
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowAppearance(!showAppearance)}
              className="p-2 rounded-lg text-[#8a9d91] hover:text-[#eef4ee] transition-colors cursor-pointer"
              title="Tuỳ chỉnh độ mờ kính Liquid Glass (Verdelo Appearance)"
              aria-label="Tuỳ chỉnh hiệu ứng kính mờ"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
            </button>
          </div>

          {showAppearance && (
            <div className="absolute right-0 mt-2 w-72 rounded-2xl verdelo-glass-panel p-4 border border-emerald-500/30 shadow-2xl z-50 space-y-3 animate-in fade-in duration-150">
              <div className="flex items-center justify-between border-b border-[#dcffec12] pb-2">
                <span className="text-xs font-bold text-[#eef4ee]">Giao diện Liquid Glass</span>
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                  Verdelo Spec
                </span>
              </div>

              {/* Theme Segmented Control */}
              <div>
                <label className="text-[10px] font-semibold uppercase tracking-wider text-[#8a9d91] block mb-1.5">
                  Chế độ màu (Theme)
                </label>
                <div className="grid grid-cols-2 gap-1.5 bg-[#0c1210]/60 p-1 rounded-xl border border-[#dcffec12]">
                  <button
                    type="button"
                    onClick={() => theme !== 'smoke' && onToggleTheme && onToggleTheme()}
                    className={`py-1.5 px-2.5 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition-all cursor-pointer ${
                      theme === 'smoke'
                        ? 'bg-emerald-500/25 text-emerald-300 border border-emerald-500/40'
                        : 'text-[#8a9d91] hover:text-[#eef4ee]'
                    }`}
                  >
                    <Moon className="w-3.5 h-3.5" /> Smoke
                  </button>
                  <button
                    type="button"
                    onClick={() => theme !== 'daylight' && onToggleTheme && onToggleTheme()}
                    className={`py-1.5 px-2.5 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition-all cursor-pointer ${
                      theme === 'daylight'
                        ? 'bg-emerald-500/25 text-emerald-300 border border-emerald-500/40'
                        : 'text-[#8a9d91] hover:text-[#eef4ee]'
                    }`}
                  >
                    <Sun className="w-3.5 h-3.5" /> Daylight
                  </button>
                </div>
              </div>

              {/* Frosted Glass Opacity Slider */}
              {onChangeGlassOpacity && (
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-[#8a9d91]">Độ đặc mặt kính (Frosted):</span>
                    <span className="font-mono font-bold text-emerald-400">{glassOpacity}%</span>
                  </div>
                  <input
                    type="range"
                    min="30"
                    max="92"
                    step="2"
                    value={glassOpacity}
                    onChange={(e) => onChangeGlassOpacity(parseInt(e.target.value, 10))}
                    className="w-full accent-emerald-400 cursor-pointer"
                  />
                  <div className="flex justify-between text-[10px] text-[#8a9d91] font-mono mt-0.5">
                    <span>Trong suốt (30%)</span>
                    <span>Mặc định (62%)</span>
                    <span>Đặc (92%)</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Alerts Slide-Over Drawer */}
        <AlertsDrawer alerts={alerts} onNavigate={onNavigate} />

        {/* Logged-in user: name + role badge + logout (no role switching: the role comes from the login session) */}
        {user && (
          <div className="flex items-center gap-2.5 pl-2.5 border-l border-[#dcffec12]">
            <div className="hidden md:block leading-tight text-left whitespace-nowrap">
              <div className="text-xs font-semibold text-[#eef4ee]">{user.display_name}</div>
              {/* risk_manager's display name already is the role label: show it once */}
              {ROLE_LABEL[user.role] !== user.display_name && (
                <span className="inline-block mt-0.5 px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[10px] font-semibold text-emerald-300">
                  {ROLE_LABEL[user.role]}
                </span>
              )}
            </div>
            {onLogout && (
              <button
                type="button"
                onClick={onLogout}
                className="px-2.5 py-1.5 rounded-xl bg-[#131b17] border border-[#dcffec15] text-[11px] font-semibold text-[#d7e2da] hover:text-rose-300 hover:border-rose-500/40 flex items-center gap-1.5 whitespace-nowrap cursor-pointer focus-ring"
              >
                <LogOut className="w-3.5 h-3.5" aria-hidden="true" /> Đăng xuất
              </button>
            )}
          </div>
        )}
      </div>
    </header>
  );
};
