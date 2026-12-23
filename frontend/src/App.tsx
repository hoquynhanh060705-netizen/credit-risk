import React, { useState, useEffect } from 'react';
import { CheckCircle2, RotateCcw, X } from 'lucide-react';
import { Sidebar } from './components/Sidebar';
import { Header } from './components/Header';
import { OverviewView } from './components/OverviewView';
import { InsightsView } from './components/InsightsView';
import { QueueView } from './components/QueueView';
import { ComparatorView } from './components/ComparatorView';
import { MonitoringView } from './components/MonitoringView';
import { ResearchLabView } from './components/ResearchLabView';
import { CaseDetailModal } from './components/CaseDetailModal';
import { CommandPaletteModal } from './components/CommandPaletteModal';
import { MobileBottomNav } from './components/MobileBottomNav';
import { LoginView } from './components/LoginView';
import type { AuthUser, NavView, PortfolioInsightsResponse, QueueNavFilters, StaffWorkload } from './types';
import { clearClientApiCache, getMe, getPortfolioInsights, getStaffWorkload, logout } from './api';
import { allowedView } from './utils/staffRole';


export const App: React.FC = () => {
  const [currentView, setCurrentView] = useState<NavView>('overview');
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(false);
  const [selectedCaseId, setSelectedCaseId] = useState<number | null>(null);
  const [currentQueueIds, setCurrentQueueIds] = useState<number[]>([]);
  const [searchValue, setSearchValue] = useState<string>('');
  const [insightsData, setInsightsData] = useState<PortfolioInsightsResponse | null>(null);

  // Login session (HttpOnly cookie, read back through /auth/me); nothing about the user is kept in web storage.
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authChecked, setAuthChecked] = useState<boolean>(false);
  const [workload, setWorkload] = useState<StaffWorkload | null>(null);
  const [workloadTick, setWorkloadTick] = useState<number>(0);
  const [queueFilters, setQueueFilters] = useState<QueueNavFilters | undefined>(undefined); // set by a desk KPI or chart drill-down

  useEffect(() => {
    getMe()
      .then(setUser)
      .catch(() => setUser(null))
      .finally(() => setAuthChecked(true));
  }, []);

  useEffect(() => {
    if (!user || user.role === 'risk_manager') return; // read-only role: no case quota
    let alive = true;
    getStaffWorkload(user.role, user.username)
      .then((w) => { if (alive) setWorkload(w); })
      .catch(() => { if (alive) setWorkload(null); });
    return () => { alive = false; };
  }, [user, workloadTick]);

  const role = user?.role ?? 'risk_manager';
  const view = allowedView(role, currentView); // a tab outside the role falls back to the overview
  const navigate = (next: NavView) => setCurrentView(allowedView(role, next));
  // Menu navigation opens a screen fresh: a stale KPI / drill-down filter must not follow the user into the queue.
  const openFromMenu = (next: NavView) => { setQueueFilters(undefined); navigate(next); };
  const openQueue = (filters: QueueNavFilters) => { setQueueFilters(filters); navigate('queue'); };
  useEffect(() => { window.scrollTo(0, 0); }, [view]); // a new screen starts at its top, not at the old scroll offset

  const handleLogout = () => {
    logout()
      .catch(() => undefined)
      .finally(() => {
        clearClientApiCache();
        setSelectedCaseId(null);
        setCurrentView('overview');
        setInsightsData(null);
        setWorkload(null);
        setUser(null);
      });
  };

  // Verdelo Liquid Glass Theme & Opacity State
  const [theme, setTheme] = useState<'smoke' | 'daylight'>(() => {
    const saved = localStorage.getItem('verdelo_theme');
    return saved === 'daylight' ? 'daylight' : 'smoke';
  });
  const [glassOpacity, setGlassOpacity] = useState<number>(() => {
    const saved = localStorage.getItem('verdelo_glass_opacity');
    return saved ? parseInt(saved, 10) : 62;
  });

  // Command Palette (⌘K) & Action Undo Toast State
  const [isCommandPaletteOpen, setIsCommandPaletteOpen] = useState<boolean>(false);
  const [recentDecisionToast, setRecentDecisionToast] = useState<{
    caseId: number;
    timestamp: string;
  } | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('verdelo_theme', theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.style.setProperty('--glass-alpha', (glassOpacity / 100).toFixed(2));
    localStorage.setItem('verdelo_glass_opacity', String(glassOpacity));
  }, [glassOpacity]);

  useEffect(() => {
    if (user) getPortfolioInsights().then(setInsightsData).catch(() => setInsightsData(null));
  }, [user]);

  // Global hotkey: ⌘K or Ctrl+K opens Command Palette Modal
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setIsCommandPaletteOpen((prev) => !prev);
      }
      if (e.key === 'Escape' && selectedCaseId !== null && !isCommandPaletteOpen) {
        setSelectedCaseId(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [selectedCaseId, isCommandPaletteOpen]);

  const handleToggleTheme = () => {
    setTheme((prev) => (prev === 'smoke' ? 'daylight' : 'smoke'));
  };

  const handleSearchCase = (val: string) => {
    setSearchValue(val);
    if (val.trim() && view !== 'queue') {
      navigate('queue');
    }
  };

  const handleDecisionSubmitted = () => {
    if (selectedCaseId !== null) {
      setRecentDecisionToast({
        caseId: selectedCaseId,
        timestamp: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' }),
      });
    }
    getPortfolioInsights().then(setInsightsData).catch(() => setInsightsData(null));
    setWorkloadTick((t) => t + 1);
  };

  const currentCaseIndex = selectedCaseId !== null ? currentQueueIds.indexOf(selectedCaseId) : -1;
  const hasPrevCase = currentCaseIndex > 0;
  const hasNextCase = currentCaseIndex >= 0 && currentCaseIndex < currentQueueIds.length - 1;

  const handlePrevCase = () => {
    if (hasPrevCase) {
      setSelectedCaseId(currentQueueIds[currentCaseIndex - 1]);
    }
  };

  const handleNextCase = () => {
    if (hasNextCase) {
      setSelectedCaseId(currentQueueIds[currentCaseIndex + 1]);
    }
  };

  if (!authChecked) {
    return (
      <div role="status" className="min-h-screen bg-[#0c1210] text-[#8a9d91] flex items-center justify-center text-sm font-sans">
        Đang kiểm tra phiên đăng nhập...
      </div>
    );
  }
  if (!user) {
    return <LoginView onLoggedIn={(u) => { setCurrentView('overview'); setUser(u); }} />;
  }

  return (
    <div className="min-h-screen bg-[#0c1210] text-[#eef4ee] flex flex-col font-sans selection:bg-emerald-500/30 selection:text-emerald-200">
      {/* Desktop Sidebar Navigation */}
      <Sidebar
        currentView={view}
        onViewChange={openFromMenu}
        role={role}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed(!sidebarCollapsed)}
      />

      {/* Main Content Area (Responsive Padding for Desktop Sidebar & Mobile Bottom Nav) */}
      <div
        className={`flex-1 flex flex-col transition-all duration-300 ${
          sidebarCollapsed ? 'md:pl-20' : 'md:pl-64'
        }`}
      >
        {/* Sticky Command Header */}
        <Header
          searchValue={searchValue}
          onSearchCase={handleSearchCase}
          alerts={insightsData?.alerts}
          onOpenCommandPalette={() => setIsCommandPaletteOpen(true)}
          theme={theme}
          onToggleTheme={handleToggleTheme}
          glassOpacity={glassOpacity}
          onChangeGlassOpacity={setGlassOpacity}
          onNavigate={navigate}
          user={user}
          workload={user.role === 'risk_manager' ? null : workload}
          onLogout={handleLogout}
        />

        {/* View Port Content */}
        <main className="app-viewport-main flex-1 p-4 sm:p-6 pb-24 md:pb-6 max-w-7xl w-full mx-auto space-y-6">
          <div role="status" className="rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-sm text-amber-100">
            Đây là các hồ sơ lịch sử dùng để kiểm tra mô hình. Điểm và khuyến nghị chỉ giúp chuyên viên tham khảo; chưa xác minh đầy đủ thông tin có sẵn tại thời điểm xét hồ sơ. Quyết định thuộc về con người.
          </div>
          {view === 'overview' && (
            <OverviewView
              role={role}
              workload={workload}
              staffId={user.username}
              refreshTick={workloadTick}
              onSelectCase={(id) => setSelectedCaseId(id)}
              onOpenQueue={(status) => openQueue({ status })}
              onNavigate={(next) => navigate(next as NavView)}
            />
          )}

          {view === 'insights' && (
            <InsightsView
              role={role}
              onNavigate={(next) => navigate(next as NavView)}
              onDrillDown={openQueue}
              onSelectCase={(id) => setSelectedCaseId(id)}
            />
          )}

          {view === 'queue' && (
            <QueueView
              key={`${role}:${JSON.stringify(queueFilters ?? {})}`}
              role={role}
              initialFilters={queueFilters}
              staffId={user.username}
              onSelectCase={(id, queueIds) => {
                setSelectedCaseId(id);
                if (queueIds) setCurrentQueueIds(queueIds);
              }}
              externalSearch={searchValue}
            />
          )}

          {view === 'comparator' && <ComparatorView />}

          {view === 'monitoring' && <MonitoringView />}

          {view === 'research_lab' && <ResearchLabView />}
        </main>
      </div>

      {/* Mobile Bottom Navigation Bar + Fluid Quick Sheet (375x812) */}
      <MobileBottomNav
        currentView={view}
        onViewChange={openFromMenu}
        role={role}
        onOpenCommandPalette={() => setIsCommandPaletteOpen(true)}
        theme={theme}
        onToggleTheme={handleToggleTheme}
      />

      {/* Verdelo Command Palette Modal (⌘K / Ctrl+K) */}
      <CommandPaletteModal
        isOpen={isCommandPaletteOpen}
        onClose={() => setIsCommandPaletteOpen(false)}
        onNavigate={navigate}
        role={role}
        onSelectCaseId={(caseId) => setSelectedCaseId(caseId)}
        onSearchInQueue={(val) => setSearchValue(val)}
        theme={theme}
        onToggleTheme={handleToggleTheme}
      />

      {/* Case Detail, TreeSHAP & DSR Simulation Modal */}
      {selectedCaseId !== null && (
        <CaseDetailModal
          caseId={selectedCaseId}
          onClose={() => setSelectedCaseId(null)}
          onDecisionSubmitted={handleDecisionSubmitted}
          onNextCase={handleNextCase}
          onPrevCase={handlePrevCase}
          hasNextCase={hasNextCase}
          hasPrevCase={hasPrevCase}
          role={role}
          staffId={user.username}
          workload={workload}
        />
      )}

      {/* Verdelo Optimistic Action Toast with Undo/Re-open CTA */}
      {recentDecisionToast && (
        <div
          role="status"
          aria-live="polite"
          className="floating-toast-container fixed bottom-20 md:bottom-6 right-4 sm:right-6 z-50 verdelo-glass-panel px-4 py-3 rounded-2xl border border-emerald-500/40 shadow-2xl flex items-center gap-3 animate-in fade-in slide-in-from-bottom-3 duration-200"
        >
          <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          <div className="text-xs">
            <span className="font-bold text-[#eef4ee]">
              Đã lưu quyết định Hồ sơ #{recentDecisionToast.caseId}
            </span>
            <span className="text-[#8a9d91] ml-1.5 font-mono text-[10px]">
              ({recentDecisionToast.timestamp})
            </span>
          </div>
          <button
            type="button"
            onClick={() => {
              setSelectedCaseId(recentDecisionToast.caseId);
              setRecentDecisionToast(null);
            }}
            className="px-2.5 py-1 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 border border-emerald-500/30 text-[11px] font-bold flex items-center gap-1 cursor-pointer focus-ring"
          >
            <RotateCcw className="w-3 h-3" /> Xem lại / Đổi
          </button>
          <button
            type="button"
            onClick={() => setRecentDecisionToast(null)}
            className="p-1 text-[#8a9d91] hover:text-[#eef4ee] cursor-pointer focus-ring rounded"
            aria-label="Đóng thông báo"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};

export default App;
