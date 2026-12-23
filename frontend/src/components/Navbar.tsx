import React from 'react';
import { ShieldCheck, Activity, Database, CheckCircle2 } from 'lucide-react';

interface NavbarProps {
  activeTab: 'queue' | 'monitoring' | 'model';
  setActiveTab: (tab: 'queue' | 'monitoring' | 'model') => void;
}

export const Navbar: React.FC<NavbarProps> = ({ activeTab, setActiveTab }) => {
  return (
    <header className="bg-slate-900 border-b border-slate-800 text-white sticky top-0 z-30">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo & Brand */}
          <div className="flex items-center gap-3">
            <div className="p-2 bg-indigo-600 rounded-lg shadow-sm">
              <ShieldCheck className="w-6 h-6 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-lg tracking-tight text-white">Home Credit</span>
                <span className="text-xs font-semibold px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800">
                  XAI Copilot
                </span>
              </div>
              <p className="text-xs text-slate-400">Credit Risk Decision Support System</p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex items-center space-x-1">
            <button
              onClick={() => setActiveTab('queue')}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-md text-sm font-medium transition-colors ${
                activeTab === 'queue'
                  ? 'bg-slate-800 text-white shadow-inner'
                  : 'text-slate-300 hover:bg-slate-800/60 hover:text-white'
              }`}
            >
              <Database className="w-4 h-4 text-indigo-400" />
              Underwriting Queue
            </button>

            <button
              onClick={() => setActiveTab('monitoring')}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-md text-sm font-medium transition-colors ${
                activeTab === 'monitoring'
                  ? 'bg-slate-800 text-white shadow-inner'
                  : 'text-slate-300 hover:bg-slate-800/60 hover:text-white'
              }`}
            >
              <Activity className="w-4 h-4 text-emerald-400" />
              Stability & Drift (PSI)
            </button>

            <button
              onClick={() => setActiveTab('model')}
              className={`flex items-center gap-2 px-3.5 py-2 rounded-md text-sm font-medium transition-colors ${
                activeTab === 'model'
                  ? 'bg-slate-800 text-white shadow-inner'
                  : 'text-slate-300 hover:bg-slate-800/60 hover:text-white'
              }`}
            >
              <CheckCircle2 className="w-4 h-4 text-sky-400" />
              Champion A Specs
            </button>
          </nav>

          {/* Status Indicator */}
          <div className="hidden md:flex items-center gap-3 text-xs">
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-950/80 text-emerald-300 border border-emerald-800/60">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
              <span>Champion A (ROC-AUC 0.759)</span>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
};
