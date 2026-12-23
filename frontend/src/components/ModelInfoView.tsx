import React, { useState, useEffect } from 'react';
import { Award, CheckCircle2, ShieldCheck, Cpu } from 'lucide-react';
import type { ModelInfo } from '../types';
import { getModelInfo } from '../api';

export const ModelInfoView: React.FC = () => {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getModelInfo()
      .then(setInfo)
      .finally(() => setLoading(false));
  }, []);

  if (loading || !info) {
    return (
      <div className="py-24 text-center bg-white rounded-xl border border-slate-200">
        <p className="text-sm font-medium text-slate-500">Loading Champion A specifications...</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="bg-slate-900 text-white p-6 rounded-2xl border border-slate-800 shadow-md">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="p-3 bg-indigo-600 rounded-xl">
              <Award className="w-8 h-8 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-xl font-bold">Champion A (108 Predictors GBDT)</h2>
                <span className="text-xs px-2.5 py-0.5 rounded-full font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/40">
                  VERIFIED REPRODUCTION
                </span>
              </div>
              <p className="text-xs text-slate-400 font-mono mt-0.5">
                Version: {info.model_version}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span className="px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-700 text-slate-300">
              Algorithm: <strong>LightGBM binary:sigmoid</strong>
            </span>
          </div>
        </div>
      </div>

      {/* Performance Grid */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Validation ROC-AUC</span>
          <div className="flex items-baseline gap-2 mt-2">
            <span className="text-2xl font-extrabold text-slate-900">
              {info.performance.validation_roc_auc.toFixed(5)}
            </span>
          </div>
          <p className="text-xs text-slate-500 mt-1">226,794 cases evaluated</p>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Validation Gini</span>
          <div className="flex items-baseline gap-2 mt-2">
            <span className="text-2xl font-extrabold text-indigo-700">
              {(info.performance.validation_gini * 100).toFixed(2)}%
            </span>
          </div>
          <p className="text-xs text-slate-500 mt-1">2 x AUC - 1 discrimination</p>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Calibration Brier Score</span>
          <div className="flex items-baseline gap-2 mt-2">
            <span className="text-2xl font-extrabold text-emerald-700">
              {info.performance.validation_brier.toFixed(5)}
            </span>
          </div>
          <p className="text-xs text-slate-500 mt-1">Mean squared error to binary target</p>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Active Predictors</span>
          <div className="flex items-baseline gap-2 mt-2">
            <span className="text-2xl font-extrabold text-slate-900">{info.predictors_count}</span>
            <span className="text-xs text-slate-500 font-semibold">Features</span>
          </div>
          <p className="text-xs text-slate-500 mt-1">Strict Point-in-Time (PIT) compliant</p>
        </div>
      </div>

      {/* Model Governance & XAI Guarantees */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-600" />
            Governance &amp; Parity Verification
          </h3>
          <p className="text-xs text-slate-600 leading-relaxed">
            Champion A was fitted under strict Point-in-Time controls and verified across all historical splits with exact mathematical equality (0 tolerance differences).
          </p>

          <div className="space-y-2 text-xs">
            <div className="flex items-start gap-2 p-2.5 rounded-lg bg-slate-50 border border-slate-100">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
              <div>
                <strong className="text-slate-800 block">Target Isolation Perimeter:</strong>
                <span className="text-slate-500">Target labels strictly decoupled from feature engineering stages.</span>
              </div>
            </div>

            <div className="flex items-start gap-2 p-2.5 rounded-lg bg-slate-50 border border-slate-100">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
              <div>
                <strong className="text-slate-800 block">4-State MNAR Missingness:</strong>
                <span className="text-slate-500">Missing values never treated as zero; dedicated missingness monitoring.</span>
              </div>
            </div>

            <div className="flex items-start gap-2 p-2.5 rounded-lg bg-slate-50 border border-slate-100">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
              <div>
                <strong className="text-slate-800 block">Offline Local Audit Log:</strong>
                <span className="text-slate-500">All human decisions recorded to immutable local SQLite database.</span>
              </div>
            </div>
          </div>
        </div>

        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Cpu className="w-4 h-4 text-indigo-600" />
            Tree SHAP XAI Mathematics
          </h3>
          <p className="text-xs text-slate-600 leading-relaxed">
            Feature contributions are computed using native C++ tree path traversal within LightGBM (<code className="bg-slate-100 px-1 py-0.5 rounded text-indigo-600">pred_contrib=True</code>).
          </p>

          <div className="p-4 bg-slate-900 text-slate-100 rounded-lg text-xs font-mono space-y-2">
            <p className="text-slate-400 font-sans font-semibold">// Exact log-odds summation identity:</p>
            <p className="text-indigo-300 font-bold">log(PD / (1 - PD)) = E[f(x)] + &sum; &phi;<sub>i</sub>(x)</p>
            <p className="text-emerald-400 font-bold">PD = 1 / (1 + exp(- (E[f(x)] + &sum; &phi;<sub>i</sub>(x))))</p>
            <p className="text-slate-400 font-sans text-[11px] pt-1">
              Guarantees additivity, efficiency, and zero approximation error.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
