import React, { useState } from 'react';
import { LogIn, ShieldCheck } from 'lucide-react';
import type { AuthUser } from '../types';
import { login } from '../api';
import { DEMO_ACCOUNTS, DEMO_PASSWORD, ROLE_LABEL } from '../utils/staffRole';

interface LoginViewProps {
  onLoggedIn: (user: AuthUser) => void;
}

/** Login gate (SPEC-UI-POLISH-AUTH-GRAPH-V1.1): the session lives in an HttpOnly cookie set by the API, never in web storage. */
export const LoginView: React.FC<LoginViewProps> = ({ onLoggedIn }) => {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      onLoggedIn(await login(username.trim(), password));
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Đăng nhập thất bại.');
    } finally {
      setBusy(false);
    }
  };

  const inputClass =
    'w-full bg-[#0c1210] border border-[#dcffec15] text-[#eef4ee] px-3 py-2.5 rounded-xl text-sm focus:outline-none focus:border-emerald-500/50';

  return (
    <div className="min-h-screen bg-[#0c1210] text-[#eef4ee] flex items-center justify-center p-4 font-sans">
      <main className="verdelo-glass-panel w-full max-w-sm rounded-2xl border border-[#dcffec20] p-6 space-y-5 shadow-2xl">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-2xl bg-gradient-to-tr from-emerald-600 via-emerald-500 to-teal-400 flex items-center justify-center shrink-0">
            <ShieldCheck className="w-6 h-6 text-slate-950" aria-hidden="true" />
          </div>
          <div>
            <h1 className="text-base font-bold">Đăng nhập hệ thống thẩm định</h1>
            <p className="text-[11px] text-[#8a9d91]">Hỗ trợ quyết định rủi ro tín dụng · Home Credit</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label htmlFor="login-username" className="text-[11px] font-semibold text-[#8a9d91] block mb-1">Tên đăng nhập</label>
            <input id="login-username" type="text" autoComplete="username" required value={username}
              onChange={(e) => setUsername(e.target.value)} className={`${inputClass} font-mono`} />
          </div>
          <div>
            <label htmlFor="login-password" className="text-[11px] font-semibold text-[#8a9d91] block mb-1">Mật khẩu</label>
            <input id="login-password" type="password" autoComplete="current-password" required value={password}
              onChange={(e) => setPassword(e.target.value)} className={inputClass} />
          </div>
          {error && (
            <p role="alert" className="text-xs text-rose-300 bg-rose-950/40 border border-rose-500/40 rounded-lg px-3 py-2">{error}</p>
          )}
          <button
            type="submit"
            disabled={busy}
            aria-busy={busy}
            className="w-full py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-700 hover:from-emerald-500 hover:to-teal-600 text-white font-bold text-sm flex items-center justify-center gap-2 disabled:opacity-50 cursor-pointer focus-ring"
          >
            <LogIn className="w-4 h-4" aria-hidden="true" /> {busy ? 'Đang đăng nhập...' : 'Đăng nhập'}
          </button>
        </form>

        <details className="rounded-xl border border-[#dcffec15] bg-[#0c1210]/60 px-3 py-2 text-xs">
          <summary className="cursor-pointer font-semibold text-[#d7e2da]">Tài khoản demo bảo vệ đồ án</summary>
          <p className="mt-2 text-[11px] text-[#8a9d91]">Bấm một tài khoản để tự điền, rồi bấm Đăng nhập. Mật khẩu demo chung: <span className="font-mono">{DEMO_PASSWORD}</span></p>
          <div className="mt-2 grid gap-1.5">
            {DEMO_ACCOUNTS.map((a) => (
              <button
                key={a.username}
                type="button"
                onClick={() => { setUsername(a.username); setPassword(DEMO_PASSWORD); setError(null); }}
                className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-[#131b17] border border-[#dcffec15] hover:border-emerald-500/40 text-left cursor-pointer focus-ring"
              >
                <span className="font-mono text-[#eef4ee]">{a.username}</span>
                <span className="text-[10px] text-emerald-300">{ROLE_LABEL[a.role]}</span>
              </button>
            ))}
          </div>
        </details>
      </main>
    </div>
  );
};
