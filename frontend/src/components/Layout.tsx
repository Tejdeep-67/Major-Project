import { useState } from 'react';
import { Outlet, Link, useLocation } from 'react-router-dom';
import {
  LayoutDashboard,
  Database,
  Activity,
  History,
  FileStack,
  BarChart3,
  LineChart,
  Menu,
  X,
  LogIn,
  LogOut,
  ShieldCheck,
  UserCircle2,
  CheckCircle2,
} from 'lucide-react';
import { useAppContext } from '../context/AppContext';

export default function Layout() {
  const location = useLocation();
  const { fileName, profile, user, signIn, signOut } = useAppContext();

  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authMode, setAuthMode] = useState<'signin' | 'signup'>('signin');
  const [authName, setAuthName] = useState('');
  const [authEmail, setAuthEmail] = useState('');
  const [authPassword, setAuthPassword] = useState('');
  const [authError, setAuthError] = useState<string | null>(null);

  const primaryNav = [
    { path: '/', label: 'Overview', desc: 'Study architecture & modes', icon: LayoutDashboard },
    { path: '/dataset', label: 'Dataset', desc: 'Upload CSV & quality profile', icon: Database },
    { path: '/experiment', label: 'Experiment', desc: 'Configure & execute run', icon: Activity },
    { path: '/results', label: 'Results', desc: 'Metrics & XAI findings', icon: BarChart3 },
  ];

  const analyticsNav = [
    { path: '/compare', label: 'Compare', desc: 'Severity, model & strategy curves', icon: LineChart },
    { path: '/history', label: 'History', desc: 'Saved research run archive', icon: History },
  ];

  const allNav = [...primaryNav, ...analyticsNav];
  const activeNav =
    allNav.find((i) => location.pathname === i.path || (location.pathname.startsWith(i.path) && i.path !== '/')) ||
    (location.pathname === '/analysis'
      ? { label: 'Research Analysis', desc: "McNemar's test & SHAP feature attributions" }
      : { label: 'Dashboard', desc: 'Data Quality Research Studio' });

  const handleAuthSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    if (!authEmail.trim() || !authEmail.includes('@')) {
      setAuthError('Please enter a valid email address.');
      return;
    }
    if (authPassword.length < 4) {
      setAuthError('Password must be at least 4 characters.');
      return;
    }
    const derivedName =
      authName.trim() ||
      authEmail
        .split('@')[0]
        .replace(/[._-]/g, ' ')
        .replace(/\b\w/g, (c) => c.toUpperCase());

    signIn({
      name: derivedName,
      email: authEmail.trim(),
      role: 'Lead Researcher',
    });
    setAuthModalOpen(false);
    setAuthPassword('');
  };

  const handleDemoSignIn = () => {
    signIn({
      name: 'Researcher Demo',
      email: 'researcher@dqml.study',
      role: 'Authorized Reviewer',
    });
    setAuthModalOpen(false);
    setAuthError(null);
  };

  const renderSidebarLinks = (closeMobile?: () => void) => (
    <>
      <div className="px-4 pt-2 pb-1">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-slate-400">
          Research Pipeline
        </span>
      </div>
      <div className="px-3 space-y-1">
        {primaryNav.map((item) => {
          const Icon = item.icon;
          const isActive =
            location.pathname === item.path ||
            (location.pathname.startsWith(item.path) && item.path !== '/') ||
            (item.path === '/results' && location.pathname === '/analysis');
          return (
            <Link
              key={item.path}
              to={item.path}
              onClick={closeMobile}
              className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-300 hover:bg-slate-800 hover:text-white'
              }`}
            >
              <Icon size={18} className={isActive ? 'text-white' : 'text-slate-400'} />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </div>

      <div className="px-4 pt-6 pb-1">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-slate-400">
          Cross-Run Analytics
        </span>
      </div>
      <div className="px-3 space-y-1">
        {analyticsNav.map((item) => {
          const Icon = item.icon;
          const isActive =
            location.pathname === item.path || (location.pathname.startsWith(item.path) && item.path !== '/');
          return (
            <Link
              key={item.path}
              to={item.path}
              onClick={closeMobile}
              className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                isActive
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-300 hover:bg-slate-800 hover:text-white'
              }`}
            >
              <Icon size={18} className={isActive ? 'text-white' : 'text-slate-400'} />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </div>
    </>
  );

  return (
    <div className="min-h-screen bg-slate-50 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden md:flex w-64 bg-slate-900 text-slate-100 flex-col shrink-0 border-r border-slate-800">
        <div className="p-6 border-b border-slate-800">
          <Link to="/" className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-lg bg-blue-600 flex items-center justify-center shadow-sm">
              <FileStack className="text-white" size={20} />
            </div>
            <div>
              <h1 className="text-base font-bold text-white tracking-tight leading-tight">DQ Research</h1>
              <p className="text-[11px] text-slate-400">Tabular ML Studio</p>
            </div>
          </Link>
        </div>

        <nav className="flex-1 py-4 overflow-y-auto">{renderSidebarLinks()}</nav>

        <div className="p-4 border-t border-slate-800 bg-slate-950/40">
          <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold mb-1.5">
            Active Dataset
          </div>
          {fileName && profile ? (
            <Link
              to="/dataset"
              className="block rounded-lg bg-slate-800/80 border border-slate-700 p-2.5 hover:border-blue-500/60 transition-colors"
            >
              <div className="flex items-center gap-1.5 text-xs font-medium text-emerald-400 mb-0.5">
                <CheckCircle2 size={13} /> Loaded
              </div>
              <div className="text-xs font-semibold text-white truncate" title={fileName}>
                {fileName}
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                {profile.shape.rows.toLocaleString()} rows · {profile.shape.columns} cols
              </div>
            </Link>
          ) : (
            <Link
              to="/dataset"
              className="block rounded-lg bg-slate-800/40 border border-dashed border-slate-700 p-2.5 text-xs text-slate-400 hover:text-slate-200 hover:border-slate-500 transition-colors"
            >
              No CSV selected — click to upload
            </Link>
          )}
        </div>
      </aside>

      {/* Mobile Sidebar Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex">
          <div className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs" onClick={() => setMobileMenuOpen(false)} />
          <aside className="relative w-64 max-w-[80vw] bg-slate-900 text-slate-100 flex flex-col z-10 shadow-xl">
            <div className="p-5 border-b border-slate-800 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center">
                  <FileStack className="text-white" size={18} />
                </div>
                <span className="font-bold text-white">DQ Research</span>
              </div>
              <button
                onClick={() => setMobileMenuOpen(false)}
                className="text-slate-400 hover:text-white p-1"
                aria-label="Close menu"
              >
                <X size={20} />
              </button>
            </div>
            <nav className="flex-1 py-4 overflow-y-auto">
              {renderSidebarLinks(() => setMobileMenuOpen(false))}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0 h-screen overflow-hidden">
        <header className="h-16 bg-white/95 backdrop-blur-xs border-b border-slate-200 flex items-center justify-between px-4 sm:px-8 shrink-0 z-10">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="md:hidden p-2 -ml-2 rounded-lg text-slate-600 hover:bg-slate-100"
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>
            <div className="min-w-0">
              <h2 className="text-base sm:text-lg font-bold text-slate-900 truncate">{activeNav.label}</h2>
              <p className="hidden sm:block text-xs text-slate-500 truncate">{activeNav.desc}</p>
            </div>
          </div>

          {/* Right Corner: Dataset Pill + Authentication */}
          <div className="flex items-center gap-3 shrink-0">
            {fileName && (
              <Link
                to="/dataset"
                className="hidden lg:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-slate-100 border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-200/70 transition-colors max-w-[200px]"
              >
                <Database size={13} className="text-blue-600 shrink-0" />
                <span className="truncate">{fileName}</span>
              </Link>
            )}

            {user ? (
              <div className="flex items-center gap-2 bg-slate-50 border border-slate-200 rounded-full pl-2.5 pr-1.5 py-1">
                <UserCircle2 size={18} className="text-blue-600 shrink-0" />
                <div className="hidden sm:block text-left pr-1">
                  <div className="text-xs font-semibold text-slate-800 leading-none">{user.name}</div>
                  <div className="text-[10px] text-slate-500 leading-tight">{user.role}</div>
                </div>
                <button
                  onClick={signOut}
                  title="Sign out"
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-medium text-slate-600 hover:text-red-700 hover:bg-red-50 transition-colors"
                >
                  <LogOut size={13} />
                  <span className="hidden sm:inline">Sign Out</span>
                </button>
              </div>
            ) : (
              <button
                onClick={() => setAuthModalOpen(true)}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-semibold hover:bg-slate-800 transition-colors shadow-xs"
              >
                <LogIn size={14} />
                Sign In
              </button>
            )}
          </div>
        </header>

        <div className="flex-1 p-4 sm:p-8 overflow-y-auto">
          <div className="max-w-6xl mx-auto">
            <Outlet />
          </div>
        </div>
      </main>

      {/* Researcher Sign-In Modal */}
      {authModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/50 backdrop-blur-xs">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-xl w-full max-w-md overflow-hidden animate-in fade-in zoom-in-95 duration-200">
            <div className="px-6 py-5 border-b border-slate-100 flex items-center justify-between bg-slate-50/60">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-lg bg-blue-600 text-white flex items-center justify-center">
                  <ShieldCheck size={18} />
                </div>
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    {authMode === 'signin' ? 'Researcher Sign In' : 'Create Researcher Profile'}
                  </h3>
                  <p className="text-xs text-slate-500">Workspace session access control</p>
                </div>
              </div>
              <button
                onClick={() => setAuthModalOpen(false)}
                className="text-slate-400 hover:text-slate-600 p-1 rounded-lg"
                aria-label="Close modal"
              >
                <X size={18} />
              </button>
            </div>

            <form onSubmit={handleAuthSubmit} className="p-6 space-y-4">
              {authError && (
                <div className="bg-red-50 border border-red-200 text-red-700 text-xs px-3 py-2 rounded-lg">
                  {authError}
                </div>
              )}

              {authMode === 'signup' && (
                <div>
                  <label className="block text-xs font-semibold text-slate-700 mb-1">Full Name</label>
                  <input
                    type="text"
                    value={authName}
                    onChange={(e) => setAuthName(e.target.value)}
                    placeholder="e.g. Kellampalli Tejdeep"
                    className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
              )}

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Institutional Email</label>
                <input
                  type="email"
                  required
                  value={authEmail}
                  onChange={(e) => setAuthEmail(e.target.value)}
                  placeholder="researcher@college.edu"
                  className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Password</label>
                <input
                  type="password"
                  required
                  value={authPassword}
                  onChange={(e) => setAuthPassword(e.target.value)}
                  placeholder="Enter workspace passcode"
                  className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
              </div>

              <button
                type="submit"
                className="w-full py-2.5 bg-blue-600 text-white rounded-lg text-sm font-semibold hover:bg-blue-700 transition-colors shadow-xs"
              >
                {authMode === 'signin' ? 'Sign In to Workspace' : 'Create Researcher Session'}
              </button>

              <div className="relative py-1">
                <div className="absolute inset-0 flex items-center">
                  <div className="w-full border-t border-slate-200" />
                </div>
                <div className="relative flex justify-center text-xs">
                  <span className="px-2 bg-white text-slate-400">or</span>
                </div>
              </div>

              <button
                type="button"
                onClick={handleDemoSignIn}
                className="w-full py-2 bg-slate-100 text-slate-700 rounded-lg text-xs font-semibold hover:bg-slate-200 transition-colors"
              >
                Quick Demo Sign-In (Reviewer Mode)
              </button>

              <div className="text-center pt-1">
                <button
                  type="button"
                  onClick={() => {
                    setAuthMode(authMode === 'signin' ? 'signup' : 'signin');
                    setAuthError(null);
                  }}
                  className="text-xs text-blue-600 hover:underline font-medium"
                >
                  {authMode === 'signin'
                    ? 'Need a researcher profile? Register here'
                    : 'Already have a profile? Sign in'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
