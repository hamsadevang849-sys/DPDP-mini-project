import React from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import {
  ShieldCheck,
  LayoutDashboard,
  FileText,
  FilePlus2,
  UploadCloud,
  Sliders,
  ScanEye,
  ClipboardCheck,
  Gauge,
} from 'lucide-react';

const ROUTE_TITLES: Record<string, string> = {
  '/': 'Dashboard',
  '/documents': 'Document Processing',
  '/image-scanner': 'Image Privacy Scanner',
  '/privacy-config': 'Privacy Policies',
  '/new-request': 'Request Access',
  '/requests': 'Access Requests',
  '/admin': 'Governance Console',
  '/admin/access-requests': 'Access Approvals',
  '/admin/enterprises': 'Workspace Summary',
  '/admin/privacy-config': 'Privacy Policies',
};

export const AppLayout: React.FC = () => {
  const location = useLocation();
  const currentTitle = ROUTE_TITLES[location.pathname] || 'Privacy & Compliance Console';

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors ${
      isActive
        ? 'bg-brand-50 text-brand-700'
        : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
    }`;

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900 font-sans">
      {/* Sidebar */}
      <aside className="w-64 bg-white border-r border-slate-200 flex flex-col justify-between shrink-0 select-none">
        <div>
          {/* Logo / Header */}
          <div className="h-16 px-6 border-b border-slate-100 flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-brand-600 text-white flex items-center justify-center shadow-sm">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-slate-900">
                MineArena
              </h1>
              <p className="text-[11px] font-medium text-slate-400 uppercase tracking-wider">
                Privacy Gateway
              </p>
            </div>
          </div>

          {/* Consolidated Navigation */}
          <div className="p-4 space-y-5">
            <div className="space-y-1">
              <div className="px-3 py-1.5 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
                Workspace
              </div>

              <NavLink to="/" end className={navLinkClass}>
                <LayoutDashboard className="w-4 h-4" />
                Dashboard
              </NavLink>

              <NavLink to="/documents" className={navLinkClass}>
                <UploadCloud className="w-4 h-4" />
                Documents
              </NavLink>

              <NavLink to="/image-scanner" className={navLinkClass}>
                <ScanEye className="w-4 h-4" />
                Image Privacy Scanner
              </NavLink>
            </div>

            <div className="space-y-1">
              <div className="px-3 py-1.5 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
                Policy &amp; Governance
              </div>

              <NavLink to="/privacy-config" className={navLinkClass}>
                <Sliders className="w-4 h-4" />
                Privacy Policies
              </NavLink>

              <NavLink to="/new-request" className={navLinkClass}>
                <FilePlus2 className="w-4 h-4" />
                Request Access
              </NavLink>

              <NavLink to="/requests" className={navLinkClass}>
                <FileText className="w-4 h-4" />
                Access Requests
              </NavLink>

              <NavLink to="/admin/access-requests" className={navLinkClass}>
                <ClipboardCheck className="w-4 h-4" />
                Approval Queue
              </NavLink>

              <NavLink to="/admin" end className={navLinkClass}>
                <Gauge className="w-4 h-4" />
                Governance Console
              </NavLink>
            </div>
          </div>
        </div>

        {/* Local Gateway Footer */}
        <div className="p-4 border-t border-slate-100">
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200/70">
            <div className="flex items-center gap-2 text-[11px] font-semibold text-slate-600 uppercase tracking-wider">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              Local Gateway Mode
            </div>
            <p className="text-[11px] text-slate-500 mt-1">
              Local PII detection, tokenization &amp; policy enforcement active.
            </p>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 flex flex-col min-w-0 overflow-y-auto">
        <header className="h-16 bg-white border-b border-slate-200 px-8 flex items-center justify-between sticky top-0 z-10 shrink-0">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
            <span>MineArena Privacy Gateway</span>
            <span>/</span>
            <span className="text-slate-900 font-semibold">{currentTitle}</span>
          </div>

          <div className="flex items-center gap-3">
            <span className="text-xs font-mono bg-slate-100 text-slate-600 px-2 py-0.5 rounded border border-slate-200">
              DPDP Compliance v2026.11.1
            </span>
          </div>
        </header>

        <div className="p-8 max-w-7xl w-full mx-auto">
          <Outlet />
        </div>
      </main>
    </div>
  );
};
