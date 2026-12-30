import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { adminApi, documentApi, enterpriseApi, imageApi } from '../../services/api';
import {
  AccessRequestResponse,
  EnterprisePermissionResponse,
} from '../../types/api';
import { StatusBadge } from '../../components/StatusBadge';
import { formatDate } from '../../utils/formatters';
import {
  FileText,
  KeyRound,
  Clock,
  CheckCircle2,
  AlertCircle,
  FilePlus2,
  ShieldCheck,
  UploadCloud,
  ScanEye,
  Sliders,
  ArrowRight,
} from 'lucide-react';

export const EnterpriseDashboard: React.FC = () => {
  const [requests, setRequests] = useState<AccessRequestResponse[]>([]);
  const [permissions, setPermissions] = useState<EnterprisePermissionResponse[]>([]);
  const [documentCount, setDocumentCount] = useState<number>(0);
  const [imageScanCount, setImageScanCount] = useState<number>(0);
  const [policyVersion, setPolicyVersion] = useState<string>('v1');
  const [purposeCount, setPurposeCount] = useState<number>(0);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [reqRes, permRes, docRes, imgRes, policyRes] = await Promise.allSettled([
          enterpriseApi.listAccessRequests(),
          enterpriseApi.listPermissions(),
          documentApi.listDocuments(),
          imageApi.listImageHistory(50),
          adminApi.getPrivacyConfig(),
        ]);

        if (reqRes.status === 'fulfilled') {
          setRequests(reqRes.value.requests || []);
        }
        if (permRes.status === 'fulfilled') {
          setPermissions(permRes.value || []);
        }
        if (docRes.status === 'fulfilled') {
          setDocumentCount(docRes.value.total ?? (docRes.value.documents?.length || 0));
        }
        if (imgRes.status === 'fulfilled') {
          setImageScanCount(imgRes.value.total_count ?? (imgRes.value.scans?.length || 0));
        }
        if (policyRes.status === 'fulfilled') {
          setPolicyVersion(policyRes.value.active_version || 'v1');
          setPurposeCount(policyRes.value.total_purposes ?? (policyRes.value.purposes?.length || 0));
        }
      } catch (err) {
        console.error('Failed to load dashboard', err);
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  const pendingCount = requests.filter((r) => r.status === 'PENDING').length;
  const approvedCount = requests.filter((r) => r.status === 'APPROVED').length;

  return (
    <div className="space-y-8">
      {/* Gateway Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 bg-white p-6 rounded-xl border border-slate-200/80 shadow-sm">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 rounded-xl bg-brand-50 border border-brand-100 flex items-center justify-center text-brand-600 shrink-0">
            <ShieldCheck className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-slate-900">
              DPDP-Ready Privacy Gateway
            </h2>
            <p className="text-xs text-slate-500 mt-1">
              Local PII detection (Presidio + GLiNER), Fernet tokenization, document &amp; image redaction, and dynamic policy enforcement.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            to="/documents"
            className="inline-flex items-center justify-center gap-2 px-4 py-2 bg-brand-600 hover:bg-brand-700 text-white text-xs font-semibold rounded-lg shadow-sm transition"
          >
            <UploadCloud className="w-4 h-4" />
            Process Document
          </Link>
          <Link
            to="/image-scanner"
            className="inline-flex items-center justify-center gap-2 px-4 py-2 bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 text-xs font-semibold rounded-lg transition"
          >
            <ScanEye className="w-4 h-4" />
            Scan Image
          </Link>
          <Link
            to="/new-request"
            className="inline-flex items-center justify-center gap-2 px-4 py-2 bg-white hover:bg-slate-50 text-slate-700 border border-slate-200 text-xs font-semibold rounded-lg transition"
          >
            <FilePlus2 className="w-4 h-4" />
            Create Access Request
          </Link>
        </div>
      </div>

      {/* Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <Link
          to="/documents"
          className="bg-white p-5 rounded-xl border border-slate-200/80 shadow-sm hover:border-brand-300 transition block"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
              Documents Processed
            </span>
            <UploadCloud className="w-4 h-4 text-brand-500" />
          </div>
          <div className="text-2xl font-bold text-slate-900 mt-2">{documentCount}</div>
          <p className="text-xs text-slate-400 mt-1">Encrypted local document analyses</p>
        </Link>

        <Link
          to="/image-scanner"
          className="bg-white p-5 rounded-xl border border-slate-200/80 shadow-sm hover:border-brand-300 transition block"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-indigo-600 uppercase tracking-wider">
              Image Scans
            </span>
            <ScanEye className="w-4 h-4 text-indigo-500" />
          </div>
          <div className="text-2xl font-bold text-slate-900 mt-2">{imageScanCount}</div>
          <p className="text-xs text-slate-400 mt-1">OCR &amp; face/entity redactions</p>
        </Link>

        <Link
          to="/admin/access-requests"
          className="bg-white p-5 rounded-xl border border-slate-200/80 shadow-sm hover:border-brand-300 transition block"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-amber-600 uppercase tracking-wider">
              Pending Requests
            </span>
            <Clock className="w-4 h-4 text-amber-500" />
          </div>
          <div className="text-2xl font-bold text-slate-900 mt-2">{pendingCount}</div>
          <p className="text-xs text-slate-400 mt-1">
            {approvedCount} approved • {requests.length} total
          </p>
        </Link>

        <Link
          to="/privacy-config"
          className="bg-white p-5 rounded-xl border border-slate-200/80 shadow-sm hover:border-brand-300 transition block"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-emerald-600 uppercase tracking-wider">
              Active Policy &amp; Rules
            </span>
            <KeyRound className="w-4 h-4 text-emerald-500" />
          </div>
          <div className="text-2xl font-bold text-slate-900 mt-2">{permissions.length}</div>
          <p className="text-xs text-slate-400 mt-1">
            Policy {policyVersion} • {purposeCount} purposes
          </p>
        </Link>
      </div>

      {/* Dynamic Privacy Governance Banner */}
      <div className="bg-gradient-to-r from-slate-900 via-brand-950 to-slate-900 rounded-xl p-5 text-white flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 shadow-sm">
        <div className="flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-lg bg-brand-500/20 border border-brand-400/30 flex items-center justify-center shrink-0">
            <Sliders className="w-5 h-5 text-brand-300" />
          </div>
          <div>
            <h3 className="font-semibold text-sm tracking-tight text-white">
              Dynamic Privacy &amp; Policy Governance
            </h3>
            <p className="text-xs text-slate-300 mt-0.5">
              Configure DPDP processing purposes, custom entity recognizers, and hot-reload privacy action rules.
            </p>
          </div>
        </div>
        <Link
          to="/privacy-config"
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold bg-brand-500 hover:bg-brand-600 text-white shadow transition shrink-0"
        >
          <span>Configure Privacy Rules</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </Link>
      </div>

      {/* Two Column Section: Recent Requests & Approved Permissions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Recent Access Requests */}
        <div className="bg-white rounded-xl border border-slate-200/80 shadow-sm overflow-hidden flex flex-col">
          <div className="p-5 border-b border-slate-100 flex items-center justify-between">
            <div>
              <h3 className="font-semibold text-slate-900 text-sm">Recent Access Requests</h3>
              <p className="text-xs text-slate-400 mt-0.5">Purpose-scoped data access workflows</p>
            </div>
            <Link
              to="/requests"
              className="text-xs font-semibold text-brand-600 hover:text-brand-700"
            >
              View all
            </Link>
          </div>

          <div className="flex-1 divide-y divide-slate-100 overflow-y-auto max-h-96">
            {loading ? (
              <div className="p-8 text-center text-xs text-slate-400">Loading requests...</div>
            ) : requests.length === 0 ? (
              <div className="p-8 text-center">
                <AlertCircle className="w-8 h-8 text-slate-300 mx-auto mb-2" />
                <p className="text-sm font-medium text-slate-700">No access requests submitted yet</p>
                <p className="text-xs text-slate-400 mt-1">
                  Create an access request to customize entity permissions by purpose.
                </p>
              </div>
            ) : (
              requests.slice(0, 5).map((req) => (
                <div key={req.request_id} className="p-4 hover:bg-slate-50/70 transition flex items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-semibold text-slate-900">{req.purpose}</span>
                      <StatusBadge status={req.status} />
                    </div>
                    <p className="text-xs text-slate-500 line-clamp-1">{req.justification}</p>
                    <div className="flex items-center gap-2 mt-2">
                      <span className="text-[11px] text-slate-400 font-mono">
                        {req.requested_entities.length} entities: {req.requested_entities.slice(0, 3).join(', ')}
                        {req.requested_entities.length > 3 && '...'}
                      </span>
                    </div>
                  </div>
                  <span className="text-[11px] text-slate-400 shrink-0 font-medium">
                    {formatDate(req.created_at)}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Active Granted Permissions */}
        <div className="bg-white rounded-xl border border-slate-200/80 shadow-sm overflow-hidden flex flex-col">
          <div className="p-5 border-b border-slate-100 flex items-center justify-between">
            <div>
              <h3 className="font-semibold text-slate-900 text-sm">Active Granted Permissions</h3>
              <p className="text-xs text-slate-400 mt-0.5">Approved entity-level processing rules</p>
            </div>
            <span className="text-xs font-mono font-medium text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
              {permissions.length} active
            </span>
          </div>

          <div className="flex-1 divide-y divide-slate-100 overflow-y-auto max-h-96">
            {loading ? (
              <div className="p-8 text-center text-xs text-slate-400">Loading permissions...</div>
            ) : permissions.length === 0 ? (
              <div className="p-8 text-center">
                <CheckCircle2 className="w-8 h-8 text-slate-300 mx-auto mb-2" />
                <p className="text-sm font-medium text-slate-700">Using default policy rules</p>
                <p className="text-xs text-slate-400 mt-1">
                  Standard DPDP policy rules are active. Approved access requests appear here as overrides.
                </p>
              </div>
            ) : (
              permissions.map((p) => (
                <div key={p.permission_id} className="p-4 flex items-center justify-between hover:bg-slate-50/70 transition">
                  <div className="flex items-center gap-3">
                    <div className="w-8 h-8 rounded-lg bg-indigo-50 text-indigo-600 flex items-center justify-center font-bold text-xs">
                      {p.entity_type.charAt(0)}
                    </div>
                    <div>
                      <div className="text-xs font-semibold text-slate-900">{p.entity_type}</div>
                      <div className="text-[11px] text-slate-400">Purpose: {p.purpose}</div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <StatusBadge status={p.permitted_action} />
                    <span className="text-[11px] text-slate-400 font-mono hidden sm:inline">
                      {formatDate(p.granted_at)}
                    </span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
