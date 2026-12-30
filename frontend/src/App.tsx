import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ToastProvider } from './context/ToastContext';
import { ErrorBoundary } from './components/ErrorBoundary';
import { AppLayout } from './layouts/AppLayout';

// Main & Workspace Pages
import { EnterpriseDashboard } from './pages/enterprise/EnterpriseDashboard';
import { NewAccessRequestPage } from './pages/enterprise/NewAccessRequestPage';
import { RequestTrackingPage } from './pages/enterprise/RequestTrackingPage';
import { DocumentProcessingPage } from './pages/enterprise/DocumentProcessingPage';
import { ImageScannerPage } from './pages/enterprise/ImageScannerPage';

// Governance & Policy Pages
import { AdminDashboard } from './pages/admin/AdminDashboard';
import { AdminAccessRequestsPage } from './pages/admin/AdminAccessRequestsPage';
import { AdminEnterprisesPage } from './pages/admin/AdminEnterprisesPage';
import { AdminPrivacyConfigPage } from './pages/admin/AdminPrivacyConfigPage';

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <ToastProvider>
        <Routes>
          <Route path="/" element={<AppLayout />}>
            {/* Main Dashboard at root URL */}
            <Route index element={<EnterpriseDashboard />} />

            {/* Core Gateway Routes */}
            <Route
              path="documents"
              element={
                <ErrorBoundary fallbackTitle="Document Processing Advisory">
                  <DocumentProcessingPage />
                </ErrorBoundary>
              }
            />
            <Route
              path="image-scanner"
              element={
                <ErrorBoundary fallbackTitle="Image Privacy Scanner Advisory">
                  <ImageScannerPage />
                </ErrorBoundary>
              }
            />
            <Route path="new-request" element={<NewAccessRequestPage />} />
            <Route path="requests" element={<RequestTrackingPage />} />
            <Route path="privacy-config" element={<AdminPrivacyConfigPage />} />

            {/* Governance Console Routes */}
            <Route path="admin" element={<AdminDashboard />} />
            <Route path="admin/access-requests" element={<AdminAccessRequestsPage />} />
            <Route path="admin/enterprises" element={<AdminEnterprisesPage />} />
            <Route path="admin/privacy-config" element={<AdminPrivacyConfigPage />} />

            {/* Legacy /enterprise path aliases */}
            <Route path="enterprise" element={<Navigate to="/" replace />} />
            <Route path="enterprise/documents" element={<Navigate to="/documents" replace />} />
            <Route path="enterprise/image-scanner" element={<Navigate to="/image-scanner" replace />} />
            <Route path="enterprise/new-request" element={<Navigate to="/new-request" replace />} />
            <Route path="enterprise/requests" element={<Navigate to="/requests" replace />} />
          </Route>

          {/* Fallback */}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </ToastProvider>
    </BrowserRouter>
  );
};

export default App;
