import React, { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity, Bell, Database, FileSearch, GitCommit, Image,
  LayoutDashboard, RefreshCw, Search, Settings, ShieldAlert,
  X, Zap,
} from 'lucide-react'
import './style.css'
import { Overview } from './pages/Overview'
import { ModelPage } from './pages/ModelDetail'
import { Inference } from './pages/Inference'
import { Retraining } from './pages/Retraining'
import { Monitoring } from './pages/Monitoring'
import { Datasets } from './pages/Datasets'
import { AuditLogs } from './pages/AuditLogs'

const client = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchInterval: 30000 } },
})

type Nav =
  | 'overview' | 'credit_card' | 'insurance' | 'cheque'
  | 'inference' | 'retraining' | 'monitoring'
  | 'datasets' | 'audit-logs'

interface NavItem {
  id: Nav
  label: string
  icon: React.ElementType
}

const nav: NavItem[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'credit_card', label: 'Credit Card Fraud', icon: ShieldAlert },
  { id: 'insurance', label: 'Insurance Fraud', icon: ShieldAlert },
  { id: 'cheque', label: 'Cheque / Signature Fraud', icon: Image },
  { id: 'inference', label: 'Inference', icon: Zap },
  { id: 'retraining', label: 'Retraining', icon: RefreshCw },
  { id: 'monitoring', label: 'Monitoring', icon: Activity },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'audit-logs', label: 'Audit Logs', icon: FileSearch },
]

function App() {
  const [page, setPage] = useState<Nav>('overview')
  const [settings, setSettings] = useState(false)

  const renderPage = () => {
    switch (page) {
      case 'overview':
        return <Overview />
      case 'credit_card':
      case 'insurance':
      case 'cheque':
        return <ModelPage id={page} />
      case 'inference':
        return <Inference />
      case 'retraining':
        return <Retraining />
      case 'monitoring':
        return <Monitoring />
      case 'datasets':
        return <Datasets />
      case 'audit-logs':
        return <AuditLogs />
    }
  }

  return (
    <div className="shell">
      <aside>
        <div className="brand">
          <span>Ξ</span>
          <div>Xenos <small>ML PLATFORM</small></div>
        </div>
        <nav>
          {nav.map(n => {
            const I = n.icon
            return (
              <button
                className={page === n.id ? 'active' : ''}
                onClick={() => setPage(n.id)}
                key={n.id}
              >
                <I size={17} />
                {n.label}
              </button>
            )
          })}
        </nav>
        <button className="settings" onClick={() => setSettings(true)}>
          <Settings size={17} />
          Settings
        </button>
      </aside>

      <main>
        <header className="topbar">
          <div className="search">
            <Search size={16} />
            <input placeholder="Search models, runs, logs…" />
          </div>
          <div className="top-actions">
            <span><GitCommit size={15} /> local workspace</span>
            <button><Bell size={17} /></button>
            <div className="avatar">MO</div>
          </div>
        </header>

        <AnimatePresence mode="wait">
          <motion.div
            key={page}
            className="content"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.18 }}
          >
            {renderPage()}
          </motion.div>
        </AnimatePresence>
      </main>

      {settings && (
        <div className="drawer">
          <button onClick={() => setSettings(false)}><X /></button>
          <p className="eyebrow">SETTINGS</p>
          <h2>Platform settings</h2>
          <p>Thresholds are model-specific and configured in the FastAPI model registry. API keys, environments, and external-monitoring connections are not present in this local repository.</p>
          <div className="artifacts" style={{ marginTop: 20 }}>
            <div><span>API key</span><code>{import.meta.env.VITE_API_URL || '/api'}</code></div>
            <div><span>Refresh interval</span><code>30s</code></div>
          </div>
        </div>
      )}
    </div>
  )
}

const root = document.getElementById('app')
if (root) {
  createRoot(root).render(
    <QueryClientProvider client={client}>
      <App />
    </QueryClientProvider>,
  )
}
