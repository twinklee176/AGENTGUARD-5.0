import { useState } from 'react'
import {
  Activity,
  Bot,
  Cpu,
  Database,
  Eye,
  FileText,
  Gauge,
  LayoutDashboard,
  Menu,
  Play,
  RotateCcw,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Swords,
  UserCheck,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { StatusBadge } from '../components/StatusBadge'

export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'agents', label: 'AI Agents', icon: Bot },
  { id: 'machines', label: 'Machine Monitoring', icon: Cpu },
  { id: 'threats', label: 'Threat Detection', icon: ShieldAlert },
  { id: 'inspection', label: 'Visual Inspection', icon: Eye },
  { id: 'risk', label: 'Risk Analysis', icon: Gauge },
  { id: 'approvals', label: 'Human Approval', icon: UserCheck },
  { id: 'attacks', label: 'Attack Simulator', icon: Swords },
  { id: 'logs', label: 'Audit Logs', icon: FileText },
  { id: 'datasets', label: 'Dataset & Model Mgmt', icon: Database },
  { id: 'settings', label: 'Settings', icon: Settings },
]

export function DashboardLayout({
  activePage,
  setActivePage,
  wsConnected,
  pendingCount,
  liveAlerts,
  dismissAlert,
  onRunDemo,
  onResetFactory,
  demoBusy,
  children,
}) {
  const [mobileOpen, setMobileOpen] = useState(false)

  return (
    <div className="min-h-screen flex bg-navy-950 text-slate-100">
      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 bg-navy-900/95 border-r border-slate-800/80 backdrop-blur-xl flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="p-5 border-b border-slate-800/80 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center shadow-glow">
              <ShieldCheck className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-sm font-extrabold tracking-wide text-white">AGENTGUARD 5.0</h1>
              <p className="text-[10px] font-mono uppercase tracking-wider text-cyan-400">
                AI Trust Gateway
              </p>
            </div>
          </div>
          <button
            className="lg:hidden text-slate-400 hover:text-white"
            onClick={() => setMobileOpen(false)}
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = activePage === item.id
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActivePage(item.id)
                  setMobileOpen(false)
                }}
                className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-xs font-medium transition-all ${
                  active
                    ? 'bg-gradient-to-r from-cyan-500/20 to-blue-600/15 text-cyan-300 border border-cyan-500/35 shadow-glow'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-navy-800/70 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : 'text-slate-500'}`} />
                  {item.label}
                </span>
                {item.id === 'approvals' && pendingCount > 0 && (
                  <span className="px-1.5 py-0.5 text-[10px] font-mono rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/40">
                    {pendingCount}
                  </span>
                )}
              </button>
            )
          })}
        </nav>

        <div className="p-3 border-t border-slate-800/80 text-[11px] text-slate-400 space-y-1.5">
          <div className="flex items-center justify-between px-2 py-1.5 rounded bg-navy-950/70 border border-slate-800">
            <span className="flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-cyan-400" />
              Telemetry Stream
            </span>
            <span className={`flex items-center gap-1 font-mono text-[10px] ${wsConnected ? 'text-emerald-400' : 'text-amber-400'}`}>
              {wsConnected ? <Wifi className="w-3 h-3" /> : <WifiOff className="w-3 h-3" />}
              {wsConnected ? 'LIVE' : 'SYNC'}
            </span>
          </div>
          <p className="px-2 text-[10px] text-slate-500 leading-relaxed">
            Simulated Industry 5.0 Cybersecurity Prototype. Never connect to live PLCs.
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Topbar */}
        <header className="sticky top-0 z-30 h-16 bg-navy-900/80 backdrop-blur-xl border-b border-slate-800/80 px-4 lg:px-6 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              className="lg:hidden p-2 rounded-lg bg-navy-800 text-slate-300"
              onClick={() => setMobileOpen(true)}
            >
              <Menu className="w-5 h-5" />
            </button>
            <div>
              <p className="text-xs font-mono text-cyan-400">
                TRUST EVERY COMMAND. SECURE EVERY MACHINE.
              </p>
              <p className="text-[11px] text-slate-400 hidden sm:block">
                Centralized Gateway: AI Agents → Security Evaluation → Virtual Factory
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={onResetFactory}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-navy-800 hover:bg-navy-700 text-slate-200 border border-slate-700 transition"
            >
              <RotateCcw className="w-3.5 h-3.5 text-slate-400" />
              <span className="hidden sm:inline">Reset Factory</span>
            </button>
            <button
              onClick={onRunDemo}
              disabled={demoBusy}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white shadow-glow disabled:opacity-60 transition"
            >
              <Play className="w-3.5 h-3.5" />
              {demoBusy ? 'Running Demo...' : '1-Click Hackathon Demo'}
            </button>
          </div>
        </header>

        {/* Live WS Alert Banner */}
        {liveAlerts.length > 0 && (
          <div className="px-4 lg:px-6 pt-3 space-y-2">
            {liveAlerts.slice(0, 2).map((alert) => (
              <div
                key={alert.id}
                className="flex items-center justify-between gap-3 px-4 py-2.5 rounded-xl bg-navy-900/90 border border-cyan-500/35 text-xs shadow-glow"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <ShieldAlert className="w-4 h-4 text-cyan-400 shrink-0" />
                  <span className="font-mono text-slate-200 truncate">
                    {alert.data?.execution_note ||
                      alert.data?.title ||
                      `Live event: ${alert.type} (${alert.data?.machine_id || ''})`}
                  </span>
                  {alert.data?.decision && <StatusBadge value={alert.data.decision} />}
                </div>
                <button
                  onClick={() => dismissAlert(alert.id)}
                  className="text-slate-400 hover:text-white shrink-0"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            ))}
          </div>
        )}

        <main className="flex-1 p-4 lg:p-6 overflow-x-hidden">{children}</main>
      </div>
    </div>
  )
}
