import {
  Activity,
  Bot,
  Cpu,
  Lock,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
} from 'lucide-react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { KpiCard } from '../components/KpiCard'
import { StatusBadge } from '../components/StatusBadge'

export function OverviewPage({ status, agents, machines, sensors, threats, onNavigate }) {
  const m = status?.metrics || {}

  // Build Boiler & Hydraulic chart series
  const boilerReadings = sensors
    .filter((s) => s.machine_id === 'MACHINE_01')
    .slice(-24)
    .map((s, idx) => ({
      t: idx + 1,
      temp: s.temperature,
      anomaly: Math.round((s.anomaly_score || 0) * 100),
    }))

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-xl font-bold text-white">Security Gateway Overview</h2>
          <p className="text-xs text-slate-400">
            Real-time Industry 5.0 cyber-physical command inspection across autonomous AI agents and simulated factory assets.
          </p>
        </div>
        <span className="px-3 py-1 rounded-full text-xs font-mono bg-cyan-500/10 text-cyan-300 border border-cyan-500/30">
          SIMULATED ENVIRONMENT
        </span>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-3">
        <KpiCard title="Active Agents" value={m.active_agents ?? 0} subtitle={`${m.total_agents ?? 3} registered`} icon={Bot} accent="cyan" />
        <KpiCard title="Machines" value={m.connected_machines ?? 4} subtitle={`${m.healthy_machines ?? 0} nominal`} icon={Cpu} accent="blue" />
        <KpiCard title="Total Requests" value={m.total_requests ?? 0} subtitle="Gateway inspected" icon={Activity} accent="cyan" />
        <KpiCard title="Threats Detected" value={m.threats_detected ?? 0} subtitle="Blocked + Alerts" icon={ShieldAlert} accent="rose" />
        <KpiCard title="Blocked Cmds" value={m.blocked_commands ?? 0} subtitle="Zero unsafe exec" icon={Lock} accent="rose" />
        <KpiCard title="Pending Approvals" value={m.pending_approvals ?? 0} subtitle="Operator queue" icon={UserCheck} accent="amber" />
        <KpiCard title="Factory Health" value={`${m.machine_health_pct ?? 100}%`} subtitle="Composite score" icon={ShieldCheck} accent="emerald" />
      </div>

      {/* Charts + Live Factory Status */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 glass-panel rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white">Boiler Unit (MACHINE_01) Live Telemetry & Anomaly Trend</h3>
              <p className="text-xs text-slate-400">Simulated temperature (°C) vs sensor anomaly index (%)</p>
            </div>
            <button
              onClick={() => onNavigate('machines')}
              className="text-xs text-cyan-400 hover:text-cyan-300 font-medium"
            >
              View All Machines →
            </button>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={boilerReadings}>
                <defs>
                  <linearGradient id="tempGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="anomGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#f59e0b" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#f59e0b" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="t" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#070d1f', borderColor: '#1e293b', fontSize: 12 }}
                />
                <Area type="monotone" dataKey="temp" name="Temp (°C)" stroke="#38bdf8" fill="url(#tempGrad)" strokeWidth={2} />
                <Area type="monotone" dataKey="anomaly" name="Anomaly (%)" stroke="#f59e0b" fill="url(#anomGrad)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Live Factory Status */}
        <div className="glass-panel rounded-xl p-5 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white">Live Factory Status</h3>
            <span className="text-[11px] font-mono text-slate-400">4 Virtual Assets</span>
          </div>
          <div className="space-y-3 flex-1">
            {machines.map((mc) => (
              <div key={mc.machine_id} className="p-3 rounded-lg bg-navy-900/75 border border-slate-800/90">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-xs font-semibold text-white">{mc.name}</p>
                    <p className="text-[11px] font-mono text-slate-400">{mc.machine_id}</p>
                  </div>
                  <StatusBadge value={mc.operating_condition} />
                </div>
                <div className="grid grid-cols-3 gap-2 mt-2 text-[11px] font-mono text-slate-300">
                  <span>T: {mc.temperature}°C</span>
                  <span>P: {mc.pressure} bar</span>
                  <span>V: {mc.vibration} mm/s</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Agents Summary & Recent Security Events */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-xl p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white">Autonomous AI Agents</h3>
            <button onClick={() => onNavigate('agents')} className="text-xs text-cyan-400 hover:text-cyan-300">
              Inspect Agents →
            </button>
          </div>
          <div className="space-y-2.5">
            {agents.map((a) => (
              <div key={a.agent_id} className="p-3 rounded-lg bg-navy-900/70 border border-slate-800 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-white">{a.name}</span>
                    <span className="text-[10px] font-mono text-cyan-400">{a.agent_id}</span>
                  </div>
                  <p className="text-[11px] text-slate-400 truncate mt-0.5">{a.current_activity}</p>
                </div>
                <div className="text-right shrink-0">
                  <StatusBadge value={a.status} />
                  <p className="text-[11px] font-mono text-slate-400 mt-1">Risk: {a.behavior_risk_score}/100</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white">Recent Security Events</h3>
            <button onClick={() => onNavigate('threats')} className="text-xs text-cyan-400 hover:text-cyan-300">
              Full Threat Feed →
            </button>
          </div>
          <div className="space-y-2.5 max-h-64 overflow-y-auto pr-1">
            {threats.length === 0 ? (
              <p className="text-xs text-slate-500 py-8 text-center">
                No security events recorded yet. Run an attack or command to inspect gateway telemetry.
              </p>
            ) : (
              threats.slice(0, 6).map((t) => (
                <div key={t.event_id} className="p-3 rounded-lg bg-navy-900/70 border border-slate-800 flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-white truncate">{t.title}</p>
                    <p className="text-[11px] text-slate-400 mt-0.5 line-clamp-1">{t.description}</p>
                  </div>
                  <div className="flex flex-col items-end gap-1 shrink-0">
                    <StatusBadge value={t.decision} />
                    <span className="text-[10px] font-mono text-slate-400">Risk {t.risk_score}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
