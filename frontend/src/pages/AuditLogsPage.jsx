import { useState } from 'react'
import { FileText, Search } from 'lucide-react'
import { api } from '../services/api'
import { StatusBadge } from '../components/StatusBadge'

export function AuditLogsPage({ logs = [], agents = [], machines = [] }) {
  const [agentFilter, setAgentFilter] = useState('')
  const [machineFilter, setMachineFilter] = useState('')
  const [decisionFilter, setDecisionFilter] = useState('')
  const [search, setSearch] = useState('')
  const [filteredLogs, setFilteredLogs] = useState(null)
  const [busy, setBusy] = useState(false)

  const displayLogs = filteredLogs ?? logs

  const applyFilters = async (e) => {
    e?.preventDefault()
    setBusy(true)
    try {
      const res = await api.getLogs({
        agent_id: agentFilter || undefined,
        machine_id: machineFilter || undefined,
        decision: decisionFilter || undefined,
        search: search.trim() || undefined,
        limit: 200,
      })
      setFilteredLogs(res.logs || [])
    } finally {
      setBusy(false)
    }
  }

  const clearFilters = () => {
    setAgentFilter('')
    setMachineFilter('')
    setDecisionFilter('')
    setSearch('')
    setFilteredLogs(null)
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white">Persistent Forensic Audit Logs</h2>
        <p className="text-xs text-slate-400">
          Immutable SQLite-persisted record of every gateway decision, evidence item, and human operator approval.
        </p>
      </div>

      <form onSubmit={applyFilters} className="glass-panel rounded-xl p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <select
          value={agentFilter}
          onChange={(e) => setAgentFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
        >
          <option value="">All Agents</option>
          {agents.map((a) => (
            <option key={a.agent_id} value={a.agent_id}>{a.agent_id}</option>
          ))}
        </select>

        <select
          value={machineFilter}
          onChange={(e) => setMachineFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
        >
          <option value="">All Machines</option>
          {machines.map((m) => (
            <option key={m.machine_id} value={m.machine_id}>{m.machine_id}</option>
          ))}
        </select>

        <select
          value={decisionFilter}
          onChange={(e) => setDecisionFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
        >
          <option value="">All Decisions</option>
          <option value="ALLOW">ALLOW</option>
          <option value="BLOCK">BLOCK</option>
          <option value="HUMAN_APPROVAL">HUMAN_APPROVAL</option>
          <option value="APPROVED">APPROVED</option>
          <option value="REJECTED">REJECTED</option>
        </select>

        <div className="relative">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search evidence or operation..."
            className="w-full pl-8 pr-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
          />
        </div>

        <div className="flex gap-2">
          <button
            type="submit"
            disabled={busy}
            className="flex-1 px-3 py-2 rounded-lg bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 text-xs font-semibold hover:bg-cyan-500/30"
          >
            {busy ? 'Filtering...' : 'Filter'}
          </button>
          <button
            type="button"
            onClick={clearFilters}
            className="px-3 py-2 rounded-lg bg-navy-900 text-slate-300 border border-slate-700 text-xs hover:bg-navy-800"
          >
            Reset
          </button>
        </div>
      </form>

      <div className="glass-panel rounded-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-navy-900/80 text-slate-400 border-b border-slate-800">
              <tr>
                <th className="px-4 py-3">Timestamp</th>
                <th className="px-4 py-3">Agent</th>
                <th className="px-4 py-3">Machine</th>
                <th className="px-4 py-3">Operation</th>
                <th className="px-4 py-3">Risk</th>
                <th className="px-4 py-3">Decision</th>
                <th className="px-4 py-3">Operator</th>
                <th className="px-4 py-3">Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {displayLogs.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-slate-400">
                    <FileText className="w-5 h-5 mx-auto mb-1 text-slate-500" />
                    No audit log entries match the current filters.
                  </td>
                </tr>
              ) : (
                displayLogs.map((log) => (
                  <tr key={log.id} className="hover:bg-navy-900/40 align-top">
                    <td className="px-4 py-2.5 font-mono text-slate-400 whitespace-nowrap">
                      {new Date(log.timestamp).toLocaleString()}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-white">{log.agent_id || '—'}</td>
                    <td className="px-4 py-2.5 font-mono text-cyan-300">{log.machine_id || '—'}</td>
                    <td className="px-4 py-2.5 font-mono text-slate-200">{log.operation || '—'}</td>
                    <td className="px-4 py-2.5 font-mono">{log.risk_score ?? '—'}</td>
                    <td className="px-4 py-2.5">
                      <StatusBadge value={log.decision} />
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-300">
                      {log.operator_id ? `${log.operator_id} (${log.approval_status || ''})` : '—'}
                    </td>
                    <td className="px-4 py-2.5 text-slate-300 max-w-md">
                      {(log.evidence || []).slice(0, 2).join(' | ') || log.details || '—'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
