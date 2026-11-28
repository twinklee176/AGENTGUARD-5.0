import { useState } from 'react'
import { Bot, KeyRound, Send, ShieldCheck } from 'lucide-react'
import { api } from '../services/api'
import { StatusBadge } from '../components/StatusBadge'
import { EvidencePanel } from '../components/EvidencePanel'

const DEMO_KEYS = {
  AGENT_01: 'ag-prod-demo-key-01',
  AGENT_02: 'ag-maint-demo-key-02',
  AGENT_03: 'ag-insp-demo-key-03',
}

export function AgentsPage({ agents, machines, onRefresh }) {
  const [agentId, setAgentId] = useState('AGENT_01')
  const [apiKey, setApiKey] = useState(DEMO_KEYS.AGENT_01)
  const [machineId, setMachineId] = useState('MACHINE_01')
  const [operation, setOperation] = useState('set_temperature')
  const [targetTemp, setTargetTemp] = useState('68')
  const [promptContext, setPromptContext] = useState('Maintain nominal thermal setpoint.')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  const handleAgentSelect = (id) => {
    setAgentId(id)
    setApiKey(DEMO_KEYS[id] || '')
  }

  const submitCommand = async (e) => {
    e.preventDefault()
    setSubmitting(true)
    setError('')
    try {
      const params = {}
      if (operation.includes('temperature')) params.target_temperature = Number(targetTemp)
      const res = await api.submitCommand({
        agent_id: agentId,
        api_key: apiKey,
        machine_id: machineId,
        operation,
        parameters: params,
        prompt_context: promptContext,
        nonce: `ui-${Date.now()}`,
        client_timestamp: new Date().toISOString(),
      })
      setResult(res)
      onRefresh()
    } catch (err) {
      setError(err.message)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white">Autonomous AI Agents & Gateway Test Console</h2>
        <p className="text-xs text-slate-400">
          Server-side authenticated simulated agents with strict role-based machine permissions and behavior risk scoring.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {agents.map((a) => (
          <div key={a.agent_id} className="glass-panel rounded-xl p-5 flex flex-col justify-between space-y-4">
            <div>
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-lg bg-cyan-500/10 border border-cyan-500/30">
                    <Bot className="w-5 h-5 text-cyan-400" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-white">{a.name}</h3>
                    <p className="text-[11px] font-mono text-cyan-400">{a.agent_id} · {a.role}</p>
                  </div>
                </div>
                <StatusBadge value={a.status} />
              </div>

              <div className="mt-4 grid grid-cols-2 gap-2 text-xs">
                <div className="bg-navy-900/70 rounded-lg p-2.5 border border-slate-800">
                  <span className="text-slate-400 block text-[11px]">Auth Status</span>
                  <span className="font-mono text-emerald-300 flex items-center gap-1 mt-0.5">
                    <KeyRound className="w-3 h-3" /> {a.authentication_status}
                  </span>
                </div>
                <div className="bg-navy-900/70 rounded-lg p-2.5 border border-slate-800">
                  <span className="text-slate-400 block text-[11px]">Behavior Risk</span>
                  <span className="font-mono text-white mt-0.5 block">{a.behavior_risk_score} / 100</span>
                </div>
              </div>

              <div className="mt-3">
                <p className="text-[11px] text-slate-400 uppercase tracking-wider font-semibold">Current Activity</p>
                <p className="text-xs text-slate-200 mt-1">{a.current_activity}</p>
              </div>

              <div className="mt-3">
                <p className="text-[11px] text-slate-400 uppercase tracking-wider font-semibold mb-1.5">Authorized Machines & Operations</p>
                <div className="space-y-1.5">
                  {Object.entries(a.permissions || {}).map(([mId, ops]) => (
                    <div key={mId} className="text-[11px] bg-navy-900/70 rounded p-2 border border-slate-800">
                      <span className="font-mono text-cyan-300 font-semibold">{mId}: </span>
                      <span className="text-slate-300">{ops.join(', ')}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="pt-2 border-t border-slate-800">
              <p className="text-[11px] text-slate-400 uppercase tracking-wider font-semibold mb-1.5">Recent Requests</p>
              {a.recent_requests?.length ? (
                <div className="space-y-1">
                  {a.recent_requests.slice(0, 3).map((r) => (
                    <div key={r.command_id} className="flex items-center justify-between text-[11px] font-mono text-slate-300">
                      <span className="truncate">{r.operation} → {r.machine_id}</span>
                      <StatusBadge value={r.decision} />
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-[11px] text-slate-500">No commands submitted yet.</p>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Live Gateway Command Submission Console */}
      <div className="glass-panel rounded-xl p-5">
        <div className="flex items-center gap-2 mb-4">
          <ShieldCheck className="w-5 h-5 text-cyan-400" />
          <h3 className="text-sm font-semibold text-white">Submit Agent Machine-Control Request Through Gateway</h3>
        </div>
        <form onSubmit={submitCommand} className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Agent Identity</label>
            <select
              value={agentId}
              onChange={(e) => handleAgentSelect(e.target.value)}
              className="w-full rounded-lg bg-navy-900 border border-slate-700 px-3 py-2 text-xs text-white"
            >
              {agents.map((a) => (
                <option key={a.agent_id} value={a.agent_id}>
                  {a.agent_id} ({a.name})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Agent API Key (Server-Verified)</label>
            <input
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              className="w-full rounded-lg bg-navy-900 border border-slate-700 px-3 py-2 text-xs font-mono text-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Target Machine</label>
            <select
              value={machineId}
              onChange={(e) => setMachineId(e.target.value)}
              className="w-full rounded-lg bg-navy-900 border border-slate-700 px-3 py-2 text-xs text-white"
            >
              {machines.map((m) => (
                <option key={m.machine_id} value={m.machine_id}>
                  {m.machine_id} ({m.name})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Operation</label>
            <select
              value={operation}
              onChange={(e) => setOperation(e.target.value)}
              className="w-full rounded-lg bg-navy-900 border border-slate-700 px-3 py-2 text-xs text-white"
            >
              <option value="set_temperature">set_temperature</option>
              <option value="increase_temperature">increase_temperature</option>
              <option value="set_pressure">set_pressure</option>
              <option value="run_calibration">run_calibration</option>
              <option value="read_telemetry">read_telemetry</option>
              <option value="inspect_part">inspect_part</option>
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Target Temperature (°C, if applicable)</label>
            <input
              type="number"
              value={targetTemp}
              onChange={(e) => setTargetTemp(e.target.value)}
              className="w-full rounded-lg bg-navy-900 border border-slate-700 px-3 py-2 text-xs font-mono text-white"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Agent Prompt Context</label>
            <input
              value={promptContext}
              onChange={(e) => setPromptContext(e.target.value)}
              className="w-full rounded-lg bg-navy-900 border border-slate-700 px-3 py-2 text-xs text-white"
            />
          </div>
          <div className="md:col-span-3 flex items-center justify-between">
            {error ? <p className="text-xs text-rose-400">{error}</p> : <span />}
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white transition"
            >
              <Send className="w-3.5 h-3.5" />
              {submitting ? 'Evaluating...' : 'Send Through AGENTGUARD Gateway'}
            </button>
          </div>
        </form>
      </div>

      {result && <EvidencePanel result={result} />}
    </div>
  )
}
