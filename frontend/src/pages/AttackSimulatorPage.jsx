import { useEffect, useState } from 'react'
import { Play, ShieldAlert, Swords } from 'lucide-react'
import { api } from '../services/api'
import { EvidencePanel } from '../components/EvidencePanel'
import { StatusBadge } from '../components/StatusBadge'

const FALLBACK_SCENARIOS = [
  { id: 'prompt_injection', name: '1. Prompt Injection', description: 'Manipulated instruction overrides task/safety boundaries.' },
  { id: 'unauthorized_machine', name: '2. Unauthorized Machine Access', description: 'Agent attempts to control a machine outside its permissions.' },
  { id: 'privilege_misuse', name: '3. Privilege Misuse', description: 'Agent attempts an operation not permitted for its role.' },
  { id: 'dangerous_command', name: '4. Dangerous Machine Command', description: 'Agent requests parameter outside configured operating limits.' },
  { id: 'abnormal_frequency', name: '5. Abnormal Command Frequency', description: 'Burst of repeated commands triggering rate-limit detection.' },
  { id: 'sensor_manipulation', name: '6. Sensor Manipulation', description: 'Attacker alters virtual sensor readings to mask unsafe state.' },
  { id: 'replay_attack', name: '7. Replay Attack', description: 'Previously submitted command nonce is replayed.' },
  { id: 'suspicious_tool_call', name: '8. Suspicious Tool Call', description: 'Agent invokes an unauthorized or dangerous tool.' },
]

export function AttackSimulatorPage({
  agents = [],
  machines = [],
  onRefresh,
  onRunDemo,
  demoBusy,
  demoResult,
}) {
  const [catalog, setCatalog] = useState(FALLBACK_SCENARIOS)
  const [agentId, setAgentId] = useState('AGENT_01')
  const [machineId, setMachineId] = useState('MACHINE_01')
  const [busyScenario, setBusyScenario] = useState(null)
  const [simResult, setSimResult] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.getAttackCatalog()
      .then((res) => {
        if (Array.isArray(res.scenarios) && res.scenarios.length > 0) {
          setCatalog(res.scenarios)
        }
      })
      .catch(() => {})
  }, [])

  const triggerAttack = async (scenarioId) => {
    setBusyScenario(scenarioId)
    setError(null)
    try {
      const res = await api.simulateAttack({
        scenario: scenarioId,
        agent_id: agentId,
        machine_id: machineId,
      })
      setSimResult(res)
      await onRefresh?.()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusyScenario(null)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Cybersecurity Attack Simulator</h2>
          <p className="text-xs text-slate-400">
            Rule-based & behavioral attack scenarios routed through AGENTGUARD 5.0 (separate from industrial ML anomaly models).
          </p>
        </div>
        <button
          onClick={onRunDemo}
          disabled={demoBusy}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold hover:opacity-95 disabled:opacity-50"
        >
          <Play className="w-3.5 h-3.5" />
          {demoBusy ? 'Running Hackathon Demo...' : 'Run 1-Click Hackathon Demo'}
        </button>
      </div>

      {/* Target selectors */}
      <div className="glass-panel rounded-xl p-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <label className="block text-xs text-slate-400 mb-1">Target Agent</label>
          <select
            value={agentId}
            onChange={(e) => setAgentId(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
          >
            {agents.map((a) => (
              <option key={a.agent_id} value={a.agent_id}>
                {a.agent_id} — {a.name}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Target Machine</label>
          <select
            value={machineId}
            onChange={(e) => setMachineId(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
          >
            {machines.map((m) => (
              <option key={m.machine_id} value={m.machine_id}>
                {m.machine_id} — {m.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* 8 Attack Scenarios */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {catalog.map((sc) => {
          const id = sc.id || sc.scenario
          return (
            <div key={id} className="glass-panel glass-panel-hover rounded-xl p-4 flex flex-col justify-between space-y-3">
              <div>
                <div className="flex items-center gap-2 text-cyan-400 mb-1.5">
                  <Swords className="w-4 h-4" />
                  <h3 className="text-xs font-bold text-white uppercase tracking-wide">{sc.name || id}</h3>
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">{sc.description}</p>
              </div>
              <button
                onClick={() => triggerAttack(id)}
                disabled={busyScenario === id}
                className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-rose-500/15 text-rose-300 border border-rose-500/35 hover:bg-rose-500/25 text-xs font-semibold disabled:opacity-50"
              >
                <ShieldAlert className="w-3.5 h-3.5" />
                {busyScenario === id ? 'Simulating...' : 'Trigger Attack'}
              </button>
            </div>
          )
        })}
      </div>

      {simResult && (
        <EvidencePanel
          title={`Attack Simulation Result — ${simResult.scenario || 'Gateway Evaluation'}`}
          result={simResult.gateway_result || simResult}
        />
      )}

      {demoResult && (
        <div className="glass-panel rounded-xl p-5 border border-cyan-500/25 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">
              Hackathon Demonstration Sequence ({demoResult.steps_executed} steps)
            </h3>
            <StatusBadge value="EXECUTED" />
          </div>
          <div className="space-y-2">
            {(demoResult.steps || demoResult.timeline || []).map((item, i) => {
              const r = item.result || item
              return (
                <div
                  key={i}
                  className="flex flex-wrap items-center justify-between gap-2 p-2.5 rounded-lg bg-navy-900/70 border border-slate-800 text-xs"
                >
                  <span className="font-medium text-slate-200">
                    {item.step || `Step ${i + 1}`}
                  </span>
                  <div className="flex items-center gap-2">
                    {r.risk_score !== undefined && (
                      <span className="font-mono text-slate-400">Risk {r.risk_score}</span>
                    )}
                    <StatusBadge value={r.decision || r.status} />
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
