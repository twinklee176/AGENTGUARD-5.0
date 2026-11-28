import { useEffect, useState } from 'react'
import { RotateCcw, Save, Settings } from 'lucide-react'
import { api } from '../services/api'

export function SettingsPage({ policy, machines = [], onRefresh, onResetFactory }) {
  const [allowThreshold, setAllowThreshold] = useState(35)
  const [blockThreshold, setBlockThreshold] = useState(75)
  const [replayWindow, setReplayWindow] = useState(300)
  const [rateLimitMax, setRateLimitMax] = useState(8)
  const [rateLimitWindow, setRateLimitWindow] = useState(20)
  const [weights, setWeights] = useState({
    authorization: 0.25,
    behavior: 0.2,
    machine_condition: 0.2,
    command_severity: 0.2,
    sensor_anomaly: 0.15,
  })
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState(null)

  useEffect(() => {
    if (!policy) return
    setAllowThreshold(policy.allow_threshold ?? 35)
    setBlockThreshold(policy.block_threshold ?? 75)
    setReplayWindow(policy.replay_window_seconds ?? 300)
    setRateLimitMax(policy.rate_limit_max_commands ?? 8)
    setRateLimitWindow(policy.rate_limit_window_seconds ?? 20)
    if (policy.weights) setWeights(policy.weights)
  }, [policy])

  const handleSave = async (e) => {
    e.preventDefault()
    setBusy(true)
    setFeedback(null)
    try {
      await api.updatePolicy({
        allow_threshold: Number(allowThreshold),
        block_threshold: Number(blockThreshold),
        replay_window_seconds: Number(replayWindow),
        rate_limit_max_commands: Number(rateLimitMax),
        rate_limit_window_seconds: Number(rateLimitWindow),
        weights: Object.fromEntries(
          Object.entries(weights).map(([k, v]) => [k, Number(v)]),
        ),
      })
      await onRefresh?.()
      setFeedback({ type: 'success', text: 'Configurable simulation policies updated.' })
    } catch (err) {
      setFeedback({ type: 'error', text: err.message })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-xl font-bold text-white">Security Gateway Policy & Simulation Settings</h2>
          <p className="text-xs text-slate-400">
            All thresholds and risk weights are configurable simulation policies for the AGENTGUARD 5.0 prototype (not certified industrial safety limits).
          </p>
        </div>
        <button
          onClick={onResetFactory}
          className="flex items-center gap-2 px-3.5 py-2 rounded-lg bg-navy-800 hover:bg-navy-700 border border-slate-700 text-xs text-slate-200"
        >
          <RotateCcw className="w-3.5 h-3.5 text-cyan-400" />
          Reset Virtual Factory
        </button>
      </div>

      {feedback && (
        <div
          className={`p-3 rounded-lg text-xs border ${
            feedback.type === 'error'
              ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
              : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
          }`}
        >
          {feedback.text}
        </div>
      )}

      <form onSubmit={handleSave} className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="glass-panel rounded-xl p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Settings className="w-4 h-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">Decision Thresholds & Anti-Replay</h3>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-slate-400 mb-1">ALLOW Max Risk (0–100)</label>
              <input
                type="number"
                value={allowThreshold}
                onChange={(e) => setAllowThreshold(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">BLOCK Min Risk (0–100)</label>
              <input
                type="number"
                value={blockThreshold}
                onChange={(e) => setBlockThreshold(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Replay Window (sec)</label>
              <input
                type="number"
                value={replayWindow}
                onChange={(e) => setReplayWindow(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-400 mb-1">Rate Limit Max Cmds</label>
              <input
                type="number"
                value={rateLimitMax}
                onChange={(e) => setRateLimitMax(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
              />
            </div>
          </div>

          <div className="text-xs">
            <label className="block text-slate-400 mb-1">Rate Limit Window (sec)</label>
            <input
              type="number"
              value={rateLimitWindow}
              onChange={(e) => setRateLimitWindow(e.target.value)}
              className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
            />
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white">Cyber-Physical Risk Weights</h3>
          <div className="space-y-3 text-xs">
            {Object.entries(weights).map(([k, v]) => (
              <div key={k} className="flex items-center justify-between gap-3">
                <label className="text-slate-300 capitalize">{k.replace(/_/g, ' ')}</label>
                <input
                  type="number"
                  step="0.05"
                  min="0"
                  max="1"
                  value={v}
                  onChange={(e) => setWeights((prev) => ({ ...prev, [k]: e.target.value }))}
                  className="w-28 px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono text-right"
                />
              </div>
            ))}
          </div>

          <button
            type="submit"
            disabled={busy}
            className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold hover:opacity-95 disabled:opacity-50"
          >
            <Save className="w-4 h-4" />
            {busy ? 'Saving...' : 'Save Policy Configuration'}
          </button>
        </div>
      </form>

      {/* Machine Simulation Limits Overview */}
      <div className="glass-panel rounded-xl p-5 space-y-3">
        <h3 className="text-sm font-semibold text-white">Configured Virtual Machine Simulation Limits</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3 text-xs">
          {machines.map((m) => (
            <div key={m.machine_id} className="p-3 rounded-lg bg-navy-900/70 border border-slate-800 space-y-1">
              <p className="font-semibold text-white">{m.name}</p>
              <p className="font-mono text-[11px] text-cyan-300">{m.machine_id}</p>
              <p className="text-slate-400">Temp: {m.limits?.min_temp ?? 0}–{m.limits?.max_temp ?? 100} °C</p>
              <p className="text-slate-400">Pressure: 0–{m.limits?.max_pressure ?? 10} bar</p>
              <p className="text-slate-400">Vibration: 0–{m.limits?.max_vibration ?? 10} mm/s</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
