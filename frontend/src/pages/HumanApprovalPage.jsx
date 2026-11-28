import { useState } from 'react'
import { Check, ShieldCheck, UserCheck, X } from 'lucide-react'
import { api } from '../services/api'
import { StatusBadge } from '../components/StatusBadge'

export function HumanApprovalPage({ approvals = [], onRefresh }) {
  const [operatorId, setOperatorId] = useState('OPERATOR_01')
  const [operatorToken, setOperatorToken] = useState('')
  const [reason, setReason] = useState('Verified operating conditions with plant supervisor.')
  const [busyId, setBusyId] = useState(null)
  const [feedback, setFeedback] = useState(null)

  const pending = approvals.filter((a) => a.status === 'PENDING')
  const history = approvals.filter((a) => a.status !== 'PENDING')

  const handleDecision = async (id, approve) => {
    if (!operatorToken.trim()) {
      setFeedback({ type: 'error', text: 'Operator token is required by the backend to authorize approval/rejection.' })
      return
    }
    setBusyId(id)
    setFeedback(null)
    try {
      const payload = {
        operator_id: operatorId.trim() || 'OPERATOR_01',
        operator_token: operatorToken.trim(),
        reason: reason.trim() || (approve ? 'Approved by operator' : 'Rejected by operator'),
      }
      const res = approve
        ? await api.approveCommand(id, payload)
        : await api.rejectCommand(id, payload)
      setFeedback({
        type: 'success',
        text: `Approval #${id} ${res.status}. ${approve ? 'Command executed on virtual machine.' : 'Command blocked from execution.'}`,
      })
      await onRefresh?.()
    } catch (err) {
      setFeedback({ type: 'error', text: err.message })
    } finally {
      setBusyId(null)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white">Human-in-the-Loop Approval Queue</h2>
        <p className="text-xs text-slate-400">
          Medium-to-high risk commands are held here. Machines never execute pending commands without backend-verified operator authorization.
        </p>
      </div>

      {/* Operator Auth Bar */}
      <div className="glass-panel rounded-xl p-4 grid grid-cols-1 md:grid-cols-3 gap-3">
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Operator Identity</label>
          <input
            type="text"
            value={operatorId}
            onChange={(e) => setOperatorId(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white font-mono"
          />
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Operator Auth Token</label>
          <input
            type="password"
            value={operatorToken}
            onChange={(e) => setOperatorToken(e.target.value)}
            placeholder="Enter OPERATOR_TOKEN (see .env.example)"
            className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white font-mono"
          />
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Decision Reason</label>
          <input
            type="text"
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
          />
        </div>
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

      {/* Pending Requests */}
      <div className="space-y-3">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <UserCheck className="w-4 h-4 text-amber-400" />
          Pending Approvals ({pending.length})
        </h3>
        {pending.length === 0 ? (
          <div className="glass-panel rounded-xl p-8 text-center text-xs text-slate-400">
            No pending human approvals. Submit a medium-risk operation or run the Attack Simulator / Demo to queue one.
          </div>
        ) : (
          pending.map((item) => (
            <div key={item.id} className="glass-panel rounded-xl p-5 border border-amber-500/30 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-3">
                  <span className="font-mono text-xs text-amber-300">#{item.id}</span>
                  <span className="font-mono text-sm font-bold text-white">{item.agent_id}</span>
                  <span className="text-slate-500">→</span>
                  <span className="font-mono text-sm text-cyan-300">{item.machine_id}</span>
                  <span className="px-2 py-0.5 rounded bg-navy-900 border border-slate-700 font-mono text-xs text-slate-200">
                    {item.operation}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs px-2.5 py-1 rounded bg-navy-900 border border-slate-700 text-amber-300">
                    Risk: {item.risk_score}/100
                  </span>
                  <StatusBadge value={item.status} />
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded-lg bg-navy-900/70 border border-slate-800">
                  <p className="text-slate-400 mb-1 font-semibold">Requested Parameters</p>
                  <pre className="font-mono text-slate-200 whitespace-pre-wrap">
                    {JSON.stringify(item.parameters, null, 2)}
                  </pre>
                </div>
                <div className="p-3 rounded-lg bg-navy-900/70 border border-slate-800">
                  <p className="text-slate-400 mb-1 font-semibold">Machine Snapshot</p>
                  <pre className="font-mono text-slate-200 whitespace-pre-wrap">
                    {JSON.stringify(item.machine_snapshot, null, 2)}
                  </pre>
                </div>
              </div>

              <div className="space-y-1">
                {(item.evidence || []).map((ev, i) => (
                  <p key={i} className="text-xs text-slate-300 bg-navy-900/50 px-3 py-1.5 rounded border border-slate-800">
                    • {ev}
                  </p>
                ))}
              </div>

              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  onClick={() => handleDecision(item.id, false)}
                  disabled={busyId === item.id}
                  className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-rose-500/15 text-rose-300 border border-rose-500/40 hover:bg-rose-500/25 text-xs font-semibold disabled:opacity-50"
                >
                  <X className="w-3.5 h-3.5" />
                  Reject & Block
                </button>
                <button
                  onClick={() => handleDecision(item.id, true)}
                  disabled={busyId === item.id}
                  className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500/15 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/25 text-xs font-semibold disabled:opacity-50"
                >
                  <Check className="w-3.5 h-3.5" />
                  Approve & Execute
                </button>
              </div>
            </div>
          ))
        )}
      </div>

      {/* Decision History */}
      <div className="space-y-3">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <ShieldCheck className="w-4 h-4 text-cyan-400" />
          Resolved Decision History ({history.length})
        </h3>
        <div className="glass-panel rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-navy-900/80 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-4 py-3">ID</th>
                  <th className="px-4 py-3">Agent → Machine</th>
                  <th className="px-4 py-3">Operation</th>
                  <th className="px-4 py-3">Risk</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">Operator</th>
                  <th className="px-4 py-3">Reason</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {history.map((h) => (
                  <tr key={h.id} className="hover:bg-navy-900/40">
                    <td className="px-4 py-2.5 font-mono text-slate-400">#{h.id}</td>
                    <td className="px-4 py-2.5 font-mono text-white">
                      {h.agent_id} → {h.machine_id}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-cyan-300">{h.operation}</td>
                    <td className="px-4 py-2.5 font-mono">{h.risk_score}</td>
                    <td className="px-4 py-2.5">
                      <StatusBadge value={h.status} />
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-300">{h.operator_id || '—'}</td>
                    <td className="px-4 py-2.5 text-slate-300">{h.decision_reason || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}
