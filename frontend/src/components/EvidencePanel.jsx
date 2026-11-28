import { CheckCircle2, ShieldAlert } from 'lucide-react'
import { StatusBadge } from './StatusBadge'

export function EvidencePanel({ title = 'Forensic Decision & Evidence', result }) {
  if (!result) return null
  const evidence = result.evidence || []

  return (
    <div className="glass-panel rounded-xl p-5 border border-cyan-500/20">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-5 h-5 text-cyan-400" />
          <h3 className="text-sm font-semibold text-white">{title}</h3>
        </div>
        <div className="flex items-center gap-2">
          {result.risk_score !== undefined && (
            <span className="text-xs font-mono px-2.5 py-1 rounded bg-navy-900 border border-slate-700 text-slate-200">
              Risk: {result.risk_score}/100
            </span>
          )}
          <StatusBadge value={result.decision} />
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 my-3 text-xs">
        <div className="bg-navy-900/70 rounded-lg p-2.5 border border-slate-800">
          <span className="text-slate-400 block">Agent</span>
          <span className="font-mono text-white">{result.agent_id}</span>
        </div>
        <div className="bg-navy-900/70 rounded-lg p-2.5 border border-slate-800">
          <span className="text-slate-400 block">Machine</span>
          <span className="font-mono text-white">{result.machine_id}</span>
        </div>
        <div className="bg-navy-900/70 rounded-lg p-2.5 border border-slate-800">
          <span className="text-slate-400 block">Operation</span>
          <span className="font-mono text-cyan-300">{result.operation}</span>
        </div>
        <div className="bg-navy-900/70 rounded-lg p-2.5 border border-slate-800">
          <span className="text-slate-400 block">Status</span>
          <span className="font-mono text-slate-200">{result.status}</span>
        </div>
      </div>

      <div className="space-y-1.5 mt-3">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">Supporting Evidence</p>
        {evidence.map((ev, i) => (
          <div key={i} className="flex items-start gap-2 text-xs text-slate-200 bg-navy-900/50 rounded-lg px-3 py-2 border border-slate-800/80">
            <CheckCircle2 className="w-3.5 h-3.5 text-cyan-400 mt-0.5 shrink-0" />
            <span>{ev}</span>
          </div>
        ))}
      </div>

      {result.recommendation && (
        <div className="mt-3 text-xs text-cyan-200 bg-cyan-950/30 border border-cyan-500/25 rounded-lg p-3">
          <span className="font-semibold">Recommendation: </span>
          {result.recommendation}
        </div>
      )}
    </div>
  )
}
