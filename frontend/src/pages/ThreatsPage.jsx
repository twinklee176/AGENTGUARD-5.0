import { ShieldAlert } from 'lucide-react'
import { StatusBadge } from '../components/StatusBadge'

export function ThreatsPage({ threats }) {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-white">Threat Detection & Forensic Feed</h2>
        <p className="text-xs text-slate-400">
          Explainable security events combining RBAC enforcement, rule-based prompt guards, and sensor anomaly detectors.
        </p>
      </div>

      <div className="space-y-3">
        {threats.length === 0 ? (
          <div className="glass-panel rounded-xl p-10 text-center text-xs text-slate-400">
            No threats or alerts detected yet. Use Attack Simulator or Machine Monitoring to test detection.
          </div>
        ) : (
          threats.map((t) => (
            <div key={t.event_id} className="glass-panel rounded-xl p-5 space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="flex items-start gap-3">
                  <div className="p-2 rounded-lg bg-rose-500/10 border border-rose-500/30 mt-0.5">
                    <ShieldAlert className="w-4 h-4 text-rose-400" />
                  </div>
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm font-bold text-white">{t.title}</h3>
                      <StatusBadge value={t.severity} />
                      <StatusBadge value={t.decision} />
                    </div>
                    <p className="text-xs text-slate-300 mt-1">{t.description}</p>
                    <div className="flex flex-wrap gap-3 mt-1.5 text-[11px] font-mono text-slate-400">
                      <span>Event: {t.event_id}</span>
                      {t.agent_id && <span>Agent: {t.agent_id}</span>}
                      {t.machine_id && <span>Machine: {t.machine_id}</span>}
                      <span>Source: {t.detection_source}</span>
                      <span>Risk: {t.risk_score}/100</span>
                    </div>
                  </div>
                </div>
                <span className="text-[11px] font-mono text-slate-500">
                  {new Date(t.created_at).toLocaleString()}
                </span>
              </div>

              {t.evidence?.length > 0 && (
                <div className="bg-navy-900/70 rounded-lg p-3 border border-slate-800 space-y-1">
                  <p className="text-[11px] uppercase tracking-wider font-semibold text-slate-400">Evidence</p>
                  {t.evidence.map((e, idx) => (
                    <p key={idx} className="text-xs text-slate-200">• {e}</p>
                  ))}
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  )
}
