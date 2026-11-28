export function StatusBadge({ value }) {
  const v = String(value || '').toUpperCase()
  let classes = 'bg-slate-800/80 text-slate-300 border-slate-700'

  if (['ALLOW', 'ALLOWED', 'ACTIVE', 'RUNNING', 'NORMAL', 'APPROVED', 'AVAILABLE', 'TRAINED', 'EXECUTED', 'ASSEMBLY_VALID'].includes(v)) {
    classes = 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
  } else if (['HUMAN_APPROVAL', 'PENDING', 'PENDING_APPROVAL', 'WARNING', 'MEDIUM', 'ELEVATED', 'CALIBRATING', 'READY', 'TRAINING PENDING'].includes(v)) {
    classes = 'bg-amber-500/15 text-amber-300 border-amber-500/40'
  } else if (['BLOCK', 'BLOCKED', 'CRITICAL', 'HIGH', 'REJECTED', 'OVERHEATING', 'OVERLOAD', 'TAMPER_SUSPECTED', 'ACTUATOR_FAULT', 'DEFECT_DETECTED', 'LOGICAL_ANOMALY_DETECTED', 'NOT AVAILABLE', 'NOT TRAINED', 'ALERT'].includes(v)) {
    classes = 'bg-rose-500/15 text-rose-300 border-rose-500/40'
  } else if (['LOW', 'IDLE'].includes(v)) {
    classes = 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
  }

  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-mono font-medium border ${classes}`}>
      {value}
    </span>
  )
}
