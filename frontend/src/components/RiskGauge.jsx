export function RiskGauge({ score = 0, decision = 'ALLOW' }) {
  const pct = Math.min(100, Math.max(0, Number(score) || 0))
  const color =
    pct >= 75 || decision === 'BLOCK'
      ? '#ef4444'
      : pct >= 35 || decision === 'HUMAN_APPROVAL'
      ? '#f59e0b'
      : '#10b981'

  return (
    <div className="flex flex-col items-center justify-center p-4 rounded-xl bg-navy-900/70 border border-slate-800">
      <div className="relative w-36 h-20 overflow-hidden flex items-end justify-center">
        <div
          className="w-36 h-36 rounded-full border-[12px] border-slate-800"
          style={{
            borderTopColor: color,
            borderRightColor: pct > 50 ? color : '#1e293b',
            transform: `rotate(${(pct / 100) * 180 - 135}deg)`,
            transition: 'transform 0.5s ease',
          }}
        />
        <div className="absolute bottom-0 text-center">
          <span className="text-3xl font-extrabold font-mono" style={{ color }}>
            {pct}
          </span>
          <span className="text-xs text-slate-400 ml-0.5">/100</span>
        </div>
      </div>
      <p className="mt-2 text-xs uppercase tracking-wider text-slate-400">Cyber-Physical Risk Score</p>
    </div>
  )
}
