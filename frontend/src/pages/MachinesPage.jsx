import { useState } from 'react'
import { AlertTriangle, Cpu, Gauge, Thermometer, Waves } from 'lucide-react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../services/api'
import { StatusBadge } from '../components/StatusBadge'

const SIM_MODES = [
  { id: 'normal', label: 'Normal Baseline' },
  { id: 'temperature_fluctuation', label: 'Temperature Fluctuation' },
  { id: 'gradual_overheating', label: 'Gradual Overheating' },
  { id: 'pressure_fluctuation', label: 'Pressure Fluctuation' },
  { id: 'excessive_vibration', label: 'Excessive Vibration' },
  { id: 'machine_overload', label: 'Machine Overload' },
  { id: 'sensor_tampering', label: 'Sensor Tampering' },
  { id: 'abnormal_actuator', label: 'Abnormal Actuator Command' },
]

const PREDICTIVE_DATASETS = [
  { id: 'ai4i', label: 'AI4I 2020 Predictive Maintenance (Failure Classification)' },
  { id: 'nasa_cmapss', label: 'NASA CMAPSS (Turbofan RUL Prediction)' },
]

export function MachinesPage({ machines, sensors, onRefresh }) {
  const [selectedMachine, setSelectedMachine] = useState('MACHINE_01')
  const [busyMode, setBusyMode] = useState('')
  const [pmDataset, setPmDataset] = useState('ai4i')
  const [pmBusy, setPmBusy] = useState(false)
  const [pmResult, setPmResult] = useState(null)

  const activeMachineObj = machines.find((m) => m.machine_id === selectedMachine)

  const handleRunPredictiveMaintenance = async () => {
    setPmBusy(true)
    setPmResult(null)
    try {
      const tempK = activeMachineObj ? activeMachineObj.temperature + 273.15 : 300.0
      const payload =
        pmDataset === 'ai4i'
          ? {
              Type: 'M',
              'Air temperature [K]': tempK,
              'Process temperature [K]': tempK + 10.0,
              'Rotational speed [rpm]': 1500,
              'Torque [Nm]': (activeMachineObj?.pressure || 2.5) * 15.0,
              'Tool wear [min]': Math.round((activeMachineObj?.vibration || 1.2) * 40),
            }
          : {
              time_cycles: 100,
              setting_1: 0.002,
              setting_2: 0.0003,
              setting_3: 100.0,
              sensor_2: 642.5,
              sensor_3: 1589.0,
              sensor_4: 1405.0,
              sensor_7: 553.5,
              sensor_11: 47.5,
              sensor_12: 521.5,
            }
      const res = await api.predictMaintenance(pmDataset, payload)
      setPmResult(res)
    } catch (err) {
      setPmResult({ model_available: false, status: 'ERROR', message: err.message })
    } finally {
      setPmBusy(false)
    }
  }

  const triggerMode = async (mode) => {
    setBusyMode(mode)
    try {
      await api.simulateSensor({ machine_id: selectedMachine, mode })
      onRefresh()
    } finally {
      setBusyMode('')
    }
  }

  const series = sensors
    .filter((s) => s.machine_id === selectedMachine)
    .slice(-30)
    .map((s, i) => ({
      idx: i + 1,
      temperature: s.temperature,
      pressure: s.pressure,
      vibration: s.vibration,
      anomaly: Math.round((s.anomaly_score || 0) * 100),
    }))

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-xl font-bold text-white">Virtual Industrial Factory & Sensor Monitoring</h2>
          <p className="text-xs text-slate-400">
            Live virtual telemetry. Thresholds shown are configurable simulation policies, never real industrial safety standards.
          </p>
        </div>
      </div>

      {/* Machine Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {machines.map((m) => {
          const selected = m.machine_id === selectedMachine
          return (
            <div
              key={m.machine_id}
              onClick={() => setSelectedMachine(m.machine_id)}
              className={`cursor-pointer glass-panel rounded-xl p-4 transition-all ${
                selected ? 'border-cyan-400/60 shadow-glow' : 'hover:border-slate-600'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="text-sm font-bold text-white flex items-center gap-1.5">
                    <Cpu className="w-4 h-4 text-cyan-400" />
                    {m.name}
                  </h3>
                  <p className="text-[11px] font-mono text-slate-400">{m.machine_id}</p>
                </div>
                <StatusBadge value={m.operating_condition} />
              </div>

              <div className="mt-4 space-y-2 text-xs font-mono">
                <div className="flex items-center justify-between">
                  <span className="text-slate-400 flex items-center gap-1">
                    <Thermometer className="w-3.5 h-3.5 text-amber-400" /> Temp
                  </span>
                  <span className={m.temperature > m.temp_limit ? 'text-rose-400 font-bold' : 'text-white'}>
                    {m.temperature}°C <span className="text-slate-500">/ {m.temp_limit}°C</span>
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400 flex items-center gap-1">
                    <Gauge className="w-3.5 h-3.5 text-cyan-400" /> Pressure
                  </span>
                  <span className={m.pressure > m.pressure_limit ? 'text-rose-400 font-bold' : 'text-white'}>
                    {m.pressure} bar <span className="text-slate-500">/ {m.pressure_limit}</span>
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400 flex items-center gap-1">
                    <Waves className="w-3.5 h-3.5 text-blue-400" /> Vibration
                  </span>
                  <span className={m.vibration > m.vibration_limit ? 'text-rose-400 font-bold' : 'text-white'}>
                    {m.vibration} mm/s <span className="text-slate-500">/ {m.vibration_limit}</span>
                  </span>
                </div>
              </div>

              <div className="mt-3 pt-2.5 border-t border-slate-800 flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Anomaly Score</span>
                <span className={`font-mono font-bold ${m.anomaly_score >= 0.65 ? 'text-rose-400' : 'text-emerald-400'}`}>
                  {(m.anomaly_score * 100).toFixed(0)}%
                </span>
              </div>
              {m.is_tampered && (
                <div className="mt-2 flex items-center gap-1.5 text-[11px] text-rose-300 bg-rose-500/15 border border-rose-500/35 rounded px-2 py-1">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                  Sensor Tampering Suspected
                </div>
              )}
            </div>
          )
        })}
      </div>

      {/* Live Chart + Fault Injection Controls */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 glass-panel rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-1">
            Live Sensor Stream — {selectedMachine}
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            Auto-updating virtual telemetry feed (Temperature °C, Pressure bar, Vibration mm/s)
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="idx" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: '#070d1f', borderColor: '#1e293b', fontSize: 12 }} />
                <Line type="monotone" dataKey="temperature" name="Temp (°C)" stroke="#f59e0b" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="pressure" name="Pressure (bar)" stroke="#38bdf8" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="vibration" name="Vibration (mm/s)" stroke="#10b981" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-1">Manual Anomaly & Fault Trigger</h3>
          <p className="text-xs text-slate-400 mb-4">
            Inject simulated abnormal machine conditions onto <span className="font-mono text-cyan-300">{selectedMachine}</span>.
          </p>
          <div className="grid grid-cols-1 gap-2">
            {SIM_MODES.map((mode) => (
              <button
                key={mode.id}
                onClick={() => triggerMode(mode.id)}
                disabled={busyMode === mode.id}
                className="w-full text-left px-3 py-2 rounded-lg text-xs font-medium bg-navy-900/80 hover:bg-navy-800 border border-slate-800 hover:border-cyan-500/40 text-slate-200 flex items-center justify-between transition"
              >
                <span>{mode.label}</span>
                <span className="text-[10px] font-mono text-cyan-400">
                  {busyMode === mode.id ? 'ACTIVE...' : 'TRIGGER'}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Predictive Maintenance (Sensor Data Workflow) */}
      <div className="glass-panel rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-white">Predictive Maintenance (Sensor & Time-Series Workflow)</h3>
            <p className="text-xs text-slate-400">
              Dedicated sensor-data inference for AI4I 2020 Predictive Maintenance and NASA CMAPSS RUL Prediction.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={pmDataset}
              onChange={(e) => {
                setPmDataset(e.target.value)
                setPmResult(null)
              }}
              className="px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
            >
              {PREDICTIVE_DATASETS.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.label}
                </option>
              ))}
            </select>
            <button
              onClick={handleRunPredictiveMaintenance}
              disabled={pmBusy}
              className="px-3.5 py-1.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold disabled:opacity-50"
            >
              {pmBusy ? 'Evaluating...' : 'Evaluate Sensor Risk'}
            </button>
          </div>
        </div>

        {pmResult && (
          <div className="p-3.5 rounded-lg bg-navy-900/70 border border-slate-800 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-slate-300 font-semibold">
                {pmDataset === 'ai4i' ? 'AI4I 2020 Failure Prediction' : 'NASA CMAPSS RUL Estimate'}
              </span>
              <StatusBadge value={pmResult.status} />
            </div>
            {!pmResult.model_available ? (
              <p className="text-amber-300">{pmResult.message}</p>
            ) : (
              <pre className="font-mono text-[11px] text-slate-200 whitespace-pre-wrap">
                {JSON.stringify(pmResult, null, 2)}
              </pre>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
