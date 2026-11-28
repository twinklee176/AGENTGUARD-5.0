import { useCallback, useEffect, useState } from 'react'
import { api } from '../services/api'
import { connectGatewayWebSocket } from '../services/ws'

export function useAgentGuard() {
  const [status, setStatus] = useState(null)
  const [agents, setAgents] = useState([])
  const [machines, setMachines] = useState([])
  const [sensors, setSensors] = useState([])
  const [threats, setThreats] = useState([])
  const [approvals, setApprovals] = useState([])
  const [logs, setLogs] = useState([])
  const [datasets, setDatasets] = useState([])
  const [models, setModels] = useState([])
  const [policy, setPolicy] = useState(null)
  const [wsConnected, setWsConnected] = useState(false)
  const [liveAlerts, setLiveAlerts] = useState([])
  const [loading, setLoading] = useState(true)

  const refreshAll = useCallback(async () => {
    try {
      const [st, ag, mc, sn, th, ap, lg, ds, md, pol] = await Promise.all([
        api.getStatus(),
        api.getAgents(),
        api.getMachines(),
        api.getSensors(null, 120),
        api.getThreats(60),
        api.getApprovals(),
        api.getLogs({ limit: 120 }),
        api.getDatasets(),
        api.getModels(),
        api.getPolicy(),
      ])
      setStatus(st)
      setAgents(ag.agents || [])
      setMachines(mc.machines || [])
      setSensors(sn.readings || [])
      setThreats(th.threats || [])
      setApprovals(ap.approvals || [])
      setLogs(lg.logs || [])
      setDatasets(ds.datasets || [])
      setModels(md.models || [])
      setPolicy(pol.policy || null)
    } catch (err) {
      console.error('Failed to load AGENTGUARD state:', err)
    } finally {
      setLoading(false)
    }
  }, [])

  const refreshOperational = useCallback(async () => {
    try {
      const [st, ag, mc, sn, th, ap, lg] = await Promise.all([
        api.getStatus(),
        api.getAgents(),
        api.getMachines(),
        api.getSensors(null, 120),
        api.getThreats(60),
        api.getApprovals(),
        api.getLogs({ limit: 120 }),
      ])
      setStatus(st)
      setAgents(ag.agents || [])
      setMachines(mc.machines || [])
      setSensors(sn.readings || [])
      setThreats(th.threats || [])
      setApprovals(ap.approvals || [])
      setLogs(lg.logs || [])
    } catch {
      // ignore transient poll error
    }
  }, [])

  useEffect(() => {
    refreshAll()
  }, [refreshAll])

  useEffect(() => {
    const cleanup = connectGatewayWebSocket(
      (msg) => {
        if (msg.type === 'sensor_tick' && msg.data?.machines) {
          setMachines((prev) =>
            prev.map((m) => {
              const upd = msg.data.machines.find((u) => u.machine_id === m.machine_id)
              return upd ? { ...m, ...upd } : m
            }),
          )
          setSensors((prev) => {
            const added = msg.data.machines.map((u) => ({
              machine_id: u.machine_id,
              timestamp: u.timestamp,
              temperature: u.temperature,
              pressure: u.pressure,
              vibration: u.vibration,
              anomaly_score: u.anomaly_score,
              is_anomalous: u.is_anomalous,
              is_tampered: u.is_tampered,
            }))
            return [...prev.slice(-140), ...added]
          })
        } else {
          if (msg.type === 'attack_simulated' || msg.type === 'gateway_decision' || msg.type === 'sensor_alert') {
            setLiveAlerts((prev) => [
              { id: Date.now() + Math.random(), type: msg.type, data: msg.data },
              ...prev.slice(0, 4),
            ])
          }
          refreshOperational()
        }
      },
      setWsConnected,
    )
    return cleanup
  }, [refreshOperational])

  const dismissAlert = (id) => {
    setLiveAlerts((prev) => prev.filter((a) => a.id !== id))
  }

  return {
    status,
    agents,
    machines,
    sensors,
    threats,
    approvals,
    logs,
    datasets,
    models,
    policy,
    wsConnected,
    liveAlerts,
    loading,
    refreshAll,
    refreshOperational,
    dismissAlert,
  }
}
