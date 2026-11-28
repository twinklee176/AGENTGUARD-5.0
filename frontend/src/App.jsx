import { useState } from 'react'
import { DashboardLayout } from './layouts/DashboardLayout'
import { useAgentGuard } from './hooks/useAgentGuard'
import { OverviewPage } from './pages/OverviewPage'
import { AgentsPage } from './pages/AgentsPage'
import { MachinesPage } from './pages/MachinesPage'
import { ThreatsPage } from './pages/ThreatsPage'
import { VisualInspectionPage } from './pages/VisualInspectionPage'
import { RiskAnalysisPage } from './pages/RiskAnalysisPage'
import { HumanApprovalPage } from './pages/HumanApprovalPage'
import { AttackSimulatorPage } from './pages/AttackSimulatorPage'
import { AuditLogsPage } from './pages/AuditLogsPage'
import { DatasetsModelsPage } from './pages/DatasetsModelsPage'
import { SettingsPage } from './pages/SettingsPage'
import { api } from './services/api'

export default function App() {
  const [activePage, setActivePage] = useState('overview')
  const [demoBusy, setDemoBusy] = useState(false)
  const [demoResult, setDemoResult] = useState(null)

  const {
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
    dismissAlert,
    loading,
    refreshAll,
    refreshOperational,
  } = useAgentGuard()

  const pendingCount = approvals.filter((a) => a.status === 'PENDING').length

  const handleRunDemo = async () => {
    setDemoBusy(true)
    try {
      const res = await api.runDemo()
      setDemoResult(res)
      await refreshOperational()
    } catch (err) {
      console.error('Demo run failed:', err)
    } finally {
      setDemoBusy(false)
    }
  }

  const handleResetFactory = async () => {
    setDemoBusy(true)
    try {
      await api.resetFactory()
      setDemoResult(null)
      await refreshOperational()
    } catch (err) {
      console.error('Factory reset failed:', err)
    } finally {
      setDemoBusy(false)
    }
  }

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return (
          <OverviewPage
            status={status}
            agents={agents}
            machines={machines}
            sensors={sensors}
            threats={threats}
            onNavigate={setActivePage}
          />
        )
      case 'agents':
        return <AgentsPage agents={agents} onRefresh={refreshOperational} />
      case 'machines':
        return <MachinesPage machines={machines} sensors={sensors} onRefresh={refreshOperational} />
      case 'threats':
        return <ThreatsPage threats={threats} />
      case 'inspection':
        return <VisualInspectionPage datasets={datasets} models={models} />
      case 'risk':
        return <RiskAnalysisPage agents={agents} machines={machines} />
      case 'approvals':
        return <HumanApprovalPage approvals={approvals} onRefresh={refreshOperational} />
      case 'attacks':
        return (
          <AttackSimulatorPage
            agents={agents}
            machines={machines}
            onRefresh={refreshOperational}
            onRunDemo={handleRunDemo}
            demoBusy={demoBusy}
            demoResult={demoResult}
          />
        )
      case 'logs':
        return <AuditLogsPage logs={logs} agents={agents} machines={machines} />
      case 'datasets':
        return <DatasetsModelsPage datasets={datasets} models={models} onRefresh={refreshAll} />
      case 'settings':
        return (
          <SettingsPage
            policy={policy}
            machines={machines}
            onRefresh={refreshAll}
            onResetFactory={handleResetFactory}
          />
        )
      default:
        return (
          <OverviewPage
            status={status}
            agents={agents}
            machines={machines}
            sensors={sensors}
            threats={threats}
            onNavigate={setActivePage}
          />
        )
    }
  }

  return (
    <DashboardLayout
      activePage={activePage}
      setActivePage={setActivePage}
      wsConnected={wsConnected}
      pendingCount={pendingCount}
      liveAlerts={liveAlerts}
      dismissAlert={dismissAlert}
      onRunDemo={handleRunDemo}
      onResetFactory={handleResetFactory}
      demoBusy={demoBusy}
    >
      {loading ? (
        <div className="flex items-center justify-center h-64 text-sm text-slate-400 font-mono">
          Initializing AGENTGUARD 5.0 Security Gateway...
        </div>
      ) : (
        renderPage()
      )}
    </DashboardLayout>
  )
}
