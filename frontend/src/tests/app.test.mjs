import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import test from 'node:test'

const srcRoot = resolve(import.meta.dirname, '..')

const REQUIRED_PAGES = [
  'OverviewPage.jsx',
  'AgentsPage.jsx',
  'MachinesPage.jsx',
  'ThreatsPage.jsx',
  'VisualInspectionPage.jsx',
  'RiskAnalysisPage.jsx',
  'HumanApprovalPage.jsx',
  'AttackSimulatorPage.jsx',
  'AuditLogsPage.jsx',
  'DatasetsModelsPage.jsx',
  'SettingsPage.jsx',
]

test('all 11 required dashboard pages exist', () => {
  for (const page of REQUIRED_PAGES) {
    const p = resolve(srcRoot, 'pages', page)
    assert.equal(existsSync(p), true, `Missing page: ${page}`)
  }
})

test('App.jsx and main.jsx exist and wire AGENTGUARD 5.0', () => {
  const appPath = resolve(srcRoot, 'App.jsx')
  const mainPath = resolve(srcRoot, 'main.jsx')
  assert.equal(existsSync(appPath), true, 'Missing App.jsx')
  assert.equal(existsSync(mainPath), true, 'Missing main.jsx')

  const appSrc = readFileSync(appPath, 'utf8')
  assert.ok(appSrc.includes('DashboardLayout'), 'App.jsx must render DashboardLayout')
  assert.ok(appSrc.includes('useAgentGuard'), 'App.jsx must use useAgentGuard hook')
})

test('branding uses AGENTGUARD 5.0 consistently without forbidden branding', () => {
  const layoutSrc = readFileSync(resolve(srcRoot, 'layouts', 'DashboardLayout.jsx'), 'utf8')
  assert.ok(layoutSrc.includes('AGENTGUARD 5.0'))
  assert.equal(layoutSrc.toUpperCase().includes('SENTRIX'), false)
})
