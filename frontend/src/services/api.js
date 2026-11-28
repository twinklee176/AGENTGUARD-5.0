const API_BASE = '/api'

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options)
  const contentType = res.headers.get('content-type') || ''
  const data = contentType.includes('application/json') ? await res.json() : await res.text()
  if (!res.ok) {
    const detail = typeof data === 'object' && data?.detail ? data.detail : `HTTP ${res.status}`
    throw new Error(detail)
  }
  return data
}

export const api = {
  getStatus: () => request('/status'),
  getAgents: () => request('/agents'),
  getMachines: () => request('/machines'),
  getSensors: (machineId, limit = 80) =>
    request(`/sensors?${machineId ? `machine_id=${encodeURIComponent(machineId)}&` : ''}limit=${limit}`),
  getThreats: (limit = 60) => request(`/threats?limit=${limit}`),
  getApprovals: () => request('/approvals'),
  getLogs: (params = {}) => {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v) qs.set(k, v)
    })
    return request(`/logs?${qs.toString()}`)
  },
  getDatasets: () => request('/datasets'),
  getModels: () => request('/models'),
  getAttackCatalog: () => request('/attacks/catalog'),
  getPolicy: () => request('/policy'),

  authenticateAgent: (payload) =>
    request('/agents/authenticate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  submitCommand: (payload) =>
    request('/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  simulateAttack: (payload) =>
    request('/attacks/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  simulateSensor: (payload) =>
    request('/sensors/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  approveCommand: (id, payload) =>
    request(`/approvals/${id}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  rejectCommand: (id, payload) =>
    request(`/approvals/${id}/reject`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  analyzeRisk: (payload) =>
    request('/risk/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  whatIfSimulation: (payload) =>
    request('/simulation/what-if', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  predictVisual: (datasetId, category, file) => {
    const fd = new FormData()
    fd.append('dataset_id', datasetId)
    if (category) fd.append('category', category)
    fd.append('file', file)
    return request('/inspection/predict', { method: 'POST', body: fd })
  },

  predictMaintenance: (datasetId, sensorData) =>
    request('/maintenance/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id: datasetId, sensor_data: sensorData }),
    }),

  scanDatasets: () => request('/datasets/refresh', { method: 'POST' }),

  updateDatasetPath: (datasetId, path) =>
    request(`/datasets/${datasetId}/path`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    }),

  uploadDatasetFile: (datasetId, file, category, split) => {
    const fd = new FormData()
    fd.append('file', file)
    if (category) fd.append('category', category)
    if (split) fd.append('split', split)
    return request(`/datasets/${datasetId}/upload`, { method: 'POST', body: fd })
  },

  trainDataset: (datasetId, opts = {}) => {
    const params = new URLSearchParams()
    if (opts.sample_limit) params.set('sample_limit', String(opts.sample_limit))
    if (opts.image_size) params.set('image_size', String(opts.image_size))
    if (opts.batch_size) params.set('batch_size', String(opts.batch_size))
    if (opts.epochs) params.set('epochs', String(opts.epochs))
    if (opts.background !== undefined) params.set('background', String(opts.background))
    const qs = params.toString()
    return request(`/datasets/${datasetId}/train${qs ? `?${qs}` : ''}`, {
      method: 'POST',
    })
  },

  cancelTraining: (datasetId) =>
    request(`/datasets/${datasetId}/cancel`, { method: 'POST' }),

  getDatasetLogs: (datasetId) => request(`/datasets/${datasetId}/logs`),

  getTrainingReport: () => request('/reports/training'),

  loadModel: (datasetId) => request(`/models/${datasetId}/load`, { method: 'POST' }),

  unloadModel: (datasetId) => request(`/models/${datasetId}/unload`, { method: 'POST' }),

  updatePolicy: (payload) =>
    request('/policy', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  updateMachineLimits: (machineId, payload) =>
    request(`/machines/${machineId}/limits`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  runDemo: () => request('/demo/run', { method: 'POST' }),
  resetFactory: () => request('/factory/reset', { method: 'POST' }),
}
