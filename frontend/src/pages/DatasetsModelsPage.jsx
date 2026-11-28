import { useState } from 'react'
import { Cpu, Database, FolderSync, Play, Upload } from 'lucide-react'
import { api } from '../services/api'
import { StatusBadge } from '../components/StatusBadge'

export function DatasetsModelsPage({ datasets = [], models = [], onRefresh }) {
  const [busyId, setBusyId] = useState(null)
  const [pathDrafts, setPathDrafts] = useState({})
  const [uploadCategory, setUploadCategory] = useState('')
  const [uploadSplit, setUploadSplit] = useState('train')
  const [sampleLimit, setSampleLimit] = useState('300')
  const [epochs, setEpochs] = useState('5')
  const [feedback, setFeedback] = useState(null)

  const handleScan = async () => {
    setBusyId('scan')
    setFeedback(null)
    try {
      await api.scanDatasets()
      await onRefresh?.()
      setFeedback({ type: 'success', text: 'Dataset folders and trained model artifacts rescanned.' })
    } catch (err) {
      setFeedback({ type: 'error', text: err.message })
    } finally {
      setBusyId(null)
    }
  }

  const handleUpdatePath = async (datasetId) => {
    const p = pathDrafts[datasetId]
    if (!p?.trim()) return
    setBusyId(`path-${datasetId}`)
    setFeedback(null)
    try {
      await api.updateDatasetPath(datasetId, p.trim())
      await onRefresh?.()
      setFeedback({ type: 'success', text: `Updated path for ${datasetId}.` })
    } catch (err) {
      setFeedback({ type: 'error', text: err.message })
    } finally {
      setBusyId(null)
    }
  }

  const handleUpload = async (datasetId, file) => {
    if (!file) return
    setBusyId(`upload-${datasetId}`)
    setFeedback(null)
    try {
      await api.uploadDatasetFile(datasetId, file, uploadCategory, uploadSplit)
      await onRefresh?.()
      setFeedback({ type: 'success', text: `Uploaded ${file.name} to ${datasetId}.` })
    } catch (err) {
      setFeedback({ type: 'error', text: err.message })
    } finally {
      setBusyId(null)
    }
  }

  const handleTrain = async (datasetId) => {
    setBusyId(`train-${datasetId}`)
    setFeedback(null)
    try {
      const res = await api.trainDataset(datasetId, {
        sample_limit: sampleLimit ? Number(sampleLimit) : undefined,
        epochs: epochs ? Number(epochs) : 5,
        background: true,
      })
      await onRefresh?.()
      setFeedback({ type: 'success', text: `Queued sequential training for ${datasetId} (${res.mode || 'started'}).` })
    } catch (err) {
      setFeedback({ type: 'error', text: err.message })
    } finally {
      setBusyId(null)
    }
  }

  const handleCancel = async (datasetId) => {
    try {
      await api.cancelTraining(datasetId)
      await onRefresh?.()
      setFeedback({ type: 'success', text: `Cancellation requested for ${datasetId}.` })
    } catch (err) {
      setFeedback({ type: 'error', text: err.message })
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-white">Dataset & Model Management</h2>
          <p className="text-xs text-slate-400">
            Four separate industrial ML pipelines (NEU Surface Defect Database, GC10-DET, AI4I 2020 Predictive Maintenance, NASA CMAPSS). Unavailable datasets show NOT DOWNLOADED and never fabricate metrics.
          </p>
        </div>
        <button
          onClick={handleScan}
          disabled={busyId === 'scan'}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-navy-800 hover:bg-navy-700 border border-slate-700 text-xs font-semibold text-white"
        >
          <FolderSync className="w-4 h-4 text-cyan-400" />
          {busyId === 'scan' ? 'Scanning...' : 'Rescan Disk & Models'}
        </button>
      </div>

      {/* Upload & Training Controls */}
      <div className="glass-panel rounded-xl p-4 grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs">
        <div>
          <label className="block text-slate-400 mb-1">Visual Class / Category (NEU / GC10-DET)</label>
          <input
            type="text"
            value={uploadCategory}
            onChange={(e) => setUploadCategory(e.target.value)}
            placeholder="e.g. crazing, scratches"
            className="w-full px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
          />
        </div>
        <div>
          <label className="block text-slate-400 mb-1">Upload Split Subfolder</label>
          <input
            type="text"
            value={uploadSplit}
            onChange={(e) => setUploadSplit(e.target.value)}
            className="w-full px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
          />
        </div>
        <div>
          <label className="block text-slate-400 mb-1">Sample Limit (optional)</label>
          <input
            type="number"
            value={sampleLimit}
            onChange={(e) => setSampleLimit(e.target.value)}
            placeholder="Full dataset"
            className="w-full px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
          />
        </div>
        <div>
          <label className="block text-slate-400 mb-1">Epochs (Visual CNN)</label>
          <input
            type="number"
            min="1"
            max="50"
            value={epochs}
            onChange={(e) => setEpochs(e.target.value)}
            className="w-full px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-white font-mono"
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

      {/* Datasets Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        {datasets.map((ds) => {
          const evalStatus = ds.evaluation_results?.status
          return (
            <div key={ds.dataset_id} className="glass-panel rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <Database className="w-4 h-4 text-cyan-400" />
                    <h3 className="text-sm font-bold text-white">{ds.name}</h3>
                  </div>
                  <p className="text-xs text-slate-400 mt-0.5">{ds.category}</p>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge value={ds.availability_status} />
                  <StatusBadge value={ds.model_status} />
                </div>
              </div>

              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="p-2.5 rounded-lg bg-navy-900/70 border border-slate-800">
                  <span className="text-slate-400 block">Samples</span>
                  <span className="font-mono text-white font-semibold">{ds.num_samples}</span>
                </div>
                <div className="p-2.5 rounded-lg bg-navy-900/70 border border-slate-800">
                  <span className="text-slate-400 block">Features</span>
                  <span className="font-mono text-white font-semibold">{ds.num_features}</span>
                </div>
                <div className="p-2.5 rounded-lg bg-navy-900/70 border border-slate-800">
                  <span className="text-slate-400 block">Training</span>
                  <span className="font-mono text-cyan-300">{ds.training_status}</span>
                </div>
              </div>

              {ds.categories?.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {ds.categories.map((c) => (
                    <span key={c} className="px-2 py-0.5 rounded text-[11px] font-mono bg-navy-900 border border-slate-700 text-slate-300">
                      {c}
                    </span>
                  ))}
                </div>
              )}

              <div className="flex gap-2">
                <input
                  type="text"
                  value={pathDrafts[ds.dataset_id] ?? ds.path}
                  onChange={(e) => setPathDrafts((p) => ({ ...p, [ds.dataset_id]: e.target.value }))}
                  className="flex-1 px-3 py-1.5 rounded-lg bg-navy-900 border border-slate-700 text-[11px] text-slate-200 font-mono"
                />
                <button
                  onClick={() => handleUpdatePath(ds.dataset_id)}
                  disabled={busyId === `path-${ds.dataset_id}`}
                  className="px-3 py-1.5 rounded-lg bg-navy-800 border border-slate-700 text-xs text-slate-200 hover:bg-navy-700"
                >
                  Set Path
                </button>
              </div>

              <div className="p-3 rounded-lg bg-navy-900/60 border border-slate-800 text-xs">
                <span className="text-slate-400 font-semibold block mb-1">Evaluation Results</span>
                {evalStatus === 'NOT EVALUATED' ? (
                  <span className="font-mono text-amber-300">NOT EVALUATED</span>
                ) : (
                  <pre className="font-mono text-[11px] text-slate-200 whitespace-pre-wrap">
                    {JSON.stringify(ds.evaluation_results, null, 2)}
                  </pre>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <label className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-navy-800 hover:bg-navy-700 border border-slate-700 text-xs text-slate-200 cursor-pointer">
                  <Upload className="w-3.5 h-3.5 text-cyan-400" />
                  Upload File / Zip
                  <input
                    type="file"
                    onChange={(e) => handleUpload(ds.dataset_id, e.target.files?.[0])}
                    className="hidden"
                  />
                </label>

                <div className="flex items-center gap-2">
                  {ds.training_status === 'TRAINING' && (
                    <button
                      onClick={() => handleCancel(ds.dataset_id)}
                      className="px-3 py-1.5 rounded-lg bg-rose-500/20 border border-rose-500/40 text-rose-300 text-xs font-semibold hover:bg-rose-500/30"
                    >
                      Cancel
                    </button>
                  )}
                  <button
                    onClick={() => handleTrain(ds.dataset_id)}
                    disabled={busyId === `train-${ds.dataset_id}` || ds.availability_status === 'NOT DOWNLOADED'}
                    className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold disabled:opacity-40"
                  >
                    <Play className="w-3.5 h-3.5" />
                    {busyId === `train-${ds.dataset_id}` || ds.training_status === 'TRAINING' ? 'Training...' : 'Train & Evaluate'}
                  </button>
                </div>
              </div>
            </div>
          )
        })}
      </div>

      {/* Models Table */}
      <div className="glass-panel rounded-xl overflow-hidden">
        <div className="px-5 py-3 border-b border-slate-800 flex items-center gap-2">
          <Cpu className="w-4 h-4 text-cyan-400" />
          <h3 className="text-sm font-semibold text-white">Registered ML Models</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-navy-900/80 text-slate-400 border-b border-slate-800">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Dataset</th>
                <th className="px-4 py-3">Algorithm</th>
                <th className="px-4 py-3">Version</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Last Trained</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {models.map((m) => (
                <tr key={m.model_id}>
                  <td className="px-4 py-2.5 font-semibold text-white">{m.name}</td>
                  <td className="px-4 py-2.5 font-mono text-cyan-300">{m.dataset_id}</td>
                  <td className="px-4 py-2.5 text-slate-300">{m.algorithm}</td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">{m.version}</td>
                  <td className="px-4 py-2.5"><StatusBadge value={m.status} /></td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">
                    {m.last_trained_at ? new Date(m.last_trained_at).toLocaleString() : 'Never'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
