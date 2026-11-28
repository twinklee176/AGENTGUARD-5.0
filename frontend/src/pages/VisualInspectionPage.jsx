import { useState } from 'react'
import { Eye, Image as ImageIcon, Loader2, ShieldAlert, Upload } from 'lucide-react'
import { api } from '../services/api'
import { StatusBadge } from '../components/StatusBadge'

const VISUAL_DATASETS = [
  { id: 'neu_surface_defect', label: 'NEU Surface Defect Database (Image Classification)' },
  { id: 'gc10det', label: 'GC10-DET (Industrial Defect Detection)' },
]

export function VisualInspectionPage({ datasets = [], models = [] }) {
  const [datasetId, setDatasetId] = useState('neu_surface_defect')
  const [category, setCategory] = useState('')
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId)
  const selectedModel = models.find((m) => m.dataset_id === datasetId)
  const availableCategories = selectedDataset?.categories || []

  const handleFileChange = (e) => {
    const f = e.target.files?.[0]
    if (!f) return
    setFile(f)
    setPreviewUrl(URL.createObjectURL(f))
    setResult(null)
    setError(null)
  }

  const handlePredict = async (e) => {
    e.preventDefault()
    if (!file) {
      setError('Please select a product image first.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const res = await api.predictVisual(datasetId, category.trim() || null, file)
      setResult(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-xl font-bold text-white">Industrial Visual Inspection</h2>
          <p className="text-xs text-slate-400">
            Separate visual defect pipelines for NEU Surface Defect Database and GC10-DET.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400">Model Status:</span>
          <StatusBadge value={selectedModel?.status || 'NOT TRAINED'} />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <form onSubmit={handlePredict} className="glass-panel rounded-xl p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Eye className="w-4 h-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">Inspection Configuration</h3>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">Dataset Pipeline</label>
            <select
              value={datasetId}
              onChange={(e) => {
                setDatasetId(e.target.value)
                setResult(null)
              }}
              className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white"
            >
              {VISUAL_DATASETS.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">Product Category</label>
            <input
              type="text"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              placeholder="e.g. crazing, inclusion, scratches"
              list="visual-cats"
              className="w-full px-3 py-2 rounded-lg bg-navy-900 border border-slate-700 text-xs text-white font-mono"
            />
            <datalist id="visual-cats">
              {availableCategories.map((c) => (
                <option key={c} value={c} />
              ))}
            </datalist>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">Product Image</label>
            <label className="flex flex-col items-center justify-center p-5 rounded-lg border border-dashed border-slate-700 bg-navy-900/50 hover:border-cyan-500/50 cursor-pointer transition-colors">
              <Upload className="w-6 h-6 text-cyan-400 mb-2" />
              <span className="text-xs text-slate-300 text-center">
                {file ? file.name : 'Click to upload PNG/JPG industrial image'}
              </span>
              <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" />
            </label>
          </div>

          {error && (
            <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={busy || !file}
            className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 text-white text-xs font-semibold hover:opacity-95 disabled:opacity-50"
          >
            {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Eye className="w-4 h-4" />}
            Run Anomaly Detection
          </button>

          <p className="text-[11px] text-slate-500 leading-relaxed">
            Models are never fabricated. If a dataset has not been loaded and trained in Dataset & Model Management, the gateway explicitly reports MODEL_UNAVAILABLE.
          </p>
        </form>

        <div className="lg:col-span-2 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="glass-panel rounded-xl p-4">
              <p className="text-xs font-semibold text-slate-300 mb-3 flex items-center gap-2">
                <ImageIcon className="w-4 h-4 text-cyan-400" />
                Original Input Image
              </p>
              <div className="h-64 rounded-lg bg-navy-900/80 border border-slate-800 flex items-center justify-center overflow-hidden">
                {previewUrl ? (
                  <img src={previewUrl} alt="Input product" className="max-h-full max-w-full object-contain" />
                ) : (
                  <span className="text-xs text-slate-500">No image uploaded</span>
                )}
              </div>
            </div>

            <div className="glass-panel rounded-xl p-4">
              <p className="text-xs font-semibold text-slate-300 mb-3 flex items-center gap-2">
                <ShieldAlert className="w-4 h-4 text-amber-400" />
                Anomaly Heatmap & Localization
              </p>
              <div className="h-64 rounded-lg bg-navy-900/80 border border-slate-800 flex items-center justify-center overflow-hidden">
                {result?.heatmap_data_url ? (
                  <img src={result.heatmap_data_url} alt="Anomaly heatmap" className="max-h-full max-w-full object-contain" />
                ) : (
                  <span className="text-xs text-slate-500 text-center px-4">
                    {result && !result.model_available
                      ? 'Model not trained yet — no heatmap generated.'
                      : 'Run inspection to generate anomaly map'}
                  </span>
                )}
              </div>
            </div>
          </div>

          {result && (
            <div className="glass-panel rounded-xl p-5 space-y-3 border border-cyan-500/20">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-white">Inspection Result</h3>
                <StatusBadge value={result.status} />
              </div>

              {!result.model_available ? (
                <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/30 text-xs text-amber-200">
                  {result.message}
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                    <div className="p-2.5 rounded-lg bg-navy-900/70 border border-slate-800">
                      <span className="text-slate-400 block">Predicted Class</span>
                      <span className="font-mono text-cyan-300 font-bold">{result.predicted_class || 'N/A'}</span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-navy-900/70 border border-slate-800">
                      <span className="text-slate-400 block">Confidence / Score</span>
                      <span className="font-mono text-white font-bold">{result.confidence ?? result.anomaly_score}</span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-navy-900/70 border border-slate-800">
                      <span className="text-slate-400 block">Model Version</span>
                      <span className="font-mono text-slate-200">{result.model_version || 'v1.0.0'}</span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-navy-900/70 border border-slate-800">
                      <span className="text-slate-400 block">Inference Time</span>
                      <span className="font-mono text-slate-200">{result.inference_time_ms} ms</span>
                    </div>
                  </div>
                  {result.heatmap_label && (
                    <p className="text-[11px] text-amber-300/90 font-mono">
                      {result.heatmap_label}
                    </p>
                  )}
                  <p className="text-xs text-slate-300 bg-navy-900/60 p-3 rounded-lg border border-slate-800">
                    {result.explanation}
                  </p>
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
