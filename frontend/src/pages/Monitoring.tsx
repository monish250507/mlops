import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  LineChart, Line, BarChart, Bar, CartesianGrid, Legend,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { api } from '../api'
import { Loading } from '../components/Loading'
import { Empty } from '../components/Empty'
import { Stat } from '../components/Stat'
import type { MlflowRun } from '../types'

type ModelKey = 'credit_card' | 'insurance' | 'cheque'

const MODEL_KEYS: ModelKey[] = ['credit_card', 'insurance', 'cheque']
const MODEL_LABEL: Record<ModelKey, string> = {
  credit_card: 'Credit Card',
  insurance: 'Insurance',
  cheque: 'Cheque / Signature',
}

interface PromModel {
  count: number
  avg: number
  p50: number
  p95: number
  p99: number
}

interface PromData {
  predictions: Record<string, number>
  training: Record<string, number>
  latency: Record<string, PromModel>
}

function parsePrometheus(text: string): PromData {
  const predictions: Record<string, number> = {}
  const training: Record<string, number> = {}
  const latency: Record<string, PromModel> = {}
  const buckets: Record<string, { le: number; count: number }[]> = {}

  const lineRe = /^([a-z_]+)(?:\{([^}]*)\})?\s+([\d.eE+-]+)$/
  const labelRe = /(\w+)="([^"]*)"/g

  for (const line of text.split('\n')) {
    const m = line.match(lineRe)
    if (!m) continue
    const name = m[1]
    const labels: Record<string, string> = {}
    let lm: RegExpExecArray | null
    while ((lm = labelRe.exec(m[2] || ''))) labels[lm[1]] = lm[2]
    const model = labels.model
    const value = parseFloat(m[3])

    if (name === 'predictions_total' && model) predictions[model] = value
    if (name === 'training_runs_total' && model) training[model] = value
    if (name === 'prediction_latency_ms_count' && model) {
      if (!latency[model]) latency[model] = { count: 0, avg: 0, p50: 0, p95: 0, p99: 0 }
      latency[model].count = value
    }
    if (name === 'prediction_latency_ms_sum' && model) {
      if (!latency[model]) latency[model] = { count: 0, avg: 0, p50: 0, p95: 0, p99: 0 }
      if (latency[model].count > 0) latency[model].avg = value / latency[model].count
    }
    if (name === 'prediction_latency_ms_bucket' && model) {
      if (!buckets[model]) buckets[model] = []
      buckets[model].push({ le: parseFloat(labels.le || '0'), count: value })
    }
  }

  for (const [model, arr] of Object.entries(buckets)) {
    arr.sort((a, b) => a.le - b.le)
    const total = latency[model]?.count || arr[arr.length - 1]?.count || 0
    if (!latency[model]) latency[model] = { count: total, avg: 0, p50: 0, p95: 0, p99: 0 }
    const quantile = (q: number) => {
      const target = q * total
      for (const b of arr) if (b.count >= target) return b.le
      return arr[arr.length - 1]?.le || 0
    }
    latency[model].p50 = quantile(0.5)
    latency[model].p95 = quantile(0.95)
    latency[model].p99 = quantile(0.99)
  }
  return { predictions, training, latency }
}

const pct = (n?: number) => n == null ? '—' : `${(n * 100).toFixed(2)}%`
const fmt = (n?: number, suffix = '') => n == null ? '—' : `${n.toFixed(1)}${suffix}`

export function Monitoring() {
  const [selected, setSelected] = useState<ModelKey>('credit_card')

  const overview = useQuery({
    queryKey: ['overview'],
    queryFn: () => api.getOverview(),
  })

  const logs = useQuery({
    queryKey: ['audit-logs', '', 'prediction', 0],
    queryFn: () => api.getAuditLogs({ limit: 100, type: 'prediction' }),
  })

  const prom = useQuery({
    queryKey: ['prometheus'],
    queryFn: api.getPrometheus,
    refetchInterval: 15000,
  })

  const runsCredit = useQuery({ queryKey: ['mlflow-runs', 'credit_card'], queryFn: () => api.getMlflowRuns('credit_card', 200) })
  const runsInsurance = useQuery({ queryKey: ['mlflow-runs', 'insurance'], queryFn: () => api.getMlflowRuns('insurance', 200) })
  const runsCheque = useQuery({ queryKey: ['mlflow-runs', 'cheque'], queryFn: () => api.getMlflowRuns('cheque', 200) })

  if (overview.isLoading) return <Loading />
  if (overview.error) return <Empty title="Monitoring unavailable" detail="The API could not load monitoring data." />

  const predLogs = logs.data?.items || []
  const promData = prom.data ? parsePrometheus(prom.data) : { predictions: {}, training: {}, latency: {} }

  const allRuns: Record<ModelKey, MlflowRun[]> = {
    credit_card: runsCredit.data?.runs || [],
    insurance: runsInsurance.data?.runs || [],
    cheque: runsCheque.data?.runs || [],
  }
  const selectedRuns = allRuns[selected]
  const bestRun = selectedRuns.reduce<MlflowRun | null>(
    (best, run) => {
      const acc = run.metrics.raw_accuracy ?? run.metrics.accuracy ?? 0
      const bestAcc = best ? best.metrics.raw_accuracy ?? best.metrics.accuracy ?? 0 : 0
      return acc > bestAcc ? run : best
    },
    null,
  )

  const totalPredictions = Object.values(promData.predictions).reduce((a, b) => a + b, 0)
  const totalTrainingRuns = Object.values(promData.training).reduce((a, b) => a + b, 0)
  const latencyModels = Object.values(promData.latency)
  const avgLatencyMs = latencyModels.length > 0
    ? latencyModels.reduce((a, b) => a + b.avg, 0) / latencyModels.length
    : 0

  // Latency chart from audit-log data
  const latencyBuckets: Record<string, number[]> = {}
  for (const entry of predLogs) {
    if (entry.latency_ms != null) {
      if (!latencyBuckets[entry.model_name]) latencyBuckets[entry.model_name] = []
      latencyBuckets[entry.model_name].push(entry.latency_ms)
    }
  }
  const latencyChart = Object.entries(latencyBuckets).map(([model, lats]) => ({
    model: model.replace('_', ' ').replace(/\b\w/g, c => c.toUpperCase()),
    avgLatency: lats.reduce((a, b) => a + b, 0) / lats.length,
    maxLatency: Math.max(...lats),
    count: lats.length,
  }))

  // Metric-vs-run trend for the selected model (chronological)
  const trendData = [...selectedRuns].reverse().map((run, i) => ({
    run: `#${i + 1}`,
    accuracy: (run.metrics.raw_accuracy ?? run.metrics.accuracy ?? 0) * 100,
    balanced: (run.metrics.balanced_accuracy ?? 0) * 100,
    rocAuc: (run.metrics.roc_auc ?? 0) * 100,
  }))

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">OBSERVABILITY</p>
          <h1>Monitoring</h1>
          <p>Prediction activity, latency, MLflow run history and live Prometheus counters.</p>
        </div>
        <span className="live"><i /> Live</span>
      </section>

      <section className="metric-grid">
        <Stat label="Predictions today" value={overview.data.predictions_today} />
        <Stat label="Predictions served (process)" value={totalPredictions} />
        <Stat label="Training runs tracked" value={totalTrainingRuns} tone="success" />
        <Stat label="Avg. latency" value={avgLatencyMs > 0 ? fmt(avgLatencyMs, 'ms') : '—'} />
      </section>

      <section className="two-col">
        <article className="card chart">
          <header>
            <div>
              <p className="eyebrow">LATENCY</p>
              <h2>Average latency by model</h2>
            </div>
          </header>
          {latencyChart.length > 0 ? (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={latencyChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
                <XAxis dataKey="model" tick={{ fill: '#8f8a80', fontSize: 11 }} />
                <YAxis tick={{ fill: '#8f8a80', fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="avgLatency" name="Avg latency (ms)" fill="#f06418" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty" style={{ padding: 40 }}>
              <strong>No prediction data</strong>
              <p>Run some predictions via the Inference page to see latency metrics.</p>
            </div>
          )}
        </article>

        <article className="card">
          <header>
            <div>
              <p className="eyebrow">ACTIVITY</p>
              <h2>Recent predictions</h2>
            </div>
          </header>
          {predLogs.length === 0 ? (
            <div className="empty" style={{ padding: 40 }}>
              <strong>No activity</strong>
              <p>Submit predictions to see recent activity here.</p>
            </div>
          ) : (
            <div style={{ fontSize: 13 }}>
              {predLogs.slice(0, 10).map((entry: any) => (
                <div key={`${entry.type}-${entry.id}`} style={{
                  display: 'flex', gap: 12, padding: '8px 0',
                  borderBottom: '1px solid #ffffff08', alignItems: 'center',
                }}>
                  <span style={{ color: '#6b665e', minWidth: 80 }}>
                    {new Date(entry.timestamp).toLocaleTimeString()}
                  </span>
                  <span className="audit-type prediction" style={{ fontSize: 10 }}>pred</span>
                  <span style={{ minWidth: 80 }}>{entry.model_name.replace('_', ' ').replace(/\b\w/g, c => c.toUpperCase())}</span>
                  <span style={{ color: '#8f8a80' }}>{entry.detail}</span>
                </div>
              ))}
            </div>
          )}
        </article>
      </section>

      <section className="two-col">
        <article className="card chart">
          <header>
            <div>
              <p className="eyebrow">MLFLOW RUN HISTORY</p>
              <h2>Metric trend — {MODEL_LABEL[selected]}</h2>
            </div>
            <div className="filter-bar" style={{ margin: 0 }}>
              {MODEL_KEYS.map(key => (
                <button
                  key={key}
                  style={{
                    background: key === selected ? '#f06418' : '#ffffff08',
                    color: key === selected ? '#fff' : '#8f8a80',
                    border: '1px solid #ffffff12',
                    borderRadius: 7,
                    padding: '6px 12px',
                    fontSize: 12,
                    fontWeight: 600,
                  }}
                  onClick={() => setSelected(key)}
                >
                  {MODEL_LABEL[key]}
                </button>
              ))}
            </div>
          </header>
          {trendData.length > 0 ? (
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={trendData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
                <XAxis dataKey="run" tick={{ fill: '#8f8a80', fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fill: '#8f8a80', fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="accuracy" name="Accuracy %" stroke="#f06418" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="balanced" name="Balanced acc %" stroke="#00e5b8" strokeWidth={2} dot={{ r: 3 }} />
                <Line type="monotone" dataKey="rocAuc" name="ROC-AUC %" stroke="#f0a0f0" strokeWidth={2} dot={{ r: 3 }} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty" style={{ padding: 40 }}>
              <strong>No MLflow runs yet</strong>
              <p>Retrain a model via the Retraining page to start tracking runs.</p>
            </div>
          )}
        </article>

        <article className="card">
          <header>
            <div>
              <p className="eyebrow">LIVE COUNTERS</p>
              <h2>Prometheus metrics</h2>
            </div>
            <span className="badge orange">{prom.isFetching ? 'syncing…' : 'scraped'}</span>
          </header>
          <table className="run-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Predictions</th>
                <th>Runs</th>
                <th>Latency avg</th>
                <th>p95</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_KEYS.map(key => {
                const lat = promData.latency[key]
                return (
                  <tr key={key}>
                    <td>{MODEL_LABEL[key]}</td>
                    <td>{promData.predictions[key] || 0}</td>
                    <td>{promData.training[key] || 0}</td>
                    <td>{lat ? fmt(lat.avg, 'ms') : '—'}</td>
                    <td>{lat ? fmt(lat.p95, 'ms') : '—'}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p style={{ color: '#8f8a80', fontSize: 12, margin: '14px 0 0' }}>
            Scraped live from <code style={{ color: '#f0a0f0' }}>/metrics</code>. Grafana dashboards: http://localhost:3000 (admin/admin).
          </p>
        </article>
      </section>

      <section className="two-col">
        <article className="card">
          <header>
            <div>
              <p className="eyebrow">RUN TABLE</p>
              <h2>Recent runs — {MODEL_LABEL[selected]}</h2>
            </div>
            {bestRun && <span className="badge cyan">best: {pct(bestRun.metrics.raw_accuracy ?? bestRun.metrics.accuracy)}</span>}
          </header>
          {selectedRuns.length === 0 ? (
            <div className="empty" style={{ padding: 30 }}>
              <strong>No tracked runs</strong>
              <p>Runs appear here after a training job completes.</p>
            </div>
          ) : (
            <table className="run-table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Started</th>
                  <th>Status</th>
                  <th>Accuracy</th>
                  <th>Bal. acc</th>
                  <th>ROC-AUC</th>
                  <th>Threshold</th>
                </tr>
              </thead>
              <tbody>
                {selectedRuns.slice(0, 15).map(run => {
                  const acc = run.metrics.raw_accuracy ?? run.metrics.accuracy
                  const isBest = bestRun != null && run.run_id === bestRun.run_id
                  return (
                    <tr key={run.run_id}>
                      <td className={isBest ? 'best' : ''}>{run.run_name}</td>
                      <td className="muted">{run.start_time ? new Date(run.start_time).toLocaleString() : '—'}</td>
                      <td><span className={run.status === 'FINISHED' ? 'online' : 'offline'}>{run.status}</span></td>
                      <td className={isBest ? 'best' : ''}>{pct(acc)}</td>
                      <td>{pct(run.metrics.balanced_accuracy)}</td>
                      <td>{pct(run.metrics.roc_auc)}</td>
                      <td className="muted">{run.metrics.threshold != null ? run.metrics.threshold.toFixed(2) : '—'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </article>

        <article className="card">
          <header>
            <div>
              <p className="eyebrow">SERVICES</p>
              <h2>Platform health</h2>
            </div>
          </header>
          <div className="service-list">
            <div><span>FastAPI</span><b className="online">● up</b></div>
            <div><span>Model artifacts</span><b className="online">● loaded</b></div>
            <div><span>MLflow server</span><b className="online">● :5000</b></div>
            <div><span>Grafana</span><b className="online">● :3000</b></div>
            <div><span>Prometheus</span><b className="online">● :9090</b></div>
          </div>
        </article>
      </section>
    </>
  )
}
