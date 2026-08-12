import { useQuery } from '@tanstack/react-query'
import { api } from '../api'
import { Loading } from '../components/Loading'
import { Empty } from '../components/Empty'
import { Stat } from '../components/Stat'
import { ModelSummary } from '../components/ModelSummary'
import { MetricGrid } from '../components/MetricGrid'
import { Chart } from '../components/Chart'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { ShapSummary } from '../components/ShapSummary'
import { BarChart, Bar, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

const pct = (n?: number) => n == null ? '—' : `${(n * 100).toFixed(2)}%`

interface Props {
  id: 'credit_card' | 'insurance' | 'cheque'
}

function ModelDashboard({ id }: Props) {
  const { data, isLoading, error } = useQuery({
    queryKey: ['model', id],
    queryFn: () => api.getModel(id),
  })

  if (isLoading) return <Loading />
  if (error) return <Empty title="Model metadata unavailable" detail="The selected model artifact could not be evaluated." />

  const ev = data.evaluation
  const m = ev.metrics
  const profile = data.dataset
  const latest = data.artifacts?.mlflow_run || null

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">PRODUCTION MODEL</p>
          <h1>{data.name}</h1>
          <p>{data.model_type} · evaluation of {ev.evaluated_rows.toLocaleString()} real dataset rows</p>
        </div>
        <span className="pill success">{data.status}</span>
      </section>

      <ModelSummary
        version={data.version}
        dataset_version={profile.dataset_version || ''}
        dataset_size={profile.rows?.toLocaleString() || ''}
        feature_count={data.feature_config.num_cols.length + data.feature_config.cat_cols.length}
        target={data.target}
        threshold={data.threshold}
      />

      {latest && (
        <article className="card" style={{ marginTop: 12 }}>
          <header>
            <div>
              <p className="eyebrow">MLFLOW RUN</p>
              <h2>Latest training run</h2>
            </div>
            <span className="badge cyan">{latest.status}</span>
          </header>
          <div style={{ display: 'grid', gridTemplateColumns: '1.4fr repeat(4, 1fr)', gap: 12 }}>
            <div className="metric-chip">
              <span>Run / started</span>
              <strong>{latest.run_name}</strong>
              <small style={{ color: '#8f8a80', fontSize: 11 }}>
                {latest.start_time ? new Date(latest.start_time).toLocaleString() : '—'}
              </small>
            </div>
            <div className="metric-chip">
              <span>Accuracy</span>
              <strong>{pct(latest.metrics.raw_accuracy ?? latest.metrics.accuracy)}</strong>
            </div>
            <div className="metric-chip">
              <span>Balanced accuracy</span>
              <strong>{pct(latest.metrics.balanced_accuracy)}</strong>
            </div>
            <div className="metric-chip">
              <span>ROC-AUC</span>
              <strong>{pct(latest.metrics.roc_auc)}</strong>
            </div>
            <div className="metric-chip">
              <span>Threshold</span>
              <strong>{latest.metrics.threshold != null ? latest.metrics.threshold.toFixed(2) : '—'}</strong>
            </div>
          </div>
        </article>
      )}

      <MetricGrid metrics={m} />

      <section className="two-col">
        <Chart title="ROC curve" data={ev.roc_curve} x="x" y="y" />
        <ConfusionMatrix matrix={ev.confusion_matrix} class0={data.classes[0]} class1={data.classes[1]} />
      </section>

      <section className="two-col">
        <Chart title="PR curve" data={ev.pr_curve} x="x" y="y" />
        <article className="card chart">
          <header>
            <div>
              <p className="eyebrow">DISTRIBUTION</p>
              <h2>Probability distribution</h2>
            </div>
          </header>
          <ResponsiveContainer width="100%" height={250}>
              <BarChart data={ev.probability_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
                <XAxis dataKey="bucket" tick={{ fill: '#8f8a80', fontSize: 11 }} />
                <YAxis tick={{ fill: '#8f8a80', fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="count" fill="#f06418" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </article>
      </section>

      <section className="two-col">
        <article className="card chart">
          <header>
            <div>
              <p className="eyebrow">FEATURES</p>
              <h2>Feature importance</h2>
            </div>
          </header>
          {ev.feature_importance.length > 0 ? (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={ev.feature_importance.slice(0, 12)} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
                <XAxis type="number" tick={{ fill: '#8f8a80', fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={100} tick={{ fill: '#8f8a80', fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="importance" fill="#00e5b8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="empty" style={{ padding: '40px' }}>
              <strong>No feature importance</strong>
              <p>This model type does not expose feature importances.</p>
            </div>
          )}
        </article>

        <article className="card chart">
          <header>
            <div>
              <p className="eyebrow">CLASSES</p>
              <h2>Class distribution</h2>
            </div>
          </header>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={ev.class_distribution}>
              <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
              <XAxis dataKey="name" tick={{ fill: '#8f8a80', fontSize: 11 }} />
              <YAxis tick={{ fill: '#8f8a80', fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="value" fill="#f06418" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </article>
      </section>
    </>
  )
}

export function ModelPage({ id }: Props) {
  return (
    <>
      <ModelDashboard id={id} />
      <ShapSummary id={id} />
    </>
  )
}
