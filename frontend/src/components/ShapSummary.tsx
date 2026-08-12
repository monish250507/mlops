import { BarChart, Bar, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Boxes } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api'
import { Loading } from './Loading'
import { Empty } from './Empty'

interface Props {
  id: 'credit_card' | 'insurance' | 'cheque'
}

export function ShapSummary({ id }: Props) {
  const { data, isLoading, error } = useQuery({
    queryKey: ['shap', id],
    queryFn: () => api.getExplainability(id),
    staleTime: 300000,
  })

  if (isLoading) {
    return (
      <article className="card">
        <Loading />
      </article>
    )
  }
  if (error) {
    return (
      <article className="card">
        <Empty title="SHAP summary unavailable" detail="The API could not generate explanations for this artifact." />
      </article>
    )
  }

  return (
    <section className="two-col">
      <article className="card chart">
        <header>
          <div>
            <p className="eyebrow">EXPLAINABILITY</p>
            <h2>SHAP summary</h2>
          </div>
        </header>
        <p>Mean absolute contribution to the positive-class prediction across {data.evaluated_rows.toLocaleString()} real dataset rows.</p>
        {data.features.length > 0 ? (
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={data.features.slice(0, 12)} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
              <XAxis type="number" tick={{ fill: '#8f8a80', fontSize: 11 }} />
              <YAxis type="category" dataKey="feature" width={135} tick={{ fill: '#8f8a80', fontSize: 10 }} />
              <Tooltip />
              <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#00e5b8" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <div className="empty" style={{ padding: '40px' }}>
            <strong>No SHAP explanation</strong>
            <p>Tree-based SHAP does not apply to this model type. CNN predictions are driven by image pixels rather than tabular features.</p>
          </div>
        )}
      </article>
      <article className="card">
        <header>
          <div>
            <p className="eyebrow">METHOD</p>
            <h2>Explanation details</h2>
          </div>
        </header>
        <div className="artifacts">
          <div><span>Explainer</span><code>{data.explainer}</code></div>
          <div><span>Artifact version</span><code>{data.version}</code></div>
          <div><span>Top feature</span><code>{data.features[0]?.feature || '—'}</code></div>
        </div>
      </article>
    </section>
  )
}
