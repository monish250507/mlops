import { useQuery } from '@tanstack/react-query'
import { BarChart, Bar, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { Loading } from '../components/Loading'
import { Empty } from '../components/Empty'

export function Datasets() {
  const { data, isLoading, error } = useQuery({
    queryKey: ['datasets'],
    queryFn: () => api.getDatasets(),
  })

  if (isLoading) return <Loading />
  if (error) return <Empty title="Datasets unavailable" detail="The API could not load dataset profiles." />

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">DATA CATALOG</p>
          <h1>Datasets</h1>
          <p>Profiles and version history for all model datasets.</p>
        </div>
      </section>

      {Object.entries(data).map(([name, ds]: [string, any]) => {
        if (!ds.available) {
          return (
            <article className="card" key={name} style={{ marginBottom: 16 }}>
              <Empty title={`${name.replace('_', ' ').title()} dataset unavailable`} detail="Run train_all.py to generate the dataset." />
            </article>
          )
        }

        const distData = Object.entries(ds.target_distribution || {}).map(([k, v]) => ({
          name: k,
          count: v as number,
        }))

        return (
          <article className="card dataset-card" key={name}>
            <header>
              <div>
                <p className="eyebrow">DATASET</p>
                <h2>{ds.display_name}</h2>
                <p className="dataset-path">{ds.path}</p>
              </div>
              <span className="pill success">{ds.rows?.toLocaleString()} rows</span>
            </header>

            <div className="dataset-stats">
              <div><span>Columns</span><strong>{ds.columns}</strong></div>
              <div><span>Missing values</span><strong>{ds.missing_values}</strong></div>
              <div><span>Target</span><strong>{ds.target}</strong></div>
              <div><span>Version</span><strong>{ds.current_hash?.slice(0, 8)}</strong></div>
            </div>

            <div className="two-col">
              <div>
                <h4>Schema ({ds.schema?.length || 0} columns)</h4>
                <div className="schema-table">
                  <div className="schema-header">
                    <span>Column</span><span>Type</span><span>Missing</span>
                  </div>
                  {ds.schema?.slice(0, 15).map((col: any) => (
                    <div key={col.name} className="schema-row">
                      <span className="col-name">{col.name}</span>
                      <span className={`col-type ${col.type}`}>{col.type}</span>
                      <span>{col.missing}</span>
                    </div>
                  ))}
                  {(ds.schema?.length || 0) > 15 && (
                    <div className="schema-more">… and {ds.schema.length - 15} more</div>
                  )}
                </div>
              </div>

              <div>
                <h4>Target distribution</h4>
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={distData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
                    <XAxis dataKey="name" tick={{ fill: '#8f8a80', fontSize: 11 }} />
                    <YAxis tick={{ fill: '#8f8a80', fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#f06418" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>

                <h4 style={{ marginTop: 20 }}>Version history</h4>
                {ds.version_history?.length > 0 ? (
                  <div style={{ fontSize: 13, color: '#8f8a80' }}>
                    {ds.version_history.map((v: any, i: number) => (
                      <div key={i} style={{ display: 'flex', gap: 12, padding: '6px 0', borderBottom: '1px solid #ffffff08' }}>
                        <span>{new Date(v.timestamp).toLocaleDateString()}</span>
                        <code style={{ color: '#00e5b8' }}>{v.hash?.slice(0, 8)}</code>
                        <span>→ {v.model_version}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p style={{ color: '#6b665e', fontSize: 13 }}>No version history yet. Dataset changes are tracked after retraining.</p>
                )}
              </div>
            </div>
          </article>
        )
      })}
    </>
  )
}
