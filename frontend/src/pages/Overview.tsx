import { useQuery } from '@tanstack/react-query'
import { Activity, Database } from 'lucide-react'
import { api } from '../api'
import { Stat } from '../components/Stat'
import { Loading } from '../components/Loading'
import { Empty } from '../components/Empty'

const pct = (n?: number) => n == null ? '—' : `${(n * 100).toFixed(2)}%`
const title = (s: string) => s.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase())

export function Overview() {
  const { data, isLoading, error } = useQuery({
    queryKey: ['overview'],
    queryFn: () => api.getOverview(),
  })

  if (isLoading) return <Loading />
  if (error) return <Empty title="Platform API unavailable" detail="Start FastAPI on port 8000 and retry." />

  const statuses = Object.entries(data.health.services) as [string, boolean][]

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">CONTROL PLANE</p>
          <h1>ML platform overview</h1>
          <p>Live model quality and service posture, sourced directly from local platform artifacts.</p>
        </div>
        <span className="live"><i /> Live</span>
      </section>

      <section className="metric-grid">
        <Stat label="Total models" value={data.models} />
        <Stat label="Production models" value={data.production_models} tone="success" />
        <Stat label="Average accuracy" value={pct(data.average.accuracy)} />
        <Stat label="Average recall" value={pct(data.average.recall)} />
        <Stat label="Average precision" value={pct(data.average.precision)} />
        <Stat label="Average F1" value={pct(data.average.f1)} />
        <Stat label="Predictions today" value={data.predictions_today} />
        <Stat label="Drift alerts" value="Unavailable" tone="muted" />
      </section>

      <section className="two-col">
        <article className="card">
          <header>
            <div>
              <p className="eyebrow">CONNECTED SERVICES</p>
              <h2>System health</h2>
            </div>
            <Activity size={20} />
          </header>
          <div className="service-list">
            {statuses.map(([name, ok]) => (
              <div key={name}>
                <span>{title(name)}</span>
                <b className={ok ? 'online' : 'offline'}>{ok ? 'Connected' : 'Not configured'}</b>
              </div>
            ))}
          </div>
        </article>

        <article className="card">
          <header>
            <div>
              <p className="eyebrow">DATA ASSETS</p>
              <h2>Current datasets</h2>
            </div>
            <Database size={20} />
          </header>
          <div className="service-list">
            {(Object.entries(data.datasets) as [string, any][]).map(([name, profile]) => (
              <div key={name}>
                <span>{title(name)}</span>
                <b>{profile.rows?.toLocaleString() || '—'} rows · {profile.dataset_version || '—'}</b>
              </div>
            ))}
          </div>
        </article>
      </section>
    </>
  )
}
