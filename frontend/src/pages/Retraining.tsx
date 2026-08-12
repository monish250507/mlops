import { useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { RefreshCw, AlertTriangle } from 'lucide-react'
import { api } from '../api'
import { Empty } from '../components/Empty'

export function Retraining() {
  const [confirm, setConfirm] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)

  const modelsQuery = useQuery({
    queryKey: ['models'],
    queryFn: () => api.getModels(),
  })

  const rerunMut = useMutation({
    mutationFn: (model: string) => api.rerun(model),
    onSuccess: (data, model) => {
      setSuccess(model)
      setConfirm(null)
      modelsQuery.refetch()
    },
    onError: (err: Error) => {
      alert(`Retrain failed: ${err.message}`)
      setConfirm(null)
    },
  })

  const models = modelsQuery.data || []

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">TRAINING</p>
          <h1>Retrain models</h1>
          <p>Retrain a model on its existing dataset. Training runs synchronously and updates the artifacts in-place.</p>
        </div>
      </section>

      {success && (
        <article className="card" style={{ borderLeft: '3px solid #00e5b8', marginBottom: 20 }}>
          <p><strong>Retrain complete:</strong> {success.replace('_', ' ').title()} model updated successfully.</p>
          <button className="text-button" onClick={() => setSuccess(null)}>Dismiss</button>
        </article>
      )}

      <section className="two-col" style={{ gridTemplateColumns: '1fr' }}>
        <article className="card">
          <header>
            <div>
              <p className="eyebrow">MODELS</p>
              <h2>Available models</h2>
            </div>
          </header>

          {models.length === 0 ? (
            <Empty title="No models found" detail="Train the models first using train_all.py" />
          ) : (
            <div className="model-cards">
              {models.map(m => (
                <div key={m.id} className="rerun-card">
                  <div className="rerun-info">
                    <strong>{m.name}</strong>
                    <span>v{m.version} · threshold {m.threshold} · {m.model_type}</span>
                  </div>
                  <div className="rerun-stats">
                    <span>{m.dataset.rows?.toLocaleString() || '—'} rows</span>
                    <span className={`pill ${m.status === 'production' ? 'success' : 'muted'}`}>{m.status}</span>
                  </div>
                  <button
                    className="rerun-button"
                    onClick={() => setConfirm(m.id)}
                    disabled={rerunMut.isPending && rerunMut.variables === m.id}
                  >
                    {rerunMut.isPending && rerunMut.variables === m.id
                      ? 'Retraining…'
                      : 'Retrain on current data'
                    }
                    <RefreshCw size={15} className={rerunMut.isPending && rerunMut.variables === m.id ? 'spin' : ''} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </article>

        {confirm && (
          <article className="card" style={{ borderLeft: '3px solid #f0b04a' }}>
            <header>
              <div>
                <p className="eyebrow">CONFIRM</p>
                <h2>Retrain {confirm.replace('_', ' ').title()}?</h2>
              </div>
              <AlertTriangle size={20} />
            </header>
            <p>This will re-run the full training pipeline on the existing dataset. The current model artifact will be replaced. This cannot be undone.</p>
            <div className="button-row">
              <button className="secondary" onClick={() => setConfirm(null)}>Cancel</button>
              <button className="danger" onClick={() => rerunMut.mutate(confirm)}>Confirm retrain</button>
            </div>
          </article>
        )}
      </section>
    </>
  )
}
