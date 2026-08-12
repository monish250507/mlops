import { useState, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api'
import { Loading } from '../components/Loading'
import { Empty } from '../components/Empty'
import type { AuditLogEntry } from '../types'

export function AuditLogs() {
  const [modelFilter, setModelFilter] = useState('')
  const [typeFilter, setTypeFilter] = useState('all')
  const [page, setPage] = useState(0)
  const pageSize = 30

  const { data, isLoading, error } = useQuery({
    queryKey: ['audit-logs', modelFilter, typeFilter, page],
    queryFn: () => api.getAuditLogs({
      model_name: modelFilter || undefined,
      type: typeFilter,
      limit: pageSize,
      offset: page * pageSize,
    }),
  })

  if (isLoading) return <Loading />
  if (error) return <Empty title="Audit logs unavailable" detail="The API could not load audit logs." />

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">AUDIT</p>
          <h1>Audit logs</h1>
          <p>Combined timeline of prediction and training events.</p>
        </div>
      </section>

      <article className="card">
        <div className="filter-bar">
          <select value={modelFilter} onChange={e => { setModelFilter(e.target.value); setPage(0) }}>
            <option value="">All models</option>
            <option value="credit_card">Credit Card</option>
            <option value="insurance">Insurance</option>
            <option value="cheque">Cheque / Signature</option>
          </select>
          <select value={typeFilter} onChange={e => { setTypeFilter(e.target.value); setPage(0) }}>
            <option value="all">All events</option>
            <option value="prediction">Predictions only</option>
            <option value="training">Training only</option>
          </select>
          <span style={{ color: '#8f8a80', fontSize: 13 }}>{data.total} events</span>
        </div>

        <div className="audit-table">
          <div className="audit-header">
            <span>Time</span>
            <span>Type</span>
            <span>Model</span>
            <span>Details</span>
            <span>Latency</span>
          </div>
          {data.items.length === 0 ? (
            <div className="audit-empty">No events found.</div>
          ) : (
            data.items.map((entry: AuditLogEntry) => (
              <div key={`${entry.type}-${entry.id}`} className="audit-row">
                <span className="audit-time">{new Date(entry.timestamp).toLocaleString()}</span>
                <span className={`audit-type ${entry.type}`}>{entry.type}</span>
                <span className="audit-model">{entry.model_name.replace('_', ' ').title()}</span>
                <span className="audit-detail">{entry.detail}</span>
                <span className="audit-latency">
                  {entry.latency_ms != null ? `${entry.latency_ms.toFixed(1)}ms` : '—'}
                </span>
              </div>
            ))
          )}
        </div>

        <div className="pagination">
          <button disabled={page === 0} onClick={() => setPage(p => p - 1)}>Previous</button>
          <span>Page {page + 1}</span>
          <button disabled={data.items.length < pageSize} onClick={() => setPage(p => p + 1)}>Next</button>
        </div>
      </article>
    </>
  )
}
