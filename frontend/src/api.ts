import type {
  PlatformOverview, ModelConfig, ModelDetail, ShapResponse,
  PredictResponse, AuditLogResponse, DatasetProfile, TrainingLogMetrics,
  MlflowRunsResponse, MlflowExperimentsResponse,
} from './types'

export const API = import.meta.env.VITE_API_URL || '/api'

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail || `Request failed: ${res.status}`)
  }
  return res.json()
}

async function requestText(path: string): Promise<string> {
  const res = await fetch(`${API}${path}`)
  if (!res.ok) throw new Error(`Request failed: ${res.status}`)
  return res.text()
}

async function requestTextRoot(path: string): Promise<string> {
  const res = await fetch(`${location.origin}${path}`)
  if (!res.ok) throw new Error(`Request failed: ${res.status}`)
  return res.text()
}

export const api = {
  getOverview: () => request<PlatformOverview>('/platform/overview'),
  getModels: () => request<ModelConfig[]>('/models'),
  getModel: (id: string) => request<ModelDetail>(`/models/${id}`),
  getExplainability: (id: string) => request<ShapResponse>(`/models/${id}/explainability`, {}, 300000),
  getDatasets: () => request<Record<string, DatasetProfile>>('/datasets'),
  getAuditLogs: (params?: { model_name?: string; type?: string; limit?: number; offset?: number }) => {
    const q = new URLSearchParams()
    if (params?.model_name) q.set('model_name', params.model_name)
    if (params?.type) q.set('type', params.type)
    if (params?.limit) q.set('limit', String(params.limit))
    if (params?.offset) q.set('offset', String(params.offset))
    return request<AuditLogResponse>(`/audit-logs?${q}`)
  },
  getMetrics: () => request<Record<string, TrainingLogMetrics>>('/metrics'),
  getMlflowRuns: (model: string, limit?: number) =>
    request<MlflowRunsResponse>(`/mlflow/runs/${model}${limit ? `?limit=${limit}` : ''}`),
  getMlflowExperiments: () => request<MlflowExperimentsResponse>('/mlflow/experiments'),
  getPrometheus: () => requestTextRoot('/metrics'),
  predict: (model: string, data: Record<string, unknown>[]) =>
    request<PredictResponse>(`/predict/${model}`, {
      method: 'POST',
      body: JSON.stringify({ data }),
    }),
  rerun: (model: string) =>
    request<{ message: string; metrics: Record<string, unknown> }>(`/train/${model}/rerun`, {
      method: 'POST',
    }),
}
