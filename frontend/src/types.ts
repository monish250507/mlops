export interface DatasetProfile {
  available: boolean
  rows?: number
  columns?: number
  dataset_version?: string
  target_distribution?: Record<string, number>
  missing_values?: number
  updated_at?: string
  schema?: SchemaColumn[]
  current_hash?: string
  version_history?: VersionEntry[]
  name?: string
  display_name?: string
  path?: string
  target?: string
}

export interface SchemaColumn {
  name: string
  type: string
  dtype: string
  missing: number
}

export interface VersionEntry {
  timestamp: string
  hash: string
  model_version: string
}

export interface ModelConfig {
  id: string
  name: string
  version: string
  model_type: string
  threshold: number
  status: string
  dataset: DatasetProfile
}

export interface ModelDetail {
  id: string
  name: string
  version: string
  status: string
  threshold: number
  classes: string[]
  target: string
  model_type: string
  feature_config: FeatureConfig
  dataset: DatasetProfile
  evaluation: Evaluation
  artifacts: {
    model: string
    preprocessor: string
    mlflow_run: MlflowRun | null
  }
}

export interface MlflowRun {
  run_id: string
  run_name: string
  start_time: string | null
  status: string
  metrics: Record<string, number>
  params: Record<string, string>
}

export interface MlflowRunsResponse {
  model_name: string
  runs: MlflowRun[]
}

export interface MlflowExperimentsResponse {
  experiments: {
    experiment_id: string
    name: string
    run_count: number
    latest_run: MlflowRun | null
  }[]
}

export interface FeatureConfig {
  target: string
  drop_cols: string[]
  cat_cols: string[]
  num_cols: string[]
  datetime_cols: string[]
  pos_label: string | number
}

export interface Evaluation {
  version: string
  evaluated_rows: number
  metrics: MetricSet
  confusion_matrix: number[][]
  roc_curve: Point[]
  pr_curve: Point[]
  probability_distribution: Bucket[]
  class_distribution: ClassDist[]
  feature_importance: FeatureImportance[]
  generated_at: string
}

export interface MetricSet {
  accuracy: number
  precision: number
  recall: number
  f1: number
  roc_auc: number
  pr_auc: number
  balanced_accuracy: number
  matthews_correlation: number
  log_loss: number
}

export interface Point {
  x: number
  y: number
}

export interface Bucket {
  bucket: string
  count: number
}

export interface ClassDist {
  name: string
  value: number
}

export interface FeatureImportance {
  feature: string
  importance: number
}

export interface PlatformOverview {
  models: number
  production_models: number
  average: {
    accuracy: number
    precision: number
    recall: number
    f1: number
  }
  predictions_today: number
  datasets: Record<string, DatasetProfile>
  health: HealthResponse
  generated_at: string
}

export interface HealthResponse {
  status: string
  services: Record<string, boolean>
  checked_at: string
}

export interface ShapResponse {
  version: string
  explainer: string
  evaluated_rows: number
  features: ShapFeature[]
  generated_at: string
}

export interface ShapFeature {
  feature: string
  mean_abs_shap: number
}

export interface PredictResponse {
  request_id: string
  model_version: string
  threshold: number
  latency_ms: number
  results: PredictResult[]
}

export interface PredictResult {
  prediction: string
  probability: number
  raw_features: Record<string, unknown>
}

export interface AuditLogEntry {
  type: "prediction" | "training"
  id: number
  timestamp: string
  model_name: string
  model_version: string
  detail: string
  latency_ms: number | null
  status: string
}

export interface AuditLogResponse {
  items: AuditLogEntry[]
  total: number
  limit: number
  offset: number
}

export interface TrainingLogMetrics {
  accuracy: number
  precision: number
  recall: number
  f1: number
  logs: string
}
