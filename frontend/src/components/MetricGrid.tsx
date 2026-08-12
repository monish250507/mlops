import { Stat } from './Stat'

interface Props {
  metrics: {
    accuracy: number
    precision: number
    recall: number
    f1: number
    roc_auc: number
    pr_auc: number
    balanced_accuracy: number
    matthews_correlation: number
  }
}

const pct = (n?: number) => n == null ? '—' : `${(n * 100).toFixed(2)}%`

export function MetricGrid({ metrics }: Props) {
  return (
    <section className="metric-grid">
      <Stat label="Accuracy" value={pct(metrics.accuracy)} />
      <Stat label="Precision" value={pct(metrics.precision)} />
      <Stat label="Recall" value={pct(metrics.recall)} />
      <Stat label="F1 score" value={pct(metrics.f1)} />
      <Stat label="ROC AUC" value={metrics.roc_auc.toFixed(4)} />
      <Stat label="PR AUC" value={metrics.pr_auc.toFixed(4)} />
      <Stat label="Balanced accuracy" value={pct(metrics.balanced_accuracy)} />
      <Stat label="Matthews corr." value={metrics.matthews_correlation.toFixed(4)} />
    </section>
  )
}
