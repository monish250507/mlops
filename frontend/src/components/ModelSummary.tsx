import { Stat } from './Stat'

interface Props {
  version: string
  dataset_version: string
  dataset_size: string
  feature_count: number
  target: string
  threshold: number
}

export function ModelSummary({ version, dataset_version, dataset_size, feature_count, target, threshold }: Props) {
  return (
    <section className="model-summary card">
      <Stat label="Current version" value={version} />
      <Stat label="Dataset version" value={dataset_version} />
      <Stat label="Dataset size" value={dataset_size} />
      <Stat label="Feature count" value={feature_count} />
      <Stat label="Target column" value={target} />
      <Stat label="Threshold" value={threshold} />
    </section>
  )
}
