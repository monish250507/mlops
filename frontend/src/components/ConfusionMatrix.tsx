interface Props {
  matrix: number[][]
  class0: string
  class1: string
}

export function ConfusionMatrix({ matrix, class0, class1 }: Props) {
  return (
    <article className="card">
      <header>
        <div>
          <p className="eyebrow">CONFUSION MATRIX</p>
          <h2>Evaluation outcome</h2>
        </div>
      </header>
      <div className="matrix">
        <span />
        <b>Predicted {class0}</b>
        <b>Predicted {class1}</b>
        <b>Actual {class0}</b>
        <strong>{matrix[0][0]}</strong>
        <strong>{matrix[0][1]}</strong>
        <b>Actual {class1}</b>
        <strong>{matrix[1][0]}</strong>
        <strong>{matrix[1][1]}</strong>
      </div>
    </article>
  )
}
