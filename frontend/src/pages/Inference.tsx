import { useRef, useState } from 'react'
import { Image as ImageIcon, Zap } from 'lucide-react'
import { api } from '../api'

const MODELS = ['credit_card', 'insurance', 'cheque']

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const img = new Image()
      img.onload = () => {
        const canvas = document.createElement('canvas')
        canvas.width = 128
        canvas.height = 128
        const ctx = canvas.getContext('2d')!
        ctx.fillStyle = '#fff'
        ctx.fillRect(0, 0, 128, 128)
        ctx.drawImage(img, 0, 0, 128, 128)
        resolve(canvas.toDataURL('image/jpeg', 0.92))
      }
      img.onerror = reject
      img.src = reader.result as string
    }
    reader.onerror = reject
    reader.readAsDataURL(file)
  })
}

export function Inference() {
  const [model, setModel] = useState('credit_card')
  const [input, setInput] = useState('{}')
  const [image, setImage] = useState<string>()
  const [imageName, setImageName] = useState<string>()
  const fileRef = useRef<HTMLInputElement>(null)
  const [result, setResult] = useState<any>()
  const [busy, setBusy] = useState(false)

  const isImage = model === 'cheque'

  const run = async () => {
    try {
      setBusy(true)
      let payload: Record<string, unknown>[]
      if (isImage) {
        if (!image) throw new Error('Please choose a signature image first')
        payload = [{ image_base64: image }]
      } else {
        const raw = JSON.parse(input)
        payload = Array.isArray(raw) ? raw : [raw]
      }
      const r = await api.predict(model, payload)
      setResult(r)
    } catch (e: any) {
      setResult({ detail: e.message })
    } finally {
      setBusy(false)
    }
  }

  const onPick = async (file?: File) => {
    if (!file) return
    setImage(await fileToBase64(file))
    setImageName(file.name)
  }

  return (
    <>
      <section className="page-heading">
        <div>
          <p className="eyebrow">REAL-TIME SCORING</p>
          <h1>Live inference</h1>
          <p>Submit raw feature records — or a signature image for the cheque CNN — to a deployed local artifact.</p>
        </div>
      </section>

      <section className="two-col">
        <article className="card form-card">
          <label>
            Model
            <select value={model} onChange={e => setModel(e.target.value)}>
              {MODELS.map(x => <option key={x}>{x}</option>)}
            </select>
          </label>

          {isImage ? (
            <label>
              Signature image
              <input ref={fileRef} type="file" accept="image/*" onChange={e => onPick(e.target.files?.[0])} />
              <span style={{ color: '#8f8a80', fontSize: 13 }}>{imageName ? `Loaded: ${imageName}` : 'PNG / JPEG signature scan → resized to 128×128 grayscale'}</span>
            </label>
          ) : (
            <label>
              JSON payload
              <textarea value={input} onChange={e => setInput(e.target.value)} placeholder='{"feature":"value"}' />
            </label>
          )}

          <button onClick={run} disabled={busy}>
            {busy ? 'Running inference…' : 'Run inference'} {isImage ? <ImageIcon size={16} /> : <Zap size={16} />}
          </button>
        </article>

        <article className="card">
          <header>
            <div>
              <p className="eyebrow">RESULT</p>
              <h2>Prediction output</h2>
            </div>
          </header>
          <pre>{result ? JSON.stringify(result, null, 2) : 'Awaiting a request.'}</pre>
        </article>
      </section>
    </>
  )
}
