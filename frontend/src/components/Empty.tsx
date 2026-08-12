import { Boxes } from 'lucide-react'

export function Empty({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="empty">
      <Boxes size={24} />
      <strong>{title}</strong>
      <p>{detail}</p>
    </div>
  )
}
