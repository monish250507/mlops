import { AreaChart, Area, BarChart, Bar, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

interface ChartProps {
  title: string
  data: any[]
  x: string
  y: string
  bar?: boolean
}

export function Chart({ title, data, x, y, bar = false }: ChartProps) {
  return (
    <article className="card chart">
      <header>
        <div>
          <p className="eyebrow">EVALUATION</p>
          <h2>{title}</h2>
        </div>
      </header>
      <ResponsiveContainer width="100%" height={250}>
        {bar ? (
          <BarChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
            <XAxis dataKey={x} tick={{ fill: '#8f8a80', fontSize: 11 }} />
            <YAxis tick={{ fill: '#8f8a80', fontSize: 11 }} />
            <Tooltip />
            <Bar dataKey={y} fill="#f06418" radius={[4, 4, 0, 0]} />
          </BarChart>
        ) : (
          <AreaChart data={data}>
            <CartesianGrid strokeDasharray="3 3" stroke="#ffffff12" />
            <XAxis dataKey={x} tick={{ fill: '#8f8a80', fontSize: 11 }} />
            <YAxis tick={{ fill: '#8f8a80', fontSize: 11 }} />
            <Tooltip />
            <Area type="monotone" dataKey={y} stroke="#f06418" fill="#f0641833" />
          </AreaChart>
        )}
      </ResponsiveContainer>
    </article>
  )
}
