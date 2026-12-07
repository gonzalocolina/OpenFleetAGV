import { useState } from 'react'

const W = 100
const H = 20

/** SVG points of a series scaled into the sparkline box. A flat series sits mid-height. */
export function sparkPoints(values: number[], width = W, height = H): [number, number][] {
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min
  return values.map((v, i) => [
    values.length === 1 ? width : (i / (values.length - 1)) * width,
    span === 0 ? height / 2 : height - 3 - ((v - min) / span) * (height - 6),
  ])
}

export function Sparkline({
  values,
  onHover,
  color = 'var(--spark)',
}: {
  values: number[]
  onHover: (index: number | null) => void
  color?: string
}) {
  const [index, setIndex] = useState<number | null>(null)
  if (values.length < 2) return <div className="h-5" />
  const points = sparkPoints(values)
  const hovered = index === null ? undefined : points[index]
  const last = points.at(-1)!
  const line = points.map((p) => p.join(',')).join(' ')
  const set = (i: number | null) => {
    setIndex(i)
    onHover(i)
  }
  return (
    <div
      className="relative h-5 cursor-crosshair"
      onPointerMove={(e) => {
        const box = e.currentTarget.getBoundingClientRect()
        const k = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width))
        set(Math.round(k * (values.length - 1)))
      }}
      onPointerLeave={() => set(null)}
    >
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="h-full w-full overflow-visible" aria-hidden>
        <polyline
          points={line}
          fill="none"
          stroke={color}
          strokeWidth={1.25}
          strokeLinejoin="round"
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
        />
        {hovered && (
          <line x1={hovered[0]} x2={hovered[0]} y1={0} y2={H} stroke="var(--muted)" strokeDasharray="2 2" vectorEffect="non-scaling-stroke" />
        )}
      </svg>
      {/* Markers in HTML so they stay round under the non-uniform SVG scaling. */}
      {[hovered ?? last].map(([x, y]) => (
        <span
          key="dot"
          className="pointer-events-none absolute size-[5px] -translate-x-1/2 -translate-y-1/2"
          style={{ left: `${x}%`, top: `${(y / H) * 100}%`, background: color }}
        />
      ))}
    </div>
  )
}
