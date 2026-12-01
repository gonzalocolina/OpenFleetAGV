import { useState } from 'react'

const W = 100
const H = 24

/** SVG points of a series scaled into the sparkline box. A flat series sits mid-height. */
export function sparkPoints(values: number[], width = W, height = H): [number, number][] {
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min
  return values.map((v, i) => [
    values.length === 1 ? width : (i / (values.length - 1)) * width,
    span === 0 ? height / 2 : height - 2 - ((v - min) / span) * (height - 4),
  ])
}

export function Sparkline({
  values,
  onHover,
}: {
  values: number[]
  onHover: (index: number | null) => void
}) {
  const [index, setIndex] = useState<number | null>(null)
  if (values.length < 2) return <div className="h-6" />
  const points = sparkPoints(values)
  const hovered = index === null ? undefined : points[index]
  const set = (i: number | null) => {
    setIndex(i)
    onHover(i)
  }
  return (
    <div
      className="relative h-6"
      onPointerMove={(e) => {
        const box = e.currentTarget.getBoundingClientRect()
        const k = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width))
        set(Math.round(k * (values.length - 1)))
      }}
      onPointerLeave={() => set(null)}
    >
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="h-full w-full overflow-visible" aria-hidden>
        <polyline
          points={points.map((p) => p.join(',')).join(' ')}
          fill="none"
          stroke="var(--color-spark)"
          strokeWidth={2}
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
        {hovered && (
          <line x1={hovered[0]} x2={hovered[0]} y1={0} y2={H} stroke="var(--color-muted)" vectorEffect="non-scaling-stroke" />
        )}
      </svg>
    </div>
  )
}
