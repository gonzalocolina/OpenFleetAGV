import { useId, useState } from 'react'

const W = 160
const H = 24
const PAD_TOP = 3
const PAD_BOTTOM = 2

export type SparkDomain = [number | null, number | null]

function resolveBounds(values: number[], domain?: SparkDomain): { lo: number; hi: number; flat: boolean } {
  const dataMin = Math.min(...values)
  const dataMax = Math.max(...values)
  const fixedLo = domain?.[0] ?? null
  const fixedHi = domain?.[1] ?? null

  if (fixedLo !== null || fixedHi !== null) {
    const lo = fixedLo ?? Math.min(dataMin, fixedHi ?? dataMin)
    const hi = fixedHi ?? Math.max(dataMax, lo + 1)
    return { lo, hi: hi <= lo ? lo + 1 : hi, flat: false }
  }

  const span = dataMax - dataMin
  if (span < 1e-6) {
    return { lo: dataMin - 1, hi: dataMax + 1, flat: true }
  }
  return { lo: dataMin, hi: dataMax, flat: false }
}

/** SVG points of a series scaled into the sparkline box. */
export function sparkPoints(
  values: number[],
  width = W,
  height = H,
  domain?: SparkDomain,
): [number, number][] {
  const { lo, hi, flat } = resolveBounds(values, domain)
  const span = hi - lo
  const usable = height - PAD_TOP - PAD_BOTTOM
  return values.map((v, i) => {
    const x = values.length === 1 ? width : (i / (values.length - 1)) * width
    if (flat) return [x, height * 0.58]
    const norm = Math.min(1, Math.max(0, (v - lo) / span))
    return [x, height - PAD_BOTTOM - norm * usable]
  })
}

function buildPaths(points: [number, number][], stepped: boolean, height: number): { line: string; area: string } {
  if (points.length === 0) return { line: '', area: '' }
  let d = `M ${points[0][0].toFixed(2)} ${points[0][1].toFixed(2)}`
  for (let i = 1; i < points.length; i++) {
    const [x, y] = points[i]
    if (stepped) {
      d += ` H ${x.toFixed(2)} V ${y.toFixed(2)}`
    } else {
      d += ` L ${x.toFixed(2)} ${y.toFixed(2)}`
    }
  }
  const first = points[0]
  const last = points[points.length - 1]
  const area = `${d} L ${last[0].toFixed(2)} ${height} L ${first[0].toFixed(2)} ${height} Z`
  return { line: d, area }
}

/**
 * Full-bleed bottom-anchored sparkline (Grafana Stat Panel / Tufte integration):
 * edge-to-edge trace fused into the lower band of the instrument cell via a subtle
 * vertical area fade, non-distorted endpoint anchor, optional threshold reference,
 * and interactive crosshair scrubbing.
 */
export function Sparkline({
  values,
  onHover,
  color = 'var(--spark)',
  marks = [],
  domain,
  threshold,
  stepped = false,
}: {
  values: number[]
  onHover: (index: number | null) => void
  color?: string
  marks?: number[]
  domain?: SparkDomain
  threshold?: number
  stepped?: boolean
}) {
  const gradId = useId()
  const [index, setIndex] = useState<number | null>(null)

  if (values.length < 2) {
    return <div className="h-[24px] w-full" aria-hidden />
  }

  const points = sparkPoints(values, W, H, domain)
  const { line, area } = buildPaths(points, stepped, H)
  const bounds = resolveBounds(values, domain)
  const thresholdY =
    threshold != null && !bounds.flat && threshold >= bounds.lo && threshold <= bounds.hi
      ? H - PAD_BOTTOM - ((threshold - bounds.lo) / (bounds.hi - bounds.lo)) * (H - PAD_TOP - PAD_BOTTOM)
      : null

  const activeIndex = index ?? values.length - 1
  const activePoint = points[activeIndex]
  const isHovered = index !== null
  const xPct = (activePoint[0] / W) * 100
  const yPct = (activePoint[1] / H) * 100

  const set = (i: number | null) => {
    setIndex(i)
    onHover(i)
  }

  return (
    <div
      className="relative h-[24px] w-full cursor-crosshair"
      onPointerMove={(e) => {
        const box = e.currentTarget.getBoundingClientRect()
        const k = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width))
        set(Math.round(k * (values.length - 1)))
      }}
      onPointerLeave={() => set(null)}
    >
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="block h-full w-full" aria-hidden>
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={bounds.flat ? 0.08 : 0.17} />
            <stop offset="100%" stopColor={color} stopOpacity={0.01} />
          </linearGradient>
        </defs>

        {thresholdY !== null && (
          <line
            x1={0}
            x2={W}
            y1={thresholdY}
            y2={thresholdY}
            stroke="var(--warning)"
            strokeOpacity={0.35}
            strokeDasharray="2 2"
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
          />
        )}

        <path d={area} fill={`url(#${gradId})`} />

        {marks.map((i) => (
          <line
            key={i}
            x1={points[i][0]}
            x2={points[i][0]}
            y1={0}
            y2={H}
            stroke="var(--accent)"
            strokeOpacity={0.6}
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
          />
        ))}

        <path
          d={line}
          fill="none"
          stroke={color}
          strokeWidth={1.25}
          strokeLinejoin={stepped ? 'miter' : 'round'}
          strokeLinecap="butt"
          vectorEffect="non-scaling-stroke"
        />

        {isHovered && (
          <line
            x1={activePoint[0]}
            x2={activePoint[0]}
            y1={0}
            y2={H}
            stroke="var(--ink-2)"
            strokeOpacity={0.55}
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
          />
        )}
      </svg>

      {/* Non-distorted endpoint / active sample anchor */}
      <span
        className="pointer-events-none absolute block"
        style={{
          left: `${xPct}%`,
          top: `${yPct}%`,
          width: isHovered ? 5 : 3.5,
          height: isHovered ? 5 : 3.5,
          background: color,
          boxShadow: isHovered ? '0 0 0 1px var(--chrome)' : undefined,
          transform:
            !isHovered && activeIndex === values.length - 1
              ? 'translate(-100%, -50%)'
              : 'translate(-50%, -50%)',
        }}
        aria-hidden
      />
    </div>
  )
}
