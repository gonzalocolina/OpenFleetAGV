import { Eye, EyeOff, Maximize2, Minimize2, Radar } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { analyzeLidar, formatBearing, safetyFieldBoxes, worldToRobotFrame, type LidarHitKind, type LidarSummary } from '../lib/lidar'
import { formatNumber } from '../lib/format'
import { fieldStatus } from '../lib/safety'
import { FIELD_COLORS, MAP_PALETTES, STATE_COLORS, type MapPalette } from '../map/palette'
import { usePrefs } from '../prefs'
import type { RobotView } from '../types'
import { FieldChip } from './ui'

const RANGES = [4, 8, 12, 16] as const
const MONO = "'IBM Plex Mono', ui-monospace, Menlo, Consolas, monospace"

export function hitColor(kind: LidarHitKind, palette: MapPalette): string {
  if (kind === 'protective') return FIELD_COLORS.protective
  if (kind === 'warning') return FIELD_COLORS.warning
  if (kind === 'dynamic') return palette.human
  return palette.lidar
}

/** Flat square 2D polar LiDAR instrument (0 radius, 1px rings, 2px square hits, no glow). */
function drawEgoLidar(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  dpr: number,
  robot: RobotView,
  summary: LidarSummary,
  maxRange: number,
  showRays: boolean,
  palette: MapPalette,
) {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.fillStyle = palette.outside
  ctx.fillRect(0, 0, width, height)

  const cx = width / 2
  const cy = height / 2
  const radiusPx = Math.min(width, height) / 2 - 16
  if (radiusPx <= 10) return
  const scale = radiusPx / maxRange

  const toScreen = (x: number, y: number): [number, number] => [cx - y * scale, cy - x * scale]

  ctx.fillStyle = palette.floor
  ctx.beginPath()
  ctx.arc(cx, cy, radiusPx, 0, Math.PI * 2)
  ctx.fill()

  // Cardinal crosshairs only (no dashed diagonals).
  ctx.strokeStyle = palette.grid
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.moveTo(cx - radiusPx, cy)
  ctx.lineTo(cx + radiusPx, cy)
  ctx.moveTo(cx, cy - radiusPx)
  ctx.lineTo(cx, cy + radiusPx)
  ctx.stroke()

  // 1px polar range rings.
  const ringStep = maxRange <= 4 ? 1 : maxRange <= 8 ? 2 : 4
  for (let r = ringStep; r <= maxRange + 1e-6; r += ringStep) {
    const pxR = r * scale
    ctx.strokeStyle = r === maxRange ? palette.floorBorder : palette.grid
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.arc(cx, cy, pxR, 0, Math.PI * 2)
    ctx.stroke()
  }

  // Cardinal bearings outside outer ring.
  ctx.font = `400 9px ${MONO}`
  ctx.fillStyle = palette.rulerText
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText('0°', cx, cy - radiusPx - 8)
  ctx.fillText('180°', cx, cy + radiusPx + 8)
  ctx.textAlign = 'right'
  ctx.fillText('+90°', cx - radiusPx - 4, cy)
  ctx.textAlign = 'left'
  ctx.fillText('-90°', cx + radiusPx + 4, cy)

  // Safety fields: sharp 1px rectangles, 0 radius, 8% fill only when active.
  const standby = fieldStatus(robot) === 'standby'
  const active = robot.safety.field
  const { length, width: footW } = robot.footprint
  const boxes = safetyFieldBoxes(robot)
  for (const box of boxes) {
    const on = active === box.field && !standby
    const color = on ? FIELD_COLORS[box.field] : '#7D8894'
    const totalLen = length + box.front + box.rear
    const totalW = footW + 2 * box.side
    const centerX = (box.dir * (box.front - box.rear)) / 2
    const [sx, sy] = toScreen(centerX, 0)
    const rectW = totalW * scale
    const rectH = totalLen * scale
    if (on) {
      ctx.globalAlpha = 0.08
      ctx.fillStyle = color
      ctx.fillRect(sx - rectW / 2, sy - rectH / 2, rectW, rectH)
    }
    ctx.globalAlpha = on ? 0.9 : 0.35
    ctx.strokeStyle = color
    ctx.lineWidth = 1
    ctx.strokeRect(sx - rectW / 2, sy - rectH / 2, rectW, rectH)
    ctx.globalAlpha = 1
  }

  if (robot.path.length > 0) {
    const egoPath = worldToRobotFrame(robot.pose, robot.path)
    ctx.save()
    ctx.beginPath()
    ctx.arc(cx, cy, radiusPx, 0, Math.PI * 2)
    ctx.clip()
    ctx.strokeStyle = palette.accent
    ctx.globalAlpha = 0.75
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(cx, cy)
    for (const [px, py] of egoPath) {
      const [sx, sy] = toScreen(px, py)
      ctx.lineTo(sx, sy)
    }
    ctx.stroke()
    ctx.restore()
  }

  if (showRays && summary.points.length > 0) {
    ctx.save()
    ctx.beginPath()
    ctx.arc(cx, cy, radiusPx, 0, Math.PI * 2)
    ctx.clip()
    ctx.lineWidth = 1
    for (const pt of summary.points) {
      const [sx, sy] = toScreen(pt.x, pt.y)
      ctx.strokeStyle = hitColor(pt.kind, palette)
      ctx.globalAlpha = pt.kind === 'protective' ? 0.38 : pt.kind === 'warning' ? 0.3 : 0.11
      ctx.beginPath()
      ctx.moveTo(cx, cy)
      ctx.lineTo(sx, sy)
      ctx.stroke()
    }
    ctx.restore()
    ctx.globalAlpha = 1
  }

  // Hits: crisp 2px squares (no glowing circles).
  const order: Record<LidarHitKind, number> = { static: 0, dynamic: 1, warning: 2, protective: 3 }
  const sorted = [...summary.points].sort((a, b) => order[a.kind] - order[b.kind])
  for (const pt of sorted) {
    const [sx, sy] = toScreen(pt.x, pt.y)
    if (Math.hypot(sx - cx, sy - cy) > radiusPx + 3) continue
    const sz = pt.kind === 'static' ? 2.5 : 3.5
    ctx.fillStyle = hitColor(pt.kind, palette)
    ctx.fillRect(sx - sz / 2, sy - sz / 2, sz, sz)
  }

  // Range labels along +45° axis.
  ctx.font = `400 9px ${MONO}`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  for (let r = ringStep; r <= maxRange + 1e-6; r += ringStep) {
    const pxR = r * scale
    const d = pxR * Math.SQRT1_2
    ctx.fillStyle = palette.textMuted
    ctx.fillText(`${r}m`, cx + d, cy - d)
  }

  if (summary.closest && summary.closest.range <= maxRange * 1.05) {
    const [sx, sy] = toScreen(summary.closest.x, summary.closest.y)
    ctx.strokeStyle = hitColor(summary.closest.kind, palette)
    ctx.lineWidth = 1
    ctx.strokeRect(sx - 4.5, sy - 4.5, 9, 9)
  }

  // Flat true-footprint AGV rectangle at center (heading up).
  const rw = Math.max(8, footW * scale)
  const rh = Math.max(14, length * scale)
  ctx.fillStyle = STATE_COLORS[robot.state]
  ctx.fillRect(cx - rw / 2, cy - rh / 2, rw, rh)
  ctx.strokeStyle = palette.robotOutline
  ctx.lineWidth = 1
  ctx.strokeRect(cx - rw / 2, cy - rh / 2, rw, rh)

  ctx.beginPath()
  ctx.moveTo(cx, cy - rh / 2 + 2)
  ctx.lineTo(cx - rw * 0.25, cy - rh / 2 + Math.max(5, rh * 0.24))
  ctx.lineTo(cx + rw * 0.25, cy - rh / 2 + Math.max(5, rh * 0.24))
  ctx.closePath()
  ctx.fillStyle = palette.robotOutline
  ctx.fill()
}

export function LidarView({
  robot,
  lidarOnMap,
  onToggleLidarOnMap,
}: {
  robot: RobotView
  lidarOnMap: boolean
  onToggleLidarOnMap: () => void
}) {
  const { t, theme } = usePrefs()
  const [rangeIdx, setRangeIdx] = useState(1)
  const [showRays, setShowRays] = useState(true)
  const [expanded, setExpanded] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const maxRange = RANGES[rangeIdx]
  const summary = useMemo(() => analyzeLidar(robot), [robot])
  const palette = MAP_PALETTES[theme]

  useEffect(() => {
    if (!expanded) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.stopPropagation()
      setExpanded(false)
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [expanded])

  useEffect(() => {
    const container = containerRef.current
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!container || !canvas || !ctx) return

    const render = () => {
      const { width, height } = container.getBoundingClientRect()
      if (width <= 0 || height <= 0) return
      const dpr = window.devicePixelRatio || 1
      const pw = Math.round(width * dpr)
      const ph = Math.round(height * dpr)
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw
        canvas.height = ph
      }
      drawEgoLidar(ctx, width, height, dpr, robot, summary, maxRange, showRays, palette)
    }

    const observer = new ResizeObserver(render)
    observer.observe(container)
    render()
    return () => observer.disconnect()
  }, [robot, summary, maxRange, showRays, palette, expanded])

  const cycleRange = (delta: number) => {
    setRangeIdx((i) => Math.min(RANGES.length - 1, Math.max(0, i + delta)))
  }

  const toggleLabel = expanded ? t('robot.lidar.shrink') : t('robot.lidar.expand')
  const closestColor =
    summary.closest?.kind === 'protective'
      ? 'var(--critical)'
      : summary.closest?.kind === 'warning'
        ? 'var(--warning)'
        : undefined

  const viewport = (
    <div className="border border-line">
      <div
        ref={containerRef}
        className={`relative overflow-hidden ${expanded ? 'aspect-square max-h-[65vh]' : 'h-[164px]'}`}
        onWheel={(e) => {
          if (Math.abs(e.deltaY) < 4) return
          cycleRange(e.deltaY > 0 ? 1 : -1)
        }}
      >
        <canvas ref={canvasRef} role="img" aria-label={t('robot.lidarAlt', { id: robot.id })} className="block h-full w-full" />
        {summary.total === 0 && (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-1 text-[11px] text-muted">
            <Radar size={16} />
            {t('robot.lidar.noSignal')}
          </div>
        )}
      </div>

      {/* 24px docked control bar under the plot (no floating HUD over the radar). */}
      <div className="flex h-6 items-center gap-2 border-t border-line bg-chrome px-2 font-mono text-[10px] text-muted">
        <span className="text-ink-2 tabular-nums">{t('robot.lidar.points', { n: summary.total })}</span>
        <span>·</span>
        <span>{t('robot.lidar.headingUp')}</span>
        <span className="flex-1" />
        <button
          type="button"
          className="cursor-pointer px-1 text-ink-2 hover:text-ink"
          title={t('robot.lidar.rangeHint')}
          aria-label={t('robot.lidar.rangeHint')}
          onClick={() => setRangeIdx((i) => (i + 1) % RANGES.length)}
        >
          {maxRange} m
        </button>
        <button
          type="button"
          className={`icon-btn size-5 ${showRays ? 'text-accent' : ''}`}
          title={showRays ? t('robot.lidar.rays.hide') : t('robot.lidar.rays.show')}
          aria-label={showRays ? t('robot.lidar.rays.hide') : t('robot.lidar.rays.show')}
          aria-pressed={showRays}
          onClick={() => setShowRays((v) => !v)}
        >
          <Radar size={11} />
        </button>
        <button
          type="button"
          className={`icon-btn size-5 ${lidarOnMap ? 'text-accent' : ''}`}
          aria-pressed={lidarOnMap}
          title={t('robot.lidar.onMapHint')}
          aria-label={t('robot.lidar.onMapHint')}
          onClick={onToggleLidarOnMap}
        >
          {lidarOnMap ? <Eye size={11} /> : <EyeOff size={11} />}
        </button>
        <button
          type="button"
          className="icon-btn size-5"
          title={toggleLabel}
          aria-label={toggleLabel}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? <Minimize2 size={11} /> : <Maximize2 size={11} />}
        </button>
      </div>
    </div>
  )

  const details = (
    <div className="flex items-center justify-between gap-2 text-[11px] text-muted">
      <span title={t('robot.lidar.closestHint')}>
        {t('robot.lidar.closest')}:{' '}
        <span className="font-mono text-ink" style={closestColor ? { color: closestColor } : undefined}>
          {summary.closest ? `${formatNumber(summary.closest.range, 2, ' m')} ${formatBearing(summary.closest.angle)}` : '–'}
        </span>
      </span>
      <span title={t('robot.lidar.obstaclesHint')}>
        {t('robot.lidar.dynamic')}: <span className="font-mono text-ink">{summary.dynamicCount}</span>
      </span>
    </div>
  )

  if (!expanded) {
    return (
      <div className="flex flex-col gap-1.5">
        {viewport}
        {details}
      </div>
    )
  }

  return (
    <>
      <div className="grid h-[216px] place-items-center border border-dashed border-line-strong text-[11px] text-muted">
        {t('robot.lidar.expanded')}
      </div>
      <div
        className="fixed inset-0 z-40 grid place-items-center bg-black/75 p-6"
        role="dialog"
        aria-modal="true"
        aria-label={t('robot.section.lidar')}
        onClick={() => setExpanded(false)}
      >
        <div
          className="flex w-[min(90vw,640px)] flex-col gap-2 border border-line-strong bg-panel p-3"
          onClick={(e) => e.stopPropagation()}
        >
          <div className="flex items-center gap-2">
            <span className="panel-title">{t('robot.section.lidar')}</span>
            <span className="font-mono text-[11px] text-muted">{robot.id}</span>
            <span className="flex-1" />
            <FieldChip robot={robot} />
          </div>
          {viewport}
          {details}
        </div>
      </div>
    </>
  )
}
