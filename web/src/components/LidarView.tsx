import { Eye, EyeOff, Maximize2, Minimize2, Radar, Radio } from 'lucide-react'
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

/** Colour for a classified LiDAR hit, shared with the floor map layer. */
export function hitColor(kind: LidarHitKind, palette: MapPalette): string {
  if (kind === 'protective') return FIELD_COLORS.protective
  if (kind === 'warning') return FIELD_COLORS.warning
  if (kind === 'dynamic') return palette.human
  return palette.lidar
}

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
  ctx.fillStyle = palette.floor
  ctx.fillRect(0, 0, width, height)

  const cx = width / 2
  const cy = height / 2
  const radiusPx = Math.min(width, height) / 2 - 14
  if (radiusPx <= 10) return
  const scale = radiusPx / maxRange // pixels per metre

  // Heading-up ego projection: +x forward = up, +y left = left.
  const toScreen = (x: number, y: number): [number, number] => [cx - y * scale, cy - x * scale]

  // Polar range rings (labels on the +45° diagonal so the forward corridor stays unobstructed).
  const ringStep = maxRange <= 4 ? 1 : maxRange <= 8 ? 2 : 4
  ctx.lineWidth = 1
  ctx.font = `10px ${MONO}`
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'
  for (let r = ringStep; r <= maxRange + 1e-6; r += ringStep) {
    const pxR = r * scale
    ctx.strokeStyle = r === maxRange ? palette.gridMajor : palette.grid
    ctx.beginPath()
    ctx.arc(cx, cy, pxR, 0, Math.PI * 2)
    ctx.stroke()
    ctx.fillStyle = palette.textMuted
    const d = pxR * Math.SQRT1_2
    ctx.fillText(`${r}m`, cx + d + 3, cy - d - 1)
  }

  // Cardinal crosshairs (0° front, ±90°, 180°).
  ctx.strokeStyle = palette.grid
  ctx.beginPath()
  ctx.moveTo(cx - radiusPx, cy)
  ctx.lineTo(cx + radiusPx, cy)
  ctx.moveTo(cx, cy - radiusPx)
  ctx.lineTo(cx, cy + radiusPx)
  ctx.stroke()

  // Diagonal 45° reference lines.
  const diag = radiusPx * Math.SQRT1_2
  ctx.setLineDash([3, 4])
  ctx.beginPath()
  ctx.moveTo(cx - diag, cy - diag)
  ctx.lineTo(cx + diag, cy + diag)
  ctx.moveTo(cx + diag, cy - diag)
  ctx.lineTo(cx - diag, cy + diag)
  ctx.stroke()
  ctx.setLineDash([])

  // Safety fields around the robot footprint (drawn in heading-up ego frame).
  const standby = fieldStatus(robot) === 'standby'
  const active = robot.safety.field
  const { length, width: footW } = robot.footprint
  const boxes = safetyFieldBoxes(robot)
  for (const box of boxes) {
    const on = active === box.field && !standby
    const color = on ? FIELD_COLORS[box.field] : '#8b98a9'
    const totalLen = length + box.front + box.rear
    const totalW = footW + 2 * box.side
    // Centre offset along +x (forward): +dir * (front - rear) / 2
    const centerX = (box.dir * (box.front - box.rear)) / 2
    const [sx, sy] = toScreen(centerX, 0)
    const rectW = totalW * scale
    const rectH = totalLen * scale
    const rad = Math.min(box.side + 0.12, 0.45) * scale
    ctx.beginPath()
    ctx.roundRect(sx - rectW / 2, sy - rectH / 2, rectW, rectH, rad)
    if (on) {
      ctx.globalAlpha = 0.16
      ctx.fillStyle = color
      ctx.fill()
    }
    ctx.globalAlpha = on ? 0.9 : standby && active === box.field ? 0.5 : 0.28
    ctx.strokeStyle = color
    ctx.lineWidth = on ? 1.5 : 1
    ctx.stroke()
    ctx.globalAlpha = 1
  }

  // Planned path projected into ego frame so obstacles blocking the route stand out immediately.
  if (robot.path.length > 0) {
    const egoPath = worldToRobotFrame(robot.pose, robot.path)
    ctx.save()
    ctx.beginPath()
    ctx.arc(cx, cy, radiusPx, 0, Math.PI * 2)
    ctx.clip()
    ctx.strokeStyle = STATE_COLORS[robot.state]
    ctx.globalAlpha = 0.7
    ctx.lineWidth = 1.75
    ctx.setLineDash([5, 4])
    ctx.beginPath()
    ctx.moveTo(cx, cy)
    for (const [px, py] of egoPath) {
      const [sx, sy] = toScreen(px, py)
      ctx.lineTo(sx, sy)
    }
    ctx.stroke()
    ctx.setLineDash([])
    ctx.restore()
  }

  // LiDAR rays from origin to each hit.
  if (showRays && summary.points.length > 0) {
    ctx.lineWidth = 1
    for (const pt of summary.points) {
      const [sx, sy] = toScreen(pt.x, pt.y)
      ctx.strokeStyle = hitColor(pt.kind, palette)
      ctx.globalAlpha = pt.kind === 'protective' ? 0.45 : pt.kind === 'warning' ? 0.35 : pt.kind === 'dynamic' ? 0.3 : 0.16
      ctx.beginPath()
      ctx.moveTo(cx, cy)
      ctx.lineTo(sx, sy)
      ctx.stroke()
    }
    ctx.globalAlpha = 1
  }

  // LiDAR hit points (draw static first, then dynamic/warning/protective on top).
  const order: Record<LidarHitKind, number> = { static: 0, dynamic: 1, warning: 2, protective: 3 }
  const sorted = [...summary.points].sort((a, b) => order[a.kind] - order[b.kind])
  for (const pt of sorted) {
    const [sx, sy] = toScreen(pt.x, pt.y)
    if (sx < -6 || sx > width + 6 || sy < -6 || sy > height + 6) continue
    const size = pt.kind === 'static' ? 2.5 : pt.kind === 'dynamic' ? 3.2 : 3.6
    ctx.fillStyle = hitColor(pt.kind, palette)
    ctx.beginPath()
    ctx.arc(sx, sy, size, 0, Math.PI * 2)
    ctx.fill()
  }

  // Highlight closest hit with a target ring.
  if (summary.closest && summary.closest.range <= maxRange * 1.15) {
    const [sx, sy] = toScreen(summary.closest.x, summary.closest.y)
    ctx.strokeStyle = hitColor(summary.closest.kind, palette)
    ctx.lineWidth = 1.25
    ctx.beginPath()
    ctx.arc(sx, sy, 6.5, 0, Math.PI * 2)
    ctx.stroke()
  }

  // AGV footprint at center (heading up).
  const rw = Math.max(8, footW * scale)
  const rh = Math.max(14, length * scale)
  ctx.beginPath()
  ctx.roundRect(cx - rw / 2, cy - rh / 2, rw, rh, Math.min(4, rw * 0.25))
  ctx.fillStyle = STATE_COLORS[robot.state]
  ctx.fill()
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.6)'
  ctx.lineWidth = 1.2
  ctx.stroke()

  // Heading chevron pointing up (+x forward).
  const chevY = cy - rh / 2 + Math.max(3, 0.08 * scale)
  const chevH = Math.max(4, Math.min(rh * 0.28, 0.3 * scale))
  const chevW = Math.max(3, rw * 0.28)
  ctx.beginPath()
  ctx.moveTo(cx, chevY)
  ctx.lineTo(cx - chevW, chevY + chevH)
  ctx.lineTo(cx + chevW, chevY + chevH)
  ctx.closePath()
  ctx.fillStyle = '#ffffff'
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
  const [rangeIdx, setRangeIdx] = useState(1) // default 8 m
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
    <div
      ref={containerRef}
      className={`relative overflow-hidden border border-line ${expanded ? 'aspect-[4/3]' : 'aspect-[4/3]'}`}
      onWheel={(e) => {
        if (Math.abs(e.deltaY) < 4) return
        cycleRange(e.deltaY > 0 ? 1 : -1)
      }}
    >
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={t('robot.lidarAlt', { id: robot.id })}
        className="block h-full w-full"
      />
      {summary.total === 0 && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-1 text-xs text-muted">
          <Radar size={18} />
          {t('robot.lidar.noSignal')}
        </div>
      )}
      <span className="pointer-events-none absolute top-0 left-0 flex items-center gap-1.5 bg-panel/85 px-2 py-1 font-mono text-[10px] font-medium tracking-wider text-ink-2 uppercase">
        <Radio size={11} className="text-accent" />
        {t('robot.lidar.points', { n: summary.total })}
      </span>
      <div className="absolute top-0 right-0 flex items-center border-b border-l border-line bg-panel/85">
        <button
          type="button"
          className="h-7 cursor-pointer px-1.5 font-mono text-[10.5px] text-ink-2 hover:bg-panel-3 hover:text-ink"
          title={t('robot.lidar.rangeHint')}
          aria-label={t('robot.lidar.rangeHint')}
          onClick={() => setRangeIdx((i) => (i + 1) % RANGES.length)}
        >
          {maxRange}m
        </button>
        <button
          type="button"
          className={`grid size-7 cursor-pointer place-items-center border-l border-line hover:bg-panel-3 ${
            showRays ? 'text-accent' : 'text-muted hover:text-ink'
          }`}
          title={showRays ? t('robot.lidar.rays.hide') : t('robot.lidar.rays.show')}
          aria-label={showRays ? t('robot.lidar.rays.hide') : t('robot.lidar.rays.show')}
          aria-pressed={showRays}
          onClick={() => setShowRays((v) => !v)}
        >
          <Radar size={13} />
        </button>
        <button
          type="button"
          className="grid size-7 cursor-pointer place-items-center border-l border-line text-ink-2 hover:bg-panel-3 hover:text-ink"
          title={toggleLabel}
          aria-label={toggleLabel}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
        </button>
      </div>
      <span className="pointer-events-none absolute bottom-0 left-0 bg-panel/85 px-2 py-0.5 font-mono text-[10px] text-muted">
        {t('robot.lidar.headingUp')}
      </span>
      <span className="pointer-events-none absolute right-0 bottom-0 bg-panel/85 px-2 py-0.5 font-mono text-[10px] text-muted">
        {robot.id} · 360°
      </span>
    </div>
  )

  const details = (
    <>
      <div className="grid grid-cols-3 gap-px border border-line bg-line text-[11px]">
        <div className="min-w-0 bg-panel px-2 py-1" title={t('robot.lidar.closestHint')}>
          <div className="truncate text-[10px] text-muted">{t('robot.lidar.closest')}</div>
          <div className="truncate font-mono font-medium tabular-nums" style={closestColor ? { color: closestColor } : undefined}>
            {summary.closest ? (
              <>
                {formatNumber(summary.closest.range, 2, ' m')}{' '}
                <span className="text-[10px] text-muted">{formatBearing(summary.closest.angle)}</span>
              </>
            ) : (
              '–'
            )}
          </div>
        </div>
        <div className="min-w-0 bg-panel px-2 py-1" title={t('robot.lidar.obstaclesHint')}>
          <div className="truncate text-[10px] text-muted">{t('robot.lidar.dynamic')}</div>
          <div className="truncate font-mono font-medium tabular-nums">
            {summary.dynamicCount}
            {(summary.protectiveCount > 0 || summary.warningCount > 0) && (
              <span className="ml-1 text-[10px] text-muted">
                ({summary.protectiveCount > 0 ? `${summary.protectiveCount}P` : ''}
                {summary.protectiveCount > 0 && summary.warningCount > 0 ? '/' : ''}
                {summary.warningCount > 0 ? `${summary.warningCount}W` : ''})
              </span>
            )}
          </div>
        </div>
        <button
          type="button"
          className={`flex min-w-0 cursor-pointer flex-col justify-center bg-panel px-2 py-1 text-left transition-colors hover:bg-panel-2 ${
            lidarOnMap ? 'text-accent' : 'text-ink-2'
          }`}
          aria-pressed={lidarOnMap}
          title={t('robot.lidar.onMapHint')}
          onClick={onToggleLidarOnMap}
        >
          <span className="truncate text-[10px] text-muted">{t('robot.lidar.onMap')}</span>
          <span className="flex items-center gap-1 font-medium">
            {lidarOnMap ? <Eye size={11} /> : <EyeOff size={11} />}
            <span className="truncate">{lidarOnMap ? t('robot.lidar.visible') : t('robot.lidar.hidden')}</span>
          </span>
        </button>
      </div>

      <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[10.5px] text-muted">
        <span className="flex items-center gap-1">
          <span className="size-1.5 rounded-full" style={{ background: palette.lidar }} />
          {t('robot.lidar.legend.static')}
        </span>
        <span className="flex items-center gap-1">
          <span className="size-1.5 rounded-full" style={{ background: palette.human }} />
          {t('robot.lidar.legend.dynamic')}
        </span>
        <span className="flex items-center gap-1">
          <span className="size-1.5 rounded-full" style={{ background: FIELD_COLORS.warning }} />
          {t('robot.field.warning')}
        </span>
        <span className="flex items-center gap-1">
          <span className="size-1.5 rounded-full" style={{ background: FIELD_COLORS.protective }} />
          {t('robot.field.protective')}
        </span>
      </div>
    </>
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
      <div className="grid aspect-[4/3] place-items-center border border-dashed border-line-strong text-xs text-muted">
        {t('robot.lidar.expanded')}
      </div>
      <div
        className="fixed inset-0 z-40 grid place-items-center bg-black/70 p-6"
        role="dialog"
        aria-modal="true"
        aria-label={t('robot.section.lidar')}
        onClick={() => setExpanded(false)}
      >
        <div
          className="flex w-[min(92vw,calc(80vh*4/3))] flex-col gap-2 border border-line-strong bg-panel p-3 shadow-[0_12px_36px_rgba(0,0,0,0.5)]"
          onClick={(e) => e.stopPropagation()}
        >
          <div className="flex items-center gap-2">
            <span className="panel-title">{t('robot.section.lidar')}</span>
            <span className="font-mono text-xs text-muted">{robot.id}</span>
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
