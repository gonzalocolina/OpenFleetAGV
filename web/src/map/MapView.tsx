import { ArrowRight, Crosshair, Layers as LayersIcon, LoaderCircle, LocateFixed, Maximize2, Minus, Plus, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { FieldChip, StateChip } from '../components/ui'
import { formatPercent } from '../lib/format'
import type { MessageKey } from '../i18n'
import { usePrefs, type Theme } from '../prefs'
import { store } from '../store'
import { useDashboard } from '../useStore'
import type { Layout, RobotState, Snapshot } from '../types'
import { drawMap, minimapBox, stationAnchor, type LayerKey, type Layers, type OccupancyLayer, type Scene } from './draw'
import { MAP_PALETTES, STATE_COLORS } from './palette'
import {
  centerOn,
  fitView,
  lerpPose,
  pan,
  pointInFootprint,
  scaleLimits,
  screenToWorld,
  zoomAt,
  type Size,
  type View,
} from './transform'

const FIT_PADDING = 26

const EMPTY_SCENE: Scene = { robots: [], humans: [], forklifts: [], loads: [] }

const LAYER_GROUPS: { title: MessageKey; keys: LayerKey[] }[] = [
  { title: 'map.layers.infra', keys: ['occupancy', 'zones', 'lanes', 'stations', 'nodes'] },
  { title: 'map.layers.fleet', keys: ['loads', 'paths', 'safety', 'humans', 'forklifts'] },
  { title: 'map.layers.diag', keys: ['lidar', 'detections', 'ghost'] },
]

function hexToRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.replace('#', ''), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** Recolor grayscale ROS occupancy bitmap into theme-native occupied/free/unknown canvas. */
function recolorOccupancy(img: HTMLImageElement, layout: Layout, theme: Theme): OccupancyLayer {
  const palette = MAP_PALETTES[theme]
  const w = img.naturalWidth
  const h = img.naturalHeight
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(img, 0, 0)
  const data = ctx.getImageData(0, 0, w, h)
  const px = data.data
  const wall = hexToRgb(palette.wall)
  const floor = hexToRgb(palette.floor)
  const outside = hexToRgb(palette.outside)

  for (let i = 0; i < px.length; i += 4) {
    const v = px[i]
    const rgb = v < 80 ? wall : v > 230 ? floor : outside
    px[i] = rgb[0]
    px[i + 1] = rgb[1]
    px[i + 2] = rgb[2]
    px[i + 3] = 255
  }
  ctx.putImageData(data, 0, 0)

  // Real commissioning PGM is 0.05 m/px with origin [-0.55, -0.55]; fallback 0.1 m/px is [0, 0].
  const isPgm = w > layout.width * 15
  const res = isPgm ? 0.05 : layout.width / w
  const originX = isPgm ? -0.55 : 0
  const originY = isPgm ? -0.55 : 0
  return { canvas, originX, originY, width: w * res, height: h * res }
}

/** Fetch `/api/map.png` once per mapId and cache its recolored canvas per theme. */
function useOccupancy(layout: Layout | null, theme: Theme): OccupancyLayer | null {
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const mapId = layout?.mapId ?? 'default'

  useEffect(() => {
    if (!layout) return
    let cancelled = false
    const image = new Image()
    image.onload = () => {
      if (!cancelled) setImg(image)
    }
    image.onerror = () => {
      if (!cancelled) setImg(null)
    }
    image.src = api.mapPngUrl()
    return () => {
      cancelled = true
    }
  }, [mapId, layout !== null])

  return useMemo(() => (img && layout ? recolorOccupancy(img, layout, theme) : null), [img, layout, theme])
}

function interpolate(from: Scene, to: Scene, k: number): Scene {
  if (k >= 1) return to
  const humans = new Map(from.humans.map((h) => [h.id, h]))
  const forklifts = new Map(from.forklifts.map((f) => [f.id, f]))
  const robots = new Map(from.robots.map((r) => [r.id, r]))
  return {
    loads: to.loads,
    humans: to.humans.map((h) => {
      const prev = humans.get(h.id)
      return prev ? { ...h, ...lerpPose(prev, h, k) } : h
    }),
    forklifts: to.forklifts.map((f) => {
      const prev = forklifts.get(f.id)
      return prev ? { ...f, ...lerpPose(prev, f, k) } : f
    }),
    robots: to.robots.map((r) => {
      const prev = robots.get(r.id)
      if (!prev) return r
      return {
        ...r,
        pose: lerpPose(prev.pose, r.pose, k),
        truePose: prev.truePose && r.truePose ? lerpPose(prev.truePose, r.truePose, k) : r.truePose,
      }
    }),
  }
}

export const LAYER_SHORTCUTS: Partial<Record<LayerKey, string>> = { lidar: 'l', detections: 'd', ghost: 'g' }

function typing(target: EventTarget | null) {
  const el = target as HTMLElement | null
  return Boolean(el && (el.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA'].includes(el.tagName)))
}

type HoverTarget = { kind: 'robot' | 'station'; id: string }

const stationName = (layout: Layout, id: string, lang: 'es' | 'en') => {
  const st = layout.stations[id]
  return st ? (lang === 'es' ? st.label_es : st.label_en) : id
}

function MapTooltip({ target, layout }: { target: HoverTarget; layout: Layout }) {
  const { t, lang } = usePrefs()
  const robot = useDashboard((s) => (target.kind === 'robot' ? (s.snapshot?.robots.find((r) => r.id === target.id) ?? null) : null))
  const order = useDashboard((s) => (robot?.orderId ? (s.snapshot?.orders.find((o) => o.id === robot.orderId) ?? null) : null))
  const loadsKey = useDashboard((s) =>
    target.kind === 'station' ? (s.snapshot?.loads.filter((l) => l.station === target.id && !l.carriedBy).map((l) => l.id).join(', ') ?? '') : '',
  )
  const name = (id: string) => stationName(layout, id, lang)

  if (target.kind === 'station') {
    const st = layout.stations[target.id]
    if (!st) return null
    return (
      <>
        <div className="font-semibold text-ink">{name(st.id)}</div>
        {st.load_kind !== 'none' && (
          <div className="mt-1 flex gap-2">
            <span className="text-muted">{t('robot.load')}</span>
            <span className="font-mono text-ink-2">{loadsKey || '–'}</span>
          </div>
        )}
      </>
    )
  }
  if (!robot) return null
  return (
    <>
      <div className="flex items-center gap-3">
        <span className="font-mono font-semibold text-ink">{robot.id}</span>
        <span className="flex-1" />
        <StateChip state={robot.state} />
      </div>
      <div className="mt-1 flex items-center gap-2">
        <span className="text-muted">{t('fleet.battery')}</span>
        <span className="text-ink tabular-nums">{formatPercent(robot.battery.soc)}</span>
        {robot.safety.field !== 'clear' && (
          <>
            <span className="flex-1" />
            <FieldChip robot={robot} />
          </>
        )}
      </div>
      <div className="mt-0.5 flex gap-2">
        <span className="text-muted">{t('fleet.order')}</span>
        {robot.orderId ? (
          <span>
            <span className="font-mono text-ink">{robot.orderId}</span>
            {order && <span className="text-ink-2"> · {name(order.source)} → {name(order.destination)}</span>}
          </span>
        ) : (
          '–'
        )}
      </div>
    </>
  )
}

interface Props {
  layout: Layout | null
  selectedId: string | null
  onSelect: (id: string | null) => void
  layers: Layers
  onLayersChange: (update: (layers: Layers) => Layers) => void
  pick: { robot: string; done: (station: string) => void } | null
  onCancelPick: () => void
  focusOrderId: string | null
  onClearOrder: () => void
}

export function MapView({ layout, selectedId, onSelect, layers, onLayersChange, pick, onCancelPick, focusOrderId, onClearOrder }: Props) {
  const { t, tv, lang, theme } = usePrefs()
  const occupancy = useOccupancy(layout, theme)
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const cursorRef = useRef<HTMLSpanElement>(null)
  const scaleBarRef = useRef<HTMLSpanElement>(null)
  const scaleLabelRef = useRef<HTMLSpanElement>(null)
  const viewRef = useRef<View | null>(null)
  const sizeRef = useRef<Size>({ width: 0, height: 0 })
  const dirtyRef = useRef(true)
  const animRef = useRef({ from: EMPTY_SCENE, to: EMPTY_SCENE, shown: EMPTY_SCENE, start: 0, duration: 200 })
  const snapshotRef = useRef<Snapshot | null>(null)
  const [panel, setPanel] = useState<'layers' | null>(null)
  const [highlightState, setHighlightState] = useState<RobotState | null>(null)
  const [follow, setFollow] = useState(false)
  const [hover, setHover] = useState<HoverTarget | null>(null)
  const tooltipRef = useRef<HTMLDivElement>(null)
  const following = follow && selectedId !== null

  const routeKey = useDashboard((s) => {
    const focused = focusOrderId ? s.snapshot?.orders.find((o) => o.id === focusOrderId) : undefined
    if (focused) return [focused.source, focused.destination, focused.id, focused.robot ?? ''].join('|')
    const robot = s.snapshot?.robots.find((r) => r.id === selectedId)
    const order = robot?.orderId ? s.snapshot?.orders.find((o) => o.id === robot.orderId) : undefined
    return order ? `${order.source}|${order.destination}` : ''
  })
  const { route, orderFocus } = useMemo(() => {
    if (!routeKey) return { route: null, orderFocus: null }
    const [source, destination, order, robot] = routeKey.split('|')
    return { route: { source, destination }, orderFocus: order ? { order, robot: robot || null } : null }
  }, [routeKey])
  const picking = pick !== null
  const countsKey = useDashboard((s) => {
    const snap = s.snapshot
    if (!snap) return ''
    return [snap.humans.length, snap.forklifts.length, ...snap.robots.map((r) => r.state)].join('|')
  })
  const counts = useMemo(() => {
    const [humans = '0', forklifts = '0', ...states] = countsKey ? countsKey.split('|') : []
    const byState: Partial<Record<RobotState, number>> = {}
    for (const st of states as RobotState[]) byState[st] = (byState[st] ?? 0) + 1
    return { humans: Number(humans), forklifts: Number(forklifts), states: byState }
  }, [countsKey])

  const shownHighlight = highlightState && counts.states[highlightState] ? highlightState : null

  const propsRef = useRef({ layout, occupancy, selectedId, layers, theme, lang, t, tv, highlightState: shownHighlight, route, orderFocus, picking, following })
  useEffect(() => {
    propsRef.current = { layout, occupancy, selectedId, layers, theme, lang, t, tv, highlightState: shownHighlight, route, orderFocus, picking, following }
    dirtyRef.current = true
  }, [layout, occupancy, selectedId, layers, theme, lang, t, tv, shownHighlight, route, orderFocus, picking, following])

  useEffect(() => {
    if (selectedId === null) setFollow(false)
  }, [selectedId])

  const currentView = useCallback((): View | null => {
    const { layout: l } = propsRef.current
    if (!l) return null
    return viewRef.current ?? fitView(l, sizeRef.current, FIT_PADDING)
  }, [])

  const zoom = useCallback(
    (factor: number, sx?: number, sy?: number) => {
      const view = currentView()
      const { layout: l } = propsRef.current
      if (!view || !l) return
      const { width, height } = sizeRef.current
      const limits = scaleLimits(l, sizeRef.current, FIT_PADDING)
      viewRef.current = zoomAt(view, sx ?? width / 2, sy ?? height / 2, factor, limits)
      dirtyRef.current = true
    },
    [currentView],
  )

  const fit = useCallback(() => {
    viewRef.current = null
    dirtyRef.current = true
  }, [])

  useEffect(() => {
    let lastArrival = performance.now()
    const apply = () => {
      const snapshot = store.getState().snapshot
      if (!snapshot || snapshot === snapshotRef.current) return
      snapshotRef.current = snapshot
      const now = performance.now()
      const anim = animRef.current
      anim.from = anim.shown
      anim.to = snapshot
      anim.start = now
      anim.duration = Math.min(400, Math.max(50, now - lastArrival))
      lastArrival = now
      dirtyRef.current = true
    }
    apply()
    return store.subscribe(apply)
  }, [])

  useEffect(() => {
    const container = containerRef.current
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!container || !canvas || !ctx) return
    const resize = () => {
      const { width, height } = container.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      sizeRef.current = { width, height }
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
      dirtyRef.current = true
    }
    const observer = new ResizeObserver(resize)
    observer.observe(container)
    window.addEventListener('resize', resize)
    resize()

    let frame = 0
    const render = (now: number) => {
      frame = requestAnimationFrame(render)
      const anim = animRef.current
      const k = Math.min(1, Math.max(0, (now - anim.start) / anim.duration))
      const animating = anim.shown !== anim.to
      if (!dirtyRef.current && !animating) return
      dirtyRef.current = false
      anim.shown = interpolate(anim.from, anim.to, k)
      const p = propsRef.current
      if (p.following && p.layout) {
        const robot = anim.shown.robots.find((r) => r.id === p.selectedId)
        if (robot) {
          const scale = viewRef.current?.scale ?? fitView(p.layout, sizeRef.current, FIT_PADDING).scale * 2
          viewRef.current = centerOn(scale, sizeRef.current, robot.pose.x, robot.pose.y)
        }
      }
      const view = currentView()
      if (!p.layout || !view) return

      // Update docked status-bar scale indicator without React re-renders.
      const metres = view.scale > 60 ? 1 : view.scale > 20 ? 2 : 5
      if (scaleBarRef.current) scaleBarRef.current.style.width = `${Math.round(metres * view.scale)}px`
      if (scaleLabelRef.current) scaleLabelRef.current.textContent = `${metres} m`

      drawMap(ctx, {
        layout: p.layout,
        scene: anim.shown,
        view,
        size: sizeRef.current,
        dpr: window.devicePixelRatio || 1,
        palette: MAP_PALETTES[p.theme],
        layers: p.layers,
        selectedId: p.selectedId,
        lang: p.lang,
        classLabel: (cls) => p.tv('cls', cls),
        occupancy: p.occupancy,
        fitted: viewRef.current === null,
        highlightState: p.highlightState,
        route: p.route,
        orderFocus: p.orderFocus,
        picking: p.picking,
        kindLabel: (kind) => p.t(`stationKind.${kind}` as MessageKey),
      })
    }
    frame = requestAnimationFrame(render)

    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const box = canvas.getBoundingClientRect()
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY
      zoom(Math.exp(-delta * 0.0015), e.clientX - box.left, e.clientY - box.top)
    }
    canvas.addEventListener('wheel', onWheel, { passive: false })

    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      window.removeEventListener('resize', resize)
      canvas.removeEventListener('wheel', onWheel)
    }
  }, [currentView, zoom])

  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null)

  const local = (e: React.PointerEvent): [number, number] => {
    const box = e.currentTarget.getBoundingClientRect()
    return [e.clientX - box.left, e.clientY - box.top]
  }

  const robotAt = (sx: number, sy: number): string | null => {
    const view = currentView()
    if (!view) return null
    const [x, y] = screenToWorld(view, sx, sy)
    const margin = 6 / view.scale
    const hit = [...animRef.current.shown.robots]
      .reverse()
      .find((r) => pointInFootprint(x, y, r.pose, r.footprint.length, r.footprint.width, margin))
    return hit?.id ?? null
  }

  const stationAt = (sx: number, sy: number): string | null => {
    const view = currentView()
    const l = propsRef.current.layout
    if (!view || !l) return null
    const [x, y] = screenToWorld(view, sx, sy)
    const radius = Math.max(1.5, 14 / view.scale)
    let best: [string, number] | null = null
    for (const st of Object.values(l.stations)) {
      const anchor = stationAnchor(l, st)
      if (!anchor) continue
      const d = Math.hypot(anchor[0] - x, anchor[1] - y)
      if (d <= radius && (!best || d < best[1])) best = [st.id, d]
    }
    return best?.[0] ?? null
  }

  const showTooltip = (target: HoverTarget | null, sx: number, sy: number) => {
    setHover((h) => (h?.kind === target?.kind && h?.id === target?.id ? h : target))
    const el = tooltipRef.current
    if (!el || !target) return
    const { width, height } = sizeRef.current
    const left = sx + 14 + 240 > width ? sx - 14 - el.offsetWidth : sx + 14
    const top = Math.min(sy + 14, height - el.offsetHeight - 8)
    el.style.transform = `translate(${Math.max(4, left)}px, ${Math.max(4, top)}px)`
  }

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { x: e.clientX, y: e.clientY, moved: false }
    setPanel(null)
  }

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const view = currentView()
    if (!view) return
    const [sx, sy] = local(e)
    const [wx, wy] = screenToWorld(view, sx, sy)
    const l = propsRef.current.layout
    const onFloor = l !== null && wx >= 0 && wy >= 0 && wx <= l.width && wy <= l.height
    if (cursorRef.current) cursorRef.current.textContent = onFloor ? `x ${wx.toFixed(1)}  y ${wy.toFixed(1)} m` : '–'
    const d = drag.current
    if (!d) {
      const robot = robotAt(sx, sy)
      const station = robot ? null : stationAt(sx, sy)
      e.currentTarget.style.cursor = pick ? (station ? 'pointer' : 'crosshair') : robot ? 'pointer' : 'grab'
      const target: HoverTarget | null = robot ? { kind: 'robot', id: robot } : station ? { kind: 'station', id: station } : null
      showTooltip(target, sx, sy)
      e.currentTarget.title = target ? '' : t('map.hint')
      return
    }
    const dx = e.clientX - d.x
    const dy = e.clientY - d.y
    if (!d.moved && Math.hypot(dx, dy) < 4) return
    if (!d.moved) {
      setFollow(false)
      showTooltip(null, 0, 0)
    }
    viewRef.current = pan(view, dx, dy)
    drag.current = { x: e.clientX, y: e.clientY, moved: true }
    e.currentTarget.style.cursor = 'grabbing'
    dirtyRef.current = true
  }

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current
    drag.current = null
    if (!d || d.moved) return
    const [sx, sy] = local(e)
    const view = currentView()
    const l = propsRef.current.layout
    const mini = view && l ? minimapBox(l, view, sizeRef.current) : null
    if (view && l && mini) {
      const [x0, y0, w, h] = mini.box
      if (sx >= x0 && sx <= x0 + w && sy >= y0 && sy <= y0 + h) {
        setFollow(false)
        viewRef.current = centerOn(view.scale, sizeRef.current, (sx - x0) / mini.k, l.height - (sy - y0) / mini.k)
        dirtyRef.current = true
        return
      }
    }
    if (pick) {
      const station = stationAt(sx, sy)
      if (station) pick.done(station)
      return
    }
    onSelect(robotAt(sx, sy))
  }

  const onKeyDown = (e: React.KeyboardEvent) => {
    const step = 40
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [step, 0],
      ArrowRight: [-step, 0],
      ArrowUp: [0, step],
      ArrowDown: [0, -step],
    }
    const move = moves[e.key]
    const view = currentView()
    if (move && view) {
      viewRef.current = pan(view, ...move)
      dirtyRef.current = true
    } else if (e.key === '+' || e.key === '=') zoom(1.25)
    else if (e.key === '-') zoom(0.8)
    else if (e.key === '0') fit()
    else return
    e.preventDefault()
  }

  const keyState = useRef({ pick, shownHighlight, onSelect, onCancelPick, onLayersChange, selectedId, focusOrderId, onClearOrder })
  keyState.current = { pick, shownHighlight, onSelect, onCancelPick, onLayersChange, selectedId, focusOrderId, onClearOrder }
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || typing(e.target)) return
      const k = keyState.current
      const key = e.key.toLowerCase()
      const layer = (Object.keys(LAYER_SHORTCUTS) as LayerKey[]).find((l) => LAYER_SHORTCUTS[l] === key)
      if (e.key === 'Escape') {
        if (k.pick) k.onCancelPick()
        else if (k.shownHighlight) setHighlightState(null)
        else if (k.focusOrderId) k.onClearOrder()
        else k.onSelect(null)
      } else if (/^[1-9]$/.test(e.key)) {
        const robot = store.getState().snapshot?.robots[Number(e.key) - 1]
        if (!robot) return
        k.onSelect(robot.id)
      } else if (layer) {
        k.onLayersChange((l) => ({ ...l, [layer]: !l[layer] }))
      } else if (key === 'f' && k.selectedId) {
        setFollow((f) => !f)
      } else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col bg-workspace" aria-label={t('map.title')}>
      {/* 32px docked map toolbar — replaces all floating map HUD widgets. */}
      <div className="relative flex h-8 shrink-0 items-center gap-2 border-b border-line bg-panel px-3">
        <span className="panel-title">{t('map.title')}</span>
        {layout && (
          <span className="font-mono text-[11px] text-muted">
            {layout.mapId ?? ''} · {layout.width}×{layout.height} m
          </span>
        )}

        {pick && (
          <div role="status" className="ml-3 flex items-center gap-1.5 bg-accent-soft px-2 py-0.5 text-[11px] text-ink">
            <Crosshair size={12} className="text-accent" />
            {t('map.pick', { id: pick.robot })}
            <button type="button" className="icon-btn size-4" title={t('map.pick.cancel')} aria-label={t('map.pick.cancel')} onClick={onCancelPick}>
              <X size={11} />
            </button>
          </div>
        )}

        <div className="flex-1" />

        <div className="flex items-center gap-0.5">
          <button type="button" className="icon-btn" title={t('map.zoomOut')} aria-label={t('map.zoomOut')} onClick={() => zoom(1 / 1.3)}>
            <Minus size={13} />
          </button>
          <button type="button" className="icon-btn" title={t('map.zoomIn')} aria-label={t('map.zoomIn')} onClick={() => zoom(1.3)}>
            <Plus size={13} />
          </button>
          <button
            type="button"
            className="icon-btn"
            title={t('map.fit')}
            aria-label={t('map.fit')}
            onClick={() => {
              setFollow(false)
              fit()
            }}
          >
            <Maximize2 size={12} />
          </button>
          <button
            type="button"
            className={`icon-btn ${following ? '!bg-accent !text-white' : ''}`}
            title={`${t('map.follow')} (F)`}
            aria-label={t('map.follow')}
            aria-pressed={following}
            disabled={!selectedId}
            onClick={() => setFollow(!following)}
          >
            <LocateFixed size={13} />
          </button>
        </div>

        <span className="h-4 w-px bg-line" aria-hidden />

        <button
          type="button"
          className={`tool-btn ${layers.occupancy ? 'text-ink underline decoration-2 underline-offset-4' : 'text-muted'}`}
          aria-pressed={layers.occupancy}
          onClick={() => onLayersChange((l) => ({ ...l, occupancy: !l.occupancy }))}
        >
          {t('map.layer.occupancy')}
        </button>

        <button
          type="button"
          className={`tool-btn ${panel === 'layers' ? 'bg-panel-2 text-ink' : ''}`}
          title={t('map.layers')}
          aria-label={t('map.layers')}
          aria-expanded={panel === 'layers'}
          onClick={() => setPanel(panel === 'layers' ? null : 'layers')}
        >
          <LayersIcon size={12} />
          {t('map.layers')}
        </button>

        {panel === 'layers' && (
          <fieldset className="absolute top-8 right-0 z-30 max-h-[65vh] w-56 overflow-auto border-b border-l border-line bg-panel py-1.5 text-[12px]">
            <legend className="sr-only">{t('map.layers')}</legend>
            {LAYER_GROUPS.map((group, idx) => (
              <div key={group.title} className={idx > 0 ? 'mt-1 border-t border-line pt-1' : ''}>
                <div className="instrument-label px-3 py-1">{t(group.title)}</div>
                {group.keys.map((key) => (
                  <label key={key} className="flex cursor-pointer items-center gap-2 px-3 py-1 hover:bg-panel-2">
                    <input
                      type="checkbox"
                      className="size-3.5 cursor-pointer accent-[var(--accent)]"
                      checked={layers[key]}
                      onChange={(e) => onLayersChange((l) => ({ ...l, [key]: e.target.checked }))}
                    />
                    <span className="flex-1 text-ink-2">{t(`map.layer.${key}`)}</span>
                    {LAYER_SHORTCUTS[key] && (
                      <kbd className="font-mono text-[10px] text-muted uppercase" title={t('map.shortcut')}>
                        {LAYER_SHORTCUTS[key]}
                      </kbd>
                    )}
                  </label>
                ))}
              </div>
            ))}
          </fieldset>
        )}
      </div>

      {/* Occupancy + CAD viewport */}
      <div ref={containerRef} className="relative min-h-0 flex-1 overflow-hidden">
        <canvas
          ref={canvasRef}
          tabIndex={0}
          role="img"
          aria-label={`${t('map.title')}. ${t('map.hint')}`}
          title={t('map.hint')}
          className="absolute inset-0 h-full w-full touch-none"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={() => (drag.current = null)}
          onPointerLeave={() => {
            if (cursorRef.current) cursorRef.current.textContent = '–'
            showTooltip(null, 0, 0)
          }}
          onKeyDown={onKeyDown}
        />

        {!layout && (
          <div className="absolute inset-0 grid place-items-center text-[12px] text-muted">
            <span className="flex items-center gap-2">
              <LoaderCircle size={14} className="animate-spin" />
              {t('map.loading')}
            </span>
          </div>
        )}

        <div
          ref={tooltipRef}
          role="tooltip"
          className={`pointer-events-none absolute top-0 left-0 z-10 max-w-[240px] border border-line-strong bg-panel px-2.5 py-1.5 text-[11px] ${
            hover && layout ? '' : 'hidden'
          }`}
        >
          {hover && layout && <MapTooltip target={hover} layout={layout} />}
        </div>
      </div>

      {/* 24px docked status bar: scale, text-only state counts (no dots), focused order, cursor coords. */}
      <div className="flex h-6 shrink-0 items-center gap-3 border-t border-line bg-chrome px-3 text-[11px] leading-[14px] text-muted">
        <div className="flex shrink-0 items-center gap-2">
          <span ref={scaleBarRef} className="inline-block h-1.5 w-12 border-x border-b border-ink-2" />
          <span ref={scaleLabelRef} className="font-mono text-[10px] text-ink-2 tabular-nums">
            5 m
          </span>
        </div>

        <span className="h-3 w-px bg-line" aria-hidden />

        <ul className="flex min-w-0 flex-1 items-center gap-3 overflow-hidden whitespace-nowrap" aria-label={t('map.legend')}>
          {(Object.keys(STATE_COLORS) as RobotState[]).map((s) => {
            const n = counts.states[s] ?? 0
            const active = shownHighlight === s
            if (!n) return null
            const abnormal = s === 'ERROR' || s === 'WAITING' || s === 'PAUSED'
            return (
              <li key={s}>
                <button
                  type="button"
                  aria-pressed={active}
                  title={t('map.legend.focus')}
                  className={`cursor-pointer transition-colors hover:text-ink ${
                    active ? 'font-semibold text-accent underline underline-offset-2' : abnormal ? 'font-medium text-warning' : 'text-ink-2'
                  }`}
                  onClick={() => setHighlightState(active ? null : s)}
                >
                  {t(`state.${s}`)} <span className="font-mono text-ink tabular-nums">{n}</span>
                </button>
              </li>
            )
          })}
          <li className="border-l border-line pl-3 text-muted">
            {t('map.legend.human')} <span className="font-mono text-ink-2 tabular-nums">{counts.humans}</span>
          </li>
          <li className="text-muted">
            {t('map.legend.forklift')} <span className="font-mono text-ink-2 tabular-nums">{counts.forklifts}</span>
          </li>
        </ul>

        {!pick && orderFocus && route && layout && (
          <div role="status" className="flex shrink-0 items-center gap-1.5 border-l border-line pl-3 text-ink-2 whitespace-nowrap">
            <span className="font-mono font-medium text-accent">{orderFocus.order}</span>
            <span>
              {stationName(layout, route.source, lang)} <ArrowRight size={10} className="inline text-muted" />{' '}
              {stationName(layout, route.destination, lang)}
            </span>
            <button type="button" className="icon-btn size-4" title={t('map.order.clear')} aria-label={t('map.order.clear')} onClick={onClearOrder}>
              <X size={11} />
            </button>
          </div>
        )}

        <span ref={cursorRef} className="shrink-0 border-l border-line pl-3 font-mono text-[10px] text-ink-2 tabular-nums">
          –
        </span>
      </div>
    </section>
  )
}
