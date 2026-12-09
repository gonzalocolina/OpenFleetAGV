import { ArrowRight, ClipboardList, Crosshair, Layers as LayersIcon, LoaderCircle, LocateFixed, Maximize2, Minus, Plus, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { FieldChip, StateChip } from '../components/ui'
import { formatPercent } from '../lib/format'
import type { MessageKey } from '../i18n'
import { usePrefs } from '../prefs'
import { store } from '../store'
import { useDashboard } from '../useStore'
import type { Layout, RobotState, Snapshot } from '../types'
import { drawMap, LAYER_KEYS, minimapBox, stationAnchor, type LayerKey, type Layers, type Scene } from './draw'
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

/** Margin around the hall when fitted; robot labels prefer to stay inside the hall. */
const FIT_PADDING = 14

const EMPTY_SCENE: Scene = { robots: [], humans: [], forklifts: [], loads: [] }

/** Blend entity poses between two snapshots so motion stays smooth at 5 Hz. */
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

/** One-key layer toggles (also listed in the layers menu). */
export const LAYER_SHORTCUTS: Partial<Record<LayerKey, string>> = { lidar: 'l', detections: 'd', ghost: 'g' }

/** Keys typed into a form field are not shortcuts. */
function typing(target: EventTarget | null) {
  const el = target as HTMLElement | null
  return Boolean(el && (el.isContentEditable || ['INPUT', 'SELECT', 'TEXTAREA'].includes(el.tagName)))
}

type HoverTarget = { kind: 'robot' | 'station'; id: string }

const stationName = (layout: Layout, id: string, lang: 'es' | 'en') => {
  const st = layout.stations[id]
  return st ? (lang === 'es' ? st.label_es : st.label_en) : id
}

/** What the pointer is over: a robot (state, battery, order) or a station (full name, loads). */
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
        <div className="font-semibold">{name(st.id)}</div>
        {st.load_kind !== 'none' && (
          <div className="mt-1 flex gap-2">
            <span className="text-muted">{t('robot.load')}</span>
            <span className="font-mono">{loadsKey || '–'}</span>
          </div>
        )}
      </>
    )
  }
  if (!robot) return null
  return (
    <>
      <div className="flex items-center gap-3">
        <span className="font-mono font-semibold">{robot.id}</span>
        <span className="flex-1" />
        <StateChip state={robot.state} />
      </div>
      <div className="mt-1 flex gap-2">
        <span className="text-muted">{t('fleet.battery')}</span>
        <span className="font-mono">{formatPercent(robot.battery.soc)}</span>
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
            <span className="font-mono">{robot.orderId}</span>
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
  /** Set while the operator picks a destination station on the map. */
  pick: { robot: string; done: (station: string) => void } | null
  onCancelPick: () => void
  /** Order picked in the orders list: its route and robot are all the map shows in full. */
  focusOrderId: string | null
  onClearOrder: () => void
}

export function MapView({ layout, selectedId, onSelect, layers, onLayersChange, pick, onCancelPick, focusOrderId, onClearOrder }: Props) {
  const { t, tv, lang, theme } = usePrefs()
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const cursorRef = useRef<HTMLSpanElement>(null)
  const viewRef = useRef<View | null>(null) // null = keep fitting to the container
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
  // The route on the map: the focused order's, else the selected robot's.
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

  // A highlighted state that no robot is in any more stops filtering.
  const shownHighlight = highlightState && counts.states[highlightState] ? highlightState : null

  const propsRef = useRef({ layout, selectedId, layers, theme, lang, t, tv, highlightState: shownHighlight, route, orderFocus, picking, following })
  useEffect(() => {
    propsRef.current = { layout, selectedId, layers, theme, lang, t, tv, highlightState: shownHighlight, route, orderFocus, picking, following }
    dirtyRef.current = true
  }, [layout, selectedId, layers, theme, lang, t, tv, shownHighlight, route, orderFocus, picking, following])

  // Following stops with the selection.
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

  // Feed the animation from the store without re-rendering React.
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

  // Canvas sizing (high-DPI aware) and render loop.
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
        // Keep the selected robot centred; zooming still works, panning turns following off.
        const robot = anim.shown.robots.find((r) => r.id === p.selectedId)
        if (robot) {
          const scale = viewRef.current?.scale ?? fitView(p.layout, sizeRef.current, FIT_PADDING).scale * 2
          viewRef.current = centerOn(scale, sizeRef.current, robot.pose.x, robot.pose.y)
        }
      }
      const view = currentView()
      if (!p.layout || !view) return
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
        highlightState: p.highlightState,
        route: p.route,
        orderFocus: p.orderFocus,
        picking: p.picking,
        kindLabel: (kind) => p.t(`stationKind.${kind}` as MessageKey),
      })
    }
    frame = requestAnimationFrame(render)

    // React registers wheel listeners as passive; we need preventDefault.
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

  /** Station whose label is closest to the pointer, within a forgiving radius. */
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

  /** Show the tooltip next to the pointer, flipped to stay inside the map. */
  const showTooltip = (target: HoverTarget | null, sx: number, sy: number) => {
    setHover((h) => (h?.kind === target?.kind && h?.id === target?.id ? h : target))
    const el = tooltipRef.current
    if (!el || !target) return
    const { width, height } = sizeRef.current
    const left = sx + 16 + 260 > width ? sx - 16 - el.offsetWidth : sx + 16
    const top = Math.min(sy + 16, height - el.offsetHeight - 8)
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
    // Coordinates only make sense on the floor plan, not in the margin around the hall.
    const l = propsRef.current.layout
    const onFloor = l !== null && wx >= 0 && wy >= 0 && wx <= l.width && wy <= l.height
    if (cursorRef.current) cursorRef.current.textContent = onFloor ? `x ${wx.toFixed(1)} · y ${wy.toFixed(1)} m` : ''
    const d = drag.current
    if (!d) {
      const robot = robotAt(sx, sy)
      const station = robot ? null : stationAt(sx, sy)
      e.currentTarget.style.cursor = pick ? (station ? 'pointer' : 'crosshair') : robot ? 'pointer' : 'grab'
      const target: HoverTarget | null = robot ? { kind: 'robot', id: robot } : station ? { kind: 'station', id: station } : null
      showTooltip(target, sx, sy)
      // The native hint would cover the tooltip.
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
    // A click on the overview inset brings that part of the hall into view.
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

  // Window-wide shortcuts: Esc steps back (pick mode, legend highlight, selection), 1–9 select a
  // robot, and a few diagnostic layers toggle with one key.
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
    <section className="flex min-h-0 min-w-0 flex-1 flex-col" aria-label={t('map.title')}>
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
            if (cursorRef.current) cursorRef.current.textContent = ''
            showTooltip(null, 0, 0)
          }}
          onKeyDown={onKeyDown}
        />
        {/* The title floats over the canvas so the floor plan gets the full height. */}
        <h2 className="pointer-events-none absolute top-2.5 left-3 flex items-center gap-2.5">
          <span className="panel-title">{t('map.title')}</span>
          <span className="font-mono text-[11px] text-muted">{layout?.mapId ?? ''}</span>
        </h2>
        {!layout && (
          <div className="absolute inset-0 grid place-items-center text-sm text-muted">
            <span className="flex items-center gap-2">
              <LoaderCircle size={16} className="animate-spin" />
              {t('map.loading')}
            </span>
          </div>
        )}

        {pick && (
          <div
            role="status"
            className="absolute top-3 left-1/2 flex -translate-x-1/2 items-center gap-2 border border-accent bg-panel py-1 pr-1 pl-2.5 text-xs shadow-[0_6px_20px_rgba(0,0,0,0.35)]"
          >
            <Crosshair size={13} className="text-accent" />
            {t('map.pick', { id: pick.robot })}
            <button type="button" className="icon-btn size-6" title={t('map.pick.cancel')} aria-label={t('map.pick.cancel')} onClick={onCancelPick}>
              <X size={13} />
            </button>
          </div>
        )}

        <div className="absolute top-3 right-3 flex flex-col items-end gap-1.5">
          <div className="flex flex-col divide-y divide-line-strong border border-line-strong bg-panel">
            <button type="button" className="map-btn" title={t('map.zoomIn')} aria-label={t('map.zoomIn')} onClick={() => zoom(1.3)}>
              <Plus size={14} />
            </button>
            <button type="button" className="map-btn" title={t('map.zoomOut')} aria-label={t('map.zoomOut')} onClick={() => zoom(1 / 1.3)}>
              <Minus size={14} />
            </button>
            <button
              type="button"
              className="map-btn"
              title={t('map.fit')}
              aria-label={t('map.fit')}
              onClick={() => {
                setFollow(false)
                fit()
              }}
            >
              <Maximize2 size={13} />
            </button>
            <button
              type="button"
              className={`map-btn disabled:cursor-not-allowed disabled:opacity-35 ${following ? '!bg-accent !text-white' : ''}`}
              title={`${t('map.follow')} (F)`}
              aria-label={t('map.follow')}
              aria-pressed={following}
              disabled={!selectedId}
              onClick={() => setFollow(!following)}
            >
              <LocateFixed size={14} />
            </button>
          </div>
          <button
            type="button"
            className={`map-btn border border-line-strong bg-panel ${panel === 'layers' ? '!bg-panel-3 !text-ink' : ''}`}
            title={t('map.layers')}
            aria-label={t('map.layers')}
            aria-expanded={panel === 'layers'}
            onClick={() => setPanel(panel === 'layers' ? null : 'layers')}
          >
            <LayersIcon size={14} />
          </button>
        </div>
        {panel === 'layers' && (
          <fieldset className="absolute top-3 right-[52px] max-h-[calc(100%-24px)] w-56 overflow-auto border border-line-strong bg-panel py-1 text-xs shadow-[0_6px_20px_rgba(0,0,0,0.35)]">
            <legend className="sr-only">{t('map.layers')}</legend>
            <div className="label border-b border-line px-3 pt-1 pb-1.5">{t('map.layers')}</div>
            {LAYER_KEYS.map((key) => (
              <label key={key} className="flex cursor-pointer items-center gap-2.5 px-3 py-1.5 hover:bg-panel-2">
                <input
                  type="checkbox"
                  className="size-3.5 cursor-pointer accent-[var(--accent)]"
                  checked={layers[key]}
                  onChange={(e) => onLayersChange((l) => ({ ...l, [key]: e.target.checked }))}
                />
                <span className="flex-1">{t(`map.layer.${key}`)}</span>
                {LAYER_SHORTCUTS[key] && (
                  <kbd className="border border-line-strong px-1 font-mono text-[10px] text-muted uppercase" title={t('map.shortcut')}>
                    {LAYER_SHORTCUTS[key]}
                  </kbd>
                )}
              </label>
            ))}
          </fieldset>
        )}

        <div
          ref={tooltipRef}
          role="tooltip"
          className={`pointer-events-none absolute top-0 left-0 z-10 max-w-[260px] border border-line-strong bg-panel px-2.5 py-1.5 text-[11.5px] shadow-[0_6px_20px_rgba(0,0,0,0.35)] ${
            hover && layout ? '' : 'hidden'
          }`}
        >
          {hover && layout && <MapTooltip target={hover} layout={layout} />}
        </div>
        <span
          ref={cursorRef}
          className="pointer-events-none absolute right-3 bottom-3 border border-line bg-panel px-2 py-0.5 font-mono text-[10.5px] text-ink-2 tabular-nums empty:hidden"
        />
      </div>

      <div className="flex min-h-7 shrink-0 items-center gap-3 border-t border-line px-3 py-1 text-[11px] text-ink-2">
        <ul className="flex flex-wrap items-center gap-x-1.5 gap-y-1" aria-label={t('map.legend')}>
          {/* A filter, not a caption: only states some robot is in, each a toggle. */}
          {(Object.keys(STATE_COLORS) as RobotState[]).map((s) => {
            const n = counts.states[s] ?? 0
            const active = shownHighlight === s
            if (!n) return null
            return (
              <li key={s}>
                <button
                  type="button"
                  aria-pressed={active}
                  title={t('map.legend.focus')}
                  className={`flex h-5 cursor-pointer items-center gap-1.5 border px-1.5 transition-colors hover:text-ink ${
                    active ? 'border-accent bg-accent-soft text-ink' : 'border-line hover:border-line-strong'
                  }`}
                  onClick={() => setHighlightState(active ? null : s)}
                >
                  <span className="size-2" style={{ background: STATE_COLORS[s] }} />
                  {t(`state.${s}`)}
                  {n ? <span className="font-mono text-ink tabular-nums">{n}</span> : null}
                </button>
              </li>
            )
          })}
          <li className="ml-2.5 flex items-center gap-1.5 border-l border-line pl-4">
            <span className="size-2 rounded-full" style={{ background: MAP_PALETTES[theme].human }} />
            {t('map.legend.human')}
            <span className="font-mono text-ink tabular-nums">{counts.humans}</span>
          </li>
          <li className="ml-2.5 flex items-center gap-1.5">
            <span className="h-2 w-3" style={{ background: MAP_PALETTES[theme].forklift }} />
            {t('map.legend.forklift')}
            <span className="font-mono text-ink tabular-nums">{counts.forklifts}</span>
          </li>
        </ul>
        {/* Shown in the legend strip, not over the plan, so it never hides a station. */}
        {!pick && orderFocus && route && layout && (
          <div role="status" className="ml-auto flex h-5 shrink-0 items-center gap-2 border border-accent bg-accent-soft pr-0.5 pl-2 whitespace-nowrap">
            <ClipboardList size={12} className="text-accent" />
            <span className="font-mono font-semibold">{orderFocus.order}</span>
            <span className="flex items-center gap-1.5 text-ink-2">
              {stationName(layout, route.source, lang)}
              <ArrowRight size={12} className="text-muted" />
              <span className="text-ink">{stationName(layout, route.destination, lang)}</span>
            </span>
            <span className="font-mono text-muted">{orderFocus.robot ?? t('map.order.unassigned')}</span>
            <button type="button" className="icon-btn size-4" title={t('map.order.clear')} aria-label={t('map.order.clear')} onClick={onClearOrder}>
              <X size={12} />
            </button>
          </div>
        )}
      </div>
    </section>
  )
}
