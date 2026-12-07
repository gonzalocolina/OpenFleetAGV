import { Bot, Forklift, Layers as LayersIcon, LoaderCircle, Map as MapIcon, Maximize2, Minus, PersonStanding, Plus } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { usePrefs } from '../prefs'
import { load, save } from '../lib/storage'
import { store } from '../store'
import { useDashboard } from '../useStore'
import type { Layout, RobotState, Snapshot } from '../types'
import { DEFAULT_LAYERS, drawMap, LAYER_KEYS, type Layers, type Scene } from './draw'
import { MAP_PALETTES, STATE_COLORS } from './palette'
import {
  fitView,
  lerpPose,
  pan,
  pointInFootprint,
  screenToWorld,
  zoomAt,
  type Size,
  type View,
} from './transform'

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

interface Props {
  layout: Layout | null
  selectedId: string | null
  onSelect: (id: string | null) => void
}

export function MapView({ layout, selectedId, onSelect }: Props) {
  const { t, tv, lang, theme } = usePrefs()
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const cursorRef = useRef<HTMLSpanElement>(null)
  const viewRef = useRef<View | null>(null) // null = keep fitting to the container
  const sizeRef = useRef<Size>({ width: 0, height: 0 })
  const dirtyRef = useRef(true)
  const animRef = useRef({ from: EMPTY_SCENE, to: EMPTY_SCENE, shown: EMPTY_SCENE, start: 0, duration: 200 })
  const snapshotRef = useRef<Snapshot | null>(null)
  const [layers, setLayers] = useState<Layers>(() => ({ ...DEFAULT_LAYERS, ...load('layers', {}) }))
  const [panel, setPanel] = useState<'layers' | null>(null)
  const countsKey = useDashboard((s) => {
    const snap = s.snapshot
    if (!snap) return ''
    return [snap.humans.length, snap.forklifts.length, ...snap.robots.map((r) => r.state)].join('|')
  })
  const counts = useMemo(() => {
    const [humans = '0', forklifts = '0', ...states] = countsKey ? countsKey.split('|') : []
    const byState: Partial<Record<RobotState, number>> = {}
    for (const st of states as RobotState[]) byState[st] = (byState[st] ?? 0) + 1
    return { humans: Number(humans), forklifts: Number(forklifts), robots: states.length, states: byState }
  }, [countsKey])

  const propsRef = useRef({ layout, selectedId, layers, theme, lang, tv })
  useEffect(() => {
    propsRef.current = { layout, selectedId, layers, theme, lang, tv }
    dirtyRef.current = true
  }, [layout, selectedId, layers, theme, lang, tv])

  useEffect(() => save('layers', layers), [layers])

  const currentView = useCallback((): View | null => {
    const { layout: l } = propsRef.current
    if (!l) return null
    return viewRef.current ?? fitView(l, sizeRef.current, 30)
  }, [])

  const zoom = useCallback(
    (factor: number, sx?: number, sy?: number) => {
      const view = currentView()
      if (!view) return
      const { width, height } = sizeRef.current
      viewRef.current = zoomAt(view, sx ?? width / 2, sy ?? height / 2, factor)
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
      const { layout: l, selectedId: sel, layers: ls, theme: th, lang: lg, tv: label } = propsRef.current
      const view = currentView()
      if (!l || !view) return
      drawMap(ctx, {
        layout: l,
        scene: anim.shown,
        view,
        size: sizeRef.current,
        dpr: window.devicePixelRatio || 1,
        palette: MAP_PALETTES[th],
        layers: ls,
        selectedId: sel,
        lang: lg,
        classLabel: (cls) => label('cls', cls),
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
    if (cursorRef.current) cursorRef.current.textContent = `x ${wx.toFixed(1)} · y ${wy.toFixed(1)} m`
    const d = drag.current
    if (!d) {
      e.currentTarget.style.cursor = robotAt(sx, sy) ? 'pointer' : 'grab'
      return
    }
    const dx = e.clientX - d.x
    const dy = e.clientY - d.y
    if (!d.moved && Math.hypot(dx, dy) < 4) return
    viewRef.current = pan(view, dx, dy)
    drag.current = { x: e.clientX, y: e.clientY, moved: true }
    e.currentTarget.style.cursor = 'grabbing'
    dirtyRef.current = true
  }

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current
    drag.current = null
    if (d && !d.moved) onSelect(robotAt(...local(e)))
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
    else if (e.key === 'Escape') onSelect(null)
    else return
    e.preventDefault()
  }

  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col" aria-label={t('map.title')}>
      <div className="panel-head">
        <span className="panel-title">
          <MapIcon size={14} className="text-accent" />
          {t('map.title')}
        </span>
        <span className="text-[11px] text-muted">{layout?.mapId ?? ''}</span>
        <span className="flex-1" />
        <ul className="flex items-center gap-3 text-[11px] text-ink-2" aria-label={t('map.counts')}>
          <li className="flex items-center gap-1.5" title={t('map.legend.robots')}>
            <Bot size={13} className="text-muted" />
            <span className="font-semibold text-ink tabular-nums">{counts.robots}</span>
            {t('map.legend.robots')}
          </li>
          <li className="flex items-center gap-1.5">
            <PersonStanding size={13} className="text-muted" />
            <span className="font-semibold text-ink tabular-nums">{counts.humans}</span>
            {t('map.legend.humans')}
          </li>
          <li className="flex items-center gap-1.5">
            <Forklift size={13} className="text-muted" />
            <span className="font-semibold text-ink tabular-nums">{counts.forklifts}</span>
            {t('map.legend.forklifts')}
          </li>
        </ul>
      </div>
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
          onPointerLeave={() => cursorRef.current && (cursorRef.current.textContent = '')}
          onKeyDown={onKeyDown}
        />
        {!layout && (
          <div className="absolute inset-0 grid place-items-center text-sm text-muted">
            <span className="flex items-center gap-2">
              <LoaderCircle size={16} className="animate-spin" />
              {t('map.loading')}
            </span>
          </div>
        )}

        <div className="absolute top-3 right-3 flex flex-col items-end gap-1.5">
          <div className="flex flex-col overflow-hidden rounded-lg border border-line bg-panel/85 shadow-lg backdrop-blur">
            <button type="button" className="grid size-8 cursor-pointer place-items-center text-ink-2 hover:bg-panel-3 hover:text-ink" title={t('map.zoomIn')} aria-label={t('map.zoomIn')} onClick={() => zoom(1.3)}>
              <Plus size={15} />
            </button>
            <button type="button" className="grid size-8 cursor-pointer place-items-center border-y border-line text-ink-2 hover:bg-panel-3 hover:text-ink" title={t('map.zoomOut')} aria-label={t('map.zoomOut')} onClick={() => zoom(1 / 1.3)}>
              <Minus size={15} />
            </button>
            <button type="button" className="grid size-8 cursor-pointer place-items-center text-ink-2 hover:bg-panel-3 hover:text-ink" title={t('map.fit')} aria-label={t('map.fit')} onClick={fit}>
              <Maximize2 size={14} />
            </button>
          </div>
          <button
            type="button"
            className={`map-btn ${panel === 'layers' ? '!border-accent !text-accent' : ''}`}
            title={t('map.layers')}
            aria-label={t('map.layers')}
            aria-expanded={panel === 'layers'}
            onClick={() => setPanel(panel === 'layers' ? null : 'layers')}
          >
            <LayersIcon size={15} />
          </button>
        </div>
        {panel === 'layers' && (
          <fieldset className="panel absolute top-3 right-14 max-h-[calc(100%-24px)] w-60 overflow-auto p-2 text-xs shadow-2xl">
            <legend className="sr-only">{t('map.layers')}</legend>
            <div className="label px-1.5 pt-0.5 pb-1.5">{t('map.layers')}</div>
            {LAYER_KEYS.map((key) => (
              <label key={key} className="flex cursor-pointer items-center justify-between gap-2 rounded-md px-1.5 py-1.5 hover:bg-panel-2">
                {t(`map.layer.${key}`)}
                <input
                  type="checkbox"
                  role="switch"
                  className="peer sr-only"
                  checked={layers[key]}
                  onChange={(e) => setLayers((l) => ({ ...l, [key]: e.target.checked }))}
                />
                <span className="relative h-4 w-7 shrink-0 rounded-full bg-panel-3 transition-colors peer-checked:bg-accent peer-focus-visible:outline-2 peer-focus-visible:outline-accent after:absolute after:top-0.5 after:left-0.5 after:size-3 after:rounded-full after:bg-white after:shadow after:transition-transform peer-checked:after:translate-x-3" />
              </label>
            ))}
          </fieldset>
        )}

        <span
          ref={cursorRef}
          className="pointer-events-none absolute right-3 bottom-3 rounded-md bg-panel/85 px-2 py-0.5 font-mono text-[10.5px] text-muted tabular-nums shadow backdrop-blur empty:hidden"
        />
      </div>

      <div className="flex shrink-0 items-center justify-between gap-3 border-t border-line px-3 py-1.5 text-[11px] text-ink-2">
        <ul className="flex flex-wrap gap-x-3 gap-y-0.5" aria-label={t('map.legend')}>
          {(Object.keys(STATE_COLORS) as RobotState[]).map((s) => (
            <li key={s} className={`flex items-center gap-1.5 ${counts.states[s] ? '' : 'opacity-50'}`}>
              <span className="size-2.5 rounded-[3px]" style={{ background: STATE_COLORS[s] }} />
              {t(`state.${s}`)}
              {counts.states[s] ? <span className="font-semibold text-ink tabular-nums">{counts.states[s]}</span> : null}
            </li>
          ))}
          <li className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-full" style={{ background: MAP_PALETTES[theme].human }} />
            {t('map.legend.human')}
          </li>
          <li className="flex items-center gap-1.5">
            <span className="h-2 w-3.5 rounded-[2px]" style={{ background: MAP_PALETTES[theme].forklift }} />
            {t('map.legend.forklift')}
          </li>
        </ul>
      </div>
    </section>
  )
}
