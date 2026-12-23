import { ChevronDown, ChevronUp, RefreshCw, WifiOff } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { FleetOverview } from './components/FleetOverview'
import { FleetTable } from './components/FleetTable'
import { Header } from './components/Header'
import { KpiBar } from './components/KpiBar'
import { EventLog, VdaLog } from './components/LogPanel'
import { OrdersPanel } from './components/OrdersPanel'
import { RobotPanel } from './components/RobotPanel'
import { Tabs, Toaster } from './components/ui'
import { load, save } from './lib/storage'
import { DEFAULT_LAYERS, type Layers } from './map/draw'
import { MapView } from './map/MapView'
import { usePrefs } from './prefs'
import { store } from './store'
import type { Layout, OrderStatus } from './types'
import { useDashboard } from './useStore'
import { connectSnapshots, defaultSocketUrl } from './ws'

const DOCK_TABS = ['fleet', 'orders', 'events', 'vda'] as const
type DockTab = (typeof DOCK_TABS)[number]

const OPEN = new Set<OrderStatus>(['pending', 'assigned', 'active'])

function useConnection() {
  const socket = useRef<ReturnType<typeof connectSnapshots> | null>(null)
  useEffect(() => {
    socket.current = connectSnapshots({
      url: defaultSocketUrl(),
      onSnapshot: (snapshot) => store.dispatch({ type: 'snapshot', snapshot }),
      onStatus: (status) => store.dispatch({ type: 'status', status }),
    })
    return () => socket.current?.close()
  }, [])
  return useCallback(() => socket.current?.reconnect(), [])
}

function useLayout() {
  const [layout, setLayout] = useState<Layout | null>(null)
  const online = useDashboard((s) => s.status === 'online')
  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout>
    const fetchLayout = () => {
      api.layout().then(
        (l) => !cancelled && setLayout(l),
        () => {
          if (!cancelled) timer = setTimeout(fetchLayout, 2000)
        },
      )
    }
    fetchLayout()
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [online])
  return layout
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

function ResizeHandle({
  axis,
  label,
  onStart,
  onResize,
  onReset,
  className,
}: {
  axis: 'x' | 'y'
  label: string
  onStart: () => void
  onResize: (delta: number) => void
  onReset: () => void
  className: string
}) {
  const origin = useRef<number | null>(null)
  return (
    <div
      role="separator"
      aria-orientation={axis === 'x' ? 'vertical' : 'horizontal'}
      aria-label={label}
      title={label}
      className={`absolute z-20 touch-none transition-colors hover:bg-accent/60 ${axis === 'x' ? 'cursor-col-resize' : 'cursor-row-resize'} ${className}`}
      onPointerDown={(e) => {
        if (e.button !== 0) return
        e.currentTarget.setPointerCapture(e.pointerId)
        origin.current = axis === 'x' ? e.clientX : e.clientY
        onStart()
      }}
      onPointerMove={(e) => {
        if (origin.current === null) return
        onResize((axis === 'x' ? e.clientX : e.clientY) - origin.current)
      }}
      onPointerUp={() => (origin.current = null)}
      onPointerCancel={() => (origin.current = null)}
      onDoubleClick={onReset}
    />
  )
}

const SIDE_WIDTH = { min: 320, max: 560 }
const DOCK_HEIGHT = { min: 160 }

export function App() {
  const { t } = usePrefs()
  const reconnect = useConnection()
  const layout = useLayout()
  const status = useDashboard((s) => s.status)
  const robotCount = useDashboard((s) => s.snapshot?.robots.length ?? 0)
  const openOrders = useDashboard((s) => s.snapshot?.orders.filter((o) => OPEN.has(o.status)).length ?? 0)
  const alerts = useDashboard((s) => s.events.filter((e) => e.level !== 'info').length)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [dockTab, setDockTab] = useState<DockTab>(() => {
    const saved = load<string>('dockTab', 'fleet')
    return DOCK_TABS.includes(saved as DockTab) ? (saved as DockTab) : 'fleet'
  })
  const [dockOpen, setDockOpen] = useState(() => load('dockOpen', true))
  const [layers, setLayers] = useState<Layers>(() => ({ ...DEFAULT_LAYERS, ...load('layers', {}) }))
  const [pick, setPick] = useState<{ robot: string; done: (station: string) => void } | null>(null)
  const [focusOrder, setFocusOrder] = useState<{ id: string; seq: number } | null>(null)
  const [dockHeight, setDockHeight] = useState<number | null>(() => load('dockHeight', null))
  const [sideWidth, setSideWidth] = useState<number | null>(() => load('sideWidth', null))
  const dockRef = useRef<HTMLDivElement>(null)
  const asideRef = useRef<HTMLElement>(null)
  const mainRef = useRef<HTMLDivElement>(null)
  const dragStart = useRef(0)

  useEffect(() => save('dockOpen', dockOpen), [dockOpen])
  useEffect(() => save('dockTab', dockTab), [dockTab])
  useEffect(() => save('layers', layers), [layers])
  useEffect(() => save('dockHeight', dockHeight), [dockHeight])
  useEffect(() => save('sideWidth', sideWidth), [sideWidth])

  const select = useCallback((id: string | null) => {
    setSelectedId(id)
    setPick(null)
    setFocusOrder(null)
  }, [])

  const toggleOrder = useCallback((id: string, robot: string | null) => {
    setSelectedId(robot)
    setPick(null)
    setFocusOrder((f) => (f?.id === id ? null : { id, seq: (f?.seq ?? 0) + 1 }))
  }, [])

  const openOrder = useCallback((id: string) => {
    setDockTab('orders')
    setDockOpen(true)
    setFocusOrder((f) => ({ id, seq: (f?.seq ?? 0) + 1 }))
  }, [])

  const pickStation = useCallback(
    (done: ((station: string) => void) | null) =>
      setPick(
        done && selectedId
          ? {
              robot: selectedId,
              done: (station) => {
                done(station)
                setPick(null)
              },
            }
          : null,
      ),
    [selectedId],
  )

  return (
    <div className="flex h-full min-h-[640px] flex-col bg-chrome">
      <Header />
      {status === 'offline' && (
        <div
          role="alert"
          className="flex h-8 items-center gap-3 border-b border-critical bg-alarm-bg px-3 text-[12px] font-medium text-critical"
        >
          <WifiOff size={14} />
          <span className="flex-1">{t('conn.banner')}</span>
          <button type="button" className="btn h-6 border-critical text-critical hover:bg-critical hover:text-white" onClick={reconnect}>
            <RefreshCw size={12} />
            {t('conn.retry')}
          </button>
        </div>
      )}
      <KpiBar
        actions={{
          meanLocalizationError: {
            hint: t(layers.ghost ? 'kpi.locError.hide' : 'kpi.locError.show'),
            run: () => setLayers((l) => ({ ...l, ghost: !l.ghost })),
            active: layers.ghost,
          },
        }}
      />
      <div ref={mainRef} className="flex min-h-0 flex-1 flex-col">
        <div className="flex min-h-0 flex-1">
          <div className="flex min-h-0 min-w-0 flex-1 overflow-hidden bg-workspace">
            <MapView
              layout={layout}
              selectedId={selectedId}
              onSelect={select}
              layers={layers}
              onLayersChange={setLayers}
              pick={pick}
              onCancelPick={() => setPick(null)}
              focusOrderId={focusOrder?.id ?? null}
              onClearOrder={() => setFocusOrder(null)}
            />
          </div>
          <aside
            ref={asideRef}
            className={`relative flex shrink-0 flex-col overflow-hidden border-l border-line bg-panel ${sideWidth === null ? 'w-[360px]' : ''}`}
            style={sideWidth === null ? undefined : { width: sideWidth }}
          >
            <ResizeHandle
              axis="x"
              label={t('side.resize')}
              className="inset-y-0 left-0 w-1"
              onStart={() => (dragStart.current = asideRef.current?.offsetWidth ?? 360)}
              onResize={(d) => setSideWidth(clamp(dragStart.current - d, SIDE_WIDTH.min, SIDE_WIDTH.max))}
              onReset={() => setSideWidth(null)}
            />
            {selectedId ? (
              <RobotPanel
                key={selectedId}
                robotId={selectedId}
                layout={layout}
                onSelect={select}
                picking={pick !== null}
                onPickStation={pickStation}
                onOpenOrder={openOrder}
                lidarOnMap={layers.lidar}
                onToggleLidarOnMap={() => setLayers((l) => ({ ...l, lidar: !l.lidar }))}
              />
            ) : (
              <>
                <div className="panel-head">
                  <span className="panel-title">{t('side.overview')}</span>
                </div>
                <div className="min-h-0 flex-1">
                  <FleetOverview layout={layout} onSelect={select} />
                </div>
              </>
            )}
          </aside>
        </div>

        {/* Full-width bottom dock (~240px default, min 160, max 40vh) so the plant stays the hero. */}
        <div
          ref={dockRef}
          className={`relative flex shrink-0 flex-col overflow-hidden border-t border-line bg-panel ${dockOpen && dockHeight === null ? 'h-[clamp(200px,26vh,248px)]' : ''}`}
          style={dockOpen && dockHeight !== null ? { height: dockHeight } : undefined}
        >
          {dockOpen && (
            <ResizeHandle
              axis="y"
              label={t('dock.resize')}
              className="inset-x-0 top-0 h-1"
              onStart={() => (dragStart.current = dockRef.current?.offsetHeight ?? 0)}
              onResize={(d) => {
                const max = Math.round((mainRef.current?.offsetHeight ?? 700) * 0.45)
                setDockHeight(clamp(dragStart.current - d, DOCK_HEIGHT.min, Math.max(DOCK_HEIGHT.min, max)))
              }}
              onReset={() => setDockHeight(null)}
            />
          )}
          <Tabs<DockTab>
            value={dockTab}
            onChange={(tab) => {
              setDockTab(tab)
              setDockOpen(true)
            }}
            tabs={[
              { id: 'fleet', label: t('dock.fleet'), badge: <span className="count">{robotCount}</span> },
              { id: 'orders', label: t('dock.orders'), badge: <span className="count">{openOrders}</span> },
              {
                id: 'events',
                label: t('dock.events'),
                badge:
                  alerts > 0 ? (
                    <span className="count !text-warning" title={t('dock.events.alerts')}>
                      {alerts}
                    </span>
                  ) : null,
              },
              { id: 'vda', label: t('dock.vda') },
            ]}
            end={
              <button
                type="button"
                className="icon-btn"
                aria-label={dockOpen ? t('dock.collapse') : t('dock.expand')}
                title={dockOpen ? t('dock.collapse') : t('dock.expand')}
                onClick={() => setDockOpen(!dockOpen)}
              >
                {dockOpen ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
              </button>
            }
          />
          {dockOpen && (
            <div className="min-h-0 flex-1" role="tabpanel">
              {dockTab === 'fleet' && <FleetTable selectedId={selectedId} onSelect={select} onOpenOrder={openOrder} />}
              {dockTab === 'orders' && <OrdersPanel layout={layout} onSelectRobot={select} focus={focusOrder} onToggleOrder={toggleOrder} />}
              {dockTab === 'events' && <EventLog onSelectRobot={select} />}
              {dockTab === 'vda' && <VdaLog />}
            </div>
          )}
        </div>
      </div>
      <Toaster />
    </div>
  )
}
