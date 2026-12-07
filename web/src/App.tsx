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

/** Fetch the layout, retrying until it works; refetch after every reconnection. */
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

  useEffect(() => save('dockOpen', dockOpen), [dockOpen])
  useEffect(() => save('dockTab', dockTab), [dockTab])

  const select = useCallback((id: string | null) => {
    setSelectedId(id)
  }, [])

  return (
    <div className="flex h-full min-h-[640px] flex-col">
      <Header />
      {status === 'offline' && (
        <div
          role="alert"
          className="flex h-9 items-center gap-3 border-b border-critical bg-critical px-4 text-xs font-medium text-white"
        >
          <WifiOff size={15} />
          <span className="flex-1">{t('conn.banner')}</span>
          <button type="button" className="btn h-6 border-white/60 bg-transparent text-white hover:bg-white/15" onClick={reconnect}>
            <RefreshCw size={13} />
            {t('conn.retry')}
          </button>
        </div>
      )}
      <KpiBar />
      <main className="flex min-h-0 flex-1 gap-px bg-line">
        <div className="flex min-w-0 flex-1 flex-col gap-px">
          <div className="panel flex min-h-0 flex-1 overflow-hidden">
            <MapView layout={layout} selectedId={selectedId} onSelect={select} />
          </div>
          <div className={`panel flex shrink-0 flex-col overflow-hidden ${dockOpen ? 'h-[clamp(210px,30vh,360px)]' : ''}`}>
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
                  {dockOpen ? <ChevronDown size={15} /> : <ChevronUp size={15} />}
                </button>
              }
            />
            {dockOpen && (
              <div className="min-h-0 flex-1" role="tabpanel">
                {dockTab === 'fleet' && <FleetTable selectedId={selectedId} onSelect={select} />}
                {dockTab === 'orders' && <OrdersPanel layout={layout} onSelectRobot={select} />}
                {dockTab === 'events' && <EventLog onSelectRobot={select} />}
                {dockTab === 'vda' && <VdaLog />}
              </div>
            )}
          </div>
        </div>
        <aside className="panel flex w-[360px] shrink-0 flex-col overflow-hidden 2xl:w-[400px]">
          {selectedId ? (
            <RobotPanel key={selectedId} robotId={selectedId} layout={layout} onSelect={select} />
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
      </main>
      <Toaster />
    </div>
  )
}
