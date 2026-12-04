import { Bot, ChevronDown, ChevronUp, ClipboardList, LayoutDashboard, MessagesSquare, RefreshCw, ScrollText, WifiOff } from 'lucide-react'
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
          className="flex items-center justify-center gap-3 border-b px-4 py-2 text-xs font-medium"
          style={{ background: 'color-mix(in srgb, var(--critical) 16%, var(--panel))', borderColor: 'color-mix(in srgb, var(--critical) 45%, transparent)' }}
        >
          <WifiOff size={15} className="text-critical" />
          {t('conn.banner')}
          <button type="button" className="btn h-7" onClick={reconnect}>
            <RefreshCw size={13} />
            {t('conn.retry')}
          </button>
        </div>
      )}
      <KpiBar />
      <main className="flex min-h-0 flex-1 gap-2.5 p-3">
        <div className="flex min-w-0 flex-1 flex-col gap-2.5">
          <div className="panel flex min-h-0 flex-1 overflow-hidden">
            <MapView layout={layout} selectedId={selectedId} onSelect={select} />
          </div>
          <div className={`panel flex shrink-0 flex-col overflow-hidden ${dockOpen ? 'h-[clamp(200px,29vh,340px)]' : ''}`}>
            <Tabs<DockTab>
              value={dockTab}
              onChange={(tab) => {
                setDockTab(tab)
                setDockOpen(true)
              }}
              tabs={[
                { id: 'fleet', label: t('dock.fleet'), icon: <Bot size={14} />, badge: <span className="badge">{robotCount}</span> },
                { id: 'orders', label: t('dock.orders'), icon: <ClipboardList size={14} />, badge: <span className="badge">{openOrders}</span> },
                {
                  id: 'events',
                  label: t('dock.events'),
                  icon: <ScrollText size={14} />,
                  badge: alerts > 0 ? <span className="badge !bg-warning/20 !text-warning" title={t('dock.events.alerts')}>{alerts}</span> : null,
                },
                { id: 'vda', label: t('dock.vda'), icon: <MessagesSquare size={14} /> },
              ]}
              end={
                <button
                  type="button"
                  className="icon-btn size-7"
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
        <aside className="panel flex w-[360px] shrink-0 flex-col overflow-hidden 2xl:w-[410px]">
          {selectedId ? (
            <RobotPanel key={selectedId} robotId={selectedId} layout={layout} onSelect={select} />
          ) : (
            <>
              <div className="panel-head">
                <span className="panel-title">
                  <LayoutDashboard size={14} className="text-accent" />
                  {t('side.overview')}
                </span>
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
