import { ChevronDown, ChevronUp, WifiOff } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { FleetTable } from './components/FleetTable'
import { Header } from './components/Header'
import { KpiBar } from './components/KpiBar'
import { EventLog, VdaLog } from './components/LogPanel'
import { OrdersPanel } from './components/OrdersPanel'
import { RobotPanel } from './components/RobotPanel'
import { Tabs } from './components/ui'
import { load, save } from './lib/storage'
import { MapView } from './map/MapView'
import { usePrefs } from './prefs'
import { store } from './store'
import type { Layout } from './types'
import { useDashboard } from './useStore'
import { connectSnapshots, defaultSocketUrl } from './ws'

type DockTab = 'fleet' | 'orders' | 'events' | 'vda'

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
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [dockTab, setDockTab] = useState<DockTab>('fleet')
  const [dockOpen, setDockOpen] = useState(() => load('dockOpen', true))

  useEffect(() => save('dockOpen', dockOpen), [dockOpen])

  const select = useCallback((id: string | null) => {
    setSelectedId(id)
  }, [])

  return (
    <div className="flex h-full min-h-[600px] flex-col">
      <Header />
      {status === 'offline' && (
        <div role="alert" className="flex items-center justify-center gap-3 bg-critical px-4 py-1.5 font-medium text-white">
          <WifiOff size={16} />
          {t('conn.banner')}
          <button type="button" className="cursor-pointer rounded border border-white/70 px-2 text-xs" onClick={reconnect}>
            {t('conn.retry')}
          </button>
        </div>
      )}
      <KpiBar />
      <main className="flex min-h-0 flex-1 gap-2 px-2 pb-2">
        <div className="flex min-w-0 flex-1 flex-col gap-2">
          <div className="panel flex min-h-0 flex-1 overflow-hidden">
            <MapView layout={layout} selectedId={selectedId} onSelect={select} />
          </div>
          <div className={`panel flex shrink-0 flex-col ${dockOpen ? 'h-[clamp(200px,30vh,340px)]' : ''}`}>
            <Tabs<DockTab>
              value={dockTab}
              onChange={(tab) => {
                setDockTab(tab)
                setDockOpen(true)
              }}
              tabs={[
                { id: 'fleet', label: t('dock.fleet') },
                { id: 'orders', label: t('dock.orders') },
                { id: 'events', label: t('dock.events') },
                { id: 'vda', label: t('dock.vda') },
              ]}
              end={
                <button
                  type="button"
                  className="mr-2 cursor-pointer text-muted hover:text-ink"
                  aria-label={dockOpen ? t('dock.collapse') : t('dock.expand')}
                  title={dockOpen ? t('dock.collapse') : t('dock.expand')}
                  onClick={() => setDockOpen(!dockOpen)}
                >
                  {dockOpen ? <ChevronDown size={16} /> : <ChevronUp size={16} />}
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
        <aside className="panel flex w-[340px] shrink-0 flex-col 2xl:w-[400px]">
          <div className="border-b border-line px-3 py-2 text-xs font-semibold uppercase tracking-wide text-muted">
            {selectedId ? `${t('side.robot')} · ${selectedId}` : t('side.robot')}
          </div>
          <div className="min-h-0 flex-1">
            <RobotPanel key={selectedId} robotId={selectedId} layout={layout} />
          </div>
        </aside>
      </main>
    </div>
  )
}
