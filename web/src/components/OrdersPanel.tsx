import { Plus, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { api } from '../api'
import { formatDuration, formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { Layout, Priority, TransportOrder } from '../types'
import { useDashboard } from '../useStore'
import { StationOptions } from './StationOptions'
import { FeedbackLine, OrderStatusChip, PriorityLabel, useAction } from './ui'

const OPEN = new Set(['pending', 'assigned', 'active'])
const PRIORITIES: Priority[] = ['normal', 'high', 'urgent']

/** Open orders first, then finished ones; newest first within each group. */
export function sortOrders(orders: TransportOrder[]): TransportOrder[] {
  return [...orders].sort(
    (a, b) => Number(OPEN.has(b.status)) - Number(OPEN.has(a.status)) || b.createdAt - a.createdAt,
  )
}

function NewOrderForm({ layout, run, busy }: { layout: Layout | null } & Pick<ReturnType<typeof useAction>, 'run' | 'busy'>) {
  const { t } = usePrefs()
  const online = useDashboard((s) => s.status === 'online')
  const [source, setSource] = useState('')
  const [destination, setDestination] = useState('')
  const [priority, setPriority] = useState<Priority>('normal')
  const same = source !== '' && source === destination

  const stationSelect = (label: string, value: string, onChange: (v: string) => void) => (
    <label className="flex flex-col gap-0.5 text-[11px] text-muted">
      {label}
      <select className="field" value={value} onChange={(e) => onChange(e.target.value)} required>
        <option value="">{t('orders.select')}</option>
        <StationOptions layout={layout} exclude={['charger', 'park']} />
      </select>
    </label>
  )

  return (
    <form
      className="flex w-52 shrink-0 flex-col gap-1.5 overflow-y-auto border-l border-line p-2"
      onSubmit={(e) => {
        e.preventDefault()
        void run(
          () => api.createOrder(source, destination, priority),
          (r) => t('orders.created.ok', { id: r.order?.id ?? '' }),
        )
      }}
    >
      <h3 className="section-title !mb-0">{t('orders.new')}</h3>
      {stationSelect(t('orders.source'), source, setSource)}
      {stationSelect(t('orders.destination'), destination, setDestination)}
      <label className="flex flex-col gap-0.5 text-[11px] text-muted">
        {t('orders.priority')}
        <select className="field" value={priority} onChange={(e) => setPriority(e.target.value as Priority)}>
          {PRIORITIES.map((p) => (
            <option key={p} value={p}>
              {t(`priority.${p}`)}
            </option>
          ))}
        </select>
      </label>
      {same && <p className="text-xs text-critical">{t('orders.sameStation')}</p>}
      <button type="submit" className="btn btn-primary" disabled={!online || busy || !source || !destination || same}>
        <Plus size={14} />
        {t('orders.create')}
      </button>
    </form>
  )
}

export function OrdersPanel({
  layout,
  onSelectRobot,
}: {
  layout: Layout | null
  onSelectRobot: (id: string) => void
}) {
  const { t, lang } = usePrefs()
  const orders = useDashboard((s) => s.snapshot?.orders)
  const now = useDashboard((s) => s.snapshot?.t ?? 0)
  const sorted = useMemo(() => sortOrders(orders ?? []), [orders])
  const { busy, feedback, run } = useAction()

  const station = (id: string) => {
    const s = layout?.stations[id]
    return s ? (lang === 'es' ? s.label_es : s.label_en) : id
  }

  return (
    <div className="flex h-full">
      <div className="min-w-0 flex-1 overflow-auto">
        <div className="px-2 empty:hidden">
          <FeedbackLine feedback={feedback} />
        </div>
        <table className="data-table">
          <thead>
            <tr>
              {(['id', 'route', 'priority', 'status', 'robot', 'origin', 'created', 'duration'] as const).map((c) => (
                <th key={c} scope="col">
                  {t(`orders.${c}`)}
                </th>
              ))}
              <th />
            </tr>
          </thead>
          <tbody>
            {sorted.map((o) => (
              <tr key={o.id} className="hover:bg-panel-2">
                <td className="font-semibold">{o.id}</td>
                <td>
                  {station(o.source)} → {station(o.destination)}
                </td>
                <td>
                  <PriorityLabel priority={o.priority} />
                </td>
                <td>
                  <OrderStatusChip status={o.status} />
                </td>
                <td>
                  {o.robot ? (
                    <button type="button" className="cursor-pointer text-accent hover:underline" onClick={() => onSelectRobot(o.robot!)}>
                      {o.robot}
                    </button>
                  ) : (
                    '–'
                  )}
                </td>
                <td>{t(`origin.${o.origin}`)}</td>
                <td>{formatSimTime(o.createdAt)}</td>
                <td>{formatDuration((o.finishedAt ?? now) - o.createdAt)}</td>
                <td>
                  {OPEN.has(o.status) && (
                    <button
                      type="button"
                      className="cursor-pointer text-muted hover:text-critical disabled:opacity-40"
                      disabled={busy}
                      title={t('orders.cancel', { id: o.id })}
                      aria-label={t('orders.cancel', { id: o.id })}
                      onClick={() => void run(() => api.cancelOrder(o.id), () => t('orders.cancelled.ok', { id: o.id }))}
                    >
                      <X size={14} />
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {sorted.length === 0 && <p className="p-3 text-xs text-muted">{t('orders.empty')}</p>}
      </div>
      <NewOrderForm layout={layout} run={run} busy={busy} />
    </div>
  )
}
