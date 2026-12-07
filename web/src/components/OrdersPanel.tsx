import { ArrowDownUp, ArrowRight, ClipboardList, Plus, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { api } from '../api'
import { formatDuration, formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { Layout, OrderStatus, Priority, TransportOrder } from '../types'
import { useDashboard } from '../useStore'
import { StationOptions } from './StationOptions'
import { EmptyState, ORDER_COLORS, OrderStatusChip, PriorityLabel, Segmented, useAction } from './ui'

const OPEN = new Set<OrderStatus>(['pending', 'assigned', 'active'])
const PRIORITIES: Priority[] = ['normal', 'high', 'urgent']
type Filter = 'all' | 'open' | 'done' | 'failed'

const matches = (o: TransportOrder, f: Filter) =>
  f === 'all' || (f === 'open' ? OPEN.has(o.status) : f === 'done' ? o.status === 'done' : o.status === 'failed' || o.status === 'cancelled')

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
  const srcKind = source ? layout?.stations[source]?.load_kind : undefined
  const dstKind = destination ? layout?.stations[destination]?.load_kind : undefined
  const incompatible = Boolean(srcKind && dstKind && srcKind !== dstKind)

  const stationSelect = (label: string, value: string, onChange: (v: string) => void) => (
    <label className="flex flex-col gap-1 text-[11px] font-medium text-muted">
      {label}
      <select className="field" value={value} onChange={(e) => onChange(e.target.value)} required>
        <option value="">{t('orders.select')}</option>
        <StationOptions layout={layout} exclude={['charger', 'park']} />
      </select>
    </label>
  )

  return (
    <form
      className="flex w-64 shrink-0 flex-col gap-2 overflow-y-auto border-l border-line bg-panel-2/40 p-3"
      onSubmit={(e) => {
        e.preventDefault()
        void run(
          () => api.createOrder(source, destination, priority),
          (r) => t('orders.created.ok', { id: r.order?.id ?? '' }),
        )
      }}
    >
      <h3 className="label flex items-center gap-1.5">
        <Plus size={12} />
        {t('orders.new')}
      </h3>
      {stationSelect(t('orders.source'), source, setSource)}
      <button
        type="button"
        className="mx-auto -my-1 cursor-pointer rounded-full border border-line bg-panel p-1 text-muted hover:text-ink"
        title={t('orders.swap')}
        aria-label={t('orders.swap')}
        onClick={() => {
          setSource(destination)
          setDestination(source)
        }}
      >
        <ArrowDownUp size={12} />
      </button>
      {stationSelect(t('orders.destination'), destination, setDestination)}
      <div className="flex flex-col gap-1 text-[11px] font-medium text-muted">
        {t('orders.priority')}
        <Segmented<Priority>
          label={t('orders.priority')}
          value={priority}
          options={PRIORITIES.map((p) => ({ value: p, label: t(`priority.${p}`) }))}
          onChange={setPriority}
        />
      </div>
      {same && <p className="text-xs text-critical">{t('orders.sameStation')}</p>}
      {!same && incompatible && <p className="text-xs text-critical">{t('orders.incompatible')}</p>}
      <button type="submit" className="btn btn-primary mt-auto" disabled={!online || busy || !source || !destination || same || incompatible}>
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
  const [filter, setFilter] = useState<Filter>('all')
  const sorted = useMemo(() => sortOrders(orders ?? []), [orders])
  const shown = sorted.filter((o) => matches(o, filter))
  const { busy, run } = useAction()

  const station = (id: string) => {
    const s = layout?.stations[id]
    return s ? (lang === 'es' ? s.label_es : s.label_en) : id
  }
  const count = (f: Filter) => sorted.filter((o) => matches(o, f)).length

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex shrink-0 items-center gap-1.5 px-3 py-2">
          {(['all', 'open', 'done', 'failed'] as const).map((f) => (
            <button
              key={f}
              type="button"
              aria-pressed={filter === f}
              className={`flex h-7 cursor-pointer items-center gap-1.5 rounded-full border px-3 text-[11px] font-semibold transition-colors ${
                filter === f ? 'border-accent bg-accent-soft text-ink' : 'border-line text-muted hover:text-ink'
              }`}
              onClick={() => setFilter(f)}
            >
              {t(`orders.filter.${f}`)}
              <span className="badge">{count(f)}</span>
            </button>
          ))}
        </div>
        <div className="min-h-0 flex-1 overflow-auto">
          {shown.length === 0 ? (
            <EmptyState icon={<ClipboardList size={18} />}>{t('orders.empty')}</EmptyState>
          ) : (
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
                {shown.map((o) => (
                  <tr key={o.id} className={`hover:bg-panel-2 ${OPEN.has(o.status) ? '' : 'text-ink-2'}`}>
                    <td className="font-mono text-[11.5px] font-semibold" style={{ boxShadow: `inset 3px 0 0 ${ORDER_COLORS[o.status]}` }}>
                      {o.id}
                    </td>
                    <td>
                      <span className="inline-flex items-center gap-1.5">
                        {station(o.source)}
                        <ArrowRight size={12} className="text-muted" />
                        {station(o.destination)}
                      </span>
                    </td>
                    <td>
                      <PriorityLabel priority={o.priority} />
                    </td>
                    <td>
                      <OrderStatusChip status={o.status} />
                    </td>
                    <td>
                      {o.robot ? (
                        <button type="button" className="cursor-pointer font-semibold text-accent hover:underline" onClick={() => onSelectRobot(o.robot!)}>
                          {o.robot}
                        </button>
                      ) : (
                        <span className="text-muted">–</span>
                      )}
                    </td>
                    <td className="text-ink-2">{t(`origin.${o.origin}`)}</td>
                    <td className="font-mono text-[11.5px] text-ink-2">{formatSimTime(o.createdAt)}</td>
                    <td>{formatDuration((o.finishedAt ?? now) - o.createdAt)}</td>
                    <td className="w-8">
                      {(o.status === 'pending' || o.status === 'assigned') && (
                        <button
                          type="button"
                          className="grid size-6 cursor-pointer place-items-center rounded-md text-muted hover:bg-critical/15 hover:text-critical disabled:opacity-40"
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
          )}
        </div>
      </div>
      <NewOrderForm layout={layout} run={run} busy={busy} />
    </div>
  )
}
