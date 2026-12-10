import { ArrowDownUp, ArrowRight, ClipboardList, Plus, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { formatDuration, formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { Layout, OrderStatus, Priority, TransportOrder } from '../types'
import { useDashboard } from '../useStore'
import { StationOptions } from './StationOptions'
import {
  EmptyState,
  FilterButton,
  FilterGroup,
  ORDER_STATUSES,
  OrderStatusChip,
  PriorityLabel,
  Segmented,
  useAction,
  Widest,
} from './ui'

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
    <label className="flex flex-col gap-1 text-[11px] text-ink-2">
      {label}
      <select className="field" value={value} onChange={(e) => onChange(e.target.value)} required>
        <option value="">{t('orders.select')}</option>
        <StationOptions layout={layout} exclude={['charger', 'park']} />
      </select>
    </label>
  )

  return (
    <form
      className="flex w-64 shrink-0 flex-col gap-2 overflow-y-auto border-l border-line bg-bg p-3"
      onSubmit={(e) => {
        e.preventDefault()
        void run(
          () => api.createOrder(source, destination, priority),
          (r) => t('orders.created.ok', { id: r.order?.id ?? '' }),
        )
      }}
    >
      <h3 className="label">{t('orders.new')}</h3>
      {stationSelect(t('orders.source'), source, setSource)}
      <button
        type="button"
        className="mx-auto -my-1 cursor-pointer border border-line-strong bg-panel-2 p-1 text-muted hover:text-ink"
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
      <div className="flex flex-col gap-1 text-[11px] text-ink-2">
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
  focus,
  onToggleOrder,
}: {
  layout: Layout | null
  onSelectRobot: (id: string) => void
  /** Order to reveal (and shown on the map); `seq` changes on every request so asking twice scrolls again. */
  focus: { id: string; seq: number } | null
  /** A row click: show that order on the map, or stop showing it. */
  onToggleOrder: (id: string, robot: string | null) => void
}) {
  const { t, lang } = usePrefs()
  const orders = useDashboard((s) => s.snapshot?.orders)
  const now = useDashboard((s) => s.snapshot?.t ?? 0)
  const [filter, setFilter] = useState<Filter>('all')
  const sorted = useMemo(() => sortOrders(orders ?? []), [orders])
  const shown = sorted.filter((o) => matches(o, filter))
  const { busy, run } = useAction()
  const focusRow = useRef<HTMLTableRowElement>(null)
  const focusId = focus?.id ?? null

  // Make sure the requested order is not hidden by the filter, then bring it into view.
  useEffect(() => {
    if (!focus) return
    setFilter((f) => (sorted.some((o) => o.id === focus.id && !matches(o, f)) ? 'all' : f))
    requestAnimationFrame(() => focusRow.current?.scrollIntoView({ block: 'nearest' }))
  }, [focus])

  const station = (id: string) => {
    const s = layout?.stations[id]
    return s ? (lang === 'es' ? s.label_es : s.label_en) : id
  }
  const count = (f: Filter) => sorted.filter((o) => matches(o, f)).length

  return (
    <div className="flex h-full">
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex shrink-0 items-center gap-2 border-b border-line px-3 py-1.5">
          <FilterGroup label={t('dock.orders')}>
            {(['all', 'open', 'done', 'failed'] as const).map((f) => (
              <FilterButton key={f} active={filter === f} onClick={() => setFilter(f)} count={count(f)}>
                {t(`orders.filter.${f}`)}
              </FilterButton>
            ))}
          </FilterGroup>
        </div>
        <div className="min-h-0 flex-1 overflow-auto">
          {shown.length === 0 ? (
            <EmptyState icon={<ClipboardList size={15} />}>{t('orders.empty')}</EmptyState>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  {(['id', 'route', 'priority', 'status', 'robot', 'origin', 'created', 'duration'] as const).map((c) => (
                    <th key={c} scope="col" className={c === 'duration' ? 'text-right' : undefined}>
                      {t(`orders.${c}`)}
                    </th>
                  ))}
                  <th />
                </tr>
              </thead>
              <tbody>
                {shown.map((o) => (
                  <tr
                    key={o.id}
                    ref={o.id === focusId ? focusRow : undefined}
                    className={`cursor-pointer ${o.id === focusId ? 'bg-accent-soft' : 'hover:bg-panel-2'} ${OPEN.has(o.status) ? '' : 'text-ink-2'}`}
                    title={t(o.id === focusId ? 'map.order.clear' : 'orders.showOnMap')}
                    onClick={() => onToggleOrder(o.id, o.robot ?? null)}
                  >
                    <td
                      className="font-mono text-[11.5px] font-semibold"
                      style={o.id === focusId ? { boxShadow: 'inset 2px 0 0 var(--accent)' } : undefined}
                    >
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
                      <Widest options={ORDER_STATUSES} current={o.status} render={(s) => <OrderStatusChip status={s} />} />
                    </td>
                    <td>
                      <span className="inline-block min-w-[9ch]">
                        {o.robot ? (
                          <button type="button" className="cursor-pointer font-mono text-[11.5px] font-semibold text-accent hover:underline" onClick={(e) => {
                              e.stopPropagation()
                              onSelectRobot(o.robot!)
                            }}>
                            {o.robot}
                          </button>
                        ) : (
                          <span className="text-muted">–</span>
                        )}
                      </span>
                    </td>
                    <td className="text-ink-2">{t(`origin.${o.origin}`)}</td>
                    <td className="font-mono text-[11.5px] text-ink-2">{formatSimTime(o.createdAt)}</td>
                    <td className="num">{formatDuration((o.finishedAt ?? now) - o.createdAt)}</td>
                    <td className="w-8">
                      {(o.status === 'pending' || o.status === 'assigned') && (
                        <button
                          type="button"
                          className="grid size-6 cursor-pointer place-items-center text-muted hover:bg-critical hover:text-white disabled:opacity-40"
                          disabled={busy}
                          title={t('orders.cancel', { id: o.id })}
                          aria-label={t('orders.cancel', { id: o.id })}
                          onClick={(e) => {
                            e.stopPropagation()
                            void run(() => api.cancelOrder(o.id), () => t('orders.cancelled.ok', { id: o.id }))
                          }}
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
