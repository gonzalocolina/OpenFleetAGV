import { BatteryCharging, MousePointerClick, Package, ShieldAlert, ShoppingCart, TriangleAlert } from 'lucide-react'
import { useMemo } from 'react'
import { formatPercent } from '../lib/format'
import { STATE_COLORS } from '../map/palette'
import { usePrefs } from '../prefs'
import type { Layout, RobotKind, RobotState, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { batteryColor, EmptyState, FIELD_TONE, Meter, StateChip } from './ui'

export const KIND_ICON: Record<RobotKind, typeof Package> = { pallet: Package, cart: ShoppingCart }

const STATE_ORDER = Object.keys(STATE_COLORS) as RobotState[]

/** One whole split into robot states: a thin segmented bar plus a counted legend. */
function StateBreakdown({ robots }: { robots: RobotView[] }) {
  const { t } = usePrefs()
  const counts = STATE_ORDER.map((s) => [s, robots.filter((r) => r.state === s).length] as const).filter(([, n]) => n > 0)
  const summary = counts.map(([s, n]) => `${t(`state.${s}`)}: ${n}`).join(', ')
  return (
    <div>
      <div className="flex h-2 gap-0.5 overflow-hidden rounded-full" role="img" aria-label={summary}>
        {counts.map(([s, n]) => (
          <div key={s} className="h-full first:rounded-l-full last:rounded-r-full" style={{ flex: n, background: STATE_COLORS[s] }} title={`${t(`state.${s}`)}: ${n}`} />
        ))}
      </div>
      <ul className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-ink-2">
        {counts.map(([s, n]) => (
          <li key={s} className="flex items-center gap-1.5">
            <span className="size-2 rounded-full" style={{ background: STATE_COLORS[s] }} />
            {t(`state.${s}`)}
            <span className="font-semibold text-ink tabular-nums">{n}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg border border-line bg-panel-2 px-2.5 py-2">
      <div className="truncate text-[10.5px] text-muted">{label}</div>
      <div className="text-lg leading-6 font-semibold tabular-nums">{value}</div>
      {sub && <div className="truncate text-[10.5px] text-muted">{sub}</div>}
    </div>
  )
}

function RobotCard({ robot, route, onSelect }: { robot: RobotView; route: string | null; onSelect: () => void }) {
  const { t } = usePrefs()
  const Icon = KIND_ICON[robot.kind]
  const { battery, safety, health } = robot
  return (
    <li>
      <button
        type="button"
        onClick={onSelect}
        className="group relative flex w-full cursor-pointer flex-col gap-2 overflow-hidden rounded-lg border border-line bg-panel-2 py-2.5 pr-3 pl-4 text-left transition-colors hover:border-line-strong hover:bg-panel-3"
      >
        <span className="absolute inset-y-0 left-0 w-1" style={{ background: STATE_COLORS[robot.state] }} />
        <div className="flex items-center gap-2">
          <Icon size={14} className="text-muted" />
          <span className="text-[13px] font-semibold">{robot.id}</span>
          <span className="flex-1" />
          {safety.field !== 'clear' && (
            <ShieldAlert size={14} style={{ color: FIELD_TONE[safety.field] }} aria-label={t(`robot.field.${safety.field}`)} />
          )}
          {health.failureRisk >= 0.25 && <TriangleAlert size={14} className="text-warning" aria-label={t('robot.failureRisk')} />}
          <StateChip state={robot.state} />
        </div>
        <div className="flex items-center gap-2 text-[11px]">
          <div className="w-16">
            <Meter value={battery.soc} color={batteryColor(battery.soc)} label={t('fleet.battery')} height={5} />
          </div>
          <span className="w-9 font-medium tabular-nums">{formatPercent(battery.soc)}</span>
          {battery.charging && <BatteryCharging size={13} className="text-good" />}
          <span className="min-w-0 flex-1 truncate text-right text-muted">
            {robot.orderId ? (
              <>
                <span className="font-medium text-ink-2">{robot.orderId}</span>
                {route && <> · {route}</>}
              </>
            ) : (
              t('overview.noOrder')
            )}
          </span>
        </div>
      </button>
    </li>
  )
}

export function FleetOverview({ layout, onSelect }: { layout: Layout | null; onSelect: (id: string) => void }) {
  const { t, lang } = usePrefs()
  const robots = useDashboard((s) => s.snapshot?.robots)
  const orders = useDashboard((s) => s.snapshot?.orders)
  const routes = useMemo(() => {
    const name = (id: string) => {
      const s = layout?.stations[id]
      return s ? (lang === 'es' ? s.label_es : s.label_en) : id
    }
    return new Map((orders ?? []).map((o) => [o.id, `${name(o.source)} → ${name(o.destination)}`]))
  }, [orders, layout, lang])

  if (!robots?.length) return <EmptyState icon={<Package size={18} />}>{t('fleet.empty')}</EmptyState>

  const avgSoc = robots.reduce((a, r) => a + r.battery.soc, 0) / robots.length
  const busy = robots.filter((r) => r.orderId).length
  const open = (orders ?? []).filter((o) => ['pending', 'assigned', 'active'].includes(o.status)).length
  const alerts = robots.filter((r) => r.state === 'ERROR' || r.state === 'MAINTENANCE' || r.battery.chargeRecommended || r.health.failureRisk >= 0.25).length

  return (
    <div className="flex h-full flex-col overflow-y-auto">
      <section className="flex flex-col gap-3 border-b border-line p-3">
        <StateBreakdown robots={robots} />
        <div className="grid grid-cols-2 gap-2">
          <Stat label={t('overview.busy')} value={`${busy}/${robots.length}`} sub={t('overview.busy.sub')} />
          <Stat label={t('overview.openOrders')} value={String(open)} sub={t('overview.openOrders.sub')} />
          <Stat label={t('overview.avgBattery')} value={formatPercent(avgSoc)} />
          <Stat label={t('overview.alerts')} value={String(alerts)} sub={alerts ? t('overview.alerts.sub') : t('overview.alerts.none')} />
        </div>
      </section>
      <section className="flex flex-col gap-2 p-3">
        <h3 className="label flex items-center justify-between">
          {t('overview.robots')}
          <span className="flex items-center gap-1 normal-case tracking-normal">
            <MousePointerClick size={12} />
            {t('overview.hint')}
          </span>
        </h3>
        <ul className="flex flex-col gap-1.5">
          {robots.map((r) => (
            <RobotCard key={r.id} robot={r} route={r.orderId ? (routes.get(r.orderId) ?? null) : null} onSelect={() => onSelect(r.id)} />
          ))}
        </ul>
      </section>
    </div>
  )
}
