import { BatteryCharging, Package, ShieldAlert, ShoppingCart, TriangleAlert } from 'lucide-react'
import { useMemo } from 'react'
import { formatPercent } from '../lib/format'
import { fieldStatus } from '../lib/safety'
import { STATE_COLORS } from '../map/palette'
import { usePrefs } from '../prefs'
import type { Layout, RobotKind, RobotState, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { batteryColor, EmptyState, FIELD_TONE, Meter, StateChip } from './ui'

export const KIND_ICON: Record<RobotKind, typeof Package> = { pallet: Package, cart: ShoppingCart }

const STATE_ORDER = Object.keys(STATE_COLORS) as RobotState[]

/** One whole split into robot states: a segmented bar plus a counted legend. */
function StateBreakdown({ robots }: { robots: RobotView[] }) {
  const { t } = usePrefs()
  const counts = STATE_ORDER.map((s) => [s, robots.filter((r) => r.state === s).length] as const).filter(([, n]) => n > 0)
  const summary = counts.map(([s, n]) => `${t(`state.${s}`)}: ${n}`).join(', ')
  return (
    <div>
      <div className="flex h-2 gap-px bg-panel" role="img" aria-label={summary}>
        {counts.map(([s, n]) => (
          <div key={s} className="h-full" style={{ flex: n, background: STATE_COLORS[s] }} title={`${t(`state.${s}`)}: ${n}`} />
        ))}
      </div>
      <ul className="mt-2.5 grid grid-cols-2 gap-x-6 gap-y-1 text-xs text-ink-2">
        {counts.map(([s, n]) => (
          <li key={s} className="flex items-center gap-2">
            <span className="size-2" style={{ background: STATE_COLORS[s] }} />
            <span className="flex-1">{t(`state.${s}`)}</span>
            <span className="font-mono text-ink tabular-nums">{n}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function Stat({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: string }) {
  return (
    <div className="bg-panel px-3 py-2">
      <div className="label truncate">{label}</div>
      <div className="font-mono text-[18px] leading-7 font-medium tabular-nums" style={tone ? { color: tone } : undefined}>
        {value}
      </div>
      {sub && <div className="truncate text-[11px] text-muted">{sub}</div>}
    </div>
  )
}

function RobotRow({ robot, route, onSelect }: { robot: RobotView; route: string | null; onSelect: () => void }) {
  const { t } = usePrefs()
  const Icon = KIND_ICON[robot.kind]
  const { battery, health } = robot
  const field = fieldStatus(robot)
  return (
    <li className="border-b border-line">
      <button
        type="button"
        onClick={onSelect}
        className="grid w-full cursor-pointer grid-cols-[1fr_auto] gap-x-3 gap-y-1 px-3 py-2 text-left transition-colors hover:bg-panel-2"
      >
        <span className="flex min-w-0 items-center gap-2">
          <Icon size={13} className="shrink-0 text-muted" />
          <span className="font-mono text-[12px] font-semibold">{robot.id}</span>
          {field !== 'clear' && field !== 'standby' && (
            <ShieldAlert size={13} style={{ color: FIELD_TONE[field] }} aria-label={t(`robot.field.${field}`)} />
          )}
          {health.failureRisk >= 0.25 && <TriangleAlert size={13} className="text-warning" aria-label={t('robot.failureRisk')} />}
        </span>
        <span className="justify-self-end">
          <StateChip state={robot.state} />
        </span>
        <span className="min-w-0 truncate text-[11px] text-muted">
          {robot.orderId ? (
            <>
              <span className="font-mono text-ink-2">{robot.orderId}</span>
              {route && <> · {route}</>}
            </>
          ) : (
            t('overview.noOrder')
          )}
        </span>
        <span className="flex items-center gap-2 justify-self-end">
          {battery.charging && <BatteryCharging size={12} className="text-good" />}
          <span className="w-10">
            <Meter value={battery.soc} color={batteryColor(battery.soc)} label={t('fleet.battery')} height={3} />
          </span>
          <span className="w-8 text-right font-mono text-[11px] text-ink-2 tabular-nums">{formatPercent(battery.soc)}</span>
        </span>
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

  if (!robots?.length) return <EmptyState icon={<Package size={15} />}>{t('fleet.empty')}</EmptyState>

  const avgSoc = robots.reduce((a, r) => a + r.battery.soc, 0) / robots.length
  const busy = robots.filter((r) => r.orderId).length
  const open = (orders ?? []).filter((o) => ['pending', 'assigned', 'active'].includes(o.status)).length
  const alerts = robots.filter((r) => r.state === 'ERROR' || r.state === 'MAINTENANCE' || r.battery.chargeRecommended || r.health.failureRisk >= 0.25).length

  return (
    <div className="flex h-full flex-col overflow-y-auto">
      <section className="border-b border-line px-3 py-3">
        <StateBreakdown robots={robots} />
      </section>
      <section className="grid grid-cols-2 gap-px border-b border-line bg-line">
        <Stat label={t('overview.busy')} value={`${busy}/${robots.length}`} sub={t('overview.busy.sub')} />
        <Stat label={t('overview.openOrders')} value={String(open)} sub={t('overview.openOrders.sub')} />
        <Stat label={t('overview.avgBattery')} value={formatPercent(avgSoc)} />
        <Stat
          label={t('overview.alerts')}
          value={String(alerts)}
          tone={alerts ? 'var(--warning)' : undefined}
          sub={alerts ? t('overview.alerts.sub') : t('overview.alerts.none')}
        />
      </section>
      <section>
        <h3 className="label flex h-8 items-center justify-between border-b border-line px-3">
          {t('overview.robots')}
          <span className="font-normal tracking-normal normal-case">{t('overview.hint')}</span>
        </h3>
        <ul>
          {robots.map((r) => (
            <RobotRow key={r.id} robot={r} route={r.orderId ? (routes.get(r.orderId) ?? null) : null} onSelect={() => onSelect(r.id)} />
          ))}
        </ul>
      </section>
    </div>
  )
}
