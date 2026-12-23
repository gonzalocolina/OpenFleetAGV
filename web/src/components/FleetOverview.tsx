import { Package, ShoppingCart } from 'lucide-react'
import { formatPercent } from '../lib/format'
import { fieldStatus } from '../lib/safety'
import { usePrefs } from '../prefs'
import type { Layout, RobotKind, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { batteryColor, EmptyState, Meter, StateChip } from './ui'

export const KIND_ICON: Record<RobotKind, typeof Package> = { pallet: Package, cart: ShoppingCart }

/** Compact sidebar overview: single summary line + dense tabular robot list (no duplicate KPI cards). */
export function FleetOverview({ onSelect }: { layout: Layout | null; onSelect: (id: string) => void }) {
  const { t } = usePrefs()
  const robots = useDashboard((s) => s.snapshot?.robots)
  const orders = useDashboard((s) => s.snapshot?.orders)

  if (!robots?.length) return <EmptyState icon={<Package size={14} />}>{t('fleet.empty')}</EmptyState>

  const open = (orders ?? []).filter((o) => ['pending', 'assigned', 'active'].includes(o.status)).length
  const alerts = robots.filter(
    (r) =>
      r.state === 'ERROR' ||
      r.state === 'MAINTENANCE' ||
      r.battery.chargeRecommended ||
      r.health.failureRisk >= 0.25 ||
      fieldStatus(r) === 'protective',
  ).length

  const summaryKey = alerts === 0 ? 'overview.summary.noAlerts' : alerts === 1 ? 'overview.summary.oneAlert' : 'overview.summary'

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <div className="flex h-7 shrink-0 items-center justify-between border-b border-line bg-panel px-3 text-[11px] text-muted">
        <span className={alerts > 0 ? 'text-ink-2' : undefined}>
          {t(summaryKey, { robots: robots.length, orders: open, alerts })}
        </span>
        <span>{t('overview.hint')}</span>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        <table className="data-table">
          <thead>
            <tr>
              <th>{t('fleet.id')}</th>
              <th>{t('fleet.state')}</th>
              <th className="text-right">{t('fleet.battery')}</th>
              <th>{t('fleet.order')}</th>
            </tr>
          </thead>
          <tbody>
            {robots.map((r: RobotView) => {
              const abnormal = r.health.failureRisk >= 0.25 || fieldStatus(r) === 'protective'
              return (
                <tr
                  key={r.id}
                  className="cursor-pointer transition-colors hover:bg-panel-2"
                  onClick={() => onSelect(r.id)}
                >
                  <td style={abnormal ? { boxShadow: 'inset 2px 0 0 var(--warning)' } : undefined}>
                    <span className="font-mono text-[11px] font-medium text-ink">{r.id}</span>
                  </td>
                  <td>
                    <StateChip state={r.state} />
                  </td>
                  <td className="num">
                    <div className="ml-auto flex w-12 flex-col items-end gap-0.5">
                      <span
                        className="text-[12px] leading-4 tabular-nums"
                        style={
                          r.battery.soc < 0.2
                            ? { color: 'var(--critical)' }
                            : r.battery.soc < 0.4
                              ? { color: 'var(--warning)' }
                              : r.battery.charging
                                ? { color: 'var(--good)' }
                                : undefined
                        }
                      >
                        {formatPercent(r.battery.soc)}
                      </span>
                      <Meter value={r.battery.soc} color={batteryColor(r.battery.soc, r.battery.charging)} label={t('fleet.battery')} height={2} />
                    </div>
                  </td>
                  <td className="font-mono text-[11px] text-ink-2">{r.orderId ?? <span className="text-muted">–</span>}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
