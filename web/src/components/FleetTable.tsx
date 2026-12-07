import { BatteryCharging, Bot, TriangleAlert } from 'lucide-react'
import { formatNumber, formatPercent } from '../lib/format'
import { usePrefs } from '../prefs'
import { useDashboard } from '../useStore'
import { KIND_ICON } from './FleetOverview'
import { batteryColor, EmptyState, FieldChip, Meter, severityColor, StateChip } from './ui'

const NUMERIC = new Set(['speed', 'risk', 'locError'])

export function FleetTable({
  selectedId,
  onSelect,
}: {
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  const { t } = usePrefs()
  const robots = useDashboard((s) => s.snapshot?.robots)

  if (!robots?.length) return <EmptyState icon={<Bot size={15} />}>{t('fleet.empty')}</EmptyState>

  return (
    <div className="h-full overflow-auto">
      <table className="data-table">
        <thead>
          <tr>
            {(['id', 'type', 'state', 'battery', 'order', 'load', 'speed', 'safety', 'risk', 'locError'] as const).map((c) => (
              <th key={c} scope="col" className={NUMERIC.has(c) ? 'text-right' : undefined}>
                {t(`fleet.${c}`)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {robots.map((r) => {
            const Icon = KIND_ICON[r.kind]
            const selected = r.id === selectedId
            return (
              <tr
                key={r.id}
                className={`cursor-pointer ${selected ? 'bg-accent-soft' : 'hover:bg-panel-2'}`}
                aria-selected={selected}
                onClick={() => onSelect(r.id)}
              >
                <td style={{ boxShadow: `inset 2px 0 0 ${selected ? 'var(--accent)' : 'transparent'}` }}>
                  <button type="button" className="flex cursor-pointer items-center gap-2 font-mono text-[12px] font-semibold">
                    <Icon size={13} className="text-muted" />
                    {r.id}
                  </button>
                </td>
                <td className="text-ink-2">{t(`robot.kind.${r.kind}`)}</td>
                <td>
                  <StateChip state={r.state} />
                </td>
                <td>
                  <div className="flex items-center gap-2">
                    <div className="w-14">
                      <Meter value={r.battery.soc} color={batteryColor(r.battery.soc)} label={t('fleet.battery')} />
                    </div>
                    <span className="w-9 text-right font-mono text-[11.5px]">{formatPercent(r.battery.soc)}</span>
                    {r.battery.charging && <BatteryCharging size={13} className="text-good" aria-label={t('robot.charging')} />}
                    {r.battery.chargeRecommended && (
                      <TriangleAlert size={13} className="text-warning" aria-label={t('robot.chargeRecommended')} />
                    )}
                  </div>
                </td>
                <td className="font-mono text-[11.5px]">{r.orderId ?? <span className="text-muted">–</span>}</td>
                <td className="font-mono text-[11.5px]">{r.load ?? <span className="text-muted">–</span>}</td>
                <td className="num">{formatNumber(r.velocity.v, 2, ' m/s')}</td>
                <td>
                  <FieldChip field={r.safety.field} />
                </td>
                <td className="num" style={r.health.failureRisk >= 0.25 ? { color: severityColor(r.health.failureRisk, 0.25, 0.6) } : undefined}>
                  {formatPercent(r.health.failureRisk)}
                </td>
                <td className="num">{formatNumber(r.localization.error == null ? null : r.localization.error * 100, 1, ' cm')}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
