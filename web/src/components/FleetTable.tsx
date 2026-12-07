import { BatteryCharging, Bot, TriangleAlert } from 'lucide-react'
import { formatNumber, formatPercent } from '../lib/format'
import { STATE_COLORS } from '../map/palette'
import { usePrefs } from '../prefs'
import { useDashboard } from '../useStore'
import { KIND_ICON } from './FleetOverview'
import { batteryColor, Chip, EmptyState, FIELD_TONE, Meter, severityColor, StateChip } from './ui'

export function FleetTable({
  selectedId,
  onSelect,
}: {
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  const { t } = usePrefs()
  const robots = useDashboard((s) => s.snapshot?.robots)

  if (!robots?.length) return <EmptyState icon={<Bot size={18} />}>{t('fleet.empty')}</EmptyState>

  return (
    <div className="h-full overflow-auto">
      <table className="data-table">
        <thead>
          <tr>
            {(['id', 'type', 'state', 'battery', 'order', 'load', 'speed', 'safety', 'risk', 'locError'] as const).map((c) => (
              <th key={c} scope="col">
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
                <td style={{ boxShadow: `inset 3px 0 0 ${STATE_COLORS[r.state]}` }}>
                  <button type="button" className="flex cursor-pointer items-center gap-2 font-semibold">
                    <Icon size={14} className="text-muted" />
                    {r.id}
                  </button>
                </td>
                <td className="text-ink-2">{t(`robot.kind.${r.kind}`)}</td>
                <td>
                  <StateChip state={r.state} />
                </td>
                <td>
                  <div className="flex items-center gap-2">
                    <div className="w-16">
                      <Meter value={r.battery.soc} color={batteryColor(r.battery.soc)} label={t('fleet.battery')} height={5} />
                    </div>
                    <span className="w-9 font-medium">{formatPercent(r.battery.soc)}</span>
                    {r.battery.charging && <BatteryCharging size={13} className="text-good" aria-label={t('robot.charging')} />}
                    {r.battery.chargeRecommended && (
                      <TriangleAlert size={13} className="text-warning" aria-label={t('robot.chargeRecommended')} />
                    )}
                  </div>
                </td>
                <td className="font-mono text-[11.5px]">{r.orderId ?? <span className="text-muted">–</span>}</td>
                <td className="font-mono text-[11.5px]">{r.load ?? <span className="text-muted">–</span>}</td>
                <td>{formatNumber(r.velocity.v, 2, ' m/s')}</td>
                <td>
                  <Chip color={FIELD_TONE[r.safety.field]}>{t(`robot.field.${r.safety.field}`)}</Chip>
                </td>
                <td>
                  <span className="mr-1.5 inline-block size-2 rounded-full" style={{ background: severityColor(r.health.failureRisk, 0.25, 0.6) }} />
                  {formatPercent(r.health.failureRisk)}
                </td>
                <td>{formatNumber(r.localization.error == null ? null : r.localization.error * 100, 1, ' cm')}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
