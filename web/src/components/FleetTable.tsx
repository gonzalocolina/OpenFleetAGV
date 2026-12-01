import { formatNumber, formatPercent } from '../lib/format'
import { usePrefs } from '../prefs'
import { useDashboard } from '../useStore'
import { batteryColor, Chip, FIELD_TONE, Meter, severityColor, StateChip } from './ui'

export function FleetTable({
  selectedId,
  onSelect,
}: {
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  const { t } = usePrefs()
  const robots = useDashboard((s) => s.snapshot?.robots)

  if (!robots?.length) return <p className="p-3 text-xs text-muted">{t('fleet.empty')}</p>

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
          {robots.map((r) => (
            <tr
              key={r.id}
              className={`cursor-pointer ${r.id === selectedId ? 'bg-accent/15' : 'hover:bg-panel-2'}`}
              aria-selected={r.id === selectedId}
              onClick={() => onSelect(r.id)}
            >
              <td>
                <button type="button" className="cursor-pointer font-semibold">
                  {r.id}
                </button>
              </td>
              <td>{t(`robot.kind.${r.kind}`)}</td>
              <td>
                <StateChip state={r.state} />
              </td>
              <td>
                <div className="flex items-center gap-1.5">
                  <div className="w-14">
                    <Meter value={r.battery.soc} color={batteryColor(r.battery.soc)} label={t('fleet.battery')} />
                  </div>
                  {formatPercent(r.battery.soc)}
                  {r.battery.chargeRecommended && <span title={t('robot.chargeRecommended')}>⚠</span>}
                </div>
              </td>
              <td>{r.orderId ?? '–'}</td>
              <td>{r.load ?? '–'}</td>
              <td>{formatNumber(r.velocity.v, 2, ' m/s')}</td>
              <td>
                <Chip color={FIELD_TONE[r.safety.field]}>{t(`robot.field.${r.safety.field}`)}</Chip>
              </td>
              <td>
                <span
                  className="mr-1.5 inline-block size-2 rounded-full"
                  style={{ background: severityColor(r.health.failureRisk, 0.25, 0.6) }}
                />
                {formatPercent(r.health.failureRisk)}
              </td>
              <td>{formatNumber(r.localization.error * 100, 1, ' cm')}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
