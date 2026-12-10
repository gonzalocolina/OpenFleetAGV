import { ArrowDown, ArrowUp, BatteryCharging, Bot, TriangleAlert } from 'lucide-react'
import { useEffect, useState } from 'react'
import { formatNumber, formatPercent } from '../lib/format'
import { fieldStatus, type FieldStatus } from '../lib/safety'
import { load, save } from '../lib/storage'
import { STATE_COLORS } from '../map/palette'
import { usePrefs } from '../prefs'
import type { RobotState, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { KIND_ICON } from './FleetOverview'
import {
  batteryColor,
  EmptyState,
  FIELD_STATUSES,
  FieldStatusChip,
  Meter,
  ROBOT_STATES,
  severityColor,
  StateChip,
  Widest,
} from './ui'

const COLUMNS = ['id', 'type', 'state', 'battery', 'order', 'load', 'speed', 'safety', 'risk', 'locError'] as const
type Column = (typeof COLUMNS)[number]
export interface Sort {
  column: Column
  desc: boolean
}

const NUMERIC = new Set<Column>(['speed', 'risk', 'locError'])
/** Columns where the interesting rows are the largest values sort descending on the first click. */
const DESC_FIRST = new Set<Column>(['speed', 'safety', 'risk', 'locError'])
const STATE_RANK = Object.fromEntries(Object.keys(STATE_COLORS).map((s, i) => [s, i])) as Record<RobotState, number>
const FIELD_RANK: Record<FieldStatus, number> = { clear: 0, standby: 1, warning: 2, protective: 3 }

const KEYS: Record<Column, (r: RobotView) => string | number | null> = {
  id: (r) => r.id,
  type: (r) => r.kind,
  state: (r) => STATE_RANK[r.state] ?? 99,
  battery: (r) => r.battery.soc,
  order: (r) => r.orderId,
  load: (r) => r.load,
  speed: (r) => Math.abs(r.velocity.v),
  safety: (r) => FIELD_RANK[fieldStatus(r)],
  risk: (r) => r.health.failureRisk,
  locError: (r) => r.localization.error,
}

/** Sort a copy of the fleet; missing values always go last, ties keep the id order. */
export function sortRobots(robots: RobotView[], sort: Sort | null): RobotView[] {
  if (!sort) return robots
  const key = KEYS[sort.column]
  const sign = sort.desc ? -1 : 1
  return [...robots].sort((a, b) => {
    const va = key(a)
    const vb = key(b)
    if (va == null || vb == null) return va == null ? (vb == null ? 0 : 1) : -1
    const cmp = typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb))
    return sign * cmp || a.id.localeCompare(b.id)
  })
}

function loadSort(): Sort | null {
  const saved = load<Sort | null>('fleetSort', null)
  return saved && (COLUMNS as readonly string[]).includes(saved.column) ? { column: saved.column, desc: Boolean(saved.desc) } : null
}

export function FleetTable({
  selectedId,
  onSelect,
  onOpenOrder,
}: {
  selectedId: string | null
  onSelect: (id: string) => void
  onOpenOrder: (id: string) => void
}) {
  const { t } = usePrefs()
  const robots = useDashboard((s) => s.snapshot?.robots)
  const [sort, setSort] = useState<Sort | null>(loadSort)
  useEffect(() => save('fleetSort', sort), [sort])

  if (!robots?.length) return <EmptyState icon={<Bot size={15} />}>{t('fleet.empty')}</EmptyState>

  // First click picks the natural direction, the second flips it, the third goes back to fleet order.
  const cycle = (column: Column) =>
    setSort((s) => {
      if (s?.column !== column) return { column, desc: DESC_FIRST.has(column) }
      return s.desc === DESC_FIRST.has(column) ? { column, desc: !s.desc } : null
    })

  return (
    <div className="h-full overflow-auto">
      <table className="data-table">
        <thead>
          <tr>
            {COLUMNS.map((c) => {
              const active = sort?.column === c
              const Arrow = sort?.desc ? ArrowDown : ArrowUp
              return (
                <th
                  key={c}
                  scope="col"
                  className={NUMERIC.has(c) ? 'text-right' : undefined}
                  aria-sort={active ? (sort.desc ? 'descending' : 'ascending') : undefined}
                >
                  <button
                    type="button"
                    className={`inline-flex cursor-pointer items-center gap-1 uppercase hover:text-ink ${active ? 'text-ink' : ''}`}
                    title={t('fleet.sort', { column: t(`fleet.${c}`) })}
                    onClick={() => cycle(c)}
                  >
                    {t(`fleet.${c}`)}
                    {active && <Arrow size={11} />}
                  </button>
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {sortRobots(robots, sort).map((r) => {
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
                {/* Cells reserve room for their widest value so the columns never shift while the fleet moves. */}
                <td>
                  <Widest options={ROBOT_STATES} current={r.state} render={(s) => <StateChip state={s} />} />
                </td>
                <td>
                  <div className="flex items-center gap-2">
                    <div className="w-14">
                      <Meter value={r.battery.soc} color={batteryColor(r.battery.soc)} label={t('fleet.battery')} />
                    </div>
                    <span className="w-9 text-right font-mono text-[11.5px]">{formatPercent(r.battery.soc)}</span>
                    <span className="flex w-[34px] items-center gap-2">
                      {r.battery.charging && <BatteryCharging size={13} className="text-good" aria-label={t('robot.charging')} />}
                      {r.battery.chargeRecommended && (
                        <TriangleAlert size={13} className="text-warning" aria-label={t('robot.chargeRecommended')} />
                      )}
                    </span>
                  </div>
                </td>
                <td className="font-mono text-[11.5px]">
                  <span className="inline-block min-w-[9ch]">
                    {r.orderId ? (
                      <button
                        type="button"
                        className="cursor-pointer text-accent hover:underline"
                        title={t('fleet.openOrder', { id: r.orderId })}
                        onClick={(e) => {
                          e.stopPropagation()
                          onSelect(r.id)
                          onOpenOrder(r.orderId!)
                        }}
                      >
                        {r.orderId}
                      </button>
                    ) : (
                      <span className="text-muted">–</span>
                    )}
                  </span>
                </td>
                <td className="font-mono text-[11.5px]">
                  <span className="inline-block min-w-[9ch]">{r.load ?? <span className="text-muted">–</span>}</span>
                </td>
                <td className="num">
                  {/* Negative is reversing onto a load: shown as such, not as a signed number. The label is
                      always laid out and only shown while reversing, so the column keeps its width. */}
                  <span className={`mr-1.5 font-sans text-[11px] text-muted ${r.velocity.v < -0.01 ? '' : 'invisible'}`}>
                    {t('robot.reversing')}
                  </span>
                  {formatNumber(Math.abs(r.velocity.v), 2, ' m/s')}
                </td>
                <td>
                  <Widest options={FIELD_STATUSES} current={fieldStatus(r)} render={(s) => <FieldStatusChip status={s} />} />
                </td>
                <td className="num" style={r.health.failureRisk >= 0.25 ? { color: severityColor(r.health.failureRisk, 0.25, 0.6) } : undefined}>
                  <span className="inline-block min-w-[7ch]">{formatPercent(r.health.failureRisk, 1)}</span>
                </td>
                <td className="num">
                  <span className="inline-block min-w-[8ch]">{formatNumber(r.localization.error == null ? null : r.localization.error * 100, 1, ' cm')}</span>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
