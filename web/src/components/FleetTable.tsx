import { ArrowDown, ArrowUp, Bot } from 'lucide-react'
import { useEffect, useState } from 'react'
import { formatNumber, formatPercent } from '../lib/format'
import { fieldStatus, type FieldStatus } from '../lib/safety'
import { load, save } from '../lib/storage'
import { STATE_COLORS } from '../map/palette'
import { usePrefs } from '../prefs'
import type { RobotState, RobotView } from '../types'
import { useDashboard } from '../useStore'
import { batteryColor, EmptyState, FieldStatusChip, Meter, severityColor, StateChip } from './ui'

const COLUMNS = ['id', 'type', 'state', 'battery', 'order', 'load', 'speed', 'safety', 'risk', 'locError'] as const
type Column = (typeof COLUMNS)[number]
export interface Sort {
  column: Column
  desc: boolean
}

const NUMERIC = new Set<Column>(['battery', 'speed', 'risk', 'locError'])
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

  if (!robots?.length) return <EmptyState icon={<Bot size={14} />}>{t('fleet.empty')}</EmptyState>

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
                    className={`inline-flex cursor-pointer items-center gap-1 transition-colors hover:text-ink ${active ? 'text-ink' : ''}`}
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
            const selected = r.id === selectedId
            const status = fieldStatus(r)
            return (
              <tr
                key={r.id}
                className={`cursor-pointer transition-colors ${selected ? 'bg-panel-2' : 'hover:bg-panel-2/60'}`}
                aria-selected={selected}
                onClick={() => onSelect(r.id)}
              >
                <td style={{ boxShadow: `inset 2px 0 0 ${selected ? 'var(--accent)' : 'transparent'}` }}>
                  <button type="button" className="cursor-pointer font-mono text-[11px] font-medium text-ink">
                    {r.id}
                  </button>
                </td>
                <td className="text-ink-2">{t(`robot.kind.${r.kind}`)}</td>
                <td className="w-28">
                  <StateChip state={r.state} />
                </td>
                {/* Pattern B: number primary, 2px square-ended underline directly beneath the digits. */}
                <td className="num w-20">
                  <div className="ml-auto flex w-14 flex-col items-end gap-0.5">
                    <span
                      className="text-[12px] leading-4 tabular-nums"
                      style={
                        r.battery.soc < 0.2
                          ? { color: 'var(--critical)', fontWeight: 500 }
                          : r.battery.soc < 0.4
                            ? { color: 'var(--warning)', fontWeight: 500 }
                            : r.battery.charging
                              ? { color: 'var(--good)', fontWeight: 500 }
                              : undefined
                      }
                    >
                      {formatPercent(r.battery.soc)}
                    </span>
                    <Meter value={r.battery.soc} color={batteryColor(r.battery.soc, r.battery.charging)} label={t('fleet.battery')} height={2} />
                  </div>
                </td>
                <td className="font-mono text-[11px]">
                  {r.orderId ? (
                    <button
                      type="button"
                      className="cursor-pointer font-medium text-accent hover:underline"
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
                </td>
                <td className="font-mono text-[11px] text-ink-2">{r.load ?? <span className="text-muted">–</span>}</td>
                <td className="num text-ink">
                  {r.velocity.v < -0.01 && <span className="mr-1.5 text-[11px] text-muted">{t('robot.reversing')}</span>}
                  {formatNumber(Math.abs(r.velocity.v), 2, ' m/s')}
                </td>
                <td className="w-24">
                  <FieldStatusChip status={status} />
                </td>
                <td
                  className="num"
                  style={r.health.failureRisk >= 0.25 ? { color: severityColor(r.health.failureRisk, 0.25, 0.6), fontWeight: 500 } : undefined}
                >
                  {formatPercent(r.health.failureRisk, 1)}
                </td>
                <td className="num text-ink-2">
                  {formatNumber(r.localization.error == null ? null : r.localization.error * 100, 1, ' cm')}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
