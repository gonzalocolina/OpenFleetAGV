import { useState } from 'react'
import type { MessageKey } from '../i18n'
import { formatDuration, formatNumber, formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { KpiSample } from '../store'
import type { Kpis } from '../types'
import { useDashboard } from '../useStore'
import { Sparkline } from './Sparkline'

type NumericKpi = Exclude<keyof Kpis, 'dispatcher'>

interface CardSpec {
  key: NumericKpi
  label: MessageKey
  format: (v: number) => string
  alert?: (v: number) => boolean
}

const CARDS: CardSpec[] = [
  { key: 'throughputPerHour', label: 'kpi.throughput', format: (v) => formatNumber(v, 1) },
  { key: 'meanLeadTime', label: 'kpi.meanLead', format: (v) => formatDuration(v) },
  { key: 'p95LeadTime', label: 'kpi.p95Lead', format: (v) => formatDuration(v) },
  { key: 'utilization', label: 'kpi.utilization', format: (v) => formatNumber(v * 100, 0, ' %') },
  { key: 'emptyTravelRatio', label: 'kpi.emptyTravel', format: (v) => formatNumber(v * 100, 0, ' %') },
  { key: 'protectiveStops', label: 'kpi.protectiveStops', format: (v) => formatNumber(v) },
  { key: 'collisions', label: 'kpi.collisions', format: (v) => formatNumber(v), alert: (v) => v > 0 },
  { key: 'meanLocalizationError', label: 'kpi.locError', format: (v) => formatNumber(v * 100, 1, ' cm') },
]

function KpiCard({ spec, kpis, history }: { spec: CardSpec; kpis: Kpis | null; history: KpiSample[] }) {
  const { t } = usePrefs()
  const [hover, setHover] = useState<number | null>(null)
  const sample = hover === null ? undefined : history[hover]
  const value = sample ? sample.kpis[spec.key] : kpis?.[spec.key]
  const alert = value !== undefined && spec.alert?.(value)
  let note = ''
  if (sample) note = formatSimTime(sample.t)
  else if (spec.key === 'throughputPerHour' && kpis) {
    note = t('kpi.completedPending', { completed: kpis.completed, pending: kpis.pending })
  }
  return (
    <div className="panel min-w-0 px-2.5 pt-1.5 pb-1">
      <div className="truncate text-[11px] text-muted" title={t(spec.label)}>
        {t(spec.label)}
      </div>
      <div className="flex items-baseline justify-between gap-1">
        <span className="text-lg leading-6 font-semibold whitespace-nowrap">
          {value === undefined ? '–' : spec.format(value)}
          {alert && <span className="ml-1 text-sm text-critical">▲</span>}
        </span>
        <span className="truncate text-[10px] text-muted">{note}</span>
      </div>
      <Sparkline values={history.map((s) => s.kpis[spec.key])} onHover={setHover} />
    </div>
  )
}

export function KpiBar() {
  const kpis = useDashboard((s) => s.snapshot?.kpis ?? null)
  const history = useDashboard((s) => s.history)
  return (
    <section className="grid grid-cols-8 gap-2 p-2" aria-label="KPI">
      {CARDS.map((spec) => (
        <KpiCard key={spec.key} spec={spec} kpis={kpis} history={history} />
      ))}
    </section>
  )
}
