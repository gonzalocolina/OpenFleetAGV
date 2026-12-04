import {
  Crosshair,
  Hourglass,
  OctagonX,
  PackageCheck,
  Route,
  ShieldAlert,
  Timer,
  TrendingDown,
  TrendingUp,
  Activity,
  type LucideIcon,
} from 'lucide-react'
import { useState } from 'react'
import type { MessageKey } from '../i18n'
import { formatDuration, formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import { HISTORY_PERIOD, type KpiSample } from '../store'
import type { Kpis } from '../types'
import { useDashboard } from '../useStore'
import { Sparkline } from './Sparkline'

type NumericKpi = Exclude<keyof Kpis, 'dispatcher'>

interface CardSpec {
  key: NumericKpi
  label: MessageKey
  hint: MessageKey
  icon: LucideIcon
  /** Value and unit, printed at two sizes. */
  format: (v: number) => [string, string]
  /** Signed change, already in display units. */
  delta: (d: number) => string
  /** Is an increase good news? */
  upIsGood: boolean
  /** Changes smaller than this (in raw units) read as "no change". */
  epsilon: number
  alert?: (v: number) => boolean
}

const signed = (v: number, digits: number) => `${v > 0 ? '+' : v < 0 ? '−' : '±'}${Math.abs(v).toFixed(digits)}`

const duration = (v: number): [string, string] => {
  const text = formatDuration(v)
  const m = /^([\d]+)\s(\S+)(.*)$/.exec(text)
  return m ? [m[1], `${m[2]}${m[3]}`] : [text, '']
}

const CARDS: CardSpec[] = [
  {
    key: 'throughputPerHour',
    label: 'kpi.throughput',
    hint: 'kpi.throughput.hint',
    icon: PackageCheck,
    format: (v) => [v.toFixed(1), '/h'],
    delta: (d) => signed(d, 1),
    upIsGood: true,
    epsilon: 0.05,
  },
  {
    key: 'meanLeadTime',
    label: 'kpi.meanLead',
    hint: 'kpi.meanLead.hint',
    icon: Timer,
    format: duration,
    delta: (d) => `${signed(d, 0)} s`,
    upIsGood: false,
    epsilon: 0.5,
  },
  {
    key: 'p95LeadTime',
    label: 'kpi.p95Lead',
    hint: 'kpi.p95Lead.hint',
    icon: Hourglass,
    format: duration,
    delta: (d) => `${signed(d, 0)} s`,
    upIsGood: false,
    epsilon: 0.5,
  },
  {
    key: 'utilization',
    label: 'kpi.utilization',
    hint: 'kpi.utilization.hint',
    icon: Activity,
    format: (v) => [(v * 100).toFixed(0), '%'],
    delta: (d) => `${signed(d * 100, 0)} pp`,
    upIsGood: true,
    epsilon: 0.005,
  },
  {
    key: 'emptyTravelRatio',
    label: 'kpi.emptyTravel',
    hint: 'kpi.emptyTravel.hint',
    icon: Route,
    format: (v) => [(v * 100).toFixed(0), '%'],
    delta: (d) => `${signed(d * 100, 0)} pp`,
    upIsGood: false,
    epsilon: 0.005,
  },
  {
    key: 'protectiveStops',
    label: 'kpi.protectiveStops',
    hint: 'kpi.protectiveStops.hint',
    icon: ShieldAlert,
    format: (v) => [v.toFixed(0), ''],
    delta: (d) => signed(d, 0),
    upIsGood: false,
    epsilon: 0.5,
  },
  {
    key: 'collisions',
    label: 'kpi.collisions',
    hint: 'kpi.collisions.hint',
    icon: OctagonX,
    format: (v) => [v.toFixed(0), ''],
    delta: (d) => signed(d, 0),
    upIsGood: false,
    epsilon: 0.5,
    alert: (v) => v > 0,
  },
  {
    key: 'meanLocalizationError',
    label: 'kpi.locError',
    hint: 'kpi.locError.hint',
    icon: Crosshair,
    format: (v) => [(v * 100).toFixed(1), 'cm'],
    delta: (d) => `${signed(d * 100, 1)} cm`,
    upIsGood: false,
    epsilon: 0.0005,
  },
]

/** Compare with the sample one simulated minute back (or the oldest one we have). */
const DELTA_WINDOW = Math.round(60 / HISTORY_PERIOD)

function KpiCard({ spec, kpis, history }: { spec: CardSpec; kpis: Kpis | null; history: KpiSample[] }) {
  const { t } = usePrefs()
  const [hover, setHover] = useState<number | null>(null)
  const sample = hover === null ? undefined : history[hover]
  const value = sample ? sample.kpis[spec.key] : kpis?.[spec.key]
  const alert = value !== undefined && (spec.alert?.(value) ?? false)
  const Icon = spec.icon

  let footer: React.ReactNode = null
  if (sample) {
    footer = <span className="font-mono text-muted">{formatSimTime(sample.t)}</span>
  } else if (kpis && history.length > 2) {
    const past = history[Math.max(0, history.length - 1 - DELTA_WINDOW)]
    const d = kpis[spec.key] - past.kpis[spec.key]
    if (Math.abs(d) < spec.epsilon) {
      footer = <span className="text-muted">{t('kpi.stable')}</span>
    } else {
      const good = d > 0 === spec.upIsGood
      const Arrow = d > 0 ? TrendingUp : TrendingDown
      footer = (
        <span className="inline-flex items-center gap-1 font-semibold" style={{ color: good ? 'var(--good)' : 'var(--critical)' }}>
          <Arrow size={12} />
          {spec.delta(d)}
        </span>
      )
    }
  }
  const note =
    spec.key === 'throughputPerHour' && kpis && !sample
      ? t('kpi.completedPending', { completed: kpis.completed, pending: kpis.pending })
      : null

  const [main, unit] = value === undefined ? ['–', ''] : spec.format(value)
  const tone = alert ? 'var(--critical)' : 'var(--accent)'

  return (
    <div
      className="panel group flex min-w-0 flex-col gap-0.5 px-3 pt-2 pb-1"
      title={note ? `${t(spec.hint)}\n${note}` : t(spec.hint)}
      style={alert ? { borderColor: 'color-mix(in srgb, var(--critical) 55%, transparent)' } : undefined}
    >
      <div className="flex items-center gap-2">
        <span
          className="hidden size-5 shrink-0 place-items-center rounded-md 2xl:grid"
          style={{ color: tone, background: `color-mix(in srgb, ${tone} 14%, transparent)` }}
        >
          <Icon size={12} />
        </span>
        <span className="truncate text-[11.5px] font-medium text-ink-2">{t(spec.label)}</span>
      </div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="flex items-baseline gap-1 whitespace-nowrap">
          <span className="text-[21px] leading-7 font-semibold tracking-tight tabular-nums" style={alert ? { color: 'var(--critical)' } : undefined}>
            {main}
          </span>
          {unit && <span className="text-xs font-medium text-muted">{unit}</span>}
        </span>
        <span className="truncate text-[10.5px] tabular-nums">{footer}</span>
      </div>
      <div className="mt-auto">
        <Sparkline values={history.map((s) => s.kpis[spec.key])} onHover={setHover} color={alert ? 'var(--critical)' : undefined} />
      </div>
    </div>
  )
}

export function KpiBar() {
  const kpis = useDashboard((s) => s.snapshot?.kpis ?? null)
  const history = useDashboard((s) => s.history)
  return (
    <section className="grid shrink-0 grid-cols-4 gap-2.5 px-3 pt-3 xl:grid-cols-8" aria-label="KPI">
      {CARDS.map((spec) => (
        <KpiCard key={spec.key} spec={spec} kpis={kpis} history={history} />
      ))}
    </section>
  )
}
