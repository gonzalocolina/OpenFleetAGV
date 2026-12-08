import { Layers, TrendingDown, TrendingUp } from 'lucide-react'
import { useState } from 'react'
import type { MessageKey } from '../i18n'
import { formatSimTime } from '../lib/format'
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
  /** Value and unit, printed at two sizes. */
  format: (v: number) => [string, string]
  /** Signed change, already in display units. */
  delta: (d: number) => string
  /** Is an increase good news? */
  upIsGood: boolean
  /** Changes smaller than this (in raw units) read as "no change". */
  epsilon: number
  alert?: (v: number) => boolean
  /** Amber while the value went up during the last simulated minute (e.g. a fresh protective stop). */
  warnOnRise?: boolean
  /** Meaningless (reads 0) until the first order is completed: folded into one cell until then. */
  needsCompleted?: boolean
}

const signed = (v: number, digits: number) => `${v > 0 ? '+' : v < 0 ? '−' : '±'}${Math.abs(v).toFixed(digits)}`

/** A duration as one figure at one size (45 s, 3:39 min, 1:05 h), so the value does not jump between sizes. */
export const duration = (v: number): [string, string] => {
  if (!Number.isFinite(v)) return ['–', '']
  const s = Math.max(0, Math.round(v))
  const pad = (n: number) => String(n).padStart(2, '0')
  if (s < 60) return [String(s), 's']
  if (s < 3600) return [`${Math.floor(s / 60)}:${pad(s % 60)}`, 'min']
  return [`${Math.floor(s / 3600)}:${pad(Math.floor((s % 3600) / 60))}`, 'h']
}

const CARDS: CardSpec[] = [
  {
    key: 'throughputPerHour',
    needsCompleted: true,
    label: 'kpi.throughput',
    hint: 'kpi.throughput.hint',
    format: (v) => [v.toFixed(1), '/h'],
    delta: (d) => signed(d, 1),
    upIsGood: true,
    epsilon: 0.05,
  },
  {
    key: 'meanLeadTime',
    needsCompleted: true,
    label: 'kpi.meanLead',
    hint: 'kpi.meanLead.hint',
    format: duration,
    delta: (d) => `${signed(d, 0)} s`,
    upIsGood: false,
    epsilon: 0.5,
  },
  {
    key: 'p95LeadTime',
    needsCompleted: true,
    label: 'kpi.p95Lead',
    hint: 'kpi.p95Lead.hint',
    format: duration,
    delta: (d) => `${signed(d, 0)} s`,
    upIsGood: false,
    epsilon: 0.5,
  },
  {
    key: 'utilization',
    label: 'kpi.utilization',
    hint: 'kpi.utilization.hint',
    format: (v) => [(v * 100).toFixed(0), '%'],
    delta: (d) => `${signed(d * 100, 0)} pp`,
    upIsGood: true,
    epsilon: 0.005,
  },
  {
    key: 'emptyTravelRatio',
    label: 'kpi.emptyTravel',
    hint: 'kpi.emptyTravel.hint',
    format: (v) => [(v * 100).toFixed(0), '%'],
    delta: (d) => `${signed(d * 100, 0)} pp`,
    upIsGood: false,
    epsilon: 0.005,
  },
  {
    key: 'protectiveStops',
    label: 'kpi.protectiveStops',
    hint: 'kpi.protectiveStops.hint',
    format: (v) => [v.toFixed(0), ''],
    delta: (d) => signed(d, 0),
    upIsGood: false,
    epsilon: 0.5,
    warnOnRise: true,
  },
  {
    key: 'collisions',
    label: 'kpi.collisions',
    hint: 'kpi.collisions.hint',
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
    format: (v) => [(v * 100).toFixed(1), 'cm'],
    delta: (d) => `${signed(d * 100, 1)} cm`,
    upIsGood: false,
    epsilon: 0.0005,
  },
]

/** Compare with the sample one simulated minute back (or the oldest one we have). */
const DELTA_WINDOW = Math.round(60 / HISTORY_PERIOD)

export interface KpiAction {
  hint: string
  run: () => void
  /** The card toggles something; lit while it is on. */
  active: boolean
}

function KpiCard({ spec, kpis, history, action }: { spec: CardSpec; kpis: Kpis | null; history: KpiSample[]; action?: KpiAction }) {
  const { t } = usePrefs()
  const [hover, setHover] = useState<number | null>(null)
  const series = spec.needsCompleted ? history.filter((s) => s.kpis.completed > 0) : history
  const sample = hover === null ? undefined : series[hover]
  const value = sample ? sample.kpis[spec.key] : kpis?.[spec.key]
  const alert = value !== undefined && (spec.alert?.(value) ?? false)
  const past = series[Math.max(0, series.length - 1 - DELTA_WINDOW)]
  const change = kpis && past ? kpis[spec.key] - past.kpis[spec.key] : 0
  const tone = alert ? 'var(--critical)' : spec.warnOnRise && !sample && change >= spec.epsilon ? 'var(--warning)' : undefined
  // Where the dispatcher was switched, so the effect of the switch can be read off the trend.
  const marks = series.flatMap((s, i) => (i > 0 && s.kpis.dispatcher !== series[i - 1].kpis.dispatcher ? [i] : []))

  let footer: React.ReactNode = null
  if (sample) {
    footer = <span className="font-mono text-muted">{formatSimTime(sample.t)}</span>
  } else if (kpis && series.length > 2) {
    const d = change
    if (Math.abs(d) < spec.epsilon) {
      footer = <span className="font-sans text-muted">{t('kpi.stable')}</span>
    } else {
      const good = d > 0 === spec.upIsGood
      const Arrow = d > 0 ? TrendingUp : TrendingDown
      footer = (
        <span className="inline-flex items-center gap-1 font-medium" style={{ color: good ? 'var(--good)' : 'var(--critical)' }}>
          <Arrow size={11} />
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

  const title = [t(spec.hint), note, marks.length ? t('kpi.dispatcherMark') : null, action?.hint].filter(Boolean).join('\n')
  return (
    <div
      className={`group relative flex min-w-0 flex-col bg-panel px-3 pt-2 pb-1.5 ${action ? 'cursor-pointer hover:bg-panel-2' : ''}`}
      title={title}
      style={tone ? { boxShadow: `inset 0 2px 0 ${tone}` } : undefined}
      role={action ? 'button' : undefined}
      aria-pressed={action ? action.active : undefined}
      tabIndex={action ? 0 : undefined}
      onClick={action?.run}
      onKeyDown={
        action
          ? (e) => {
              if (e.key !== 'Enter' && e.key !== ' ') return
              e.preventDefault()
              action.run()
            }
          : undefined
      }
    >
      <span className="flex items-center justify-between gap-2">
        <span className="label truncate">{t(spec.label)}</span>
        {action && (
          <Layers
            size={12}
            aria-hidden
            className={`shrink-0 ${action.active ? 'text-accent' : 'text-ink-2 group-hover:text-ink'}`}
          />
        )}
      </span>
      <div className="flex items-baseline justify-between gap-2 whitespace-nowrap">
        <span className="flex items-baseline gap-1">
          <span className="font-mono text-[20px] leading-7 font-medium tracking-tight tabular-nums" style={tone ? { color: tone } : undefined}>
            {main}
          </span>
          {unit && <span className="text-[11px] text-muted">{unit}</span>}
        </span>
        <span className="truncate font-mono text-[10.5px] tabular-nums">{footer}</span>
      </div>
      <div className="mt-auto">
        <Sparkline values={series.map((s) => s.kpis[spec.key])} marks={marks} onHover={setHover} color={tone} />
      </div>
    </div>
  )
}

/** Before the first completed order the three order KPIs have nothing to say: one cell says it once. */
function OrdersPendingCard({ kpis }: { kpis: Kpis | null }) {
  const { t } = usePrefs()
  return (
    <div className="col-span-3 flex min-w-0 flex-col bg-panel px-3 pt-2 pb-1.5" title={[t('kpi.throughput.hint'), t('kpi.meanLead.hint'), t('kpi.p95Lead.hint')].join('\n')}>
      <span className="label truncate">{t('kpi.orders')}</span>
      <div className="flex items-baseline gap-3 whitespace-nowrap">
        <span className="text-[13px] leading-7 text-ink-2">{t('kpi.noCompleted')}</span>
        {kpis && (
          <span className="truncate font-mono text-[10.5px] text-muted tabular-nums">
            {t('kpi.completedPending', { completed: kpis.completed, pending: kpis.pending })}
          </span>
        )}
      </div>
    </div>
  )
}

export function KpiBar({ actions = {} }: { actions?: Partial<Record<NumericKpi, KpiAction>> }) {
  const kpis = useDashboard((s) => s.snapshot?.kpis ?? null)
  const history = useDashboard((s) => s.history)
  const ready = (kpis?.completed ?? 0) > 0
  return (
    <section className="grid shrink-0 grid-cols-4 gap-px border-b border-line bg-line xl:grid-cols-8" aria-label="KPI">
      {!ready && <OrdersPendingCard kpis={kpis} />}
      {CARDS.filter((spec) => ready || !spec.needsCompleted).map((spec) => (
        <KpiCard key={spec.key} spec={spec} kpis={kpis} history={history} action={actions[spec.key]} />
      ))}
    </section>
  )
}
