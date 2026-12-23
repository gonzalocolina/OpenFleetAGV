import { Crosshair } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { formatPercent, formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import { HISTORY_PERIOD, type KpiSample } from '../store'
import type { Kpis } from '../types'
import { useDashboard } from '../useStore'
import { Sparkline } from './Sparkline'

type NumericKpi = Exclude<keyof Kpis, 'dispatcher'>

const signed = (v: number, digits: number, suffix = '') =>
  `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(digits)}${suffix}`

/** A duration as one figure with a unit (45 s, 3:39 min, 1:05 h). */
export const duration = (v: number): [string, string] => {
  if (!Number.isFinite(v)) return ['–', '']
  const s = Math.max(0, Math.round(v))
  const pad = (n: number) => String(n).padStart(2, '0')
  if (s < 60) return [String(s), 's']
  if (s < 3600) return [`${Math.floor(s / 60)}:${pad(s % 60)}`, 'min']
  return [`${Math.floor(s / 3600)}:${pad(Math.floor((s % 3600) / 60))}`, 'h']
}

const DELTA_WINDOW = Math.round(60 / HISTORY_PERIOD)

export interface KpiAction {
  hint: string
  run: () => void
  active: boolean
}

function deltaOf(series: KpiSample[], kpis: Kpis | null, key: NumericKpi): number {
  const past = series[Math.max(0, series.length - 1 - DELTA_WINDOW)]
  return kpis && past ? kpis[key] - past.kpis[key] : 0
}

function marksOf(series: KpiSample[]): number[] {
  return series.flatMap((s, i) => (i > 0 && s.kpis.dispatcher !== series[i - 1].kpis.dispatcher ? [i] : []))
}

/**
 * Integrated full-bleed KPI instrument cell (Grafana Stat Panel + Tufte/Few):
 * 1) Top header row: concise uppercase title + contextual meta or non-zero delta / scrub timestamp
 * 2) Hero readout: 20px tabular figure + 11px muted unit on a shared baseline
 * 3) Edge-to-edge bottom-anchored sparkline fused seamlessly into the lower cell band
 */
function InstrumentCell({
  label,
  hint,
  main,
  unit,
  meta,
  metaTone,
  tone,
  alarmBg,
  topRule,
  chart,
  action,
}: {
  label: string
  hint: string
  main: string
  unit?: string
  meta?: ReactNode
  metaTone?: string
  tone?: string
  alarmBg?: string
  topRule?: string
  chart?: ReactNode
  action?: KpiAction
}) {
  const interactive = Boolean(action)
  return (
    <div
      className={`relative flex h-[76px] min-w-0 flex-col justify-between overflow-hidden select-none ${
        interactive ? 'cursor-pointer hover:bg-panel' : ''
      }`}
      style={{
        background: alarmBg,
        boxShadow: topRule ? `inset 0 2px 0 ${topRule}` : undefined,
      }}
      title={[hint, action?.hint].filter(Boolean).join('\n')}
      role={interactive ? 'button' : undefined}
      aria-pressed={action ? action.active : undefined}
      tabIndex={interactive ? 0 : undefined}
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
      <div className="relative z-10 px-3 pt-2">
        <div className="flex h-3.5 items-center justify-between gap-1.5">
          <span className="instrument-label truncate">{label}</span>
          {meta && (
            <span
              className="inline-flex shrink-0 items-center gap-1 font-mono text-[10px] leading-none text-muted tabular-nums"
              style={metaTone ? { color: metaTone } : undefined}
            >
              {meta}
            </span>
          )}
        </div>
        <div className="mt-1 flex items-baseline gap-1 whitespace-nowrap tabular-nums">
          <span
            className="text-[20px] leading-[22px] font-medium tracking-[-0.015em] text-ink"
            style={tone ? { color: tone } : undefined}
          >
            {main}
          </span>
          {unit && <span className="text-[11px] leading-4 font-normal text-muted">{unit}</span>}
        </div>
      </div>

      <div className="relative z-0 w-full shrink-0">{chart}</div>
    </div>
  )
}

export function KpiBar({ actions = {} }: { actions?: Partial<Record<NumericKpi, KpiAction>> }) {
  const { t } = usePrefs()
  const kpis = useDashboard((s) => s.snapshot?.kpis ?? null)
  const history = useDashboard((s) => s.history)
  const [hover, setHover] = useState<{ key: NumericKpi; index: number } | null>(null)

  const ready = (kpis?.completed ?? 0) > 0
  const doneSeries = history.filter((s) => s.kpis.completed > 0)
  const doneMarks = marksOf(doneSeries)
  const allMarks = marksOf(history)

  const hoverFor = (key: NumericKpi) => (index: number | null) =>
    setHover(index === null ? null : { key, index })

  const sampleFor = (key: NumericKpi, series: KpiSample[]): KpiSample | undefined =>
    hover?.key === key ? series[hover.index] : undefined

  // 1. Throughput
  const tpSample = sampleFor('throughputPerHour', doneSeries)
  const tpVal = tpSample ? tpSample.kpis.throughputPerHour : kpis?.throughputPerHour

  // 2. Mean lead time
  const meanSample = sampleFor('meanLeadTime', doneSeries)
  const meanRaw = meanSample ? meanSample.kpis.meanLeadTime : kpis?.meanLeadTime
  const [meanVal, meanUnit] = ready && meanRaw !== undefined ? duration(meanRaw) : ['–', '']
  const meanDelta = deltaOf(doneSeries, kpis, 'meanLeadTime')

  // 3. p95 lead time
  const p95Sample = sampleFor('p95LeadTime', doneSeries)
  const p95Raw = p95Sample ? p95Sample.kpis.p95LeadTime : kpis?.p95LeadTime
  const [p95Val, p95Unit] = ready && p95Raw !== undefined ? duration(p95Raw) : ['–', '']
  const p95Delta = deltaOf(doneSeries, kpis, 'p95LeadTime')

  // 4. Utilization (bounded 0–100%)
  const utilSample = sampleFor('utilization', history)
  const utilRaw = utilSample ? utilSample.kpis.utilization : kpis?.utilization
  const utilDeltaPp = Math.round(deltaOf(history, kpis, 'utilization') * 100)

  // 5. Empty travel ratio (bounded 0–100%, warn > 60%)
  const emptySample = sampleFor('emptyTravelRatio', history)
  const emptyRaw = emptySample ? emptySample.kpis.emptyTravelRatio : kpis?.emptyTravelRatio
  const emptyWarn = (emptyRaw ?? 0) > 0.6
  const emptyDeltaPp = Math.round(deltaOf(history, kpis, 'emptyTravelRatio') * 100)

  // 6. Protective stops (cumulative counter, zero-based stepped trace)
  const stopsSample = sampleFor('protectiveStops', history)
  const stopsVal = stopsSample ? stopsSample.kpis.protectiveStops : kpis?.protectiveStops
  const stopsDelta = deltaOf(history, kpis, 'protectiveStops')
  const stopsRising = stopsDelta >= 0.5

  // 7. Collisions (safety invariant — silent at 0, alarm when > 0)
  const collisions = kpis?.collisions ?? 0
  const collisionAlarm = collisions > 0

  // 8. Localization error (clickable ghost-layer toggle)
  const locSample = sampleFor('meanLocalizationError', history)
  const locVal = locSample ? locSample.kpis.meanLocalizationError : kpis?.meanLocalizationError
  const locDeltaCm = deltaOf(history, kpis, 'meanLocalizationError') * 100
  const ghostActive = Boolean(actions.meanLocalizationError?.active)

  return (
    <section
      className="grid shrink-0 grid-cols-4 divide-x divide-line border-b border-line bg-chrome xl:grid-cols-8"
      aria-label="KPI"
    >
      <InstrumentCell
        label={t('kpi.throughput')}
        hint={[t('kpi.throughput.hint'), kpis ? t('kpi.completedPending', { completed: kpis.completed, pending: kpis.pending }) : null]
          .filter(Boolean)
          .join('\n')}
        main={ready && tpVal !== undefined ? tpVal.toFixed(1) : '–'}
        unit={ready ? '/h' : undefined}
        meta={tpSample ? formatSimTime(tpSample.t) : kpis ? `${kpis.completed}/${kpis.pending}` : undefined}
        metaTone={tpSample ? 'var(--ink-2)' : undefined}
        chart={
          ready ? (
            <Sparkline
              values={doneSeries.map((s) => s.kpis.throughputPerHour)}
              marks={doneMarks}
              onHover={hoverFor('throughputPerHour')}
            />
          ) : undefined
        }
      />

      <InstrumentCell
        label={t('kpi.meanLead')}
        hint={t('kpi.meanLead.hint')}
        main={meanVal}
        unit={meanUnit || undefined}
        meta={
          meanSample
            ? formatSimTime(meanSample.t)
            : ready && Math.abs(meanDelta) >= 1
              ? signed(meanDelta, 0, 's')
              : undefined
        }
        metaTone={meanSample ? 'var(--ink-2)' : undefined}
        chart={
          ready ? (
            <Sparkline
              values={doneSeries.map((s) => s.kpis.meanLeadTime)}
              marks={doneMarks}
              onHover={hoverFor('meanLeadTime')}
            />
          ) : undefined
        }
      />

      <InstrumentCell
        label={t('kpi.p95Lead')}
        hint={t('kpi.p95Lead.hint')}
        main={p95Val}
        unit={p95Unit || undefined}
        meta={
          p95Sample
            ? formatSimTime(p95Sample.t)
            : ready && Math.abs(p95Delta) >= 1
              ? signed(p95Delta, 0, 's')
              : undefined
        }
        metaTone={p95Sample ? 'var(--ink-2)' : undefined}
        chart={
          ready ? (
            <Sparkline
              values={doneSeries.map((s) => s.kpis.p95LeadTime)}
              marks={doneMarks}
              onHover={hoverFor('p95LeadTime')}
            />
          ) : undefined
        }
      />

      <InstrumentCell
        label={t('kpi.utilization')}
        hint={t('kpi.utilization.hint')}
        main={utilRaw !== undefined ? formatPercent(utilRaw).replace(' %', '') : '–'}
        unit={utilRaw !== undefined ? '%' : undefined}
        meta={
          utilSample
            ? formatSimTime(utilSample.t)
            : Math.abs(utilDeltaPp) >= 1
              ? signed(utilDeltaPp, 0, ' pp')
              : undefined
        }
        metaTone={utilSample ? 'var(--ink-2)' : undefined}
        chart={
          <Sparkline
            values={history.map((s) => s.kpis.utilization)}
            marks={allMarks}
            domain={[0, 1]}
            onHover={hoverFor('utilization')}
          />
        }
      />

      <InstrumentCell
        label={t('kpi.emptyTravel')}
        hint={t('kpi.emptyTravel.hint')}
        main={emptyRaw !== undefined ? formatPercent(emptyRaw).replace(' %', '') : '–'}
        unit={emptyRaw !== undefined ? '%' : undefined}
        meta={
          emptySample
            ? formatSimTime(emptySample.t)
            : Math.abs(emptyDeltaPp) >= 1
              ? signed(emptyDeltaPp, 0, ' pp')
              : undefined
        }
        metaTone={emptySample ? 'var(--ink-2)' : emptyWarn ? 'var(--warning)' : undefined}
        tone={emptyWarn ? 'var(--warning)' : undefined}
        topRule={emptyWarn ? 'var(--warning)' : undefined}
        chart={
          <Sparkline
            values={history.map((s) => s.kpis.emptyTravelRatio)}
            marks={allMarks}
            domain={[0, 1]}
            threshold={0.6}
            color={emptyWarn ? 'var(--warning)' : 'var(--spark)'}
            onHover={hoverFor('emptyTravelRatio')}
          />
        }
      />

      <InstrumentCell
        label={t('kpi.protectiveStops')}
        hint={t('kpi.protectiveStops.hint')}
        main={stopsVal !== undefined ? stopsVal.toFixed(0) : '–'}
        meta={
          stopsSample
            ? formatSimTime(stopsSample.t)
            : stopsRising
              ? signed(stopsDelta, 0)
              : undefined
        }
        metaTone={stopsSample ? 'var(--ink-2)' : stopsRising ? 'var(--warning)' : undefined}
        tone={stopsRising ? 'var(--warning)' : undefined}
        alarmBg={stopsRising ? 'var(--warn-bg)' : undefined}
        topRule={stopsRising ? 'var(--warning)' : undefined}
        chart={
          <Sparkline
            values={history.map((s) => s.kpis.protectiveStops)}
            marks={allMarks}
            domain={[0, null]}
            stepped
            color={stopsRising ? 'var(--warning)' : 'var(--spark)'}
            onHover={hoverFor('protectiveStops')}
          />
        }
      />

      <InstrumentCell
        label={t('kpi.collisions')}
        hint={t('kpi.collisions.hint')}
        main={kpis ? collisions.toFixed(0) : '–'}
        tone={collisionAlarm ? 'var(--critical)' : undefined}
        alarmBg={collisionAlarm ? 'var(--alarm-bg)' : undefined}
        topRule={collisionAlarm ? 'var(--critical)' : undefined}
        chart={
          collisionAlarm ? (
            <Sparkline
              values={history.map((s) => s.kpis.collisions)}
              marks={allMarks}
              domain={[0, null]}
              stepped
              color="var(--critical)"
              onHover={hoverFor('collisions')}
            />
          ) : (
            <div className="h-[24px] w-full" aria-hidden />
          )
        }
      />

      <InstrumentCell
        label={t('kpi.locError')}
        hint={t('kpi.locError.hint')}
        main={locVal === undefined ? '–' : (locVal * 100).toFixed(1)}
        unit={locVal === undefined ? undefined : 'cm'}
        meta={
          locSample ? (
            formatSimTime(locSample.t)
          ) : (
            <>
              {Math.abs(locDeltaCm) >= 0.1 && <span>{signed(locDeltaCm, 1)}</span>}
              <Crosshair size={11} className={ghostActive ? 'text-accent' : 'text-muted/70'} />
            </>
          )
        }
        metaTone={locSample ? 'var(--ink-2)' : ghostActive ? 'var(--accent)' : undefined}
        topRule={ghostActive ? 'var(--accent)' : undefined}
        action={actions.meanLocalizationError}
        chart={
          <Sparkline
            values={history.map((s) => s.kpis.meanLocalizationError)}
            marks={allMarks}
            color={ghostActive ? 'var(--accent)' : 'var(--spark)'}
            onHover={hoverFor('meanLocalizationError')}
          />
        }
      />
    </section>
  )
}
