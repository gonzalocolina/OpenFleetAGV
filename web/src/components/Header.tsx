import { Moon, Sun } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { DispatcherMode } from '../types'
import { useDashboard } from '../useStore'
import { Segmented, useAction } from './ui'

const SPEEDS = [0.5, 1, 2, 5, 10]

/** The speed buttons, plus the current factor when it is not one of them. */
export function speedOptions(current: number | null): number[] {
  if (current == null || SPEEDS.includes(current)) return SPEEDS
  return [...SPEEDS, current].sort((a, b) => a - b)
}

/**
 * Brand mark: an "F" drawn as a lane graph (edges and nodes), with the robot's
 * start node as the only touch of colour. Follows the theme through CSS variables.
 */
export function Logo({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden className="shrink-0">
      <rect width="24" height="24" rx="2.5" fill="var(--ink)" />
      <path d="M7 18V6H17.5M7 12H14" fill="none" stroke="var(--panel)" strokeWidth="2.2" strokeLinecap="square" />
      <circle cx="17.5" cy="6" r="2.3" fill="var(--panel)" />
      <circle cx="14" cy="12" r="2.3" fill="var(--panel)" />
      <rect x="4.75" y="15.75" width="4.5" height="4.5" fill="var(--accent)" />
    </svg>
  )
}

const RATE_WINDOW_MS = 3000

/** Snapshots received per second over the last few seconds (null until there are two). */
function useUpdateRate(): number | null {
  const snapshot = useDashboard((s) => s.snapshot)
  const arrivals = useRef<number[]>([])
  const [rate, setRate] = useState<number | null>(null)
  useEffect(() => {
    if (!snapshot) return
    const now = performance.now()
    const kept = [...arrivals.current.filter((t) => now - t <= RATE_WINDOW_MS), now]
    arrivals.current = kept
    setRate(kept.length < 2 ? null : ((kept.length - 1) * 1000) / (now - kept[0]))
  }, [snapshot])
  return rate
}

/** A full-height cell of the header strip, separated from its neighbour by a rule. */
function Cell({ label, children, title }: { label?: string; children: React.ReactNode; title?: string }) {
  return (
    <div className="flex h-full items-center gap-2.5 border-l border-line px-4" title={title}>
      {label && <span className="label">{label}</span>}
      {children}
    </div>
  )
}

export function Header() {
  const { t, lang, theme, toggleLang, toggleTheme } = usePrefs()
  const status = useDashboard((s) => s.status)
  const simTime = useDashboard((s) => s.snapshot?.t ?? null)
  const simSpeed = useDashboard((s) => s.snapshot?.simSpeed ?? null)
  const cpu = useDashboard((s) => s.snapshot?.cpu ?? null)
  const rate = useUpdateRate()
  const liveMode = useDashboard((s) => s.snapshot?.kpis.dispatcher ?? null)
  const [dispatcher, setDispatcher] = useState<{ mode: DispatcherMode; available: string[] } | null>(null)
  const { busy, run } = useAction()
  const online = status === 'online'

  useEffect(() => {
    if (!online) return
    let cancelled = false
    api.dispatcher().then(
      (d) => !cancelled && setDispatcher(d),
      () => {},
    )
    return () => {
      cancelled = true
    }
  }, [online])

  // The snapshot is authoritative: the dispatcher can also be switched through the REST API.
  const mode = liveMode ?? dispatcher?.mode ?? null
  const unavailable = (m: DispatcherMode) => dispatcher !== null && !dispatcher.available.includes(m)
  const tone = { online: 'var(--good)', connecting: 'var(--warning)', offline: 'var(--critical)' }[status]
  const cpuTone = cpu == null || cpu < 0.75 ? undefined : cpu < 0.9 ? 'var(--warning)' : 'var(--critical)'

  return (
    <header className="flex h-11 shrink-0 items-center border-b border-line bg-panel">
      <div className="flex h-full items-center gap-2.5 px-4">
        <Logo />
        <h1 className="text-[13px] font-semibold tracking-[0.1em] whitespace-nowrap">
          OPENFLEET <span className="font-medium text-muted">AGV</span>
        </h1>
      </div>

      <div className="flex-1" />

      {/* The link status is the dot; CPU and update rate live in its tooltip, CPU shows up only when it is high. */}
      <Cell
        title={
          online
            ? t('header.system', {
                cpu: cpu == null ? '–' : `${Math.round(cpu * 100)} %`,
                rate: rate == null ? '–' : `${rate.toFixed(1)} Hz`,
              })
            : undefined
        }
      >
        <span className="flex items-center gap-2" role="status" aria-label={t(`conn.${status}`)}>
          <span className={`size-2 shrink-0 ${online ? 'live-dot' : ''}`} style={{ background: tone }} />
          <span className="text-[11px] font-semibold tracking-[0.08em] uppercase" style={{ color: online ? 'var(--ink-2)' : tone }}>
            {t(`conn.${status}`)}
          </span>
          {online && cpuTone && (
            <span className="font-mono text-[12px] font-medium tabular-nums" style={{ color: cpuTone }}>
              CPU {Math.round(cpu! * 100)}%
            </span>
          )}
        </span>
      </Cell>

      {/* Simulated clock and its time factor share one cell: "speed" elsewhere always means m/s. */}
      <Cell label={t('header.simTime')}>
        <time className="font-mono text-[14px] font-medium tabular-nums">{simTime === null ? '--:--:--' : formatSimTime(simTime)}</time>
        <Segmented
          label={t('header.timeFactor')}
          value={simSpeed}
          disabled={!online || busy}
          // A factor set elsewhere (e.g. `openfleet demo --speed 3`) is shown as an extra, active option.
          options={speedOptions(simSpeed).map((v) => ({ value: v, label: <span className="font-mono text-[11px]">{v}×</span> }))}
          onChange={(factor) => void run(() => api.setSpeed(factor), () => t('toast.speed', { factor }))}
        />
      </Cell>

      <Cell label={t('header.dispatcher')}>
        <Segmented<DispatcherMode>
          label={t('header.dispatcher')}
          value={mode}
          disabled={!online || busy}
          options={[
            { value: 'baseline', label: t('header.baseline'), title: t('header.baseline.hint'), disabled: unavailable('baseline') },
            { value: 'ai', label: t('header.ai'), title: t('header.ai.hint'), disabled: unavailable('ai') },
          ]}
          onChange={(m) =>
            void run(() => api.setDispatcher(m), () => t('toast.dispatcher', { mode: t(m === 'ai' ? 'header.ai' : 'header.baseline') }))
          }
        />
      </Cell>

      <div className="flex h-full items-center gap-1 border-l border-line px-3">
        <button
          type="button"
          className="icon-btn w-auto px-2 font-mono text-[11px] font-medium tracking-wider uppercase"
          onClick={toggleLang}
          title={t('header.language')}
          aria-label={t('header.language')}
        >
          <span className={lang === 'es' ? 'text-ink' : ''}>es</span>
          <span className="mx-1 text-line-strong">/</span>
          <span className={lang === 'en' ? 'text-ink' : ''}>en</span>
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={toggleTheme}
          title={t(theme === 'dark' ? 'header.theme.light' : 'header.theme.dark')}
          aria-label={t(theme === 'dark' ? 'header.theme.light' : 'header.theme.dark')}
        >
          {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
        </button>
      </div>
    </header>
  )
}
