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

/** 16px square plant mark, 0 radius. */
export function Logo({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden className="shrink-0">
      <rect width="16" height="16" fill="var(--panel-2)" stroke="var(--line-strong)" strokeWidth="1" />
      <path d="M4.5 12V4H11.5M4.5 8H9.5" fill="none" stroke="var(--ink)" strokeWidth="1.6" strokeLinecap="square" />
      <rect x="3.5" y="10.5" width="2.5" height="2.5" fill="var(--accent)" />
    </svg>
  )
}

const RATE_WINDOW_MS = 3000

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

  const mode = liveMode ?? dispatcher?.mode ?? null
  const unavailable = (m: DispatcherMode) => dispatcher !== null && !dispatcher.available.includes(m)
  const cpuTone = cpu == null || cpu < 0.75 ? undefined : cpu < 0.9 ? 'var(--warning)' : 'var(--critical)'
  const linkColor = status === 'offline' ? 'var(--critical)' : status === 'connecting' ? 'var(--warning)' : 'var(--ink-2)'

  return (
    <header className="flex h-10 shrink-0 items-center gap-3 border-b border-line bg-chrome px-3">
      <div className="flex items-center gap-2">
        <Logo />
        <h1 className="text-[13px] leading-4 font-semibold whitespace-nowrap text-ink">
          OPENFLEET <span className="font-normal text-muted">AGV</span>
        </h1>
      </div>

      <span className="h-4 w-px bg-line" aria-hidden />

      <div
        className="flex items-center gap-2 text-[11px] leading-[14px]"
        role="status"
        aria-label={t(`conn.${status}`)}
        title={
          online
            ? t('header.system', {
                cpu: cpu == null ? '–' : `${Math.round(cpu * 100)} %`,
                rate: rate == null ? '–' : `${rate.toFixed(1)} Hz`,
              })
            : undefined
        }
      >
        <span className="font-medium tracking-[0.04em] uppercase" style={{ color: linkColor }}>
          {t(`conn.${status}`)}
        </span>
        {online && rate !== null && (
          <span className="font-mono text-[11px] text-muted tabular-nums">{rate.toFixed(1)} Hz</span>
        )}
        {online && cpuTone && (
          <span className="font-mono text-[11px] font-medium tabular-nums" style={{ color: cpuTone }}>
            CPU {Math.round(cpu! * 100)} %
          </span>
        )}
      </div>

      <div className="flex-1" />

      <div className="flex items-center gap-2.5">
        <span className="label">{t('header.simTime')}</span>
        <time className="min-w-[66px] font-mono text-[13px] leading-4 font-medium text-ink tabular-nums">
          {simTime === null ? '--:--:--' : formatSimTime(simTime)}
        </time>
        <Segmented
          label={t('header.timeFactor')}
          value={simSpeed}
          disabled={!online || busy}
          options={speedOptions(simSpeed).map((v) => ({ value: v, label: <span className="font-mono text-[11px]">{v}×</span> }))}
          onChange={(factor) => void run(() => api.setSpeed(factor), () => t('toast.speed', { factor }))}
        />
      </div>

      <span className="h-4 w-px bg-line" aria-hidden />

      <div className="flex items-center gap-2">
        <span className="label">{t('header.dispatcher')}</span>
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
      </div>

      <span className="h-4 w-px bg-line" aria-hidden />

      <div className="flex items-center gap-1">
        <button
          type="button"
          className="inline-flex h-6 cursor-pointer items-center gap-1 px-1.5 font-mono text-[11px] font-medium uppercase transition-colors hover:bg-panel-2"
          onClick={toggleLang}
          title={t('header.language')}
          aria-label={t('header.language')}
        >
          <span className={lang === 'es' ? 'text-ink' : 'text-muted'}>es</span>
          <span className="text-line-strong">/</span>
          <span className={lang === 'en' ? 'text-ink' : 'text-muted'}>en</span>
        </button>
        <button
          type="button"
          className="icon-btn"
          onClick={toggleTheme}
          title={t(theme === 'dark' ? 'header.theme.light' : 'header.theme.dark')}
          aria-label={t(theme === 'dark' ? 'header.theme.light' : 'header.theme.dark')}
        >
          {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
        </button>
      </div>
    </header>
  )
}
