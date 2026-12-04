import { BrainCircuit, Clock, Gauge, Languages, ListOrdered, Moon, Sun } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../api'
import { formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { DispatcherMode } from '../types'
import { useDashboard } from '../useStore'
import { Segmented, useAction } from './ui'

const SPEEDS = [0.5, 1, 2, 5, 10]

/** Top view of an AMR: the brand mark. */
export function Logo({ size = 34 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 34 34" aria-hidden>
      <defs>
        <linearGradient id="logo-bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#4c9cf5" />
          <stop offset="1" stopColor="#1f5fc0" />
        </linearGradient>
      </defs>
      <rect width="34" height="34" rx="9" fill="url(#logo-bg)" />
      <rect x="7" y="10.5" width="20" height="13" rx="3.2" fill="none" stroke="#fff" strokeWidth="2" />
      <path d="M21.5 13.5 L25 17 L21.5 20.5 Z" fill="#fff" />
      <rect x="9" y="7.5" width="5" height="2" rx="1" fill="#fff" opacity="0.8" />
      <rect x="9" y="24.5" width="5" height="2" rx="1" fill="#fff" opacity="0.8" />
      <rect x="20" y="7.5" width="5" height="2" rx="1" fill="#fff" opacity="0.8" />
      <rect x="20" y="24.5" width="5" height="2" rx="1" fill="#fff" opacity="0.8" />
      <circle cx="13" cy="17" r="2" fill="#fff" />
    </svg>
  )
}

function Field({ icon, label, children }: { icon: React.ReactNode; label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2">
      <span className="flex items-center gap-1.5 text-[11px] font-medium text-muted">
        {icon}
        {label}
      </span>
      {children}
    </div>
  )
}

export function Header() {
  const { t, lang, theme, toggleLang, toggleTheme } = usePrefs()
  const status = useDashboard((s) => s.status)
  const simTime = useDashboard((s) => s.snapshot?.t ?? null)
  const simSpeed = useDashboard((s) => s.snapshot?.simSpeed ?? null)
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

  return (
    <header className="flex h-14 shrink-0 items-center gap-5 border-b border-line bg-panel/80 px-4 backdrop-blur">
      <div className="flex items-center gap-2.5">
        <Logo />
        <div className="leading-tight">
          <h1 className="text-[15px] font-bold tracking-tight">{t('app.title')}</h1>
          <p className="text-[11px] text-muted">{t('app.subtitle')}</p>
        </div>
      </div>

      <span
        className="flex h-7 items-center gap-2 rounded-full border px-2.5 text-[11px] font-semibold"
        style={{
          color: tone,
          borderColor: `color-mix(in srgb, ${tone} 35%, transparent)`,
          background: `color-mix(in srgb, ${tone} 10%, transparent)`,
        }}
        role="status"
      >
        <span className={`size-2 rounded-full ${online ? 'live-dot' : ''}`} style={{ background: tone, color: tone }} />
        {online ? t('conn.live') : t(`conn.${status}`)}
      </span>

      <div className="flex-1" />

      <div className="flex items-center gap-2 rounded-lg border border-line bg-panel-2 px-3 py-1" title={t('header.simTime')}>
        <Clock size={14} className="text-muted" />
        <div className="leading-none">
          <div className="text-[9.5px] font-semibold tracking-wider text-muted uppercase">{t('header.simTime')}</div>
          <time className="font-mono text-[15px] font-semibold tabular-nums">
            {simTime === null ? '--:--:--' : formatSimTime(simTime)}
          </time>
        </div>
      </div>

      <Field icon={<Gauge size={14} />} label={t('header.speed')}>
        <Segmented
          label={t('header.speed')}
          value={simSpeed}
          disabled={!online || busy}
          options={SPEEDS.map((v) => ({ value: v, label: `${v}×` }))}
          onChange={(factor) => void run(() => api.setSpeed(factor), () => t('toast.speed', { factor }))}
        />
      </Field>

      <Field icon={<ListOrdered size={14} />} label={t('header.dispatcher')}>
        <Segmented<DispatcherMode>
          label={t('header.dispatcher')}
          value={mode}
          disabled={!online || busy}
          options={[
            { value: 'baseline', label: t('header.baseline'), title: t('header.baseline.hint'), disabled: unavailable('baseline') },
            {
              value: 'ai',
              label: (
                <>
                  <BrainCircuit size={13} />
                  {t('header.ai')}
                </>
              ),
              title: t('header.ai.hint'),
              disabled: unavailable('ai'),
            },
          ]}
          onChange={(m) =>
            void run(() => api.setDispatcher(m), () => t('toast.dispatcher', { mode: t(m === 'ai' ? 'header.ai' : 'header.baseline') }))
          }
        />
      </Field>

      <div className="flex gap-1.5 border-l border-line pl-4">
        <button type="button" className="btn gap-1 px-2 uppercase" onClick={toggleLang} title={t('header.language')} aria-label={t('header.language')}>
          <Languages size={14} />
          {lang === 'es' ? 'en' : 'es'}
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
