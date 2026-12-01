import { Bot, Moon, Sun } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../api'
import { formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { DispatcherMode } from '../types'
import { useDashboard } from '../useStore'
import { FeedbackLine, Segmented, useAction } from './ui'

const SPEEDS = [0.5, 1, 2, 5, 10]

export function Header() {
  const { t, lang, theme, toggleLang, toggleTheme } = usePrefs()
  const status = useDashboard((s) => s.status)
  const simTime = useDashboard((s) => s.snapshot?.t ?? null)
  const simSpeed = useDashboard((s) => s.snapshot?.simSpeed ?? null)
  const liveMode = useDashboard((s) => s.snapshot?.kpis.dispatcher ?? null)
  const [dispatcher, setDispatcher] = useState<{ mode: DispatcherMode; available: string[] } | null>(null)
  const { busy, feedback, run } = useAction()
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
  const dot = { online: 'bg-good', connecting: 'bg-warning', offline: 'bg-critical' }[status]

  return (
    <header className="flex flex-wrap items-center gap-x-5 gap-y-1 border-b border-line bg-panel px-3 py-2">
      <div className="flex items-center gap-2">
        <span className="grid size-8 place-items-center rounded bg-accent text-white">
          <Bot size={19} />
        </span>
        <div className="leading-tight">
          <h1 className="text-base font-bold">{t('app.title')}</h1>
          <p className="text-[11px] text-muted">{t('app.subtitle')}</p>
        </div>
      </div>
      <span className="flex items-center gap-1.5 text-xs text-muted" role="status">
        <span className={`size-2.5 rounded-full ${dot}`} />
        {t(`conn.${status}`)}
      </span>
      <div className="flex-1">
        <FeedbackLine feedback={feedback} />
      </div>
      <div className="flex items-center gap-2 text-xs">
        <span className="text-muted">{t('header.simTime')}</span>
        <time className="w-[5.5em] font-mono text-sm font-semibold tabular-nums">
          {simTime === null ? '--:--:--' : formatSimTime(simTime)}
        </time>
      </div>
      <div className="flex items-center gap-2 text-xs">
        <span className="text-muted">{t('header.speed')}</span>
        <Segmented
          label={t('header.speed')}
          value={simSpeed}
          disabled={!online || busy}
          options={SPEEDS.map((v) => ({ value: v, label: `${v}×` }))}
          onChange={(factor) => void run(() => api.setSpeed(factor))}
        />
      </div>
      <div className="flex items-center gap-2 text-xs">
        <span className="text-muted">{t('header.dispatcher')}</span>
        <Segmented<DispatcherMode>
          label={t('header.dispatcher')}
          value={mode}
          disabled={!online || busy}
          options={[
            { value: 'baseline', label: t('header.baseline'), disabled: unavailable('baseline') },
            { value: 'ai', label: t('header.ai'), disabled: unavailable('ai') },
          ]}
          onChange={(m) => void run(() => api.setDispatcher(m))}
        />
      </div>
      <div className="flex gap-1">
        <button type="button" className="btn h-7 w-9 uppercase" onClick={toggleLang} title={t('header.language')} aria-label={t('header.language')}>
          {lang === 'es' ? 'en' : 'es'}
        </button>
        <button
          type="button"
          className="btn h-7 w-9"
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
