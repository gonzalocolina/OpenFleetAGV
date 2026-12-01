import { AlertTriangle, ChevronRight, Info, OctagonAlert } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../api'
import { formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { FleetEvent, VdaMessage } from '../types'
import { useDashboard } from '../useStore'

const LEVELS = {
  info: { Icon: Info, tone: 'text-muted' },
  warn: { Icon: AlertTriangle, tone: 'text-warning' },
  error: { Icon: OctagonAlert, tone: 'text-critical' },
}

export function EventLog({ onSelectRobot }: { onSelectRobot: (id: string) => void }) {
  const { t } = usePrefs()
  const events = useDashboard((s) => s.events)
  const [level, setLevel] = useState<FleetEvent['level'] | 'all'>('all')
  const shown = level === 'all' ? events : events.filter((e) => e.level === level)

  return (
    <div className="flex h-full flex-col">
      <div className="flex gap-1 px-2 py-1">
        {(['all', 'info', 'warn', 'error'] as const).map((l) => (
          <button
            key={l}
            type="button"
            aria-pressed={level === l}
            className={`btn !py-0 ${level === l ? '!border-accent' : ''}`}
            onClick={() => setLevel(l)}
          >
            {l === 'all' ? t('events.all') : t(`events.level.${l}`)}
          </button>
        ))}
      </div>
      <ul className="min-h-0 flex-1 overflow-auto">
        {shown.map((e) => {
          const { Icon, tone } = LEVELS[e.level] ?? LEVELS.info
          return (
            <li key={`${e.t}|${e.level}|${e.robot}|${e.msg}`} className="flex items-start gap-2 border-b border-line/60 px-2 py-1 text-xs">
              <time className="font-mono text-muted tabular-nums">{formatSimTime(e.t)}</time>
              <Icon size={13} className={`mt-px shrink-0 ${tone}`} aria-label={t(`events.level.${e.level}`)} />
              {e.robot && (
                <button type="button" className="cursor-pointer font-semibold hover:underline" onClick={() => onSelectRobot(e.robot!)}>
                  {e.robot}
                </button>
              )}
              <span className="min-w-0 break-words">{e.msg}</span>
            </li>
          )
        })}
        {shown.length === 0 && <li className="p-3 text-xs text-muted">{t('events.empty')}</li>}
      </ul>
    </div>
  )
}

const messageKey = (m: VdaMessage) => `${m.t}|${m.topic}|${m.direction}|${JSON.stringify(m.payload).slice(0, 120)}`

function VdaRow({ message }: { message: VdaMessage }) {
  const [open, setOpen] = useState(false)
  return (
    <li className="border-b border-line/60">
      <button
        type="button"
        className="flex w-full cursor-pointer items-center gap-2 px-2 py-1 text-left text-xs hover:bg-panel-2"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <ChevronRight size={12} className={`shrink-0 ${open ? 'rotate-90' : ''}`} />
        <time className="font-mono text-muted tabular-nums">{formatSimTime(message.t)}</time>
        <span className="rounded border border-line bg-panel-2 px-1.5 text-[11px]">{message.direction}</span>
        <code className="truncate">{message.topic}</code>
      </button>
      {open && (
        <pre className="max-h-48 overflow-auto bg-panel-2 px-7 py-1 font-mono text-[11px]">
          {JSON.stringify(message.payload, null, 2)}
        </pre>
      )}
    </li>
  )
}

export function VdaLog() {
  const { t } = usePrefs()
  const online = useDashboard((s) => s.status === 'online')
  const [messages, setMessages] = useState<VdaMessage[]>([])
  const [filter, setFilter] = useState('')
  const [paused, setPaused] = useState(false)

  useEffect(() => {
    if (!online || paused) return
    let cancelled = false
    let timer: ReturnType<typeof setTimeout>
    const poll = async () => {
      try {
        const log = await api.vdaLog()
        if (!cancelled) setMessages([...log].sort((a, b) => b.t - a.t))
      } catch {
        // keep showing the last log; the connection banner reports outages
      }
      if (!cancelled) timer = setTimeout(poll, 1500)
    }
    void poll()
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [online, paused])

  const needle = filter.trim().toLowerCase()
  const shown = needle ? messages.filter((m) => m.topic.toLowerCase().includes(needle)) : messages
  // Identical messages need distinct, stable React keys.
  const counts = new Map<string, number>()

  return (
    <div className="flex h-full flex-col">
      <div className="flex gap-1.5 px-2 py-1">
        <input className="field w-64 !py-0" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder={t('vda.filter')} aria-label={t('vda.filter')} />
        <button type="button" className="btn !py-0" aria-pressed={paused} onClick={() => setPaused(!paused)}>
          {paused ? t('vda.resume') : t('vda.pause')}
        </button>
      </div>
      <ul className="min-h-0 flex-1 overflow-auto">
        {shown.map((m) => {
          const key = messageKey(m)
          const n = counts.get(key) ?? 0
          counts.set(key, n + 1)
          return <VdaRow key={`${key}#${n}`} message={m} />
        })}
        {shown.length === 0 && <li className="p-3 text-xs text-muted">{t('vda.empty')}</li>}
      </ul>
    </div>
  )
}
