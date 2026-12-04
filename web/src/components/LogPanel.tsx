import { ArrowDownLeft, ArrowUpRight, ChevronRight, CircleAlert, Info, MessagesSquare, OctagonAlert, Pause, Play, ScrollText, Search } from 'lucide-react'
import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { api } from '../api'
import { formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { FleetEvent, VdaMessage } from '../types'
import { useDashboard } from '../useStore'
import { EmptyState } from './ui'

const LEVELS = {
  info: { Icon: Info, color: 'var(--accent)' },
  warn: { Icon: CircleAlert, color: 'var(--warning)' },
  error: { Icon: OctagonAlert, color: 'var(--critical)' },
}

function FilterChip({ active, onClick, children, color }: { active: boolean; onClick: () => void; children: ReactNode; color?: string }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      className={`flex h-7 cursor-pointer items-center gap-1.5 rounded-full border px-3 text-[11px] font-semibold transition-colors ${
        active ? 'border-accent bg-accent-soft text-ink' : 'border-line text-muted hover:text-ink'
      }`}
      onClick={onClick}
    >
      {color && <span className="size-1.5 rounded-full" style={{ background: color }} />}
      {children}
    </button>
  )
}

export function EventLog({ onSelectRobot }: { onSelectRobot: (id: string) => void }) {
  const { t } = usePrefs()
  const events = useDashboard((s) => s.events)
  const [level, setLevel] = useState<FleetEvent['level'] | 'all'>('all')
  const shown = level === 'all' ? events : events.filter((e) => e.level === level)

  return (
    <div className="flex h-full flex-col">
      <div className="flex shrink-0 gap-1.5 px-3 py-2">
        {(['all', 'info', 'warn', 'error'] as const).map((l) => (
          <FilterChip key={l} active={level === l} onClick={() => setLevel(l)} color={l === 'all' ? undefined : LEVELS[l].color}>
            {l === 'all' ? t('events.all') : t(`events.level.${l}`)}
            <span className="badge">{l === 'all' ? events.length : events.filter((e) => e.level === l).length}</span>
          </FilterChip>
        ))}
      </div>
      {shown.length === 0 ? (
        <EmptyState icon={<ScrollText size={18} />}>{t('events.empty')}</EmptyState>
      ) : (
        <ul className="min-h-0 flex-1 overflow-auto">
          {shown.map((e) => {
            const { Icon, color } = LEVELS[e.level] ?? LEVELS.info
            return (
              <li
                key={`${e.t}|${e.level}|${e.robot}|${e.msg}`}
                className="flex items-center gap-3 border-b border-line/70 px-3 py-1.5 text-xs hover:bg-panel-2"
                style={e.level === 'info' ? undefined : { background: `color-mix(in srgb, ${color} 6%, transparent)` }}
              >
                <time className="font-mono text-[11px] text-muted tabular-nums">{formatSimTime(e.t)}</time>
                <Icon size={14} className="shrink-0" style={{ color }} aria-label={t(`events.level.${e.level}`)} />
                {e.robot ? (
                  <button
                    type="button"
                    className="h-5 shrink-0 cursor-pointer rounded-md bg-panel-3 px-1.5 text-[11px] font-semibold hover:bg-accent-soft hover:text-accent"
                    onClick={() => onSelectRobot(e.robot!)}
                  >
                    {e.robot}
                  </button>
                ) : (
                  <span className="h-5 shrink-0 rounded-md px-1.5 text-[11px] font-semibold text-muted">{t('events.system')}</span>
                )}
                <span className="min-w-0 break-words text-ink-2">{e.msg}</span>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

const TOPIC_COLORS: Record<string, string> = {
  order: '#9887ef',
  instantActions: '#e76624',
  state: '#338ced',
  visualization: '#8b98a9',
  connection: '#19b83a',
  factsheet: '#00a888',
}

/** `uagv/v3/<manufacturer>/<serial>/<type>` → parts (anything else is kept whole). */
export function splitTopic(topic: string) {
  const parts = topic.split('/')
  if (parts.length < 5) return { prefix: topic, serial: '', type: '' }
  return { prefix: parts.slice(0, -2).join('/') + '/', serial: parts.at(-2)!, type: parts.at(-1)! }
}

/** Minimal JSON syntax colouring, rendered as React text (never as HTML). */
function JsonView({ value }: { value: unknown }) {
  const text = JSON.stringify(value, null, 2) ?? 'null'
  const re = /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g
  const out: ReactNode[] = []
  let last = 0
  for (let m = re.exec(text); m; m = re.exec(text)) {
    out.push(text.slice(last, m.index))
    const [all, str, colon, lit, num] = m
    if (str && colon) out.push(<span key={m.index} className="text-accent">{str}</span>, colon)
    else if (str) out.push(<span key={m.index} className="text-good">{str}</span>)
    else if (lit) out.push(<span key={m.index} className="text-serious">{lit}</span>)
    else if (num) out.push(<span key={m.index} className="text-warning">{num}</span>)
    else out.push(all)
    last = m.index + all.length
  }
  out.push(text.slice(last))
  return <Fragment>{out}</Fragment>
}

const messageKey = (m: VdaMessage) => `${m.t}|${m.topic}|${m.direction}|${JSON.stringify(m.payload).slice(0, 120)}`

function VdaRow({ message }: { message: VdaMessage }) {
  const [open, setOpen] = useState(false)
  const { prefix, serial, type } = splitTopic(message.topic)
  const inbound = message.direction.startsWith('robot')
  const color = TOPIC_COLORS[type] ?? '#8b98a9'
  return (
    <li className="border-b border-line/70">
      <button
        type="button"
        className="flex w-full cursor-pointer items-center gap-3 px-3 py-1.5 text-left text-xs hover:bg-panel-2"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <ChevronRight size={13} className={`shrink-0 text-muted transition-transform ${open ? 'rotate-90' : ''}`} />
        <time className="font-mono text-[11px] text-muted tabular-nums">{formatSimTime(message.t)}</time>
        <span
          className="inline-flex h-5 w-[104px] shrink-0 items-center gap-1 rounded-md px-1.5 text-[10.5px] font-semibold"
          style={{ color: inbound ? 'var(--good)' : 'var(--accent)', background: `color-mix(in srgb, ${inbound ? 'var(--good)' : 'var(--accent)'} 12%, transparent)` }}
          title={message.direction}
        >
          {inbound ? <ArrowDownLeft size={12} /> : <ArrowUpRight size={12} />}
          {message.direction}
        </span>
        {type && (
          <span className="inline-flex h-5 w-[92px] shrink-0 items-center justify-center rounded-md text-[10.5px] font-semibold" style={{ color, background: `color-mix(in srgb, ${color} 14%, transparent)` }}>
            {type}
          </span>
        )}
        <code className="min-w-0 truncate font-mono text-[11.5px]">
          <span className="text-muted">{prefix}</span>
          <span className="font-semibold">{serial}</span>
          {type && <span className="text-muted">/{type}</span>}
        </code>
      </button>
      {open && (
        <pre className="max-h-64 overflow-auto border-t border-line/70 bg-panel-2 px-10 py-2 font-mono text-[11px] leading-relaxed">
          <JsonView value={message.payload} />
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
  const [type, setType] = useState<string | null>(null)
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

  const types = new Map<string, number>()
  for (const m of messages) {
    const k = splitTopic(m.topic).type
    if (k) types.set(k, (types.get(k) ?? 0) + 1)
  }
  const needle = filter.trim().toLowerCase()
  const shown = messages.filter(
    (m) => (!needle || m.topic.toLowerCase().includes(needle)) && (!type || splitTopic(m.topic).type === type),
  )
  // Identical messages need distinct, stable React keys.
  const counts = new Map<string, number>()

  return (
    <div className="flex h-full flex-col">
      <div className="flex shrink-0 items-center gap-1.5 px-3 py-2">
        <label className="relative">
          <Search size={13} className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-muted" />
          <input className="field h-7 w-56 pl-7" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder={t('vda.filter')} aria-label={t('vda.filter')} />
        </label>
        <FilterChip active={type === null} onClick={() => setType(null)}>
          {t('events.all')}
          <span className="badge">{messages.length}</span>
        </FilterChip>
        {[...types].sort().map(([k, n]) => (
          <FilterChip key={k} active={type === k} onClick={() => setType(type === k ? null : k)} color={TOPIC_COLORS[k] ?? '#8b98a9'}>
            {k}
            <span className="badge">{n}</span>
          </FilterChip>
        ))}
        <span className="flex-1" />
        <button type="button" className={`btn h-7 ${paused ? 'btn-primary' : ''}`} aria-pressed={paused} onClick={() => setPaused(!paused)}>
          {paused ? <Play size={13} /> : <Pause size={13} />}
          {paused ? t('vda.resume') : t('vda.pause')}
        </button>
      </div>
      {shown.length === 0 ? (
        <EmptyState icon={<MessagesSquare size={18} />}>{t('vda.empty')}</EmptyState>
      ) : (
        <ul className="min-h-0 flex-1 overflow-auto">
          {shown.map((m) => {
            const key = messageKey(m)
            const n = counts.get(key) ?? 0
            counts.set(key, n + 1)
            return <VdaRow key={`${key}#${n}`} message={m} />
          })}
        </ul>
      )}
    </div>
  )
}
