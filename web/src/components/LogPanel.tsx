import { ArrowDownLeft, ArrowUpRight, ChevronRight, MessagesSquare, Pause, Play, ScrollText, Search } from 'lucide-react'
import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { api } from '../api'
import { formatSimTime } from '../lib/format'
import { usePrefs } from '../prefs'
import type { FleetEvent, VdaMessage } from '../types'
import { useDashboard } from '../useStore'
import { EmptyState, FilterButton, FilterGroup } from './ui'

const LEVEL_META: Record<FleetEvent['level'], { code: string; color?: string }> = {
  info: { code: 'INFO' },
  warn: { code: 'WARN', color: 'var(--warning)' },
  error: { code: 'ERR', color: 'var(--critical)' },
}

export function EventLog({ onSelectRobot }: { onSelectRobot: (id: string) => void }) {
  const { t } = usePrefs()
  const events = useDashboard((s) => s.events)
  const [level, setLevel] = useState<FleetEvent['level'] | 'all'>('all')
  const shown = level === 'all' ? events : events.filter((e) => e.level === level)

  return (
    <div className="flex h-full flex-col">
      <div className="flex h-7 shrink-0 items-center border-b border-line bg-panel px-2">
        <FilterGroup label={t('dock.events')}>
          {(['all', 'info', 'warn', 'error'] as const).map((l) => (
            <FilterButton
              key={l}
              active={level === l}
              onClick={() => setLevel(l)}
              count={l === 'all' ? events.length : events.filter((e) => e.level === l).length}
            >
              {l === 'all' ? t('events.all') : t(`events.level.${l}`)}
            </FilterButton>
          ))}
        </FilterGroup>
      </div>
      {shown.length === 0 ? (
        <EmptyState icon={<ScrollText size={14} />}>{t('events.empty')}</EmptyState>
      ) : (
        <ul className="min-h-0 flex-1 overflow-auto">
          {shown.map((e) => {
            const meta = LEVEL_META[e.level] ?? LEVEL_META.info
            return (
              <li
                key={`${e.t}|${e.level}|${e.robot}|${e.msg}`}
                className="flex h-6 items-center gap-3 border-b border-line/60 px-3 text-[12px] hover:bg-panel-2/60"
                style={meta.color ? { boxShadow: `inset 2px 0 0 ${meta.color}` } : undefined}
              >
                <time className="font-mono text-[11px] text-muted tabular-nums">{formatSimTime(e.t)}</time>
                <span
                  className="w-10 shrink-0 font-mono text-[10px] font-semibold"
                  style={{ color: meta.color ?? 'var(--muted)' }}
                >
                  {meta.code}
                </span>
                {e.robot ? (
                  <button
                    type="button"
                    className="w-16 shrink-0 cursor-pointer text-left font-mono text-[11px] font-medium text-accent hover:underline"
                    onClick={() => onSelectRobot(e.robot!)}
                  >
                    {e.robot}
                  </button>
                ) : (
                  <span className="w-16 shrink-0 text-[11px] text-muted">{t('events.system')}</span>
                )}
                <span className="min-w-0 truncate text-ink">{e.msg}</span>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}

export function splitTopic(topic: string) {
  const parts = topic.split('/')
  if (parts.length < 5) return { prefix: topic, serial: '', type: '' }
  return { prefix: parts.slice(0, -2).join('/') + '/', serial: parts.at(-2)!, type: parts.at(-1)! }
}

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
  return (
    <li className="border-b border-line/60">
      <button
        type="button"
        className="flex h-6 w-full cursor-pointer items-center gap-3 px-3 text-left text-[11px] hover:bg-panel-2/60"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <ChevronRight size={12} className={`shrink-0 text-muted transition-transform ${open ? 'rotate-90' : ''}`} />
        <time className="font-mono text-[11px] text-muted tabular-nums">{formatSimTime(message.t)}</time>
        <span className="inline-flex w-[108px] shrink-0 items-center gap-1 font-mono text-[11px] text-ink-2" title={message.direction}>
          {inbound ? <ArrowDownLeft size={11} className="text-muted" /> : <ArrowUpRight size={11} className="text-muted" />}
          {message.direction}
        </span>
        {type && <span className="w-[100px] shrink-0 font-mono text-[11px] font-medium text-ink">{type}</span>}
        <code className="min-w-0 truncate font-mono text-[11px]">
          <span className="text-muted">{prefix}</span>
          <span className="font-medium text-ink">{serial}</span>
          {type && <span className="text-muted">/{type}</span>}
        </code>
      </button>
      {open && (
        <pre className="max-h-60 overflow-auto border-t border-line bg-chrome px-8 py-2 font-mono text-[11px] leading-relaxed">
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
      } catch {}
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
  const counts = new Map<string, number>()

  return (
    <div className="flex h-full flex-col">
      <div className="flex h-7 shrink-0 items-center gap-3 border-b border-line bg-panel px-2.5">
        <label className="relative">
          <Search size={11} className="pointer-events-none absolute top-1/2 left-2 -translate-y-1/2 text-muted" />
          <input
            className="field h-5 w-52 pl-6 font-mono text-[11px]"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder={t('vda.filter')}
            aria-label={t('vda.filter')}
          />
        </label>
        <FilterGroup label={t('dock.vda')}>
          <FilterButton active={type === null} onClick={() => setType(null)} count={messages.length}>
            {t('events.all')}
          </FilterButton>
          {[...types].sort().map(([k, n]) => (
            <FilterButton key={k} active={type === k} onClick={() => setType(type === k ? null : k)} count={n}>
              <span className="font-mono">{k}</span>
            </FilterButton>
          ))}
        </FilterGroup>
        <span className="flex-1" />
        <button type="button" className={`tool-btn h-5 ${paused ? 'bg-accent text-white hover:bg-accent hover:text-white' : ''}`} aria-pressed={paused} onClick={() => setPaused(!paused)}>
          {paused ? <Play size={11} /> : <Pause size={11} />}
          {paused ? t('vda.resume') : t('vda.pause')}
        </button>
      </div>
      {shown.length === 0 ? (
        <EmptyState icon={<MessagesSquare size={14} />}>{t('vda.empty')}</EmptyState>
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
