import { ChevronRight, Send, Trash2, Wrench } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { usePrefs } from '../prefs'
import type { ChatTurn, ToolCall } from '../types'

interface Message extends ChatTurn {
  toolCalls?: ToolCall[]
  provider?: string
  failed?: boolean
}

const EXAMPLES = ['chat.example.1', 'chat.example.2', 'chat.example.3', 'chat.example.4'] as const
const MAX_HISTORY = 12

/** Turns sent as context: successful exchanges only, most recent last. */
export function toHistory(messages: Message[]): ChatTurn[] {
  const turns: ChatTurn[] = []
  messages.forEach((m, i) => {
    // Drop failed replies and the user message that produced them.
    if (m.failed || messages[i + 1]?.failed) return
    turns.push({ role: m.role, content: m.content })
  })
  return turns.slice(-MAX_HISTORY)
}

function ToolCallView({ call }: { call: ToolCall }) {
  const { t } = usePrefs()
  const [open, setOpen] = useState(false)
  return (
    <div className="rounded border border-line bg-panel">
      <button
        type="button"
        className="flex w-full cursor-pointer items-center gap-1.5 px-2 py-1 text-left text-[11px]"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <ChevronRight size={12} className={open ? 'rotate-90' : ''} />
        <Wrench size={11} className="text-muted" />
        <code className="truncate font-semibold">{call.name}</code>
      </button>
      {open && (
        <div className="border-t border-line px-2 py-1 text-[11px]">
          {(
            [
              [t('chat.arguments'), call.arguments],
              [t('chat.result'), call.result],
            ] as const
          ).map(([label, value]) => (
            <div key={label}>
              <div className="text-muted">{label}</div>
              <pre className="max-h-40 overflow-auto font-mono whitespace-pre-wrap">{JSON.stringify(value, null, 2)}</pre>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export function ChatPanel() {
  const { t } = usePrefs()
  const [messages, setMessages] = useState<Message[]>([])
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const listRef = useRef<HTMLDivElement>(null)
  const conversation = useRef(0)

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight })
  }, [messages, busy])

  const send = async (text: string) => {
    const message = text.trim()
    if (!message || busy) return
    const id = conversation.current
    const history = toHistory(messages)
    setMessages((m) => [...m, { role: 'user', content: message }])
    setDraft('')
    setBusy(true)
    let reply: Message
    try {
      const r = await api.chat(message, history)
      reply = { role: 'assistant', content: r.reply, toolCalls: r.toolCalls ?? [], provider: r.provider }
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error)
      reply = { role: 'assistant', content: t('error.generic', { message: detail }), failed: true }
    }
    // The conversation may have been cleared while waiting.
    if (conversation.current !== id) return
    setMessages((m) => [...m, reply])
    setBusy(false)
  }

  const clear = () => {
    conversation.current++
    setMessages([])
    setBusy(false)
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-line px-3 py-1.5">
        <h2 className="text-sm font-bold">{t('chat.title')}</h2>
        <button type="button" className="cursor-pointer text-muted hover:text-ink disabled:opacity-40" onClick={clear} disabled={!messages.length} title={t('chat.clear')} aria-label={t('chat.clear')}>
          <Trash2 size={14} />
        </button>
      </div>
      <div ref={listRef} className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3" aria-live="polite">
        {messages.length === 0 && <p className="text-xs text-muted">{t('chat.intro')}</p>}
        {messages.map((m, i) => (
          <div key={i} className={m.role === 'user' ? 'flex justify-end' : ''}>
            <div
              className={`max-w-[92%] rounded-lg px-2.5 py-1.5 text-xs ${
                m.role === 'user' ? 'bg-accent text-white' : 'bg-panel-2'
              } ${m.failed ? 'border border-critical' : ''}`}
            >
              <p className="break-words whitespace-pre-wrap">{m.content}</p>
              {!!m.toolCalls?.length && (
                <div className="mt-1.5 space-y-1">
                  {m.toolCalls.map((call, j) => (
                    <ToolCallView key={j} call={call} />
                  ))}
                </div>
              )}
              {m.provider && <p className="mt-1 text-[10px] text-muted">{t('chat.provider', { provider: m.provider })}</p>}
            </div>
          </div>
        ))}
        {busy && <p className="animate-pulse text-xs text-muted">{t('chat.thinking')}</p>}
      </div>
      <div className="border-t border-line p-2">
        <div className="mb-1.5 flex flex-wrap gap-1" aria-label={t('chat.examples')}>
          {EXAMPLES.map((key) => (
            <button
              key={key}
              type="button"
              className="cursor-pointer rounded-full border border-line px-2 py-0.5 text-left text-[11px] text-muted hover:border-accent hover:text-ink disabled:opacity-40"
              disabled={busy}
              onClick={() => void send(t(key))}
            >
              {t(key)}
            </button>
          ))}
        </div>
        <form
          className="flex gap-1.5"
          onSubmit={(e) => {
            e.preventDefault()
            void send(draft)
          }}
        >
          <textarea
            className="field flex-1 resize-none"
            rows={2}
            value={draft}
            placeholder={t('chat.placeholder')}
            aria-label={t('chat.placeholder')}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault()
                void send(draft)
              }
            }}
          />
          <button type="submit" className="btn btn-primary" disabled={busy || !draft.trim()} aria-label={t('chat.send')} title={t('chat.send')}>
            <Send size={15} />
          </button>
        </form>
      </div>
    </div>
  )
}
