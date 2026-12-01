import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { STATE_COLORS } from '../map/palette'
import { usePrefs } from '../prefs'
import type { OrderStatus, Priority, RobotState, SafetyField } from '../types'

export function Tabs<Id extends string>({
  tabs,
  value,
  onChange,
  end,
}: {
  tabs: { id: Id; label: string }[]
  value: Id
  onChange: (id: Id) => void
  end?: ReactNode
}) {
  return (
    <div className="flex items-center border-b border-line">
      <div role="tablist" className="flex min-w-0 flex-1">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={tab.id === value}
            className={`-mb-px cursor-pointer truncate border-b-2 px-3 py-1.5 text-xs font-semibold ${
              tab.id === value ? 'border-accent text-ink' : 'border-transparent text-muted hover:text-ink'
            }`}
            onClick={() => onChange(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      {end}
    </div>
  )
}

export function Segmented<V extends string | number>({
  label,
  options,
  value,
  onChange,
  disabled,
}: {
  label: string
  options: { value: V; label: string; disabled?: boolean }[]
  value: V | null
  onChange: (value: V) => void
  disabled?: boolean
}) {
  return (
    <div role="group" aria-label={label} className="flex overflow-hidden rounded border border-line">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          disabled={disabled || o.disabled}
          className={`cursor-pointer px-2 py-1 text-xs font-medium tabular-nums disabled:cursor-not-allowed disabled:opacity-45 ${
            o.value === value ? 'bg-accent text-white' : 'bg-panel-2 text-muted hover:text-ink'
          }`}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** Coloured dot plus text: status is never conveyed by colour alone. */
export function Chip({ color, children }: { color: string; children: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-panel-2 px-2 py-px text-[11px] font-medium whitespace-nowrap">
      <span className="size-2 rounded-full" style={{ background: color }} />
      {children}
    </span>
  )
}

export function StateChip({ state }: { state: RobotState }) {
  const { t } = usePrefs()
  return <Chip color={STATE_COLORS[state]}>{t(`state.${state}`)}</Chip>
}

const ORDER_COLORS: Record<OrderStatus, string> = {
  pending: '#8b98a9',
  assigned: '#9887ef',
  active: '#338ced',
  done: '#0aac23',
  failed: '#dc3c3d',
  cancelled: '#e76624',
}

export function OrderStatusChip({ status }: { status: OrderStatus }) {
  const { t } = usePrefs()
  return <Chip color={ORDER_COLORS[status]}>{t(`status.${status}`)}</Chip>
}

export function PriorityLabel({ priority }: { priority: Priority }) {
  const { t } = usePrefs()
  const tone = { normal: 'text-muted', high: 'font-semibold', urgent: 'font-bold text-critical' }[priority]
  return <span className={tone}>{t(`priority.${priority}`)}</span>
}

export const FIELD_TONE: Record<SafetyField, string> = {
  clear: 'var(--color-good)',
  warning: 'var(--color-warning)',
  protective: 'var(--color-critical)',
}

export function severityColor(value: number, warn: number, critical: number) {
  if (value >= critical) return 'var(--color-critical)'
  if (value >= warn) return 'var(--color-warning)'
  return 'var(--color-good)'
}

export function batteryColor(soc: number) {
  if (soc < 0.2) return 'var(--color-critical)'
  if (soc < 0.4) return 'var(--color-warning)'
  return 'var(--color-good)'
}

export function Meter({ value, color, label }: { value: number; color: string; label: string }) {
  const pct = Math.round(Math.min(1, Math.max(0, value)) * 100)
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
      className="h-1.5 w-full overflow-hidden rounded-full"
      style={{ background: `color-mix(in srgb, ${color} 22%, transparent)` }}
    >
      <div className="h-full rounded-full" style={{ width: `${pct}%`, background: color }} />
    </div>
  )
}

export interface Feedback {
  ok: boolean
  text: string
}

/** Run REST actions and keep a short-lived success/error message. */
export function useAction() {
  const { t } = usePrefs()
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState<Feedback | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)

  useEffect(() => () => clearTimeout(timer.current), [])

  const run = useCallback(
    async <R,>(action: () => Promise<R>, success?: (result: R) => string) => {
      setBusy(true)
      clearTimeout(timer.current)
      setFeedback(null)
      try {
        const result = await action()
        if (success) setFeedback({ ok: true, text: success(result) })
        return true
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error)
        setFeedback({ ok: false, text: t('error.generic', { message }) })
        return false
      } finally {
        setBusy(false)
        timer.current = setTimeout(() => setFeedback(null), 5000)
      }
    },
    [t],
  )

  return { busy, feedback, run }
}

export function FeedbackLine({ feedback }: { feedback: Feedback | null }) {
  return (
    <p
      role="status"
      className={`text-xs empty:hidden ${feedback?.ok ? 'text-muted' : 'font-medium text-critical'}`}
    >
      {feedback?.text}
    </p>
  )
}
