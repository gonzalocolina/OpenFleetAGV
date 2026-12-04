import { CircleAlert, CircleCheck, X } from 'lucide-react'
import { useCallback, useState, useSyncExternalStore, type ReactNode } from 'react'
import { STATE_COLORS } from '../map/palette'
import { usePrefs } from '../prefs'
import { toastStore } from '../toast'
import type { OrderStatus, Priority, RobotState, SafetyField } from '../types'

export interface TabSpec<Id extends string> {
  id: Id
  label: string
  icon?: ReactNode
  badge?: ReactNode
}

export function Tabs<Id extends string>({
  tabs,
  value,
  onChange,
  end,
}: {
  tabs: TabSpec<Id>[]
  value: Id
  onChange: (id: Id) => void
  end?: ReactNode
}) {
  return (
    <div className="flex h-11 shrink-0 items-center gap-2 border-b border-line px-2">
      <div role="tablist" className="flex min-w-0 flex-1 gap-1">
        {tabs.map((tab) => {
          const active = tab.id === value
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`relative flex h-8 cursor-pointer items-center gap-2 rounded-lg px-3 text-xs font-semibold whitespace-nowrap transition-colors ${
                active ? 'bg-accent-soft text-ink' : 'text-muted hover:bg-panel-2 hover:text-ink'
              }`}
              onClick={() => onChange(tab.id)}
            >
              <span className={active ? 'text-accent' : ''}>{tab.icon}</span>
              {tab.label}
              {tab.badge}
            </button>
          )
        })}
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
  options: { value: V; label: ReactNode; title?: string; disabled?: boolean }[]
  value: V | null
  onChange: (value: V) => void
  disabled?: boolean
}) {
  return (
    <div role="group" aria-label={label} className="flex h-8 items-center gap-0.5 rounded-lg border border-line bg-panel-2 p-0.5">
      {options.map((o) => {
        const active = o.value === value
        return (
          <button
            key={o.value}
            type="button"
            aria-pressed={active}
            title={o.title}
            disabled={disabled || o.disabled}
            className={`flex h-full cursor-pointer items-center gap-1 rounded-md px-2.5 text-xs font-semibold tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
              active ? 'bg-accent text-white shadow-sm' : 'text-muted hover:text-ink'
            }`}
            onClick={() => onChange(o.value)}
          >
            {o.label}
          </button>
        )
      })}
    </div>
  )
}

/** Coloured dot plus text: status is never conveyed by colour alone. */
export function Chip({ color, children, strong }: { color: string; children: ReactNode; strong?: boolean }) {
  return (
    <span
      className="inline-flex h-[22px] items-center gap-1.5 rounded-full border px-2 text-[11px] font-medium whitespace-nowrap text-ink"
      style={{
        background: `color-mix(in srgb, ${color} ${strong ? 22 : 12}%, transparent)`,
        borderColor: `color-mix(in srgb, ${color} 35%, transparent)`,
      }}
    >
      <span className="size-1.5 shrink-0 rounded-full" style={{ background: color }} />
      {children}
    </span>
  )
}

export function StateChip({ state }: { state: RobotState }) {
  const { t } = usePrefs()
  return <Chip color={STATE_COLORS[state]}>{t(`state.${state}`)}</Chip>
}

export const ORDER_COLORS: Record<OrderStatus, string> = {
  pending: '#8b98a9',
  assigned: '#9887ef',
  active: '#338ced',
  done: '#19b83a',
  failed: '#e5484d',
  cancelled: '#e76624',
}

export function OrderStatusChip({ status }: { status: OrderStatus }) {
  const { t } = usePrefs()
  return <Chip color={ORDER_COLORS[status]}>{t(`status.${status}`)}</Chip>
}

export function PriorityLabel({ priority }: { priority: Priority }) {
  const { t } = usePrefs()
  if (priority === 'normal') return <span className="text-muted">{t('priority.normal')}</span>
  const color = priority === 'urgent' ? 'var(--critical)' : 'var(--warning)'
  return (
    <span
      className="inline-flex h-5 items-center rounded px-1.5 text-[10.5px] font-bold tracking-wide uppercase"
      style={{ color, background: `color-mix(in srgb, ${color} 14%, transparent)` }}
    >
      {t(`priority.${priority}`)}
    </span>
  )
}

export const FIELD_TONE: Record<SafetyField, string> = {
  clear: 'var(--good)',
  warning: 'var(--warning)',
  protective: 'var(--critical)',
}

export function severityColor(value: number, warn: number, critical: number) {
  if (value >= critical) return 'var(--critical)'
  if (value >= warn) return 'var(--warning)'
  return 'var(--good)'
}

export function batteryColor(soc: number) {
  if (soc < 0.2) return 'var(--critical)'
  if (soc < 0.4) return 'var(--warning)'
  return 'var(--good)'
}

export function Meter({
  value,
  color,
  label,
  height = 6,
}: {
  value: number
  color: string
  label: string
  height?: number
}) {
  const pct = Math.round(Math.min(1, Math.max(0, value)) * 100)
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
      className="w-full overflow-hidden rounded-full"
      style={{ height, background: `color-mix(in srgb, ${color} 18%, transparent)` }}
    >
      <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${pct}%`, background: color }} />
    </div>
  )
}

/** Circular gauge (0..1) with the value printed in the middle. */
export function Ring({
  value,
  color,
  size = 56,
  stroke = 6,
  label,
  children,
}: {
  value: number
  color: string
  size?: number
  stroke?: number
  label: string
  children?: ReactNode
}) {
  const r = (size - stroke) / 2
  const c = 2 * Math.PI * r
  const k = Math.min(1, Math.max(0, value))
  return (
    <div
      className="relative grid shrink-0 place-items-center"
      style={{ width: size, height: size }}
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(k * 100)}
    >
      <svg width={size} height={size} className="-rotate-90" aria-hidden>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={`color-mix(in srgb, ${color} 18%, transparent)`} strokeWidth={stroke} />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={color}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={`${c * k} ${c}`}
          className="transition-[stroke-dasharray] duration-500"
        />
      </svg>
      <div className="absolute inset-0 grid place-items-center">{children}</div>
    </div>
  )
}

export function EmptyState({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <div className="flex h-full min-h-24 flex-col items-center justify-center gap-2 p-4 text-center text-xs text-muted">
      <span className="grid size-10 place-items-center rounded-full bg-panel-2 text-muted">{icon}</span>
      {children}
    </div>
  )
}

/** Run REST actions; the outcome is reported as a toast. */
export function useAction() {
  const { t } = usePrefs()
  const [busy, setBusy] = useState(false)

  const run = useCallback(
    async <R,>(action: () => Promise<R>, success?: (result: R) => string) => {
      setBusy(true)
      try {
        const result = await action()
        if (success) toastStore.push(true, success(result))
        return true
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error)
        toastStore.push(false, t('error.generic', { message }))
        return false
      } finally {
        setBusy(false)
      }
    },
    [t],
  )

  return { busy, run }
}

export function Toaster() {
  const { t } = usePrefs()
  const toasts = useSyncExternalStore(toastStore.subscribe, toastStore.getState)
  return (
    <div className="pointer-events-none fixed right-4 bottom-4 z-50 flex w-80 flex-col gap-2" role="status" aria-live="polite">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className="toast-in pointer-events-auto flex items-start gap-2.5 rounded-xl border border-line bg-panel px-3 py-2.5 text-xs shadow-2xl"
          style={{ borderLeft: `3px solid ${toast.ok ? 'var(--good)' : 'var(--critical)'}` }}
        >
          {toast.ok ? (
            <CircleCheck size={16} className="mt-px shrink-0 text-good" />
          ) : (
            <CircleAlert size={16} className="mt-px shrink-0 text-critical" />
          )}
          <span className="min-w-0 flex-1 leading-snug break-words">{toast.text}</span>
          <button
            type="button"
            className="cursor-pointer text-muted hover:text-ink"
            aria-label={t('toast.dismiss')}
            onClick={() => toastStore.dismiss(toast.id)}
          >
            <X size={14} />
          </button>
        </div>
      ))}
    </div>
  )
}
