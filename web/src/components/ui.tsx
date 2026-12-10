import { CircleAlert, CircleCheck, X } from 'lucide-react'
import { useCallback, useState, useSyncExternalStore, type ReactNode } from 'react'
import { fieldStatus, type FieldStatus } from '../lib/safety'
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
    <div className="flex h-9 shrink-0 items-stretch gap-2 border-b border-line pr-2">
      <div role="tablist" className="flex min-w-0 flex-1">
        {tabs.map((tab) => {
          const active = tab.id === value
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`relative flex cursor-pointer items-center gap-2 border-r border-line px-3.5 text-xs font-medium whitespace-nowrap transition-colors ${
                active ? 'bg-panel text-ink' : 'bg-bg text-muted hover:text-ink'
              }`}
              onClick={() => onChange(tab.id)}
            >
              {active && <span className="absolute inset-x-0 top-0 h-0.5 bg-accent" />}
              <span className={active ? 'text-ink-2' : ''}>{tab.icon}</span>
              {tab.label}
              {tab.badge}
            </button>
          )
        })}
      </div>
      <div className="flex items-center">{end}</div>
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
    <div role="group" aria-label={label} className="flex h-7 items-stretch divide-x divide-line-strong rounded-[2px] border border-line-strong bg-panel-2">
      {options.map((o) => {
        const active = o.value === value
        return (
          <button
            key={o.value}
            type="button"
            aria-pressed={active}
            title={o.title}
            disabled={disabled || o.disabled}
            className={`flex flex-1 cursor-pointer items-center justify-center gap-1 px-2.5 text-xs font-medium tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              active ? 'bg-accent text-white' : 'text-ink-2 hover:bg-panel-3 hover:text-ink'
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

/** A row of toggle buttons that filter a list, each with its item count. */
export function FilterButton({
  active,
  onClick,
  children,
  count,
  color,
}: {
  active: boolean
  onClick: () => void
  children: ReactNode
  count?: number
  color?: string
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      className={`flex h-6 cursor-pointer items-center gap-1.5 px-2.5 text-[11px] font-medium transition-colors ${
        active ? 'bg-panel-3 text-ink shadow-[inset_0_-2px_0_var(--accent)]' : 'text-muted hover:bg-panel-2 hover:text-ink'
      }`}
      onClick={onClick}
    >
      {color && <span className="size-2" style={{ background: color }} />}
      {children}
      {count !== undefined && <span className="count">{count}</span>}
    </button>
  )
}

export function FilterGroup({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div role="group" aria-label={label} className="flex items-stretch divide-x divide-line border border-line">
      {children}
    </div>
  )
}

/**
 * Status indicator: a square swatch plus text, so status is never conveyed by colour alone.
 * `strong` fills the tag for conditions that need an operator's attention.
 */
export function Chip({ color, children, strong }: { color: string; children: ReactNode; strong?: boolean }) {
  if (strong) {
    return (
      <span
        className="inline-flex h-[18px] items-center gap-1.5 rounded-[2px] px-1.5 text-[11px] font-semibold tracking-normal whitespace-nowrap text-white normal-case"
        style={{ background: color }}
      >
        {children}
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-normal tracking-normal whitespace-nowrap text-ink normal-case">
      <span className="size-2 shrink-0" style={{ background: color }} />
      {children}
    </span>
  )
}

export function StateChip({ state }: { state: RobotState }) {
  const { t } = usePrefs()
  return (
    <Chip color={STATE_COLORS[state]} strong={state === 'ERROR'}>
      {t(`state.${state}`)}
    </Chip>
  )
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
  return (
    <Chip color={ORDER_COLORS[status]} strong={status === 'failed'}>
      {t(`status.${status}`)}
    </Chip>
  )
}

export function PriorityLabel({ priority }: { priority: Priority }) {
  const { t } = usePrefs()
  if (priority === 'normal') return <span className="text-muted">{t('priority.normal')}</span>
  const color = priority === 'urgent' ? 'var(--critical)' : 'var(--warning)'
  return (
    <span className="text-[10.5px] font-semibold tracking-[0.06em] uppercase" style={{ color }}>
      {t(`priority.${priority}`)}
    </span>
  )
}

/** Safety field of a robot; a protective stop is only filled red while the robot is trying to move. */
/**
 * Shows `render(current)` in a box as wide as the widest of `options`: every option is laid out
 * in the same grid cell and all but the current one are hidden. Table columns then keep their
 * width while values change, instead of shifting the whole table each time a longer label appears.
 */
export function Widest<K extends string>({
  options,
  current,
  render,
}: {
  options: readonly K[]
  current: K
  render: (option: K) => ReactNode
}) {
  return (
    <span className="inline-grid">
      {options.map((o) => (
        <span key={o} className={`col-start-1 row-start-1 ${o === current ? '' : 'invisible'}`}>
          {render(o)}
        </span>
      ))}
    </span>
  )
}

export const ROBOT_STATES = Object.keys(STATE_COLORS) as RobotState[]
export const FIELD_STATUSES: readonly FieldStatus[] = ['clear', 'standby', 'warning', 'protective']
export const ORDER_STATUSES = Object.keys(ORDER_COLORS) as OrderStatus[]

export function FieldChip({ robot }: { robot: { state: RobotState; safety: { field: SafetyField } } }) {
  return <FieldStatusChip status={fieldStatus(robot)} />
}

export function FieldStatusChip({ status }: { status: FieldStatus }) {
  const { t } = usePrefs()
  return (
    <span title={status === 'standby' ? t('robot.field.standby.hint') : undefined}>
      <Chip color={FIELD_TONE[status]} strong={status === 'protective'}>
        {t(`robot.field.${status}`)}
      </Chip>
    </span>
  )
}

export const FIELD_TONE: Record<FieldStatus, string> = {
  clear: 'var(--good)',
  warning: 'var(--warning)',
  protective: 'var(--critical)',
  standby: 'var(--muted)',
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
  height = 4,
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
      className="w-full overflow-hidden bg-panel-3"
      style={{ height }}
    >
      <div className="h-full transition-[width] duration-500" style={{ width: `${pct}%`, background: color }} />
    </div>
  )
}

export function EmptyState({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <div className="flex h-full min-h-24 items-center justify-center gap-2 p-4 text-center text-xs text-muted">
      {icon}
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
          className="toast-in pointer-events-auto flex items-start gap-2.5 border border-line-strong bg-panel-2 px-3 py-2.5 text-xs shadow-[0_6px_20px_rgba(0,0,0,0.35)]"
          style={{ borderLeft: `3px solid ${toast.ok ? 'var(--good)' : 'var(--critical)'}` }}
        >
          {toast.ok ? (
            <CircleCheck size={15} className="mt-px shrink-0 text-good" />
          ) : (
            <CircleAlert size={15} className="mt-px shrink-0 text-critical" />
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
