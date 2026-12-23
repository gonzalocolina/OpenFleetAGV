import { X } from 'lucide-react'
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

/** 28px docked text tab strip on --chrome with sharp 2px bottom indicator. */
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
    <div className="flex h-7 shrink-0 items-stretch gap-2 border-b border-line bg-chrome px-2">
      <div role="tablist" className="flex min-w-0 flex-1 items-stretch gap-1">
        {tabs.map((tab) => {
          const active = tab.id === value
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`relative flex cursor-pointer items-center gap-1.5 px-2 text-[12px] leading-4 font-medium whitespace-nowrap transition-colors ${
                active ? 'text-ink' : 'text-muted hover:text-ink-2'
              }`}
              onClick={() => onChange(tab.id)}
            >
              {active && <span className="absolute inset-x-1 bottom-0 h-[2px] bg-ink" />}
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

/** Flat text-tab selector with sharp 2px bottom rule — zero segmented pills. */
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
  compact?: boolean
}) {
  return (
    <div role="group" aria-label={label} className="inline-flex h-6 items-stretch gap-0.5">
      {options.map((o) => {
        const active = o.value === value
        return (
          <button
            key={o.value}
            type="button"
            aria-pressed={active}
            title={o.title}
            disabled={disabled || o.disabled}
            className={`relative flex cursor-pointer items-center justify-center px-1.5 text-[11px] leading-none font-medium tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-35 ${
              active ? 'text-ink' : 'text-muted hover:text-ink-2'
            }`}
            onClick={() => onChange(o.value)}
          >
            {o.label}
            {active && <span className="absolute inset-x-1 bottom-0 h-[2px] bg-ink" />}
          </button>
        )
      })}
    </div>
  )
}

/** Text-tab list filter with sharp 2px bottom rule and muted count. */
export function FilterButton({
  active,
  onClick,
  children,
  count,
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
      className={`relative flex h-6 cursor-pointer items-center gap-1.5 px-2 text-[11px] leading-[14px] font-medium transition-colors ${
        active ? 'text-ink' : 'text-muted hover:text-ink-2'
      }`}
      onClick={onClick}
    >
      {children}
      {count !== undefined && <span className="font-normal text-muted tabular-nums">{count}</span>}
      {active && <span className="absolute inset-x-1 bottom-0 h-[2px] bg-ink" />}
    </button>
  )
}

export function FilterGroup({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div role="group" aria-label={label} className="inline-flex items-stretch gap-1">
      {children}
    </div>
  )
}

/**
 * ISA-101 text-only status indicator (zero dots, zero pill boxes).
 * Nominal states render in neutral ink; abnormal states carry semantic color;
 * critical alerts (`strong`) use --alarm-bg with 0 radius.
 */
export function Chip({ color, children, strong }: { color?: string; children: ReactNode; strong?: boolean }) {
  if (strong) {
    return (
      <span
        className="inline-flex items-center bg-alarm-bg px-1.5 py-px text-[11px] leading-[14px] font-semibold whitespace-nowrap"
        style={{ color: color ?? 'var(--critical)' }}
      >
        {children}
      </span>
    )
  }
  return (
    <span className="inline-flex items-center text-[12px] leading-4 whitespace-nowrap" style={color ? { color, fontWeight: 500 } : undefined}>
      {children}
    </span>
  )
}

/** ISA-101 text colors for robot states: gray/ink is normal, color only for charging or abnormal. */
export function stateTextColor(state: RobotState): string | undefined {
  if (state === 'ERROR') return 'var(--critical)'
  if (state === 'MAINTENANCE') return 'var(--critical)'
  if (state === 'WAITING' || state === 'PAUSED') return 'var(--warning)'
  if (state === 'CHARGING') return 'var(--good)'
  if (state === 'IDLE') return 'var(--muted)'
  return undefined
}

export function StateChip({ state }: { state: RobotState }) {
  const { t } = usePrefs()
  return (
    <Chip color={stateTextColor(state)} strong={state === 'ERROR'}>
      {t(`state.${state}`)}
    </Chip>
  )
}

export const ORDER_COLORS: Record<OrderStatus, string> = {
  pending: 'var(--muted)',
  assigned: 'var(--ink-2)',
  active: 'var(--ink)',
  done: 'var(--muted)',
  failed: 'var(--critical)',
  cancelled: 'var(--warning)',
}

export function OrderStatusChip({ status }: { status: OrderStatus }) {
  const { t } = usePrefs()
  const color =
    status === 'failed'
      ? 'var(--critical)'
      : status === 'cancelled'
        ? 'var(--warning)'
        : status === 'pending' || status === 'done'
          ? 'var(--muted)'
          : undefined
  return (
    <Chip color={color} strong={status === 'failed'}>
      {t(`status.${status}`)}
    </Chip>
  )
}

export function PriorityLabel({ priority }: { priority: Priority }) {
  const { t } = usePrefs()
  if (priority === 'normal') return <span className="text-[12px] text-muted">{t('priority.normal')}</span>
  const color = priority === 'urgent' ? 'var(--critical)' : 'var(--warning)'
  return (
    <span className="text-[11px] font-semibold uppercase" style={{ color }}>
      {t(`priority.${priority}`)}
    </span>
  )
}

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
  const color =
    status === 'protective'
      ? 'var(--critical)'
      : status === 'warning'
        ? 'var(--warning)'
        : status === 'standby'
          ? 'var(--muted)'
          : 'var(--ink-2)'
  return (
    <span title={status === 'standby' ? t('robot.field.standby.hint') : undefined}>
      <Chip color={color} strong={status === 'protective'}>
        {t(`robot.field.${status}`)}
      </Chip>
    </span>
  )
}

export const FIELD_TONE: Record<FieldStatus, string> = {
  clear: 'var(--ink-2)',
  warning: 'var(--warning)',
  protective: 'var(--critical)',
  standby: 'var(--muted)',
}

export function severityColor(value: number, warn: number, critical: number) {
  if (value >= critical) return 'var(--critical)'
  if (value >= warn) return 'var(--warning)'
  return 'var(--ink-2)'
}

/** ISA-101 battery bar tone: neutral --ink-2 when nominal; warning/critical only below thresholds. */
export function batteryColor(soc: number, charging = false) {
  if (soc < 0.2) return 'var(--critical)'
  if (soc < 0.4) return 'var(--warning)'
  if (charging) return 'var(--good)'
  return 'var(--ink-2)'
}

/** Square-ended 2px instrument bar (0 radius, --line track). */
export function Meter({
  value,
  color = 'var(--ink-2)',
  label,
  height = 2,
}: {
  value: number
  color?: string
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
      className="w-full overflow-hidden bg-line"
      style={{ height }}
    >
      <div className="h-full transition-[width] duration-300" style={{ width: `${pct}%`, background: color }} />
    </div>
  )
}

export function EmptyState({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <div className="flex h-full min-h-24 items-center justify-center gap-2 p-4 text-center text-[12px] text-muted">
      {icon}
      {children}
    </div>
  )
}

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
    <div className="pointer-events-none fixed right-3 bottom-3 z-50 flex w-80 flex-col gap-1.5" role="status" aria-live="polite">
      {toasts.map((toast) => (
        <div
          key={toast.id}
          className="toast-in pointer-events-auto flex items-start gap-2 border border-line-strong bg-panel px-3 py-2 text-[12px]"
          style={{ borderLeft: `2px solid ${toast.ok ? 'var(--accent)' : 'var(--critical)'}` }}
        >
          <span className="min-w-0 flex-1 leading-snug break-words text-ink">{toast.text}</span>
          <button
            type="button"
            className="cursor-pointer text-muted hover:text-ink"
            aria-label={t('toast.dismiss')}
            onClick={() => toastStore.dismiss(toast.id)}
          >
            <X size={13} />
          </button>
        </div>
      ))}
    </div>
  )
}
