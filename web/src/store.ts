// Dashboard state fed by the WebSocket. The reducer is pure (unit tested);
// the tiny external store below makes it usable with useSyncExternalStore.
import type { FleetEvent, Kpis, Snapshot } from './types'

export type ConnectionStatus = 'connecting' | 'online' | 'offline'

export interface KpiSample {
  t: number
  kpis: Kpis
}

export interface DashboardState {
  status: ConnectionStatus
  snapshot: Snapshot | null
  history: KpiSample[]
  events: FleetEvent[] // newest first
}

export type Action =
  | { type: 'snapshot'; snapshot: Snapshot }
  | { type: 'status'; status: ConnectionStatus }

export const HISTORY_LENGTH = 120
export const HISTORY_PERIOD = 2 // simulation seconds between KPI samples
export const MAX_EVENTS = 300

export const initialState: DashboardState = {
  status: 'connecting',
  snapshot: null,
  history: [],
  events: [],
}

const eventKey = (e: FleetEvent) => `${e.t}|${e.level}|${e.robot ?? ''}|${e.msg}`

/** Merge the events of a snapshot into the log, dropping repeats. Returns `log` if nothing is new. */
export function mergeEvents(log: FleetEvent[], incoming: FleetEvent[]): FleetEvent[] {
  const seen = new Set(log.map(eventKey))
  const fresh = incoming.filter((e) => {
    const key = eventKey(e)
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
  if (fresh.length === 0) return log
  return [...fresh, ...log].sort((a, b) => b.t - a.t).slice(0, MAX_EVENTS)
}

export function pushSample(history: KpiSample[], t: number, kpis: Kpis): KpiSample[] {
  const last = history.at(-1)
  if (last && t - last.t < HISTORY_PERIOD) return history
  return [...history, { t, kpis }].slice(-HISTORY_LENGTH)
}

export function reducer(state: DashboardState, action: Action): DashboardState {
  switch (action.type) {
    case 'status':
      return action.status === state.status ? state : { ...state, status: action.status }
    case 'snapshot': {
      const { snapshot } = action
      // The simulation clock going backwards means the backend restarted.
      const restarted = state.snapshot !== null && snapshot.t < state.snapshot.t - 1
      return {
        status: 'online',
        snapshot,
        history: pushSample(restarted ? [] : state.history, snapshot.t, snapshot.kpis),
        events: mergeEvents(restarted ? [] : state.events, snapshot.events ?? []),
      }
    }
  }
}

export function isSnapshot(value: unknown): value is Snapshot {
  if (typeof value !== 'object' || value === null) return false
  const v = value as Partial<Snapshot>
  return (
    v.type === 'snapshot' &&
    typeof v.t === 'number' &&
    typeof v.kpis === 'object' &&
    v.kpis !== null &&
    [v.robots, v.humans, v.forklifts, v.loads, v.orders].every(Array.isArray)
  )
}

let current = initialState
const listeners = new Set<() => void>()

export const store = {
  getState: () => current,
  subscribe: (listener: () => void) => {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  },
  dispatch: (action: Action) => {
    const next = reducer(current, action)
    if (next === current) return
    current = next
    listeners.forEach((l) => l())
  },
}
