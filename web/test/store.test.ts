import { describe, expect, it } from 'vitest'
import { HISTORY_LENGTH, initialState, isSnapshot, MAX_EVENTS, mergeEvents, reducer } from '../src/store'
import type { FleetEvent, Snapshot } from '../src/types'

function snapshot(t: number, events: FleetEvent[] = []): Snapshot {
  return {
    type: 'snapshot',
    t,
    simSpeed: 1,
    robots: [],
    humans: [],
    forklifts: [],
    loads: [],
    orders: [],
    kpis: {
      throughputPerHour: t,
      completed: 0,
      pending: 0,
      meanLeadTime: 0,
      p95LeadTime: 0,
      utilization: 0,
      emptyTravelRatio: 0,
      protectiveStops: 0,
      collisions: 0,
      meanLocalizationError: 0,
      dispatcher: 'ai',
    },
    events,
  }
}

const event = (t: number, msg = 'x'): FleetEvent => ({ t, level: 'info', robot: null, msg })
const feed = (...snapshots: Snapshot[]) =>
  snapshots.reduce((state, s) => reducer(state, { type: 'snapshot', snapshot: s }), initialState)

describe('snapshot reducer', () => {
  it('goes online and keeps the latest snapshot', () => {
    const state = feed(snapshot(1), snapshot(2))
    expect(state.status).toBe('online')
    expect(state.snapshot?.t).toBe(2)
  })

  it('samples KPI history by simulation time and bounds it', () => {
    expect(feed(snapshot(0), snapshot(0.5), snapshot(1), snapshot(2.1)).history.map((s) => s.t)).toEqual([0, 2.1])
    const many = feed(...Array.from({ length: HISTORY_LENGTH + 20 }, (_, i) => snapshot(i * 2)))
    expect(many.history).toHaveLength(HISTORY_LENGTH)
    expect(many.history.at(-1)?.t).toBe((HISTORY_LENGTH + 19) * 2)
  })

  it('accumulates events once, newest first', () => {
    const state = feed(snapshot(5, [event(1, 'a')]), snapshot(6, [event(1, 'a'), event(6, 'b')]))
    expect(state.events.map((e) => e.msg)).toEqual(['b', 'a'])
    expect(mergeEvents(state.events, [event(1, 'a')])).toBe(state.events)
    const flood = Array.from({ length: MAX_EVENTS + 5 }, (_, i) => event(i, `${i}`))
    expect(mergeEvents([], flood)).toHaveLength(MAX_EVENTS)
  })

  it('resets history and events when the simulation restarts', () => {
    const state = feed(snapshot(100, [event(100, 'old')]), snapshot(1, [event(1, 'new')]))
    expect(state.history.map((s) => s.t)).toEqual([1])
    expect(state.events.map((e) => e.msg)).toEqual(['new'])
  })

  it('keeps the data when the connection drops', () => {
    const offline = reducer(feed(snapshot(3)), { type: 'status', status: 'offline' })
    expect(offline.status).toBe('offline')
    expect(offline.snapshot?.t).toBe(3)
  })

  it('rejects messages that are not snapshots', () => {
    expect(isSnapshot(snapshot(1))).toBe(true)
    expect(isSnapshot({ type: 'snapshot', t: 1 })).toBe(false)
    expect(isSnapshot(null)).toBe(false)
  })
})
