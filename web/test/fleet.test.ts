import { describe, expect, it } from 'vitest'
import { sortRobots } from '../src/components/FleetTable'
import { speedOptions } from '../src/components/Header'
import { duration } from '../src/components/KpiBar'
import { fieldStatus } from '../src/lib/safety'
import { minimapBox } from '../src/map/draw'
import { centerOn, fitView } from '../src/map/transform'
import type { Layout, RobotState, RobotView, SafetyField } from '../src/types'

function robot(id: string, over: { state?: RobotState; field?: SafetyField; soc?: number; risk?: number; locError?: number | null } = {}): RobotView {
  return {
    id,
    kind: 'pallet',
    manufacturer: 'x',
    serialNumber: id,
    pose: { x: 0, y: 0, theta: 0 },
    truePose: null,
    velocity: { v: 0, w: 0 },
    footprint: { length: 1.8, width: 0.8 },
    state: over.state ?? 'IDLE',
    orderId: null,
    path: [],
    battery: { soc: over.soc ?? 0.5, charging: false, voltage: null, minutesToEmpty: null, chargeRecommended: false },
    health: { failureRisk: over.risk ?? 0, component: null, anomaly: 0 },
    safety: { field: over.field ?? 'clear', speedLimit: null, nearestHuman: null },
    localization: { error: over.locError === undefined ? 0.01 : over.locError, confidence: null },
    load: null,
    detections: [],
    scan: [],
  }
}

describe('safety field status', () => {
  it('only treats an occupied protective field as a stop while the robot is trying to move', () => {
    expect(fieldStatus(robot('a', { state: 'MOVING', field: 'protective' }))).toBe('protective')
    expect(fieldStatus(robot('a', { state: 'DOCKING', field: 'protective' }))).toBe('protective')
    expect(fieldStatus(robot('a', { state: 'CHARGING', field: 'protective' }))).toBe('standby')
    expect(fieldStatus(robot('a', { state: 'IDLE', field: 'protective' }))).toBe('standby')
    expect(fieldStatus(robot('a', { state: 'CHARGING', field: 'warning' }))).toBe('warning')
  })
})

describe('fleet table sorting', () => {
  const fleet = [
    robot('AMR-01', { soc: 0.8, risk: 0.1 }),
    robot('AMR-02', { soc: 0.2, risk: 0.6, locError: null }),
    robot('AMR-03', { soc: 0.5, risk: 0.1, state: 'MOVING', field: 'protective' }),
  ]
  const ids = (rs: RobotView[]) => rs.map((r) => r.id)

  it('keeps the fleet order without a sort', () => {
    expect(sortRobots(fleet, null)).toBe(fleet)
  })

  it('sorts both ways and breaks ties by id', () => {
    expect(ids(sortRobots(fleet, { column: 'battery', desc: false }))).toEqual(['AMR-02', 'AMR-03', 'AMR-01'])
    expect(ids(sortRobots(fleet, { column: 'risk', desc: true }))).toEqual(['AMR-02', 'AMR-01', 'AMR-03'])
  })

  it('puts missing values last in either direction', () => {
    expect(ids(sortRobots(fleet, { column: 'locError', desc: true })).at(-1)).toBe('AMR-02')
    expect(ids(sortRobots(fleet, { column: 'locError', desc: false })).at(-1)).toBe('AMR-02')
  })

  it('ranks an active protective stop first', () => {
    expect(ids(sortRobots(fleet, { column: 'safety', desc: true }))[0]).toBe('AMR-03')
  })
})

describe('KPI durations', () => {
  it('prints one figure with a unit', () => {
    expect(duration(45)).toEqual(['45', 's'])
    expect(duration(219)).toEqual(['3:39', 'min'])
    expect(duration(3900)).toEqual(['1:05', 'h'])
    expect(duration(Number.NaN)).toEqual(['–', ''])
  })
})

describe('speed selector', () => {
  it('adds a speed set elsewhere as an extra option', () => {
    expect(speedOptions(2)).toEqual([0.5, 1, 2, 5, 10])
    expect(speedOptions(3)).toEqual([0.5, 1, 2, 3, 5, 10])
    expect(speedOptions(null)).toEqual([0.5, 1, 2, 5, 10])
  })
})

describe('minimapBox', () => {
  const hall = { width: 60, height: 40 } as Layout
  const canvas = { width: 900, height: 600 }

  it('stays hidden while the whole hall is in view', () => {
    expect(minimapBox(hall, fitView(hall, canvas, 14), canvas)).toBeNull()
  })

  it('appears bottom-left once zoomed in, keeping the hall proportions', () => {
    const mini = minimapBox(hall, centerOn(40, canvas, 30, 20), canvas)
    expect(mini).not.toBeNull()
    const [x, y, w, h] = mini!.box
    expect(x).toBeGreaterThan(0)
    expect(y + h).toBeLessThan(canvas.height)
    expect(w / h).toBeCloseTo(60 / 40)
    expect(w).toBeCloseTo(60 * mini!.k)
  })
})
