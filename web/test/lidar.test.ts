import { describe, expect, it } from 'vitest'
import { analyzeLidar, formatBearing, safetyFieldBoxes, worldToRobotFrame } from '../src/lib/lidar'
import type { RobotView } from '../src/types'

function makeRobot(overrides: Partial<RobotView> = {}): RobotView {
  return {
    id: 'AMR-01',
    kind: 'pallet',
    manufacturer: 'OpenFleet',
    serialNumber: 'AMR-01',
    pose: { x: 10, y: 5, theta: 0 },
    truePose: null,
    velocity: { v: 0.5, w: 0 },
    footprint: { length: 1.8, width: 0.8 },
    state: 'MOVING',
    orderId: null,
    path: [],
    battery: { soc: 0.8, charging: false, voltage: 48, minutesToEmpty: 120, chargeRecommended: false },
    health: { failureRisk: 0.02, component: null, anomaly: 0.01 },
    safety: { field: 'clear', speedLimit: 1.2, nearestHuman: null, protectiveLength: 0.5, warningLength: 1.8 },
    localization: { error: 0.02, confidence: 0.98 },
    load: null,
    detections: [],
    scan: [],
    scanUnmapped: [],
    ...overrides,
  }
}

describe('analyzeLidar', () => {
  it('returns empty summary for an empty scan', () => {
    const res = analyzeLidar(makeRobot())
    expect(res.total).toBe(0)
    expect(res.closest).toBeNull()
    expect(res.protectiveCount).toBe(0)
    expect(res.warningCount).toBe(0)
    expect(res.dynamicCount).toBe(0)
    expect(res.maxRange).toBe(0)
  })

  it('transforms world coordinates into robot ego frame accounting for heading', () => {
    // Robot at (10, 5) facing North (theta = +pi/2)
    // Point at (10, 8) is 3 m straight ahead (+x = 3, y = 0)
    // Point at (8, 5) is 2 m to the left (x = 0, +y = 2)
    const r = makeRobot({
      pose: { x: 10, y: 5, theta: Math.PI / 2 },
      scan: [
        [10, 8],
        [8, 5],
      ],
    })
    const res = analyzeLidar(r)
    expect(res.points[0].x).toBeCloseTo(3, 5)
    expect(res.points[0].y).toBeCloseTo(0, 5)
    expect(res.points[0].range).toBeCloseTo(3, 5)
    expect(res.points[0].angle).toBeCloseTo(0, 5)

    expect(res.points[1].x).toBeCloseTo(0, 5)
    expect(res.points[1].y).toBeCloseTo(2, 5)
    expect(res.points[1].range).toBeCloseTo(2, 5)
    expect(res.points[1].angle).toBeCloseTo(Math.PI / 2, 5)

    expect(res.closest).toBe(res.points[1])
    expect(res.maxRange).toBeCloseTo(3, 5)
  })

  it('classifies protective, warning, dynamic, and static hits in priority order', () => {
    // halfLength = 0.9, halfWidth = 0.4, protectiveLength = 0.5 (x <= 1.4), warningLength = 1.8 (x <= 2.7)
    const r = makeRobot({
      pose: { x: 0, y: 0, theta: 0 },
      scan: [
        [1.1, 0.0], // inside protective field (and unmapped) -> protective wins
        [2.0, 0.0], // inside warning field -> warning
        [5.0, 1.0], // outside fields, unmapped -> dynamic
        [8.0, 0.0], // outside fields, static -> static
      ],
      scanUnmapped: [0, 2],
    })
    const res = analyzeLidar(r)
    expect(res.points.map((p) => p.kind)).toEqual(['protective', 'warning', 'dynamic', 'static'])
    expect(res.protectiveCount).toBe(1)
    expect(res.warningCount).toBe(1)
    expect(res.dynamicCount).toBe(1)
    expect(res.closest?.range).toBeCloseTo(1.1, 5)
  })

  it('flips safety field direction when reversing', () => {
    const r = makeRobot({
      pose: { x: 0, y: 0, theta: 0 },
      velocity: { v: -0.3, w: 0 },
      scan: [
        [-1.2, 0], // behind the robot: inside protective field when reversing
        [1.2, 0], // ahead of the robot: outside rear protective margin (0.9 + 0.12 = 1.02), inside rear warning (0.9 + 0.25 = 1.15)? No, outside both!
      ],
    })
    const [warn, prot] = safetyFieldBoxes(r)
    expect(warn.dir).toBe(-1)
    expect(prot.dir).toBe(-1)
    const res = analyzeLidar(r)
    expect(res.points[0].kind).toBe('protective')
    expect(res.points[1].kind).toBe('static')
  })

  it('uses scanPose when present to avoid drift between pose and scan timestamps', () => {
    const r = makeRobot({
      pose: { x: 11.0, y: 5.0, theta: 0 }, // moved 1 m forward since scan was captured
      scanPose: { x: 10.0, y: 5.0, theta: 0 },
      scan: [[13.0, 5.0]],
    })
    const res = analyzeLidar(r)
    expect(res.points[0].x).toBeCloseTo(3.0, 5)
    expect(res.points[0].range).toBeCloseTo(3.0, 5)
  })
})

describe('worldToRobotFrame', () => {
  it('transforms planned path waypoints into robot ego coordinates', () => {
    const pts = worldToRobotFrame({ x: 2, y: 3, theta: Math.PI / 2 }, [
      [2, 5],
      [0, 5],
    ])
    expect(pts[0][0]).toBeCloseTo(2, 5)
    expect(pts[0][1]).toBeCloseTo(0, 5)
    expect(pts[1][0]).toBeCloseTo(2, 5)
    expect(pts[1][1]).toBeCloseTo(2, 5)
  })
})

describe('formatBearing', () => {
  it('formats 0, positive, negative, and 180 degrees cleanly', () => {
    expect(formatBearing(0)).toBe('0°')
    expect(formatBearing(Math.PI / 2)).toBe('+90°')
    expect(formatBearing(-Math.PI / 4)).toBe('-45°')
    expect(formatBearing(Math.PI)).toBe('180°')
  })
})
