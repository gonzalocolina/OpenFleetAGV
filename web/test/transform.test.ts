import { describe, expect, it } from 'vitest'
import {
  centerOn,
  fitView,
  lerpAngle,
  lerpPose,
  MAX_SCALE,
  pointInFootprint,
  screenToWorld,
  worldToScreen,
  zoomAt,
} from '../src/map/transform'

const world = { width: 50, height: 30 }

describe('coordinate transforms', () => {
  const view = fitView(world, { width: 1000, height: 700 }, 0)

  it('fits the hall into the canvas, centred, with y pointing north', () => {
    expect(view.scale).toBe(20)
    expect(worldToScreen(view, 0, 0)).toEqual([0, 650])
    expect(worldToScreen(view, 50, 30)).toEqual([1000, 50])
  })

  it('round-trips screen and world coordinates', () => {
    const [x, y] = screenToWorld(view, ...worldToScreen(view, 12.3, 4.5))
    expect(x).toBeCloseTo(12.3)
    expect(y).toBeCloseTo(4.5)
  })

  it('keeps the point under the cursor fixed while zooming', () => {
    const before = screenToWorld(view, 320, 210)
    const zoomed = zoomAt(view, 320, 210, 2.5)
    expect(zoomed.scale).toBe(50)
    const after = screenToWorld(zoomed, 320, 210)
    expect(after[0]).toBeCloseTo(before[0])
    expect(after[1]).toBeCloseTo(before[1])
    expect(zoomAt(view, 0, 0, 1e6).scale).toBe(MAX_SCALE)
  })

  it('stays usable with a degenerate canvas', () => {
    expect(fitView(world, { width: 0, height: 0 }).scale).toBeGreaterThan(0)
  })

  it('hit-tests rotated footprints', () => {
    const pose = { x: 10, y: 10, theta: Math.PI / 2 }
    expect(pointInFootprint(10, 10.8, pose, 1.8, 0.8)).toBe(true)
    expect(pointInFootprint(10.8, 10, pose, 1.8, 0.8)).toBe(false)
    expect(pointInFootprint(10.8, 10, pose, 1.8, 0.8, 0.5)).toBe(true)
  })

  it('interpolates headings through the shortest arc and snaps on jumps', () => {
    expect(Math.cos(lerpAngle(3.1, -3.1, 0.5))).toBeCloseTo(-1)
    const far = { x: 30, y: 0, theta: 0 }
    expect(lerpPose({ x: 0, y: 0, theta: 0 }, far, 0.5)).toBe(far)
    expect(lerpPose({ x: 0, y: 0, theta: 0 }, { x: 1, y: 2, theta: 0 }, 0.5)).toMatchObject({ x: 0.5, y: 1 })
  })
})

describe('centerOn', () => {
  it('puts the world point at the middle of the canvas', () => {
    const view = centerOn(20, { width: 800, height: 400 }, 12.5, 7)
    expect(worldToScreen(view, 12.5, 7)).toEqual([400, 200])
    expect(view.scale).toBe(20)
  })
})
