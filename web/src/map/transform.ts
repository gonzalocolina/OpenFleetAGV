// World (metres, origin south-west, y north) ⇄ screen (CSS pixels, y down).
import type { Pose } from '../types'

export interface View {
  scale: number // CSS pixels per metre
  offsetX: number // screen x of world x = 0
  offsetY: number // screen y of world y = 0
}

export interface Size {
  width: number
  height: number
}

export const MIN_SCALE = 4
export const MAX_SCALE = 200

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

export function worldToScreen(view: View, x: number, y: number): [number, number] {
  return [view.offsetX + x * view.scale, view.offsetY - y * view.scale]
}

export function screenToWorld(view: View, sx: number, sy: number): [number, number] {
  return [(sx - view.offsetX) / view.scale, (view.offsetY - sy) / view.scale]
}

/** Put world point (x, y) at the centre of the canvas, at the given scale. */
export function centerOn(scale: number, canvas: Size, x: number, y: number): View {
  return { scale, offsetX: canvas.width / 2 - x * scale, offsetY: canvas.height / 2 + y * scale }
}

/** Centre the whole hall in the canvas, keeping `padding` pixels around it. */
export function fitView(world: Size, canvas: Size, padding = 16): View {
  const scale = clamp(
    Math.min((canvas.width - 2 * padding) / world.width, (canvas.height - 2 * padding) / world.height),
    MIN_SCALE,
    MAX_SCALE,
  )
  return {
    scale,
    offsetX: (canvas.width - world.width * scale) / 2,
    offsetY: (canvas.height + world.height * scale) / 2,
  }
}

/** Zoom by `factor` keeping the world point under (sx, sy) fixed on screen. */
export function zoomAt(view: View, sx: number, sy: number, factor: number): View {
  const scale = clamp(view.scale * factor, MIN_SCALE, MAX_SCALE)
  const [wx, wy] = screenToWorld(view, sx, sy)
  return { scale, offsetX: sx - wx * scale, offsetY: sy + wy * scale }
}

export function pan(view: View, dx: number, dy: number): View {
  return { ...view, offsetX: view.offsetX + dx, offsetY: view.offsetY + dy }
}

/** Is the world point inside the oriented rectangle centred on `pose` (length along heading)? */
export function pointInFootprint(
  x: number,
  y: number,
  pose: Pose,
  length: number,
  width: number,
  margin = 0,
): boolean {
  const dx = x - pose.x
  const dy = y - pose.y
  const c = Math.cos(pose.theta)
  const s = Math.sin(pose.theta)
  const along = dx * c + dy * s
  const across = -dx * s + dy * c
  return Math.abs(along) <= length / 2 + margin && Math.abs(across) <= width / 2 + margin
}

/** Interpolate headings through the shortest arc. */
export function lerpAngle(a: number, b: number, k: number): number {
  const d = Math.atan2(Math.sin(b - a), Math.cos(b - a))
  return a + d * k
}

export function lerpPose(a: Pose, b: Pose, k: number): Pose {
  // A large jump is a relocalisation or restart: do not animate across the hall.
  if (Math.hypot(b.x - a.x, b.y - a.y) > 4) return b
  return { x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k, theta: lerpAngle(a.theta, b.theta, k) }
}
