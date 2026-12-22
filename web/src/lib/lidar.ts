// Pure LiDAR scan analysis: world-to-robot transform, safety-zone hit classification, and summary stats.
import type { Point, Pose, RobotView } from '../types'

// Schematic safety field fallback margins when the backend does not report field lengths.
export const PROTECTIVE_MARGIN = 0.4
export const WARNING_MARGIN = 1.2
export const PROTECTIVE_SIDE = 0.12
export const WARNING_SIDE = 0.32

export type LidarHitKind = 'protective' | 'warning' | 'dynamic' | 'static'

export interface SafetyFieldBox {
  field: 'protective' | 'warning'
  /** Front extension beyond footprint half-length (m), along travel direction. */
  front: number
  /** Lateral extension beyond footprint half-width on each side (m). */
  side: number
  /** Rear extension beyond footprint half-length (m), opposite travel direction. */
  rear: number
  /** Travel direction (+1 forward, -1 reversing). */
  dir: 1 | -1
}

export interface LidarPoint {
  /** World-frame coordinates (m). */
  wx: number
  wy: number
  /** Robot-frame coordinates (m): +x forward, +y left. */
  x: number
  y: number
  /** Distance from robot origin (m). */
  range: number
  /** Bearing in robot frame (radians, 0 = straight ahead, + = left). */
  angle: number
  /** Whether the backend flagged this hit as unmapped / dynamic. */
  unmapped: boolean
  /** Highest-priority classification for display. */
  kind: LidarHitKind
}

export interface LidarSummary {
  points: LidarPoint[]
  total: number
  protectiveCount: number
  warningCount: number
  dynamicCount: number
  closest: LidarPoint | null
  maxRange: number
}

/** Safety field geometry around the robot footprint, shared by the floor map and the ego LiDAR view. */
export function safetyFieldBoxes(robot: Pick<RobotView, 'footprint' | 'velocity' | 'safety'>): [SafetyFieldBox, SafetyFieldBox] {
  const protLen = robot.safety.protectiveLength
  const warnLen = robot.safety.warningLength
  const hasDynamic =
    typeof protLen === 'number' && Number.isFinite(protLen) && typeof warnLen === 'number' && Number.isFinite(warnLen)
  const dir: 1 | -1 = robot.velocity.v < -0.02 ? -1 : 1
  if (hasDynamic) {
    return [
      { field: 'warning', front: warnLen, side: WARNING_SIDE, rear: 0.25, dir },
      { field: 'protective', front: protLen, side: PROTECTIVE_SIDE, rear: 0.12, dir },
    ]
  }
  return [
    { field: 'warning', front: WARNING_MARGIN, side: WARNING_MARGIN, rear: WARNING_MARGIN, dir },
    { field: 'protective', front: PROTECTIVE_MARGIN, side: PROTECTIVE_MARGIN, rear: PROTECTIVE_MARGIN, dir },
  ]
}

/** True when a robot-frame point (x, y) falls inside the given safety field box. */
function inBox(x: number, y: number, halfLength: number, halfWidth: number, box: SafetyFieldBox): boolean {
  const along = x * box.dir
  return along >= -(halfLength + box.rear) && along <= halfLength + box.front && Math.abs(y) <= halfWidth + box.side
}

/** Transform world-frame points into robot ego frame (+x forward, +y left). */
export function worldToRobotFrame(pose: Pose, points: Point[]): Point[] {
  const c = Math.cos(pose.theta)
  const s = Math.sin(pose.theta)
  return points.map(([wx, wy]) => {
    const dx = wx - pose.x
    const dy = wy - pose.y
    return [dx * c + dy * s, -dx * s + dy * c]
  })
}

/** Transform world-frame scan endpoints into robot frame and classify each hit. */
export function analyzeLidar(
  robot: Pick<RobotView, 'pose' | 'scanPose' | 'footprint' | 'velocity' | 'safety' | 'scan' | 'scanUnmapped'>,
): LidarSummary {
  const ref = robot.scanPose ?? robot.pose
  const { x: rx, y: ry, theta } = ref
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  const hl = robot.footprint.length / 2
  const hw = robot.footprint.width / 2
  const [warnBox, protBox] = safetyFieldBoxes(robot)
  const unmappedSet = new Set(robot.scanUnmapped ?? [])

  const points: LidarPoint[] = []
  let protectiveCount = 0
  let warningCount = 0
  let dynamicCount = 0
  let closest: LidarPoint | null = null
  let maxRange = 0

  for (let i = 0; i < robot.scan.length; i++) {
    const [wx, wy]: Point = robot.scan[i]
    const dx = wx - rx
    const dy = wy - ry
    // Rotate by -theta into robot frame (+x forward, +y left).
    const x = dx * c + dy * s
    const y = -dx * s + dy * c
    const range = Math.hypot(x, y)
    const angle = Math.atan2(y, x)
    const unmapped = unmappedSet.has(i)

    let kind: LidarHitKind
    if (inBox(x, y, hl, hw, protBox)) {
      kind = 'protective'
      protectiveCount++
    } else if (inBox(x, y, hl, hw, warnBox)) {
      kind = 'warning'
      warningCount++
    } else if (unmapped) {
      kind = 'dynamic'
      dynamicCount++
    } else {
      kind = 'static'
    }

    const pt: LidarPoint = { wx, wy, x, y, range, angle, unmapped, kind }
    points.push(pt)
    if (closest === null || range < closest.range) closest = pt
    if (range > maxRange) maxRange = range
  }

  return {
    points,
    total: points.length,
    protectiveCount,
    warningCount,
    dynamicCount,
    closest,
    maxRange,
  }
}

/** Format bearing in degrees (-180°..+180°), 0° = straight ahead, + = left, - = right. */
export function formatBearing(rad: number): string {
  const deg = Math.round((rad * 180) / Math.PI)
  if (deg === 0 || deg === 180 || deg === -180) return `${Math.abs(deg)}°`
  return `${deg > 0 ? '+' : ''}${deg}°`
}
