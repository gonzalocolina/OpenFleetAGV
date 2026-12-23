// Pure canvas drawing of the occupancy + CAD digital twin.
// Flat vector drafting: zero drop shadows, zero floating rounded cards.
import { analyzeLidar, safetyFieldBoxes, type LidarHitKind } from '../lib/lidar'
import { fieldStatus } from '../lib/safety'
import type { Forklift, Human, Layout, Load, Point, Pose, RobotState, RobotView, Station } from '../types'
import { FIELD_COLORS, STATE_COLORS, type MapPalette } from './palette'
import { screenToWorld, worldToScreen, type Size, type View } from './transform'

export const LAYER_KEYS = [
  'occupancy',
  'zones',
  'lanes',
  'nodes',
  'stations',
  'loads',
  'paths',
  'safety',
  'humans',
  'forklifts',
  'detections',
  'lidar',
  'ghost',
] as const
export type LayerKey = (typeof LAYER_KEYS)[number]
export type Layers = Record<LayerKey, boolean>

export const DEFAULT_LAYERS: Layers = {
  occupancy: true,
  zones: true,
  lanes: true,
  nodes: false,
  stations: true,
  loads: true,
  paths: true,
  safety: true,
  humans: true,
  forklifts: true,
  detections: false,
  lidar: false,
  ghost: false,
}

export interface Scene {
  robots: RobotView[]
  humans: Human[]
  forklifts: Forklift[]
  loads: Load[]
}

export interface OccupancyLayer {
  canvas: HTMLCanvasElement
  originX: number
  originY: number
  width: number
  height: number
}

export interface DrawInput {
  layout: Layout
  scene: Scene
  view: View
  size: Size // CSS pixels
  dpr: number
  palette: MapPalette
  layers: Layers
  selectedId: string | null
  lang: 'es' | 'en'
  classLabel: (cls: string) => string
  occupancy?: OccupancyLayer | null
  fitted?: boolean
  highlightState?: RobotState | null
  route?: { source: string; destination: string } | null
  picking?: boolean
  orderFocus?: { robot: string | null } | null
  kindLabel?: (kind: string) => string
}

const LOAD_SIZE = { pallet: [1.2, 0.8], cart: [1.0, 0.8] } as const
const CARRY_OFFSET = { pallet: 0.6, cart: 0 } as const
const HUMAN_RADIUS = 0.28
const FONT = "'IBM Plex Sans Variable', 'IBM Plex Sans', ui-sans-serif, system-ui, sans-serif"
const MONO = "'IBM Plex Mono', ui-monospace, Menlo, Consolas, monospace"

type Ctx = CanvasRenderingContext2D

const DIMMED = 0.24
const dimmed = (input: DrawInput, robot: RobotView) =>
  (Boolean(input.highlightState) && robot.state !== input.highlightState) || (input.orderFocus != null && robot.id !== input.orderFocus.robot)

export function stationAnchor(layout: Layout, st: Station): Point | null {
  const node = layout.nodes[st.node]
  if (!node) return null
  return st.load_pose ? [(node[0] + st.load_pose[0]) / 2, (node[1] + st.load_pose[1]) / 2] : node
}

/** Short engineering station code (C1, A2, M3, L1, K1, S1, P1). */
export function stationCode(st: Station, lang: 'es' | 'en'): string {
  const label = lang === 'es' ? st.label_es : st.label_en
  const num = st.id.split('_')[1] ?? ''
  return `${label.charAt(0).toUpperCase()}${num}`
}

function withPose(ctx: Ctx, pose: Pose, draw: () => void) {
  ctx.save()
  ctx.translate(pose.x, pose.y)
  ctx.rotate(pose.theta)
  draw()
  ctx.restore()
}

function rect(ctx: Ctx, length: number, width: number, cx = 0) {
  ctx.beginPath()
  ctx.rect(cx - length / 2, -width / 2, length, width)
}

export function drawMap(ctx: Ctx, input: DrawInput) {
  const { view, size, dpr, palette, layers, layout, scene } = input
  const px = 1 / view.scale

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.fillStyle = palette.outside
  ctx.fillRect(0, 0, size.width, size.height)

  ctx.save()
  ctx.translate(view.offsetX, view.offsetY)
  ctx.scale(view.scale, -view.scale)

  // 1-2. Plant floor & occupancy grid underlay.
  drawFloorAndOccupancy(ctx, input, px)
  // 3. Flat CAD structural overlay aligned to occupancy.
  drawBoxes(ctx, layout, palette, px, view.scale, Boolean(layers.occupancy && input.occupancy))
  // 4. Zones (8% fill, 1px solid edge).
  if (layers.zones) drawZones(ctx, layout, palette, px)
  // 5. Lanes (1px, 45% alpha).
  if (layers.lanes) drawLanes(ctx, layout, palette, px)
  if (layers.nodes) drawNodes(ctx, layout, palette, px)
  // 6. Station bay marks.
  if (layers.stations) drawStationSlots(ctx, layout, palette, px)
  // 7. Static loads.
  if (layers.loads) {
    for (const load of scene.loads) if (!load.carriedBy) drawLoad(ctx, load, load, palette, px, view.scale, 1)
  }
  // 8. Safety fields (selected robot or active warning/protective only).
  if (layers.safety) {
    for (const r of scene.robots) {
      ctx.globalAlpha = dimmed(input, r) ? DIMMED : 1
      drawSafety(ctx, r, r.id === input.selectedId, px)
    }
    ctx.globalAlpha = 1
  }
  // 9. Planned path (selected/focused robot only, 2px solid).
  if (layers.paths) drawPaths(ctx, input, px)
  // 10. Diagnostic lidar.
  if (layers.lidar) drawLidar(ctx, input, px)
  // 11. Humans and forklifts.
  if (layers.forklifts) for (const f of scene.forklifts) drawForklift(ctx, f, palette, px)
  if (layers.humans) for (const h of scene.humans) drawHuman(ctx, h, palette, px)
  if (layers.ghost) for (const r of scene.robots) drawGhost(ctx, r, palette, px)
  // 12. Robots at true footprint.
  for (const robot of scene.robots) {
    const faded = dimmed(input, robot)
    ctx.globalAlpha = faded ? DIMMED : 1
    drawRobot(ctx, robot, input.selectedId === robot.id, palette, px, Boolean(input.highlightState) && !faded)
    ctx.globalAlpha = 1
    if (layers.loads) {
      for (const load of scene.loads) {
        if (load.carriedBy !== robot.id) continue
        const d = CARRY_OFFSET[load.kind]
        const { x, y, theta } = robot.pose
        const pose = { x: x + d * Math.cos(theta), y: y + d * Math.sin(theta), theta }
        drawLoad(ctx, load, pose, palette, px, view.scale, 0.9)
      }
    }
  }
  if (layers.detections) drawDetections(ctx, input, px)
  ctx.restore()

  drawLabels(ctx, input)
}

function drawFloorAndOccupancy(ctx: Ctx, { layout, view, palette, layers, occupancy }: DrawInput, px: number) {
  ctx.fillStyle = palette.floor
  ctx.fillRect(0, 0, layout.width, layout.height)

  if (layers.occupancy && occupancy) {
    ctx.save()
    ctx.beginPath()
    ctx.rect(-0.35, -0.35, layout.width + 0.7, layout.height + 0.7)
    ctx.clip()
    // World Y points north; PNG row 0 is north, so flip vertically at north edge.
    ctx.translate(occupancy.originX, occupancy.originY + occupancy.height)
    ctx.scale(1, -1)
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(occupancy.canvas, 0, 0, occupancy.width, occupancy.height)
    ctx.restore()
  }

  // Subtle 5m drafting grid (1m only when deeply zoomed).
  const step = view.scale >= 36 ? 1 : 5
  ctx.strokeStyle = palette.grid
  ctx.lineWidth = px
  ctx.beginPath()
  for (let x = step; x < layout.width; x += step) {
    ctx.moveTo(x, 0)
    ctx.lineTo(x, layout.height)
  }
  for (let y = step; y < layout.height; y += step) {
    ctx.moveTo(0, y)
    ctx.lineTo(layout.width, y)
  }
  ctx.stroke()

  ctx.strokeStyle = palette.floorBorder
  ctx.lineWidth = px
  ctx.strokeRect(0, 0, layout.width, layout.height)
}

function zoneColor(kind: string, palette: MapPalette) {
  if (kind === 'pedestrian') return palette.zonePedestrian
  if (kind === 'docking') return palette.zoneDocking
  return palette.zoneSpeed
}

function drawZones(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  for (const zone of layout.zones) {
    const color = zoneColor(zone.kind, palette)
    ctx.save()
    ctx.beginPath()
    zone.polygon.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.closePath()
    ctx.fillStyle = color
    ctx.globalAlpha = 0.08
    ctx.fill()
    ctx.globalAlpha = 0.55
    ctx.strokeStyle = color
    ctx.lineWidth = px
    ctx.stroke()
    ctx.restore()
  }
}

function drawLanes(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  ctx.save()
  ctx.strokeStyle = palette.lane
  ctx.lineWidth = px
  ctx.beginPath()
  for (const [a, b] of layout.edges) {
    const from = layout.nodes[a]
    const to = layout.nodes[b]
    if (!from || !to) continue
    ctx.moveTo(from[0], from[1])
    ctx.lineTo(to[0], to[1])
  }
  ctx.stroke()
  ctx.restore()
}

function drawNodes(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  ctx.fillStyle = palette.node
  const s = 3 * px
  for (const [x, y] of Object.values(layout.nodes)) {
    ctx.fillRect(x - s / 2, y - s / 2, s, s)
  }
}

function drawBoxes(ctx: Ctx, layout: Layout, palette: MapPalette, px: number, scale: number, hasOccupancy: boolean) {
  for (const box of layout.boxes) {
    withPose(ctx, box, () => {
      const L = box.length
      const W = box.width
      ctx.lineWidth = px

      if (box.kind === 'wall') {
        rect(ctx, L, W)
        if (!hasOccupancy) {
          ctx.fillStyle = palette.wall
          ctx.fill()
        } else {
          ctx.strokeStyle = palette.wall
          ctx.stroke()
        }
      } else if (box.kind === 'column') {
        ctx.fillStyle = palette.column
        rect(ctx, L, W)
        ctx.fill()
      } else if (box.kind === 'rack') {
        ctx.fillStyle = palette.rack
        rect(ctx, L, W)
        ctx.fill()
        ctx.strokeStyle = palette.rackLine
        ctx.stroke()
        if (scale >= 28) {
          ctx.beginPath()
          for (let x = -L / 2 + 2.3; x < L / 2 - 0.2; x += 2.3) {
            ctx.moveTo(x, -W / 2)
            ctx.lineTo(x, W / 2)
          }
          ctx.stroke()
        }
      } else if (box.kind === 'conveyor') {
        ctx.fillStyle = palette.conveyor
        rect(ctx, L, W)
        ctx.fill()
        ctx.strokeStyle = palette.conveyorLine
        ctx.stroke()
        if (scale >= 24) {
          ctx.beginPath()
          for (let x = -L / 2 + 0.35; x < L / 2 - 0.1; x += 0.35) {
            ctx.moveTo(x, -W / 2)
            ctx.lineTo(x, W / 2)
          }
          ctx.stroke()
        }
      } else if (box.kind === 'charger') {
        ctx.fillStyle = palette.charger
        rect(ctx, L, W)
        ctx.fill()
        ctx.strokeStyle = palette.chargerLine
        ctx.stroke()
      } else if (box.kind === 'kitting') {
        ctx.fillStyle = palette.kitting
        rect(ctx, L, W)
        ctx.fill()
        ctx.strokeStyle = palette.kittingLine
        ctx.stroke()
      } else if (box.kind === 'dock_door') {
        ctx.fillStyle = palette.dockDoor
        rect(ctx, L, W)
        ctx.fill()
        ctx.strokeStyle = palette.dockLine
        ctx.stroke()
      } else {
        ctx.fillStyle = palette.column
        rect(ctx, L, W)
        ctx.fill()
      }
    })
  }
}

function drawStationSlots(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  ctx.strokeStyle = palette.station
  ctx.lineWidth = px
  ctx.globalAlpha = 0.35
  for (const st of Object.values(layout.stations)) {
    const node = layout.nodes[st.node]
    if (st.kind === 'park' && node) {
      ctx.strokeRect(node[0] - 0.7, node[1] - 0.7, 1.4, 1.4)
    }
    if (!st.load_pose || st.load_kind === 'none') continue
    const [x, y, theta] = st.load_pose
    const [length, width] = LOAD_SIZE[st.load_kind]
    withPose(ctx, { x, y, theta }, () => {
      rect(ctx, length + 0.16, width + 0.16)
      ctx.stroke()
    })
  }
  ctx.globalAlpha = 1
}

function drawLoad(ctx: Ctx, load: Load, pose: Pose, palette: MapPalette, px: number, scale: number, alpha: number) {
  const [length, width] = LOAD_SIZE[load.kind]
  withPose(ctx, pose, () => {
    ctx.globalAlpha = alpha
    ctx.fillStyle = load.kind === 'pallet' ? palette.pallet : palette.cart
    rect(ctx, length, width)
    ctx.fill()
    ctx.globalAlpha = 1
    ctx.strokeStyle = palette.loadEdge
    ctx.lineWidth = px
    ctx.stroke()
    if (scale >= 36 && load.kind === 'pallet') {
      ctx.beginPath()
      for (const y of [-width / 4, width / 4]) {
        ctx.moveTo(-length / 2, y)
        ctx.lineTo(length / 2, y)
      }
      ctx.stroke()
    }
  })
}

function drawSafety(ctx: Ctx, robot: RobotView, selected: boolean, px: number) {
  const { length, width } = robot.footprint
  const standby = fieldStatus(robot) === 'standby'
  const active = robot.safety.field
  const base = ctx.globalAlpha
  const boxes = safetyFieldBoxes(robot)

  if (!selected && (active === 'clear' || standby)) return

  withPose(ctx, robot.pose, () => {
    for (const { field, front, side, rear, dir } of boxes) {
      const on = active === field && !standby
      if (!selected && !on) continue
      const color = on ? FIELD_COLORS[field] : '#7D8894'
      const totalLen = length + front + rear
      const totalW = width + 2 * side
      const cx = (dir * (front - rear)) / 2
      rect(ctx, totalLen, totalW, cx)
      if (on) {
        ctx.globalAlpha = 0.12 * base
        ctx.fillStyle = color
        ctx.fill()
      }
      ctx.globalAlpha = (on ? 0.9 : 0.35) * base
      ctx.strokeStyle = color
      ctx.lineWidth = px
      ctx.stroke()
    }
    ctx.globalAlpha = base
  })
}

function drawPaths(ctx: Ctx, input: DrawInput, px: number) {
  const { scene, selectedId, palette } = input
  const targetId = input.orderFocus ? input.orderFocus.robot : selectedId
  if (!targetId) return

  const robot = scene.robots.find((r) => r.id === targetId)
  if (!robot || !robot.path.length) return
  const end = robot.path.at(-1)!

  ctx.save()
  ctx.strokeStyle = palette.accent
  ctx.fillStyle = palette.accent
  ctx.lineWidth = 2 * px
  ctx.lineJoin = 'miter'
  ctx.beginPath()
  ctx.moveTo(robot.pose.x, robot.pose.y)
  for (const [x, y] of robot.path) ctx.lineTo(x, y)
  ctx.stroke()

  const s = 6 * px
  ctx.fillRect(end[0] - s / 2, end[1] - s / 2, s, s)
  ctx.restore()
}

function focusRobots({ scene, selectedId }: DrawInput) {
  const selected = scene.robots.filter((r) => r.id === selectedId)
  return selected.length ? selected : scene.robots
}

function lidarColor(kind: LidarHitKind, palette: MapPalette): string {
  if (kind === 'protective') return FIELD_COLORS.protective
  if (kind === 'warning') return FIELD_COLORS.warning
  if (kind === 'dynamic') return palette.human
  return palette.lidar
}

function drawLidar(ctx: Ctx, input: DrawInput, px: number) {
  const robots = focusRobots(input)
  const single = robots.length === 1
  const s = (single ? 3 : 2.2) * px
  ctx.lineWidth = px
  for (const robot of robots) {
    if (!robot.scan.length) continue
    const summary = analyzeLidar(robot)
    if (single) {
      ctx.strokeStyle = input.palette.lidar
      ctx.globalAlpha = 0.12
      ctx.beginPath()
      for (const pt of summary.points) {
        ctx.moveTo(robot.pose.x, robot.pose.y)
        ctx.lineTo(pt.wx, pt.wy)
      }
      ctx.stroke()
    }
    ctx.globalAlpha = 0.92
    for (const pt of summary.points) {
      ctx.fillStyle = lidarColor(pt.kind, input.palette)
      const sz = pt.kind === 'static' ? s : s * 1.4
      ctx.fillRect(pt.wx - sz / 2, pt.wy - sz / 2, sz, sz)
    }
  }
  ctx.globalAlpha = 1
}

function drawDetections(ctx: Ctx, input: DrawInput, px: number) {
  ctx.strokeStyle = input.palette.lidar
  ctx.lineWidth = 1.2 * px
  const r = 5 * px
  for (const robot of focusRobots(input)) {
    for (const d of robot.detections) {
      ctx.beginPath()
      ctx.moveTo(d.x, d.y + r)
      ctx.lineTo(d.x + r, d.y)
      ctx.lineTo(d.x, d.y - r)
      ctx.lineTo(d.x - r, d.y)
      ctx.closePath()
      ctx.stroke()
    }
  }
}

/** Simple high-contrast top-down manual forklift mark (body + twin forks, flat). */
function drawForklift(ctx: Ctx, f: Forklift, palette: MapPalette, px: number) {
  withPose(ctx, f, () => {
    const L = f.length
    const W = f.width
    ctx.fillStyle = palette.forkliftFork
    const fw = Math.max(0.11, 2 * px)
    for (const y of [-W * 0.24, W * 0.24]) {
      ctx.fillRect(L * 0.1, y - fw / 2, L * 0.4, fw)
    }
    ctx.fillStyle = palette.forklift
    rect(ctx, L * 0.6, W * 0.92, -L * 0.2)
    ctx.fill()
    ctx.strokeStyle = palette.robotOutline
    ctx.lineWidth = px
    ctx.stroke()
  })
}

/** Simple high-contrast top-down worker mark (shoulders + head, flat). */
function drawHuman(ctx: Ctx, h: Human, palette: MapPalette, px: number) {
  const r = Math.max(HUMAN_RADIUS * 0.75, 3.5 * px)
  withPose(ctx, h, () => {
    ctx.fillStyle = palette.human
    ctx.fillRect(-r * 0.55, -r * 1.3, r * 1.1, r * 2.6)
    ctx.beginPath()
    ctx.arc(r * 0.15, 0, r * 0.85, 0, Math.PI * 2)
    ctx.fill()
    ctx.strokeStyle = palette.robotOutline
    ctx.lineWidth = px
    ctx.stroke()
  })
}

function drawGhost(ctx: Ctx, robot: RobotView, palette: MapPalette, px: number) {
  if (!robot.truePose) return
  const { length, width } = robot.footprint
  ctx.strokeStyle = palette.ghost
  ctx.lineWidth = px
  ctx.globalAlpha = 0.75
  withPose(ctx, robot.truePose, () => {
    ctx.setLineDash([4 * px, 3 * px])
    rect(ctx, length, width)
    ctx.stroke()
    ctx.setLineDash([])
  })
  ctx.beginPath()
  ctx.moveTo(robot.pose.x, robot.pose.y)
  ctx.lineTo(robot.truePose.x, robot.truePose.y)
  ctx.stroke()
  ctx.globalAlpha = 1
}

/**
 * True-footprint AMR body: high-contrast state fill (85%), crisp 1px dark outline,
 * directional heading notch, and sharp 1px 0-radius accent selection frame.
 */
function drawRobot(ctx: Ctx, robot: RobotView, selected: boolean, palette: MapPalette, px: number, highlighted = false) {
  const { length: L, width: W } = robot.footprint
  const color = STATE_COLORS[robot.state]
  const base = ctx.globalAlpha

  withPose(ctx, robot.pose, () => {
    if (highlighted) {
      rect(ctx, L + 0.5, W + 0.5)
      ctx.strokeStyle = color
      ctx.lineWidth = 1.5 * px
      ctx.stroke()
    }
    if (selected) {
      const pad = 4 * px
      rect(ctx, L + 2 * pad, W + 2 * pad)
      ctx.strokeStyle = palette.accent
      ctx.lineWidth = 1.5 * px
      ctx.stroke()
    }

    rect(ctx, L, W)
    ctx.fillStyle = color
    ctx.globalAlpha = 0.88 * base
    ctx.fill()
    ctx.globalAlpha = base
    ctx.strokeStyle = palette.robotOutline
    ctx.lineWidth = 1.2 * px
    ctx.stroke()

    // Crisp heading notch pointing +x forward.
    ctx.beginPath()
    ctx.moveTo(L / 2 - 0.06, 0)
    ctx.lineTo(L / 2 - Math.min(0.32, L * 0.28), W * 0.26)
    ctx.lineTo(L / 2 - Math.min(0.32, L * 0.28), -W * 0.26)
    ctx.closePath()
    ctx.fillStyle = palette.robotOutline
    ctx.fill()
  })
}

type Box = [x: number, y: number, w: number, h: number]
const inside = (a: Box, b: Box) => a[0] >= b[0] && a[1] >= b[1] && a[0] + a[2] <= b[0] + b[2] && a[1] + a[3] <= b[1] + b[3]
const overlap = (a: Box, b: Box) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]

const GROUP_GAP = 7

function drawGroupLabels(
  ctx: Ctx,
  coded: { kind: string; x: number; y: number; box: Box }[],
  hall: Box,
  placed: Box[],
  robots: Box[],
  palette: MapPalette,
  kindLabel: (kind: string) => string,
) {
  const groups: (typeof coded)[] = []
  for (const st of coded) {
    const near = groups.filter((g) => g[0].kind === st.kind && g.some((o) => Math.hypot(o.x - st.x, o.y - st.y) <= GROUP_GAP))
    const merged = near.flat().concat(st)
    for (const g of near) groups.splice(groups.indexOf(g), 1)
    groups.push(merged)
  }
  ctx.save()
  ctx.font = `500 10px ${FONT}`
  for (const g of groups) {
    if (g.length < 2) continue
    const x0 = Math.min(...g.map((s) => s.box[0]))
    const x1 = Math.max(...g.map((s) => s.box[0] + s.box[2]))
    const y0 = Math.min(...g.map((s) => s.box[1]))
    const y1 = Math.max(...g.map((s) => s.box[1] + s.box[3]))
    const text = kindLabel(g[0].kind).toUpperCase()
    const w = ctx.measureText(text).width + 6
    const cx = (x0 + x1) / 2
    const upper = (y0 + y1) / 2 < hall[1] + hall[3] / 2
    const options = upper ? [y1 + 9, y0 - 9] : [y0 - 9, y1 + 9]
    const clear = (yy: number, boxes: Box[]) => !boxes.some((o) => overlap([cx - w / 2, yy - 6, w, 12], o))
    const y = options.find((yy) => clear(yy, placed) && clear(yy, robots)) ?? options.find((yy) => clear(yy, robots))
    if (y === undefined) continue
    ctx.fillStyle = palette.textMuted
    ctx.fillText(text, cx, y + 0.5)
    placed.push([cx - w / 2, y - 6, w, 12])
  }
  ctx.restore()
}

function drawRulerTicks(ctx: Ctx, input: DrawInput, hall: Box) {
  if (!input.fitted) return
  const { layout, view, size, palette } = input
  const step = 10
  ctx.save()
  ctx.font = `400 10px ${MONO}`
  ctx.fillStyle = palette.rulerText
  ctx.strokeStyle = palette.rulerText
  ctx.lineWidth = 1

  const [hx0, hy0, , hh] = hall
  const hy1 = hy0 + hh

  if (hy1 < size.height - 14) {
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    for (let x = 0; x <= layout.width; x += step) {
      const [sx] = worldToScreen(view, x, 0)
      if (sx < 18 || sx > size.width - 18) continue
      ctx.beginPath()
      ctx.moveTo(sx, hy1 + 1)
      ctx.lineTo(sx, hy1 + 4)
      ctx.stroke()
      ctx.fillText(`${x}`, sx, hy1 + 5)
    }
  }

  if (hx0 > 24) {
    ctx.textAlign = 'right'
    ctx.textBaseline = 'middle'
    for (let y = 0; y <= layout.height; y += step) {
      const [, sy] = worldToScreen(view, 0, y)
      if (sy < 12 || sy > size.height - 12) continue
      ctx.beginPath()
      ctx.moveTo(hx0 - 1, sy)
      ctx.lineTo(hx0 - 4, sy)
      ctx.stroke()
      ctx.fillText(`${y}`, hx0 - 6, sy)
    }
  }
  ctx.restore()
}

function drawLabels(ctx: Ctx, input: DrawInput) {
  const { view, size, palette, layers, layout, scene, lang } = input
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'

  const placed: Box[] = []
  const [hx0, hy0] = worldToScreen(view, 0, layout.height)
  const [hx1, hy1] = worldToScreen(view, layout.width, 0)
  const hall: Box = [hx0, hy0, hx1 - hx0, hy1 - hy0]

  drawRulerTicks(ctx, input, hall)

  const bodies = new Map<string, Box>()
  for (const robot of scene.robots) {
    const [sx, sy] = worldToScreen(view, robot.pose.x, robot.pose.y)
    const r = (Math.hypot(robot.footprint.length, robot.footprint.width) / 2) * view.scale
    bodies.set(robot.id, [sx - r, sy - r, 2 * r, 2 * r])
  }

  // 6. Stations: crisp 6x6px square marker + mono short ID (full name on hover/selection/pick).
  if (layers.stations) {
    ctx.font = `500 10px ${MONO}`
    const coded: { kind: string; x: number; y: number; box: Box }[] = []
    for (const st of Object.values(layout.stations)) {
      const anchor = stationAnchor(layout, st)
      if (!anchor) continue
      const [sx, sy] = worldToScreen(view, anchor[0], anchor[1])
      const destination = input.route?.destination === st.id
      const source = !destination && input.route?.source === st.id
      const code = stationCode(st, lang)
      const full = lang === 'es' ? st.label_es : st.label_en
      const text = destination || source || input.picking ? full : code

      // 6x6 square marker at station anchor.
      ctx.fillStyle = destination || input.picking ? palette.accent : palette.station
      ctx.fillRect(Math.round(sx - 3), Math.round(sy - 3), 6, 6)
      if (destination || input.picking) {
        ctx.strokeStyle = palette.accent
        ctx.lineWidth = 1
        ctx.strokeRect(Math.round(sx - 5.5), Math.round(sy - 5.5), 11, 11)
      }

      const w = Math.ceil(ctx.measureText(text).width) + 4
      const ly = sy - 10
      ctx.fillStyle = destination ? palette.text : palette.station
      ctx.fillText(text, sx, ly)
      // Cover both the mono code above and the 6x6 marker at (sx, sy) so group labels never collide with squares.
      const box: Box = [sx - w / 2, ly - 6, w, 20]
      placed.push(box)
      if (view.scale < 22 && st.kind !== 'line') coded.push({ kind: st.kind, x: anchor[0], y: anchor[1], box })
    }
    if (input.kindLabel) drawGroupLabels(ctx, coded, hall, placed, [...bodies.values()], palette, input.kindLabel)
  }

  // Zone speed stencil in mono, bare text without halo box.
  if (layers.zones) {
    ctx.font = `500 10px ${MONO}`
    ctx.textAlign = 'left'
    for (const zone of layout.zones) {
      if (zone.max_speed == null) continue
      const xs = zone.polygon.map((p) => p[0])
      const ys = zone.polygon.map((p) => p[1])
      const [zx0, zy0] = worldToScreen(view, Math.min(...xs), Math.max(...ys))
      const text = `${zone.max_speed} m/s`
      const w = Math.ceil(ctx.measureText(text).width)
      const lx = zx0 + 5
      const ly = zy0 + 9
      const box: Box = [lx, ly - 6, w, 12]
      if (lx < 4 || ly < 10 || lx + w > size.width - 4 || ly > size.height - 10) continue
      if (placed.some((o) => overlap(box, o))) continue
      ctx.fillStyle = zoneColor(zone.kind, palette)
      ctx.fillText(text, lx, ly)
      placed.push(box)
    }
    ctx.textAlign = 'center'
  }

  if (layers.nodes && view.scale >= 28) {
    ctx.font = `400 10px ${MONO}`
    ctx.fillStyle = palette.textMuted
    for (const [name, [x, y]] of Object.entries(layout.nodes)) {
      const [sx, sy] = worldToScreen(view, x, y)
      ctx.fillText(name, sx, sy - 9)
    }
  }

  if (layers.detections && view.scale >= 18) {
    ctx.font = `500 10px ${MONO}`
    for (const robot of focusRobots(input)) {
      for (const d of robot.detections) {
        const [sx, sy] = worldToScreen(view, d.x, d.y)
        ctx.fillStyle = palette.text
        ctx.fillText(`${input.classLabel(d.cls)} ${Math.round(d.conf * 100)} %`, sx, sy - 12)
      }
    }
  }

  // 12. Robot IDs stenciled directly beside the body in mono — zero rounded card, zero battery hairline.
  ctx.font = `600 10px ${MONO}`
  const ordered = [...scene.robots].sort((a, b) => Number(b.id === input.selectedId) - Number(a.id === input.selectedId))
  for (const robot of ordered) {
    const [sx, sy] = worldToScreen(view, robot.pose.x, robot.pose.y)
    const half = (Math.hypot(robot.footprint.length, robot.footprint.width) / 2) * view.scale
    const extent = Math.min(half, robot.footprint.length * view.scale * 0.5)
    const selected = input.selectedId === robot.id
    const w0 = Math.ceil(ctx.measureText(robot.id).width) + 6
    const h0 = 13
    const above = sy - extent - 10
    const below = sy + extent + 10
    const side = extent + 5 + w0 / 2
    const candidates = (
      [
        [sx, above],
        [sx, below],
        [sx + side, sy],
        [sx - side, sy],
        [sx, below + 16],
        [sx, above - 16],
      ] as const
    ).filter(([x, y]) => y > 8 && y < size.height - 8 && x - w0 / 2 > 4 && x + w0 / 2 < size.width - 4)
    const others = [...placed, ...[...bodies].filter(([id]) => id !== robot.id).map(([, b]) => b)]
    const box = ([x, y]: readonly [number, number]): Box => [x - w0 / 2, y - h0 / 2, w0, h0]
    const free = candidates.filter((c) => !others.some((o) => overlap(box(c), o)))
    const [cx, cy] = free.find((c) => inside(box(c), hall)) ?? free[0] ?? candidates[0] ?? [sx, above]
    placed.push(box([cx, cy]))

    ctx.globalAlpha = dimmed(input, robot) ? DIMMED + 0.15 : 1
    // Crisp floor-colored stencil knockout so mono ID reads cleanly over racks/lanes without a card.
    ctx.lineJoin = 'miter'
    ctx.strokeStyle = palette.floor
    ctx.lineWidth = 3
    ctx.strokeText(robot.id, cx, cy)
    ctx.fillStyle = selected ? palette.accent : palette.text
    ctx.fillText(robot.id, cx, cy)
    ctx.globalAlpha = 1
  }

  drawMinimap(ctx, input)
}

const MINIMAP = { width: 156, maxHeight: 100, margin: 10, bottom: 10 }

export function minimapBox(layout: Layout, view: View, size: Size): { box: Box; k: number } | null {
  const [hx0, hy0] = worldToScreen(view, 0, layout.height)
  const [hx1, hy1] = worldToScreen(view, layout.width, 0)
  const tol = 2
  if (hx0 >= -tol && hy0 >= -tol && hx1 <= size.width + tol && hy1 <= size.height + tol) return null
  const k = Math.min(MINIMAP.width / layout.width, MINIMAP.maxHeight / layout.height)
  const w = layout.width * k
  const h = layout.height * k
  if (size.width < w + 4 * MINIMAP.margin || size.height < h + MINIMAP.bottom + 4 * MINIMAP.margin) return null
  return { box: [MINIMAP.margin, size.height - MINIMAP.bottom - h, w, h], k }
}

/** Square 1px tactical inset, 0 radius, zero drop shadow. */
function drawMinimap(ctx: Ctx, input: DrawInput) {
  const { layout, view, size, palette, scene } = input
  const mini = minimapBox(layout, view, size)
  if (!mini) return
  const { box, k } = mini
  const [x0, y0, w, h] = box
  ctx.save()
  ctx.fillStyle = palette.outside
  ctx.fillRect(x0 - 1, y0 - 1, w + 2, h + 2)
  ctx.strokeStyle = palette.floorBorder
  ctx.lineWidth = 1
  ctx.strokeRect(x0 - 0.5, y0 - 0.5, w + 1, h + 1)

  ctx.beginPath()
  ctx.rect(x0, y0, w, h)
  ctx.clip()

  ctx.translate(x0, y0 + h)
  ctx.scale(k, -k)
  ctx.fillStyle = palette.floor
  ctx.fillRect(0, 0, layout.width, layout.height)
  for (const b of layout.boxes) {
    if (b.kind !== 'wall' && b.kind !== 'rack' && b.kind !== 'conveyor') continue
    withPose(ctx, b, () => {
      ctx.fillStyle = b.kind === 'wall' ? palette.wall : palette.rackLine
      rect(ctx, b.length, b.width)
      ctx.fill()
    })
  }
  const s = 3.5 / k
  for (const r of scene.robots) {
    const selected = r.id === input.selectedId
    ctx.globalAlpha = dimmed(input, r) ? DIMMED : 1
    ctx.fillStyle = selected ? palette.accent : STATE_COLORS[r.state]
    ctx.fillRect(r.pose.x - s / 2, r.pose.y - s / 2, s, s)
  }
  ctx.globalAlpha = 1
  const [vx0, vy0] = screenToWorld(view, 0, 0)
  const [vx1, vy1] = screenToWorld(view, size.width, size.height)
  ctx.strokeStyle = palette.accent
  ctx.lineWidth = 1.2 / k
  ctx.strokeRect(vx0, vy1, vx1 - vx0, vy0 - vy1)
  ctx.restore()
}
