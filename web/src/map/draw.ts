// Pure canvas drawing of the warehouse twin. Geometry is drawn in world metres,
// text and markers of constant size in screen pixels.
import { analyzeLidar, safetyFieldBoxes, type LidarHitKind } from '../lib/lidar'
import { fieldStatus } from '../lib/safety'
import type { Forklift, Human, Layout, Load, Point, Pose, RobotState, RobotView, Station } from '../types'
import { FIELD_COLORS, STATE_COLORS, type MapPalette } from './palette'
import { screenToWorld, worldToScreen, type Size, type View } from './transform'

export const LAYER_KEYS = [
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
  /** Robots in this state stand out, the rest fade (legend click). */
  highlightState?: RobotState | null
  /** Source and destination of the selected robot's order. */
  route?: { source: string; destination: string } | null
  /** Choosing a destination on the map: every station label is a target. */
  picking?: boolean
  /** An order picked in the orders list: only its robot (if any) stays bright and only its path is drawn. */
  orderFocus?: { robot: string | null } | null
  /** Plural name of a station kind ("Chargers"), for the group labels shown when zoomed out. */
  kindLabel?: (kind: string) => string
}

// Drawing sizes mirroring openfleet.world.layout / openfleet.common.specs.
const LOAD_SIZE = { pallet: [1.2, 0.8], cart: [1.0, 0.8] } as const
const CARRY_OFFSET = { pallet: 0.6, cart: 0 } as const
const HUMAN_RADIUS = 0.3
const FONT = "'IBM Plex Sans Variable', ui-sans-serif, system-ui, sans-serif"
const MONO = "'IBM Plex Mono', ui-monospace, Menlo, Consolas, monospace"

type Ctx = CanvasRenderingContext2D

const DIMMED = 0.28
const dimmed = (input: DrawInput, robot: RobotView) =>
  (Boolean(input.highlightState) && robot.state !== input.highlightState) || (input.orderFocus != null && robot.id !== input.orderFocus.robot)

/** Where a station's label sits, in world metres: between the stop node and the load slot. */
export function stationAnchor(layout: Layout, st: Station): Point | null {
  const node = layout.nodes[st.node]
  if (!node) return null
  return st.load_pose ? [(node[0] + st.load_pose[0]) / 2, (node[1] + st.load_pose[1]) / 2] : node
}

function withPose(ctx: Ctx, pose: Pose, draw: () => void) {
  ctx.save()
  ctx.translate(pose.x, pose.y)
  ctx.rotate(pose.theta)
  draw()
  ctx.restore()
}

function rect(ctx: Ctx, length: number, width: number, radius = 0, cx = 0) {
  ctx.beginPath()
  ctx.roundRect(cx - length / 2, -width / 2, length, width, radius)
}

export function drawMap(ctx: Ctx, input: DrawInput) {
  const { view, size, dpr, palette, layers, layout, scene } = input
  const px = 1 / view.scale // one CSS pixel in metres

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.fillStyle = palette.outside
  ctx.fillRect(0, 0, size.width, size.height)

  ctx.save()
  ctx.translate(view.offsetX, view.offsetY)
  ctx.scale(view.scale, -view.scale)

  drawFloor(ctx, input, px)
  if (layers.zones) drawZones(ctx, layout, palette, px)
  if (layers.lanes) drawLanes(ctx, layout, palette, px)
  if (layers.nodes) drawNodes(ctx, layout, palette, px)
  drawBoxes(ctx, layout, palette, px)
  if (layers.stations) drawStationSlots(ctx, layout, palette, px)
  if (layers.loads) {
    for (const load of scene.loads) if (!load.carriedBy) drawLoad(ctx, load, load, palette, px, 1)
  }
  if (layers.safety) {
    for (const r of scene.robots) {
      ctx.globalAlpha = dimmed(input, r) ? DIMMED : 1
      drawSafety(ctx, r, px)
    }
    ctx.globalAlpha = 1
  }
  if (layers.paths) drawPaths(ctx, input, px)
  if (layers.lidar) drawLidar(ctx, input, px)
  if (layers.forklifts) for (const f of scene.forklifts) drawForklift(ctx, f, palette, px)
  if (layers.humans) for (const h of scene.humans) drawHuman(ctx, h, palette, px)
  if (layers.ghost) for (const r of scene.robots) drawGhost(ctx, r, palette, px)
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
        drawLoad(ctx, load, pose, palette, px, 0.65)
      }
    }
  }
  if (layers.detections) drawDetections(ctx, input, px)
  ctx.restore()

  drawLabels(ctx, input)
}

function drawFloor(ctx: Ctx, { layout, view, palette }: DrawInput, px: number) {
  ctx.fillStyle = palette.floor
  ctx.fillRect(0, 0, layout.width, layout.height)
  const step = view.scale >= 24 ? 1 : 5
  ctx.lineWidth = px
  for (let x = 0; x <= layout.width; x += step) {
    ctx.strokeStyle = x % 5 === 0 ? palette.gridMajor : palette.grid
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, layout.height)
    ctx.stroke()
  }
  for (let y = 0; y <= layout.height; y += step) {
    ctx.strokeStyle = y % 5 === 0 ? palette.gridMajor : palette.grid
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(layout.width, y)
    ctx.stroke()
  }
}

function zoneColor(kind: string, palette: MapPalette) {
  if (kind === 'pedestrian') return palette.zonePedestrian
  if (kind === 'docking') return palette.zoneDocking
  return palette.zoneSpeed
}

function drawZones(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  for (const zone of layout.zones) {
    const color = zoneColor(zone.kind, palette)
    ctx.beginPath()
    zone.polygon.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)))
    ctx.closePath()
    ctx.fillStyle = color
    ctx.globalAlpha = 0.09
    ctx.fill()
    ctx.globalAlpha = 0.45
    ctx.strokeStyle = color
    ctx.lineWidth = px
    ctx.setLineDash([6 * px, 4 * px])
    ctx.stroke()
    ctx.setLineDash([])
    ctx.globalAlpha = 1
  }
}

function drawLanes(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  ctx.strokeStyle = palette.lane
  ctx.lineWidth = 1.5 * px
  ctx.beginPath()
  for (const [a, b] of layout.edges) {
    const from = layout.nodes[a]
    const to = layout.nodes[b]
    if (!from || !to) continue
    ctx.moveTo(from[0], from[1])
    ctx.lineTo(to[0], to[1])
  }
  ctx.stroke()
}

function drawNodes(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  ctx.fillStyle = palette.node
  for (const [x, y] of Object.values(layout.nodes)) {
    ctx.beginPath()
    ctx.arc(x, y, 2.5 * px, 0, Math.PI * 2)
    ctx.fill()
  }
}

function drawBoxes(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  const fill = {
    wall: palette.wall,
    rack: palette.rack,
    column: palette.column,
    conveyor: palette.conveyor,
    charger: palette.charger,
    kitting: palette.kitting,
    dock_door: palette.dockDoor,
  }
  for (const box of layout.boxes) {
    withPose(ctx, box, () => {
      ctx.fillStyle = fill[box.kind] ?? palette.column
      rect(ctx, box.length, box.width)
      ctx.fill()
      ctx.lineWidth = px
      if (box.kind === 'rack') {
        // Upright frames every bay.
        ctx.strokeStyle = palette.rackLine
        ctx.stroke()
        ctx.beginPath()
        for (let x = -box.length / 2 + 2.3; x < box.length / 2 - 0.2; x += 2.3) {
          ctx.moveTo(x, -box.width / 2)
          ctx.lineTo(x, box.width / 2)
        }
        ctx.stroke()
      } else if (box.kind === 'conveyor') {
        ctx.strokeStyle = palette.conveyorLine
        ctx.stroke()
        ctx.beginPath()
        for (let x = -box.length / 2 + 0.35; x < box.length / 2; x += 0.35) {
          ctx.moveTo(x, -box.width / 2 + 0.1)
          ctx.lineTo(x, box.width / 2 - 0.1)
        }
        ctx.stroke()
      }
    })
  }
}

function drawStationSlots(ctx: Ctx, layout: Layout, palette: MapPalette, px: number) {
  ctx.strokeStyle = palette.station
  ctx.lineWidth = px
  ctx.globalAlpha = 0.5
  for (const st of Object.values(layout.stations)) {
    const node = layout.nodes[st.node]
    if (st.kind === 'park' && node) {
      ctx.setLineDash([3 * px, 3 * px])
      ctx.strokeRect(node[0] - 0.7, node[1] - 0.7, 1.4, 1.4)
      ctx.setLineDash([])
    }
    if (!st.load_pose || st.load_kind === 'none') continue
    const [x, y, theta] = st.load_pose
    const [length, width] = LOAD_SIZE[st.load_kind]
    withPose(ctx, { x, y, theta }, () => {
      ctx.setLineDash([3 * px, 3 * px])
      rect(ctx, length + 0.2, width + 0.2)
      ctx.stroke()
      ctx.setLineDash([])
    })
  }
  ctx.globalAlpha = 1
}

function drawLoad(ctx: Ctx, load: Load, pose: Pose, palette: MapPalette, px: number, alpha: number) {
  const [length, width] = LOAD_SIZE[load.kind]
  withPose(ctx, pose, () => {
    ctx.globalAlpha = alpha
    ctx.fillStyle = load.kind === 'pallet' ? palette.pallet : palette.cart
    rect(ctx, length, width, 0.03)
    ctx.fill()
    ctx.globalAlpha = 1
    ctx.strokeStyle = palette.loadEdge
    ctx.lineWidth = px
    ctx.stroke()
    ctx.beginPath()
    if (load.kind === 'pallet') {
      for (const y of [-width / 4, width / 4]) {
        ctx.moveTo(-length / 2, y)
        ctx.lineTo(length / 2, y)
      }
    } else {
      ctx.moveTo(-length / 2, -width / 2)
      ctx.lineTo(length / 2, width / 2)
    }
    ctx.stroke()
  })
}

function drawSafety(ctx: Ctx, robot: RobotView, px: number) {
  const { length, width } = robot.footprint
  // Standing still (e.g. at a charger) the occupied protective field stops nothing: draw it neutral.
  const standby = fieldStatus(robot) === 'standby'
  const active = robot.safety.field
  const base = ctx.globalAlpha
  const boxes = safetyFieldBoxes(robot)
  withPose(ctx, robot.pose, () => {
    for (const { field, front, side, rear, dir } of boxes) {
      const on = active === field && !standby
      const color = on ? FIELD_COLORS[field] : '#8b98a9'
      const totalLen = length + front + rear
      const cx = (dir * (front - rear)) / 2
      rect(ctx, totalLen, width + 2 * side, Math.min(side + 0.12, 0.45), cx)
      if (on) {
        ctx.globalAlpha = 0.18 * base
        ctx.fillStyle = color
        ctx.fill()
      }
      ctx.globalAlpha = (on ? 0.95 : standby && active === field ? 0.5 : 0.22) * base
      ctx.strokeStyle = color
      ctx.lineWidth = (on ? 1.8 : 1) * px
      ctx.stroke()
    }
    ctx.globalAlpha = base
  })
}

function drawPaths(ctx: Ctx, input: DrawInput, px: number) {
  const { scene, selectedId } = input
  ctx.lineJoin = 'round'
  ctx.lineCap = 'round'
  for (const robot of scene.robots) {
    const end = robot.path.at(-1)
    if (!end) continue
    if (input.orderFocus && robot.id !== input.orderFocus.robot) continue
    const selected = robot.id === selectedId
    ctx.strokeStyle = STATE_COLORS[robot.state]
    ctx.fillStyle = STATE_COLORS[robot.state]
    ctx.globalAlpha = selected ? 1 : selectedId || dimmed(input, robot) ? 0.3 : 0.65
    ctx.lineWidth = (selected ? 3 : 2) * px
    ctx.setLineDash([7 * px, 5 * px])
    ctx.beginPath()
    ctx.moveTo(robot.pose.x, robot.pose.y)
    for (const [x, y] of robot.path) ctx.lineTo(x, y)
    ctx.stroke()
    ctx.setLineDash([])
    ctx.beginPath()
    ctx.arc(end[0], end[1], 4 * px, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.globalAlpha = 1
}

/** Lidar and detections follow the selection; with nothing selected, show the whole fleet. */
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
  const baseR = (single ? 2.4 : 1.9) * px
  ctx.lineWidth = px
  for (const robot of robots) {
    if (!robot.scan.length) continue
    const summary = analyzeLidar(robot)
    // Rays only for a single selected robot; showing rays for the whole fleet clutters the map.
    if (single) {
      ctx.strokeStyle = input.palette.lidar
      ctx.globalAlpha = 0.14
      ctx.beginPath()
      for (const pt of summary.points) {
        ctx.moveTo(robot.pose.x, robot.pose.y)
        ctx.lineTo(pt.wx, pt.wy)
      }
      ctx.stroke()
    }

    ctx.globalAlpha = 0.9
    for (const pt of summary.points) {
      const r = pt.kind === 'static' ? baseR : baseR * 1.35
      ctx.fillStyle = lidarColor(pt.kind, input.palette)
      ctx.beginPath()
      ctx.arc(pt.wx, pt.wy, r, 0, Math.PI * 2)
      ctx.fill()
    }
  }
  ctx.globalAlpha = 1
}

function drawDetections(ctx: Ctx, input: DrawInput, px: number) {
  ctx.strokeStyle = input.palette.lidar
  ctx.lineWidth = 1.5 * px
  const r = 6 * px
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

function drawForklift(ctx: Ctx, f: Forklift, palette: MapPalette, px: number) {
  withPose(ctx, f, () => {
    ctx.fillStyle = palette.forklift
    rect(ctx, f.length * 0.65, f.width, 0.15, -f.length * 0.175)
    ctx.fill()
    ctx.strokeStyle = palette.forklift
    ctx.lineWidth = Math.max(2 * px, 0.1)
    ctx.beginPath()
    for (const y of [-f.width / 4, f.width / 4]) {
      ctx.moveTo(f.length * 0.15, y)
      ctx.lineTo(f.length / 2, y)
    }
    ctx.stroke()
  })
}

function drawHuman(ctx: Ctx, h: Human, palette: MapPalette, px: number) {
  const r = Math.max(HUMAN_RADIUS, 4 * px)
  withPose(ctx, h, () => {
    ctx.fillStyle = palette.human
    ctx.beginPath()
    ctx.arc(0, 0, r, 0, Math.PI * 2)
    ctx.fill()
    ctx.strokeStyle = palette.human
    ctx.lineWidth = 2 * px
    ctx.beginPath()
    ctx.moveTo(r, 0)
    ctx.lineTo(r * 1.9, 0)
    ctx.stroke()
  })
}

function drawGhost(ctx: Ctx, robot: RobotView, palette: MapPalette, px: number) {
  if (!robot.truePose) return
  const { length, width } = robot.footprint
  ctx.strokeStyle = palette.ghost
  ctx.lineWidth = 1.2 * px
  ctx.globalAlpha = 0.75
  withPose(ctx, robot.truePose, () => {
    ctx.setLineDash([4 * px, 3 * px])
    rect(ctx, length, width, 0.1)
    ctx.stroke()
    ctx.setLineDash([])
  })
  ctx.beginPath()
  ctx.moveTo(robot.pose.x, robot.pose.y)
  ctx.lineTo(robot.truePose.x, robot.truePose.y)
  ctx.stroke()
  ctx.globalAlpha = 1
}

function drawRobot(ctx: Ctx, robot: RobotView, selected: boolean, palette: MapPalette, px: number, highlighted = false) {
  const { length, width } = robot.footprint
  const color = STATE_COLORS[robot.state]
  withPose(ctx, robot.pose, () => {
    if (highlighted) {
      rect(ctx, length + 0.7, width + 0.7, 0.35)
      ctx.strokeStyle = color
      ctx.lineWidth = 2 * px
      ctx.setLineDash([4 * px, 3 * px])
      ctx.stroke()
      ctx.setLineDash([])
    }
    if (selected) {
      // One frame in the accent colour, whatever the state, never smaller than ~30 px across:
      // it reads the same in the plant view and when following.
      const base = ctx.globalAlpha
      const pad = Math.max(0.55, 15 * px - Math.min(length, width) / 2)
      rect(ctx, length + 2 * pad, width + 2 * pad, Math.min(pad, 0.6))
      ctx.fillStyle = palette.accent
      ctx.globalAlpha = 0.2 * base
      ctx.fill()
      ctx.globalAlpha = base
      ctx.strokeStyle = palette.accent
      ctx.lineWidth = 2 * px
      ctx.stroke()
    }
    // Drop shadow so robots lift off the floor plan.
    ctx.save()
    ctx.shadowColor = 'rgba(0, 0, 0, 0.35)'
    ctx.shadowBlur = 3
    rect(ctx, length, width, 0.14)
    ctx.fillStyle = color
    ctx.fill()
    ctx.restore()
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)'
    ctx.lineWidth = 1.2 * px
    ctx.stroke()
    // Heading chevron.
    ctx.beginPath()
    ctx.moveTo(length / 2 - 0.08, 0)
    ctx.lineTo(length / 2 - 0.38, width * 0.28)
    ctx.lineTo(length / 2 - 0.38, -width * 0.28)
    ctx.closePath()
    ctx.fillStyle = '#ffffff'
    ctx.fill()
  })
}

/** A text label on a solid background; returns its box so other labels can keep clear of it. */
function pill(
  ctx: Ctx,
  text: string,
  x: number,
  y: number,
  palette: MapPalette,
  color: string,
  outline?: { color: string; dashed?: boolean },
): Box {
  const w = ctx.measureText(text).width + 8
  ctx.fillStyle = palette.labelBg
  ctx.beginPath()
  ctx.rect(x - w / 2, y - 7, w, 14)
  ctx.fill()
  if (outline) {
    ctx.strokeStyle = outline.color
    ctx.lineWidth = outline.dashed ? 1 : 1.5
    if (outline.dashed) ctx.setLineDash([3, 2])
    ctx.strokeRect(x - w / 2 - 0.5, y - 7.5, w + 1, 15)
    ctx.setLineDash([])
  }
  ctx.fillStyle = color
  ctx.fillText(text, x, y + 0.5)
  return [x - w / 2, y - 7, w, 14]
}

type Box = [x: number, y: number, w: number, h: number]
const inside = (a: Box, b: Box) => a[0] >= b[0] && a[1] >= b[1] && a[0] + a[2] <= b[0] + b[2] && a[1] + a[3] <= b[1] + b[3]
const overlap = (a: Box, b: Box) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]

/** Neighbouring stations of one kind closer than this (metres) form a group. */
const GROUP_GAP = 7

/**
 * Name each group of coded stations once ("CHARGERS" over C1 C2 C3), on the side facing the
 * middle of the hall. Groups of one keep just their code; the tooltip has the full name.
 */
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
  ctx.font = `600 9px ${FONT}`
  ctx.letterSpacing = '0.08em'
  for (const g of groups) {
    if (g.length < 2) continue
    const x0 = Math.min(...g.map((s) => s.box[0]))
    const x1 = Math.max(...g.map((s) => s.box[0] + s.box[2]))
    const y0 = Math.min(...g.map((s) => s.box[1]))
    const y1 = Math.max(...g.map((s) => s.box[1] + s.box[3]))
    const text = kindLabel(g[0].kind).toUpperCase()
    const w = ctx.measureText(text).width + 8
    const cx = (x0 + x1) / 2
    const upper = (y0 + y1) / 2 < hall[1] + hall[3] / 2
    const options = upper ? [y1 + 8, y0 - 8] : [y0 - 8, y1 + 8]
    const clear = (yy: number, boxes: Box[]) => !boxes.some((o) => overlap([cx - w / 2, yy - 6, w, 12], o))
    // Never over a robot; over another label only as a last resort.
    const y = options.find((yy) => clear(yy, placed) && clear(yy, robots)) ?? options.find((yy) => clear(yy, robots))
    if (y === undefined) continue
    ctx.fillStyle = palette.labelBg
    ctx.fillRect(cx - w / 2, y - 6, w, 12)
    ctx.fillStyle = palette.textMuted
    ctx.fillText(text, cx, y + 0.5)
    placed.push([cx - w / 2, y - 6, w, 12])
  }
  ctx.restore()
}

function drawLabels(ctx: Ctx, input: DrawInput) {
  const { view, size, palette, layers, layout, scene, lang } = input
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'

  // Boxes robot labels must keep clear of: zone and station names, and the robots themselves.
  const placed: Box[] = []
  const [hx0, hy0] = worldToScreen(view, 0, layout.height)
  const [hx1, hy1] = worldToScreen(view, layout.width, 0)
  const hall: Box = [hx0, hy0, hx1 - hx0, hy1 - hy0]
  const bodies = new Map<string, Box>()
  for (const robot of scene.robots) {
    const [sx, sy] = worldToScreen(view, robot.pose.x, robot.pose.y)
    const r = (Math.hypot(robot.footprint.length, robot.footprint.width) / 2) * view.scale
    bodies.set(robot.id, [sx - r, sy - r, 2 * r, 2 * r])
  }

  if (layers.zones) {
    ctx.font = `600 10px ${FONT}`
    for (const zone of layout.zones) {
      if (zone.max_speed == null) continue
      const xs = zone.polygon.map((p) => p[0])
      const ys = zone.polygon.map((p) => p[1])
      const [sx, sy] = worldToScreen(view, Math.min(...xs), Math.max(...ys))
      const text = `≤ ${zone.max_speed} m/s`
      placed.push(pill(ctx, text, sx + ctx.measureText(text).width / 2 + 7, sy + 10, palette, zoneColor(zone.kind, palette)))
    }
  }

  if (layers.stations) {
    ctx.font = `600 11px ${FONT}`
    // Stations shown by their code (zoomed out), by kind: they get a group name ("Chargers").
    const coded: { kind: string; x: number; y: number; box: Box }[] = []
    for (const st of Object.values(layout.stations)) {
      const anchor = stationAnchor(layout, st)
      if (!anchor) continue
      const [sx, sy] = worldToScreen(view, anchor[0], anchor[1])
      const label = lang === 'es' ? st.label_es : st.label_en
      // Neighbouring stations are ~3 m apart: use initial + number when zoomed out.
      // Production lines are far apart, so they always keep their full name.
      const fits = st.kind === 'line' || ctx.measureText(label).width + 8 <= 2.9 * view.scale
      const text = fits ? label : `${label.charAt(0)}${st.id.split('_')[1] ?? ''}`
      // Destination: solid outline and bright text; source: dashed and muted, so the direction reads at a glance.
      const destination = input.route?.destination === st.id
      const source = !destination && input.route?.source === st.id
      const outline = destination
        ? { color: palette.selection }
        : source
          ? { color: palette.textMuted, dashed: true }
          : input.picking
            ? { color: palette.station }
            : undefined
      const box = pill(ctx, text, sx, sy, palette, destination ? palette.text : palette.station, outline)
      placed.push(box)
      if (!fits) coded.push({ kind: st.kind, x: anchor[0], y: anchor[1], box })
    }
    if (input.kindLabel) drawGroupLabels(ctx, coded, hall, placed, [...bodies.values()], palette, input.kindLabel)
  }

  if (layers.nodes && view.scale >= 30) {
    ctx.font = `10px ${FONT}`
    ctx.fillStyle = palette.textMuted
    for (const [name, [x, y]] of Object.entries(layout.nodes)) {
      const [sx, sy] = worldToScreen(view, x, y)
      ctx.fillText(name, sx, sy - 10)
    }
  }

  if (layers.detections && view.scale >= 18) {
    ctx.font = `10px ${FONT}`
    for (const robot of focusRobots(input)) {
      for (const d of robot.detections) {
        const [sx, sy] = worldToScreen(view, d.x, d.y)
        pill(ctx, `${input.classLabel(d.cls)} ${Math.round(d.conf * 100)}%`, sx, sy - 15, palette, palette.text)
      }
    }
  }

  // Robot id + battery bar. Labels are placed greedily (selected robot first) around the robot,
  // keeping clear of station names, robot bodies and earlier labels; a far placement gets a leader line.
  ctx.font = `600 11px ${MONO}`
  // Loads waiting at a station (e.g. the pallet a robot is docking to) must stay readable too.
  if (layers.loads) {
    for (const load of scene.loads) {
      if (load.carriedBy) continue
      const [sx, sy] = worldToScreen(view, load.x, load.y)
      const r = (Math.hypot(...LOAD_SIZE[load.kind]) / 2) * view.scale
      placed.push([sx - r, sy - r, 2 * r, 2 * r])
    }
  }
  const ordered = [...scene.robots].sort((a, b) => Number(b.id === input.selectedId) - Number(a.id === input.selectedId))
  for (const robot of ordered) {
    const [sx, sy] = worldToScreen(view, robot.pose.x, robot.pose.y)
    const half = (Math.hypot(robot.footprint.length, robot.footprint.width) / 2) * view.scale
    const extent = Math.min(half, robot.footprint.length * view.scale * 0.5)
    const selected = input.selectedId === robot.id
    const w0 = ctx.measureText(robot.id).width + 16
    const above = sy - extent - 19
    const below = sy + extent + 12
    const side = extent + 6 + w0 / 2
    // [centre x, label middle y]: above, below, beside, then further out vertically.
    const candidates = (
      [
        [sx, above],
        [sx, below],
        [sx + side, sy - 4],
        [sx - side, sy - 4],
        [sx, below + 24],
        [sx, above - 24],
        [sx, below + 48],
        [sx, above - 48],
      ] as const
    ).filter(([x, y]) => y > 10 && y < size.height - 16 && x - w0 / 2 > 0 && x + w0 / 2 < size.width)
    const others = [...placed, ...[...bodies].filter(([id]) => id !== robot.id).map(([, b]) => b)]
    const box = ([x, y]: readonly [number, number]): Box => [x - w0 / 2, y - 8, w0, 23]
    const free = candidates.filter((c) => !others.some((o) => overlap(box(c), o)))
    // Robots along a wall (chargers, docks) would otherwise put their label outside the hall.
    const [cx, top] = free.find((c) => inside(box(c), hall)) ?? free[0] ?? candidates[0] ?? [sx, above]
    placed.push(box([cx, top]))
    ctx.globalAlpha = dimmed(input, robot) ? DIMMED + 0.2 : 1
    if (cx === sx && (top < above - 4 || top > below + 4)) {
      ctx.strokeStyle = palette.textMuted
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(sx, top < sy ? top + 14 : top - 8)
      ctx.lineTo(sx, top < sy ? sy - extent - 2 : sy + extent + 2)
      ctx.stroke()
    }
    ctx.fillStyle = palette.labelBg
    ctx.fillRect(cx - w0 / 2, top - 8, w0, 16)
    if (selected) {
      ctx.strokeStyle = palette.accent
      ctx.lineWidth = 1.5
      ctx.strokeRect(cx - w0 / 2 + 0.75, top - 7.25, w0 - 1.5, 14.5)
    }
    ctx.fillStyle = STATE_COLORS[robot.state]
    ctx.fillRect(cx - w0 / 2, top - 8, 4, 16)
    ctx.fillStyle = palette.text
    ctx.fillText(robot.id, cx + 2, top + 0.5)
    const soc = Math.min(1, Math.max(0, robot.battery.soc))
    ctx.fillStyle = palette.labelBg
    ctx.fillRect(cx - w0 / 2, top + 8, w0, 3)
    ctx.fillStyle = soc < 0.2 ? '#e5484d' : soc < 0.4 ? '#e8a822' : '#3fb24f'
    ctx.fillRect(cx - w0 / 2, top + 8, Math.max(2, w0 * soc), 3)
    ctx.globalAlpha = 1
  }

  // Scale bar.
  const metres = view.scale > 60 ? 1 : view.scale > 20 ? 2 : 5
  const length = metres * view.scale
  const x = 12
  const y = size.height - 12
  ctx.strokeStyle = palette.textMuted
  ctx.lineWidth = 1.5
  ctx.beginPath()
  ctx.moveTo(x, y - 4)
  ctx.lineTo(x, y)
  ctx.lineTo(x + length, y)
  ctx.lineTo(x + length, y - 4)
  ctx.stroke()
  ctx.font = `10px ${MONO}`
  ctx.fillStyle = palette.textMuted
  ctx.fillText(`${metres} m`, x + length / 2, y - 7)

  drawMinimap(ctx, input)
}

const MINIMAP = { width: 160, maxHeight: 110, margin: 12, bottom: 38 }

/**
 * Where the overview inset sits (CSS pixels, with its scale), or null while the whole hall is in
 * view. It shows up once zoomed in or following, so the operator never loses the plant.
 */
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

function drawMinimap(ctx: Ctx, input: DrawInput) {
  const { layout, view, size, palette, scene } = input
  const mini = minimapBox(layout, view, size)
  if (!mini) return
  const { box, k } = mini
  const [x0, y0, w, h] = box
  ctx.save()
  ctx.fillStyle = palette.labelBg
  ctx.fillRect(x0 - 3, y0 - 3, w + 6, h + 6)
  ctx.strokeStyle = palette.textMuted
  ctx.globalAlpha = 0.6
  ctx.lineWidth = 1
  ctx.strokeRect(x0 - 2.5, y0 - 2.5, w + 5, h + 5)
  ctx.globalAlpha = 1
  ctx.beginPath()
  ctx.rect(x0, y0, w, h)
  ctx.clip()
  // World metres inside the inset, y up.
  ctx.translate(x0, y0 + h)
  ctx.scale(k, -k)
  ctx.fillStyle = palette.floor
  ctx.fillRect(0, 0, layout.width, layout.height)
  for (const b of layout.boxes) {
    if (b.kind !== 'wall' && b.kind !== 'rack' && b.kind !== 'conveyor') continue
    withPose(ctx, b, () => {
      ctx.fillStyle = b.kind === 'wall' ? palette.wall : palette.rack
      rect(ctx, b.length, b.width)
      ctx.fill()
    })
  }
  const dot = 2.6 / k
  for (const r of scene.robots) {
    const selected = r.id === input.selectedId
    ctx.globalAlpha = dimmed(input, r) ? DIMMED : 1
    ctx.beginPath()
    ctx.arc(r.pose.x, r.pose.y, selected ? dot * 1.4 : dot, 0, Math.PI * 2)
    ctx.fillStyle = STATE_COLORS[r.state]
    ctx.fill()
    if (selected) {
      ctx.strokeStyle = palette.accent
      ctx.lineWidth = 1.5 / k
      ctx.stroke()
    }
  }
  ctx.globalAlpha = 1
  // The part of the hall on screen.
  const [vx0, vy0] = screenToWorld(view, 0, 0)
  const [vx1, vy1] = screenToWorld(view, size.width, size.height)
  ctx.strokeStyle = palette.accent
  ctx.lineWidth = 1.5 / k
  ctx.fillStyle = palette.accent
  ctx.globalAlpha = 0.12
  ctx.fillRect(vx0, vy1, vx1 - vx0, vy0 - vy1)
  ctx.globalAlpha = 1
  ctx.strokeRect(vx0, vy1, vx1 - vx0, vy0 - vy1)
  ctx.restore()
}
