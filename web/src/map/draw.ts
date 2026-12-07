// Pure canvas drawing of the warehouse twin. Geometry is drawn in world metres,
// text and markers of constant size in screen pixels.
import type { Forklift, Human, Layout, Load, Pose, RobotView } from '../types'
import { FIELD_COLORS, STATE_COLORS, type MapPalette } from './palette'
import { worldToScreen, type Size, type View } from './transform'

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
}

// Drawing sizes mirroring openfleet.world.layout / openfleet.common.specs.
const LOAD_SIZE = { pallet: [1.2, 0.8], cart: [1.0, 0.8] } as const
const CARRY_OFFSET = { pallet: 0.6, cart: 0 } as const
// Schematic safety field fallback margins when the backend does not report field lengths.
const PROTECTIVE_MARGIN = 0.4
const WARNING_MARGIN = 1.2
const PROTECTIVE_SIDE = 0.12
const WARNING_SIDE = 0.32
const HUMAN_RADIUS = 0.3
const FONT = "'Inter Variable', ui-sans-serif, system-ui, sans-serif"

type Ctx = CanvasRenderingContext2D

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
  if (layers.safety) for (const r of scene.robots) drawSafety(ctx, r, px)
  if (layers.paths) drawPaths(ctx, input, px)
  if (layers.lidar) drawLidar(ctx, input, px)
  if (layers.forklifts) for (const f of scene.forklifts) drawForklift(ctx, f, palette, px)
  if (layers.humans) for (const h of scene.humans) drawHuman(ctx, h, palette, px)
  if (layers.ghost) for (const r of scene.robots) drawGhost(ctx, r, palette, px)
  for (const robot of scene.robots) {
    drawRobot(ctx, robot, input.selectedId === robot.id, palette, px)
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
  const active = robot.safety.field
  const protLen = robot.safety.protectiveLength
  const warnLen = robot.safety.warningLength
  const hasDynamic = typeof protLen === 'number' && Number.isFinite(protLen) && typeof warnLen === 'number' && Number.isFinite(warnLen)
  const dir = robot.velocity.v < -0.02 ? -1 : 1
  withPose(ctx, robot.pose, () => {
    const specs = hasDynamic
      ? ([
          ['warning', warnLen, WARNING_SIDE, 0.25],
          ['protective', protLen, PROTECTIVE_SIDE, 0.12],
        ] as const)
      : ([
          ['warning', WARNING_MARGIN, WARNING_MARGIN, WARNING_MARGIN],
          ['protective', PROTECTIVE_MARGIN, PROTECTIVE_MARGIN, PROTECTIVE_MARGIN],
        ] as const)
    for (const [field, front, side, rear] of specs) {
      const on = active === field
      const color = on ? FIELD_COLORS[field] : '#8b98a9'
      const totalLen = length + front + rear
      const cx = (dir * (front - rear)) / 2
      rect(ctx, totalLen, width + 2 * side, Math.min(side + 0.12, 0.45), cx)
      if (on) {
        ctx.globalAlpha = 0.18
        ctx.fillStyle = color
        ctx.fill()
      }
      ctx.globalAlpha = on ? 0.95 : 0.22
      ctx.strokeStyle = color
      ctx.lineWidth = (on ? 1.8 : 1) * px
      ctx.stroke()
    }
    ctx.globalAlpha = 1
  })
}

function drawPaths(ctx: Ctx, { scene, selectedId }: DrawInput, px: number) {
  ctx.lineJoin = 'round'
  ctx.lineCap = 'round'
  for (const robot of scene.robots) {
    const end = robot.path.at(-1)
    if (!end) continue
    const selected = robot.id === selectedId
    ctx.strokeStyle = STATE_COLORS[robot.state]
    ctx.fillStyle = STATE_COLORS[robot.state]
    ctx.globalAlpha = selected ? 1 : selectedId ? 0.3 : 0.65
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

function drawLidar(ctx: Ctx, input: DrawInput, px: number) {
  ctx.fillStyle = input.palette.lidar
  ctx.globalAlpha = 0.85
  const s = 2.2 * px
  for (const robot of focusRobots(input)) {
    for (const [x, y] of robot.scan) ctx.fillRect(x - s / 2, y - s / 2, s, s)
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

function drawRobot(ctx: Ctx, robot: RobotView, selected: boolean, palette: MapPalette, px: number) {
  const { length, width } = robot.footprint
  const color = STATE_COLORS[robot.state]
  withPose(ctx, robot.pose, () => {
    if (selected) {
      rect(ctx, length + 1.1, width + 1.1, 0.5)
      ctx.fillStyle = color
      ctx.globalAlpha = 0.22
      ctx.fill()
      ctx.globalAlpha = 1
      rect(ctx, length + 0.35, width + 0.35, 0.25)
      ctx.strokeStyle = palette.selection
      ctx.lineWidth = 2 * px
      ctx.stroke()
    }
    // Drop shadow so robots lift off the floor plan.
    ctx.save()
    ctx.shadowColor = 'rgba(0, 0, 0, 0.45)'
    ctx.shadowBlur = 6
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

function pill(ctx: Ctx, text: string, x: number, y: number, palette: MapPalette, color: string) {
  const w = ctx.measureText(text).width + 8
  ctx.fillStyle = palette.labelBg
  ctx.beginPath()
  ctx.roundRect(x - w / 2, y - 7, w, 14, 3)
  ctx.fill()
  ctx.fillStyle = color
  ctx.fillText(text, x, y + 0.5)
}

function drawLabels(ctx: Ctx, input: DrawInput) {
  const { view, size, palette, layers, layout, scene, lang } = input
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'

  if (layers.zones) {
    ctx.font = `600 10px ${FONT}`
    for (const zone of layout.zones) {
      if (zone.max_speed == null) continue
      const xs = zone.polygon.map((p) => p[0])
      const ys = zone.polygon.map((p) => p[1])
      const [sx, sy] = worldToScreen(view, Math.min(...xs), Math.max(...ys))
      const text = `≤ ${zone.max_speed} m/s`
      pill(ctx, text, sx + ctx.measureText(text).width / 2 + 7, sy + 10, palette, zoneColor(zone.kind, palette))
    }
  }

  if (layers.stations) {
    ctx.font = `600 11px ${FONT}`
    for (const st of Object.values(layout.stations)) {
      const node = layout.nodes[st.node]
      if (!node) continue
      const x = st.load_pose ? (node[0] + st.load_pose[0]) / 2 : node[0]
      const y = st.load_pose ? (node[1] + st.load_pose[1]) / 2 : node[1]
      const [sx, sy] = worldToScreen(view, x, y)
      const label = lang === 'es' ? st.label_es : st.label_en
      // Neighbouring stations are ~3 m apart: use initial + number when zoomed out.
      // Production lines are far apart, so they always keep their full name.
      const fits = st.kind === 'line' || ctx.measureText(label).width + 8 <= 2.9 * view.scale
      const text = fits ? label : `${label.charAt(0)}${st.id.split('_')[1] ?? ''}`
      pill(ctx, text, sx, sy, palette, palette.station)
    }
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

  // Robot id + battery bar. Labels are placed greedily (selected robot first) and
  // nudged upwards, with a leader line, when they would cover another label.
  ctx.font = `700 11px ${FONT}`
  const placed: [number, number, number, number][] = []
  const overlaps = (x: number, y: number, w: number, h: number) =>
    placed.some(([px0, py0, pw, ph]) => x < px0 + pw && px0 < x + w && y < py0 + ph && py0 < y + h)
  const ordered = [...scene.robots].sort((a, b) => Number(b.id === input.selectedId) - Number(a.id === input.selectedId))
  for (const robot of ordered) {
    const [sx, sy] = worldToScreen(view, robot.pose.x, robot.pose.y)
    const half = (Math.hypot(robot.footprint.length, robot.footprint.width) / 2) * view.scale
    const extent = Math.min(half, robot.footprint.length * view.scale * 0.5)
    const selected = input.selectedId === robot.id
    const w0 = ctx.measureText(robot.id).width + 20
    // Above, below, then further out on either side; stay inside the canvas.
    const above = sy - extent - 19
    const below = sy + extent + 12
    const candidates = [above, below, above - 24, below + 24, above - 48].filter((y) => y > 10 && y < size.height - 16)
    const top = candidates.find((y) => !overlaps(sx - w0 / 2, y - 8, w0, 23)) ?? candidates[0] ?? above
    placed.push([sx - w0 / 2, top - 8, w0, 23])
    if (top < above - 4 || top > below + 4) {
      ctx.strokeStyle = palette.textMuted
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(sx, top < sy ? top + 14 : top - 8)
      ctx.lineTo(sx, top < sy ? sy - extent - 2 : sy + extent + 2)
      ctx.stroke()
    }
    ctx.fillStyle = selected ? STATE_COLORS[robot.state] : palette.labelBg
    ctx.beginPath()
    ctx.roundRect(sx - w0 / 2, top - 8, w0, 16, 8)
    ctx.fill()
    ctx.fillStyle = selected ? '#ffffff' : STATE_COLORS[robot.state]
    ctx.beginPath()
    ctx.arc(sx - w0 / 2 + 8, top, 3, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = selected ? '#ffffff' : palette.text
    ctx.fillText(robot.id, sx + 5, top + 0.5)
    const w = 30
    const soc = Math.min(1, Math.max(0, robot.battery.soc))
    ctx.fillStyle = palette.labelBg
    ctx.beginPath()
    ctx.roundRect(sx - w / 2 - 1, top + 9, w + 2, 5, 2.5)
    ctx.fill()
    ctx.fillStyle = soc < 0.2 ? '#e5484d' : soc < 0.4 ? '#f5b428' : '#19b83a'
    ctx.beginPath()
    ctx.roundRect(sx - w / 2, top + 10, Math.max(3, w * soc), 3, 1.5)
    ctx.fill()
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
  ctx.font = `10px ${FONT}`
  ctx.fillStyle = palette.textMuted
  ctx.fillText(`${metres} m`, x + length / 2, y - 7)
}
