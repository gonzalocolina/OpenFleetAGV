// Mock fleet manager implementing docs/api.md, for dashboard development only.
// It animates a small fleet on the real lane graph (maps/hall_1.layout.json);
// the numbers are plausible, not physically accurate.
//
//   npm run mock            # http://127.0.0.1:8000  (PORT / HOST to override)

import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, normalize, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { crc32, deflateSync } from 'node:zlib'
import { WebSocketServer } from 'ws'

const here = fileURLToPath(new URL('.', import.meta.url))
const layout = JSON.parse(readFileSync(join(here, '..', '..', 'maps', 'hall_1.layout.json'), 'utf8'))
const cameraJpeg = readFileSync(join(here, 'camera.jpg'))
const distDir = join(here, '..', 'dist')

const PORT = Number(process.env.PORT ?? 8000)
const HOST = process.env.HOST ?? '127.0.0.1'

const SPECS = {
  pallet: { length: 1.8, width: 0.8, speed: 1.2, loaded: 1.0, volts: 48, loadOffset: 0.6 },
  cart: { length: 1.1, width: 0.5, speed: 1.2, loaded: 1.0, volts: 24, loadOffset: 0 },
}

// ------------------------------------------------------------------ geometry
const rand = (a, b) => a + Math.random() * (b - a)
const pick = (list) => list[Math.floor(Math.random() * list.length)]
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1])
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a))
const round = (v, d = 3) => Math.round(v * 10 ** d) / 10 ** d

function adjacency(nodes, edges) {
  const adj = Object.fromEntries(Object.keys(nodes).map((n) => [n, []]))
  for (const [a, b] of edges) {
    adj[a].push(b)
    adj[b].push(a)
  }
  return adj
}
const lanes = adjacency(layout.nodes, layout.edges)
const pedLanes = adjacency(layout.pedNodes, layout.pedEdges)

function shortestPath(start, goal) {
  const best = { [start]: 0 }
  const from = {}
  const open = new Set([start])
  while (open.size) {
    let n = null
    for (const c of open) if (n === null || best[c] < best[n]) n = c
    if (n === goal) break
    open.delete(n)
    for (const m of lanes[n]) {
      const d = best[n] + dist(layout.nodes[n], layout.nodes[m])
      if (d < (best[m] ?? Infinity)) {
        best[m] = d
        from[m] = n
        open.add(m)
      }
    }
  }
  const path = [goal]
  while (path[0] !== start && from[path[0]]) path.unshift(from[path[0]])
  return path
}

const segments = layout.boxes.flatMap((b) => {
  const c = Math.cos(b.theta)
  const s = Math.sin(b.theta)
  const corners = [
    [1, 1],
    [-1, 1],
    [-1, -1],
    [1, -1],
  ].map(([i, j]) => {
    const x = (i * b.length) / 2
    const y = (j * b.width) / 2
    return [b.x + x * c - y * s, b.y + x * s + y * c]
  })
  return corners.map((p, i) => [p, corners[(i + 1) % 4]])
})

function boxSegments(x, y, theta, length, width) {
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  const corners = [
    [1, 1],
    [-1, 1],
    [-1, -1],
    [1, -1],
  ].map(([i, j]) => {
    const lx = (i * length) / 2
    const ly = (j * width) / 2
    return [x + lx * c - ly * s, y + lx * s + ly * c]
  })
  return corners.map((p, i) => [p, corners[(i + 1) % 4]])
}

function lidarScan(robot, rays = 90, range = 12) {
  const dynSegs = [
    ...boxSegments(forklift.x, forklift.y, forklift.theta, forklift.length, forklift.width),
    ...fleet
      .filter((o) => o.id !== robot.id)
      .flatMap((o) => {
        const sp = SPECS[o.kind]
        return boxSegments(o.x, o.y, o.theta, sp.length, sp.width)
      }),
  ]
  const scan = []
  const scanUnmapped = []
  for (let i = 0; i < rays; i++) {
    const a = robot.theta + (i / rays) * 2 * Math.PI
    const dx = Math.cos(a)
    const dy = Math.sin(a)
    let t = range
    let unmapped = false
    for (const [[x1, y1], [x2, y2]] of segments) {
      const ex = x2 - x1
      const ey = y2 - y1
      const den = dx * ey - dy * ex
      if (Math.abs(den) < 1e-9) continue
      const along = ((x1 - robot.x) * ey - (y1 - robot.y) * ex) / den
      const u = ((x1 - robot.x) * dy - (y1 - robot.y) * dx) / den
      if (along > 0 && along < t && u >= 0 && u <= 1) t = along
    }
    for (const [[x1, y1], [x2, y2]] of dynSegs) {
      const ex = x2 - x1
      const ey = y2 - y1
      const den = dx * ey - dy * ex
      if (Math.abs(den) < 1e-9) continue
      const along = ((x1 - robot.x) * ey - (y1 - robot.y) * ex) / den
      const u = ((x1 - robot.x) * dy - (y1 - robot.y) * dx) / den
      if (along > 0 && along < t && u >= 0 && u <= 1) {
        t = along
        unmapped = true
      }
    }
    for (const h of humans) {
      const ox = h.x - robot.x
      const oy = h.y - robot.y
      const proj = ox * dx + oy * dy
      if (proj <= 0 || proj > t) continue
      const perp2 = ox * ox + oy * oy - proj * proj
      const r2 = 0.3 * 0.3
      if (perp2 <= r2) {
        const hit = proj - Math.sqrt(Math.max(0, r2 - perp2))
        if (hit > 0.05 && hit < t) {
          t = hit
          unmapped = true
        }
      }
    }
    if (t < range) {
      if (unmapped) scanUnmapped.push(scan.length)
      scan.push([round(robot.x + t * dx + rand(-0.02, 0.02)), round(robot.y + t * dy + rand(-0.02, 0.02))])
    }
  }
  return {
    scan,
    scanUnmapped,
    scanPose: { x: round(robot.x), y: round(robot.y), theta: round(robot.theta, 4) },
  }
}

// --------------------------------------------------------------------- state
const sim = { t: 0, speed: 1, dispatcher: 'ai', orderSeq: 0, loadSeq: 0, headerId: 0 }
const orders = []
const loads = new Map()
const events = []
const vdaLog = []
const stats = { protectiveStops: 0, collisions: 0, busy: 0, total: 0, loadedDist: 0, emptyDist: 0 }

function event(level, robot, msg) {
  events.push({ t: round(sim.t, 1), level, robot, msg })
  if (events.length > 60) events.shift()
}

function vda(robot, name, direction, payload) {
  vdaLog.push({
    t: round(sim.t, 1),
    topic: `uagv/v3/OpenFleet/${robot}/${name}`,
    direction,
    payload: { headerId: sim.headerId++, version: '3.0.0', serialNumber: robot, ...payload },
  })
  if (vdaLog.length > 200) vdaLog.shift()
}

const fleet = [
  ['AMR-01', 'pallet', 'SW', 0.82],
  ['AMR-02', 'pallet', 'A1W', 0.67],
  ['AMR-03', 'pallet', 'A2E', 0.24],
  ['AMR-04', 'pallet', 'NC', 0.91],
  ['CRT-01', 'cart', 'NK', 0.55],
  ['CRT-02', 'cart', 'L2', 0.73],
].map(([id, kind, node, soc]) => ({
  id,
  kind,
  node,
  x: layout.nodes[node][0],
  y: layout.nodes[node][1],
  theta: 0,
  v: 0,
  w: 0,
  soc,
  state: 'IDLE',
  steps: [], // queued motion / handling steps
  orderId: null,
  load: null,
  paused: false,
  field: 'clear',
  nearest: null,
  speedLimit: SPECS[kind].speed,
  error: rand(0.01, 0.05),
  risk: id === 'AMR-02' ? 0.31 : rand(0.02, 0.12),
}))
const robotById = (id) => fleet.find((r) => r.id === id)

const humans = ['P_line1', 'P_walk_m', 'P_aisle1', 'P_dock2'].map((node, i) => ({
  id: `H${i + 1}`,
  x: layout.pedNodes[node][0],
  y: layout.pedNodes[node][1],
  theta: 0,
  kind: i === 0 ? 'operator' : 'worker',
  from: node,
  to: pick(pedLanes[node]),
  pause: 0,
}))

const forklift = { id: 'F1', x: 30, y: 2.9, theta: Math.PI, length: 2.2, width: 1.1, dir: -1 }

const station = (sid) => layout.stations[sid]

function addLoad(kind, sid) {
  const existing = [...loads.values()].find((l) => l.station === sid && !l.carriedBy && !l.expires)
  if (existing) return existing
  const [x, y, theta] = station(sid).load_pose
  const id = `${kind === 'pallet' ? 'PAL' : 'CRT'}-L${String(++sim.loadSeq).padStart(4, '0')}`
  const load = { id, kind, x, y, theta, station: sid, carriedBy: null }
  loads.set(id, load)
  return load
}

function createOrder(source, destination, priority = 'normal', origin = 'wms', robot = null) {
  const src = station(source)
  const order = {
    id: `ORD-${String(++sim.orderSeq).padStart(4, '0')}`,
    source,
    destination,
    kind: src.load_kind === 'cart' ? 'cart' : 'pallet',
    priority,
    status: 'pending',
    robot: null,
    createdAt: round(sim.t, 1),
    startedAt: null,
    finishedAt: null,
    origin,
    vdaOrderId: null,
    forced: robot,
  }
  orders.push(order)
  if (orders.length > 200) orders.shift()
  if (src.load_pose) addLoad(order.kind, source)
  event('info', null, `Orden ${order.id} creada: ${src.label_es} → ${station(destination).label_es}`)
  return order
}

const publicOrder = ({ forced: _forced, ...order }) => order

// ------------------------------------------------------------------- mission
function currentNode(r) {
  return Object.keys(layout.nodes).reduce((a, b) =>
    dist(layout.nodes[a], [r.x, r.y]) <= dist(layout.nodes[b], [r.x, r.y]) ? a : b,
  )
}

/** Steps to leave a docked position (if any) and drive to a station's pre-dock node. */
function routeTo(r, sid) {
  const goal = station(sid).node
  const steps = []
  const next = r.steps.find((s) => s.type === 'drive')
  // Rejoin the lane graph at the point the robot is heading to (or is on).
  let start = next ? next.node : currentNode(r)
  if (r.docked) {
    start = r.docked
    steps.push({ type: 'dock', node: start, to: layout.nodes[start], reverse: true })
  }
  for (const node of shortestPath(start, goal)) steps.push({ type: 'drive', node, to: layout.nodes[node] })
  return steps
}

function dockSteps(r, sid, action) {
  const st = station(sid)
  const [nx, ny] = layout.nodes[st.node]
  const [lx, ly] = st.load_pose
  const length = Math.hypot(lx - nx, ly - ny)
  const offset = action === 'charge' ? 0.8 : SPECS[r.kind].loadOffset
  const k = (length - offset) / length
  return [
    { type: 'dock', node: st.node, to: [nx + (lx - nx) * k, ny + (ly - ny) * k] },
    { type: action, station: sid, duration: 8 },
    ...(action === 'charge' ? [] : [{ type: 'dock', node: st.node, to: [nx, ny], reverse: true }]),
  ]
}

function assign(r, order) {
  order.status = 'assigned'
  order.robot = r.id
  order.vdaOrderId = `${order.id}-1`
  r.orderId = order.id
  const toSource = routeTo(r, order.source)
  const fromSource = shortestPath(station(order.source).node, station(order.destination).node).map((node) => ({
    type: 'drive',
    node,
    to: layout.nodes[node],
  }))
  r.steps = [
    ...toSource,
    ...dockSteps(r, order.source, 'pick'),
    ...fromSource,
    ...dockSteps(r, order.destination, 'drop'),
  ]
  event('info', r.id, `${order.id} asignada a ${r.id}`)
  vda(r.id, 'order', 'master->robot', {
    orderId: order.vdaOrderId,
    orderUpdateId: 0,
    nodes: shortestPath(currentNode(r), station(order.source).node).map((nodeId, i) => ({
      nodeId,
      sequenceId: i * 2,
      released: true,
    })),
  })
}

function abandonOrder(r, status) {
  const order = orders.find((o) => o.id === r.orderId)
  if (order && ['assigned', 'active'].includes(order.status)) {
    order.status = status
    order.finishedAt = round(sim.t, 1)
  }
  if (r.load) {
    const load = loads.get(r.load)
    if (load) Object.assign(load, { carriedBy: null, expires: sim.t + 15 })
    r.load = null
  }
  r.orderId = null
}

function sendToCharge(r) {
  const taken = new Set(fleet.flatMap((o) => (o !== r && o.charger ? [o.charger] : [])))
  const sid = ['CHG_1', 'CHG_2', 'CHG_3'].find((c) => !taken.has(c))
  if (!sid) return false
  // A loaded robot cannot divert: queue charging after the current mission.
  if (r.load) {
    r.wantsCharge = true
    return true
  }
  const order = orders.find((o) => o.id === r.orderId)
  if (order) Object.assign(order, { status: 'pending', robot: null })
  r.orderId = null
  r.steps = [...routeTo(r, sid), ...dockSteps(r, sid, 'charge')]
  r.charger = sid
  r.wantsCharge = false
  return true
}

function gotoStation(r, sid) {
  abandonOrder(r, 'cancelled')
  r.charger = null
  r.steps = routeTo(r, sid)
}

function dispatch() {
  for (const r of fleet) {
    const free = !r.orderId && !r.paused && (r.steps.length === 0 || r.parking)
    if (!free) continue
    if (r.wantsCharge || (r.soc < 0.25 && !r.charger)) {
      if (sendToCharge(r)) event('warn', r.id, `Batería al ${Math.round(r.soc * 100)} %: ${r.id} va a cargar`)
      continue
    }
    if (r.charger && r.soc < 0.6) continue
    const candidates = orders.filter(
      (o) => o.status === 'pending' && o.kind === r.kind && (!o.forced || o.forced === r.id),
    )
    if (!candidates.length) continue
    const rank = { urgent: 0, high: 1, normal: 2 }
    candidates.sort((a, b) => rank[a.priority] - rank[b.priority] || a.createdAt - b.createdAt)
    r.charger = null
    assign(r, candidates[0])
  }
}

function generateOrders() {
  const pending = (kind) => orders.filter((o) => o.status === 'pending' && o.kind === kind).length
  if (pending('pallet') < 2) {
    const [src, dst] = pick([
      [`DOCK_${pick([1, 2, 3, 4])}`, `LINE_${pick([1, 2, 3])}`],
      [`DOCK_${pick([1, 2, 3, 4])}`, `STORE_${pick([1, 2, 3, 4])}`],
      [`STORE_${pick([1, 2, 3, 4])}`, `LINE_${pick([1, 2, 3])}`],
    ])
    createOrder(src, dst, Math.random() < 0.15 ? 'high' : 'normal')
  }
  if (pending('cart') < 1) createOrder(`KIT_${pick([1, 2])}`, `SUP_${pick([1, 2])}`)
}

// ---------------------------------------------------------------- simulation
function updateSafety(r) {
  const moving = r.steps[0]?.type === 'drive' || r.steps[0]?.type === 'dock'
  let nearest = Infinity
  let ahead = Infinity
  for (const h of [...humans, forklift]) {
    const d = Math.hypot(h.x - r.x, h.y - r.y)
    if (h !== forklift) nearest = Math.min(nearest, d)
    const bearing = Math.abs(wrap(Math.atan2(h.y - r.y, h.x - r.x) - r.theta))
    if (bearing < 1.2 || d < 1) ahead = Math.min(ahead, d)
  }
  r.nearest = Number.isFinite(nearest) ? nearest : null
  const field = moving && ahead < 1.6 ? 'protective' : moving && ahead < 3.2 ? 'warning' : 'clear'
  if (field === 'protective' && r.field !== 'protective') {
    stats.protectiveStops++
    event('warn', r.id, 'Parada de protección: obstáculo en el campo de seguridad')
  }
  r.field = field
}

function zoneLimit(r) {
  let limit = r.load ? SPECS[r.kind].loaded : SPECS[r.kind].speed
  for (const z of layout.zones) {
    const xs = z.polygon.map((p) => p[0])
    const ys = z.polygon.map((p) => p[1])
    if (z.max_speed && r.x >= Math.min(...xs) && r.x <= Math.max(...xs) && r.y >= Math.min(...ys) && r.y <= Math.max(...ys)) {
      limit = Math.min(limit, z.max_speed)
    }
  }
  return limit
}

function stepRobot(r, dt) {
  const step = r.steps[0]
  r.v = 0
  r.w = 0
  updateSafety(r)
  r.speedLimit = r.field === 'protective' ? 0 : r.field === 'warning' ? Math.min(0.3, zoneLimit(r)) : zoneLimit(r)
  r.error = clamp(r.error + rand(-0.004, 0.004), 0.008, 0.09)
  // Mean-reverting noise; AMR-02 plays the robot with a degrading drive motor.
  r.risk = clamp(r.risk + 0.002 * ((r.id === 'AMR-02' ? 0.31 : 0.07) - r.risk) + rand(-0.002, 0.002), 0.01, 0.75)

  stats.total += dt
  if (r.orderId) stats.busy += dt
  let drain = 0.00004

  if (r.paused) {
    r.state = 'PAUSED'
  } else if (!step) {
    r.state = r.charger ? 'CHARGING' : 'IDLE'
  } else if (step.type === 'drive' || step.type === 'dock') {
    const dx = step.to[0] - r.x
    const dy = step.to[1] - r.y
    const remaining = Math.hypot(dx, dy)
    if (remaining < 0.02) {
      if (step.type === 'drive') r.node = step.node
      r.docked = step.type === 'dock' && !step.reverse ? step.node : null
      r.steps.shift()
      return
    }
    const heading = Math.atan2(dy, dx) + (step.reverse ? Math.PI : 0)
    const turn = wrap(heading - r.theta)
    if (r.field === 'protective') {
      r.state = 'WAITING'
    } else if (Math.abs(turn) > 0.05 && remaining > 0.1) {
      const dth = Math.sign(turn) * Math.min(Math.abs(turn), 1.2 * dt)
      r.theta = wrap(r.theta + dth)
      r.w = dth / dt
      r.state = step.type === 'dock' ? 'DOCKING' : 'MOVING'
    } else {
      if (remaining > 0.1) r.theta = wrap(heading)
      const speed = step.type === 'dock' ? 0.35 : r.speedLimit
      const move = Math.min(remaining, speed * dt)
      r.x += (dx / remaining) * move
      r.y += (dy / remaining) * move
      r.v = (move / dt) * (step.reverse ? -1 : 1)
      r.state = step.type === 'dock' ? 'DOCKING' : 'MOVING'
      stats[r.load ? 'loadedDist' : 'emptyDist'] += move
      drain += 0.00025
    }
  } else if (step.type === 'charge') {
    r.state = 'CHARGING'
    r.soc = Math.min(1, r.soc + 0.0025 * dt)
    drain = 0
    if (r.soc > 0.95 || (r.soc > 0.6 && orders.some((o) => o.status === 'pending' && o.kind === r.kind))) {
      const node = station(step.station).node
      r.steps = [{ type: 'dock', node, to: layout.nodes[node], reverse: true }]
      r.charger = null
      event('info', r.id, `Carga completada al ${Math.round(r.soc * 100)} %`)
    }
  } else {
    r.state = 'DOCKING'
    step.duration -= dt
    if (step.duration <= 0) handleLoad(r, step)
  }
  r.soc = Math.max(0.03, r.soc - drain * dt)
}

function handleLoad(r, step) {
  r.steps.shift()
  const order = orders.find((o) => o.id === r.orderId)
  if (!order) return
  if (step.type === 'pick') {
    const load = addLoad(order.kind, order.source)
    Object.assign(load, { carriedBy: r.id, station: null })
    r.load = load.id
    order.status = 'active'
    order.startedAt = round(sim.t, 1)
  } else {
    const load = loads.get(r.load)
    if (load) {
      const [x, y, theta] = station(order.destination).load_pose
      Object.assign(load, { carriedBy: null, station: order.destination, x, y, theta, expires: sim.t + 30 })
    }
    r.load = null
    order.status = 'done'
    order.finishedAt = round(sim.t, 1)
    r.orderId = null
    event('info', r.id, `${order.id} completada`)
    // Leave the station before idling so the slot is free.
    r.parking = true
  }
}

function stepHumans(dt) {
  for (const h of humans) {
    if (h.pause > 0) {
      h.pause -= dt
      continue
    }
    const [tx, ty] = layout.pedNodes[h.to]
    const d = Math.hypot(tx - h.x, ty - h.y)
    if (d < 0.05) {
      const next = pedLanes[h.to].filter((n) => n !== h.from)
      const previous = h.from
      h.from = h.to
      h.to = next.length ? pick(next) : previous
      h.pause = Math.random() < 0.3 ? rand(2, 8) : 0
      continue
    }
    h.theta = Math.atan2(ty - h.y, tx - h.x)
    const move = Math.min(d, 0.8 * dt)
    h.x += Math.cos(h.theta) * move
    h.y += Math.sin(h.theta) * move
  }
  forklift.x += forklift.dir * 0.9 * dt
  if (forklift.x < 5 || forklift.x > 31) {
    forklift.dir *= -1
    forklift.x = clamp(forklift.x, 5, 31)
    forklift.theta = forklift.dir > 0 ? 0 : Math.PI
  }
}

let lastVdaState = 0

function advance(dt) {
  sim.t += dt
  stepHumans(dt)
  for (const r of fleet) {
    if (r.parking && !r.steps.length) r.parking = false
    stepRobot(r, dt)
  }
  for (const [id, load] of loads) if (load.expires && sim.t > load.expires) loads.delete(id)
  generateOrders()
  dispatch()
  if (sim.t - lastVdaState > 2) {
    lastVdaState = sim.t
    for (const r of fleet) {
      vda(r.id, 'state', 'robot->master', {
        orderId: orders.find((o) => o.id === r.orderId)?.vdaOrderId ?? '',
        lastNodeId: r.node,
        driving: r.v !== 0,
        paused: r.paused,
        agvPosition: { x: round(r.x), y: round(r.y), theta: round(r.theta), mapId: layout.mapId },
        batteryState: { batteryCharge: round(r.soc * 100, 1), charging: r.state === 'CHARGING' },
        errors: [],
      })
    }
  }
}

// ----------------------------------------------------------------------- views
function detections(r) {
  const seen = []
  const consider = (cls, o) => {
    const d = Math.hypot(o.x - r.x, o.y - r.y)
    const bearing = Math.abs(wrap(Math.atan2(o.y - r.y, o.x - r.x) - r.theta))
    if (d < 8 && bearing < 0.8) seen.push({ cls, conf: round(0.97 - d * 0.03, 2), x: round(o.x), y: round(o.y) })
  }
  for (const h of humans) consider('person', h)
  for (const l of loads.values()) if (!l.carriedBy) consider(l.kind, l)
  consider('forklift', forklift)
  return seen
}

function robotView(r) {
  const spec = SPECS[r.kind]
  const path = []
  for (const s of r.steps) {
    if (s.type !== 'drive' && s.type !== 'dock') break
    path.push([round(s.to[0]), round(s.to[1])])
  }
  const charging = r.state === 'CHARGING'
  return {
    id: r.id,
    kind: r.kind,
    manufacturer: 'OpenFleet',
    serialNumber: r.id,
    pose: { x: round(r.x), y: round(r.y), theta: round(r.theta) },
    truePose: {
      x: round(r.x + r.error * Math.cos(sim.t / 7)),
      y: round(r.y + r.error * Math.sin(sim.t / 7)),
      theta: round(r.theta + r.error / 3),
    },
    velocity: { v: round(r.v), w: round(r.w) },
    footprint: { length: spec.length, width: spec.width },
    state: r.state,
    orderId: r.orderId,
    path,
    battery: {
      soc: round(r.soc),
      charging,
      voltage: round(spec.volts * (0.94 + 0.12 * r.soc), 2),
      minutesToEmpty: charging ? null : round(r.soc * 420, 0),
      chargeRecommended: r.soc < 0.3 && !charging,
    },
    health: { failureRisk: round(r.risk), component: r.risk > 0.2 ? 'drive_motor' : null, anomaly: round(r.risk * 1.4, 2) },
    safety: {
      field: r.field,
      speedLimit: round(r.speedLimit, 2),
      nearestHuman: r.nearest === null ? null : round(r.nearest, 2),
      protectiveLength: round(Math.abs(r.v) * 0.15 + (r.v * r.v) / 2 + 0.15, 2),
      warningLength: round(Math.abs(r.v) * 0.75 + (r.v * r.v) / 2 + 1.35, 2),
    },
    localization: { error: round(r.error), confidence: round(1 - r.error * 1.5, 2) },
    load: r.load,
    detections: detections(r),
    ...lidarScan(r),
  }
}

function kpis() {
  const done = orders.filter((o) => o.status === 'done')
  const lead = done.map((o) => o.finishedAt - o.createdAt).sort((a, b) => a - b)
  const travel = stats.loadedDist + stats.emptyDist
  return {
    throughputPerHour: round((done.length / Math.max(sim.t, 300)) * 3600, 1),
    completed: done.length,
    pending: orders.filter((o) => o.status === 'pending').length,
    meanLeadTime: lead.length ? round(lead.reduce((a, b) => a + b, 0) / lead.length, 1) : 0,
    p95LeadTime: lead.length ? lead[Math.floor((lead.length - 1) * 0.95)] : 0,
    utilization: stats.total ? round(stats.busy / stats.total) : 0,
    emptyTravelRatio: travel ? round(stats.emptyDist / travel) : 0,
    protectiveStops: stats.protectiveStops,
    collisions: stats.collisions,
    meanLocalizationError: round(fleet.reduce((a, r) => a + r.error, 0) / fleet.length),
    dispatcher: sim.dispatcher,
  }
}

function snapshot() {
  const open = orders.filter((o) => ['pending', 'assigned', 'active'].includes(o.status))
  const finished = orders.filter((o) => ['done', 'failed', 'cancelled'].includes(o.status)).slice(-30)
  return {
    type: 'snapshot',
    t: round(sim.t, 2),
    simSpeed: sim.speed,
    robots: fleet.map(robotView),
    humans: humans.map(({ id, x, y, theta, kind }) => ({ id, x: round(x), y: round(y), theta: round(theta), kind })),
    forklifts: [{ id: forklift.id, x: round(forklift.x), y: forklift.y, theta: forklift.theta, length: forklift.length, width: forklift.width }],
    loads: [...loads.values()].map(({ expires: _expires, ...load }) => ({ ...load, ...carriedPosition(load) })),
    orders: [...open, ...finished].map(publicOrder),
    kpis: kpis(),
    events: events.slice(-30),
    wallTime: Date.now() / 1000,
    cpu: round(clamp(0.18 + 0.05 * Math.sin(sim.t / 20) + rand(-0.03, 0.03), 0, 1)),
  }
}

function carriedPosition(load) {
  const r = load.carriedBy && robotById(load.carriedBy)
  if (!r) return {}
  const d = SPECS[r.kind].loadOffset
  return { x: round(r.x + d * Math.cos(r.theta)), y: round(r.y + d * Math.sin(r.theta)), theta: round(r.theta) }
}

// ------------------------------------------------------------------------- PNG
let cachedMapPng = null
function mapPng(resolution = 0.1) {
  if (cachedMapPng) return cachedMapPng
  const chunk = (type, data) => {
    const body = Buffer.concat([Buffer.from(type), data])
    const out = Buffer.alloc(body.length + 8)
    out.writeUInt32BE(data.length, 0)
    body.copy(out, 4)
    out.writeUInt32BE(crc32(body), body.length + 4)
    return out
  }
  const encodeGrayPng = (w, h, pixels) => {
    const raw = Buffer.alloc((w + 1) * h)
    for (let y = 0; y < h; y++) {
      raw[y * (w + 1)] = 0
      pixels.copy(raw, y * (w + 1) + 1, y * w, (y + 1) * w)
    }
    const header = Buffer.alloc(13)
    header.writeUInt32BE(w, 0)
    header.writeUInt32BE(h, 4)
    header.set([8, 0, 0, 0, 0], 8)
    return Buffer.concat([
      Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
      chunk('IHDR', header),
      chunk('IDAT', deflateSync(raw)),
      chunk('IEND', Buffer.alloc(0)),
    ])
  }
  // Serve the real commissioning PGM occupancy grid when present (same as the Python fleet server).
  const pgmPath = join(here, '..', '..', 'maps', `${layout.mapId ?? 'hall_1'}.pgm`)
  if (existsSync(pgmPath)) {
    const buf = readFileSync(pgmPath)
    let pos = 0
    const tokens = []
    while (tokens.length < 4 && pos < buf.length) {
      while (pos < buf.length && (buf[pos] === 32 || buf[pos] === 9 || buf[pos] === 10 || buf[pos] === 13)) pos++
      if (buf[pos] === 35) {
        while (pos < buf.length && buf[pos] !== 10) pos++
        continue
      }
      const start = pos
      while (pos < buf.length && buf[pos] > 32) pos++
      tokens.push(buf.subarray(start, pos).toString('ascii'))
    }
    if (tokens[0] === 'P5') {
      const w = Number(tokens[1])
      const h = Number(tokens[2])
      pos++ // single whitespace byte after maxval
      cachedMapPng = encodeGrayPng(w, h, buf.subarray(pos, pos + w * h))
      return cachedMapPng
    }
  }
  const w = Math.round(layout.width / resolution)
  const h = Math.round(layout.height / resolution)
  const pixels = Buffer.alloc(w * h, 254)
  for (const b of layout.boxes) {
    for (let row = 0; row < h; row++) {
      const y = layout.height - (row + 0.5) * resolution
      if (Math.abs(y - b.y) > b.width / 2) continue
      const from = Math.max(0, Math.floor((b.x - b.length / 2) / resolution))
      const to = Math.min(w, Math.ceil((b.x + b.length / 2) / resolution))
      if (to > from) pixels.fill(0, row * w + from, row * w + to)
    }
  }
  cachedMapPng = encodeGrayPng(w, h, pixels)
  return cachedMapPng
}

// ------------------------------------------------------------------------ HTTP
class HttpError extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

function send(res, status, body, type = 'application/json') {
  const data = type === 'application/json' ? JSON.stringify(body) : body
  res.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store' })
  res.end(data)
}

async function readBody(req) {
  let raw = ''
  for await (const part of req) {
    raw += part
    if (raw.length > 100_000) throw new HttpError(413, 'body too large')
  }
  try {
    return raw ? JSON.parse(raw) : {}
  } catch {
    throw new HttpError(400, 'invalid JSON')
  }
}

function requireRobot(id) {
  const r = robotById(id)
  if (!r) throw new HttpError(404, `unknown robot ${id}`)
  return r
}

function instantAction(r, actionType) {
  vda(r.id, 'instantActions', 'master->robot', { actions: [{ actionType, actionId: `${actionType}-${sim.headerId}` }] })
}

async function api(req, res, path) {
  const [, resource, id, action] = path.split('/').slice(1).map(decodeURIComponent)
  const route = `${req.method} ${resource}${id ? '/:id' : ''}${action ? `/${action}` : ''}`
  switch (route) {
    case 'GET layout':
      return send(res, 200, layout)
    case 'GET robots':
      return send(res, 200, fleet.map(robotView))
    case 'GET robots/:id':
      return send(res, 200, robotView(requireRobot(id)))
    case 'GET robots/:id/camera.jpg':
      requireRobot(id)
      return send(res, 200, cameraJpeg, 'image/jpeg')
    case 'POST robots/:id/pause':
    case 'POST robots/:id/resume': {
      const r = requireRobot(id)
      r.paused = action === 'pause'
      instantAction(r, r.paused ? 'startPause' : 'stopPause')
      event('info', r.id, r.paused ? 'Pausa solicitada' : 'Reanudación solicitada')
      return send(res, 200, { ok: true })
    }
    case 'POST robots/:id/charge': {
      const r = requireRobot(id)
      if (!sendToCharge(r)) throw new HttpError(409, 'no free charger')
      event('info', r.id, 'Enviado a cargar')
      return send(res, 200, { ok: true })
    }
    case 'POST robots/:id/fault':
      return send(res, 200, { ok: true })
    case 'POST robots/:id/goto': {
      const r = requireRobot(id)
      const { station: sid } = await readBody(req)
      if (!layout.stations[sid]) throw new HttpError(400, `unknown station ${sid}`)
      if (station(sid).kind === 'charger') sendToCharge(r)
      else gotoStation(r, sid)
      event('info', r.id, `Enviado a ${station(sid).label_es}`)
      return send(res, 200, { ok: true, order: null })
    }
    case 'GET orders':
      return send(res, 200, orders.slice().reverse().map(publicOrder))
    case 'POST orders': {
      const { source, destination, priority = 'normal' } = await readBody(req)
      if (!layout.stations[source] || !layout.stations[destination]) throw new HttpError(400, 'unknown station')
      if (source === destination) throw new HttpError(400, 'source and destination must differ')
      if ([source, destination].some((s) => station(s).load_kind === 'none')) {
        throw new HttpError(400, 'chargers and parking spots cannot be used in transport orders')
      }
      if (!['normal', 'high', 'urgent'].includes(priority)) throw new HttpError(400, 'invalid priority')
      return send(res, 200, { ok: true, order: publicOrder(createOrder(source, destination, priority, 'api')) })
    }
    case 'DELETE orders/:id': {
      const order = orders.find((o) => o.id === id)
      if (!order) throw new HttpError(404, `unknown order ${id}`)
      if (!['pending', 'assigned', 'active'].includes(order.status)) throw new HttpError(409, `order is ${order.status}`)
      const r = order.robot && robotById(order.robot)
      if (r) {
        abandonOrder(r, 'cancelled')
        r.steps = routeTo(r, order.source)
        instantAction(r, 'cancelOrder')
      }
      Object.assign(order, { status: 'cancelled', finishedAt: round(sim.t, 1) })
      event('warn', order.robot, `${order.id} cancelada`)
      return send(res, 200, { ok: true })
    }
    case 'GET kpis':
      return send(res, 200, kpis())
    case 'GET dispatcher':
      return send(res, 200, { mode: sim.dispatcher, available: ['baseline', 'ai'] })
    case 'PUT dispatcher': {
      const { mode } = await readBody(req)
      if (!['baseline', 'ai'].includes(mode)) throw new HttpError(400, 'invalid mode')
      sim.dispatcher = mode
      event('info', null, `Despachador cambiado a ${mode}`)
      return send(res, 200, { ok: true, mode })
    }
    case 'GET map.png':
      return send(res, 200, mapPng(), 'image/png')
    case 'GET vda5050/:id':
      if (id !== 'log') break
      return send(res, 200, vdaLog)
    case 'POST sim/:id': {
      if (id !== 'speed') break
      const { factor } = await readBody(req)
      if (typeof factor !== 'number' || !Number.isFinite(factor)) throw new HttpError(400, 'invalid factor')
      sim.speed = clamp(factor, 0.5, 10)
      return send(res, 200, { ok: true, factor: sim.speed })
    }
  }
  throw new HttpError(404, 'not found')
}

const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml' }

/** Like the real fleet manager, serve the production build from `/` when it exists. */
function serveStatic(res, path) {
  const file = normalize(join(distDir, path === '/' ? 'index.html' : path))
  if (!file.startsWith(distDir + sep) || !existsSync(file) || !statSync(file).isFile()) {
    return send(res, 404, { ok: false, error: 'not found (run `npm run build`, or use `npm run dev`)' })
  }
  res.writeHead(200, { 'Content-Type': MIME[extname(file)] ?? 'application/octet-stream' })
  createReadStream(file).pipe(res)
}

const server = createServer(async (req, res) => {
  try {
    const { pathname } = new URL(req.url, 'http://mock')
    if (pathname.startsWith('/api/')) await api(req, res, pathname)
    else serveStatic(res, decodeURIComponent(pathname))
  } catch (error) {
    const status = error instanceof HttpError ? error.status : error instanceof URIError ? 400 : 500
    if (status === 500) console.error(error)
    send(res, status, { ok: false, error: error.message })
  }
})

const wss = new WebSocketServer({ server, path: '/ws' })

// Warm up so the dashboard starts with history, orders and moving robots.
for (let i = 0; i < 2400; i++) advance(0.1)

let tick = 0
setInterval(() => {
  // Integrate in small steps so high sim speeds stay on the lanes.
  const substeps = Math.ceil(sim.speed)
  for (let i = 0; i < substeps; i++) advance((0.1 * sim.speed) / substeps)
  if (++tick % 2 === 0 && wss.clients.size) {
    const message = JSON.stringify(snapshot())
    for (const client of wss.clients) if (client.readyState === client.OPEN) client.send(message)
  }
}, 100)

wss.on('error', () => {}) // reported by the HTTP server handler below
server.on('error', (error) => {
  console.error(`Mock fleet manager failed: ${error.message}`)
  process.exit(1)
})
server.listen(PORT, HOST, () => console.log(`Mock fleet manager on http://${HOST}:${PORT}`))
