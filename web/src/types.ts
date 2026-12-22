// Types mirroring docs/api.md (fleet manager ⇄ dashboard contract).

export type RobotKind = 'pallet' | 'cart'
export type RobotState =
  | 'IDLE'
  | 'MOVING'
  | 'DOCKING'
  | 'CHARGING'
  | 'PAUSED'
  | 'WAITING'
  | 'ERROR'
  | 'MAINTENANCE'
export type Priority = 'normal' | 'high' | 'urgent'
export type OrderStatus = 'pending' | 'assigned' | 'active' | 'done' | 'failed' | 'cancelled'
export type OrderOrigin = 'wms' | 'api'
export type DispatcherMode = 'baseline' | 'ai'
export type SafetyField = 'clear' | 'warning' | 'protective'
export type DetectionClass = 'person' | 'pallet' | 'cart' | 'forklift'

export interface Pose {
  x: number
  y: number
  theta: number
}

export type Point = [number, number]

export interface RobotView {
  id: string
  kind: RobotKind
  manufacturer: string
  serialNumber: string
  pose: Pose
  truePose: Pose | null
  velocity: { v: number; w: number }
  footprint: { length: number; width: number }
  state: RobotState
  orderId: string | null
  path: Point[]
  battery: {
    soc: number
    charging: boolean
    voltage: number | null
    minutesToEmpty: number | null
    chargeRecommended: boolean
  }
  health: { failureRisk: number; component: string | null; anomaly: number }
  safety: {
    field: SafetyField
    speedLimit: number | null
    nearestHuman: number | null
    protectiveLength?: number | null
    warningLength?: number | null
    protectiveStops?: number
  }
  localization: { error: number | null; confidence: number | null }
  load: string | null
  detections: { cls: DetectionClass; conf: number; x: number; y: number }[]
  scan: Point[]
  /** Indices into `scan` for hits not on the static commissioning map (people, forklifts, loads, other AGVs). */
  scanUnmapped?: number[]
  /** Pose at the instant `scan` was captured (avoids ego-frame drift when pose updates faster than scan). */
  scanPose?: Pose | null
}

export interface TransportOrder {
  id: string
  source: string
  destination: string
  kind: RobotKind
  priority: Priority
  status: OrderStatus
  robot: string | null
  createdAt: number
  startedAt: number | null
  finishedAt: number | null
  origin: OrderOrigin
  vdaOrderId: string | null
}

export interface Kpis {
  throughputPerHour: number
  completed: number
  pending: number
  meanLeadTime: number
  p95LeadTime: number
  utilization: number
  emptyTravelRatio: number
  protectiveStops: number
  collisions: number
  meanLocalizationError: number
  dispatcher: DispatcherMode
}

export interface Human extends Pose {
  id: string
  kind: string
}

export interface Forklift extends Pose {
  id: string
  length: number
  width: number
}

export interface Load extends Pose {
  id: string
  kind: RobotKind
  station: string | null
  carriedBy: string | null
}

export interface FleetEvent {
  t: number
  level: 'info' | 'warn' | 'error'
  robot: string | null
  msg: string
}

export interface Snapshot {
  type: 'snapshot'
  t: number
  simSpeed: number
  /** Host CPU in use (0..1); null when the server cannot measure it. */
  cpu?: number | null
  robots: RobotView[]
  humans: Human[]
  forklifts: Forklift[]
  loads: Load[]
  orders: TransportOrder[]
  kpis: Kpis
  events: FleetEvent[]
}

export interface Box {
  id: string
  kind: 'wall' | 'rack' | 'column' | 'conveyor' | 'charger' | 'kitting' | 'dock_door'
  x: number
  y: number
  length: number
  width: number
  theta: number
  height: number
}

export interface Station {
  id: string
  kind: 'dock' | 'line' | 'store' | 'charger' | 'kit' | 'lineside' | 'park'
  node: string
  label_es: string
  label_en: string
  aliases: string[]
  load_kind: 'pallet' | 'cart' | 'none'
  load_pose: [number, number, number] | null
}

export interface Zone {
  id: string
  kind: 'speed_limit' | 'pedestrian' | 'docking'
  polygon: Point[]
  max_speed: number | null
}

export interface Layout {
  mapId?: string
  width: number
  height: number
  boxes: Box[]
  stations: Record<string, Station>
  nodes: Record<string, Point>
  edges: [string, string][]
  zones: Zone[]
  pedNodes: Record<string, Point>
  pedEdges: [string, string][]
}

export interface VdaMessage {
  t: number
  topic: string
  direction: string
  payload: unknown
}
