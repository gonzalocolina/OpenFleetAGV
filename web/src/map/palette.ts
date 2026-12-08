import type { RobotState, SafetyField } from '../types'
import type { Theme } from '../prefs'

/** Robot state colours, shared by the canvas, the legend and the tables (always paired with a label). */
export const STATE_COLORS: Record<RobotState, string> = {
  IDLE: '#8b98a9',
  MOVING: '#338ced',
  DOCKING: '#9887ef',
  CHARGING: '#00a888',
  PAUSED: '#d28e05',
  WAITING: '#e76624',
  ERROR: '#dc3c3d',
  MAINTENANCE: '#e24d8b',
}

export const FIELD_COLORS: Record<SafetyField, string> = {
  clear: '#0aac23',
  warning: '#fbb315',
  protective: '#dc3c3d',
}

export interface MapPalette {
  outside: string
  floor: string
  grid: string
  gridMajor: string
  text: string
  textMuted: string
  labelBg: string
  wall: string
  rack: string
  rackLine: string
  column: string
  conveyor: string
  conveyorLine: string
  charger: string
  kitting: string
  dockDoor: string
  lane: string
  node: string
  zoneSpeed: string
  zonePedestrian: string
  zoneDocking: string
  station: string
  pallet: string
  cart: string
  loadEdge: string
  human: string
  forklift: string
  lidar: string
  ghost: string
  selection: string
  /** The UI accent: the selected robot's frame, the same at every zoom. */
  accent: string
}

export const MAP_PALETTES: Record<Theme, MapPalette> = {
  dark: {
    outside: '#090b0d',
    floor: '#121518',
    grid: '#181c20',
    gridMajor: '#20252b',
    text: '#e6edf5',
    textMuted: '#8d9bad',
    labelBg: 'rgba(10, 12, 14, 0.88)',
    wall: '#5b6878',
    rack: '#28323d',
    rackLine: '#465463',
    column: '#6d7b8d',
    conveyor: '#353c44',
    conveyorLine: '#66768a',
    charger: '#0f6b5a',
    kitting: '#4d4468',
    dockDoor: '#8a6d2b',
    lane: 'rgba(150, 165, 180, 0.4)',
    node: 'rgba(170, 185, 200, 0.55)',
    zoneSpeed: '#d28e05',
    zonePedestrian: '#00a888',
    zoneDocking: '#9887ef',
    station: '#b4bfcb',
    pallet: '#a87c45',
    cart: '#6f86a8',
    loadEdge: '#e8d2ae',
    human: '#f2c14e',
    forklift: '#c9892b',
    lidar: '#4fd1ff',
    ghost: '#ffffff',
    selection: '#ffffff',
    accent: '#4b8fd9',
  },
  light: {
    outside: '#cdd2d7',
    floor: '#f5f6f7',
    grid: '#eaecee',
    gridMajor: '#dcdfe3',
    text: '#17202b',
    textMuted: '#556274',
    labelBg: 'rgba(255, 255, 255, 0.92)',
    wall: '#6b7788',
    rack: '#bfc8d2',
    rackLine: '#7f8d9c',
    column: '#7a8595',
    conveyor: '#c3cbd5',
    conveyorLine: '#8895a6',
    charger: '#6fc2ae',
    kitting: '#c3b7e0',
    dockDoor: '#d9b45c',
    lane: 'rgba(60, 100, 140, 0.4)',
    node: 'rgba(50, 90, 130, 0.55)',
    zoneSpeed: '#c07f00',
    zonePedestrian: '#008f74',
    zoneDocking: '#6a4ce2',
    station: '#3d516b',
    pallet: '#c89a62',
    cart: '#8aa2c4',
    loadEdge: '#6e4f25',
    human: '#b97800',
    forklift: '#a86a10',
    lidar: '#0077b6',
    ghost: '#17202b',
    selection: '#17202b',
    accent: '#1d62b3',
  },
}
