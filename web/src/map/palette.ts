import type { RobotState, SafetyField } from '../types'
import type { Theme } from '../prefs'

/** Robot body state colours on the map (UI tables use ISA-101 text words, not dots). */
export const STATE_COLORS: Record<RobotState, string> = {
  IDLE: '#8894A2',
  MOVING: '#4C8DFF',
  DOCKING: '#8F7AE6',
  CHARGING: '#3D9A62',
  PAUSED: '#C4922A',
  WAITING: '#D47A38',
  ERROR: '#D14B4B',
  MAINTENANCE: '#C9567E',
}

export const FIELD_COLORS: Record<SafetyField, string> = {
  clear: '#3D9A62',
  warning: '#C4922A',
  protective: '#D14B4B',
}

export interface MapPalette {
  outside: string
  floor: string
  floorBorder: string
  grid: string
  rulerText: string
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
  chargerLine: string
  kitting: string
  kittingLine: string
  dockDoor: string
  dockLine: string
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
  forkliftFork: string
  robotOutline: string
  lidar: string
  ghost: string
  accent: string
}

export const MAP_PALETTES: Record<Theme, MapPalette> = {
  dark: {
    outside: '#0E1114',
    floor: '#1C232B',
    floorBorder: '#3A4550',
    grid: 'rgba(180, 194, 210, 0.06)',
    rulerText: '#687482',
    text: '#E6EAEF',
    textMuted: '#8D98A6',
    labelBg: '#12161A',
    wall: '#8B97A6',
    rack: '#2C3542',
    rackLine: '#5A6778',
    column: '#6B7788',
    conveyor: '#28313D',
    conveyorLine: '#5A6778',
    charger: '#1D332B',
    chargerLine: '#3D9A62',
    kitting: '#2B293C',
    kittingLine: '#6F6896',
    dockDoor: '#3A311D',
    dockLine: '#C4922A',
    lane: 'rgba(180, 194, 210, 0.45)',
    node: '#B4C2D2',
    zoneSpeed: '#C4922A',
    zonePedestrian: '#3D9A62',
    zoneDocking: '#8F7AE6',
    station: '#C5D0DC',
    pallet: '#9B7544',
    cart: '#58708E',
    loadEdge: '#D8DEE6',
    human: '#E0B040',
    forklift: '#C97A28',
    forkliftFork: '#A8B3C0',
    robotOutline: '#0E1114',
    lidar: '#5EB0D6',
    ghost: '#E6EAEF',
    accent: '#4C8DFF',
  },
  light: {
    outside: '#C5CDD6',
    floor: '#E8E4D9', // Engineering CAD plot paper, not stark white
    floorBorder: '#5C6B7A',
    grid: 'rgba(26, 33, 41, 0.07)',
    rulerText: '#5C6B7A',
    text: '#1A2129',
    textMuted: '#4A5664',
    labelBg: '#E8E4D9',
    wall: '#3A4550',
    rack: '#C3CAD3',
    rackLine: '#5C6B7A',
    column: '#5C6B7A',
    conveyor: '#C9CFD6',
    conveyorLine: '#5C6B7A',
    charger: '#BFD7C9',
    chargerLine: '#1F7A44',
    kitting: '#CEC9DC',
    kittingLine: '#5E5686',
    dockDoor: '#DFD2B2',
    dockLine: '#8A6410',
    lane: 'rgba(58, 69, 80, 0.45)',
    node: '#3A4550',
    zoneSpeed: '#8A6410',
    zonePedestrian: '#1F7A44',
    zoneDocking: '#5D48B5',
    station: '#232C36',
    pallet: '#A67A45',
    cart: '#5E7796',
    loadEdge: '#232C36',
    human: '#9A6708',
    forklift: '#A65B12',
    forkliftFork: '#3A4550',
    robotOutline: '#1A2129',
    lidar: '#1F5FBF',
    ghost: '#1A2129',
    accent: '#1F5FBF',
  },
}
