// Thin REST client for the endpoints in docs/api.md.
import type {
  DispatcherMode,
  Layout,
  Priority,
  TransportOrder,
  VdaMessage,
} from './types'

export class ApiError extends Error {
  readonly status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function request<R>(method: string, url: string, body?: unknown, timeoutMs = 10_000): Promise<R> {
  const res = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  })
  const data: unknown = await res.json().catch(() => null)
  const err = data as { ok?: boolean; error?: unknown; detail?: unknown } | null
  if (!res.ok || err?.ok === false) {
    const detail = err?.error ?? err?.detail
    const message = typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : res.statusText
    throw new ApiError(message || `HTTP ${res.status}`, res.status)
  }
  if (data === null) throw new ApiError(`Invalid JSON from ${url}`, res.status)
  return data as R
}

const id = encodeURIComponent

export const api = {
  layout: () => request<Layout>('GET', '/api/layout'),
  pause: (robot: string) => request<{ ok: boolean }>('POST', `/api/robots/${id(robot)}/pause`),
  resume: (robot: string) => request<{ ok: boolean }>('POST', `/api/robots/${id(robot)}/resume`),
  charge: (robot: string) => request<{ ok: boolean }>('POST', `/api/robots/${id(robot)}/charge`),
  injectFault: (robot: string, component = 'battery', timeToFailure = 360) =>
    request<{ ok: boolean }>('POST', `/api/robots/${id(robot)}/fault`, { component, timeToFailure }),
  goto: (robot: string, station: string) =>
    request<{ ok: boolean }>('POST', `/api/robots/${id(robot)}/goto`, { station }),
  cameraUrl: (robot: string, stamp: number) => `/api/robots/${id(robot)}/camera.jpg?ts=${stamp}`,
  mapPngUrl: () => '/api/map.png',
  createOrder: (source: string, destination: string, priority: Priority) =>
    request<{ ok: boolean; order: TransportOrder }>('POST', '/api/orders', { source, destination, priority }),
  cancelOrder: (order: string) => request<{ ok: boolean }>('DELETE', `/api/orders/${id(order)}`),
  dispatcher: () => request<{ mode: DispatcherMode; available: string[] }>('GET', '/api/dispatcher'),
  setDispatcher: (mode: DispatcherMode) =>
    request<{ ok: boolean; mode: DispatcherMode }>('PUT', '/api/dispatcher', { mode }),
  vdaLog: () => request<VdaMessage[]>('GET', '/api/vda5050/log'),
  setSpeed: (factor: number) => request<{ ok: boolean; factor: number }>('POST', '/api/sim/speed', { factor }),
}
