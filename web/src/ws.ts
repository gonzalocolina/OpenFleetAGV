// Reconnecting WebSocket client: exponential backoff, connect timeout and a
// watchdog that replaces silent (half-open) connections.
import { isSnapshot, type ConnectionStatus } from './store'
import type { Snapshot } from './types'

export interface SocketOptions {
  url: string
  onSnapshot: (snapshot: Snapshot) => void
  onStatus: (status: ConnectionStatus) => void
  /** Reconnect if nothing arrives for this long (the server pushes ~5 Hz). */
  staleMs?: number
  createSocket?: (url: string) => WebSocket
}

export const MIN_DELAY = 500
export const MAX_DELAY = 8000

export function backoffDelay(attempt: number): number {
  return Math.min(MAX_DELAY, MIN_DELAY * 2 ** attempt)
}

export function connectSnapshots({
  url,
  onSnapshot,
  onStatus,
  staleMs = 5000,
  createSocket = (u) => new WebSocket(u),
}: SocketOptions) {
  let socket: WebSocket | null = null
  let attempt = 0
  let retryTimer: ReturnType<typeof setTimeout> | undefined
  let watchdog: ReturnType<typeof setTimeout> | undefined
  let closed = false

  function drop() {
    clearTimeout(watchdog)
    if (!socket) return
    socket.onmessage = socket.onclose = socket.onerror = null
    socket.close()
    socket = null
  }

  function fail() {
    if (closed) return
    drop()
    onStatus('offline')
    clearTimeout(retryTimer)
    retryTimer = setTimeout(open, backoffDelay(attempt++))
  }

  function arm() {
    clearTimeout(watchdog)
    watchdog = setTimeout(fail, staleMs)
  }

  function open() {
    if (closed) return
    drop()
    let ws: WebSocket
    try {
      ws = createSocket(url)
    } catch {
      fail()
      return
    }
    socket = ws
    arm()
    ws.onmessage = (event: MessageEvent) => {
      let data: unknown
      try {
        data = JSON.parse(String(event.data))
      } catch {
        return
      }
      if (!isSnapshot(data)) return
      attempt = 0
      arm()
      onSnapshot(data)
    }
    ws.onclose = fail
    ws.onerror = fail
  }

  open()

  return {
    reconnect() {
      clearTimeout(retryTimer)
      attempt = 0
      onStatus('connecting')
      open()
    },
    close() {
      closed = true
      clearTimeout(retryTimer)
      drop()
    },
  }
}

export function defaultSocketUrl(): string {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${scheme}://${window.location.host}/ws`
}
