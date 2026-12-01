import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { backoffDelay, connectSnapshots, MAX_DELAY } from '../src/ws'

class FakeSocket {
  onmessage: ((e: { data: string }) => void) | null = null
  onclose: (() => void) | null = null
  onerror: (() => void) | null = null
  closed = false
  close() {
    this.closed = true
  }
}

const message = JSON.stringify({
  type: 'snapshot',
  t: 1,
  kpis: {},
  robots: [],
  humans: [],
  forklifts: [],
  loads: [],
  orders: [],
})

describe('reconnecting WebSocket client', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  function setup() {
    const sockets: FakeSocket[] = []
    const statuses: string[] = []
    let received = 0
    const client = connectSnapshots({
      url: 'ws://test/ws',
      onSnapshot: () => received++,
      onStatus: (s) => statuses.push(s),
      createSocket: () => {
        const s = new FakeSocket()
        sockets.push(s)
        return s as unknown as WebSocket
      },
    })
    return { sockets, statuses, client, received: () => received }
  }

  it('caps the exponential backoff', () => {
    expect([0, 1, 2].map(backoffDelay)).toEqual([500, 1000, 2000])
    expect(backoffDelay(20)).toBe(MAX_DELAY)
  })

  it('delivers snapshots, ignores junk and reconnects after a close', () => {
    const { sockets, statuses, received, client } = setup()
    sockets[0]!.onmessage?.({ data: 'not json' })
    sockets[0]!.onmessage?.({ data: message })
    expect(received()).toBe(1)
    sockets[0]!.onclose?.()
    expect(statuses).toEqual(['offline'])
    vi.advanceTimersByTime(500)
    expect(sockets).toHaveLength(2)
    client.close()
  })

  it('replaces a silent connection', () => {
    const { sockets, statuses, client } = setup()
    vi.advanceTimersByTime(5000)
    expect(statuses).toEqual(['offline'])
    expect(sockets[0]!.closed).toBe(true)
    vi.advanceTimersByTime(500)
    expect(sockets).toHaveLength(2)
    client.close()
    vi.advanceTimersByTime(60_000)
    expect(sockets).toHaveLength(2)
  })
})
