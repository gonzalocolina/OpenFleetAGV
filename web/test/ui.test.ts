import { afterEach, describe, expect, it, vi } from 'vitest'
import { splitTopic } from '../src/components/LogPanel'
import { toastStore } from '../src/toast'

describe('VDA 5050 topic split', () => {
  it('separates prefix, serial number and message type', () => {
    expect(splitTopic('uagv/v3/OpenFleet/AMR-03/state')).toEqual({
      prefix: 'uagv/v3/OpenFleet/',
      serial: 'AMR-03',
      type: 'state',
    })
  })

  it('keeps unexpected topics whole', () => {
    expect(splitTopic('openfleet/v1/AMR-01')).toEqual({ prefix: 'openfleet/v1/AMR-01', serial: '', type: '' })
  })
})

describe('toast store', () => {
  afterEach(() => {
    toastStore.getState().forEach((t) => toastStore.dismiss(t.id))
    vi.useRealTimers()
  })

  it('notifies, caps the stack and expires toasts', () => {
    vi.useFakeTimers()
    const listener = vi.fn()
    const unsubscribe = toastStore.subscribe(listener)
    for (let i = 0; i < 6; i++) toastStore.push(true, `ok ${i}`)
    expect(toastStore.getState().map((t) => t.text)).toEqual(['ok 2', 'ok 3', 'ok 4', 'ok 5'])
    expect(listener).toHaveBeenCalled()
    vi.advanceTimersByTime(10_000)
    expect(toastStore.getState()).toEqual([])
    unsubscribe()
  })

  it('keeps errors on screen longer than successes', () => {
    vi.useFakeTimers()
    toastStore.push(true, 'done')
    toastStore.push(false, 'failed')
    vi.advanceTimersByTime(5000)
    expect(toastStore.getState().map((t) => t.text)).toEqual(['failed'])
  })
})
