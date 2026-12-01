import { describe, expect, it } from 'vitest'
import { en, es, translate, type MessageKey } from '../src/i18n'

const keys = Object.keys(es) as MessageKey[]
const placeholders = (s: string) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort()

describe('i18n dictionary', () => {
  it('has the same keys in Spanish and English', () => {
    expect(Object.keys(en).sort()).toEqual([...keys].sort())
  })

  it('has no empty strings and consistent placeholders', () => {
    for (const key of keys) {
      expect(es[key].trim(), key).not.toBe('')
      expect(en[key].trim(), key).not.toBe('')
      expect(placeholders(en[key]), key).toEqual(placeholders(es[key]))
    }
  })

  it('covers every enum value of the API', () => {
    const expected = [
      ...['IDLE', 'MOVING', 'DOCKING', 'CHARGING', 'PAUSED', 'WAITING', 'ERROR', 'MAINTENANCE'].map((s) => `state.${s}`),
      ...['pending', 'assigned', 'active', 'done', 'failed', 'cancelled'].map((s) => `status.${s}`),
      ...['normal', 'high', 'urgent'].map((s) => `priority.${s}`),
      ...['generator', 'api', 'chat'].map((s) => `origin.${s}`),
      ...['person', 'pallet', 'cart', 'forklift'].map((s) => `cls.${s}`),
    ]
    for (const key of expected) expect(keys).toContain(key)
  })

  it('interpolates parameters and leaves unknown ones visible', () => {
    expect(translate('es', 'orders.created.ok', { id: 'ORD-1' })).toBe('Orden ORD-1 creada')
    expect(translate('en', 'toast.goto', { id: 'AMR-01' })).toBe('AMR-01: sent to {station}')
  })
})
