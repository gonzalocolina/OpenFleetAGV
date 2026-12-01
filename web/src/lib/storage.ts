// localStorage can throw (private windows, blocked site data): never rely on it.

export function load<V>(key: string, fallback: V): V {
  try {
    const raw = localStorage.getItem(`openfleet.${key}`)
    return raw === null ? fallback : (JSON.parse(raw) as V)
  } catch {
    return fallback
  }
}

export function save(key: string, value: unknown): void {
  try {
    localStorage.setItem(`openfleet.${key}`, JSON.stringify(value))
  } catch {
    // preference simply not persisted
  }
}
