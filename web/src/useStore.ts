import { useSyncExternalStore } from 'react'
import { store, type DashboardState } from './store'

/** Subscribe to a slice of the dashboard state. The selector must return a stable reference. */
export function useDashboard<R>(selector: (state: DashboardState) => R): R {
  return useSyncExternalStore(store.subscribe, () => selector(store.getState()))
}
