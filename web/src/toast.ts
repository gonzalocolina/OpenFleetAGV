// Global, short-lived notifications for the result of operator actions.

export interface Toast {
  id: number
  ok: boolean
  text: string
}

const LIFETIME_MS = 4500
const MAX_TOASTS = 4

let toasts: Toast[] = []
let nextId = 1
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())

export const toastStore = {
  getState: () => toasts,
  subscribe: (listener: () => void) => {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  },
  push: (ok: boolean, text: string) => {
    const toast = { id: nextId++, ok, text }
    toasts = [...toasts, toast].slice(-MAX_TOASTS)
    emit()
    setTimeout(() => toastStore.dismiss(toast.id), ok ? LIFETIME_MS : LIFETIME_MS * 1.6)
  },
  dismiss: (id: number) => {
    const next = toasts.filter((t) => t.id !== id)
    if (next.length === toasts.length) return
    toasts = next
    emit()
  },
}
