// Per-viewer preferences (language, theme) and the translation hook.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { isMessageKey, translate, type Lang, type MessageKey } from './i18n'
import { load, save } from './lib/storage'

export type Theme = 'dark' | 'light'
export type T = (key: MessageKey, params?: Record<string, string | number>) => string

interface Prefs {
  lang: Lang
  theme: Theme
  t: T
  /** Translate a key built from backend data, falling back to the raw value. */
  tv: (prefix: string, value: string) => string
  toggleLang: () => void
  toggleTheme: () => void
}

const PrefsContext = createContext<Prefs | null>(null)

export function PrefsProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>(() => (load<string>('lang', 'es') === 'en' ? 'en' : 'es'))
  const [theme, setTheme] = useState<Theme>(() => (load<string>('theme', 'dark') === 'light' ? 'light' : 'dark'))

  useEffect(() => {
    document.documentElement.lang = lang
    save('lang', lang)
  }, [lang])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    save('theme', theme)
  }, [theme])

  const t = useCallback<T>((key, params) => translate(lang, key, params), [lang])
  const value = useMemo<Prefs>(
    () => ({
      lang,
      theme,
      t,
      tv: (prefix, v) => {
        const key = `${prefix}.${v}`
        return isMessageKey(key) ? t(key) : v
      },
      toggleLang: () => setLang((l) => (l === 'es' ? 'en' : 'es')),
      toggleTheme: () => setTheme((th) => (th === 'dark' ? 'light' : 'dark')),
    }),
    [lang, theme, t],
  )

  return <PrefsContext value={value}>{children}</PrefsContext>
}

export function usePrefs(): Prefs {
  const prefs = useContext(PrefsContext)
  if (!prefs) throw new Error('usePrefs must be used inside PrefsProvider')
  return prefs
}
