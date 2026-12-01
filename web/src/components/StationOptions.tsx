import { usePrefs } from '../prefs'
import type { Layout, Station } from '../types'

const KINDS: Station['kind'][] = ['dock', 'line', 'store', 'lineside', 'kit', 'charger', 'park']

/** <option> list of layout stations grouped by kind. */
export function StationOptions({ layout, exclude = [] }: { layout: Layout | null; exclude?: Station['kind'][] }) {
  const { t, lang } = usePrefs()
  if (!layout) return null
  const stations = Object.values(layout.stations)
  return KINDS.filter((kind) => !exclude.includes(kind)).map((kind) => (
    <optgroup key={kind} label={t(`stationKind.${kind}`)}>
      {stations
        .filter((s) => s.kind === kind)
        .map((s) => (
          <option key={s.id} value={s.id}>
            {lang === 'es' ? s.label_es : s.label_en}
          </option>
        ))}
    </optgroup>
  ))
}
