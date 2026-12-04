# OpenFleetAGV dashboard

Real-time web dashboard of the fleet manager: live map (canvas), KPI tiles with
trend and sparkline, a fleet overview (state breakdown, robot cards), robot
detail with onboard camera and current mission, fleet and order tables, event
and VDA 5050 logs with filters. Operator actions report their outcome as toasts.
Spanish by default (ES/EN toggle), dark by default (light theme available).

The backend contract is [`../docs/api.md`](../docs/api.md).

## Quick start

Requires Node ≥ 22.12.

```bash
npm ci
npm run mock    # terminal 1: mock fleet manager on http://127.0.0.1:8000
npm run dev     # terminal 2: Vite on http://localhost:5173, proxies /api and /ws
```

| Script | What it does |
| --- | --- |
| `npm run dev` | Vite dev server with proxy to `http://localhost:8000` |
| `npm run build` | Type-check (`tsc --noEmit`) and build into `dist/` |
| `npm run preview` | Serve `dist/` with the same proxy (port 4173) |
| `npm test` | Vitest unit tests |
| `npm run mock` | Mock fleet manager (also serves `dist/` from `/` once built) |

Environment overrides: `OPENFLEET_BACKEND` (proxy target for `dev`/`preview`),
`PORT` and `HOST` (mock).

In production the fleet manager serves `web/dist` from `/`.

## Layout of the code

```
src/
  api.ts, types.ts     REST client and types mirroring docs/api.md
  ws.ts                reconnecting WebSocket (backoff + silent-connection watchdog)
  store.ts             pure snapshot reducer (KPI history, event log) + external store
  i18n.ts              the single ES/EN dictionary (`en` is type-checked against `es`)
  prefs.tsx            language and theme
  toast.ts             global store of short-lived action notifications
  map/transform.ts     world <-> screen transforms, hit testing, interpolation
  map/draw.ts          canvas drawing (high-DPI aware)
  map/MapView.tsx      pan/zoom, selection, layers, legend
  components/          header, KPI bar, fleet overview, robot panel, tables, logs
  index.css            design tokens (dark/light), Inter font, shared component classes
mock/
  server.mjs           mock of the whole contract
  layout.json          export of the reference layout
  camera.jpg           placeholder camera frame
test/                  unit tests
```

Regenerate `mock/layout.json` after changing the warehouse (from the repo root):

```bash
.venv/bin/python -c "from openfleet.world.layout import default_layout; print(default_layout().to_json())" > web/mock/layout.json
```

## Map controls

Mouse wheel zooms around the cursor, drag pans, click selects a robot. With the
map focused: arrows pan, `+`/`-` zoom, `0` fits to screen, `Esc` deselects. When
a robot is selected, lidar points and detections show only that robot. Robot
labels avoid each other (moved below or further out, with a leader line).
In the robot panel the arrows step through the fleet and ← returns to the
overview.

## Notes and assumptions

- TypeScript 7 (native compiler) is used only for `tsc --noEmit`; Vite and
  Vitest transpile on their own, so no tooling depends on the compiler's JS API.
- The safety field outlines are schematic (fixed margins around the footprint):
  the API reports which field is active, not its geometry.
- Load and carry-offset dimensions in `map/draw.ts` mirror
  `openfleet.world.layout` and `openfleet.common.specs`.
- KPI sparklines are built in the browser from the snapshots received since the
  page was loaded (one sample every 2 s of simulation time, last 120). The trend
  under each value compares with the sample one simulated minute earlier.
- The font (Inter) is bundled with the build, so the dashboard works offline.
- In development, React's strict mode logs one "WebSocket is closed before the
  connection is established" warning at startup; it does not happen in builds.
- The mock is only a stand-in: its motion and KPIs are not realistic.
