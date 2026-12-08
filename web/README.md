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
  index.css            design tokens (dark/light), IBM Plex, shared component classes
mock/
  server.mjs           mock of the whole contract (reads maps/hall_1.layout.json)
  camera.jpg           placeholder camera frame
test/                  unit tests
```

## Map controls

Mouse wheel zooms around the cursor, drag pans, click selects a robot. With the
map focused: arrows pan, `+`/`-` zoom, `0` fits to screen. Anywhere on the page
(outside form fields): `1`–`9` select a robot, `Esc` steps back (cancels picking
a station, clears the legend highlight, lets go of a focused order, then
deselects), and `L`, `D`, `G`
toggle the lidar, detections and true-pose (ghost) layers, and `F` (or the
locate button) keeps the selected robot centred until you pan. Hovering a robot
or a station shows a tooltip (state, battery and order; full name and loads).
When a robot is selected, lidar points and detections show only that robot, and
the stations of its order are outlined (destination solid, source dashed). Robot labels keep clear of each other, of zone and
station names and of other robots (placed above, below, beside, or further out
with a leader line), and stay inside the hall when they can. The selected robot
has the same accent-coloured frame at every zoom. Zoomed out, stations show their
code (C1, A2) and each group its name (CHARGERS); the full name appears when
zooming in or on hover. Once the whole hall is no longer in view (zoomed in or
following), an overview inset in the bottom-left corner shows where the view is;
clicking it moves there. The legend lists only the states some robot is in, and
clicking one highlights those robots.
Clicking a row of the orders table shows that order on the map: its source and
destination outlined, its robot selected, every other robot faded and their paths
hidden (click again, the × in the legend strip or `Esc` to let go).
In the robot panel the arrows step through the fleet and ← returns to the
overview; the crosshair next to the station list picks the destination on the map.
The camera and what the robot detected in it share one section; fault injection
sits apart at the bottom, under "Demo", and takes two clicks. A negative speed
(backing onto a load) is shown as "reversing" rather than with a minus sign.
The dock and the side panel can be resized by dragging their edge (double-click
restores the default size).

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
  Until the first order is completed, throughput and lead times share a single
  cell, since they have nothing to show. A blue tick on a sparkline marks a
  dispatcher switch; the protective-stop tile turns amber for a minute after a
  new stop.
- The header keeps the link status (CPU and update rate in its tooltip; CPU shows
  only when high), the simulated clock with its time factor, and the dispatcher.
- The fonts (IBM Plex Sans and Mono) are bundled with the build, so the dashboard works offline.
- In development, React's strict mode logs one "WebSocket is closed before the
  connection is established" warning at startup; it does not happen in builds.
- The mock is only a stand-in: its motion and KPIs are not realistic.
- The safety scanner keeps evaluating while a robot stands still, so a robot
  parked nose-in at a charger reports `protective`. The dashboard only shows that
  as a protective stop (red) while the robot is moving, docking or waiting;
  otherwise it reads "Standby" in grey (`src/lib/safety.ts`).
