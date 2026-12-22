# Fleet manager API (dashboard ⇄ fleet manager)

Served by the fleet manager (FastAPI) on `http://127.0.0.1:8000` by default
(`openfleet fleet --http-host`). There is no authentication. The production build of
the dashboard (`web/dist`) is served from `/` by the same process. During frontend
development, Vite proxies `/api` and `/ws` to port 8000.

The live snapshot WebSocket accepts a browser `Origin` only from localhost or from an IP
address. See [SECURITY.md](../SECURITY.md).

All coordinates are metres in the map frame (origin south-west corner, x east, y north,
theta counter-clockwise radians). Times are seconds of simulation clock unless stated.

## REST

| Method | Path | Body | Response |
| --- | --- | --- | --- |
| GET | `/api/health` | – | `{ok, t, robots}` |
| GET | `/api/layout` | – | `Layout` (see below) |
| GET | `/api/robots` | – | `RobotView[]` |
| GET | `/api/robots/{id}` | – | `RobotView` |
| POST | `/api/robots/{id}/pause` | – | `{ok}` (VDA 5050 instantAction `startPause`) |
| POST | `/api/robots/{id}/resume` | – | `{ok}` (`stopPause`) |
| POST | `/api/robots/{id}/charge` | – | `{ok}` |
| POST | `/api/robots/{id}/goto` | `{station}` | `{ok, order}` |
| POST | `/api/robots/{id}/fault` | `{component?: "drive_motor"\|"battery"\|"lidar"\|"wheel", timeToFailure?: s}` | `{ok}` — demo: a degradation that ends in a failure, for the predictive-maintenance pipeline to catch |
| GET | `/api/robots/{id}/camera.jpg` | – | JPEG, latest onboard camera frame with detections drawn |
| GET | `/api/orders` | `?status=...` (optional) | `TransportOrder[]` (most recent first, max 200) |
| POST | `/api/orders` | `{source, destination, priority?: "normal"\|"high"\|"urgent"}` | `{ok, order}` |
| DELETE | `/api/orders/{id}` | – | `{ok}` |
| GET | `/api/events` | – | fleet event log, most recent first (stalls, faults, maintenance, re-plans) |
| GET | `/api/kpis` | – | `Kpis` |
| GET | `/api/dispatcher` | – | `{mode: "baseline"\|"ai", available: string[]}` |
| PUT | `/api/dispatcher` | `{mode}` | `{ok, mode}` |
| GET | `/api/map.png` | – | PNG of the SLAM occupancy map shared by the fleet |
| GET | `/api/vda5050/log` | – | last 200 VDA 5050 MQTT messages `{t, topic, direction, payload}` |
| POST | `/api/sim/speed` | `{factor}` | `{ok, factor}` — clamped to 0.25–20. The dashboard offers 0.5, 1, 2, 5 and 10 |

## WebSocket `/ws`

The server pushes one JSON message ~5 times per second:

```jsonc
{
  "type": "snapshot",
  "t": 123.4,                 // simulation time (s)
  "simSpeed": 1.0,
  "robots": RobotView[],
  "humans":   [{"id": "H1", "x": 1, "y": 2, "theta": 0, "kind": "worker"}],
  "forklifts":[{"id": "F1", "x": 1, "y": 2, "theta": 0, "length": 2.2, "width": 1.1}],
  "loads":    [{"id": "PAL-0007", "kind": "pallet"|"cart", "x": 1, "y": 2, "theta": 0,
                "station": "DOCK_2"|null, "carriedBy": "AMR-01"|null}],
  "orders": TransportOrder[],  // active + last 30 finished
  "kpis": Kpis,
  "events": [{"t": 120.1, "level": "info"|"warn"|"error", "robot": "AMR-02"|null, "msg": "..."}],
  "wallTime": 1765100000.0,   // server wall clock (Unix s)
  "cpu": 0.23                 // host CPU in use over the last second (0..1), null if unknown
}
```

### `RobotView`

```jsonc
{
  "id": "AMR-01", "kind": "pallet" | "cart", "manufacturer": "OpenFleet", "serialNumber": "AMR-01",
  "pose": {"x": 0, "y": 0, "theta": 0},          // onboard localisation estimate
  "truePose": {"x": 0, "y": 0, "theta": 0},      // simulator ground truth (for the twin view)
  "velocity": {"v": 0.0, "w": 0.0},
  "footprint": {"length": 1.8, "width": 0.8},    // centred on pose
  "state": "IDLE"|"MOVING"|"DOCKING"|"CHARGING"|"PAUSED"|"WAITING"|"ERROR"|"MAINTENANCE",
  "orderId": "ORD-0012" | null,
  "path": [[x, y], ...],                          // remaining planned path
  "battery": {"soc": 0.83, "charging": false, "voltage": 48.7, "minutesToEmpty": 142.0,
              "chargeRecommended": false},
  "health": {"failureRisk": 0.04, "component": "drive_motor"|null, "anomaly": 0.1},
  "safety": {"field": "clear"|"warning"|"protective", "speedLimit": 1.2, "nearestHuman": 4.2,
             "protectiveLength": 0.45, "warningLength": 1.85, "protectiveStops": 0},
  "localization": {"error": 0.03, "confidence": 0.97},   // error vs ground truth (m), twin only
  "load": "PAL-0007" | null,
  "detections": [{"cls": "person"|"pallet"|"cart"|"forklift", "conf": 0.9, "x": 1, "y": 2}],
  "scan": [[x, y], ...],                          // ~90 lidar endpoints in map frame
  "scanUnmapped": [3, 4, 17],                     // indices into `scan` not on the static map (dynamic obstacles)
  "scanPose": {"x": 0, "y": 0, "theta": 0}        // robot pose when `scan` was captured (optional)
}
```

### `TransportOrder`

```jsonc
{"id": "ORD-0012", "source": "DOCK_2", "destination": "LINE_3", "kind": "pallet",
 "priority": "normal", "status": "pending"|"assigned"|"active"|"done"|"failed"|"cancelled",
 "robot": "AMR-01"|null, "createdAt": 10.0, "startedAt": 12.0|null, "finishedAt": null,
 "origin": "wms"|"api", "vdaOrderId": "..."|null}
```

### `Kpis`

```jsonc
{"throughputPerHour": 42.0, "completed": 17, "failed": 0, "pending": 3, "open": 4,
 "meanLeadTime": 180.2, "p95LeadTime": 260.0,
 "meanLeadTimeInclOpen": 195.0, "p95LeadTimeInclOpen": 310.0,   // Kaplan–Meier, open orders censored
 "p95LeadTimeInclOpenIsLowerBound": false, "oldestOpen": 140.0,
 "utilization": 0.71, "emptyTravelRatio": 0.38, "protectiveStops": 2, "collisions": 0,
 "meanLocalizationError": 0.04, "failures": 0, "maintenancePrevented": 1, "orderResends": 0,
 "stuckEpisodes": 1, "stuckSeconds": 75.0, "longestStuck": 75.0, "stuckNow": 0,  // robot with a job, not moving 0.3 m for 60 s
 "longestNoDelivery": 210.0, "dispatcher": "ai"}
```

### `Layout`

Output of `openfleet.world.layout.Layout.to_dict()`: `width`, `height`, `boxes[]`
(`id, kind, x, y, length, width, theta, height`; kinds wall/rack/column/conveyor/charger/kitting/dock_door),
`stations{}` (`id, kind, node, label_es, label_en, aliases, load_kind, load_pose`),
`nodes{id: [x, y]}`, `edges[[a, b]]`, `zones[]` (`id, kind, polygon, max_speed`), `pedNodes`, `pedEdges`.
