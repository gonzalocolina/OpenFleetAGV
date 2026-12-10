# Architecture

OpenFleetAGV is split the way a real deployment is: **robots** (onboard software), a
**fleet manager** (master control) and **plant systems** (WMS/MES) that only talk to
each other through messages. The simulator replaces the physical world and nothing else.

```mermaid
flowchart LR
  subgraph SIM["Simulator process (openfleet sim --remote-robots)"]
    W["World physics<br/>diff-drive · collisions<br/>people · forklifts · loads"]
    HS["Hardware service<br/>samples + actuator RPC"]
    P["Plant / WMS emulation<br/>trucks · lines · kitting"]
    W --> HS
  end
  subgraph R["Onboard process (openfleet robots)"]
    L["MCL localisation<br/>on the SLAM map"]
    N["Path following<br/>(regulated pure pursuit)"]
    SF["Safety scanner fields<br/>(speed-dependent)"]
    V["Vision: detector + PnP<br/>pose of pallets/carts/people"]
    D["Docking controller<br/>(visual servoing)"]
    VC["VDA 5050 v3 client"]
  end
  HS -- "openfleet/hw/v1" --> R
  B(("MQTT broker"))
  subgraph FM["Fleet manager process (openfleet fleet)"]
    O["Transport orders"]
    DI["Dispatcher<br/>baseline | AI (evolution strategy, ONNX)"]
    T["Traffic control<br/>node reservation = VDA base/horizon"]
    H["Predictive maintenance & battery<br/>(LightGBM)"]
    API["REST + WebSocket API"]
  end
  UI["Web dashboard<br/>React + canvas"]
  VC <-- "order · instantActions · state<br/>visualization · connection · factsheet" --> B
  P -- "wms/requests · wms/stations" --> B
  B <--> FM
  UI <--> API
```

## Processes and topics

`openfleet demo` starts four processes:

| Process | Responsibility |
| --- | --- |
| `openfleet broker` | MQTT 3.1.1 broker (amqtt, pure Python). Any broker works (mosquitto, EMQX…). |
| `openfleet sim --remote-robots` | World physics, plant emulation, digital-twin publisher, and the hardware service. No onboard logic. |
| `openfleet robots` | Onboard software of every robot. Each robot opens **its own MQTT connection** with a VDA 5050 last-will `connection` message, and a hardware client. |
| `openfleet fleet` | Fleet manager, REST/WebSocket API, dashboard static files. |

Headless runs (`openfleet headless`, the benchmarks) keep the agents in the simulator process, calling `SimHardware` directly, so a shift stays deterministic and faster than real time. Those calls are the same methods the hardware service wraps. `openfleet sim` without `--remote-robots` does the same, for debugging one process.

### Hardware bus

`openfleet/hw/v1/<serial>/sample` (sim → robot, retained) is one physics step: simulator time, wheel odometry, velocity, lidar, telemetry, the failure flag and the carried load. The robot ticks once per sample, on that clock. `.../cmd` (robot → sim) is the velocity applied on the next step. `.../rpc` answers lift, lower, charger contacts, the docking-target hint, load identification and a camera JPEG. The renderer and its labels stay in the simulator; the robot gets pixels. Ground truth for evaluation still travels only on `openfleet/twin/snapshot`, and the fleet manager does not use it for decisions.

| Topic | Direction | Content |
| --- | --- | --- |
| `uagv/v3/OpenFleet/<serial>/order` | fleet → robot | VDA 5050 order (nodes/edges, base & horizon, node actions `pick`, `drop`, `startCharging`) |
| `uagv/v3/OpenFleet/<serial>/instantActions` | fleet → robot | `startPause`, `stopPause`, `cancelOrder`, `initPosition`, `clearErrors`… |
| `uagv/v3/OpenFleet/<serial>/state` | robot → fleet | VDA 5050 state (1 Hz + on change) |
| `uagv/v3/OpenFleet/<serial>/visualization` | robot → fleet | pose/velocity at 5 Hz |
| `uagv/v3/OpenFleet/<serial>/connection`, `/factsheet` | robot → fleet | retained |
| `openfleet/v1/<serial>/telemetry` | robot → fleet | *extension*: battery, motor, vibration, safety and localisation telemetry (1 Hz) — input of the predictive models |
| `openfleet/v1/<serial>/perception` | robot → fleet | *extension*: lidar points, detections, remaining path (2 Hz) for the dashboard |
| `openfleet/v1/<serial>/camera` | robot → fleet | *extension*: JPEG of the onboard camera with detections |
| `openfleet/wms/requests`, `openfleet/wms/stations`, `openfleet/wms/orders` | plant ⇄ fleet | transport requests and station occupancy (MES/WMS integration) |
| `openfleet/twin/snapshot` | sim → fleet | ground truth for the digital-twin view and evaluation **only** (never used for decisions) |
| `openfleet/sim/control` | fleet → sim | simulation speed, demo fault injection, repair |

Every VDA 5050 message is validated against the official v3.0.0 JSON schemas in the
test suite (`tests/test_vda5050.py`), and robots validate incoming orders at runtime.

## What runs on the robot

`src/openfleet/robot/agent.py` is the onboard software. It only sees the world through
the hardware port (`SimHardware` in-process, `RemoteHardware` over the bus) — lidar,
odometry, camera pixels, lift, charger contacts. That is the seam where real drivers plug in.

1. **Localisation** (`robot/slam/localization.py`): Monte-Carlo localisation on the map
   built once during commissioning with the graph SLAM (`robot/slam/slam.py`), no reflectors
   or markers. During docking the filter is frozen and the manoeuvre runs on odometry.
2. **Order execution**: VDA 5050 semantics — base vs horizon, order updates stitched at the
   last base node, node actions with blocking types, `actionStates`, `cancelOrder`.
3. **Navigation** (`robot/navigation.py`): regulated pure pursuit along the released nodes,
   in-place rotations, obstacle-aware speed regulation within the edge corridor and the
   zone speed limits that the fleet manager sets as `maximumSpeed` on edges.
4. **Safety** (`robot/safety.py`): emulated safety laser scanner with speed-dependent
   protective/warning fields sized as *S = v·t_r + v²/2a + C*; it overrides navigation,
   counts protective stops, mutes only the docking target during docking, and enlarges the
   warning field when the camera classifies a person ahead.
5. **Perception** (`vision/`): detector (pallet, cart, person, forklift, robot) + keypoints →
   PnP pose of the load; ground-plane position of people.
6. **Docking** (`robot/docking.py`): vision-guided approach with repeated measurements fused
   in the odometry frame, straight insertion, lift, retreat; an obstruction watchdog aborts
   on fork contact.

## What runs in the fleet manager

`src/openfleet/fleet/manager.py` orchestrates; each concern has its own module:

| Module | Responsibility |
| --- | --- |
| `model.py` | `TransportOrder`, `Job`, `RobotRecord` |
| `traffic.py` | Node reservation (VDA 5050 base/horizon), atomic critical sections, deadlock detection, `TimedPlanner` |
| `vda_orders.py` | VDA 5050 order / order-update messages of a job (zone speed limits, station headings) |
| `maintenance.py` | Predictive-maintenance policy |
| `kpi.py` | Lead times (completed and Kaplan–Meier incl. open orders), `StallMonitor` |
| `views.py` | Robot and snapshot views for the REST/WebSocket API |

* **Transport orders** from the plant (WMS requests) or the REST API / dashboard,
  validated against station occupancy.
* **Dispatching** through the `Dispatcher` protocol (`dispatch/interface.py`): the same object
  runs in the fast abstract simulator used for training and in the real fleet manager.
* **Traffic control** (`fleet/traffic.py`): each robot only gets released (VDA 5050 *base*)
  the next nodes it could reserve exclusively (plus their conflict zone); the rest stays
  *horizon*. Lanes are one-way, so head-on encounters cannot happen on them. A base is extended
  all-or-nothing up to the next node outside a conflict zone, so no robot stops inside a corner or
  junction. Routes are chosen by earliest predicted arrival given the other robots' routes.
  Circular waits that still occur are detected on the wait-for graph and resolved by re-routing,
  and a robot reporting `pathBlocked` gets a new order around the obstacle.
* **Lost messages**: each robot's `state` is compared with the last order / order update sent to
  it; what it has not acknowledged after 3 s is sent again.
* **Charging & parking**: dispatcher decisions plus fleet hygiene (idle robots never stay on a lane).
* **Predictive maintenance**: a `HealthMonitor` per robot consumes telemetry; robots whose
  predicted failure risk crosses the threshold are pulled out of service before failing.
* **KPIs**: throughput, lead times (also counting open orders), oldest open order, robot time
  stuck with a job, utilisation, empty travel, protective stops, collisions (ground truth),
  localisation error (ground truth).

## Two ways to run the same code

* **Live** (`openfleet demo`): separate processes over a real MQTT broker, paced in real time
  (speed factor adjustable from the dashboard). The onboard stack is its own process.
* **Headless** (`openfleet headless`, `openfleet.sim.headless`): the same robot and fleet classes
  over a deterministic in-process bus, with `SimHardware` linked directly, faster than real time.
  Benchmarks and tests use this mode. The bus can emulate latency, jitter, QoS 0 loss and
  disconnections on the simulation clock (`vda5050.bus.NetworkModel`), so the fleet ⇄ robot
  protocol is also exercised under the conditions a real MQTT network produces
  (`tests/test_network.py`, `bench_fullsim.py --latency/--jitter/--loss`).
