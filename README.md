# OpenFleetAGV

**An open-source digital twin of an autonomous mobile robot fleet in a warehouse — VDA 5050 between the fleet manager and the robots, a deterministic simulator in place of the building, and learned models where they change a physical outcome. Every number is reproducible on a laptop CPU.**

[![CI](https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml/badge.svg)](https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![VDA 5050 v3.0.0](https://img.shields.io/badge/VDA%205050-v3.0.0-orange)
![ROS 2 Lyrical](https://img.shields.io/badge/ROS%202-Lyrical%20Luth-22314E)

![OpenFleetAGV dashboard](docs/img/demo.gif)

Six robots of two types (pallet AMRs with forks and under-ride cart AMRs) work in a 50 × 30 m hall
with racks, docks, production lines, kitting stations, **people and manually driven forklifts**. They:

| | What happens | How |
| --- | --- | --- |
| 🗺️ | **Map and localise without infrastructure** (no reflectors, tape or codes) | Own graph SLAM + Monte-Carlo localisation on a 2D lidar; also verified with **slam_toolbox + Nav2 on ROS 2 Lyrical** through a bridge |
| 📦 | **Find pallets and carts with a camera, estimate their pose and dock** | CenterNet-style detector (MIT-compatible licence, ONNX, 7 ms on CPU) + keypoints → PnP, refined with a lidar fit of the pallet face |
| 🦺 | **Detect people and obstacles and react safely** | Emulated safety laser scanner with speed-dependent protective/warning fields; camera classifies people to enlarge the warning field |
| 🧠 | **Get missions from an AI orchestrator that beats a heuristic baseline** | Learned dispatcher (evolution strategy, ONNX) vs FIFO + nearest robot: **−49 % mean and −53 % p95 lead time** in the plant simulator |
| 🔋 | **Anticipate when to charge and when they will fail** | LightGBM on telemetry: battery minutes-to-empty, failure-within-30-min classifier; the fleet pulls robots for maintenance **before** they break |
| 📡 | **Are supervised and controlled in real time** | **VDA 5050 v3.0.0** over MQTT (every message schema-validated) + React dashboard: live map, camera view, safety fields, orders, KPIs, VDA 5050 log |

> Everything runs on a 6-core laptop CPU with no GPU — the demo, the training and every benchmark in this README.

## Results

Every number below is produced by a script in [`scripts/`](scripts) and stored in [`results/`](results).
Nothing is hand-typed: rerun the script and you get the same table (seeded).

### Full system — one simulated hour, three seeds, people and forklifts on the floor

<!-- fullsim:start -->
| Dispatcher | Deliveries / h (min–max over seeds) | Mean lead time | p95 lead time | Collisions while moving | Contacts with people | Closest pass to a person | Pick-ups succeeded | Localisation error mean / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO + nearest (baseline) | 29.3 (2–43) | 222 s | 349 s | 0 | 0 | 12 cm | 94/97 (97%) | 1.7 / 2.4 cm |
| AI dispatcher | 44.0 (41–46) | 211 s | 311 s | 0 | 0 | 12 cm | 138/141 (98%) | 2.1 / 6.6 cm |

3 seeds (0, 1, 2) × 1 h of simulated time per dispatcher, 6 robots, 8 people, 2 manual forklifts, camera + lidar docking. [`scripts/bench_fullsim.py`](scripts/bench_fullsim.py) → [`results/fullsim_benchmark.json`](results/fullsim_benchmark.json)
<!-- fullsim:end -->

How to read it: across 6 simulated hours with people walking through the robots' lanes there was **no collision
and no contact with a person** (closest pass 12 cm), the robots kept localising to ~2 cm, and 97–98 % of the
pallet/cart pick-up attempts succeeded. The AI dispatcher's higher average (44 vs 29 deliveries/h) comes mostly
from **one baseline run that stalled** (2 deliveries in the hour, robots queueing behind a robot that could not turn
next to waiting people — see [limitations](docs/limitations.md)); the other two baseline runs delivered 43/h, the
same as the AI. What the full simulation does show is that the AI was consistent (41–46/h) and had a shorter p95
lead time; the large lead-time gains of the plant simulator below do not transfer one-to-one here, where waits for
people and traffic dominate. Three seeds are a small sample: treat these numbers as indicative.

### Fleet orchestration — learned dispatcher vs industry-standard heuristic

8 scenarios (light → overload, 4–11 robots, low battery) × 30 held-out 8-hour shifts in the fast plant
simulator; ratios relative to FIFO + nearest robot, lower is better.
[`scripts/bench_dispatch.py`](scripts/bench_dispatch.py) → [`results/dispatch_benchmark.json`](results/dispatch_benchmark.json)

| Dispatcher | Mean lead time | p95 lead time | SLA misses / shift | Orders / h | Stranded robots |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIFO + nearest robot (baseline) | 1.00 | 1.00 | 283 | 99.1 | 0 |
| Hungarian assignment | 0.74 | 0.67 | 242 | 104.7 | 0 |
| Hungarian + opportunity charging | 0.63 | 0.55 | 215 | 106.2 | 0 |
| Nearest task | 0.63 | 0.87 | **136** | 107.8 | 0 |
| Prior rule only (no learning) | 0.54 | 0.62 | 139 | 109.1 | 0 |
| **AI (prior + learned correction)** | **0.51** | **0.47** | 152 | **109.9** | 0 |

Fleet sizing for pre-sales ([`scripts/fleet_sizing.py`](scripts/fleet_sizing.py)): to keep the p95 lead time under 10 min, the AI
dispatcher needs **5 robots instead of 6 at 60 pallet moves/h, and 8 instead of 9 at 100 moves/h**. Most of the mean-lead-time gain
comes from the hand-designed prior; learning mainly improves the tail (p95 ×0.47 vs ×0.62). Not best everywhere: the simple
nearest-task rule misses fewer due times — see [`src/openfleet/dispatch/README.md`](src/openfleet/dispatch/README.md).

The same policies on the `floor` fidelity (junction waits, a queue behind a long stall, docking retries — the waits
the full simulation is actually made of) still put the AI at about half the baseline lead time, and the learned
correction is again mostly the tail. Eight seeds, not thirty: [`results/dispatch_floor.json`](results/dispatch_floor.json).

### Docking — what each sensor contributes

Loads placed by hand (σ = 6 cm, 3°); success = the forks/lift accept the load with no impact. 20 trials per row.
[`scripts/bench_docking.py`](scripts/bench_docking.py) → [`results/docking_benchmark.json`](results/docking_benchmark.json)

| Load | Guidance | Success | Lateral error (median) | Yaw error (median) |
| --- | --- | ---: | ---: | ---: |
| Pallet | blind (nominal station pose) | 5 % | 34 mm | 1.60° |
| Pallet | lidar face fit only | 75 % | 7 mm | 0.40° |
| Pallet | camera only | 90 % | 8 mm | 0.85° |
| Pallet | **camera + lidar** | **100 %** | **5 mm** | **0.40°** |
| Cart | blind | 45 % | 33 mm | 1.90° |
| Cart | **camera** | **100 %** | **3 mm** | **0.20°** |

Errors are measured on successful pick-ups only.

### Perception, localisation, prediction

| Capability | Metric | Result | Baseline | Source |
| --- | --- | ---: | ---: | --- |
| Object detection (pallet, cart, person, forklift, robot) | mAP@0.5, held-out synthetic | **0.77** | – | [`vision_eval.json`](results/vision_eval.json) |
| Pallet pose (1–2 m) | median error at the fork-entry face | **0.46 cm** | 2.3 cm (bbox heuristic) | [`vision_eval.json`](results/vision_eval.json) |
| SLAM map quality | F1 of occupied cells vs ground truth | **0.976** | – | [`slam_eval.json`](results/slam_eval.json) |
| Localisation while driving (6 robots, people) | mean / p95 position error | **1.0 / 1.8 cm** | 17 / 50 cm (odometry only) | [`slam_eval.json`](results/slam_eval.json) |
| Global localisation / kidnapped robot | success, median time | **100 % / 2.8 s**, **100 % / 6.2 s** | – | [`slam_eval.json`](results/slam_eval.json) |
| Failure prediction (30 min horizon) | ROC-AUC / failures warned | **0.81 / 84 %** | 0.73 / 61 % (threshold rules) | [`predict_eval.json`](results/predict_eval.json) |
| Battery minutes-to-empty | MAE | **50 min** | 133 min (coulomb counting) | [`predict_eval.json`](results/predict_eval.json) |
| ROS 2 interoperability | slam_toolbox map F1 through the bridge | **0.97** | – | [`ros2/results.json`](ros2/results.json) |

All perception and prediction models are trained on **synthetic** data from the simulator. They show the
pipeline and the engineering, not real-world accuracy — see [limitations](docs/limitations.md).

## Architecture

```mermaid
flowchart LR
  subgraph SIM["Simulator · openfleet sim"]
    W["World physics<br/>people · forklifts · loads"]
    HS["Hardware service"]
    P["Plant / WMS emulation"]
    W --> HS
  end
  subgraph R["Onboard software · openfleet robots"]
    L["MCL localisation"]
    N["Navigation"]
    SF["Safety fields"]
    V["Vision + lidar<br/>docking"]
    VC["VDA 5050 client"]
  end
  HS -- "lidar · odometry · camera · cmd" --> R
  B(("MQTT"))
  subgraph FM["Fleet manager · openfleet fleet"]
    O["Orders"]
    DI["AI dispatcher"]
    T["Traffic control<br/>(VDA base / horizon)"]
    H["Predictive maintenance<br/>& battery"]
    API["REST + WebSocket"]
  end
  UI["Web dashboard"]
  ROS["ROS 2 bridge<br/>slam_toolbox · Nav2"]
  VC <-- "VDA 5050 v3" --> B
  P <--> B
  B <--> FM
  API <--> UI
  W -. "LaserScan · Odometry · TF" .-> ROS
```

Robots, fleet manager and plant systems only talk through messages, exactly as in a real deployment; the
simulator only replaces the physical world. In the demo the onboard software is its own process: it sees
lidar, odometry and camera pixels through the hardware bus, and never the simulator's ground truth.
Headless benchmarks keep the same hardware methods in-process so a run stays deterministic.
Details: [docs/architecture.md](docs/architecture.md).
Why each technology was chosen (checked against what is current in December 2026): [docs/decisions.md](docs/decisions.md).

## Quick start (< 5 minutes)

Requirements: Linux or macOS, `git`, `make`, `curl`, Node.js ≥ 22.12. Python is installed automatically by [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/gonzalocolina/OpenFleetAGV.git
cd OpenFleetAGV
make demo            # installs uv + dependencies, builds the dashboard, starts everything
```

Open **http://localhost:8000**. No GPU, no API keys, no models to download: the trained models are in the repository.

Or with Docker: `docker compose up --build`.

In the dashboard you can follow a robot's camera with its detections, watch the safety fields grow with speed,
create transport orders, switch between the baseline and the AI dispatcher, speed up the simulation (×10), inspect
every VDA 5050 message, and press **"Simulate fault"** on a robot: the predictive model flags it a few minutes before
the breakdown and the fleet manager sends it to maintenance.

Other commands:

```bash
uv run openfleet headless --duration 600     # whole system, faster than real time, prints KPIs
make test                                     # Python + web tests
make bench                                    # re-runs every benchmark of this README (slow)
cd ros2 && pixi run slam                      # ROS 2 Lyrical + slam_toolbox on the simulated hall (see docs/ros2.md)
```

## Standards and good practice

* **VDA 5050 v3.0.0** — orders with base/horizon, order updates, instant actions, `state`, `visualization`,
  `connection` (MQTT last will), `factsheet`; validated against the official JSON schemas in the tests.
* **ROS 2 Lyrical Luth (LTS)** — bridge publishing `sensor_msgs/LaserScan`, `nav_msgs/Odometry`, TF, `/clock`;
  slam_toolbox and Nav2 run on the simulated hall. Maps are saved in `map_server` format (PGM + YAML).
* **Safety-scanner logic in the spirit of ISO 3691-4 / ISO 13849** — speed-dependent protective and warning
  fields, minimum-distance sizing, muting limited to the docking target. (An emulation, not a certified function.)
* **Licences** — MIT; every runtime dependency is permissive. YOLO/Ultralytics (AGPL-3.0) was deliberately not used.

## Repository map

| Path | Content |
| --- | --- |
| [`src/openfleet/sim`](src/openfleet/sim) | World physics, lidar, people and forklifts, plant emulation, headless runner |
| [`src/openfleet/robot`](src/openfleet/robot) | Onboard software: VDA 5050 client, navigation, safety, docking, [SLAM & localisation](src/openfleet/robot/slam) |
| [`src/openfleet/vision`](src/openfleet/vision) | Camera renderer, detector training/inference, pose estimation |
| [`src/openfleet/fleet`](src/openfleet/fleet) | Fleet manager, traffic control, REST/WebSocket API |
| [`src/openfleet/dispatch`](src/openfleet/dispatch) | Dispatchers, fast plant simulator, training, fleet sizing |
| [`src/openfleet/predict`](src/openfleet/predict) | Telemetry/degradation simulator, battery and failure models |
| [`src/openfleet/vda5050`](src/openfleet/vda5050) | VDA 5050 v3 messages, official schemas, MQTT bus |
| [`web/`](web) | React dashboard |
| [`ros2/`](ros2) | ROS 2 package, launch files, pixi environment, SDF world export |
| [`docs/`](docs) | [Architecture](docs/architecture.md), [decisions](docs/decisions.md), [limitations](docs/limitations.md), [ROS 2](docs/ros2.md), [API](docs/api.md), [benchmarks](docs/benchmarks.md) |

## Licence

[MIT](LICENSE). The VDA 5050 JSON schemas in `src/openfleet/vda5050/schemas` are © VDA, MIT-licensed.
