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
| 🗺️ | **Map and localise without infrastructure** (no reflectors, tape or codes) | Own graph SLAM + Monte-Carlo localisation on a 2D lidar; slam_toolbox also builds the map through an experimental ROS 2 Lyrical bridge |
| 📦 | **Find pallets and carts with a camera, estimate their pose and dock** | CenterNet-style detector (MIT-compatible licence, ONNX, 7 ms on CPU) + keypoints → PnP, refined with a lidar fit of the pallet face |
| 🦺 | **Detect people and obstacles and react safely** | Emulated safety laser scanner with speed-dependent protective/warning fields; camera classifies people to enlarge the warning field |
| 🚦 | **Share lanes without locking each other up** | VDA 5050 base/horizon node reservation, atomic critical sections at corners, time-aware route choice, stall detection; measured on 16 paired seeds |
| 🧠 | **Get missions from a dispatcher** | A hand-designed scoring rule plus a small learned correction (evolution strategy, ONNX), compared with FIFO + nearest robot in the full simulation and in a fast plant model |
| 🔋 | **Predictive maintenance pipeline** (synthetic data only) | LightGBM on simulated telemetry: battery minutes-to-empty, failure-within-30-min classifier wired into the fleet manager. Trained and tested on the simulator's own degradation model, so it shows the plumbing, not predictive skill |
| 📡 | **Are supervised and controlled in real time** | **VDA 5050 v3.0.0** over MQTT (every message schema-validated, lost messages re-sent, tested with latency, loss and disconnections) + React dashboard: live map, camera view, safety fields, orders, KPIs, VDA 5050 log |

> Everything runs on a 6-core laptop CPU with no GPU — the demo, the training and every benchmark in this README.

## Results

Every number below is produced by a script in [`scripts/`](scripts) and stored in [`results/`](results).
Nothing is hand-typed: rerun the script and you get the same table (seeded).

### Full system — one simulated hour, people and forklifts on the floor

<!-- fullsim:start -->
| Dispatcher | Load | Deliveries / h | Lead time, completed | p95 lead time incl. open orders | Pallets waiting at the gate (end) | Robot time stuck / h | Runs with a stall > 5 min | Contacts with people / other collisions | Closest pass to a person | Pick-ups succeeded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO + nearest (baseline) | 0.7 | 43.1 (40.2–45.9) | 224 (213–235) s | 459 (244–674) s | 3.1 (1.7–4.4) | 23 min | 2/16 | 1 / 0 | 3 cm | 97% |
| AI dispatcher | 0.7 | 38.2 (32.1–44.2) | 262 (179–344) s | 823 (335–1311) s | 4.4 (2.2–6.7) | 51 min | 5/16 | 0 / 0 | 6 cm | 97% |

Mean (95 % t-interval) over 16 seeds × 1 h per dispatcher, 6 robots, 8 people, 2 manual forklifts, camera + lidar docking, trucks arriving on their own clock (open-loop demand; load 1.0 = 30 inbound pallets / h, line and kitting cycles scaled alike). "Incl. open orders" counts orders still open at the end as censored observations (Kaplan–Meier). [`scripts/bench_fullsim.py`](scripts/bench_fullsim.py) → [`results/fullsim_benchmark.json`](results/fullsim_benchmark.json)

Paired difference AI − baseline on the same seeds (mean [95 % bootstrap interval]; * = excludes 0):

| Load | Deliveries / h | Lead time, completed | p95 lead time incl. open | Pallets waiting (end) | Robot time stuck |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7 | -4.9 [-11.7, +1.2] | +38 [-11, +122] s | +364 [-103, +883] s | +1.4 [-0.9, +3.9] | +1658 [-758, +4325] s |
<!-- fullsim:end -->

How to read it:

* **The learned dispatcher does not help in the full simulation.** On the same 16 seeds it delivered
  4.9 pallets/h *fewer* than FIFO + nearest robot. The 95 % interval [−11.7, +1.2] includes zero, so
  there is no evidence either way. The difference comes mostly from three AI runs in which the fleet
  locked up, which is a traffic failure more than a dispatch decision. Its large gains in the fast
  plant model below do not carry over to a floor where waiting for people and for other robots
  dominates.
* **Throughput is set by the floor, not by the dispatcher.** When nothing locks up, both
  dispatchers deliver about 38–49 pallets/h at this load. The runs that fall below that are the ones with
  a long stall, so the "runs with a stall" column matters more than the mean.
* **Safety.** There were 48 simulated fleet-hours (288 robot-hours) across the three configurations here (this table and the
  next). In that time there was **one contact with a person in each baseline configuration**,
  always the same geometry: a robot turning left at ~0.3 m/s on a tight radius drove its front into
  a person standing just beside its straight protective field. Closest passes were a few
  centimetres. The rear of a turning robot is now covered; the front in a bend is not, and the
  attempt to cover it froze the fleet ([decisions §18](docs/decisions.md),
  [limitations](docs/limitations.md)). 97 % of pallet and cart pick-ups succeeded.
* **Earlier versions of this table were wrong.** They reported −49 % lead time for the AI, and a
  benchmark with 3 seeds, closed-loop demand and stalls invisible in the KPIs. The 16-seed runs
  exposed several bugs that had been read as "variance" ([decisions §13–18](docs/decisions.md)).

### Traffic control — what the reservation rules change

<!-- traffic:start -->
| Traffic control | Load | Deliveries / h | Lead time, completed | p95 lead time incl. open orders | Pallets waiting at the gate (end) | Robot time stuck / h | Runs with a stall > 5 min | Contacts with people / other collisions | Closest pass to a person | Pick-ups succeeded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shortest path, no atomic sections | 0.7 | 40.8 (35.9–45.8) | 219 (210–228) s | 633 (284–983) s | 4.1 (2.4–5.7) | 39 min | 5/16 | 1 / 0 | 1 cm | 97% |
| time-aware routing + atomic sections | 0.7 | 43.1 (40.2–45.9) | 224 (213–235) s | 459 (244–674) s | 3.1 (1.7–4.4) | 23 min | 2/16 | 1 / 0 | 3 cm | 97% |

Baseline dispatcher, the same 16 seeds × 1 h as above; only the traffic control differs (both include every fix in [decisions §14–18](docs/decisions.md)).

Paired difference timed − legacy: deliveries/h +2.2 [-2.8, +8.4], lead time +5 [-6, +19] s, p95 incl. open -175 [-580, +189] s, robot time stuck -963 [-3073, +912] s, longest stall -250 [-704, +139] s.
<!-- traffic:end -->

Time-aware routing with atomic critical sections changes the outcome in the expected direction:
fewer runs with a long stall (2 vs 5 of 16) and less robot time stuck. With 16 seeds the paired
intervals still include zero, so this is **suggestive, not established**. The remaining stalls are
traced to known causes:

* a robot backing out of a dead-end spur into a robot driving past it;
* robots stopping beside people at line-side stations.

An attempted fix for the spur case reduced throughput and was reverted
([decisions §15, §18](docs/decisions.md)).

### Under stress — higher load and an imperfect network

<!-- stress:start -->
| Condition | Load | Deliveries / h | Lead time, completed | p95 lead time incl. open orders | Pallets waiting at the gate (end) | Robot time stuck / h | Runs with a stall > 5 min | Contacts with people / other collisions | Closest pass to a person | Pick-ups succeeded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Higher load: FIFO + nearest (baseline) | 1 | 32.1 (14.1–50.1) | 222 (202–242) s | 1485 (198–2773) s | 13.1 (3.5–22.7) | 98 min | 3/8 | 0 / 0 | 14 cm | 99% |
| Higher load: AI dispatcher | 1 | 31.5 (16.5–46.5) | 239 (214–264) s | 1509 (316–2702) s | 13.8 (5.8–21.7) | 105 min | 4/8 | 0 / 0 | 14 cm | 97% |
| Lossy network (150 ms + up to 250 ms, 5% lost): FIFO + nearest (baseline) | 0.7 | 34.6 (21.1–48.1) | 237 (219–256) s | 1074 (-44–2192) s | 6.4 (0.4–12.4) | 73 min | 2/8 | 1 / 0 | 6 cm | 96% |

Over the lossy network 48504 VDA 5050 messages were dropped in 8 runs and the fleet manager re-sent 413 orders / order updates that robots had not acknowledged. [`results/fullsim_load.json`](results/fullsim_load.json), [`results/fullsim_network.json`](results/fullsim_network.json)
<!-- stress:end -->

* **Higher load (1.0 instead of 0.7).** In runs that do not lock up, the fleet still delivers 39–51
  pallets/h. That is its ceiling, and the gate backlog grows. But 3–4 of 8 runs lock up for most of
  the hour, so the mean drops to ~32/h and the dispatcher makes no measurable difference
  ([−20, +18] deliveries/h). More traffic on the same lanes gives the spur and line-side
  deadlocks described above more chances to happen.
* **Lossy network** (QoS 0, 5 % of VDA 5050 messages lost, 150–400 ms latency). Six of 8 runs
  delivered as many pallets as on an ideal network (40–46/h on the same seeds). The fleet manager
  re-sent 413 unacknowledged orders and order updates, and robots rejected updates that no longer
  continued their base, as VDA 5050 requires. Two runs locked up:
  * seed 2: the spur deadlock above;
  * seed 3: a chain of waits not yet traced.

  Before robots rejected updates that do not continue their base, all 8 runs over this network had
  a stall over 5 minutes, averaging 16.5 pallets/h ([decisions §16, §18](docs/decisions.md)).
* The one contact with a person over the lossy network was in the same bend, in the same way, as
  the two in the main table.

### Dispatch alone, in a fast plant model (not the full simulation)

> These results come from a plant model in which robots travel on the lane graph with a flat
> congestion penalty. There are no people, no physics and no traffic control. They say which
> assignment rule is better **when travel time is the only cost**. The full simulation above shows
> that this advantage does not survive on the floor, so read this table as a property of the
> policies, not as a fleet result.

8 scenarios (light → overload, 4–11 robots, low battery) × 30 held-out 8-hour shifts;
ratios relative to FIFO + nearest robot, lower is better.
[`scripts/bench_dispatch.py`](scripts/bench_dispatch.py) → [`results/dispatch_benchmark.json`](results/dispatch_benchmark.json)

| Dispatcher | Mean lead time | p95 lead time | SLA misses / shift | Orders / h | Stranded robots |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIFO + nearest robot (baseline) | 1.00 | 1.00 | 283 | 99.1 | 0 |
| Hungarian assignment | 0.74 | 0.67 | 242 | 104.7 | 0 |
| Hungarian + opportunity charging | 0.63 | 0.55 | 215 | 106.2 | 0 |
| Nearest task | 0.63 | 0.87 | **136** | 107.8 | 0 |
| Prior rule only (no learning) | 0.54 | 0.62 | 139 | 109.1 | 0 |
| **AI (prior + learned correction)** | **0.51** | **0.47** | 152 | **109.9** | 0 |

In this model, fleet sizing ([`scripts/fleet_sizing.py`](scripts/fleet_sizing.py)) keeps the p95 lead time under 10 min with
5 robots instead of 6 at 60 pallet moves/h, and 8 instead of 9 at 100 moves/h. Most of the mean-lead-time gain
comes from the hand-designed prior; learning mainly improves the tail (p95 ×0.47 vs ×0.62). Not best everywhere: the simple
nearest-task rule misses fewer due times — see [`src/openfleet/dispatch/README.md`](src/openfleet/dispatch/README.md).

The same policies on the plant's `floor` fidelity still put the AI at about half the baseline lead time
([`results/dispatch_floor.json`](results/dispatch_floor.json), 8 seeds). That fidelity adds junction waits, a queue
behind a long stall and docking retries, drawn as a schedule. A policy retrained on it did no better than the
shipped one
([`results/dispatch_floor_retrain_candidate.json`](results/dispatch_floor_retrain_candidate.json)). The gap to the
full simulation is the stalls themselves, which change the state the dispatcher sees, and a schedule does not
reproduce them.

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

### Localisation and perception (simulated sensors, ground-truth error)

| Capability | Metric | Result | Baseline | Source |
| --- | --- | ---: | ---: | --- |
| SLAM map quality | F1 of occupied cells vs ground truth | **0.976** | – | [`slam_eval.json`](results/slam_eval.json) |
| Localisation while driving (6 robots, people) | mean / p95 position error | **1.0 / 1.8 cm** | 17 / 50 cm (odometry only) | [`slam_eval.json`](results/slam_eval.json) |
| Global localisation / kidnapped robot | success, median time | **100 % / 2.8 s**, **100 % / 6.2 s** | – | [`slam_eval.json`](results/slam_eval.json) |
| Object detection (pallet, cart, person, forklift, robot) | mAP@0.5, held-out synthetic images | 0.77 | – | [`vision_eval.json`](results/vision_eval.json) |
| Pallet pose (1–2 m) | median error at the fork-entry face | 0.46 cm | 2.3 cm (bbox heuristic) | [`vision_eval.json`](results/vision_eval.json) |
| ROS 2 interface (experimental) | slam_toolbox map F1 through the bridge, one robot | 0.97 | – | [`ros2/results.json`](ros2/results.json) |

The detector is trained and tested on images from the simulator's own renderer: the numbers say the
pipeline works on those images, not how it would do on a real camera.

### Predictive maintenance — a pipeline, not a result

The battery and failure models are trained **and tested** on telemetry from the simulator's own
degradation model, with failure rates far above a real fleet's. They show that telemetry →
features → LightGBM → fleet decision is wired end to end (the dashboard's *Simulate fault* button
exercises it); they do not show predictive skill, which only real fleet data with failure labels
could. For the record, on that synthetic data: failure warning ROC-AUC 0.81 (threshold rules 0.73),
battery minutes-to-empty MAE 50 min (coulomb counting 133 min) —
[`predict_eval.json`](results/predict_eval.json), [limitations](docs/limitations.md).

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
uv run openfleet headless --load 1.0          # trucks arrive faster (default 0.7 = 21 inbound pallets / h)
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
