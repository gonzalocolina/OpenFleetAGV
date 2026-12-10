# OpenFleetAGV

> **In short**
> - A simulated AGV/AMR warehouse with its own simulator, onboard robot software, VDA 5050 v3.0.0 fleet manager and dashboard, run as separate processes over MQTT on a laptop CPU with `make demo`.
> - **47 deliveries/h** with 6 robots sharing the floor with 8 people and 2 forklifts, and **0 collisions** in 32 simulated hours (16 paired seeds × 2 dispatchers).
> - **1.7 cm** mean localisation error (lidar SLAM + MCL), and **99 %** of 1,538 pallet and cart pick-ups succeeded with camera + lidar docking.
> - The learned dispatcher halves lead time in a busy abstract plant but **does not beat** "nearest free robot" on the full floor, not even with a fleet short of robots ([why](#why-the-learned-dispatcher-ties-and-where-it-wins)).
> - ROS 2 (slam_toolbox, Nav2) and Gazebo are an interoperability layer on top, not the core ([why](#ros-2-and-gazebo)).

**OpenFleetAGV** is a simulated automated warehouse and **VDA 5050 v3.0.0** fleet-management stack: six autonomous mobile robots (four pallet-forklift AMRs and two under-ride cart robots) moving loads across a 50 × 30 m floor shared with eight people on foot and two manual forklifts.

The warehouse is simulated, but the software is split the way a real industrial installation is: the simulator, the robots' onboard software, the fleet manager, and the plant order stream run as separate processes that talk over MQTT using official VDA 5050 v3.0.0 schemas. Everything runs locally on a regular laptop CPU, with no GPU and no cloud accounts, and all pre-trained models are already bundled in the repository.

<p align="center">
  <a href="https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12+-blue.svg"></a>
  <a href="web/package.json"><img alt="Node 22.12+" src="https://img.shields.io/badge/node-22.12+-blue.svg"></a>
  <a href="src/openfleet/vda5050/messages.py"><img alt="VDA 5050 v3.0.0" src="https://img.shields.io/badge/VDA_5050-v3.0.0-blue.svg"></a>
</p>

<p align="center">
  <img src="docs/img/demo.gif" alt="The OpenFleetAGV dashboard showing the warehouse map, fleet KPIs, and live onboard camera detections" width="100%">
</p>

> A higher-quality clip is in [docs/img/demo.mp4](docs/img/demo.mp4). It shows the live web dashboard at 3× simulation speed: the 50 × 30 m hall with speed zones, pedestrians, and forklifts; live fleet KPIs; `AMR-02` crossing the hall to storage `A1` for a high-priority order while its onboard camera picks out people, carts, pallets, and other robots; and the live fleet table.

---

## What problem does it solve and what is it for?

If you want to learn, prototype, or evaluate an industrial AGV/AMR fleet stack, you usually hit one of three walls: real fleet managers are locked to proprietary hardware, 3D simulators like Gazebo or Isaac Sim demand a dedicated GPU and heavy ROS stacks just to move a handful of robots, and simplified gridworld sims strip out localisation, camera docking, safety fields, traffic deadlocks, and imperfect MQTT networks.

OpenFleetAGV bridges that gap and is built for three main things:

- **Explore a realistic VDA 5050 fleet architecture end-to-end:** Run a multi-process warehouse installation locally with one command (separate simulator, onboard robot stack, fleet manager, MQTT broker, and React dashboard), with every VDA 5050 message checked against the official v3.0.0 JSON schemas.
- **Serve as a reproducible, CPU-only testbed for robotics and fleet algorithms:** Benchmark dispatching policies, one-way traffic reservation, deadlock recovery, lidar MCL localisation, vision-guided docking, and predictive maintenance across paired random seeds, higher plant loads, and emulated packet loss without needing a GPU.
- **Inspect sensors, inject faults, and test ROS 2 interoperability:** Watch live onboard camera detections and lidar scans in the browser, inject gradual faults to see predictive maintenance pull a robot out of service before breakdown, or plug standard ROS 2 tools (`slam_toolbox`, Nav2) into the simulator via the experimental ROS 2 bridge.

> **Important:** OpenFleetAGV is a **simulation, experimentation, and benchmarking testbed**. Its safety laser scanner is an emulation of protective/warning-field logic (not a certified PL d safety function), and its ML models are trained on synthetic data from this simulator rather than real factory footage or real failure logs.

---

## How it works under the hood

An industrial robot fleet separates the physical world, the onboard robot controller, and the central fleet manager. OpenFleetAGV keeps those boundaries intact (see [docs/architecture.md](docs/architecture.md) for the full diagram and [docs/decisions.md](docs/decisions.md) for the engineering trade-offs):

1. **Four separate processes over MQTT (`openfleet demo`):** Launches the **MQTT broker** (`openfleet broker`, pure-Python `amqtt`), the **warehouse simulator** (`openfleet sim --remote-robots`), the **onboard software** for all six robots (`openfleet robots`), and the **fleet manager + web server** (`openfleet fleet`). In live mode, the onboard stack never reads simulator ground truth; it only receives wheel odometry, 2D lidar scans, and camera pixels over the hardware bus (`openfleet/hw/v1`).
2. **50 × 30 m warehouse floor & mixed traffic:** Models storage racks, loading docks, production lines, kitting stations, and chargers (`maps/hall_1.layout.json`), shared with eight pedestrians walking along marked walkways and crossings, plus two manual reach forklifts working the rack aisles. A second hall laid out differently (`maps/hall_2.layout.json`: docks on another wall, no robot lanes through the racks, T-junctions) runs with the same code and its own SLAM map ([decisions §23](docs/decisions.md#23-a-second-hall-to-check-that-nothing-is-tuned-to-the-first)).
3. **Onboard robot stack (SLAM, vision docking, emulated safety):** Each robot localises via Monte-Carlo localisation (MCL) on a lidar map built with graph SLAM during commissioning, follows paths with regulated pure pursuit, slows or stops for unmapped obstacles using speed-dependent emulated safety fields, and locates pallets and carts with its forward camera before docking.
4. **Fleet manager & VDA 5050 v3.0.0 traffic control:** Turns incoming plant (WMS) or dashboard requests into VDA 5050 orders, reserving nodes on a one-way lane graph via VDA 5050 *base* vs. *horizon* releases, atomic critical sections at corners and junctions, time-aware routing, wait-for-graph deadlock detection, and automatic order re-sending when MQTT messages drop.
5. **Pre-trained CPU models included (and what they actually show):**
   - **Vision detector ([`models/vision/detector.onnx`](models/vision/detector.onnx)):** A permissive, anchor-free CenterNet-style detector on a MobileNetV3-Small backbone (chosen instead of AGPL YOLO) plus `solvePnP` keypoint pose estimation for pallets and carts.
   - **Learned dispatcher ([`models/dispatch/dispatch_policy.onnx`](models/dispatch/dispatch_policy.onnx)):** Trained with an evolution strategy on an abstract plant simulator. It cuts lead time sharply in that plant, and **on the full simulated floor** it performs on par with the simple *"FIFO + nearest free robot"* rule. The next section explains why.
   - **Predictive maintenance ([`models/predict/`](models/predict)):** LightGBM models trained on synthetic degradation telemetry to demonstrate the end-to-end wiring from robot sensor telemetry to pulling a degrading robot into maintenance.

---

## Why the learned dispatcher ties, and where it wins

A dispatcher only matters when it has a choice: several orders waiting and several robots that could take them. With one order and one free robot, every sensible rule picks the same robot.

- **Full simulation, where it ties.** At the nominal load the six robots are busy about 45 % of the time and there is almost never more than one order waiting. Lead time is mostly travel, waiting for people at crossings and junctions, and docking, and the dispatcher controls none of those. The paired difference is −1 s in mean lead time (95 % interval −5 to +3 s) and −1.0 deliveries/h (−2.6 to +0.6). At load 1.0 both deliver about 48/h. Throughput is capped by floor traffic, not by assignment. The AI leaves fewer pallets waiting at the gate (4.6 vs 7.1), but with 8 seeds the intervals overlap.
- **Full simulation with a fleet short of robots, where it still does not win.** With 2 pallet robots and 1 cart robot at load 1.0 the robots are busy 85–89 % of the time, pallets queue at the gate and the lines stand empty for long stretches, so there is a choice to make. The AI delivers 2.5/h fewer (95 % interval −4.4 to −0.8) and mean lead time does not change measurably (+7 s, −8 to +21), over 8 paired seeds ([decisions §24](docs/decisions.md#24-the-learned-dispatcher-with-a-fleet-that-is-short-of-robots)).
- **Abstract plant, where it wins.** In [`dispatch/fastsim.py`](src/openfleet/dispatch/fastsim.py) the fleet is 83–93 % busy and orders queue up, so the choice of order matters. Over 8 scenarios × 30 held-out 8-hour shifts, mean lead time is 49 % lower than FIFO + nearest and 22 % lower than Hungarian assignment. In a normal shift with 4 + 2 robots, mean lead time goes from 1114 to 452 s, p95 from 3308 to 1090 s, and SLA misses from 149 to 16 per shift. The gain grows with load: under overload, throughput rises from 99 to 118 orders/h, and with low batteries at the start of the shift mean lead time goes from 2871 to 1135 s. With junction waits, stalls and docking retries added (`floor` fidelity) the advantage is still 45 %.
- **Where the gain comes from.** Most of it comes from the hand-designed prior (pickup distance, waiting time, due-date slack and battery margin), not from the learned correction: the prior alone reaches 465 s in that normal shift against 452 s for the full policy. Learning mostly improves p95 lead time and SLA misses.

So the learned dispatcher pays off in the plant it was trained on, and nowhere in the full simulation tried so far, with or without enough robots. Numbers are in [docs/benchmarks.md](docs/benchmarks.md) and the reasoning in [docs/decisions.md §6 and §11](docs/decisions.md#6-fleet-orchestration-a-learned-dispatcher-against-an-industry-standard-heuristic).

---

## ROS 2 and Gazebo

The core is the project's own simulator, not Gazebo. It has to run six robots with lidar and cameras faster than real time on a laptop CPU, give the same numbers on any machine, and expose ground truth for every metric (localisation error, docking alignment, clearance to people). Gazebo with six camera sensors needs a GPU to render at useful rates ([docs/decisions.md §1–2](docs/decisions.md)).

ROS 2 is an interoperability layer on top. The [`ros2/`](ros2) bridge publishes `/clock`, `scan`, `odom` and TF and accepts `cmd_vel`, so that slam_toolbox mapped the hall and Nav2 reached its goals unchanged, with one robot. The hall also exports to a Gazebo world with the same meshes and floor markings the onboard cameras see, and it loads and renders in Gazebo Sim 10 (Jetty). It is static: in the picture below the robots, people and loads are props, and there is no `ros_gz` bridge. Details are in [docs/ros2.md](docs/ros2.md).

<p align="center">
  <img src="docs/img/gazebo_hall_1.png" alt="The warehouse hall rendered by Gazebo Sim 10: racks with stored goods, painted lanes and walkways, docks, production lines and kitting, with robots, people and loads placed as static props" width="70%">
</p>

---

## Try it on your machine

You need Linux or macOS, `git`, `make`, `curl`, and **Node.js 22.12 or newer**. [uv](https://docs.astral.sh/uv/) installs Python (3.12+) and all dependencies automatically.

### 1. Start the live demo

```bash
git clone https://github.com/gonzalocolina/OpenFleetAGV.git
cd OpenFleetAGV
make demo
```

Then open **http://localhost:8000** in your browser.

You can also run the full demo in Docker with `docker compose up --build` (or `make docker`). Either way, the demo binds to `127.0.0.1` and has **no authentication**; read [SECURITY.md](SECURITY.md) before exposing it beyond your own machine.

### 2. Things to try in the dashboard

Once the warehouse is running, you can:

- Click any robot on the map to watch its **onboard camera** (with live bounding-box and keypoint detections), lidar scan, battery, and current mission.
- Create a **transport order** to send a pallet or cart from one station to another.
- Switch between the **Classic** (`baseline`) and **AI** dispatchers, or speed up the simulation clock (`0.5×` to `10×`).
- Inspect the live **VDA 5050 message log**, fleet events, and KPI sparklines.
- Press **"Fault (demo)"** (`Avería (demo)`) on a robot to inject a gradual fault and watch the fleet manager pull it into maintenance before it breaks down.

The dashboard supports **English and Spanish**, as well as **dark and light** themes.

### 3. Headless runs, tests, and benchmarks

```bash
uv run openfleet headless --duration 600   # run the full system faster than real time, no UI, prints KPIs
uv run openfleet --layout maps/hall_2.layout.json demo   # a second, differently laid out hall
make test                                  # run Python (pytest) and dashboard (vitest) tests
make lint                                  # run ruff lint and format checks
make bench                                 # re-run all benchmarks and regenerate docs/benchmarks.md (slow)
```

There is also an optional, experimental **ROS 2** bridge (`ros2/`, verified with `slam_toolbox` and Nav2 on a single robot); see [ROS 2 and Gazebo](#ros-2-and-gazebo) above and [docs/ros2.md](docs/ros2.md) for setup and measured results.

---

## Known limitations

Better to be upfront about where the system falls short than to overstate benchmark numbers (full details are in [docs/limitations.md](docs/limitations.md) and [docs/benchmarks.md](docs/benchmarks.md)):

- **Synthetic data and a rasterised camera:** All vision and predictive-maintenance models are trained on synthetic data from this simulator. Closing the sim-to-real gap would require real labelled images, real battery/fault telemetry, and real order logs.
- **Emulated safety scanner:** Safety fields emulate the concept of speed-dependent protective/warning zones, not certified safety hardware. Anything unmapped within 0.5 m beside a robot caps its speed at 0.3 m/s, which cut the time robots spend passing people fast and close from 16.8 to 2.8 s/h, 83 % ([decisions §22](docs/decisions.md#22-clearance-beside-the-body-and-a-kpi-for-it)); slow passes during docking, down to 12 cm, still happen.
- **Learned dispatcher vs. floor congestion:** On the full floor the fleet rarely has a choice to make, and waiting for people and junctions dominates lead time, so the learned dispatcher ties with the *"nearest free robot"* heuristic in full-system runs, and with a fleet short of robots it does slightly worse (see [above](#why-the-learned-dispatcher-ties-and-where-it-wins)).
- **VDA 5050 subset and rare stalls:** Implements the core free-navigation subset (orders with base/horizon and updates, node actions `pick`/`drop`/`startCharging`, instant actions, state, visualization, connection, factsheet), rather than zones, corridors (`edgeRequests`), `responses`, or NURBS trajectories. Rare stalls can still occur around station spurs.
- **Experimental ROS 2 and Gazebo export:** The ROS 2 bridge exposes lidar, odometry, TF, and `cmd_vel` only (no camera, loads, or docking) and was tested with one robot; the exported Gazebo world loads in Gazebo Sim 10 but contains static geometry only, with no robot models or `ros_gz` bridge.

---

## Project documentation and where to look

### Documentation

| Document | What you will find |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | Process split, MQTT/VDA 5050 topics, hardware bus, and fleet/onboard internals |
| [docs/decisions.md](docs/decisions.md) | Engineering trade-offs, alternatives evaluated, and failure modes traced in benchmarks |
| [docs/benchmarks.md](docs/benchmarks.md) | Reproducible full-system, traffic A/B, lossy-network, vision, SLAM, and maintenance tables |
| [docs/limitations.md](docs/limitations.md) | Candid list of gaps across sim-to-real, physics, safety, fleet control, and interfaces |
| [docs/api.md](docs/api.md) | Fleet manager REST endpoints and `/ws` snapshot contract |
| [docs/ros2.md](docs/ros2.md) | Experimental ROS 2 Lyrical bridge (`slam_toolbox`, Nav2) and the Gazebo world export |

### Repository layout

| Path | What lives there |
| --- | --- |
| [`src/openfleet/sim`](src/openfleet/sim) | Warehouse physics, lidar, pedestrians, forklifts, and plant order emulation |
| [`src/openfleet/robot`](src/openfleet/robot) | Onboard robot stack: navigation, safety fields, docking, and [SLAM / localisation](src/openfleet/robot/slam) |
| [`src/openfleet/vision`](src/openfleet/vision) | Synthetic camera renderer (GPU via OpenGL, CPU fallback), ONNX detector, and pallet/cart pose estimation |
| [`src/openfleet/fleet`](src/openfleet/fleet) | Fleet manager, traffic control, maintenance policy, and REST/WebSocket API |
| [`src/openfleet/dispatch`](src/openfleet/dispatch) | Baseline and learned dispatchers, plus the fast plant simulator used for training |
| [`src/openfleet/predict`](src/openfleet/predict) | Synthetic telemetry/degradation simulator and LightGBM maintenance models |
| [`src/openfleet/vda5050`](src/openfleet/vda5050) | VDA 5050 v3.0.0 message types, official JSON schemas, and MQTT bus |
| [`models/`](models) | Bundled CPU models for vision (`detector.onnx`), dispatching, and predictive maintenance |
| [`web/`](web) | React + TypeScript + canvas web dashboard |
| [`ros2/`](ros2) | Experimental ROS 2 bridge and Gazebo SDF exporter |

---

## License and credits

- **Source code:** Released under the [MIT license](LICENSE).
- **Bundled third-party material:** Official VDA 5050 v3.0.0 JSON schemas (MIT), dashboard fonts, and MobileNetV3-Small ImageNet initialisation weights (BSD 3-Clause) are documented in [NOTICE](NOTICE).
- **Contributing and security:** See [CONTRIBUTING.md](CONTRIBUTING.md) to contribute, and [SECURITY.md](SECURITY.md) to report a security issue.
