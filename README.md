# OpenFleetAGV

OpenFleetAGV is a simulation of an automated warehouse: six autonomous mobile robots moving pallets and carts across a 50 × 30 m floor shared with people on foot and two manual forklifts.

The building is made up, but the software is split the way a real installation is. The robots' onboard software, the fleet manager, and the warehouse order system run as separate processes and only talk over MQTT using **VDA 5050**, the open standard real warehouse fleets use. Everything runs locally on a regular laptop CPU, with no GPU and no accounts. The small models it uses are already in the repository, so there is nothing extra to download.

<p align="center">
  <a href="https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12+-blue.svg"></a>
  <a href="web/package.json"><img alt="Node 22.12+" src="https://img.shields.io/badge/node-22.12+-blue.svg"></a>
  <a href="src/openfleet/vda5050/messages.py"><img alt="VDA 5050 v3.0.0" src="https://img.shields.io/badge/VDA_5050-v3.0.0-blue.svg"></a>
</p>

![The OpenFleetAGV dashboard showing the warehouse map and live robot fleet](docs/img/demo.gif)

## How it works

An industrial robot fleet has three main pieces, and OpenFleetAGV keeps them separate (see [docs/architecture.md](docs/architecture.md) for the full diagram and [docs/decisions.md](docs/decisions.md) for why each piece was built this way):

- **The warehouse (simulator):** Models the 50 × 30 m hall, including storage racks, loading docks, production lines, kitting stations, eight people walking between areas, and two manual forklifts working the rack aisles. It handles physics, lidar scans, camera frames, and incoming plant orders, and nothing else.
- **The robots (onboard software):** Four robots carry pallets on forks and two drive underneath rolling carts. In the live demo, their software runs in its own process and never sees the simulator's ground truth; it only gets wheel odometry, 2D lidar, and camera pixels. Each robot locates itself on a lidar map built with SLAM, follows routes, finds pallets and carts with its camera to dock with them, and runs an emulated safety laser scanner that slows down or stops when something gets close. *(That scanner copies the idea of a real safety field, but it is an emulation, not a certified safety function.)*
- **The fleet manager:** Receives transport requests, decides which robot takes each job, and coordinates traffic over a one-way lane graph using VDA 5050 node reservation so robots do not lock each other up in corners or junctions. It also monitors robot telemetry for signs of degradation and serves the web dashboard.

### A note on the ML models

Three small CPU models ship inside the repository: a vision detector for locating loads, a learned job dispatcher, and a predictive-maintenance pipeline. It is worth being upfront about what they actually show:

- In a simplified model where travel time is the only cost, the learned dispatcher looks clearly better. On the full simulated floor, where waiting for people and other robots dominates, it does not beat the simple "give the job to the nearest free robot" rule by a margin worth claiming.
- The predictive-maintenance models are trained on synthetic degradation telemetry from the simulator. They show the end-to-end wiring from telemetry to fleet decision, not real-world failure prediction.

Full benchmark tables with confidence intervals are in [docs/benchmarks.md](docs/benchmarks.md), and a plain list of what this project is *not* is in [docs/limitations.md](docs/limitations.md).

## Quick start

You need Linux or macOS, `git`, `make`, `curl`, and Node.js 22.12 or newer. [uv](https://docs.astral.sh/uv/) installs Python and the dependencies for you.

```bash
git clone https://github.com/gonzalocolina/OpenFleetAGV.git
cd OpenFleetAGV
make demo
```

Then open **http://localhost:8000** in your browser.

You can also run it with Docker via `docker compose up --build`. Either way, the demo binds to `localhost` and has no login. If you want to expose it beyond your own machine, read [SECURITY.md](SECURITY.md) first.

### Things to try in the dashboard

Once the warehouse is running, you can:

- Click any robot on the map to watch its **onboard camera** (with live detections), lidar points, and current mission.
- Create a **transport order** to send a pallet or cart from one station to another.
- Switch between the **baseline** and **AI** dispatchers, or speed up the simulation clock.
- Inspect the live **VDA 5050 message log** and fleet KPIs.
- Press **"Fault (demo)"** on a robot to inject a gradual fault and watch the fleet manager send it to maintenance before it breaks down.

The dashboard supports English and Spanish, as well as dark and light themes.

## Other commands

```bash
uv run openfleet headless --duration 600   # run the full system faster than real time, no UI, prints KPIs
make test                                  # run Python and dashboard tests
make bench                                 # re-run all benchmarks and regenerate docs/benchmarks.md (slow)
```

There is also an optional, experimental **ROS 2** bridge (tested with `slam_toolbox` and Nav2 on a single robot). See [docs/ros2.md](docs/ros2.md) for setup and results.

## Where to look

| Path | What lives there |
| --- | --- |
| [`src/openfleet/sim`](src/openfleet/sim) | Warehouse physics, lidar, pedestrians, forklifts, and plant order emulation |
| [`src/openfleet/robot`](src/openfleet/robot) | Onboard robot stack: navigation, safety fields, docking, and [SLAM / localisation](src/openfleet/robot/slam) |
| [`src/openfleet/vision`](src/openfleet/vision) | Synthetic camera renderer, ONNX detector, and pallet/cart pose estimation |
| [`src/openfleet/fleet`](src/openfleet/fleet) | Fleet manager, traffic control, maintenance policy, and REST/WebSocket API |
| [`src/openfleet/dispatch`](src/openfleet/dispatch) | Baseline and learned dispatchers, plus the fast plant simulator used for training |
| [`src/openfleet/predict`](src/openfleet/predict) | Synthetic telemetry/degradation simulator and LightGBM maintenance models |
| [`src/openfleet/vda5050`](src/openfleet/vda5050) | VDA 5050 v3.0.0 message types, official JSON schemas, and MQTT bus |
| [`web/`](web) | React + canvas web dashboard |
| [`ros2/`](ros2) | Experimental ROS 2 bridge and Gazebo SDF exporter |
| [`docs/`](docs) | [Architecture](docs/architecture.md), [decisions](docs/decisions.md), [limitations](docs/limitations.md), [benchmarks](docs/benchmarks.md), [ROS 2](docs/ros2.md), [API](docs/api.md) |

## Contributing and licence

OpenFleetAGV is released under the [MIT licence](LICENSE). Third-party work bundled in this repository is listed in [NOTICE](NOTICE).

If you would like to contribute, see [CONTRIBUTING.md](CONTRIBUTING.md). To report a security problem, see [SECURITY.md](SECURITY.md).
