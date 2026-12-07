# OpenFleetAGV

A warehouse, simulated, with six robots moving pallets and carts. People walk the floor and two forklifts work the aisles. The fleet manager and the robots talk with VDA 5050, which is what a real installation would use. The building is made up. The way the programs are split is not.

<p align="center">
  <a href="https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/gonzalocolina/OpenFleetAGV/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12+-blue.svg"></a>
  <a href="web/package.json"><img alt="Node 22.12+" src="https://img.shields.io/badge/node-22.12+-blue.svg"></a>
  <a href="src/openfleet/vda5050/messages.py"><img alt="VDA 5050 v3.0.0" src="https://img.shields.io/badge/VDA_5050-v3.0.0-blue.svg"></a>
</p>

![The dashboard, with the hall and the robots](docs/img/demo.gif)

## Run it

Linux or macOS, plus git, make, curl, and Node 22 or newer. [uv](https://docs.astral.sh/uv/) installs Python for you.

```bash
git clone https://github.com/gonzalocolina/OpenFleetAGV.git
cd OpenFleetAGV
make demo
```

Open http://localhost:8000. No GPU, no account, nothing to download. The models are already in the repository.

`docker compose up --build` is the other way in. The page stays on your own machine. There is no login. If you want someone else to reach it, read [SECURITY.md](SECURITY.md) first.

On the page you can follow a robot's camera, send a pallet from one place to another, switch the dispatcher, and speed the clock up. "Fault (demo)" breaks a robot on purpose so you can watch it get sent to maintenance.

```bash
uv run openfleet headless --duration 600   # the whole system, no window, prints the numbers
make test
make bench                                 # slow: regenerates docs/benchmarks.md
```

ROS 2 is optional and still experimental. See [docs/ros2.md](docs/ros2.md).

## What is going on

The hall is 50 by 30 metres. Two robots pick pallets up with forks. Four drive under carts. There are racks, docks and a couple of production lines.

Each robot builds a map from its lidar, finds the load with a camera, and slows down or stops when something is close. That last part copies the idea of a safety scanner. It is not a certified safety function, and it should not be treated as one.

The fleet manager gives out the jobs and keeps two robots from taking the same corner. One of the dispatchers is learned. In a simplified model where the only cost is travel time, it looks useful. On the full floor, with people and other robots in the way, it does not beat "give the job to the nearest free robot" by a margin worth claiming. The tables are in [docs/benchmarks.md](docs/benchmarks.md). A plain list of what this project is not is in [docs/limitations.md](docs/limitations.md).

The simulator only stands in for the building. Robots, the fleet manager and the pretend warehouse system talk by messages. In the demo the software on the robot is its own process, and it never sees the simulator's ground truth. More of that picture is in [docs/architecture.md](docs/architecture.md). Why each piece was chosen is in [docs/decisions.md](docs/decisions.md).

## Where to look

| Path | What it is |
| --- | --- |
| [`src/openfleet/sim`](src/openfleet/sim) | The hall: physics, lidar, people, forklifts |
| [`src/openfleet/robot`](src/openfleet/robot) | What runs on a robot: navigation, safety, docking, [localisation](src/openfleet/robot/slam) |
| [`src/openfleet/vision`](src/openfleet/vision) | The camera, and finding a pallet in it |
| [`src/openfleet/fleet`](src/openfleet/fleet) | The fleet manager and its API |
| [`src/openfleet/dispatch`](src/openfleet/dispatch) | Who gets which job |
| [`src/openfleet/predict`](src/openfleet/predict) | The maintenance demo, trained on fake telemetry |
| [`src/openfleet/vda5050`](src/openfleet/vda5050) | The VDA 5050 messages |
| [`web/`](web) | The dashboard |
| [`ros2/`](ros2) | The experimental ROS 2 bridge |
| [`docs/`](docs) | [Architecture](docs/architecture.md), [decisions](docs/decisions.md), [limitations](docs/limitations.md), [benchmarks](docs/benchmarks.md), [ROS 2](docs/ros2.md), [API](docs/api.md) |

## Licence

[MIT](LICENSE). Other people's work that ships in this repository is listed in [NOTICE](NOTICE).

To change something, see [CONTRIBUTING.md](CONTRIBUTING.md). To report a security problem, see [SECURITY.md](SECURITY.md).
