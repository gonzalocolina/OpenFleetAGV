# Design decisions

Each entry records what was chosen, what the current alternatives were (checked in
December 2026, not from memory) and why. Hardware constraint behind most of them:
the project must train and run on a laptop-class CPU (AMD Ryzen 5 6600H, 6 cores /
12 threads, 14 GB RAM, **no NVIDIA GPU**), and the demo must run without a GPU.

## 1. Simulator: own lightweight 2.5D simulator, with a ROS 2 bridge and an SDF export

* **Alternatives:** Gazebo (Jetty LTS, Harmonic), NVIDIA Isaac Sim, Webots, Nav2's loopback sim.
* **Choice:** a purpose-built simulator in Python/NumPy (`openfleet.sim`): rigid 2D physics for
  differential-drive robots, analytical lidar ray casting (~1 ms per 360-beam scan), wheel odometry
  with scale error and slip, people and manually driven forklifts with realistic (non-cooperative)
  behaviour, and a software renderer for the onboard RGB camera (`openfleet.vision.render`).
* **Why:** six robots with lidar + camera, plus training data generation, plus CI, must run on a
  CPU. Gazebo with six camera sensors needs a GPU for rendering at useful rates, and Isaac Sim
  requires an RTX GPU. A custom sim also gives exact ground truth for every metric (localisation
  error, docking alignment, human clearance), and makes runs deterministic and faster than real time.
* **Cost:** physics and rendering are simplified (no suspension, no 3D dynamics, flat-shaded
  images). This is mitigated by a ROS 2 bridge (so standard tools such as slam_toolbox run against
  the same world, see `docs/ros2.md`) and an exporter of the layout to a Gazebo SDF world for
  people with a GPU.

## 2. Robotics middleware: ROS 2 at the edges, not in the core

* **Status checked:** ROS 2 **Lyrical Luth** (May 2026) is the current LTS (supported to 2031,
  Tier 1 on Ubuntu 26.04); Jazzy (2024) is the previous LTS. Binary packages target Ubuntu; this
  development machine runs Debian 13 without Docker or root access.
* **Choice:** the core (simulation, robot software, fleet manager) is plain Python so that it runs
  anywhere with `uv` and in CI. ROS 2 is supported through `ros2/openfleet_ros` (bridge publishing
  `LaserScan`, `Odometry`, TF and `/clock`, consuming `cmd_vel`), installed with **RoboStack via
  pixi** (conda-forge builds of ROS 2, no root needed). Verified on this machine with **ROS 2
  Lyrical Luth** (slam_toolbox 2.10.0 builds the map through the bridge, Nav2 1.5.2 navigates on
  it); details and measured topic rates in `docs/ros2.md`.
* **Why:** an industrial fleet manager talks VDA 5050, not ROS; ROS 2 is what runs *inside* the
  robot. Keeping the core ROS-free removes a 2–3 GB, Ubuntu-only dependency from the one-command
  demo while still proving interoperability.

## 3. Fleet ⇄ robot protocol: VDA 5050 v3.0.0 over MQTT

* **Status checked:** VDA 5050 **3.0.0** was published in 2026 (focus on free-navigating robots;
  topics `uagv/v3/...`, `mobileRobotPosition`, `powerSupply`, `safetyState`, corridors, zones).
* **Choice:** v3.0.0, with the official JSON schemas vendored (MIT licence) and every message
  validated in the tests. Broker: **amqtt** (pure-Python MQTT 3.1.1 broker) so the demo needs no
  system service; any broker (mosquitto, EMQX, HiveMQ) works.
* **Traffic control** uses the protocol's own mechanism — *base* (released) vs *horizon* nodes,
  with exclusive node reservation in the fleet manager. This is how industrial fleet managers
  coordinate free-navigating robots on a lane graph; it is deterministic and deadlock handling is
  explicit (wait-for graph + re-routing).
* **Extensions** that VDA 5050 does not cover (telemetry for predictive maintenance, lidar points
  for the dashboard, camera JPEGs) live under a separate `openfleet/v1/...` namespace so the
  standard topics stay clean.

## 3b. Traffic design: one-way circulation, conflict zones, separated forklift zone

These came out of the full-system runs, not from the first design, and are documented because
they are the kind of decisions a commissioning engineer makes:

* **One-way circulation.** With two-way single lanes, two robots could enter the same lane from
  opposite ends and block each other forever; re-routing and "give way into a siding" heuristics
  were tried and made throughput *worse* (A/B over 3 seeds: 5 vs 18 deliveries per 40 min). The lane
  graph is now directed: an outer counter-clockwise loop, the cross aisle southbound, the east lane
  northbound and the rack aisles alternating; station spurs and one short dead end stay two-way.
  Head-on encounters on lanes are impossible by construction; every station stays reachable from
  every other (checked by a test).
* **Conflict zones.** Lane nodes closer than 2.6 m (a robot length plus margin) are reserved
  together, so a robot turning on one node never has another robot standing in its swept circle.
* **Station clearances.** Pre-dock nodes are 1.5 m off the lane so a robot standing there does not
  overlap passing traffic; chargers and parking spots are spaced so the turning circle of a loaded
  robot at a lane corner stays clear.
* **Separate forklift zone.** Manual forklifts sharing AMR lanes caused mutual waits (a robot waiting
  for a forklift that cannot swing round because of the robot). As in most plants that mix AGVs and
  forklifts, the forklifts now work as reach trucks in the west halves of the rack aisles, a zone
  without AMR lanes; people still walk everywhere and cross the robots' lanes.
* **Blocked path → re-plan.** A robot stopped by an obstacle for 20 s reports the VDA 5050 error
  `pathBlocked` with the next node as reference; the fleet manager cancels the order and sends a new
  one around that node.
* **Muting.** During docking the safety scanner ignores only the docking target (pallet outline or
  the four cart legs), never a box around it: a first, broader version let a person standing next to a
  cart be touched at 0.12 m/s in one benchmark run. Fields also grow with a carried pallet.
* **Side warning field for unmapped objects.** A live demo run (not covered by the benchmark seeds)
  showed a person stepping into a robot's path from the side about 1 m ahead; the robot braked but
  still touched them at 0.5 m/s. The warning field now extends 0.6 m beyond the robot's width, but
  only for lidar points that are *not* part of the commissioning map — so people beside the path slow
  the robot to 0.3 m/s early, while the racks lining an aisle do not. (The pedestrian model was also
  made to anticipate moving robots, as people do.)

## 4. Mapping and localisation: own graph SLAM + Monte-Carlo localisation

* **Alternatives:** slam_toolbox, Cartographer (unmaintained since 2023), Nav2 AMCL.
* **Choice:** a pure NumPy/SciPy/OpenCV implementation (`robot/slam`): correlative scan matching
  with Gauss–Newton refinement, keyframe pose graph with loop closures and robust kernels, and
  MCL with a likelihood field for operation. Maps are saved in ROS `map_server` format.
* **Why:** no compiled ROS dependency in the core, runs in CI, and is fast enough for six robots
  in one process. slam_toolbox is run through the ROS 2 bridge on the same world for comparison.
* **Operational choice:** like real deployments, the map is built once during commissioning and
  robots then localise on it; during docking the filter is frozen and the manoeuvre runs on
  odometry plus the camera measurement.

## 5. Vision: permissively licensed CenterNet-style detector, not YOLO

* **Status checked:** Ultralytics YOLO26 (2025/26) is the de-facto standard, but Ultralytics is
  **AGPL-3.0**, incompatible with an MIT project that others may embed.
* **Choice:** an anchor-free CenterNet-style detector with keypoint heads on a torchvision
  backbone (BSD), trained on CPU on synthetic images from the simulator's renderer with domain
  randomisation, exported to ONNX and run with ONNX Runtime. Pallet/cart pose comes from
  keypoints + `solvePnP` (OpenCV, Apache-2.0) constrained to the floor plane.
* **Why:** licence-clean, trainable on this CPU, and keypoints give the *pose* (not only a box),
  which is what docking needs. Details and numbers in `src/openfleet/vision/README.md`.
* **GPU, where it pays off:** the first 4.6 epochs were trained on the CPU (60 min); training was then
  continued on the integrated AMD Radeon 680M through ROCm (≈3× faster, see `docs/benchmarks.md`).
  Inference stays on CPU/ONNX Runtime, so nothing at runtime needs a GPU.

## 6. Fleet orchestration: a learned dispatcher against an industry-standard heuristic

* **Baseline:** FIFO + nearest idle robot + charge below a SOC threshold — the default dispatching
  rule of many fleet managers. Hungarian assignment and nearest-task rules are also benchmarked.
* **AI dispatcher:** a scoring policy = hand-designed prior (pickup distance, waiting time,
  priority/due slack, battery margin) **plus a small learned correction network (≈1.2 k
  parameters)**, trained with an **evolution strategy** directly on whole-shift KPIs (mean and p95
  lead time, SLA misses, stranded robots) in a fast event-driven abstraction of the plant
  (`dispatch/fastsim.py`, an 8-hour shift in well under a second). Exported to ONNX; no PyTorch at
  runtime. The same `Dispatcher` object runs in the abstract simulator and in the fleet manager.
* **Why not PPO:** a MaskablePPO formulation (one decision per idle robot, top-K candidates with
  action masking) was tried first; within the CPU budget it made the warm-start policy worse.
  Black-box optimisation of the shift KPIs was more sample-efficient here because the reward is
  sparse and only meaningful over a whole shift, and it parallelises trivially on 6 cores. This
  does not prove PPO cannot work with more tuning.
* **Honest attribution:** most of the gain over FIFO comes from the prior rule and its safety
  mask; learning adds the rest (notably p95 lead time and SLA misses). Both are reported
  separately in `src/openfleet/dispatch/README.md`. The gap between the abstract and the full
  simulation is measured, not assumed (`results/fullsim_benchmark.json`).

## 7. Predictive maintenance and battery: gradient boosting on physics-based telemetry

* **Choice:** LightGBM models (battery minutes-to-empty, failure-within-horizon classifier with
  component attribution) trained on telemetry from a physically motivated degradation simulator,
  compared against coulomb counting and threshold rules.
* **Why:** tabular, small, fast on CPU, and robust; deep sequence models would not be justified by
  the data. Limitation stated plainly: the data are synthetic.

## 8. No natural-language assistant

An LLM assistant with tool calling over the fleet API (small local model on CPU via llama.cpp,
with a rule-based fallback) was prototyped and then **removed on purpose**: a 2–4B model on this
CPU added latency and fragility to the demo, and the deterministic dashboard controls and REST API
cover the same operations reliably. The fleet API (`fleet/service.py`) is tool-shaped, so an
assistant could be added on top later without touching the core.

## 9. Dashboard: React + Vite + TypeScript + Tailwind, canvas map

* Current versions at the time of writing: React 19.3, Vite 8.4, TypeScript 7.0, Tailwind CSS 4.3.
* The map is drawn on a `<canvas>` (pan/zoom, ~20 layers) rather than SVG/WebGL libraries: a few
  hundred primitives per frame at 5 Hz do not need more, and it keeps the bundle small.
* One WebSocket snapshot per 200 ms; REST for actions. A mock server (`web/mock`) lets the
  frontend be developed without the backend.

## 10. Tooling

* **Python 3.12** (best wheel coverage for PyTorch CPU, ONNX Runtime, LightGBM; RoboStack
  builds also use 3.12), **uv** for environments and the lockfile, **ruff** for lint/format,
  **pytest**. PyTorch is only in the optional `train` group (CPU wheels index), so the demo
  installs without it.
* **One command:** `make demo` (installs uv if needed, syncs, builds the dashboard, starts
  broker + simulator + onboard process + fleet manager). `docker compose up` for a container. CI builds the image
  and runs an end-to-end smoke test against it.

## 11. One dispatch plant, two fidelities

* **Problem:** the learned dispatcher was trained in an abstract plant that cannot stall, while the
  full simulation's throughput is dominated by people, a robot that cannot turn, and the queue
  behind it. Comparing policies in the cheap plant was measuring a different warehouse.
* **Choice:** `FastSim(..., fidelity="abstract"|"floor")`. `floor` draws, from the seed and before
  any decision, occupations of the hall's junction nodes, a queue behind a stall long enough to
  trigger the fleet manager's `pathBlocked` replan, and geometric docking retries near the
  full-simulation failure rate. Both dispatchers on a seed share that schedule. `abstract` is
  unchanged, and it is what the checked-in policy was trained on. `scripts/train_dispatch.py`
  defaults to `floor` so the next training run optimises the plant that can get stuck.
* **Why not run the evolution strategy inside the full simulation:** an 8-hour shift there is
  minutes of CPU, and the training loop needs thousands of shifts. The floor schedule is the part
  of that phenomenon that fits in the event-driven plant. It is not a claim that the pedestrians
  have been ported.

## 12. The layout file is what runs; the robot process is not the simulator

* **Layout.** `maps/hall_1.layout.json` is the hall the processes load, including the demand flows
  and the conflict-zone radius that used to be constants beside the code that consumed them.
  `build_hall_1()` remains the way to edit the geometry; `export_default_layout()` rewrites the
  file, and a test fails if the two diverge.
* **Process boundary.** The demo's onboard software runs in `openfleet robots`. Actuators and
  sensors cross `openfleet/hw/v1/...`. `SimHardware` no longer reads simulation fields; it calls
  methods on the world, and the hardware service is a thin wrapper over those methods. Headless
  mode stays in-process on purpose: the benchmark has to be deterministic and faster than real time,
  and it exercises the same port.
