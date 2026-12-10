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
  behaviour, and a renderer for the onboard RGB camera (`openfleet.vision.render`). The renderer draws
  on the GPU through headless OpenGL (EGL) when one is available, and falls back to a NumPy/Numba
  software rasteriser with the same lighting model otherwise (the GPU adds anti-aliasing and
  screen-space ambient occlusion, and is about 3x faster); `OPENFLEET_RENDER=auto|gpu|cpu`
  picks the backend. Labels always come from the CPU rasteriser, so they do not depend on it.
* **Why:** six robots with lidar + camera, plus training data generation, plus CI, must run on a
  CPU. Gazebo with six camera sensors needs a GPU for rendering at useful rates, and Isaac Sim
  requires an RTX GPU. A custom sim also gives exact ground truth for every metric (localisation
  error, docking alignment, human clearance), and makes runs deterministic and faster than real time.
* **Cost:** physics and rendering are simplified (no suspension, no 3D dynamics, a
  rasterised rather than path-traced camera). This is mitigated by a ROS 2 bridge (so standard tools such as slam_toolbox run against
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
  without AMR lanes. People walk on walkways beside the AMR lanes, never along one, and cross a lane
  only at right angles at two marked crossings (south lane, north lane by the kitting spurs); they
  also cross the docking runs at the docks and the production lines.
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
* **Outcome:** a 35-minute retrain at `floor` was evaluated on held-out seeds and was not better than
  the shipped `abstract` model, even at `floor` (mean lead ×0.57 vs ×0.55, p95 ×0.57 vs ×0.55), so the
  shipped model was kept. `floor` remains the default for the next training run, and the real test of
  any dispatcher is the full simulation.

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

## 13. Measuring the fleet the way it fails

* **Problem:** the earlier full-system benchmark ran 3 seeds with a plant that only asked for the
  next transport once the previous one was done. When the fleet stalled, demand stopped too, the
  stalled run showed 6 requests in an hour, 0 open orders and a normal-looking mean lead time.
  Throughput was capped by that demand (~45/h) for every dispatcher, so it could not tell them apart.
  Several traffic tweaks had also been accepted or reverted on those same 3 seeds.
* **Choice:** trucks arrive on their own Poisson clock and queue at the gate (`PlantConfig(inbound="open")`,
  the default). The fleet manager computes lead time over completed orders *and* a Kaplan–Meier
  estimate that counts open orders as censored, the oldest open order, the longest gap without a
  delivery, and robot time spent stuck with a job (`fleet/kpi.py`). `scripts/bench_fullsim.py` runs
  16 paired seeds, reports 95 % t-intervals per configuration and bootstrap intervals for paired
  differences, and records the ground-truth context of every stuck episode so causes can be counted.
* **Why Kaplan–Meier and not "age so far":** averaging the age of open orders with completed lead
  times lowers the mean (orders created just before the end are young). Treating them as censored
  observations is the standard answer; an order open for 40 minutes then lands in the tail.

## 14. The stall was a person and a robot waiting for each other

The stalled seed was reproduced and traced before changing traffic control. It was not a reservation
deadlock: a pallet robot had to turn on the spot at a dock, two people who had stepped aside to let it
pass ended up between the robot and the pallet, inside its turning circle, and waited for the robot
while the robot's protective field waited for them. Every robot behind it queued.

* **Pedestrians:** a person standing still within a robot's turning circle (+0.3 m) next to a robot
  that is not moving walks away after 6 s, to the nearest free spot outside the circle
  (`sim/agents.py`). People do this; the earlier model let them wait indefinitely.
* **Fleet manager:** a robot that has a job and has not moved 0.3 m for 60 s is reported in the event
  log, and counted in the KPIs, whatever the cause.

## 15. Traffic: atomic critical sections and time-aware route choice

* **Atomic critical sections.** Lane nodes closer than a robot length form conflict zones (corners
  and junctions). A robot may not stop inside one: its base is extended all-or-nothing up to the next
  node outside any conflict zone. This prevents the waiting configurations from which circular waits
  grow, instead of only detecting them afterwards; wait-for-graph detection and re-routing stay as the
  fallback. Unit tests in `tests/fleet/test_traffic.py`.
* **Time-aware route choice (`TimedPlanner`).** Robots already on a route are projected forward at a
  nominal speed with a dwell at their docking nodes; a new route is the earliest-arrival path given
  those predicted occupations (prioritised planning on the lane graph). It is a prediction used to
  *choose* routes, not a schedule the robots must keep; node reservation still decides who moves.
  A full space-time planner (SIPP / CBS) that robots follow in time was not built: with people on
  the floor the robots are rarely on time, and the execution layer would have to absorb the drift
  anyway.
* **A/B on paired seeds.** `bench_fullsim.py --configs baseline:legacy baseline:timed` compares the
  two traffic controls on the same seeds. Outcome on 16 seeds × 1 h, after the fixes of §18: fewer
  runs with a stall over 5 minutes (2 vs 5), +2.2 deliveries/h [−2.8, +8.4] and less robot time stuck.
  The direction is right, but the paired intervals include zero. The first A/B, before the
  unsent-release bug was found, showed the opposite (7 stalled runs vs 2): the atomic sections had
  made that older bug frequent.

## 16. Imperfect networks

* VDA 5050 runs over MQTT, usually at QoS 0: messages can be late or lost, and robots drop off Wi-Fi.
  The in-process bus can now emulate that on the simulation clock (`NetworkModel`: latency, jitter,
  loss on `uagv/#`, disconnect/reconnect with last will and retained re-delivery), deterministically
  from a seed, so the benchmarks stay reproducible.
* Two bugs it exposed are fixed: a robot that reconnected never announced itself `ONLINE` again (its
  last will stayed retained and the fleet never dispatched it again), and a lost order or order update
  was never re-sent. The fleet manager now compares each robot's `state` (`orderId`,
  `orderUpdateId`) with what it sent and re-sends after 3 s, cancelling first a stale order the robot
  is still running. Tests in `tests/test_network.py`.

## 17. The fleet manager is several modules

`fleet/manager.py` had grown to 1 100 lines mixing traffic, order lifecycle, maintenance, VDA
message building, KPIs and dashboard views. It is now an orchestrator over `model`, `traffic`,
`vda_orders`, `maintenance`, `kpi` and `views`, and the parts that decide safety-relevant behaviour
(traffic, safety fields, path following, docking) have unit tests of their own instead of being
exercised only by whole-shift runs.

## 18. What the 16-seed runs found that 3 seeds had hidden

The first 16-seed run of the full system was bimodal: a run either delivered ~45 pallets/h or the
whole fleet stood still for most of the hour. The benchmark records the ground-truth context of every
stuck episode and every contact, so each failure was reproduced and traced rather than tuned away.
Each one has a regression test that fails without its fix.

* **A released base that never reached the robot.** Any reservation pass can extend *any* robot's
  base, but only the pass in the fleet manager's tick sent order updates, and only for the robots
  that pass had extended. When a parked robot left a node because it got a new job, the pass run for
  that new job extended the waiting robot's base; the next tick saw nothing new to send, and the
  waiting robot waited, with nothing left to wait for, for the rest of the shift. The bug was older
  than the atomic critical sections, which made it frequent by granting several nodes at once after
  a wait. The fleet manager now sends every base that is ahead of what the robot was last sent,
  whichever pass extended it (`_push_releases`; `tests/test_network.py`).
* **People trying to walk through a robot that was waiting for them.** A pedestrian walkway crossed
  a lane where a robot had stopped; people stopped 0.45 m from it (inside its protective field),
  stepped aside to let it pass, and tried again, for 48 minutes. People now walk round a robot that
  is standing still, on the side where there is room, and treat a waypoint right next to it as passed
  (`Human._go_around`; `tests/test_scenarios.py`).
* **A lost order update left a gap in the route (lossy network).** Update *k* was lost, update *k+1*
  arrived stitched further along, and the robot applied it: unreleased nodes stayed in the middle of
  its route, its state reported the latest `orderUpdateId`, and the fleet manager saw nothing to
  re-send. As VDA 5050 requires, the robot now rejects an update that does not continue its base
  (`orderUpdateError`); its state keeps the old `orderUpdateId` and the fleet manager re-sends from
  the robot's position (`tests/test_network.py`).
* **The rear of a turning robot (higher load).** A contact with a person happened while a robot was
  driving through a bend: its rear swung out into a person standing beside it, where the straight
  protective field does not look. While turning faster than 0.1 rad/s the scanner now also stops for
  anything not on the map beside the rear half, on the outside of the bend, inside the swept circle
  (+0.15 m); racks and walls along the bend do not count (`tests/robot/test_safety.py`). A first
  version watched the whole swept circle and multiplied protective stops by seven, and the stops
  turned into stalls; it was narrowed to the side the rear actually swings to. On 12 seeds × 30 min
  the narrow rule has ~4× as many (short) protective stops as no rule, with no loss of deliveries
  (271 vs 255) and less time stuck.
* **Not a collision: charging contacts.** The remaining "collisions" were robots touching the charger
  plate at ≤ 0.05 m/s while docking to charge, which is how contact charging docks. They are now logged
  as `dock_contact`, like `fork_impact` for the docking target; touching a charger faster than
  0.1 m/s still counts as a collision.

Tried and reverted:

* **A bend-aware protective field.** With the rear swing covered, the contacts left in 48 fleet-hours (288 robot-hours)
  were the other side of the same geometry: a robot turning left at ~0.3 m/s on a ~0.75 m radius
  drove its front into a person standing just beside its straight protective field. Watching the
  band the body will sweep along the arc removed that contact on 12 seeds × 30 min, but froze the
  fleet in 3 of the 12 runs (a robot stopped in a bend keeps a turn command, and a parked cart or
  pallet inside the band never leaves). Real scanners switch field sets with the steering angle,
  tuned per site; that tuning is left open (see limitations).
* **Holding a spur's access node.** A robot inside a dead-end spur kept the spur's access node
  reserved until it had backed out. It removes one physical deadlock (a robot backing out into
  another that was driving past the spur) but blocks the lane for as long as a robot docks in a spur;
  on 6 seeds × 30 min it cut deliveries by about 10 % and did not reduce long stalls. That deadlock
  remains (see limitations).

The earlier 3-seed benchmark had read all of this as "seed-to-seed variance".

## 19. Geometry, not reservations: what still froze the fleet

After §18 the remaining long stalls were not circular waits on the reservation graph. Each was
traced to a robot that would not move for something it could not reach, with a regression test
that fails without its fix:

* **A corner cut short beside a station spur.** A robot that braked half-way through the corner
  onto the north lane stopped at 164° instead of 180°. The rear of a robot standing at a STORE
  pre-dock node (1.7 m off the lane) then sat inside its *straight-ahead* corridor, so it would not
  drive, and it could not turn either, because turning in place was disabled while "blocked". The
  robot in the spur waited for the lane node the other one held. This was the most frequent long
  stall of the 16-seed runs (both dispatchers, every load). A robot stopped by an obstacle now
  turns in place towards its lane when nothing is inside the circle its footprint sweeps; if the
  obstacle really is on the path, the corridor still sees it once aligned and it waits as before
  (`PathFollower._straighten`).
* **Bend fields that saw too much, and one that saw too little.** The fixed circle round the rear
  of a turning robot (§18) stopped a loaded robot curving out of a dock on a 7.5 m radius for a
  robot 1.4 m to its side, where the rear swings out by 5 cm; nothing moved again. At the same time
  the front corner on the inside of a tight bend was not watched, which is where the last contacts
  with people happened. Both are replaced by one check: the footprint, carried pallet included, is
  moved along the commanded arc for the stopping time (response + braking + 0.3 s), and anything not
  on the map inside it stops the robot. It is sized with the same speed as the field set: sized with
  the *commanded* speed, a robot standing before a dock "saw" the pallet 1.5 m ahead and never
  started again. Straight ahead is left to the straight, speed-dependent field.
* **A person and a robot each letting the other go first.** With the bend covered, a robot stopped
  for a person beside its front corner; the person had stepped aside to let it pass, waited 25 s,
  tried to walk on, met the robot and stepped aside again, for 17 minutes. A person yielding to a
  robot that then stands still for 8 s now walks round it.
* **A cut corner that never ended.** Over the lossy network a cart robot leaving the kitting station
  cut the corner at NK2 and stood 0.6 m past it, still "on" the segment into NK2: the follower only
  moved on within 0.35 m of a vertex. Its lookahead point was 12 cm away and it turned on the spot for
  the rest of the hour. It now moves on to the next segment when it is already closer to it.
* **Boxed in behind a reversing robot.** A person behind a cart robot reversing out of the line-side
  supermarket, with a pallet robot waiting at the line on the other side, found no way round and kept
  stepping "aside" onto the same spot 0.45 m from the robot. With no way round a stopped machine,
  people now first step back out of its reach.
* **Remaining length to a stop node** was measured back to the start of the path segment, so robots
  approached their pre-dock nodes faster than planned.

The order of the work matters as much as the fixes. A first 16-seed run with only the corridor fix
and a front-of-bend field *added* to the rear circle froze more often than before (5 of the first
12 runs); a 12-seed × 30 min A/B of four variants on the same seeds separated the causes before
the full benchmark was run again. Each later fix changed trajectories everywhere, so the whole
suite was re-run after it rather than patched. Outcome on 16 seeds × 1 h (docs/benchmarks.md): 1 of 16 runs with
a stall over 5 minutes with the baseline and 0 with the AI dispatcher (2 and 5 before), none of 24
under higher load or a lossy network (7 before), deliveries up from 38–43 to 45 pallets/h at the
nominal load and from ~32 to 47–49 at the higher load. Protective stops fell by more than half,
because the old rear circle fired on every gentle bend.

The one contact with a person left in those 48 fleet-hours (2 before) exposed one more flaw: for a
*drop*, the scanner muted the outline of the place where the pallet goes, which is empty, so a
person standing there was ignored and the pallet was pushed into them at 0.12 m/s. For a drop only
mapped structure (the end of a line) is muted now (`pallet_target_mute`).

## 20. The lidar has the last word when docking

* **Problem:** robots could not pick up a load put down a little off its place unless the camera
  saw it well. The lidar face fit for pallets only looked within 10 cm and 6° of the expected
  face, but loads are placed by hand with σ = 6 cm / 3°, and without a camera the expectation is
  the nominal place. A pallet 12 cm short of it left its own front face outside the muted outline:
  the protective field stopped the robot, docking was aborted after 30 s, and the plant asked for
  the same pallet again, for the rest of the hour. With the camera, the camera's pallet yaw is
  blended towards the nominal heading, so a pallet turned 7° made the (correct) lidar line look
  "inconsistent with the camera" and it was thrown away; those were the fork contacts left in the
  full benchmark. Carts were never refined by the lidar at all, and the camera's depth to a cart
  can be off by 40 cm, so the muted leg discs missed the real legs.
* **Decision:** the 2D lidar is the precise sensor and gets the last word; the camera finds and
  identifies the load. The pallet fit searches a ±30 cm band for the densest line across the path
  and accepts up to 12° from the expected face. Carts are located by their legs: any two leg-like
  returns at the spacing of a cart edge or diagonal propose a pose, and the pose that explains
  three or four legs within 4 cm wins (hypotheses from pairs, so a depth error of half a cart,
  where front and rear legs swap, still resolves). A straight wall is not taken for a pallet face
  at a steep angle, and nothing without the leg pattern is taken for a cart (unit tests).
* **Outcome:** docking ablation (`bench_docking.py`, 20 trials per row; 120–200 per row during
  development): lidar-only pallet pick-ups 75 % → 100 %, lidar-only carts (blind before) 45 % →
  100 %, camera + lidar 100 % for both. Full system, same seeds, before → after: with the camera,
  pick-ups 95.6 % → 99.4 % (baseline) and 97.5 % → 99.3 % (AI) over 16 seeds, with no measurable
  change in throughput (+0.3 deliveries/h [−1.2, +1.9]); docking failures were not what limited
  the fleet there. Without the camera, where they were, 8 seeds: pick-ups 63 % → 98.5 %,
  deliveries 36.1 → 48.5 /h (+12.4 [+7.2, +17.0]), robot time stuck halved. A fleet running on lidar
  alone now matches the camera fleet.

## 21. Checking the corridor along the path: tried, not adopted

* **Problem:** the path follower checks a straight band along the robot's heading. A robot that
  brakes half-way through a corner points at whatever stands beside the lane it is turning onto
  (the rear of a robot at a STORE pre-dock node, 0.75 m off the lane centre), and stops for it.
  §19 handles that by turning in place towards the lane, but only when nothing is inside the
  circle the footprint sweeps; with a person standing there, the robot would wait.
* **Tried:** `NavConfig(corridor="path")` checks the band the footprint sweeps along the commanded
  arc for the first metre, then the band along the remaining path, widened by the robot's
  offset from the path on the side it is off. A first version widened both sides: on seed 4 a
  loaded robot 10 cm south of its path stopped for a robot in a spur 0.7 m north of it, and the
  fleet stood for 29 minutes (regression test in `tests/robot/test_navigation.py`).
* **Outcome:** `scripts/ab_nav_safety.py`, 8 paired seeds × 1 h at load 0.7, lidar-only docking,
  baseline dispatcher (`results/nav_safety_ab.json`; path corridor minus heading corridor, both
  with clearance off): no measurable effect. Deliveries +1.4/h [−1.5, +4.2], robot time stuck
  +198 s [−120, +490], no run with a stall over 5 minutes either way. The stall it was meant to
  remove did not occur in those runs with the heading corridor, so there was nothing for it to
  win. It stays in the code as an option with unit tests, and the heading corridor stays the
  default.

## 22. Clearance beside the body, and a KPI for it

* **Problem:** closest passes to people were 4–14 cm. A diagnosis over 4 seeds × 30 min found two
  kinds. Most were at walking pace or less while docking at a line, beside a line operator, which
  a site accepts at reduced speed. The others were robots passing at up to 1 m/s people who had
  stepped aside for them: the warning field looks ahead, so once a person was level with the
  robot nothing slowed it down.
* **Choice:** anything not on the map within 0.5 m beside the body caps the speed at the warning
  speed, 0.3 m/s (`SafetyConfig.side_clearance`, `SafetyScanner._beside`). Sites where people walk
  keep that clearance beside a vehicle's path or limit its speed there; that is the reasoning of
  ISO 3691-4, not a claim of conformity. Racks and walls (mapped) do not count.
* **KPI.** The closest pass alone cannot show this, since a robot creeping past an operator at a
  line is also close. `bench_fullsim.py` now also reports the seconds per hour a robot drives
  faster than 0.3 m/s within 0.5 m of a person, and the closest pass above that speed. People
  crossing right behind a robot that drives away from them are not counted: the robot cannot
  slow down for them.
* **Outcome** (same A/B as §21, `results/nav_safety_ab.json`): on the heading corridor that
  ships, that time fell from 16.8 to 2.8 s/h (−14.0 s/h [−17.1, −10.9], 83 %). Deliveries did not
  change measurably (−0.9/h [−2.8, +0.6]) and neither did the longest stall (+7 s [−20, +35]).
  Robot time stuck was +205 s [−35, +373]. What is left is mostly people walking towards the side
  of a robot that is already braking. The closest pass in those runs is still 12 cm, below
  0.3 m/s; above that speed the closest is 20 cm. The same clearance on the path corridor cut the
  time from 13.4 to 2.5 s/h (−10.9 [−14.0, −8.1]) and lengthened the longest stall by 42 s
  [+21, +63], with deliveries −2.4/h [−5.8, +0.9]. Kept, on by default.

## 23. A second hall, to check that nothing is tuned to the first

* **Problem:** every fix in §14–§20 was found and tuned on `hall_1`. Some of the code also named
  it: the SLAM map file, the stations the fleet boots on, the loads in place at the start, the
  aisles the manual forklifts work and the node the mapping run starts from.
* **Choice:** those now travel with the layout (`operations.robotStarts`, `initialStock`,
  `forkliftAisles`, `mappingStart`; the map is `maps/<mapId>.yaml`), and `hall_2`
  (`openfleet.world.hall_2`, 40 × 38 m) is laid out differently on purpose: docks on the west
  wall approached heading west, one rack block worked by forklifts only with no AMR lane through
  it, a one-way spine joining the north and south lanes at two T-junctions, lines on the north
  wall, storage on the east wall, chargers, parking and a two-way dead end to kitting on the
  south wall. Station kinds and names are the same, so the plant, the dispatchers and the
  default fleet run unchanged. Its commissioning map was built with the same SLAM run
  (`scripts/run_mapping.py --layout maps/hall_2.layout.json`: 54 of 54 lanes, 0.7 cm RMSE).
  `openfleet --layout maps/hall_2.layout.json demo` runs it; `bench_fullsim.py --layout` benchmarks it.
* **Outcome** (8 seeds × 1 h, load 0.7, lidar-only docking, baseline dispatcher,
  `results/fullsim_hall_2.json`): 48.3 deliveries/h [42.4, 54.1], no contact with people or
  other collisions, no stall over 5 minutes (longest 3.6 min), 1.5 cm mean localisation error,
  97.3 % of pick-ups succeeded (400 of 411; hall_1 lidar-only: ~98.5 %). Nothing had to be
  changed for it but the hall-specific constants above and the direction of the rain puddles in
  front of dock doors in the camera renderer. One hall is still a small sample of layouts.

## 24. The learned dispatcher with a fleet that is short of robots

* **Question:** §6 and §11 put the learned dispatcher's gains where the fleet has a choice to
  make: a fleet that is short at peak times. On the full floor at the nominal load it ties. Does
  it win on the full floor once the fleet is short?
* **Run:** 2 pallet robots and 1 cart robot instead of 4 + 2, load 1.0, 8 paired seeds × 1 h,
  lidar-only docking (`bench_fullsim.py --fleet 2+1 --rate-scales 1.0 --no-vision`,
  `results/fullsim_short_fleet.json`). The fleet is short there: robots busy 85–89 % of the
  time, ~9 pallets waiting at the gate at the end, lines standing empty for about 1.6 line-hours
  per hour.
* **Outcome:** it does not win. The paired difference AI − baseline is −2.5 deliveries/h
  [−4.4, −0.8], +7 s [−8, +21] mean lead time, +30 s [−15, +72] p95 lead time including open
  orders. Its robots were busy less of the time (84.5 % vs 88.9 %) with the same share of empty
  travel. Why is not established; one candidate is the battery-margin term of its prior sending
  robots to charge earlier than "nearest free robot" does, which costs more when there are
  only three. The gains in the abstract plant (§6) do not carry over to this floor, short of
  robots or not, so the honest statement is narrower than before: the learned dispatcher wins in
  the plant it was trained on, and nowhere in the full simulation tried so far.
