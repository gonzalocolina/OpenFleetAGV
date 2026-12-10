# ROS 2 interoperability (experimental)

> **Status: experimental.** This is an interface check, not a supported integration.
> slam_toolbox built a map through the bridge and Nav2 reached two goals, with **one** robot;
> the exported Gazebo world (`worlds/hall_1.sdf`) loads and renders in Gazebo Sim 10 (Jetty), but
> as static geometry only: no robot model and no `ros_gz` bridge. Camera, loads and docking are not
> bridged. The fleet manager and the benchmarks do not depend on any of it.

The simulator can stand where Gazebo usually stands in a ROS 2 system: it publishes the clock,
lidar scans, odometry and TF, and obeys `cmd_vel`. Standard packages (slam_toolbox, Nav2) then
work on top of it unchanged. Everything lives in [`ros2/`](../ros2); the pure Python core in
`src/openfleet` is imported as is and was not modified for this.

![slam_toolbox map and its errors against ground truth](img/ros2_slam_toolbox_map.png)

## Distribution: ROS 2 Lyrical Luth from RoboStack

Checked on 2026-12-01 with `pixi search` for `linux-64`:

| RoboStack channel   | slam_toolbox  | Nav2  | Note                                |
|---------------------|---------------|-------|-------------------------------------|
| `robostack-lyrical` | 2.10.0        | 1.5.2 | LTS released May 2026, **selected** |
| `robostack-jazzy`   | 2.8.5         | 1.3.14 | previous LTS, the fallback         |
| `robostack-kilted`  | 2.9.0         | not checked | not an LTS                    |
| `robostack-rolling` | no match      | not checked |                               |

Lyrical is the newest LTS and everything needed here (`ros-base`, `rclpy`, `tf2_ros`,
slam_toolbox, Nav2, map saver) is on the channel, so no fallback was necessary.

RoboStack's Lyrical packages are built for **Python 3.14**, while the project's own environment
declares Python `<3.14`. The two environments are independent: the ROS one puts `../src` on
`PYTHONPATH` and has its own NumPy, SciPy, OpenCV, Pillow and PyYAML. Only the simulator,
layout and map I/O parts of `openfleet` are imported there.

## Architecture

```
              ros2/openfleet_ros                              standard ROS 2 packages
 ┌──────────────────────────────────────┐
 │ sim_bridge                           │  /clock ────────────▶ every node (use_sim_time)
 │   openfleet.sim.World                │  /<ns>/scan, /tf ───▶ slam_toolbox ──▶ /map, map→odom
 │   (physics, lidar, odometry,         │                  └──▶ AMCL, costmaps (Nav2)
 │    people, forklifts)                │  /<ns>/odom ────────▶ Nav2 controller
 │                                      │  /<ns>/cmd_vel ◀──── Nav2, teleop, anything
 │                                      │  /ground_truth_map, /<ns>/ground_truth_pose
 └──────────────────────────────────────┘        └──▶ evaluation and scripted driving only
```

The bridge replaces the robot's **hardware layer** only. The VDA 5050 onboard stack and the
fleet manager of the main project are not run under ROS 2.

### Nodes

| Node | Role |
|------|------|
| `sim_bridge` | owns the `World`, steps it, publishes sensors, TF, clock and the ground-truth map |
| `teleop_route` | scripted "operator": pure pursuit on the lane graph using ground truth; stops, backs off and reroutes when the lidar shows the lane is blocked |
| `nav_goal` | sends one `NavigateToPose` goal and measures the true final error |

Robot ids become namespaces, because ROS names cannot contain `-`: `AMR-01` → `amr_01`.
Ids starting with `CRT` are cart robots, others pallet robots; `ID:kind` overrides this.

### Topics and QoS

| Topic | Type | Direction (bridge) | Rate (sim time) | Frame | QoS |
|-------|------|----|------|-------|-----|
| `/clock` | `rosgraph_msgs/Clock` | publishes | 20 Hz | | reliable, depth 10 |
| `/<ns>/scan` | `sensor_msgs/LaserScan` | publishes | 10 Hz | `<ns>/laser` | sensor data (best effort) |
| `/<ns>/odom` | `nav_msgs/Odometry` | publishes | 20 Hz | `<ns>/odom` → `<ns>/base_link` | reliable, depth 10 |
| `/<ns>/cmd_vel` | `geometry_msgs/TwistStamped` | subscribes | | | reliable, depth 10 |
| `/<ns>/ground_truth_pose` | `geometry_msgs/PoseStamped` | publishes | 20 Hz | `world` | reliable, depth 10 |
| `/ground_truth_map` | `nav_msgs/OccupancyGrid` | publishes once | | `world` | reliable, transient local |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | publishes | 20 Hz / once | | tf2 defaults |

`cmd_vel` is stamped by default, as Nav2 in Lyrical expects; `stamped_cmd_vel:=false` accepts
plain `Twist`. A watchdog stops a robot after 0.5 s of simulated time without a command.

The scan has 360 beams over 360°, 20 m range, 1 cm range noise. `+inf` means no return
(REP 117). Odometry has the simulator's wheel scale error and noise and, as with real
encoders, **starts at zero** wherever the robot starts.

### TF tree

```
world ──(static)──▶ map ──(slam_toolbox or AMCL)──▶ crt_01/odom ──(bridge)──▶ crt_01/base_link
                                                                                  │ (static)
                                                                                  ▼
                                                                             crt_01/laser
```

* `world` is the layout frame of the simulator (south-west corner of the hall).
* `world → map` is published only when `map_anchor_robot` is set (both launch files set it).
  It is that robot's true start pose, so that RViz can overlay `/ground_truth_map` on `/map`.
  SLAM and AMCL do not use it.
* With several robots each has its own `<ns>/odom → <ns>/base_link → <ns>/laser` chain on the
  shared `/tf`.

### Time

The bridge is the time source. It steps physics from a steady (wall) timer at
`physics_rate × real_time_factor` and publishes `/clock`; all other nodes run with
`use_sim_time:=true`. If the host cannot keep up, simulated time just advances more slowly
(the achieved factor is logged every 30 s).

### Bridge parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `robots` | `['CRT-01']` | robot ids, optionally `ID:cart` / `ID:pallet` |
| `start_nodes` | `['SW']` | route-graph node per robot |
| `seed` | 1 | simulator random seed |
| `real_time_factor` | 1.0 | target speed of simulated time (`rtf` in the launch files) |
| `physics_rate`, `scan_rate`, `odom_rate` | 20, 10, 20 | Hz of simulated time |
| `humans`, `forklifts` | true | switch the moving traffic on or off |
| `n_humans`, `n_forklifts` | 8, 2 | how many |
| `publish_ground_truth` | true | publish `ground_truth_pose` |
| `stamped_cmd_vel` | true | `TwistStamped` or `Twist` |
| `cmd_timeout` | 0.5 | watchdog, simulated seconds |
| `map_anchor_robot` | `''` | publish `world → map` at this robot's start pose |
| `map_resolution` | 0.05 | of `/ground_truth_map` |

## How to run

Needs [pixi](https://pixi.sh); no root, Docker or system ROS. The environment takes about
3.3 GB in `ros2/.pixi/` (gitignored).

```bash
cd ros2
pixi install
pixi run build          # colcon build of openfleet_ros
pixi run smoke-test     # two robots, interface checks, a few seconds
pixi run slam           # bridge + slam_toolbox + tour; saves maps/hall_1_slam_toolbox.*; exits
pixi run eval-map       # scores the map; writes results.json and docs/img/ros2_slam_toolbox_map.png
pixi run nav            # Nav2 drives to node A2E on the saved map; exits
```

With launch arguments (see `ros2 launch openfleet_ros slam.launch.py --show-args`):

```bash
pixi shell
source install/setup.bash
ros2 launch openfleet_ros slam.launch.py rtf:=3.0 seed:=2 humans:=false map_path:=$PWD/maps/other
ros2 launch openfleet_ros nav.launch.py goal_node:=N3
# drive it yourself instead of the scripted tour (nothing is saved automatically then)
ros2 launch openfleet_ros slam.launch.py drive:=false rtf:=1.0
ros2 topic pub -r 10 /crt_01/cmd_vel geometry_msgs/msg/TwistStamped "{twist: {linear: {x: 0.5}}}"
ros2 run nav2_map_server map_saver_cli -f maps/manual --ros-args -p map_subscribe_transient_local:=true
```

`pixi run eval-map` overwrites the committed results image, and `pixi run slam` the committed
map. `results.json` also holds hand-collected sections (repeat runs, versions) that those two
commands do not regenerate; `eval-map` keeps them and replaces only `map_evaluation`.

The environment sets `ROS_DOMAIN_ID=42` and restricts discovery to the local host.

### Gazebo world

```bash
pixi run export-sdf          # worlds/hall_1.sdf + meshes in worlds/hall_1/
pixi run -e sdf check-sdf    # gz sdf -k
pixi run -e gazebo gz-world  # open it in Gazebo Sim (needs a display)
pixi run export-props && pixi run -e gazebo gz-shot   # headless: render docs/img/gazebo_hall_1.png
```

![The exported hall in Gazebo Sim 10](img/gazebo_hall_1.png)

`tools/export_sdf.py` writes one static model per obstacle of `maps/hall_1.layout.json`. The visuals
are the meshes the onboard camera renderer draws (open racks with beams and stored goods, wall
cladding, dock doors, conveyors, chargers, kitting benches, aisle signs), written as OBJ, and the
floor carries the same painted lanes, zones, walkways and load spots. The collisions stay the solid
boxes the simulator's 2D lidar sees. For the picture, `export-props` adds robots, people, forklifts
and loads as static, visual-only props; the committed world has none of them.

The world loads in Gazebo Sim 10.7.0 (Jetty, conda-forge) with no warnings, and the server ran
2000 physics iterations on it. The image above was rendered by Gazebo itself: `tools/gz_screenshot.py`
adds a static camera and the Sensors system to a copy of the world and runs the server headless
(ogre2 over EGL on the laptop's integrated GPU). The GUI was not opened, since the machine has no
display. Nothing moves in it: there is no robot model, sensor or `ros_gz` configuration, so ROS 2
still talks to the project's own simulator.

## Verification

Run on Debian 13 x86_64, 12 threads, 14 GB RAM, no GPU, headless. Versions: ROS 2 Lyrical
(`ros-base` 0.13.0, `rclpy` 10.0.11, Fast DDS RMW), slam_toolbox 2.10.0, Nav2 1.5.2,
Python 3.14.10, libsdformat 16.1.0. All numbers are in
[`ros2/results.json`](../ros2/results.json).

### Topic rates

One robot, 8 people, 2 forklifts, target real-time factor 3.0, measured over 20 s of wall time
while slam_toolbox was mapping (`tools/measure_rates.py`; `ros2 topic hz` agreed for scan and
odometry).

| Stream | per simulated second | per wall second |
|--------|---------------------:|----------------:|
| `/clock` | 20.0 | 59.9 |
| `/crt_01/scan` | 10.0 | 30.0 |
| `/crt_01/odom` and TF `odom → base_link` | 20.0 | 59.9 |
| TF `map → odom` (slam_toolbox) | 6.7 | 20.0 |

Achieved real-time factor: 2.99.

### SLAM map against ground truth

Three runs of `slam.launch.py` (CRT-01 tour of the hall at real-time factor 3 with traffic).
The only alignment in the headline numbers is the known start pose.

Metric, the same definitions as the project's own SLAM evaluation: **precision** is the share
of occupied map cells within *N* cells (5 cm each) of a true obstacle, outer walls included;
**recall** is the share of true obstacle *surface* cells within *N* cells of an occupied map
cell. Surfaces, because a lidar cannot see the inside of a rack.

| Run | Seed | Tour | P / R at 2 cells | **F1 at 2 cells** | F1 at 1 cell | F1 at 2 cells, best rigid fit |
|-----|-----:|------|------------------|------------------:|-------------:|------------------------------:|
| a (committed map) | 1 | 346 m, 592 s | 0.980 / 0.962 | **0.971** | 0.946 | 0.972 |
| b | 1 | 356 m, 669 s | 0.979 / 0.900 | **0.938** | 0.934 | 0.973 |
| c | 2 | 294 m, 418 s | 0.885 / 0.822 | **0.852** | 0.684 | 0.959 |

Reading the table:

* Results vary between runs, including two with the same seed: asynchronous SLAM processes
  whichever scans arrive while it is free, so the system is not deterministic.
* The "best rigid fit" column searches for the single small shift and rotation that maximises
  F1. The corrections found were 3–10 cm of translation and no measurable rotation, so most of
  the spread is a rigid offset of the map frame; the shape of the map is more repeatable than
  its placement. The committed map is the best of the three runs on the headline metric.
* Compared literally with `default_layout().occupancy_grid(0.05)` (filled interiors, no north
  and east walls), run a gives precision 0.925, recall 0.318, F1 0.473. The low recall is the
  unobservable interiors of racks and conveyors, hence the surface-based metric above.
* The spurious cells (red in the image) have no counterpart in the static layout. Their shapes
  and positions suggest traces of people and forklifts, though this was not checked cell by
  cell. In the committed map they concentrate in the south-east.

Each run reported 0 collisions in the last periodic log line before the tour ended.

### Nav2 goals

`nav.launch.py` on the committed map: AMCL, NavFn planner, regulated pure pursuit, default
behaviour tree; real-time factor 1.5, seed 3, 8 people, 2 forklifts, start at node `SW`.

| Goal node | Succeeded | Driven | Sim time | Recoveries | True final position error |
|-----------|-----------|-------:|---------:|-----------:|--------------------------:|
| `A2E` | yes | 37.3 m | 48.9 s | 0 | 0.18 m |
| `N3` | yes | 40.8 m | 48.0 s | 0 | 0.04 m |
| `A2E` (repeat, `pixi run nav`) | yes | 37.4 m | 49.8 s | 1 | 0.18 m |

The goal checker accepts 0.2 m, so these errors include that tolerance and the AMCL error.

### Interface checks and SDF

* `pixi run smoke-test` passed: two robots (`amr_01`, `crt_01`), scan geometry and frames, TF
  chains, ground-truth map equal to the layout, odometry starting at zero, only the commanded
  robot moving, the watchdog, with both `TwistStamped` and `Twist`.
* `gz sdf -k worlds/hall_1.sdf` reported `Valid.` (43 static models: 30 obstacles, the floor and
  12 aisle signs).

The Python sources were auto-formatted after the SLAM and Nav2 runs; the build, smoke test,
map evaluation and SDF export were run again afterwards.

## Limitations

* **Not a Gazebo replacement.** Planar lidar only; no IMU, depth or camera topics, no motion
  distortion within a scan. Loads, forks, docking, battery and VDA 5050 are not exposed to ROS 2.
* Lidar dropouts are published as `+inf`, indistinguishable from "no return" (REP 117 would use
  NaN): `World.lidar_scan` does not tell them apart.
* The bridge is single-threaded Python. Verified at 3× real time with one robot; the limit for
  larger fleets was not measured. At 3×, slam_toolbox occasionally logged dropped scans
  (0, 4 and 3 warnings in the three runs).
* Multiple robots were checked at the interface level only. SLAM and Nav2 were run with one.
  Frames are prefixed on a shared `/tf`; Nav2's per-robot namespaced setup is not configured.
* `config/nav2.yaml` has the cart robot's footprint. Nav2 plans on free space and does not
  follow the lane graph or respect the layout's speed zones.
* The scripted tour uses ground truth to steer, by design. SLAM and AMCL never see it.
* `/ground_truth_map` covers the inside of the hall, so the north and east outer walls fall
  outside it (the evaluation adds them back).
* The SDF world loads and renders in Gazebo Sim 10, but holds static geometry only. Racks look
  open but collide as solid blocks, and there is no robot model, sensor or `ros_gz` configuration.
* RViz was not used (headless machine). `linux-64` only.

## Note on layout revisions

The ROS 2 measurements above (topic rates, slam_toolbox map, Nav2 goals) were taken on an earlier
revision of the warehouse layout. The final revision moved the chargers, one parking spot and a
column, shifted the north lane 0.5 m south and made most lanes one-way (see `docs/decisions.md` §3b).
The bridge code is unchanged; re-run `pixi run slam` and `pixi run eval-map` to regenerate the map
and `ros2/results.json` on the current layout.
