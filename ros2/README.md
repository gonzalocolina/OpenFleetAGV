# OpenFleetAGV on ROS 2 (experimental)

> **Status: experimental.** This is an interface check, not a supported integration.
> slam_toolbox built a map through the bridge and Nav2 reached two goals, with **one** robot;
> the exported Gazebo world (`worlds/hall_1.sdf`) loads and renders in Gazebo Sim 10 (Jetty), but
> as static geometry only: no robot model and no `ros_gz` bridge. Camera, loads and docking are not
> bridged. The fleet manager and the benchmarks do not depend on any of it.

The warehouse simulator exposed as a ROS 2 system: `/clock`, `scan`, `odom`, TF and `cmd_vel`
per robot, so that slam_toolbox and Nav2 run on it as they would on Gazebo. ROS 2 Lyrical Luth
from RoboStack, installed in user space with [pixi](https://pixi.sh).

Design, topics, frames, TF tree, QoS, parameters, measured results and limitations are in
[docs/ros2.md](../docs/ros2.md).

## Quick start

```bash
cd ros2
pixi install            # about 3.3 GB in .pixi/
pixi run build
pixi run smoke-test     # interface checks with two robots, a few seconds
pixi run slam           # map the hall with slam_toolbox, save to maps/, exit (several minutes)
pixi run eval-map       # score the map against ground truth
pixi run nav            # Nav2 goal on the saved map
pixi run export-sdf && pixi run -e sdf check-sdf   # Gazebo world of the hall
pixi run export-props && pixi run -e gazebo gz-shot # load it in Gazebo Sim, save a rendered frame
```

`pixi run slam` and `eval-map` overwrite the committed map and result image.

## Contents

| Path | What it is |
|------|------------|
| `openfleet_ros/openfleet_ros/sim_bridge.py` | simulator ↔ ROS 2 bridge |
| `openfleet_ros/openfleet_ros/teleop_route.py` | scripted tour used for mapping |
| `openfleet_ros/openfleet_ros/nav_goal.py` | one Nav2 goal with ground-truth scoring |
| `openfleet_ros/launch/` | `slam.launch.py`, `nav.launch.py` |
| `openfleet_ros/config/` | slam_toolbox and Nav2 parameters |
| `tools/` | map evaluation, topic rates, smoke test, SDF export, Gazebo screenshot |
| `maps/` | map saved by slam_toolbox (`map_server` format) |
| `worlds/hall_1.sdf`, `worlds/hall_1/` | exported Gazebo world and its meshes |
| `results.json` | measured numbers |

## Headline results (headless, no GPU)

* Scan 10 Hz and odometry 20 Hz of simulated time at 2.99× real time.
* slam_toolbox map, F1 at 10 cm aligned by the start pose only: 0.97 / 0.94 / 0.85 over three
  runs (0.96–0.97 after the best rigid fit).
* Nav2 reached both goals tried, 0.04–0.18 m from the true target.
