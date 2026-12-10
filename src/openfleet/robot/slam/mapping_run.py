"""Commissioning-style mapping session in the simulator, with SLAM running online."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.robot.slam.scripted import CoverageGoals, RouteDriver
from openfleet.robot.slam.slam import GraphSlam, SlamConfig
from openfleet.sim.world import World
from openfleet.world.layout import Layout, default_layout

DT = 0.05
SCAN_EVERY = 2  # 10 Hz
START_NODE = "SW"  # default; a layout can name its own (`operations.mappingStart`)
ROBOT_ID = "CRT-01"


@dataclass
class MappingRun:
    slam: GraphSlam
    start: Pose2D
    times: np.ndarray
    truth: np.ndarray  # (N, 3) ground truth, evaluation only
    odometry: np.ndarray  # (N, 3) dead reckoning from the declared start pose
    online: np.ndarray  # (N, 3) SLAM estimate as available at the time
    angles: np.ndarray
    ranges: np.ndarray  # (N, beams)
    sim_duration: float
    wall_time: float
    lanes_covered: int
    lanes_total: int
    distance: float
    events: dict[str, int]


def run_mapping(
    seed: int = 1,
    n_humans: int = 8,
    n_forklifts: int = 2,
    max_time: float = 1800.0,
    config: SlamConfig | None = None,
    progress: bool = False,
    layout: Layout | None = None,
) -> MappingRun:
    """Drive one robot over every lane while building the map.

    The start pose is a configuration value (the robot starts the commissioning run on
    a known node heading east), which ties the map frame to the plant frame.
    """
    layout = layout or default_layout()
    start_node = layout.operations.get("mappingStart", START_NODE)
    world = World(
        layout,
        [(ROBOT_ID, "cart")],
        seed=seed,
        n_humans=n_humans,
        n_forklifts=n_forklifts,
        start_nodes=[start_node],
    )
    start = Pose2D(*layout.graph.nodes[start_node], 0.0)
    goals = CoverageGoals(world, start_node)
    driver = RouteDriver(world, ROBOT_ID, goals, speed=1.0)
    goals.driver = driver
    slam = GraphSlam(initial_pose=start, config=config)

    times, truth, odom, online, ranges_log = [], [], [], [], []
    angles = np.zeros(0)
    odom0: Pose2D | None = None
    t0 = time.perf_counter()
    step = 0
    while world.t < max_time and not driver.done:
        if step % SCAN_EVERY == 0:
            reading = world.odometry(ROBOT_ID)
            angles, ranges = world.lidar_scan(ROBOT_ID)
            odom0 = odom0 or reading
            estimate = slam.add(reading, angles, ranges, world.t)
            times.append(world.t)
            truth.append(world.robots[ROBOT_ID].pose.as_array())
            odom.append(start.compose(reading.relative_to(odom0)).as_array())
            online.append(estimate.as_array())
            ranges_log.append(ranges.astype(np.float32))
            if progress and len(times) % 1000 == 0:
                print(
                    f"  t={world.t:6.1f} s  keyframes={len(slam.keyframes)}  "
                    f"loops={len(slam.loop_closures)}  lanes left={len(goals.pending)}",
                    flush=True,
                )
        driver.step(DT)
        world.step(DT)
        step += 1
    events: dict[str, int] = {}
    for e in world.events:
        events[e.kind] = events.get(e.kind, 0) + 1
    lanes = {frozenset(e) for e in layout.graph.edges}
    return MappingRun(
        slam=slam,
        start=start,
        times=np.array(times),
        truth=np.array(truth),
        odometry=np.array(odom),
        online=np.array(online),
        angles=angles,
        ranges=np.array(ranges_log),
        sim_duration=float(world.t),
        wall_time=time.perf_counter() - t0,
        lanes_covered=len(lanes & driver.visited_edges),
        lanes_total=len(lanes),
        distance=float(world.robots[ROBOT_ID].distance_travelled),
        events=events,
    )
