#!/usr/bin/env python
"""Check the bridge's ROS 2 interface with two robots, in a few seconds.

    pixi run smoke-test

Runs `SimBridge` and a probe node in one process (messages still go through DDS) and
checks topics, frames, scan geometry, the ground-truth map, TwistStamped and Twist
commands, and the command watchdog.
"""

from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from openfleet.world.layout import default_layout
from openfleet_ros.sim_bridge import LATCHED, SimBridge
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

ROBOTS = {"amr_01": "AMR-01", "crt_01": "CRT-01"}


def check(condition: bool, text: str) -> None:
    print(f"  {'ok  ' if condition else 'FAIL'} {text}")
    if not condition:
        raise SystemExit(1)


def run(stamped: bool) -> None:
    print(f"stamped_cmd_vel={stamped}")
    rclpy.init()
    bridge = SimBridge(
        parameter_overrides=[
            Parameter("robots", value=list(ROBOTS.values())),
            Parameter("start_nodes", value=["SW", "NW"]),
            Parameter("real_time_factor", value=2.0),
            Parameter("humans", value=False),
            Parameter("forklifts", value=False),
            Parameter("stamped_cmd_vel", value=stamped),
        ]
    )
    probe = Node("probe")
    last: dict[str, object] = {}
    frames: set[tuple[str, str]] = set()

    def keep(name: str):
        return lambda msg: last.__setitem__(name, msg)

    probe.create_subscription(Clock, "/clock", keep("clock"), 10)
    probe.create_subscription(OccupancyGrid, "/ground_truth_map", keep("map"), LATCHED)
    for ns in ROBOTS:
        probe.create_subscription(LaserScan, f"/{ns}/scan", keep(f"{ns}/scan"), qos_profile_sensor_data)
        probe.create_subscription(Odometry, f"/{ns}/odom", keep(f"{ns}/odom"), 10)
    on_tf = lambda msg: frames.update((t.header.frame_id, t.child_frame_id) for t in msg.transforms)  # noqa: E731
    probe.create_subscription(TFMessage, "/tf", on_tf, 100)
    probe.create_subscription(TFMessage, "/tf_static", on_tf, LATCHED)
    msg_type = TwistStamped if stamped else Twist
    cmd = probe.create_publisher(msg_type, "/amr_01/cmd_vel", 10)

    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    executor.add_node(probe)

    def sim_time() -> float:
        c = last["clock"].clock
        return c.sec + c.nanosec * 1e-9

    def spin(seconds: float, v: float | None = None) -> None:
        end = time.monotonic() + seconds
        next_cmd = 0.0
        while time.monotonic() < end:
            if v is not None and time.monotonic() >= next_cmd:
                twist = Twist()
                twist.linear.x = v
                cmd.publish(TwistStamped(twist=twist) if stamped else twist)
                next_cmd = time.monotonic() + 0.05
            executor.spin_once(timeout_sec=0.01)

    spin(2.0)
    check({"clock", "map"} <= last.keys(), "/clock and latched /ground_truth_map received")
    grid, truth = last["map"], default_layout().occupancy_grid(0.05)
    check(
        (grid.info.height, grid.info.width) == truth.shape,
        f"ground truth map {truth.shape[1]}x{truth.shape[0]} cells",
    )
    check(sum(1 for v in grid.data if v == 100) == int(truth.sum()), "same occupied cells as the layout")
    for ns in ROBOTS:
        scan, odom = last[f"{ns}/scan"], last[f"{ns}/odom"]
        n = len(scan.ranges)
        span = scan.angle_min + (n - 1) * scan.angle_increment
        check(
            n == 360 and math.isclose(span, scan.angle_max, abs_tol=1e-4),
            f"{ns}: 360 beams, consistent angles",
        )
        check(scan.header.frame_id == f"{ns}/laser", f"{ns}: scan frame")
        check(
            (odom.header.frame_id, odom.child_frame_id) == (f"{ns}/odom", f"{ns}/base_link"),
            f"{ns}: odom frames",
        )
        check(
            {(f"{ns}/odom", f"{ns}/base_link"), (f"{ns}/base_link", f"{ns}/laser")} <= frames,
            f"{ns}: TF chain",
        )

    x0, other0 = last["amr_01/odom"].pose.pose.position.x, last["crt_01/odom"].pose.pose.position.x
    check(abs(x0) < 1e-6, "odometry starts at zero")
    spin(2.0, v=0.5)
    x1 = last["amr_01/odom"].pose.pose.position.x
    check(x1 - x0 > 0.5, f"cmd_vel drives the robot ({x1 - x0:.2f} m)")
    check(abs(last["crt_01/odom"].pose.pose.position.x - other0) < 1e-6, "the other robot does not move")
    t0 = sim_time()
    spin(2.0)  # no more commands
    speed = last["amr_01/odom"].twist.twist.linear.x
    check(
        abs(speed) < 1e-6, f"watchdog stopped it within {sim_time() - t0:.1f} sim s (speed {speed:.2g} m/s)"
    )

    executor.shutdown()
    bridge.destroy_node()
    probe.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    run(stamped=True)
    run(stamped=False)
    print("smoke test passed")
