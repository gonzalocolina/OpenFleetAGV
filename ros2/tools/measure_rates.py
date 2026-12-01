#!/usr/bin/env python
"""Measure topic rates of a running simulation, per second of wall and of simulated time.

pixi run bash -c 'source install/setup.bash && python tools/measure_rates.py --ns crt_01'
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ns", default="crt_01")
    parser.add_argument("--window", type=float, default=20.0, help="seconds of wall time")
    parser.add_argument("--output", type=Path, default=ROOT / "results.json")
    args = parser.parse_args()

    rclpy.init()
    node = Node("measure_rates")
    count: dict[str, int] = {}
    sim = {"now": None}

    def counter(name: str):
        def callback(msg) -> None:
            count[name] = count.get(name, 0) + 1

        return callback

    def on_clock(msg: Clock) -> None:
        sim["now"] = msg.clock.sec + msg.clock.nanosec * 1e-9
        count["/clock"] = count.get("/clock", 0) + 1

    node.create_subscription(Clock, "/clock", on_clock, 100)
    node.create_subscription(
        LaserScan, f"/{args.ns}/scan", counter(f"/{args.ns}/scan"), qos_profile_sensor_data
    )
    node.create_subscription(Odometry, f"/{args.ns}/odom", counter(f"/{args.ns}/odom"), 100)

    def on_tf(msg: TFMessage) -> None:
        for t in msg.transforms:
            name = f"tf {t.header.frame_id} -> {t.child_frame_id}"
            count[name] = count.get(name, 0) + 1

    node.create_subscription(TFMessage, "/tf", on_tf, 100)

    def spin_for(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    spin_for(5.0)  # discovery
    if sim["now"] is None:
        raise SystemExit("no /clock received: is the simulation running?")
    count.clear()
    sim0, wall0 = sim["now"], time.monotonic()
    spin_for(args.window)
    sim_s, wall_s = sim["now"] - sim0, time.monotonic() - wall0
    result = {
        "window_wall_s": round(wall_s, 2),
        "window_sim_s": round(sim_s, 2),
        "real_time_factor": round(sim_s / wall_s, 2),
        "hz": {
            name: {"per_sim_s": round(n / sim_s, 2), "per_wall_s": round(n / wall_s, 2)}
            for name, n in sorted(count.items())
        },
    }
    previous = json.loads(args.output.read_text()) if args.output.exists() else {}
    previous["topic_rates"] = result
    args.output.write_text(json.dumps(previous, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
