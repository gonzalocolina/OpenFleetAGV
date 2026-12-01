"""Naming and message conversion helpers shared by the nodes."""

from __future__ import annotations

import math

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Quaternion

WORLD_FRAME = "world"  # the simulator's layout frame (ground truth only)


def namespace_of(robot_id: str) -> str:
    """ROS names cannot contain '-': "AMR-01" -> "amr_01"."""
    return robot_id.lower().replace("-", "_")


def parse_robot(spec: str) -> tuple[str, str]:
    """ "AMR-01" or "R1:cart" -> (robot id, kind). Without a suffix, CRT-* are carts."""
    rid, _, kind = spec.partition(":")
    kind = kind or ("cart" if rid.upper().startswith("CRT") else "pallet")
    if kind not in ("pallet", "cart"):
        raise ValueError(f"unknown robot kind {kind!r} in {spec!r}")
    return rid, kind


def quaternion_from_yaw(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2.0), w=math.cos(yaw / 2.0))


def yaw_from_quaternion(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def time_msg(nanoseconds: int) -> Time:
    sec, nanosec = divmod(int(nanoseconds), 1_000_000_000)
    return Time(sec=sec, nanosec=nanosec)
