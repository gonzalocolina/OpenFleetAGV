"""Drive one robot along a tour of the hall, standing in for an operator with a joystick.

Pure pursuit on the lanes of the route graph using the **ground-truth** pose (the
operator can see where the robot is; SLAM never receives it). The lidar scan is only
used to stop in front of people and forklifts, back off and take another lane.
Exits when the tour is finished or after `max_duration` simulated seconds.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from openfleet.common.geometry import wrap_angle
from openfleet.common.specs import SPECS
from openfleet.world.layout import default_layout
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from openfleet_ros.common import namespace_of, parse_robot, yaw_from_quaternion

# Perimeter, the three rack aisles, the cross aisle, and back to the start to close the loop.
DEFAULT_TOUR = [
    "SW", "SL", "NL", "NK2", "NW", "A3W", "A3E", "A2E", "A2W", "A1W", "A1E", "SE", "SC", "NC", "NW", "SW",
]  # fmt: skip

LOOKAHEAD = 0.9
STOP_GAP, SLOW_GAP = 0.6, 2.0  # m of free space ahead of the footprint
BLOCKED_PATIENCE, BACKOFF_TIME = 6.0, 3.0  # s of simulated time


class TeleopRoute(Node):
    def __init__(self) -> None:
        super().__init__("teleop_route")
        self.declare_parameter("robot", "CRT-01")
        self.declare_parameter("tour", DEFAULT_TOUR)
        self.declare_parameter("max_speed", 0.9)
        self.declare_parameter("max_duration", 900.0)
        self.declare_parameter("stamped_cmd_vel", True)
        param = lambda name: self.get_parameter(name).value  # noqa: E731

        rid, kind = parse_robot(param("robot"))
        self.spec = SPECS[kind]
        ns = namespace_of(rid)
        self.stamped = bool(param("stamped_cmd_vel"))
        self.max_speed = float(param("max_speed"))
        self.max_duration = float(param("max_duration"))
        self.graph = default_layout().graph
        self.tour = list(param("tour"))
        unknown = [n for n in self.tour if n not in self.graph.nodes]
        if unknown:
            raise ValueError(f"unknown route-graph nodes: {unknown}")

        self.previous = self.tour[0]  # last node reached
        self.goal_index = 1
        self.path: list[str] = []
        self.ranges = np.zeros(0)
        self.angles = np.zeros(0)
        self.t0: float | None = None
        self.last_t = 0.0
        self.blocked_time = 0.0
        self.backoff_left = 0.0
        self.backoffs = 0
        self.travelled = 0.0
        self.last_xy: tuple[float, float] | None = None
        self.stuck_ref: tuple[float, float, float, float] | None = None  # t, x, y, yaw
        self.done = False
        self.success = False

        msg_type = TwistStamped if self.stamped else Twist
        self.cmd_pub = self.create_publisher(msg_type, f"/{ns}/cmd_vel", 10)
        self.create_subscription(LaserScan, f"/{ns}/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, f"/{ns}/ground_truth_pose", self.on_pose, 10)
        self.get_logger().info(f"driving {rid} over {len(self.tour)} tour waypoints")

    def command(self, v: float, w: float) -> None:
        twist = Twist()
        twist.linear.x, twist.angular.z = float(v), float(w)
        if self.stamped:
            msg = TwistStamped(twist=twist)
            msg.header.stamp = self.get_clock().now().to_msg()
            self.cmd_pub.publish(msg)
        else:
            self.cmd_pub.publish(twist)

    def on_scan(self, msg: LaserScan) -> None:
        self.ranges = np.asarray(msg.ranges, dtype=float)
        self.angles = msg.angle_min + np.arange(len(self.ranges)) * msg.angle_increment

    def free_gap(self, direction: int) -> float:
        """Free distance beyond the footprint, ahead (+1) or behind (-1), from the scan."""
        ok = np.isfinite(self.ranges)
        x = direction * self.ranges[ok] * np.cos(self.angles[ok])
        y = self.ranges[ok] * np.sin(self.angles[ok])
        corridor = (x > 0) & (np.abs(y) < self.spec.width / 2 + 0.12)
        if not corridor.any():
            return math.inf
        return float(x[corridor].min()) - self.spec.length / 2

    def finish(self, success: bool, reason: str) -> None:
        self.command(0.0, 0.0)
        self.done, self.success = True, success
        elapsed = self.last_t - (self.t0 or self.last_t)
        self.get_logger().info(f"{reason}: {self.travelled:.1f} m in {elapsed:.0f} s of simulated time")

    def turn_back(self) -> None:
        """Abandon the blocked lane: return to the last node and plan around the blocked one."""
        ahead = self.path[0] if self.path else None
        goal = self.tour[self.goal_index]
        detour = self.graph.shortest_path(self.previous, goal, blocked={ahead} - {None, goal})
        if detour is None or (len(detour) > 1 and detour[1] == ahead):
            self.goal_index = min(self.goal_index + 1, len(self.tour) - 1)
            detour = self.graph.shortest_path(self.previous, self.tour[self.goal_index])
        self.path = detour
        self.get_logger().warning(f"lane towards {ahead} blocked, rerouting via {self.path[:4]}")

    def on_pose(self, msg: PoseStamped) -> None:
        if self.done:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.t0 is None:
            self.t0, self.last_t = t, t
        dt, self.last_t = max(0.0, t - self.last_t), t
        x, y = msg.pose.position.x, msg.pose.position.y
        yaw = yaw_from_quaternion(msg.pose.orientation)
        if self.last_xy is not None:
            self.travelled += math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.last_xy = (x, y)
        if t - self.t0 > self.max_duration:
            self.finish(False, "time limit reached before the end of the tour")
            return
        if not len(self.ranges):
            return

        if self.backoff_left > 0.0:
            self.backoff_left -= dt
            self.command(-0.25 if self.free_gap(-1) > 0.3 else 0.0, 0.0)
            if self.backoff_left <= 0.0:
                self.backoffs += 1
                if self.backoffs >= 2:
                    self.backoffs = 0
                    self.turn_back()
            return

        while not self.path:
            if self.previous == self.tour[self.goal_index]:
                self.goal_index += 1
                if self.goal_index >= len(self.tour):
                    self.finish(True, "tour completed")
                    return
            route = self.graph.shortest_path(self.previous, self.tour[self.goal_index])
            self.path = route[1:]

        a = np.array(self.graph.nodes[self.previous])
        b = np.array(self.graph.nodes[self.path[0]])
        pos = np.array([x, y])
        length = float(np.linalg.norm(b - a))
        to_node = float(np.linalg.norm(b - pos))
        u = (b - a) / length if length > 0.1 else np.zeros(2)
        along = float((pos - a) @ u)
        if to_node < 0.3 or (length > 0.1 and along > length - 0.2 and to_node < 1.3):
            reached = self.path.pop(0)
            if reached != self.previous:
                self.backoffs = 0
            self.previous = reached
            return
        target = a + u * min(max(along, 0.0) + LOOKAHEAD, length) if length > 0.1 else b
        error = float(wrap_angle(math.atan2(target[1] - y, target[0] - x) - yaw))

        gap = self.free_gap(1)
        turning = abs(error) > 0.45
        # Pushing against something the lidar corridor does not see (side contact): no motion at all.
        if self.stuck_ref is None or math.hypot(x - self.stuck_ref[1], y - self.stuck_ref[2]) > 0.1 \
                or abs(wrap_angle(yaw - self.stuck_ref[3])) > 0.2:  # fmt: skip
            self.stuck_ref = (t, x, y, yaw)
        blocked = not turning and gap < STOP_GAP
        self.blocked_time = self.blocked_time + dt if blocked else 0.0
        if self.blocked_time > BLOCKED_PATIENCE or t - self.stuck_ref[0] > 2 * BLOCKED_PATIENCE:
            self.blocked_time, self.stuck_ref = 0.0, None
            self.backoff_left = BACKOFF_TIME
            return
        if turning:
            self.command(0.0, float(np.clip(1.8 * error, -0.8, 0.8)))
            return
        if blocked:
            self.command(0.0, 0.0)
            return
        v = min(self.max_speed, 0.25 + 0.8 * to_node) * max(0.3, 1.0 - 1.5 * abs(error))
        v *= float(np.clip((gap - STOP_GAP) / (SLOW_GAP - STOP_GAP), 0.25, 1.0))
        w = float(np.clip(2.0 * max(v, 0.3) * math.sin(error) / LOOKAHEAD, -0.9, 0.9))
        self.command(v, w)


def main(args: list[str] | None = None) -> None:
    success = False
    try:
        with rclpy.init(args=args):
            node = TeleopRoute()
            while rclpy.ok() and not node.done:
                rclpy.spin_once(node, timeout_sec=0.5)
            success = node.success
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
