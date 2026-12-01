"""Run an OpenFleetAGV `World` and expose it over ROS 2, playing the role Gazebo would.

The node is the time source: it steps the physics on a wall (steady) timer and
publishes `/clock`, so every consumer must run with `use_sim_time:=true`. Setting
`real_time_factor` above 1 runs the simulation faster than real time.

Per robot, under the namespace derived from its id (AMR-01 -> /amr_01):
  scan               sensor_msgs/LaserScan   frame <ns>/laser
  odom               nav_msgs/Odometry       <ns>/odom -> <ns>/base_link (starts at zero)
  cmd_vel            geometry_msgs/TwistStamped (or Twist), subscribed
  ground_truth_pose  geometry_msgs/PoseStamped in `world` (evaluation / scripted driving only)
Global: /clock, /tf, /tf_static, /ground_truth_map.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.sim.world import World
from openfleet.world.layout import default_layout
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from openfleet_ros.common import (
    WORLD_FRAME,
    namespace_of,
    parse_robot,
    quaternion_from_yaw,
    time_msg,
)

LATCHED = QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)


def transform(stamp, parent: str, child: str, pose: Pose2D, z: float = 0.0) -> TransformStamped:
    t = TransformStamped()
    t.header.stamp = stamp
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x = float(pose.x)
    t.transform.translation.y = float(pose.y)
    t.transform.translation.z = float(z)
    t.transform.rotation = quaternion_from_yaw(pose.theta)
    return t


class RobotIO:
    """ROS interfaces and bookkeeping of one simulated robot."""

    def __init__(self, node: SimBridge, rid: str) -> None:
        self.rid = rid
        self.ns = namespace_of(rid)
        self.odom_frame = f"{self.ns}/odom"
        self.base_frame = f"{self.ns}/base_link"
        self.laser_frame = f"{self.ns}/laser"
        self.start = node.world.robots[rid].pose  # true start pose, in `world`
        self.odom_start = node.world.odometry(rid)
        self.last_odom = Pose2D()
        self.last_odom_ns = 0
        self.last_cmd_ns: int | None = None
        self.scan_pub = node.create_publisher(LaserScan, f"/{self.ns}/scan", qos_profile_sensor_data)
        self.odom_pub = node.create_publisher(Odometry, f"/{self.ns}/odom", 10)
        self.truth_pub = (
            node.create_publisher(PoseStamped, f"/{self.ns}/ground_truth_pose", 10)
            if node.publish_ground_truth
            else None
        )
        msg_type = TwistStamped if node.stamped_cmd_vel else Twist
        self.cmd_sub = node.create_subscription(
            msg_type, f"/{self.ns}/cmd_vel", lambda m, io=self: node.on_cmd(io, m), 10
        )


class SimBridge(Node):
    def __init__(self, **node_options) -> None:
        super().__init__("sim_bridge", **node_options)
        self.declare_parameter("robots", ["CRT-01"])
        self.declare_parameter("start_nodes", ["SW"])
        self.declare_parameter("seed", 1)
        self.declare_parameter("physics_rate", 20.0)  # Hz of simulated time
        self.declare_parameter("scan_rate", 10.0)
        self.declare_parameter("odom_rate", 20.0)
        self.declare_parameter("real_time_factor", 1.0)
        self.declare_parameter("humans", True)
        self.declare_parameter("forklifts", True)
        self.declare_parameter("n_humans", 8)
        self.declare_parameter("n_forklifts", 2)
        self.declare_parameter("publish_ground_truth", True)
        self.declare_parameter("map_anchor_robot", "")  # publish static world -> map at its start pose
        self.declare_parameter("stamped_cmd_vel", True)
        self.declare_parameter("cmd_timeout", 0.5)  # s of simulated time
        self.declare_parameter("map_resolution", 0.05)

        param = lambda name: self.get_parameter(name).value  # noqa: E731
        self.publish_ground_truth = bool(param("publish_ground_truth"))
        self.stamped_cmd_vel = bool(param("stamped_cmd_vel"))
        self.cmd_timeout_ns = int(param("cmd_timeout") * 1e9)

        physics_rate = float(param("physics_rate"))
        rtf = float(param("real_time_factor"))
        if physics_rate <= 0 or rtf <= 0:
            raise ValueError("physics_rate and real_time_factor must be positive")
        self.dt = 1.0 / physics_rate
        self.dt_ns = int(round(1e9 / physics_rate))
        self.scan_every = max(1, int(round(physics_rate / float(param("scan_rate")))))
        self.odom_every = max(1, int(round(physics_rate / float(param("odom_rate")))))

        self.layout = default_layout()
        fleet = [parse_robot(s) for s in param("robots")]
        start_nodes = [n for n in param("start_nodes") if n] or None
        self.world = World(
            self.layout,
            fleet,
            seed=int(param("seed")),
            n_humans=int(param("n_humans")) if param("humans") else 0,
            n_forklifts=int(param("n_forklifts")) if param("forklifts") else 0,
            start_nodes=start_nodes,
        )

        self.clock_pub = self.create_publisher(ClockMsg, "/clock", 10)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.robots = [RobotIO(self, rid) for rid, _ in fleet]

        static = [
            transform(
                time_msg(0),
                io.base_frame,
                io.laser_frame,
                Pose2D(),
                self.world.robots[io.rid].spec.lidar_height,
            )
            for io in self.robots
        ]
        anchor = str(param("map_anchor_robot"))
        if anchor:
            io = next(io for io in self.robots if io.rid == anchor)
            static.append(transform(time_msg(0), WORLD_FRAME, "map", io.start))
        self.static_tf.sendTransform(static)

        self.map_pub = self.create_publisher(OccupancyGrid, "/ground_truth_map", LATCHED)
        self.publish_map(float(param("map_resolution")))

        self.steps = 0
        self.wall_start = time.monotonic()
        # A steady-clock timer: this node produces sim time, it must not wait for it.
        self.timer = self.create_timer(
            self.dt / rtf, self.step, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )
        self.report = self.create_timer(30.0, self.report_rtf, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(
            f"simulating {[r.rid for r in self.robots]} at {physics_rate:g} Hz, "
            f"target real-time factor {rtf:g}, {len(self.world.humans)} people, "
            f"{len(self.world.forklifts)} forklifts"
        )

    # ------------------------------------------------------------------ inputs
    def on_cmd(self, io: RobotIO, msg: Twist | TwistStamped) -> None:
        twist = msg.twist if self.stamped_cmd_vel else msg
        self.world.set_cmd(io.rid, twist.linear.x, twist.angular.z)
        io.last_cmd_ns = self.steps * self.dt_ns

    # ------------------------------------------------------------------ outputs
    def publish_map(self, resolution: float) -> None:
        grid = self.layout.occupancy_grid(resolution)
        msg = OccupancyGrid()
        msg.header.frame_id = WORLD_FRAME
        msg.info.resolution = resolution
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.orientation.w = 1.0
        msg.data = (grid.astype(np.int8) * 100).ravel().tolist()
        self.map_pub.publish(msg)

    def step(self) -> None:
        now_ns = self.steps * self.dt_ns
        for io in self.robots:
            if io.last_cmd_ns is not None and now_ns - io.last_cmd_ns > self.cmd_timeout_ns:
                self.world.set_cmd(io.rid, 0.0, 0.0)  # command watchdog, as in a base controller
                io.last_cmd_ns = None
        self.world.step(self.dt)
        self.steps += 1
        now_ns = self.steps * self.dt_ns
        stamp = time_msg(now_ns)
        self.clock_pub.publish(ClockMsg(clock=stamp))
        # TF first, so that the transform of a scan is available when the scan arrives.
        if self.steps % self.odom_every == 0:
            for io in self.robots:
                self.publish_odometry(io, stamp, now_ns)
        if self.steps % self.scan_every == 0:
            for io in self.robots:
                self.publish_scan(io, stamp)

    def publish_odometry(self, io: RobotIO, stamp, now_ns: int) -> None:
        # Like a real encoder-based odometry, the odom frame starts at the robot's initial pose.
        pose = self.world.odometry(io.rid).relative_to(io.odom_start)
        dt = (now_ns - io.last_odom_ns) * 1e-9
        delta = pose.relative_to(io.last_odom)
        io.last_odom, io.last_odom_ns = pose, now_ns
        self.tf.sendTransform(transform(stamp, io.odom_frame, io.base_frame, pose))

        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = io.odom_frame
        msg.child_frame_id = io.base_frame
        msg.pose.pose.position.x = float(pose.x)
        msg.pose.pose.position.y = float(pose.y)
        msg.pose.pose.orientation = quaternion_from_yaw(pose.theta)
        msg.twist.twist.linear.x = float(delta.x / dt)
        msg.twist.twist.angular.z = float(wrap_angle(delta.theta) / dt)
        io.odom_pub.publish(msg)

        if io.truth_pub is not None:
            truth = self.world.robots[io.rid].pose
            p = PoseStamped()
            p.header.stamp = stamp
            p.header.frame_id = WORLD_FRAME
            p.pose.position.x = float(truth.x)
            p.pose.position.y = float(truth.y)
            p.pose.orientation = quaternion_from_yaw(truth.theta)
            io.truth_pub.publish(p)

    def publish_scan(self, io: RobotIO, stamp) -> None:
        angles, ranges = self.world.lidar_scan(io.rid)
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = io.laser_frame
        msg.angle_min = float(angles[0])
        msg.angle_max = float(angles[-1])
        msg.angle_increment = float(angles[1] - angles[0])
        msg.scan_time = self.scan_every * self.dt
        msg.range_min = 0.05
        msg.range_max = float(self.world.LIDAR_RANGE)
        msg.ranges = ranges.astype(np.float32).tolist()  # +inf = no return (REP 117)
        io.scan_pub.publish(msg)

    def report_rtf(self) -> None:
        wall = time.monotonic() - self.wall_start
        sim = self.steps * self.dt
        self.get_logger().info(
            f"sim time {sim:.0f} s, mean real-time factor {sim / wall:.2f}, "
            f"collisions {self.world.collisions}"
        )


def main(args: list[str] | None = None) -> None:
    try:
        with rclpy.init(args=args):
            rclpy.spin(SimBridge())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
