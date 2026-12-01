"""Send one Nav2 `NavigateToPose` goal and report how close the robot really got.

The goal is a node of the route graph. It is converted to the map frame using the
known start pose of the mapping run; the final error is measured with ground truth.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ManageLifecycleNodes
from openfleet.common.geometry import Pose2D
from openfleet.world.layout import default_layout
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from openfleet_ros.common import namespace_of, parse_robot, quaternion_from_yaw


class NavGoal(Node):
    def __init__(self) -> None:
        super().__init__("nav_goal")
        self.declare_parameter("robot", "CRT-01")
        self.declare_parameter("start_node", "SW")
        self.declare_parameter("goal_node", "A2E")
        self.declare_parameter("output", "")
        rid, _ = parse_robot(self.get_parameter("robot").value)
        graph = default_layout().graph
        self.start = Pose2D(*graph.nodes[self.get_parameter("start_node").value], 0.0)
        self.goal_node = self.get_parameter("goal_node").value
        self.goal = Pose2D(*graph.nodes[self.goal_node], 0.0)
        self.truth: Pose2D | None = None
        self.travelled = 0.0
        self.recoveries = 0
        self.create_subscription(PoseStamped, f"/{namespace_of(rid)}/ground_truth_pose", self.on_truth, 10)
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")

    def on_truth(self, msg: PoseStamped) -> None:
        pose = Pose2D(msg.pose.position.x, msg.pose.position.y, 0.0)
        if self.truth is not None:
            self.travelled += pose.distance_to(self.truth)
        self.truth = pose

    def shutdown_stack(self) -> None:
        """Deactivate the Nav2 servers while sim time still runs, so that they exit cleanly."""
        client = self.create_client(ManageLifecycleNodes, "/lifecycle_manager_navigation/manage_nodes")
        if client.wait_for_service(timeout_sec=5.0):
            request = ManageLifecycleNodes.Request(command=ManageLifecycleNodes.Request.SHUTDOWN)
            rclpy.spin_until_future_complete(self, client.call_async(request), timeout_sec=20.0)

    def sim_time(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def run(self) -> dict:
        self.client.wait_for_server()
        in_map = self.goal.relative_to(self.start)
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(in_map.x), float(in_map.y)
        goal.pose.pose.orientation = quaternion_from_yaw(in_map.theta)

        def on_feedback(message) -> None:
            self.recoveries = message.feedback.number_of_recoveries

        handle = None
        while handle is None or not handle.accepted:  # rejected until bt_navigator is active
            future = self.client.send_goal_async(goal, feedback_callback=on_feedback)
            rclpy.spin_until_future_complete(self, future)
            handle = future.result()
            if not handle.accepted:
                rclpy.spin_once(self, timeout_sec=1.0)
        started = self.sim_time()
        self.get_logger().info(f"goal {self.goal_node} accepted")
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result, timeout_sec=600.0)
        status = result.result().status if result.done() else None
        return {
            "goal_node": self.goal_node,
            "succeeded": status == GoalStatus.STATUS_SUCCEEDED,
            "sim_time_s": round(self.sim_time() - started, 1),
            "distance_driven_m": round(self.travelled, 2),
            "recoveries": self.recoveries,
            "true_position_error_m": round(self.truth.distance_to(self.goal), 3)
            if self.truth is not None
            else math.nan,
        }


def main(args: list[str] | None = None) -> None:
    succeeded = False
    try:
        with rclpy.init(args=args):
            node = NavGoal()
            report = node.run()
            succeeded = report["succeeded"]
            node.get_logger().info(f"RESULT {json.dumps(report)}")
            output = node.get_parameter("output").value
            if output:
                path = Path(output)
                data = json.loads(path.read_text()) if path.exists() else {}
                data.setdefault("nav2_goals", []).append(report)
                path.write_text(json.dumps(data, indent=2) + "\n")
            node.shutdown_stack()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    sys.exit(0 if succeeded else 1)


if __name__ == "__main__":
    main()
