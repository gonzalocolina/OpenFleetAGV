"""Simulator bridge + Nav2 (AMCL, NavFn, regulated pure pursuit) driving to one goal.

Needs the map saved by slam.launch.py. Run from the ros2/ directory:

    ros2 launch openfleet_ros nav.launch.py goal_node:=A2E
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue

SERVERS = [
    ("nav2_map_server", "map_server"),
    ("nav2_amcl", "amcl"),
    ("nav2_planner", "planner_server"),
    ("nav2_controller", "controller_server"),
    ("nav2_behaviors", "behavior_server"),
    ("nav2_bt_navigator", "bt_navigator"),
]

ARGUMENTS = [
    ("robot", "CRT-01", "robot to navigate (a cart robot: footprint set in config/nav2.yaml)"),
    ("goal_node", "A2E", "route-graph node to drive to"),
    ("map", os.path.join(os.getcwd(), "maps", "hall_1_slam_toolbox.yaml"), "map_server YAML"),
    ("seed", "3", "simulator random seed"),
    ("rtf", "1.5", "target real-time factor of the simulation"),
    ("humans", "true", "simulate pedestrians"),
    ("forklifts", "true", "simulate manual forklifts"),
    ("output", "", "JSON file to append the result to"),
]


def setup(context):
    robot = LaunchConfiguration("robot").perform(context)
    ns = robot.split(":")[0].lower().replace("-", "_")
    context.launch_configurations["ns"] = ns  # used by config/nav2.yaml
    params = ParameterFile(
        os.path.join(get_package_share_directory("openfleet_ros"), "config", "nav2.yaml"), allow_substs=True
    )

    def typed(name, kind):
        return ParameterValue(LaunchConfiguration(name), value_type=kind)

    bridge = Node(
        package="openfleet_ros",
        executable="sim_bridge",
        output="screen",
        parameters=[
            {
                "robots": [robot],
                "start_nodes": ["SW"],
                "seed": typed("seed", int),
                "real_time_factor": typed("rtf", float),
                "humans": typed("humans", bool),
                "forklifts": typed("forklifts", bool),
                "map_anchor_robot": robot.split(":")[0],
            }
        ],
    )
    servers = [
        Node(
            package=package,
            executable=name,
            name=name,
            output="screen",
            parameters=[params],
            remappings=[("cmd_vel", f"/{ns}/cmd_vel")],
        )
        for package, name in SERVERS
    ]
    manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_navigation",
        output="screen",
        parameters=[{"use_sim_time": True, "autostart": True, "node_names": [n for _, n in SERVERS]}],
    )
    goal = Node(
        package="openfleet_ros",
        executable="nav_goal",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "robot": robot,
                "goal_node": LaunchConfiguration("goal_node"),
                "output": typed("output", str),
            }
        ],
    )
    done = RegisterEventHandler(
        OnProcessExit(target_action=goal, on_exit=[EmitEvent(event=Shutdown(reason="goal finished"))])
    )
    return [bridge, *servers, manager, goal, done]


def generate_launch_description():
    declared = [DeclareLaunchArgument(n, default_value=v, description=d) for n, v, d in ARGUMENTS]
    return LaunchDescription([*declared, OpaqueFunction(function=setup)])
