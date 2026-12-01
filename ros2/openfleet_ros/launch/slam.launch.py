"""Simulator bridge + slam_toolbox (online async) + scripted tour; saves the map and exits.

ros2 launch openfleet_ros slam.launch.py rtf:=3.0 map_path:=$PWD/maps/hall_1_slam_toolbox
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGUMENTS = [
    ("robot", "CRT-01", "robot that maps the hall"),
    ("seed", "1", "simulator random seed"),
    ("rtf", "3.0", "target real-time factor of the simulation"),
    ("humans", "true", "simulate pedestrians"),
    ("forklifts", "true", "simulate manual forklifts"),
    ("drive", "true", "run the scripted tour (false: drive it yourself through cmd_vel)"),
    ("save_map", "true", "save the map when the tour ends, then shut everything down"),
    ("map_path", os.path.join(os.getcwd(), "maps", "hall_1_slam_toolbox"), "saved map, no extension"),
    ("max_duration", "900.0", "tour time limit, seconds of simulated time"),
]


def setup(context):
    share = get_package_share_directory("openfleet_ros")
    robot = LaunchConfiguration("robot").perform(context)
    ns = robot.split(":")[0].lower().replace("-", "_")
    context.launch_configurations["ns"] = ns  # used by config/slam_toolbox.yaml
    map_path = LaunchConfiguration("map_path").perform(context)
    os.makedirs(os.path.dirname(map_path) or ".", exist_ok=True)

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
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py")
        ),
        launch_arguments={
            "use_sim_time": "true",
            "slam_params_file": os.path.join(share, "config", "slam_toolbox.yaml"),
        }.items(),
    )
    teleop = Node(
        package="openfleet_ros",
        executable="teleop_route",
        output="screen",
        parameters=[{"use_sim_time": True, "robot": robot, "max_duration": typed("max_duration", float)}],
        condition=IfCondition(LaunchConfiguration("drive")),
    )
    saver = ExecuteProcess(
        cmd=[
            "ros2", "run", "nav2_map_server", "map_saver_cli", "-f", map_path, "--fmt", "pgm",
            "--ros-args", "-p", "save_map_timeout:=20.0", "-p", "map_subscribe_transient_local:=true",
        ],
        output="screen",
    )  # fmt: skip

    def after_tour(event, context):
        if LaunchConfiguration("save_map").perform(context).lower() != "true":
            return []
        # Give slam_toolbox time to process the last scans and republish the map.
        return [LogInfo(msg=f"tour node exited ({event.returncode}); saving map"),
                TimerAction(period=8.0, actions=[saver])]  # fmt: skip

    def sim_exited(event, context):
        # Only a crash of the simulator should trigger this, not the normal shutdown.
        return [] if context.is_shutdown else [EmitEvent(event=Shutdown(reason="sim exited"))]

    return [
        bridge,
        slam,
        teleop,
        RegisterEventHandler(OnProcessExit(target_action=teleop, on_exit=after_tour)),
        RegisterEventHandler(
            OnProcessExit(target_action=saver, on_exit=[EmitEvent(event=Shutdown(reason="map saved"))])
        ),
        RegisterEventHandler(OnProcessExit(target_action=bridge, on_exit=sim_exited)),
    ]


def generate_launch_description():
    declared = [DeclareLaunchArgument(n, default_value=v, description=d) for n, v, d in ARGUMENTS]
    return LaunchDescription([*declared, OpaqueFunction(function=setup)])
