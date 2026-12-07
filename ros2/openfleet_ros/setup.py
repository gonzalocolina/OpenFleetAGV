from glob import glob

from setuptools import setup

PACKAGE = "openfleet_ros"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
        (f"share/{PACKAGE}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Gonzalo Colina",
    maintainer_email="noreply@example.com",
    description="Experimental ROS 2 bridge from the OpenFleetAGV warehouse simulator: LaserScan, odometry, TF and cmd_vel for slam_toolbox and Nav2.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sim_bridge = openfleet_ros.sim_bridge:main",
            "teleop_route = openfleet_ros.teleop_route:main",
            "nav_goal = openfleet_ros.nav_goal:main",
        ],
    },
)
