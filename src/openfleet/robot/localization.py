"""Localisation front-end used by the robot agent.

Uses the lidar Monte-Carlo localiser from `openfleet.robot.slam` on the map built
during commissioning (`maps/<mapId>.yaml`, e.g. `maps/hall_1.yaml`). If the map or the SLAM
package is not available, falls back to pure wheel odometry (drifts — only for debugging).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from openfleet.common.geometry import Pose2D

MAP_DIR = Path(__file__).resolve().parents[3] / "maps"


class OdometryOnly:
    name = "odometry"

    def __init__(self, initial_pose: Pose2D) -> None:
        self.pose = initial_pose
        self._odom0: Pose2D | None = None
        self._pose0 = initial_pose

    def update(self, odom: Pose2D, angles: np.ndarray, ranges: np.ndarray, t: float):
        if self._odom0 is None:
            self._odom0 = odom
        self.pose = self._pose0.compose(odom.relative_to(self._odom0))
        return self.pose, np.diag([0.01, 0.01, 0.001]), 0.5

    def reset(self, pose: Pose2D) -> None:
        self._pose0, self._odom0, self.pose = pose, None, pose


_MAP_CACHE: dict[str, object] = {}


def load_shared_map(name: str = "hall_1"):
    if name not in _MAP_CACHE:
        from openfleet.robot.slam.map_io import load_map

        _MAP_CACHE[name] = load_map(MAP_DIR / f"{name}.yaml")
    return _MAP_CACHE[name]


def make_localizer(initial_pose: Pose2D, seed: int = 0, map_name: str = "hall_1"):
    try:
        from openfleet.robot.slam.localization import Localizer

        grid = load_shared_map(map_name)
        loc = Localizer(grid, initial_pose=initial_pose, seed=seed)
        loc.name = "mcl"
        return loc
    except Exception:
        return OdometryOnly(initial_pose)
