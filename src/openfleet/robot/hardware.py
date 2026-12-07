"""Hardware port: the only door between the onboard software and the world.

On a real robot this is the motor controller, the safety scanners, the camera
driver and the lift actuator. `SimHardware` is that port backed by the simulator,
and it only calls methods on `World` — it does not read poses, loads or charger
contacts off the simulation objects.

`RemoteHardware` (in `hwlink`) is the same port on the other side of a message
bus, which is how the demo runs the onboard software in its own process.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from openfleet.common.geometry import Pose2D

if TYPE_CHECKING:
    from openfleet.common.specs import RobotSpec
    from openfleet.sim.world import World


class Hardware(Protocol):
    spec: RobotSpec

    def scan(self) -> tuple[np.ndarray, np.ndarray]: ...
    def odom(self) -> Pose2D: ...
    def velocity(self) -> tuple[float, float]: ...
    def telemetry(self) -> dict: ...
    def failed(self) -> bool: ...
    def camera(self): ...
    def set_cmd(self, v: float, w: float) -> None: ...
    def lift(self) -> tuple[bool, str]: ...
    def lower(self) -> tuple[bool, str]: ...
    def set_docking_target_hint(self, load_id: str | None) -> None: ...
    def set_charging(self, on: bool) -> bool: ...
    def has_load(self) -> str | None: ...
    def load_near(self, x: float, y: float) -> str | None: ...


class SimHardware:
    """In-process port. Used by headless runs and by the hardware service."""

    def __init__(self, world: World, robot_id: str) -> None:
        self.world, self.id = world, robot_id
        self.spec = world.robot_spec(robot_id)
        self._camera = None
        self._camera_failed = False

    def scan(self) -> tuple[np.ndarray, np.ndarray]:
        return self.world.lidar_scan(self.id)

    def odom(self) -> Pose2D:
        return self.world.odometry(self.id)

    def velocity(self) -> tuple[float, float]:
        return self.world.robot_velocity(self.id)

    def telemetry(self) -> dict:
        return self.world.robot_telemetry(self.id)

    def failed(self) -> bool:
        return self.world.robot_failed(self.id)

    def camera(self):
        """Object with `capture() -> (image, gt)`, or None if vision is not installed."""
        if self._camera is None and not self._camera_failed:
            try:
                from openfleet.vision.camera import RobotCamera

                self._camera = RobotCamera(self.world, self.id)
            except Exception:  # vision module optional
                self._camera_failed = True
        return self._camera

    def set_cmd(self, v: float, w: float, stamp: float | None = None) -> None:
        self.world.set_cmd(self.id, v, w, stamp)

    def lift(self) -> tuple[bool, str]:
        return self.world.try_pick(self.id)

    def lower(self) -> tuple[bool, str]:
        return self.world.try_drop(self.id)

    def set_docking_target_hint(self, load_id: str | None) -> None:
        self.world.set_docking_target(self.id, load_id)

    def set_charging(self, on: bool) -> bool:
        return self.world.try_set_charging(self.id, on)

    def has_load(self) -> str | None:
        return self.world.robot_load(self.id)

    def load_near(self, x: float, y: float) -> str | None:
        return self.world.load_near(x, y)
