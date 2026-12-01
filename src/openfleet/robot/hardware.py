"""Hardware abstraction: the only door between the onboard software and the world.

On a real robot this would be the motor controller, the safety scanners, the
camera driver and the lift actuator. Here it is backed by the simulator. The
onboard stack never reads ground truth through this interface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openfleet.common.geometry import Pose2D

if TYPE_CHECKING:
    from openfleet.sim.world import World


class SimHardware:
    def __init__(self, world: World, robot_id: str) -> None:
        self.world, self.id = world, robot_id
        self.spec = world.robots[robot_id].spec
        self._camera = None
        self._camera_failed = False

    # sensors -----------------------------------------------------------------
    def scan(self) -> tuple[np.ndarray, np.ndarray]:
        return self.world.lidar_scan(self.id)

    def odom(self) -> Pose2D:
        return self.world.odometry(self.id)

    def velocity(self) -> tuple[float, float]:
        r = self.world.robots[self.id]
        return r.v, r.w

    def telemetry(self) -> dict:
        return dict(self.world.robots[self.id].telemetry)

    def failed(self) -> bool:
        return self.world.robots[self.id].failed

    def camera(self):
        """Return an object with `capture() -> (image, gt)` or None if vision is unavailable."""
        if self._camera is None and not self._camera_failed:
            try:
                from openfleet.vision.camera import RobotCamera

                self._camera = RobotCamera(self.world, self.id)
            except Exception:  # vision module optional
                self._camera_failed = True
        return self._camera

    # actuators ---------------------------------------------------------------
    def set_cmd(self, v: float, w: float) -> None:
        self.world.set_cmd(self.id, v, w)

    def lift(self) -> tuple[bool, str]:
        return self.world.try_pick(self.id)

    def lower(self) -> tuple[bool, str]:
        return self.world.try_drop(self.id)

    def set_docking_target_hint(self, load_id: str | None) -> None:
        """Tells the physics which load the forks are meant to enter (enables fork-impact checks)."""
        self.world.robots[self.id].docking_target = load_id

    def set_charging(self, on: bool) -> bool:
        r = self.world.robots[self.id]
        if on:
            # contacts close only if the robot is actually docked at a charger
            for st in self.world.layout.stations.values():
                if st.kind == "charger" and st.load_pose:
                    front = r.pose.compose(Pose2D(r.spec.length / 2, 0, 0))
                    if np.hypot(front.x - st.load_pose[0], front.y - st.load_pose[1]) < 0.35:
                        r.charging = True
                        return True
            r.charging = False
            return False
        r.charging = False
        return True

    def has_load(self) -> str | None:
        return self.world.robots[self.id].load_id

    def load_near(self, x: float, y: float) -> str | None:
        """Simulates the load sensor / RFID reader that identifies a load in front of the forks."""
        for ld in self.world.loads.values():
            if ld.carried_by is None and np.hypot(ld.pose.x - x, ld.pose.y - y) < 0.6:
                return ld.id
        return None
