"""Vision-guided docking to pallets / carts, plus blind docking for drops and chargers.

The docking manoeuvre runs in the *odometry* frame: odometry is smooth and very
accurate over the last two metres, whereas the map-based localisation can jump
by a few centimetres between updates. The camera measures the load pose
relative to the robot; that measurement is anchored into the odometry frame
and refined while the robot approaches (visual servoing), until the load is too
close for the camera. The final insertion is a straight line along the load axis.

Phases: PERCEIVE → APPROACH (line following, re-measuring) → INSERT → LIFT/LOWER → RETREAT
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from openfleet.common.geometry import Pose2D, wrap_angle


@dataclass
class DockingResult:
    ok: bool
    message: str
    vision_used: bool = False
    measurements: int = 0
    lateral_error_est: float = 0.0


@dataclass
class DockingTask:
    kind: str  # pick | drop | charge
    load_kind: str  # pallet | cart | none
    nominal_target: Pose2D  # map frame: pose the robot origin must reach (final)
    pre_pose_map: Pose2D  # map pose at the start (localisation estimate)
    use_vision: bool = True
    phase: str = "PERCEIVE"
    target_odom: Pose2D | None = None
    start_odom: Pose2D | None = None
    t_phase: float = 0.0
    measurements: list[Pose2D] = field(default_factory=list)
    weights: list[tuple[float, float]] = field(default_factory=list)
    nominal_odom: Pose2D | None = None
    vision_used: bool = False
    result: DockingResult | None = None
    lift_done: bool = False
    retreat_dist: float = 0.0


class DockingController:
    APPROACH_SPEED = 0.25
    INSERT_SPEED = 0.12
    STANDOFF = 0.35  # extra straight run before insertion starts (m)
    CAMERA_MIN_RANGE = 0.9  # below this distance to the load face, stop re-measuring (m)

    def __init__(self, spec) -> None:
        self.spec = spec

    # --------------------------------------------------------------- helpers
    NOMINAL_YAW_SIGMA = math.radians(3.0)  # manual placement error of loads at stations

    def final_pose_from_face(self, face: Pose2D, load_len: float) -> Pose2D:
        """Robot target from the entry-face centre (theta = insertion direction)."""
        d = load_len / 2 - self.spec.load_offset
        return Pose2D(face.x + d * math.cos(face.theta), face.y + d * math.sin(face.theta), face.theta)

    def start(self, task: DockingTask, odom: Pose2D, t: float) -> None:
        task.start_odom = odom
        # nominal target expressed in odometry frame through the current localisation estimate
        rel = task.nominal_target.relative_to(task.pre_pose_map)
        task.target_odom = odom.compose(rel)
        task.nominal_odom = task.target_odom
        task.t_phase = t
        task.phase = "PERCEIVE" if (task.use_vision and task.kind == "pick") else "APPROACH"

    def add_measurement(self, task: DockingTask, load_pose_robot: Pose2D, odom: Pose2D) -> None:
        """Fuse a camera measurement of the load (centre pose in the robot frame).

        The entry-face centre is what the camera measures best (sub-centimetre at 1-2 m), the
        yaw much less so; the yaw is therefore an inverse-variance blend of all measurements
        and the nominal station heading, and nearer measurements weigh more.
        """
        load_len = 1.2 if task.load_kind == "pallet" else 1.0
        load = odom.compose(load_pose_robot)
        th = load.theta
        if abs(wrap_angle(th - odom.theta)) > math.pi / 2:
            th = wrap_angle(th + math.pi)  # loads can be entered from either end
        face = Pose2D(load.x - load_len / 2 * math.cos(th), load.y - load_len / 2 * math.sin(th), th)
        if (
            task.nominal_odom is not None
            and self.final_pose_from_face(face, load_len).distance_to(task.nominal_odom) > 0.8
        ):
            return  # implausible: probably another object
        rng = max(math.hypot(load_pose_robot.x, load_pose_robot.y) - load_len / 2, 0.3)
        sigma_xy = 0.004 + 0.01 * rng**2
        sigma_yaw = math.radians(1.0 + 1.2 * rng)
        task.measurements.append(face)
        task.weights.append((1 / sigma_xy**2, 1 / sigma_yaw**2))
        task.measurements, task.weights = task.measurements[-6:], task.weights[-6:]
        wx = np.array([w[0] for w in task.weights])
        wy = np.array([w[1] for w in task.weights])
        xs = np.array([m.x for m in task.measurements])
        ys = np.array([m.y for m in task.measurements])
        ths = np.array([m.theta for m in task.measurements])
        fx, fy = float(np.average(xs, weights=wx)), float(np.average(ys, weights=wx))
        sin_sum, cos_sum = float(np.sum(wy * np.sin(ths))), float(np.sum(wy * np.cos(ths)))
        if task.nominal_odom is not None:
            nth = task.nominal_odom.theta
            if abs(wrap_angle(nth - odom.theta)) > math.pi / 2:
                nth = wrap_angle(nth + math.pi)
            wn = 1 / self.NOMINAL_YAW_SIGMA**2
            sin_sum += wn * math.sin(nth)
            cos_sum += wn * math.cos(nth)
        task.target_odom = self.final_pose_from_face(Pose2D(fx, fy, math.atan2(sin_sum, cos_sum)), load_len)
        task.vision_used = True

    def wants_camera(self, task: DockingTask, odom: Pose2D) -> bool:
        if not task.use_vision or task.kind != "pick" or task.target_odom is None:
            return False
        if task.phase == "PERCEIVE":
            return True
        if task.phase == "APPROACH":
            face = self._distance_to_face(task, odom)
            return face > self.CAMERA_MIN_RANGE
        return False

    def _distance_to_face(self, task: DockingTask, odom: Pose2D) -> float:
        tgt = task.target_odom
        rel = odom.relative_to(tgt)  # robot pose in the target frame (x<0 before reaching)
        # distance from the camera to the near face of the load
        load_len = 1.2 if task.load_kind == "pallet" else 1.0
        return -rel.x + self.spec.load_offset - load_len / 2 - self.spec.camera_x

    def step(self, task: DockingTask, odom: Pose2D, t: float) -> tuple[float, float, str | None]:
        """Return (v, w, event) where event in {None, 'lift', 'lower', 'charge', 'done'}."""
        tgt = task.target_odom
        assert tgt is not None
        if task.phase == "PERCEIVE":
            if len(task.measurements) >= 3 or t - task.t_phase > 2.0:
                task.phase = "APPROACH"
                task.t_phase = t
            return 0.0, 0.0, None
        if task.phase in ("APPROACH", "INSERT"):
            rel = odom.relative_to(tgt)  # x<0: behind the target along its axis
            ey, eth, ex = rel.y, wrap_angle(rel.theta), -rel.x
            if ex <= 0.003:
                task.phase = "ACT"
                task.t_phase = t
                return 0.0, 0.0, None
            near = ex < self.spec.load_offset + 1.2 + self.STANDOFF
            v = self.INSERT_SPEED if near else self.APPROACH_SPEED
            v = min(v, 0.04 + 0.6 * ex)
            # Stanley-like line following toward the target axis
            if abs(eth) > 0.5 or (abs(ey) > 0.25 and ex < 0.6):
                # badly misaligned: rotate toward the line before advancing
                desired = math.atan2(-ey, max(ex, 0.3))
                return 0.0, float(np.clip(2.0 * wrap_angle(desired - eth), -0.6, 0.6)), None
            w = -(2.5 * eth + math.atan2(3.0 * ey, v + 0.05))
            task.phase = "INSERT" if near else "APPROACH"
            return v, float(np.clip(w, -0.6, 0.6)), None
        if task.phase == "ACT":
            if not task.lift_done:
                task.lift_done = True
                return 0.0, 0.0, {"pick": "lift", "drop": "lower", "charge": "charge"}[task.kind]
            if task.kind == "charge":
                return 0.0, 0.0, "done"
            if t - task.t_phase < 2.0:  # lift/lower duration
                return 0.0, 0.0, None
            task.phase = "RETREAT"
            task.t_phase = t
            return 0.0, 0.0, None
        if task.phase == "RETREAT":
            back = odom.distance_to(tgt)
            start = task.start_odom or tgt
            total = tgt.distance_to(start)
            if back >= total - 0.05:
                task.phase = "DONE"
                return 0.0, 0.0, "done"
            return -0.25, 0.0, None
        return 0.0, 0.0, "done"
