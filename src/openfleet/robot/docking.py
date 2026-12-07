"""Vision-guided docking to pallets / carts, plus blind docking for drops and chargers.

The docking manoeuvre runs in the *odometry* frame: odometry is smooth and very
accurate over the last two metres, whereas the map-based localisation can jump
by a few centimetres between updates. The camera measures the load pose
relative to the robot; that measurement is anchored into the odometry frame
and refined from a second, closer viewpoint before the insertion. The final insertion is a straight line along the load axis.

Phases: PERCEIVE (far) → TO_PRE (rotate/drive/rotate) → PERCEIVE2 (near) → INSERT (straight)
→ LIFT/LOWER → RETREAT. Measurements are only taken while standing still.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from openfleet.common.geometry import Pose2D, clamp, wrap_angle

# How far the lidar looks for the load around where it is expected: half-width (m) of the band
# searched for the pallet face, largest turn (deg) of the face, and distance (m) of a cart.
FACE_SEARCH = 0.30
FACE_MAX_TURN = 12.0
LEG_SEARCH = 0.6
# cart legs in the cart frame (what a low lidar sees of a cart) and their radius (m)
CART_LEGS = np.array([[0.45, 0.35], [-0.45, 0.35], [-0.45, -0.35], [0.45, -0.35]])
CART_LEG_RADIUS = 0.03
_LEG_PAIRS = [(a, b) for a in range(4) for b in range(a + 1, 4)]


def _rigid_fit(model: np.ndarray, seen: np.ndarray) -> tuple[Pose2D, float] | None:
    """Least-squares rotation + translation taking `model` points onto `seen` (pose, max error)."""
    ca, cb = model.mean(axis=0), seen.mean(axis=0)
    h = (model - ca).T @ (seen - cb)
    yaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    t = cb - rot @ ca
    resid = float(np.hypot(*(model @ rot.T + t - seen).T).max())
    if resid > 0.04:
        return None  # not the leg pattern of a cart
    return Pose2D(float(t[0]), float(t[1]), yaw), resid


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
    use_lidar: bool = True
    phase: str = "PERCEIVE"
    target_odom: Pose2D | None = None
    start_odom: Pose2D | None = None
    t_phase: float = 0.0
    measurements: list[Pose2D] = field(default_factory=list)
    weights: list[tuple[float, float]] = field(default_factory=list)
    nominal_odom: Pose2D | None = None
    sub: str = "TURN1"
    n_expected: int = 3
    realign: int = 0
    backward: bool = False
    t_start: float = 0.0
    scan: np.ndarray | None = None  # latest lidar points (robot frame), set by the agent
    lidar_refined: bool = False
    vision_used: bool = False
    result: DockingResult | None = None
    lift_done: bool = False
    retreat_dist: float = 0.0


class DockingController:
    INSERT_SPEED = 0.12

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
        task.t_start = t
        # nominal target expressed in odometry frame through the current localisation estimate
        rel = task.nominal_target.relative_to(task.pre_pose_map)
        task.target_odom = odom.compose(rel)
        task.nominal_odom = task.target_odom
        task.t_phase = t
        task.phase = "PERCEIVE" if (task.use_vision and task.kind == "pick") else "TO_PRE"
        task.sub, task.n_expected = "TURN1", 3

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
        # camera yaw accuracy differs a lot per load type (see results/vision_eval.json):
        # carts ~0.3-0.5 deg median at 1-3 m, pallets 2-4 deg
        sigma_yaw = math.radians((0.4 + 0.3 * rng) if task.load_kind == "cart" else (1.0 + 1.2 * rng))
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

    def refine_with_lidar(self, task: DockingTask, scan_pts: np.ndarray, odom: Pose2D) -> bool:
        """Fit the load in the lidar scan: the pallet entry face, or the four legs of a cart.

        The camera finds and identifies the load and gives a coarse pose; the 2D lidar sees a
        pallet face as a ~0.8 m straight segment whose line fit is accurate to a fraction of a
        degree, and a cart as four legs at known spacing. The lidar fit therefore has the last
        word. It searches well around the expected pose: a load put down by hand misses its
        nominal place by up to ~15 cm and several degrees, the camera's yaw for pallets is blended
        towards the nominal heading, and its depth to a cart can be off by tens of centimetres.
        """
        if task.target_odom is None or len(scan_pts) < 10:
            return False
        if task.load_kind == "cart":
            return self._fit_cart_legs(task, scan_pts, odom)
        if task.load_kind != "pallet":
            return False
        tgt = task.target_odom
        d = 1.2 / 2 - self.spec.load_offset
        face = Pose2D(tgt.x - d * math.cos(tgt.theta), tgt.y - d * math.sin(tgt.theta), tgt.theta)
        pts = odom.transform_points(scan_pts)
        n = np.array([math.cos(face.theta), math.sin(face.theta)])  # into the load
        u = np.array([-n[1], n[0]])  # along the face
        rel = pts - np.array([face.x, face.y])
        along, across = rel @ u, rel @ n
        # search a wide band for the densest line across the robot's path (the face is the only
        # straight surface there), then fit it on a narrow band around that line
        cand = (np.abs(across) < FACE_SEARCH) & (np.abs(along) < 0.55)
        if cand.sum() < 12:
            return False
        bins = ((across[cand] + FACE_SEARCH) / 0.02).astype(np.int64)
        hist = np.bincount(bins, minlength=int(2 * FACE_SEARCH / 0.02) + 1)
        dense = np.convolve(hist, np.ones(5), mode="same")  # points within +-5 cm of each bin
        peak = (int(np.argmax(dense)) + 0.5) * 0.02 - FACE_SEARCH
        sel = cand & (np.abs(across - peak) < 0.07)
        if sel.sum() < 12:
            return False
        p = pts[sel]
        c = p.mean(axis=0)
        _, _, vt = np.linalg.svd(p - c)
        direction = vt[0]
        normal = np.array([-direction[1], direction[0]])
        if normal @ n < 0:
            normal = -normal
        yaw = math.atan2(normal[1], normal[0])
        if abs(wrap_angle(yaw - face.theta)) > math.radians(FACE_MAX_TURN):
            return False  # not the face of a pallet standing roughly where it is expected
        a = (p - c) @ direction
        mid = c + direction * (a.min() + a.max()) / 2
        if a.max() - a.min() < 0.6:  # face partly occluded: trust only the line, not its ends
            mid = np.array([face.x, face.y]) + normal * float((c - np.array([face.x, face.y])) @ normal)
        task.target_odom = self.final_pose_from_face(Pose2D(float(mid[0]), float(mid[1]), yaw), 1.2)
        task.lidar_refined = True
        return True

    def _fit_cart_legs(self, task: DockingTask, scan_pts: np.ndarray, odom: Pose2D) -> bool:
        """Locate a cart from its legs: small, isolated returns at known spacing.

        The scan is split into clusters where consecutive returns jump apart; a leg is a cluster
        a few centimetres wide. Any two legs at the spacing of a cart edge or diagonal propose a
        cart pose; the pose that explains the most legs (three or four, each within 4 cm) wins,
        and the leg template is fitted to them (least-squares rigid transform). Hypothesising from
        pairs instead of matching each leg to where it is expected keeps working when the
        expectation is off by half a cart (a wrong camera depth), where front and rear legs swap.
        """
        assert task.target_odom is not None
        centre = task.target_odom.compose(Pose2D(self.spec.load_offset, 0.0, 0.0))
        pts = odom.transform_points(scan_pts)
        breaks = np.flatnonzero(np.hypot(*np.diff(pts, axis=0).T) > 0.06) + 1
        legs = []
        for q in np.split(pts, breaks):
            if len(q) and np.ptp(q, axis=0).max() < 2.5 * CART_LEG_RADIUS:
                c = q.mean(axis=0)
                if math.hypot(c[0] - centre.x, c[1] - centre.y) > LEG_SEARCH + 0.6:
                    continue
                ray = c - np.array([odom.x, odom.y])
                # the returns lie on the near side of the leg: its centre is a bit farther away
                legs.append(c + ray / max(float(np.hypot(*ray)), 1e-6) * 0.8 * CART_LEG_RADIUS)
        if len(legs) < 3:
            return False
        found = np.array(legs)
        best: tuple[int, float, Pose2D] | None = None
        for i in range(len(found)):
            for j in range(len(found)):
                if i == j:
                    continue
                f = found[j] - found[i]
                for ka, kb in _LEG_PAIRS:
                    m = CART_LEGS[kb] - CART_LEGS[ka]
                    if abs(math.hypot(*f) - math.hypot(*m)) > 0.03:
                        continue
                    yaw = wrap_angle(math.atan2(f[1], f[0]) - math.atan2(m[1], m[0]))
                    if abs(wrap_angle(yaw - centre.theta)) > math.pi / 2:
                        continue  # the same cart turned round: proposed by the reversed pair
                    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
                    pred = CART_LEGS @ rot.T + (found[i] - rot @ CART_LEGS[ka])
                    gap = np.hypot(*(pred[:, None, :] - found[None]).transpose(2, 0, 1))
                    near = gap.argmin(axis=1)
                    ok = gap[np.arange(4), near] < 0.04
                    if ok.sum() < 3 or len(set(near[ok].tolist())) < ok.sum():
                        continue
                    fit = _rigid_fit(CART_LEGS[ok], found[near[ok]])
                    if fit is None:
                        continue
                    pose, resid = fit
                    if math.hypot(pose.x - centre.x, pose.y - centre.y) > LEG_SEARCH or abs(
                        wrap_angle(pose.theta - centre.theta)
                    ) > math.radians(25):
                        continue
                    if best is None or (int(ok.sum()), -resid) > (best[0], -best[1]):
                        best = (int(ok.sum()), resid, pose)
        if best is None:
            return False
        task.target_odom = best[2].compose(Pose2D(-self.spec.load_offset, 0.0, 0.0))
        task.lidar_refined = True
        return True

    def wants_camera(self, task: DockingTask, odom: Pose2D) -> bool:
        """The camera is used while standing still: at the pre-dock node and at the pre-insertion pose."""
        return task.use_vision and task.kind == "pick" and task.phase in ("PERCEIVE", "PERCEIVE2")

    def pre_insertion(self, task: DockingTask) -> Pose2D:
        """Pose on the load axis with the robot front ~0.4 m before the load face."""
        tgt = task.target_odom
        assert tgt is not None
        load_len = 1.2 if task.load_kind == "pallet" else (1.0 if task.load_kind == "cart" else 0.0)
        # robot front ~0.4 m before the face, and the camera at least 1 m away (validated range)
        front_gap = max(self.spec.length / 2 + 0.4, self.spec.camera_x + 1.0 if load_len else 0.0)
        back = (load_len / 2 - self.spec.load_offset if load_len else 0.0) + front_gap
        return tgt.compose(Pose2D(-back, 0.0, 0.0))

    @staticmethod
    def _goto(task: DockingTask, odom: Pose2D, goal: Pose2D) -> tuple[float, float, bool]:
        """Rotate - drive straight - rotate to `goal` (precise and predictable for a diff-drive).

        Close goals behind the robot are reached driving backwards (no 180-degree spins next to loads).
        """
        rel = goal.relative_to(odom)
        dist = math.hypot(rel.x, rel.y)
        if task.sub == "TURN1":
            task.backward = rel.x < 0 and dist < 0.8
        sign = -1.0 if task.backward else 1.0
        # bearing of the goal relative to the driving direction (front, or rear when backward)
        bearing = math.atan2(rel.y * sign, rel.x * sign) if dist > 1e-6 else 0.0
        if task.sub == "TURN1":
            if dist < 0.015:
                task.sub = "TURN2"
            elif abs(bearing) < math.radians(0.7):
                task.sub = "DRIVE"
            else:
                w = float(clamp(2.0 * bearing, -0.5, 0.5))
                return 0.0, math.copysign(max(abs(w), 0.04), w), False
        if task.sub == "DRIVE":
            if rel.x * sign <= 0.004 or dist < 0.01:
                task.sub = "TURN2"
            else:
                v = min(0.25 if sign > 0 else 0.15, 0.04 + 0.8 * dist)
                return sign * v, float(clamp(1.5 * bearing, -0.3, 0.3)), False
        e = wrap_angle(goal.theta - odom.theta)
        if abs(e) < math.radians(0.3):
            return 0.0, 0.0, True
        w = float(clamp(2.0 * e, -0.4, 0.4))
        return 0.0, math.copysign(max(abs(w), 0.03), w), False

    def step(self, task: DockingTask, odom: Pose2D, t: float) -> tuple[float, float, str | None]:
        """Return (v, w, event) where event in {None, 'lift', 'lower', 'charge', 'done'}.

        PERCEIVE (far, stationary) -> TO_PRE (rotate/drive/rotate) -> PERCEIVE2 (near, stationary)
        -> [TO_PRE again if the refined estimate moved a lot] -> INSERT (straight, camera off)
        -> ACT (lift/lower/charge) -> RETREAT
        """
        tgt = task.target_odom
        assert tgt is not None
        if task.phase in ("PERCEIVE", "PERCEIVE2"):
            if len(task.measurements) >= task.n_expected or t - task.t_phase > 2.5:
                if task.phase == "PERCEIVE":
                    task.phase, task.sub = "TO_PRE", "TURN1"
                else:
                    if task.use_lidar and task.scan is not None:
                        self.refine_with_lidar(task, task.scan, odom)
                    pre = self.pre_insertion(task)
                    off = pre.relative_to(odom)
                    if (
                        abs(off.y) > 0.04 or abs(wrap_angle(off.theta)) > math.radians(2.5)
                    ) and task.realign < 1:
                        task.realign += 1
                        task.phase, task.sub = "TO_PRE", "TURN1"
                    else:
                        task.phase = "INSERT"
                task.t_phase = t
            return 0.0, 0.0, None
        if task.phase == "TO_PRE":
            v, w, done = self._goto(task, odom, self.pre_insertion(task))
            if done:
                if task.kind == "pick" and (task.use_vision or task.use_lidar):
                    task.phase = "PERCEIVE2"
                    task.n_expected = len(task.measurements) + (4 if task.use_vision else 0)
                else:
                    task.phase = "INSERT"
                task.t_phase = t
            return v, w, None
        if task.phase == "INSERT":
            rel = odom.relative_to(tgt)  # x<0: behind the target along its axis
            ey, eth, ex = rel.y, wrap_angle(rel.theta), -rel.x
            if ex <= 0.003:
                task.phase = "ACT"
                task.t_phase = t
                return 0.0, 0.0, None
            v = min(0.12, 0.03 + 0.5 * ex)
            # Stanley-like line following toward the target axis
            w = -(2.0 * eth + math.atan2(2.5 * ey, v + 0.05))
            return v, float(clamp(w, -0.3, 0.3)), None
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
