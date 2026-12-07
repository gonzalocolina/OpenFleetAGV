"""Ground-truth world simulation: robots, loads, people and manual forklifts.

The world knows the truth; robots only see it through their sensors
(`lidar_scan`, `odometry`, camera rendering in `openfleet.vision`). The fleet
manager never touches this module directly — it only talks VDA 5050 to robots.
"""

from __future__ import annotations

import functools
import math
import struct
from dataclasses import dataclass, field

import numpy as np

from openfleet.common.geometry import (
    Pose2D,
    clamp,
    polygon_segments,
    polygons_overlap,
    rect_corners,
    wrap_angle,
)
from openfleet.common.jit import kernel
from openfleet.common.specs import SPECS, RobotSpec
from openfleet.sim.agents import AisleForklift, Human, spawn_forklifts, spawn_humans
from openfleet.sim.lidar import raycast
from openfleet.world.layout import (
    CART_LENGTH,
    CART_WIDTH,
    PALLET_LENGTH,
    PALLET_WIDTH,
    Layout,
)

HUMAN_RADIUS = 0.25
# Drive watchdog: a stamped velocity command older than this (simulator seconds) is not executed.
# The real-time runner raises it with the speed factor, see `SimRunner.run_realtime`.
CMD_TIMEOUT = 0.5
CART_LEG_RADIUS = 0.03

# Docking tolerances (load pose expressed in the robot frame at the end of insertion)
DOCK_TOL = {
    # EUR pallet pocket ~227 mm wide vs 160 mm forks -> about ±30 mm lateral play
    "pallet": {"lateral": 0.035, "yaw": math.radians(3.0), "depth": 0.15},
    "cart": {"lateral": 0.06, "yaw": math.radians(5.0), "depth": 0.10},
}


@dataclass
class Load:
    id: str
    kind: str  # pallet | cart
    pose: Pose2D
    carried_by: str | None = None
    station: str | None = None

    @property
    def dims(self) -> tuple[float, float]:
        return (PALLET_LENGTH, PALLET_WIDTH) if self.kind == "pallet" else (CART_LENGTH, CART_WIDTH)

    def corners(self) -> np.ndarray:
        return rect_corners(self.pose.x, self.pose.y, *self.dims, self.pose.theta)

    def leg_circles(self) -> np.ndarray:
        """Cart legs (4,3) — the only part of a cart a low lidar sees. Read-only (kept per pose)."""
        key = struct.pack("3d", self.pose.x, self.pose.y, self.pose.theta)
        memo = self.__dict__.get("_legs")
        if memo is None or memo[0] != key:
            l, w = CART_LENGTH / 2 - 0.05, CART_WIDTH / 2 - 0.05
            pts = self.pose.transform_points(np.array([[l, w], [-l, w], [-l, -w], [l, -w]]))
            legs = np.hstack([pts, np.full((4, 1), CART_LEG_RADIUS)])
            legs.flags.writeable = False
            memo = self.__dict__["_legs"] = (key, legs)
        return memo[1]


@dataclass
class SimRobot:
    id: str
    spec: RobotSpec
    pose: Pose2D
    v: float = 0.0
    w: float = 0.0
    cmd_v: float = 0.0
    cmd_w: float = 0.0
    # simulator time of the sample the command was computed from; None = no drive watchdog
    cmd_stamp: float | None = None
    odom: Pose2D = field(default_factory=Pose2D)
    load_id: str | None = None
    docking_target: str | None = None
    charging: bool = False
    failed: bool = False
    odom_scale_err: tuple[float, float] = (0.0, 0.0)
    distance_travelled: float = 0.0
    health: object | None = None  # RobotHealthModel (openfleet.predict) if available
    telemetry: dict = field(default_factory=dict)
    blocked_by: str | None = None
    # last outline computed: the same pose is queried many times per step (collisions, every
    # other robot's lidar, people), so it is kept until the pose or the carried load changes
    _fp_key: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _fp: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def footprint(self, pose: Pose2D | None = None, include_load: bool = True) -> np.ndarray:
        """Outline (4,2), read-only (it may be shared between callers)."""
        p = pose or self.pose
        key = (p, self.spec, self.load_id if include_load else None)
        if key != self._fp_key:
            self._fp = self._outline(p, include_load)
            self._fp.flags.writeable = False
            self._fp_key = key
        return self._fp

    def _outline(self, p: Pose2D, include_load: bool) -> np.ndarray:
        if self.spec.kind == "pallet" and self.load_id and include_load:
            # carried pallet sticks out 0.3 m ahead of the forks
            front = self.spec.load_offset + PALLET_LENGTH / 2
            back = -self.spec.length / 2
            cx = (front + back) / 2
            centre = p.compose(Pose2D(cx, 0.0, 0.0))
            return rect_corners(centre.x, centre.y, front - back, self.spec.width, p.theta)
        return rect_corners(p.x, p.y, self.spec.length, self.spec.width, p.theta)

    @property
    def radius(self) -> float:
        return math.hypot(self.spec.length / 2 + 0.3, self.spec.width / 2)


@dataclass
class WorldEvent:
    t: float
    kind: str  # collision | fork_impact | dock_contact | pick | drop | pick_failed | human_contact
    robot: str | None
    detail: str
    other: str | None = None


class World:
    LIDAR_BEAMS = 360
    LIDAR_RANGE = 20.0
    LIDAR_NOISE = 0.01

    def __init__(
        self,
        layout: Layout,
        fleet: list[tuple[str, str]],
        seed: int = 0,
        n_humans: int = 8,
        n_forklifts: int = 2,
        start_nodes: list[str] | None = None,
    ) -> None:
        self.layout = layout
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.events: list[WorldEvent] = []
        self.static_segments = layout.segments
        self._static_corners = [(b, b.corners(), math.hypot(b.length, b.width) / 2) for b in layout.boxes]
        # vectorised pre-filter of the static boxes near a robot (`_collides`)
        self._static_xy = np.array([[b.x, b.y] for b in layout.boxes]).reshape(-1, 2)
        self._static_r = np.array([br for _, _, br in self._static_corners])
        self.robots: dict[str, SimRobot] = {}
        start_nodes = start_nodes or ["NC1", "NC2", "NC3", "N1", "N2", "N3", "NK", "NK2", "SW", "S1"]
        for i, (rid, kind) in enumerate(fleet):
            x, y = layout.graph.nodes[start_nodes[i % len(start_nodes)]]
            pose = Pose2D(x, y, 0.0)
            scale = tuple(self.rng.normal(0.0, 0.004, 2))
            self.robots[rid] = SimRobot(rid, SPECS[kind], pose, odom=pose, odom_scale_err=scale)
        self.loads: dict[str, Load] = {}
        self._load_seq = 0
        self.humans: list[Human] = spawn_humans(layout, n_humans, self.rng)
        self.forklifts: list[AisleForklift] = spawn_forklifts(layout, n_forklifts, self.rng)
        self.collisions = 0
        self.human_contacts = 0
        self.watchdog_steps = 0  # physics steps braked by the drive watchdog
        self.cmd_timeout = CMD_TIMEOUT
        self.fork_impacts = 0
        self._last_contact: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------ loads
    def spawn_load(self, station_id: str, kind: str | None = None, jitter: bool = True) -> Load | None:
        """Place a new load at a station (with realistic placement error), unless occupied."""
        st = self.layout.stations[station_id]
        if st.load_pose is None or self.load_at(station_id) is not None:
            return None
        x, y, th = st.load_pose
        if jitter:
            # Manual placement by forklift drivers / operators is never perfect.
            x += float(self.rng.normal(0, 0.06))
            y += float(self.rng.normal(0, 0.06))
            th += float(self.rng.normal(0, math.radians(3)))
        self._load_seq += 1
        kind = kind or st.load_kind
        prefix = "PAL" if kind == "pallet" else "CRT"
        load = Load(f"{prefix}-{self._load_seq:04d}", kind, Pose2D(x, y, wrap_angle(th)), station=station_id)
        self.loads[load.id] = load
        return load

    def load_at(self, station_id: str) -> Load | None:
        for ld in self.loads.values():
            if ld.station == station_id and ld.carried_by is None:
                return ld
        return None

    def remove_load(self, load_id: str) -> None:
        self.loads.pop(load_id, None)

    # ------------------------------------------------------------------ robots
    def set_cmd(self, robot_id: str, v: float, w: float, stamp: float | None = None) -> None:
        """Velocity command. `stamp` is the simulator time of the data it was computed from.

        Commands sent with a stamp arm the drive watchdog: once the command is older than
        `cmd_timeout`, the drive brakes to a stop, as a real drive controller does when its
        command stream stalls. Without a stamp (in-process control) the command holds.
        """
        r = self.robots[robot_id]
        r.cmd_v, r.cmd_w = float(v), float(w)
        r.cmd_stamp = None if stamp is None else float(stamp)

    # Any outline (robot with a carried pallet, forklift, load) lies within this distance of its
    # owner's pose; objects farther away are skipped before their outline is computed. The exact
    # tests below run unchanged on the rest, so the outcome is the same as testing everything.
    _OUTLINE_REACH = 3.0

    def _collides(self, robot: SimRobot, pose: Pose2D) -> tuple[str, str] | None:
        fp = robot.footprint(pose)
        c = fp.mean(0)
        rad = robot.radius + 0.1
        cx, cy = float(c[0]), float(c[1])
        if len(self._static_r):
            sd = np.hypot(self._static_xy[:, 0] - cx, self._static_xy[:, 1] - cy)
            for i in np.flatnonzero(sd < rad + self._static_r + 0.01).tolist():
                b, corners, br = self._static_corners[i]
                if math.hypot(b.x - c[0], b.y - c[1]) < rad + br and polygons_overlap(fp, corners):
                    return ("charger" if b.kind == "charger" else "static", b.id)
        reach = rad + 2.5 + self._OUTLINE_REACH
        for r in self.robots.values():
            if r.id != robot.id and math.hypot(r.pose.x - cx, r.pose.y - cy) <= reach:
                hit = self._poly_hit(robot, pose, fp, c, rad, "robot", r.id, r.footprint())
                if hit is not None:
                    return hit
        for f in self.forklifts:
            if math.hypot(f.pose.x - cx, f.pose.y - cy) <= reach:
                hit = self._poly_hit(robot, pose, fp, c, rad, "forklift", f.id, f.corners())
                if hit is not None:
                    return hit
        for ld in self.loads.values():
            if ld.carried_by is not None:
                continue
            if ld.kind != "pallet":
                # carts: only the legs are obstacles (an under-ride robot drives between them)
                if math.hypot(ld.pose.x - c[0], ld.pose.y - c[1]) > rad + 1.0:
                    continue
                for lx, ly, lr in ld.leg_circles():
                    if _point_in_poly_dist(fp, lx, ly) < lr:
                        return ("fork_impact" if ld.id == robot.docking_target else "load", ld.id)
                continue
            if math.hypot(ld.pose.x - cx, ld.pose.y - cy) <= reach:
                hit = self._poly_hit(robot, pose, fp, c, rad, "load", ld.id, ld.corners())
                if hit is not None:
                    return hit
        for h in self.humans:
            if (
                math.hypot(h.x - c[0], h.y - c[1]) < rad + 0.5
                and _point_in_poly_dist(fp, h.x, h.y) < HUMAN_RADIUS
            ):
                return ("human", h.id)
        return None

    def _poly_hit(
        self,
        robot: SimRobot,
        pose: Pose2D,
        fp: np.ndarray,
        c: np.ndarray,
        rad: float,
        kind: str,
        oid: str,
        poly: np.ndarray,
    ) -> tuple[str, str] | None:
        pc = poly.mean(0)
        if math.hypot(pc[0] - c[0], pc[1] - c[1]) > rad + 2.5 or not polygons_overlap(fp, poly):
            return None
        if kind == "load" and oid == robot.docking_target:
            if robot.v < 0 or self._fork_aligned(robot, pose, oid):
                return None  # forks inside the pockets, or pulling out of them
            return ("fork_impact", oid)
        return (kind, oid)

    def _fork_aligned(self, robot: SimRobot, pose: Pose2D, load_id: str) -> bool:
        ld = self.loads[load_id]
        rel = ld.pose.relative_to(pose)
        yaw = abs(wrap_angle(rel.theta))
        yaw = min(yaw, math.pi - yaw)  # pallets have pockets on both short faces
        tol = DOCK_TOL[ld.kind]
        return abs(rel.y) < tol["lateral"] + 0.03 and yaw < tol["yaw"] + math.radians(3)

    def try_pick(self, robot_id: str) -> tuple[bool, str]:
        """Lift the load currently on the forks / above the robot. Returns (ok, message)."""
        r = self.robots[robot_id]
        best, best_d = None, 1e9
        for ld in self.loads.values():
            if ld.carried_by is None and ld.kind == r.spec.kind:
                d = ld.pose.distance_to(r.pose.compose(Pose2D(r.spec.load_offset, 0, 0)))
                if d < best_d:
                    best, best_d = ld, d
        if best is None or best_d > 0.4:
            self.events.append(WorldEvent(self.t, "pick_failed", robot_id, "no load in reach"))
            return False, "no load in reach"
        rel = best.pose.relative_to(r.pose)
        yaw = abs(wrap_angle(rel.theta))
        yaw = min(yaw, math.pi - yaw) if best.kind == "pallet" else yaw
        tol = DOCK_TOL[best.kind]
        errs = (abs(rel.x - r.spec.load_offset), abs(rel.y), yaw)
        if errs[0] > tol["depth"] or errs[1] > tol["lateral"] or errs[2] > tol["yaw"]:
            msg = f"misaligned: depth {errs[0]:.3f} m, lateral {errs[1]:.3f} m, yaw {math.degrees(errs[2]):.1f} deg"
            self.events.append(WorldEvent(self.t, "pick_failed", robot_id, msg, best.id))
            return False, msg
        best.carried_by = robot_id
        best.station = None
        r.load_id = best.id
        r.docking_target = None
        self._sync_load(r)
        self.events.append(
            WorldEvent(
                self.t,
                "pick",
                robot_id,
                f"lateral {errs[1] * 1000:.0f} mm, yaw {math.degrees(errs[2]):.1f} deg",
                best.id,
            )
        )
        return True, best.id

    def try_drop(self, robot_id: str) -> tuple[bool, str]:
        r = self.robots[robot_id]
        if not r.load_id:
            return False, "no load"
        ld = self.loads[r.load_id]
        ld.carried_by = None
        r.load_id = None
        r.docking_target = ld.id  # forks are still inside: allow pulling out of it
        # snap to a station if close enough
        for sid, st in self.layout.stations.items():
            if (
                st.load_pose
                and st.load_kind == ld.kind
                and math.hypot(st.load_pose[0] - ld.pose.x, st.load_pose[1] - ld.pose.y) < 0.5
            ):
                ld.station = sid
        self.events.append(WorldEvent(self.t, "drop", robot_id, ld.station or "floor", ld.id))
        return True, ld.id

    def _sync_load(self, r: SimRobot) -> None:
        if r.load_id:
            ld = self.loads[r.load_id]
            ld.pose = r.pose.compose(Pose2D(r.spec.load_offset, 0.0, 0.0))

    # ------------------------------------------------------------------ sensors
    def lidar_scan(self, robot_id: str, beams: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (angles in robot frame, ranges). Noise and dropouts included."""
        r = self.robots[robot_id]
        n = beams or self.LIDAR_BEAMS
        rel = _beam_angles(n)
        segs = [self.static_segments]
        circles = [np.array([[h.x, h.y, HUMAN_RADIUS] for h in self.humans]).reshape(-1, 3)]
        # objects out of lidar range cannot shorten a beam: skip building their outlines
        x0, y0, reach = r.pose.x, r.pose.y, self.LIDAR_RANGE + self._OUTLINE_REACH
        for other in self.robots.values():
            if other.id != robot_id and math.hypot(other.pose.x - x0, other.pose.y - y0) <= reach:
                segs.append(polygon_segments(other.footprint()))
        for f in self.forklifts:
            if math.hypot(f.pose.x - x0, f.pose.y - y0) <= reach:
                segs.append(polygon_segments(f.corners()))
        for ld in self.loads.values():
            if ld.carried_by == robot_id:
                continue
            if ld.kind != "pallet":
                # every cart, near or not: the circle test is a matrix product whose rounding
                # depends on its shape, and the scans must stay bit-identical
                circles.append(ld.leg_circles())
            elif math.hypot(ld.pose.x - x0, ld.pose.y - y0) <= reach:
                segs.append(polygon_segments(ld.corners()))
        ranges = raycast(
            np.array([r.pose.x, r.pose.y]),
            rel + r.pose.theta,
            np.vstack(segs),
            np.vstack(circles),
            self.LIDAR_RANGE,
            full_scan=True,
        )
        ranges = ranges + self.rng.normal(0, self.LIDAR_NOISE, n)
        drop = self.rng.random(n) < 0.005 + float(r.telemetry.get("lidar_invalid_ratio", 0.0))
        ranges[drop] = np.inf
        ranges[ranges >= self.LIDAR_RANGE] = np.inf
        return rel, ranges

    def odometry(self, robot_id: str) -> Pose2D:
        return self.robots[robot_id].odom

    def robot_spec(self, robot_id: str) -> RobotSpec:
        return self.robots[robot_id].spec

    def robot_velocity(self, robot_id: str) -> tuple[float, float]:
        r = self.robots[robot_id]
        return r.v, r.w

    def robot_telemetry(self, robot_id: str) -> dict:
        return dict(self.robots[robot_id].telemetry)

    def robot_failed(self, robot_id: str) -> bool:
        return self.robots[robot_id].failed

    def robot_load(self, robot_id: str) -> str | None:
        return self.robots[robot_id].load_id

    def set_docking_target(self, robot_id: str, load_id: str | None) -> None:
        self.robots[robot_id].docking_target = load_id

    def load_near(self, x: float, y: float, radius: float = 0.6) -> str | None:
        """Load sensor / RFID: the load id in front of the forks, if one is there."""
        for ld in self.loads.values():
            if ld.carried_by is None and np.hypot(ld.pose.x - x, ld.pose.y - y) < radius:
                return ld.id
        return None

    def try_set_charging(self, robot_id: str, on: bool) -> bool:
        """Close the charger contacts. They conduct only when the robot is actually docked."""
        r = self.robots[robot_id]
        if not on:
            r.charging = False
            return True
        for st in self.layout.stations.values():
            if st.kind == "charger" and st.load_pose:
                front = r.pose.compose(Pose2D(r.spec.length / 2, 0, 0))
                if np.hypot(front.x - st.load_pose[0], front.y - st.load_pose[1]) < 0.35:
                    r.charging = True
                    return True
        r.charging = False
        return False

    # ------------------------------------------------------------------ step
    def step(self, dt: float) -> None:
        for r in self.robots.values():
            self._step_robot(r, dt)
        for h in self.humans:
            h.step(dt, self)
        for f in self.forklifts:
            f.step(dt, self)
        self.t += dt

    def _step_robot(self, r: SimRobot, dt: float) -> None:
        spec = r.spec
        if r.failed:
            r.cmd_v = r.cmd_w = 0.0
        vmax = spec.max_speed_loaded if r.load_id else spec.max_speed
        tv = float(clamp(r.cmd_v, -0.3, vmax))
        tw = float(clamp(r.cmd_w, -spec.max_yaw_rate, spec.max_yaw_rate))
        if r.cmd_stamp is not None and self.t - r.cmd_stamp > self.cmd_timeout and (tv or tw):
            tv = tw = 0.0  # stale command: the drive watchdog brakes
            self.watchdog_steps += 1
        dv = clamp(tv - r.v, -2.0 * spec.max_accel * dt, spec.max_accel * dt)  # braking is stronger
        accel = dv / dt
        r.v += float(dv)
        r.w += float(clamp(tw - r.w, -2.5 * dt, 2.5 * dt))
        if abs(r.v) < 1e-4 and abs(r.w) < 1e-4:
            r.v = r.w = 0.0
        new_pose = _integrate(r.pose, r.v, r.w, dt)
        if r.v != 0.0 or r.w != 0.0:
            hit = self._collides(r, new_pose)
            if hit is not None:
                kind, oid = hit
                last = self._last_contact.get((r.id, oid), -1e9)
                if self.t - last > 5.0:
                    speed = abs(r.v)
                    if kind == "fork_impact":
                        ev = "fork_impact"
                    elif kind == "charger" and speed <= 0.1:
                        ev = "dock_contact"  # creeping onto the charger plate: how contact charging docks
                    else:
                        ev = "human_contact" if kind == "human" else "collision"
                    detail = f"{kind} {oid} at {speed:.2f} m/s"
                    if kind == "human":
                        h = next((x for x in self.humans if x.id == oid), None)
                        if h is not None:
                            detail += (
                                f" | robot ({r.pose.x:.2f},{r.pose.y:.2f},{r.pose.theta:.2f}) v={r.v:.2f} w={r.w:.2f}"
                                f" cmd=({r.cmd_v:.2f},{r.cmd_w:.2f}) | person ({h.x:.2f},{h.y:.2f}) heading {h.theta:.2f}"
                                f" v={h.v:.2f}"
                            )
                    self.events.append(WorldEvent(self.t, ev, r.id, detail, oid))
                    if ev == "fork_impact":
                        self.fork_impacts += 1  # docking contact with the target load (not a safety event)
                    elif ev != "dock_contact" and speed > 0.05:
                        self.collisions += 1
                        if kind == "human":
                            self.human_contacts += 1
                self._last_contact[(r.id, oid)] = self.t
                r.blocked_by = oid
                r.v = r.w = 0.0
                new_pose = r.pose
            else:
                r.blocked_by = None
        r.distance_travelled += abs(r.v) * dt
        r.pose = new_pose
        # wheel odometry with scale error and noise
        ov = r.v * (1 + r.odom_scale_err[0]) + float(self.rng.normal(0, 0.002)) * (r.v != 0)
        ow = r.w * (1 + r.odom_scale_err[1]) + float(self.rng.normal(0, 0.003)) * (r.w != 0 or r.v != 0)
        slip = float(r.telemetry.get("odom_slip_ratio", 0.0))
        r.odom = _integrate(r.odom, ov * (1 - slip), ow, dt)
        self._sync_load(r)
        if r.health is not None:
            payload = 600.0 if (r.load_id and spec.kind == "pallet") else (200.0 if r.load_id else 0.0)
            r.telemetry = r.health.step(dt, r.v, r.w, float(accel), payload, r.charging)
            if r.telemetry.get("failed") and not r.failed:
                r.failed = True
                self.events.append(
                    WorldEvent(self.t, "failure", r.id, str(r.telemetry.get("failed_component", "unknown")))
                )

    # ------------------------------------------------------------------ views
    def snapshot(self) -> dict:
        return {
            "t": self.t,
            "humans": [
                {"id": h.id, "x": h.x, "y": h.y, "theta": h.theta, "kind": h.kind} for h in self.humans
            ],
            "forklifts": [
                {
                    "id": f.id,
                    "x": f.pose.x,
                    "y": f.pose.y,
                    "theta": f.pose.theta,
                    "length": f.length,
                    "width": f.width,
                }
                for f in self.forklifts
            ],
            "loads": [
                {
                    "id": ld.id,
                    "kind": ld.kind,
                    "x": ld.pose.x,
                    "y": ld.pose.y,
                    "theta": ld.pose.theta,
                    "station": ld.station,
                    "carriedBy": ld.carried_by,
                }
                for ld in self.loads.values()
            ],
        }


@functools.lru_cache(maxsize=8)
def _beam_angles(n: int) -> np.ndarray:
    rel = np.linspace(-math.pi, math.pi, n, endpoint=False)
    rel.flags.writeable = False
    return rel


def _integrate(p: Pose2D, v: float, w: float, dt: float) -> Pose2D:
    if abs(w) < 1e-6:
        return Pose2D(p.x + v * dt * math.cos(p.theta), p.y + v * dt * math.sin(p.theta), p.theta)
    th2 = p.theta + w * dt
    r = v / w
    return Pose2D(
        p.x + r * (math.sin(th2) - math.sin(p.theta)),
        p.y - r * (math.cos(th2) - math.cos(p.theta)),
        wrap_angle(th2),
    )


def _point_in_poly_dist(poly: np.ndarray, x: float, y: float) -> float:
    """0 if (x,y) is inside the convex polygon, else distance to it."""
    if _poly_dist is not None and poly.dtype == np.float64:
        return float(_poly_dist(poly, float(x), float(y)))
    p = np.array([x, y])
    edges = np.concatenate((poly[1:] - poly[:-1], poly[:1] - poly[-1:]))
    rel = p - poly
    cross = edges[:, 0] * rel[:, 1] - edges[:, 1] * rel[:, 0]
    if np.all(cross >= 0) or np.all(cross <= 0):
        return 0.0
    from openfleet.common.geometry import point_segment_distance

    return float(point_segment_distance(p, polygon_segments(poly)).min())


@kernel
def _poly_dist(poly, x, y):  # pragma: no cover - compiled
    """Compiled `_point_in_poly_dist` (same operations: edge cross products, then the
    clamped projection onto every edge)."""
    m = poly.shape[0]
    pos = neg = True
    for i in range(m):
        j = i + 1 if i + 1 < m else 0
        ex, ey = poly[j, 0] - poly[i, 0], poly[j, 1] - poly[i, 1]
        cross = ex * (y - poly[i, 1]) - ey * (x - poly[i, 0])
        pos = pos and cross >= 0
        neg = neg and cross <= 0
    if pos or neg:
        return 0.0
    best = np.inf
    for i in range(m):
        j = i + 1 if i + 1 < m else 0
        ax, ay = poly[i, 0], poly[i, 1]
        abx, aby = poly[j, 0] - ax, poly[j, 1] - ay
        denom = max(abx * abx + aby * aby, 1e-12)
        t = min(max(((x - ax) * abx + (y - ay) * aby) / denom, 0.0), 1.0)
        dx, dy = ax + abx * t - x, ay + aby * t - y
        d = math.sqrt(dx * dx + dy * dy)
        if d < best:
            best = d
    return best
