"""Ground-truth world simulation: robots, loads, people and manual forklifts.

The world knows the truth; robots only see it through their sensors
(`lidar_scan`, `odometry`, camera rendering in `openfleet.vision`). The fleet
manager never touches this module directly — it only talks VDA 5050 to robots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from openfleet.common.geometry import Pose2D, polygon_segments, polygons_overlap, rect_corners, wrap_angle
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
        """Cart legs (4,3) — the only part of a cart a low lidar sees."""
        l, w = CART_LENGTH / 2 - 0.05, CART_WIDTH / 2 - 0.05
        pts = self.pose.transform_points(np.array([[l, w], [-l, w], [-l, -w], [l, -w]]))
        return np.hstack([pts, np.full((4, 1), CART_LEG_RADIUS)])


@dataclass
class SimRobot:
    id: str
    spec: RobotSpec
    pose: Pose2D
    v: float = 0.0
    w: float = 0.0
    cmd_v: float = 0.0
    cmd_w: float = 0.0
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

    def footprint(self, pose: Pose2D | None = None, include_load: bool = True) -> np.ndarray:
        p = pose or self.pose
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
    def set_cmd(self, robot_id: str, v: float, w: float) -> None:
        r = self.robots[robot_id]
        r.cmd_v, r.cmd_w = float(v), float(w)

    def _dynamic_polys(self, exclude_robot: str | None) -> list[tuple[str, str, np.ndarray]]:
        polys: list[tuple[str, str, np.ndarray]] = []
        for r in self.robots.values():
            if r.id != exclude_robot:
                polys.append(("robot", r.id, r.footprint()))
        for f in self.forklifts:
            polys.append(("forklift", f.id, f.corners()))
        for ld in self.loads.values():
            if ld.carried_by is None:
                polys.append(("load", ld.id, ld.corners() if ld.kind == "pallet" else None))
        return polys

    def _collides(self, robot: SimRobot, pose: Pose2D) -> tuple[str, str] | None:
        fp = robot.footprint(pose)
        c = fp.mean(0)
        rad = robot.radius + 0.1
        for b, corners, br in self._static_corners:
            if math.hypot(b.x - c[0], b.y - c[1]) < rad + br and polygons_overlap(fp, corners):
                return ("charger" if b.kind == "charger" else "static", b.id)
        for kind, oid, poly in self._dynamic_polys(robot.id):
            if poly is None:
                # carts: only the legs are obstacles (an under-ride robot drives between them)
                ld = self.loads[oid]
                if math.hypot(ld.pose.x - c[0], ld.pose.y - c[1]) > rad + 1.0:
                    continue
                for lx, ly, lr in ld.leg_circles():
                    if _point_in_poly_dist(fp, lx, ly) < lr:
                        return ("fork_impact" if oid == robot.docking_target else "load", oid)
                continue
            pc = poly.mean(0)
            if math.hypot(pc[0] - c[0], pc[1] - c[1]) > rad + 2.5:
                continue
            if polygons_overlap(fp, poly):
                if (
                    kind == "load"
                    and oid == robot.docking_target
                    and (robot.v < 0 or self._fork_aligned(robot, pose, oid))
                ):
                    continue  # forks inside the pockets, or pulling out of them
                return (kind if not (kind == "load" and oid == robot.docking_target) else "fork_impact", oid)
        for h in self.humans:
            if (
                math.hypot(h.x - c[0], h.y - c[1]) < rad + 0.5
                and _point_in_poly_dist(fp, h.x, h.y) < HUMAN_RADIUS
            ):
                return ("human", h.id)
        return None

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
        rel = np.linspace(-math.pi, math.pi, n, endpoint=False)
        segs = [self.static_segments]
        circles = [np.array([[h.x, h.y, HUMAN_RADIUS] for h in self.humans]).reshape(-1, 3)]
        for other in self.robots.values():
            if other.id != robot_id:
                segs.append(polygon_segments(other.footprint()))
        for f in self.forklifts:
            segs.append(polygon_segments(f.corners()))
        for ld in self.loads.values():
            if ld.carried_by == robot_id:
                continue
            if ld.kind == "pallet":
                segs.append(polygon_segments(ld.corners()))
            else:
                circles.append(ld.leg_circles())
        ranges = raycast(
            np.array([r.pose.x, r.pose.y]),
            rel + r.pose.theta,
            np.vstack(segs),
            np.vstack(circles),
            self.LIDAR_RANGE,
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
        tv = float(np.clip(r.cmd_v, -0.3, vmax))
        tw = float(np.clip(r.cmd_w, -spec.max_yaw_rate, spec.max_yaw_rate))
        dv = np.clip(tv - r.v, -2.0 * spec.max_accel * dt, spec.max_accel * dt)  # braking is stronger
        accel = dv / dt
        r.v += float(dv)
        r.w += float(np.clip(tw - r.w, -2.5 * dt, 2.5 * dt))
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
    p = np.array([x, y])
    edges = np.roll(poly, -1, axis=0) - poly
    rel = p - poly
    cross = edges[:, 0] * rel[:, 1] - edges[:, 1] * rel[:, 0]
    if np.all(cross >= 0) or np.all(cross <= 0):
        return 0.0
    from openfleet.common.geometry import point_segment_distance

    return float(point_segment_distance(p, polygon_segments(poly)).min())
