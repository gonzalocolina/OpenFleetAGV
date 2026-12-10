"""Non-robot traffic: pedestrians (operators, visitors) and manual forklifts (reach trucks).

They do not cooperate with the robots beyond what people really do: pedestrians
only stop when they are about to walk into a machine, forklift drivers brake for
whatever is right in front of them. Robots must handle them safely.
"""

from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING

import numpy as np

from openfleet.common.geometry import Pose2D, clamp, rect_corners

if TYPE_CHECKING:
    from openfleet.sim.world import World
    from openfleet.world.layout import Layout


def _graph_path(nodes: dict, edges: list, start: str, goal: str) -> list[str]:
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    dist, prev, pq = {start: 0.0}, {}, [(0.0, start)]
    while pq:
        d, n = heapq.heappop(pq)
        if n == goal:
            break
        for m in adj[n]:
            nd = d + math.dist(nodes[n], nodes[m])
            if nd < dist.get(m, math.inf):
                dist[m], prev[m] = nd, n
                heapq.heappush(pq, (nd, m))
    path, n = [goal], goal
    while n in prev:
        n = prev[n]
        path.append(n)
    return path[::-1] if path[-1] == start else [start]


class Human:
    def __init__(self, hid: str, layout: Layout, node: str, rng: np.random.Generator, kind: str = "worker"):
        self.id, self.kind, self.layout, self.rng = hid, kind, layout, rng
        self.node = node
        self.x, self.y = layout.ped_nodes[node]
        self.theta = 0.0
        self.speed = float(rng.uniform(0.9, 1.4))
        self.path: list[tuple[float, float]] = []
        self.wait = float(rng.uniform(0, 20))
        self.v = 0.0
        self.blocked_for = 0.0
        self.forklift_wait = 0.0
        self.yield_to: str | None = None
        self.arrived_aside = False
        self.yield_wait = 0.0
        self.pinned_for = 0.0  # standing still right next to a machine
        self.escaping_from: str | None = None  # walking out of a stopped robot's turning circle
        self.stopped_for = 0.0  # time the robot this person is yielding to has been standing still
        self.no_yield_to: str | None = None  # a stopped robot this person has given up waiting for
        self.no_yield_for = 0.0

    def _new_goal(self) -> None:
        names = list(self.layout.ped_nodes)
        goal = names[int(self.rng.integers(len(names)))]
        route = _graph_path(self.layout.ped_nodes, self.layout.ped_edges, self.node, goal)
        # small lateral offsets so people don't walk on rails
        self.path = [
            (x + float(self.rng.normal(0, 0.25)), y + float(self.rng.normal(0, 0.25)))
            for x, y in (self.layout.ped_nodes[n] for n in route[1:])
        ]
        self.node = goal

    def _robot_coming(self, world: World):
        """A robot whose driving corridor (next 3 m) contains this person, if any."""
        for r in world.robots.values():
            if r.id == self.no_yield_to:
                continue
            dx, dy = self.x - r.pose.x, self.y - r.pose.y
            if dx * dx + dy * dy > 16.0:
                continue
            c, s = math.cos(r.pose.theta), math.sin(r.pose.theta)
            lon, lat = dx * c + dy * s, -dx * s + dy * c
            if r.spec.length / 2 < lon < r.spec.length / 2 + 3.0 and abs(lat) < r.spec.width / 2 + 0.5:
                return r
        return None

    def _pinned_by(self, world: World):
        """A robot this person is standing right next to (inside its turning circle + 0.3 m)."""
        for r in world.robots.values():
            if math.hypot(r.pose.x - self.x, r.pose.y - self.y) < r.radius + 0.3:
                return r
        return None

    def step(self, dt: float, world: World) -> None:
        # Nobody stands for long pressed against a machine that is not moving: whether they were
        # stepping aside (and found no room) or waiting, after a few seconds people walk away from
        # it. Without this a person can end up between a robot and a load, inside the robot's
        # turning circle, waiting for the robot while the robot waits for them.
        if self.v < 0.05:
            r = self._pinned_by(world)
            self.pinned_for = self.pinned_for + dt if r is not None and abs(r.v) < 0.05 else 0.0
            if self.pinned_for > 6.0:
                self.pinned_for = 0.0
                if self._escape(world, r):
                    return
        else:
            self.pinned_for = 0.0
        if self.yield_to is None and (self.wait > 0 or self.v < 0.2):
            # standing in front of a robot that wants to pass: make room (people do)
            self._t_check = getattr(self, "_t_check", 0.0) + dt
            if self._t_check > 0.5:
                self._t_check = 0.0
                r = self._robot_coming(world)
                if r is not None:
                    self.wait = 0.0
                    self._step_aside(world, r)
        if self.no_yield_to is not None:
            self.no_yield_for -= dt
            if self.no_yield_for <= 0.0:
                self.no_yield_to = None
        if self.yield_to is not None and self.arrived_aside:
            r = world.robots.get(self.yield_to)
            self.yield_wait += dt
            still = r is not None and abs(r.v) < 0.05 and abs(r.w) < 0.05
            self.stopped_for = self.stopped_for + dt if still else 0.0
            if self.stopped_for > 8.0:
                # the machine let through is not moving: it is most likely waiting for *this* person
                # (they still stand inside its field). People stop waiting and walk on, round it.
                self.no_yield_to, self.no_yield_for = self.yield_to, 20.0
                self.yield_to, self.arrived_aside, self.yield_wait, self.stopped_for = None, False, 0.0, 0.0
            elif (
                r is None
                or math.hypot(r.pose.x - self.x, r.pose.y - self.y) > r.radius + 1.5
                or self.yield_wait > 25.0
            ):
                self.yield_to, self.arrived_aside, self.yield_wait, self.stopped_for = None, False, 0.0, 0.0
            else:
                self.v = 0.0
                return
        if self.wait > 0:
            self.wait -= dt
            self.v = 0.0
            return
        if not self.path:
            self._new_goal()
            self.wait = (
                float(self.rng.uniform(4, 35))
                if self.node.startswith(("P_line", "P_kit"))
                else float(self.rng.uniform(1, 8))
            )
            return
        tx, ty = self.path[0]
        dx, dy = tx - self.x, ty - self.y
        dist = math.hypot(dx, dy)
        if dist < 0.15:
            self.path.pop(0)
            if self.yield_to is not None:
                self.arrived_aside = True
            self.escaping_from = None
            return
        self.theta = math.atan2(dy, dx)
        # people stop right before walking into a machine (but not earlier)
        step = min(self.speed * dt, dist)
        nx, ny = self.x + step * math.cos(self.theta), self.y + step * math.sin(self.theta)
        for r in world.robots.values():
            # people do not step right in front of a moving vehicle: wait if the next step enters the
            # stretch the robot will cover in the next ~2 s
            if abs(r.v) > 0.1 and math.hypot(r.pose.x - nx, r.pose.y - ny) < r.radius + 3.5:
                c, s_ = math.cos(r.pose.theta), math.sin(r.pose.theta)
                dx, dy = nx - r.pose.x, ny - r.pose.y
                lon, lat = (dx * c + dy * s_) * math.copysign(1.0, r.v), -dx * s_ + dy * c
                ahead = lon - r.spec.length / 2
                if -0.3 < ahead < max(1.0, abs(r.v) * 2.5) and abs(lat) < r.spec.width / 2 + 0.6:
                    cdx, cdy = self.x - r.pose.x, self.y - r.pose.y
                    lat_now = -cdx * s_ + cdy * c
                    if abs(lat) < abs(lat_now) + 1e-6 or abs(lat_now) < r.spec.width / 2 + 0.6:
                        self.v = 0.0
                        return
            if math.hypot(r.pose.x - nx, r.pose.y - ny) < r.radius + 0.6:
                from openfleet.sim.world import _point_in_poly_dist

                fp = r.footprint()
                d_next = _point_in_poly_dist(fp, nx, ny)
                # sliding along a stopped robot to get out of its way is fine; touching it is not
                keep = 0.1 if self.escaping_from == r.id else 0.45
                if d_next < keep and d_next < _point_in_poly_dist(fp, self.x, self.y):
                    self.v = 0.0
                    self.blocked_for += dt
                    # a machine that is standing still is walked around, not waited for: it may
                    # well be standing still *because* this person is in its protective field
                    stopped = abs(r.v) < 0.05 and abs(r.w) < 0.05
                    # with no way round (boxed in between machines), first step back out of its reach
                    if self.blocked_for > 1.0 and not (
                        stopped and (self._go_around(world, r, tx, ty) or self._escape(world, r))
                    ):
                        self._step_aside(world, r)
                    return
        for f in world.forklifts:
            d_next = math.hypot(f.pose.x - nx, f.pose.y - ny)
            if d_next < 2.0 and d_next < math.hypot(f.pose.x - self.x, f.pose.y - self.y):
                self.v = 0.0
                self.forklift_wait += dt
                if self.forklift_wait > 2.0:
                    # nobody waits next to a forklift: turn round and take another way
                    self.forklift_wait = 0.0
                    self.node = min(
                        self.layout.ped_nodes,
                        key=lambda n: math.dist(self.layout.ped_nodes[n], (self.x, self.y)),
                    )
                    self.path = []
                return
        self.forklift_wait = 0.0
        self.x, self.y, self.v = nx, ny, self.speed
        self.blocked_for = 0.0

    @staticmethod
    def _spot_free(world: World, px: float, py: float) -> bool:
        """A place a person can actually stand: away from walls, racks, loads, robots and forklifts."""
        from openfleet.common.geometry import point_segment_distance
        from openfleet.sim.world import _point_in_poly_dist

        if float(point_segment_distance(np.array([px, py]), world.static_segments).min()) < 0.3:
            return False
        for ld in world.loads.values():
            if (
                math.hypot(ld.pose.x - px, ld.pose.y - py) < 1.5
                and _point_in_poly_dist(ld.corners(), px, py) < 0.35
            ):
                return False
        for r in world.robots.values():
            if (
                math.hypot(r.pose.x - px, r.pose.y - py) < r.radius + 0.5
                and _point_in_poly_dist(r.footprint(), px, py) < 0.4
            ):
                return False
        return all(math.hypot(f.pose.x - px, f.pose.y - py) > 2.0 for f in world.forklifts)

    def _escape(self, world: World, robot) -> bool:
        """Walk to the nearest free spot outside the robot's turning circle, moving away from it."""
        cx, cy = robot.pose.x, robot.pose.y
        d = math.hypot(self.x - cx, self.y - cy)
        base = math.atan2(self.y - cy, self.x - cx) if d > 1e-6 else robot.pose.theta + math.pi / 2
        reach = robot.radius + 0.7
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6):
            a = base + k * math.radians(30)
            px, py = cx + reach * math.cos(a), cy + reach * math.sin(a)
            if self._spot_free(world, px, py):
                self.path = [(px, py)] + self.path
                self.wait = 0.0
                self.yield_to, self.arrived_aside, self.yield_wait = robot.id, False, 0.0
                self.escaping_from = robot.id
                return True
        return False

    def _go_around(self, world: World, robot, tx: float, ty: float) -> bool:
        """Detour round a stopped robot towards the next waypoint, on the side where there is room."""
        dx, dy = tx - self.x, ty - self.y
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        nx, ny = -uy, ux
        cx, cy = robot.pose.x, robot.pose.y
        side_now = (cx - self.x) * nx + (cy - self.y) * ny  # > 0: the robot is on the person's left
        reach = robot.radius + 0.8
        for side in (-1.0, 1.0) if side_now > 0 else (1.0, -1.0):
            pts = [
                (cx + side * nx * reach + k * ux * reach * 0.8, cy + side * ny * reach + k * uy * reach * 0.8)
                for k in (-1.0, 0.0, 1.0)
            ]
            if all(self._spot_free(world, px, py) for px, py in pts):
                from openfleet.sim.world import _point_in_poly_dist

                rest = self.path
                if rest and _point_in_poly_dist(robot.footprint(), tx, ty) < 0.6:
                    rest = rest[1:]  # the waypoint itself is beside the robot: walking round it passes it
                self.path = [pts[0], pts[2], *rest]
                self.blocked_for = 0.0
                self.wait = 0.0
                self.yield_to, self.arrived_aside = None, False
                return True
        return False

    def _step_aside(self, world: World, robot) -> None:
        """People make room for a machine: move out of its lane, wait until it passed."""

        self.blocked_for = 0.0
        rh = robot.pose.theta
        nx, ny = -math.sin(rh), math.cos(rh)  # robot's left
        fx, fy = math.cos(rh), math.sin(rh)
        relx, rely = self.x - robot.pose.x, self.y - robot.pose.y
        lat, lon = relx * nx + rely * ny, relx * fx + rely * fy
        sides = [1.0, -1.0] if lat >= 0 else [-1.0, 1.0]
        hw = robot.spec.width / 2
        clear_r = robot.radius + 0.5  # outside the circle the robot sweeps when it turns on the spot
        for side in sides:
            for extra in (1.0, 0.8, 0.6):
                d = side * max(hw + extra, math.sqrt(max(clear_r**2 - lon**2, 0.0)))
                px = robot.pose.x + d * nx + lon * fx
                py = robot.pose.y + d * ny + lon * fy
                if self._spot_free(world, px, py):
                    self.path.insert(0, (px, py))
                    self.wait = 0.0
                    self.yield_to = robot.id
                    return
        # no room beside the robot: walk back the way we came
        self.path.insert(0, (self.x - 2.0 * math.cos(self.theta), self.y - 2.0 * math.sin(self.theta)))
        self.yield_to = robot.id


class AisleForklift:
    """Reach truck working in a rack aisle (its own traffic zone): drives forward or in reverse
    along the aisle between bays, stops for picking/put-away, brakes for people."""

    length, width = 2.4, 1.15

    def __init__(self, fid: str, y: float, x_range: tuple[float, float], rng: np.random.Generator) -> None:
        self.id, self.rng, self.y, self.x_range = fid, rng, y, x_range
        x = float(rng.uniform(*x_range))
        self.pose = Pose2D(x, y, 0.0 if rng.random() < 0.5 else math.pi)
        self.v = 0.0
        self.target = x
        self.wait = float(rng.uniform(0, 10))

    def corners(self) -> np.ndarray:
        return rect_corners(self.pose.x, self.pose.y, self.length, self.width, self.pose.theta)

    def step(self, dt: float, world: World) -> None:
        if self.wait > 0:
            self.wait -= dt
            self.v = 0.0
            return
        dx = self.target - self.pose.x
        if abs(dx) < 0.05:
            self.wait = float(self.rng.uniform(8, 30))  # picking / put-away at a bay
            self.target = float(self.rng.uniform(*self.x_range))
            self.v = 0.0
            return
        heading = math.cos(self.pose.theta)  # +1 facing east, -1 facing west
        forward = dx * heading > 0
        vmax = 1.2 if forward else 0.6
        direction = math.copysign(1.0, dx)
        # the driver brakes for people ahead in the direction of travel
        front_x = self.pose.x + direction * self.length / 2
        blocked = any(
            abs(h.y - self.y) < 1.2 and 0 < (h.x - front_x) * direction < 1.5 + abs(self.v)
            for h in world.humans
        ) or any(
            abs(r.pose.y - self.y) < 1.5 and 0 < (r.pose.x - front_x) * direction < 2.0 + abs(self.v)
            for r in world.robots.values()
        )
        want = 0.0 if blocked else min(vmax, math.sqrt(2 * 0.8 * abs(dx)) + 0.1)
        speed = abs(self.v) + float(clamp(want - abs(self.v), -2.0 * dt, 0.8 * dt))
        self.v = direction * speed if forward else -direction * speed  # signed along the heading
        step = min(speed * dt, abs(dx))
        self.pose = Pose2D(self.pose.x + direction * step, self.y, self.pose.theta)


def spawn_humans(layout: Layout, n: int, rng: np.random.Generator) -> list[Human]:
    names = list(layout.ped_nodes)
    return [
        Human(
            f"H{i + 1}", layout, names[int(rng.integers(len(names)))], rng, "worker" if i % 4 else "visitor"
        )
        for i in range(n)
    ]


# hall_1: the west halves of the rack aisles (x 6.4-15.3 m, clear of the AMR lanes)
DEFAULT_FORKLIFT_AISLES = [
    {"y": 16.9, "x": [6.4, 15.3]},
    {"y": 12.7, "x": [6.4, 15.3]},
    {"y": 21.1, "x": [6.4, 15.3]},
]


def spawn_forklifts(layout: Layout, n: int, rng: np.random.Generator) -> list[AisleForklift]:
    """Manual forklifts in the rack aisles the layout gives them (`operations.forkliftAisles`)."""
    aisles = layout.operations.get("forkliftAisles", DEFAULT_FORKLIFT_AISLES)
    return [
        AisleForklift(f"F{i + 1}", a["y"], (a["x"][0], a["x"][1]), rng)
        for i, a in ((i, aisles[i % len(aisles)]) for i in range(n))
    ]
