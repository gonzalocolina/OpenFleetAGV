"""Non-robot traffic: pedestrians (operators, visitors) and manually driven forklifts.

They do not cooperate with the robots beyond what people really do: pedestrians
only stop when they are about to walk into a machine, forklift drivers brake for
whatever is right in front of them. Robots must handle them safely.
"""

from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING

import numpy as np

from openfleet.common.geometry import Pose2D, rect_corners, wrap_angle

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
            dx, dy = self.x - r.pose.x, self.y - r.pose.y
            if dx * dx + dy * dy > 16.0:
                continue
            c, s = math.cos(r.pose.theta), math.sin(r.pose.theta)
            lon, lat = dx * c + dy * s, -dx * s + dy * c
            if r.spec.length / 2 < lon < r.spec.length / 2 + 3.0 and abs(lat) < r.spec.width / 2 + 0.5:
                return r
        return None

    def step(self, dt: float, world: World) -> None:
        if self.yield_to is None and (self.wait > 0 or self.v < 0.2):
            # standing in front of a robot that wants to pass: make room (people do)
            self._t_check = getattr(self, "_t_check", 0.0) + dt
            if self._t_check > 0.5:
                self._t_check = 0.0
                r = self._robot_coming(world)
                if r is not None:
                    self.wait = 0.0
                    self._step_aside(world, r)
        if self.yield_to is not None and self.arrived_aside:
            r = world.robots.get(self.yield_to)
            self.yield_wait += dt
            if (
                r is None
                or math.hypot(r.pose.x - self.x, r.pose.y - self.y) > r.radius + 1.5
                or self.yield_wait > 25.0
            ):
                self.yield_to, self.arrived_aside, self.yield_wait = None, False, 0.0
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
            return
        self.theta = math.atan2(dy, dx)
        # people stop right before walking into a machine (but not earlier)
        step = min(self.speed * dt, dist)
        nx, ny = self.x + step * math.cos(self.theta), self.y + step * math.sin(self.theta)
        for r in world.robots.values():
            if math.hypot(r.pose.x - nx, r.pose.y - ny) < r.radius + 0.6:
                from openfleet.sim.world import _point_in_poly_dist

                fp = r.footprint()
                d_next = _point_in_poly_dist(fp, nx, ny)
                if d_next < 0.45 and d_next < _point_in_poly_dist(fp, self.x, self.y):
                    self.v = 0.0
                    self.blocked_for += dt
                    if self.blocked_for > 1.0:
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

    def _step_aside(self, world: World, robot) -> None:
        """People make room for a machine: move out of its lane, wait until it passed."""
        from openfleet.common.geometry import point_segment_distance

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
                if float(point_segment_distance(np.array([px, py]), world.static_segments).min()) > 0.3:
                    self.path.insert(0, (px, py))
                    self.wait = 0.0
                    self.yield_to = robot.id
                    return
        # no room beside the robot: walk back the way we came
        self.path.insert(0, (self.x - 2.0 * math.cos(self.theta), self.y - 2.0 * math.sin(self.theta)))
        self.yield_to = robot.id


class Forklift:
    """Manually driven counterbalance forklift moving pallets between docks and racks."""

    length, width = 2.4, 1.15

    def __init__(self, fid: str, layout: Layout, node: str, rng: np.random.Generator):
        self.id, self.layout, self.rng = fid, layout, rng
        x, y = layout.graph.nodes[node]
        self.node = node
        self.pose = Pose2D(x, y, 0.0)
        self.v = 0.0
        self.vmax = float(rng.uniform(1.2, 1.6))
        self.path: list[str] = []
        self.wait = float(rng.uniform(0, 10))
        self.blocked_for = 0.0
        self.blocker = (0.0, 0.0)
        # working area: docks <-> rack aisles (west of the line-side lanes, like a marked forklift zone)
        self.targets = [
            n
            for n in layout.graph.nodes
            if n[:1] in ("S", "A") and not n.startswith("STORE") and layout.graph.nodes[n][0] < 31.0
        ]
        deg: dict[str, int] = {}
        for a, b in layout.graph.edges:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        self.crossings = [layout.graph.nodes[n] for n, d in deg.items() if d >= 3]

    def corners(self) -> np.ndarray:
        return rect_corners(self.pose.x, self.pose.y, self.length, self.width, self.pose.theta)

    def _blocked(self, world: World) -> bool:
        """The driver brakes for anything inside the swept box ahead of the forks."""
        from openfleet.common.geometry import polygons_overlap
        from openfleet.sim.world import _point_in_poly_dist

        reach = 1.2 + self.v * 1.0
        centre = self.pose.compose(Pose2D(self.length / 2 + reach / 2, 0, 0))
        box = rect_corners(centre.x, centre.y, reach + 0.2, self.width + 0.4, self.pose.theta)
        near = reach + 3.5
        for r in world.robots.values():
            # drivers keep ~0.6 m from robots (plant traffic rule), robots are watched while they move
            keep = rect_corners(r.pose.x, r.pose.y, r.spec.length + 1.2, r.spec.width + 1.2, r.pose.theta)
            if math.hypot(r.pose.x - centre.x, r.pose.y - centre.y) < near and polygons_overlap(box, keep):
                self.blocker = (r.pose.x, r.pose.y)
                return True
        for h in world.humans:
            if math.hypot(h.x - centre.x, h.y - centre.y) < near and _point_in_poly_dist(box, h.x, h.y) < 0.3:
                self.blocker = (h.x, h.y)
                return True
        for f in world.forklifts:
            if (
                f is not self
                and math.hypot(f.pose.x - centre.x, f.pose.y - centre.y) < near
                and polygons_overlap(box, f.corners())
            ):
                self.blocker = (f.pose.x, f.pose.y)
                return True
        return False

    def _swing_clear(self, world: World) -> bool:
        from openfleet.sim.world import _point_in_poly_dist

        rad = math.hypot(self.length / 2, self.width / 2) + 0.25
        for r in world.robots.values():
            close = math.hypot(r.pose.x - self.pose.x, r.pose.y - self.pose.y) < rad + r.radius
            if close and _point_in_poly_dist(r.footprint(), self.pose.x, self.pose.y) < rad:
                return False
        return all(math.hypot(h.x - self.pose.x, h.y - self.pose.y) > rad + 0.1 for h in world.humans)

    def _detour_away(self) -> None:
        g = self.layout.graph
        away = np.array([self.pose.x - self.blocker[0], self.pose.y - self.blocker[1]])
        # start from the nearest node on the free side (not the one behind the blocker)
        ahead = [
            n
            for n, (x, y) in g.nodes.items()
            if float(np.array([x - self.pose.x, y - self.pose.y]) @ away) > 0
        ]
        here = g.nearest_node(self.pose.x, self.pose.y, ahead or None)
        options = []
        for goal in self.targets:
            p = g.shortest_path(here, goal)
            if not p or len(p) < 2:
                continue
            nx, ny = g.nodes[p[1]]
            if float(np.array([nx - self.pose.x, ny - self.pose.y]) @ away) > 0:
                options.append(p)
        if options:
            p = options[int(self.rng.integers(len(options)))]
            self.path, self.node = p[1:], p[-1]
        else:
            self.path, self.node, self.wait = [], here, 6.0

    def step(self, dt: float, world: World) -> None:
        if self.wait > 0:
            self.wait -= dt
            return
        if not self.path:
            goal = self.targets[int(self.rng.integers(len(self.targets)))]
            p = self.layout.graph.shortest_path(self.node, goal) or [self.node]
            self.path = p[1:]
            self.node = goal
            if not self.path:
                self.wait = 5.0
            return
        tx, ty = self.layout.graph.nodes[self.path[0]]
        dx, dy = tx - self.pose.x, ty - self.pose.y
        dist = math.hypot(dx, dy)
        if dist < 0.1:
            self.path.pop(0)
            if not self.path:
                self.wait = float(self.rng.uniform(8, 30))
                self.v = 0.0
            return
        target_th = math.atan2(dy, dx)
        dth = wrap_angle(target_th - self.pose.theta)
        th = self.pose.theta + float(np.clip(dth, -1.2 * dt, 1.2 * dt))
        if abs(dth) > 0.05 and not self._swing_clear(world):
            th = self.pose.theta  # the tail would swing into someone: wait before turning
        blocked = self._blocked(world)
        self.blocked_for = self.blocked_for + dt if blocked else 0.0
        if self.blocked_for > 4.0:
            # a driver does not wait forever: back off toward a destination away from the blocker
            self.blocked_for = 0.0
            self._detour_away()
            return
        near_crossing = any(math.hypot(cx - self.pose.x, cy - self.pose.y) < 3.0 for cx, cy in self.crossings)
        cruise = min(self.vmax, 0.8) if near_crossing else self.vmax  # slow down at crossings
        want = 0.0 if blocked else (cruise if abs(dth) < 0.3 else 0.4)
        want = min(want, math.sqrt(2 * 0.8 * dist) + 0.3)
        self.v += float(np.clip(want - self.v, -2.0 * dt, 0.8 * dt))
        step = min(self.v * dt, dist)
        self.pose = Pose2D(
            self.pose.x + step * math.cos(th), self.pose.y + step * math.sin(th), wrap_angle(th)
        )


def spawn_humans(layout: Layout, n: int, rng: np.random.Generator) -> list[Human]:
    names = list(layout.ped_nodes)
    return [
        Human(
            f"H{i + 1}", layout, names[int(rng.integers(len(names)))], rng, "worker" if i % 4 else "visitor"
        )
        for i in range(n)
    ]


def spawn_forklifts(layout: Layout, n: int, rng: np.random.Generator) -> list[Forklift]:
    starts = ["S2", "A2C", "S4", "A1W"]
    return [Forklift(f"F{i + 1}", layout, starts[i % len(starts)], rng) for i in range(n)]
