"""Scripted drivers for mapping and evaluation runs in the simulator.

`RouteDriver` stands in for a person with a joystick: it follows lanes of the route
graph using **ground truth**, "sees" nearby traffic, steers around people and turns
back when a lane is blocked. It only generates motion; SLAM and localisation never
receive anything but odometry and lidar scans.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable

import cv2
import numpy as np

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.sim.world import World

LATERAL_OFFSETS = (0.0, 0.5, -0.5, 0.8, -0.8, 1.05, -1.05)
GRID_RES = 0.1


class RouteDriver:
    """Follow node paths of the lane graph with simple local obstacle avoidance."""

    def __init__(
        self,
        world: World,
        robot_id: str,
        next_goal: Callable[[str], str | None],
        speed: float = 1.0,
    ) -> None:
        self.world, self.robot_id, self.next_goal, self.speed = world, robot_id, next_goal, speed
        self.graph = world.layout.graph
        self.done = False
        self.visited_edges: set[frozenset[str]] = set()
        self.avoid: dict[frozenset[str], float] = {}
        # static obstacles inflated by the robot half width, for choosing the side to pass on
        half_width = world.robots[robot_id].spec.width / 2
        radius = int(round((half_width + 0.1) / GRID_RES))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        self.inflated = cv2.dilate(world.layout.occupancy_grid(GRID_RES), disk)
        self.reset()

    def reset(self) -> None:
        """Restart from the node nearest to the robot (also used after teleporting it)."""
        p = self.world.robots[self.robot_id].pose
        self.node = self.graph.nearest_node(p.x, p.y)
        self.path: list[str] = []
        self.offset = 0.0
        self.blocked_time = 0.0
        self.retreat_time = 0.0
        self.escape = (0.0, 0.0)
        self.escape_hold = 0.0

    # ------------------------------------------------------------------ perception (ground truth)
    def _strip_clear(self, a: np.ndarray, u: np.ndarray, along: float, length: float, offset: float) -> bool:
        """Is the strip parallel to the lane, shifted by `offset`, free a few metres ahead?"""
        w = self.world
        r = w.robots[self.robot_id]
        normal = np.array([-u[1], u[0]])
        if offset != 0.0:
            stop = max(min(along + 2.0, length), min(along + 0.6, length))
            s = np.linspace(min(max(along, 0.0) + 0.4, stop), stop, 6)
            samples = a + u * s[:, None] + normal * offset
            h, wid = self.inflated.shape
            cells = np.floor(samples / GRID_RES).astype(int)
            if self.inflated[np.clip(cells[:, 1], 0, h - 1), np.clip(cells[:, 0], 0, wid - 1)].any():
                return False
        lateral = float((np.array([r.pose.x, r.pose.y]) - a) @ normal)
        movers = [(hu.x, hu.y, 0.25, 0.25) for hu in w.humans]
        movers += [(f.pose.x, f.pose.y, 1.2, 0.2) for f in w.forklifts]
        movers += [(o.pose.x, o.pose.y, o.spec.length / 2, 0.15) for o in w.robots.values() if o.id != r.id]
        reach = r.spec.length / 2 + 3.0
        for x, y, radius, margin in movers:
            rel = np.array([x, y]) - a
            ahead = float(rel @ u) - along
            if not -0.2 < ahead < reach + radius:
                continue
            side = float(rel @ normal)
            clearance = r.spec.width / 2 + radius + margin
            # both where we are heading and, very close by, where we are now
            if abs(side - offset) < clearance or (
                ahead < 0.8 + radius and abs(side - lateral) < clearance - 0.2
            ):
                return False
        return True

    def _escape_command(self) -> tuple[float, float]:
        """The short manoeuvre that moves furthest without touching anything."""
        w = self.world
        r = w.robots[self.robot_id]
        a = np.array(self.graph.nodes[self.node])
        b = np.array(self.graph.nodes[self.path[0]]) if self.path else a
        best, best_cost = (0.0, 0.0), math.inf
        for v, om in [(v, om) for v in (-0.25, 0.25) for om in (-0.4, 0.0, 0.4)]:
            pose, free = r.pose, 0.0
            for _ in range(6):
                th = pose.theta + om * 0.25
                pose = Pose2D(pose.x + v * 0.25 * math.cos(th), pose.y + v * 0.25 * math.sin(th), th)
                if w._collides(r, pose) is not None:
                    break
                free += 0.25
            if free == 0.0:
                continue
            ab = b - a
            along = np.clip(np.dot([pose.x - a[0], pose.y - a[1]], ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
            off_lane = float(np.linalg.norm(a + along * ab - [pose.x, pose.y]))
            cost = off_lane - 0.6 * free + (0.05 if v > 0 else 0.0)
            if cost < best_cost:
                best, best_cost = (v, om), cost
        return best

    # ------------------------------------------------------------------ routing
    def route(self, start: str, goal: str) -> list[str]:
        """Shortest path that stays off recently blocked lanes when there is another way."""
        now = self.world.t
        banned = {e for e, until in self.avoid.items() if until > now}
        for excluded in (banned, set()):
            queue = [(0.0, start, [start])]
            seen: set[str] = set()
            while queue:
                cost, node, path = heapq.heappop(queue)
                if node == goal:
                    return path
                if node in seen:
                    continue
                seen.add(node)
                for nxt, length in self.graph.adjacency[node]:
                    if nxt not in seen and frozenset((node, nxt)) not in excluded:
                        heapq.heappush(queue, (cost + length, nxt, [*path, nxt]))
        return []

    def _turn_back(self) -> None:
        """Head for the other end of this lane and avoid the lane for a while."""
        if self.path:
            target = self.path[0]
            if target != self.node:
                self.avoid[frozenset((self.node, target))] = self.world.t + 60.0
                self.node, self.path = target, [self.node]
            else:
                self.path = []
        self.blocked_time = 0.0

    # ------------------------------------------------------------------ control
    def step(self, dt: float) -> None:
        r = self.world.robots[self.robot_id]
        if self.retreat_time > 0.0:
            self.retreat_time -= dt
            self.escape_hold -= dt
            if self.escape_hold <= 0.0:
                self.escape, self.escape_hold = self._escape_command(), 1.0
            self.world.set_cmd(self.robot_id, *self.escape)
            if self.retreat_time <= 0.0:
                r.blocked_by = None
                self._turn_back()
            return
        if not self.path:
            goal = self.next_goal(self.node)
            if goal is None:
                self.done = True
                self.world.set_cmd(self.robot_id, 0.0, 0.0)
                return
            self.path = self.route(self.node, goal)[1:]
            if not self.path:
                self.world.set_cmd(self.robot_id, 0.0, 0.0)
                return
        a = np.array(self.graph.nodes[self.node])
        b = np.array(self.graph.nodes[self.path[0]])
        pos = np.array([r.pose.x, r.pose.y])
        length = float(np.linalg.norm(b - a))
        u = (b - a) / length if length > 0.1 else np.zeros(2)
        along = float((pos - a) @ u)
        to_target = float(np.linalg.norm(b - pos))
        if to_target < 0.25 or (length > 0.1 and along > length - 0.2 and to_target < 1.3):
            reached = self.path.pop(0)
            if reached != self.node:
                self.visited_edges.add(frozenset((self.node, reached)))
            self.node = reached
            return

        # pure pursuit towards a look-ahead point, shifted sideways to pass obstacles
        if length > 0.1:
            base = a + u * min(max(along, 0.0) + 1.0, length)
        else:
            base = b
        normal = np.array([-u[1], u[0]])
        candidates = sorted(LATERAL_OFFSETS, key=lambda o: abs(o) + 0.3 * abs(o - self.offset))
        offset = next((o for o in candidates if self._strip_clear(a, u, along, length, o)), None)
        blocked = offset is None or (r.blocked_by is not None and r.v == 0.0)
        if blocked:
            self.blocked_time += dt
            if self.blocked_time > 4.0:
                self.blocked_time = 0.0
                self.retreat_time, self.escape_hold = 3.0, 0.0
                r.blocked_by = None
                return
        else:
            self.blocked_time = 0.0
        if offset is None:
            self.world.set_cmd(self.robot_id, 0.0, 0.0)
            return
        self.offset = offset
        target = base + normal * offset
        error = float(wrap_angle(math.atan2(target[1] - pos[1], target[0] - pos[0]) - r.pose.theta))
        if abs(error) > 0.5:
            v, om = 0.0, float(np.clip(1.8 * error, -0.8, 0.8))
        else:
            v = min(self.speed, 0.25 + 0.8 * to_target) * max(0.3, 1.0 - 1.5 * abs(error))
            om = float(np.clip(2.0 * max(v, 0.3) * math.sin(error) / 0.7, -0.9, 0.9))
        self.world.set_cmd(self.robot_id, v, om)


class CoverageGoals:
    """Goal generator that drives every lane of the graph and then returns to the start."""

    def __init__(self, world: World, start: str) -> None:
        self.graph = world.layout.graph
        self.start = start
        self.pending = [frozenset(e) for e in self.graph.edges]
        self.driver: RouteDriver | None = None
        self.queue: list[str] = []
        self.returning = False

    def __call__(self, node: str) -> str | None:
        assert self.driver is not None
        self.pending = [e for e in self.pending if e not in self.driver.visited_edges]
        if self.queue:
            return self.queue.pop(0)
        if not self.pending:
            if self.returning or node == self.start:
                return None
            self.returning = True
            return self.start
        # nearest uncovered lane (not recently blocked): drive to its closer end, then across it
        now = self.driver.world.t
        available = [e for e in self.pending if self.driver.avoid.get(e, 0.0) <= now] or self.pending

        def cost(edge: frozenset[str]) -> tuple[float, str, str]:
            a, b = sorted(edge)
            da = self.graph.path_length(self.graph.shortest_path(node, a) or [])
            db = self.graph.path_length(self.graph.shortest_path(node, b) or [])
            return (da, a, b) if da <= db else (db, b, a)

        _, first, second = min(cost(e) for e in available)
        if first == node:
            return second
        self.queue = [second]
        return first


class RandomGoals:
    """Endless random destinations on the graph."""

    def __init__(self, world: World, rng: np.random.Generator) -> None:
        self.names = list(world.layout.graph.nodes)
        self.rng = rng

    def __call__(self, node: str) -> str:
        while True:
            goal = self.names[int(self.rng.integers(len(self.names)))]
            if goal != node:
                return goal
