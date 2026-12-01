"""Traffic control by node reservation (the VDA 5050 base/horizon mechanism).

Each robot follows a route on the lane graph. The fleet manager only *releases*
(base) the next nodes that the robot could reserve exclusively; the rest of the
route stays as horizon. Holding the destination node of an edge before entering
it rules out head-on conflicts on lanes; following robots keep their distance
because a node is freed only once the previous robot has cleared it.

Deadlocks (circular waits) are detected on the wait-for graph and resolved by
re-routing one of the robots around the nodes held by the others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from openfleet.world.layout import RouteGraph


@dataclass
class Route:
    nodes: list[str]  # full route, first = node where the robot was when it started
    progress: int = 0  # index of the last traversed node
    released: int = 0  # index of the last released node
    waiting_for: str | None = None  # robot id blocking the next release
    waiting_since: float | None = None
    station_nodes: set[int] = field(default_factory=set)


class TrafficManager:
    def __init__(
        self,
        graph: RouteGraph,
        lookahead_nodes: int = 4,
        lookahead_m: float = 9.0,
        conflict_radius: float = 2.6,
    ) -> None:
        self.graph = graph
        self.lookahead_nodes = lookahead_nodes
        self.lookahead_m = lookahead_m
        self.holder: dict[str, str] = {}  # node -> robot id
        self.routes: dict[str, Route] = {}
        self.positions: dict[str, tuple[float, float]] = {}
        self.parked: dict[str, str] = {}  # robot -> node it stands on when idle
        # conflict zones between *lane* nodes only: station nodes are dead ends that parked/charging
        # robots hold for a long time and must not block the lane next to them
        deg: dict[str, int] = {n: 0 for n in graph.nodes}
        for a, b in graph.edges:
            deg[a] += 1
            deg[b] += 1
        lane = [n for n, d in deg.items() if d >= 2]
        self.dead_ends = {n for n, d in deg.items() if d == 1}
        self.conflicts: dict[str, list[str]] = {n: [] for n in graph.nodes}
        for a in lane:
            self.conflicts[a] = [
                b for b in lane if b != a and math.dist(graph.nodes[a], graph.nodes[b]) < conflict_radius
            ]

    # ----------------------------------------------------------------- queries
    def held_by(self, robot: str) -> set[str]:
        return {n for n, r in self.holder.items() if r == robot}

    def free_for(self, node: str, robot: str) -> bool:
        h = self.holder.get(node)
        return h is None or h == robot

    # ----------------------------------------------------------------- updates
    def set_route(self, robot: str, nodes: list[str]) -> Route:
        r = Route(nodes)
        self.routes[robot] = r
        self.parked.pop(robot, None)
        return r

    def clear_route(self, robot: str, stand_node: str | None) -> None:
        self.routes.pop(robot, None)
        if stand_node:
            self.parked[robot] = stand_node

    def update_position(self, robot: str, x: float, y: float, progress_node_idx: int | None = None) -> None:
        self.positions[robot] = (x, y)
        r = self.routes.get(robot)
        if r is not None and progress_node_idx is not None:
            r.progress = max(r.progress, progress_node_idx)

    def _near(self, robot: str, node: str, radius: float) -> bool:
        if robot not in self.positions:
            return True
        x, y = self.positions[robot]
        nx, ny = self.graph.nodes[node]
        return math.hypot(nx - x, ny - y) < radius

    def recompute(self, robot_radius: dict[str, float]) -> dict[str, int]:
        """Recompute reservations. Returns {robot: new released index} for robots whose base grew."""
        desired: dict[str, list[str]] = {}
        # 1) nodes each robot must keep: around its position and its released base still ahead
        for rid, r in self.routes.items():
            keep = []
            rad = robot_radius.get(rid, 1.0) + 0.6
            for i, n in enumerate(r.nodes[: r.released + 1]):
                if i >= r.progress or self._near(rid, n, rad):
                    keep.append(n)
            desired[rid] = keep
        for rid, n in self.parked.items():
            desired.setdefault(rid, []).append(n)
        # also keep any node the robot physically overlaps (e.g. just left a node)
        for rid in list(desired):
            rad = robot_radius.get(rid, 1.0) + 0.3
            for n in self.held_by(rid):
                if n not in desired[rid] and self._near(rid, n, rad):
                    desired[rid].append(n)
        self.holder = {}
        for rid, nodes in desired.items():
            for n in nodes:
                self.holder.setdefault(n, rid)
        # 2) try to extend each robot's base
        grown: dict[str, int] = {}
        for rid, r in sorted(self.routes.items(), key=lambda kv: kv[1].waiting_since or 0.0):
            start = r.released
            new_rel = r.released
            r.waiting_for = None
            # distance already released ahead of the robot
            dist = sum(
                self.graph.dist(a, b)
                for a, b in zip(
                    r.nodes[r.progress : r.released], r.nodes[r.progress + 1 : r.released + 1], strict=False
                )
            )
            for i in range(r.released + 1, len(r.nodes)):
                n = r.nodes[i]
                if i - r.progress > self.lookahead_nodes and dist > self.lookahead_m:
                    break
                h = self.holder.get(n)
                if h is None or h == rid:
                    # nodes closer than a robot length form one conflict zone (a robot standing or
                    # turning on one of them would overlap a robot on the other)
                    h = next(
                        (self.holder[c] for c in self.conflicts[n] if self.holder.get(c) not in (None, rid)),
                        None,
                    )
                if (h is None or h == rid) and i + 1 < len(r.nodes) and r.nodes[i + 1] in self.dead_ends:
                    # never queue on the access node of a dead-end spur someone else is in: that robot
                    # has to leave through this very node
                    occ = self.holder.get(r.nodes[i + 1])
                    if occ not in (None, rid):
                        h = occ
                if h is not None and h != rid:
                    r.waiting_for = h
                    break
                self.holder[n] = rid
                dist += self.graph.dist(r.nodes[i - 1], n)
                new_rel = i
                if i in r.station_nodes:
                    break  # never release beyond a docking node in one go
            if new_rel > start:
                r.released = new_rel
                grown[rid] = new_rel
        return grown

    def mark_waiting(self, now: float) -> None:
        for r in self.routes.values():
            if r.waiting_for is not None and r.released <= r.progress:
                r.waiting_since = r.waiting_since or now
            else:
                r.waiting_since = None

    def find_deadlock(self) -> list[str] | None:
        """Return a cycle of robots waiting on each other, if any."""
        wait = {
            rid: r.waiting_for for rid, r in self.routes.items() if r.waiting_for and r.released <= r.progress
        }
        # parked robots never wait: a waiter blocked by a parked robot is not a deadlock but a blockage
        for start in wait:
            seen = [start]
            cur = wait.get(start)
            while cur is not None and cur not in seen:
                seen.append(cur)
                cur = wait.get(cur)
            if cur is not None and cur in seen:
                return seen[seen.index(cur) :]
        return None
