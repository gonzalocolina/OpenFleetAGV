"""Fidelity of the dispatch plant.

`abstract` is the original event-driven plant: travel time is the lane graph plus
a flat congestion penalty. `floor` keeps that plant and adds the waits that
dominate the full simulation, as a schedule drawn once per seed (common random
numbers, so two dispatchers face the same people and the same docking luck):

* short occupations of junction nodes (someone standing where a robot has to turn);
* rare long stalls, which also queue any robot whose lanes overlap the stuck one
  and add the replan delay the fleet manager pays after `pathBlocked`;
* geometric docking retries, at about the full-simulation failure rate.

It is not the pedestrian physics. A robot in `floor` can be late for the same
reason the full simulation is late, which is what training and comparison need.
The full simulation remains the measurement.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from openfleet.world.layout import RouteGraph


@dataclass(frozen=True, slots=True)
class Fidelity:
    name: str = "abstract"
    short_per_hour: float = 0.0
    short_median_s: float = 8.0
    short_sigma: float = 0.45
    short_cap_s: float = 25.0
    long_per_hour: float = 0.0
    long_min_s: float = 25.0
    long_max_s: float = 90.0
    replan_after_s: float = 20.0
    replan_penalty_s: float = 12.0
    queue_cap_s: float = 90.0
    dock_fail_p: float = 0.0
    dock_retry_s: float = 20.0
    max_dock_retries: int = 2

    @staticmethod
    def resolve(value: Fidelity | str) -> Fidelity:
        if isinstance(value, Fidelity):
            return value
        if value == "abstract":
            return ABSTRACT
        if value == "floor":
            return FLOOR
        raise ValueError(f"unknown fidelity {value!r} (abstract or floor)")


ABSTRACT = Fidelity("abstract")
FLOOR = Fidelity(
    "floor",
    short_per_hour=30.0,
    short_median_s=8.0,
    short_sigma=0.45,
    short_cap_s=25.0,
    long_per_hour=0.35,
    long_min_s=25.0,
    long_max_s=90.0,
    replan_after_s=20.0,
    replan_penalty_s=12.0,
    queue_cap_s=90.0,
    dock_fail_p=0.03,
    dock_retry_s=20.0,
    max_dock_retries=2,
)


def junction_nodes(graph: RouteGraph) -> list[str]:
    """Nodes where a robot turns or chooses a lane — the places people block a rotation."""
    incoming: dict[str, list[str]] = defaultdict(list)
    for a, b in graph.edges:
        incoming[b].append(a)
        if (a, b) not in graph.oneway:
            incoming[a].append(b)
    out: list[str] = []
    for node in graph.nodes:
        preds = incoming.get(node, [])
        succs = [m for m, _ in graph.adjacency[node]]
        if len(succs) >= 2 or len(preds) >= 2:
            out.append(node)
            continue
        if len(preds) == 1 and len(succs) == 1:
            (x0, y0), (x1, y1) = graph.nodes[preds[0]], graph.nodes[node]
            (x2, y2) = graph.nodes[succs[0]]
            h0 = math.atan2(y1 - y0, x1 - x0)
            h1 = math.atan2(y2 - y1, x2 - x1)
            turn = abs((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)
            if turn > 0.5:
                out.append(node)
    return sorted(out)


class FloorModel:
    """Obstruction schedule and docking luck for one shift. Empty when fidelity is abstract."""

    def __init__(
        self, fidelity: Fidelity, graph: RouteGraph, duration: float, seed: int, n_tasks: int
    ) -> None:
        self.fidelity = fidelity
        self.retries: list[tuple[int, int]] = [(0, 0)] * n_tasks
        self.by_node: dict[str, list[tuple[float, float]]] = {}
        self.episodes = 0
        if fidelity.name == "abstract":
            return
        rng = np.random.default_rng(seed + 7919)
        for node in junction_nodes(graph):
            spans = _episodes(
                rng, duration, fidelity.short_per_hour, fidelity.short_median_s, fidelity.short_sigma
            )
            spans = [(t0, t0 + min(dur, fidelity.short_cap_s)) for t0, dur in spans]
            spans += _uniform_episodes(
                rng, duration, fidelity.long_per_hour, fidelity.long_min_s, fidelity.long_max_s
            )
            spans.sort()
            if spans:
                self.by_node[node] = spans
                self.episodes += len(spans)
        draw = np.random.default_rng(seed + 104729)
        self.retries = [_retries(draw, fidelity) for _ in range(n_tasks)]

    def wait_at(self, node: str, t: float) -> float:
        """Seconds a robot arriving at `node` at time `t` stands still."""
        wait = 0.0
        for t0, t1 in self.by_node.get(node, ()):
            if t < t0:
                break
            if t < t1:
                wait = max(wait, t1 - t)
        return wait

    def travel_extra(
        self,
        path: Sequence[str],
        depart: float,
        travel_s: float,
        graph: RouteGraph,
        lanes: frozenset,
        peers: Mapping,
        robot_id: str,
    ) -> tuple[float, float]:
        """(seconds added to this trip, absolute time until which this robot blocks `lanes`)."""
        if self.fidelity.name == "abstract" or travel_s <= 0 or len(path) < 2:
            return 0.0, depart
        lengths = [graph.dist(a, b) for a, b in zip(path, path[1:], strict=False)]
        total = sum(lengths) or 1.0
        t = depart
        extra = 0.0
        block_until = depart
        for seg, node in zip(lengths, path[1:], strict=False):
            t += travel_s * (seg / total)
            wait = self.wait_at(node, t)
            if wait <= 0:
                continue
            extra += wait
            t += wait
            if wait >= self.fidelity.replan_after_s:
                extra += self.fidelity.replan_penalty_s
                t += self.fidelity.replan_penalty_s
                block_until = max(block_until, t)
        queue = 0.0
        for other in peers.values():
            if other.id == robot_id or other.hold_until <= depart or not other.lanes:
                continue
            if lanes.isdisjoint(other.lanes):
                continue
            queue = max(queue, other.hold_until - depart)
        return extra + min(queue, self.fidelity.queue_cap_s), block_until


def _episodes(rng: np.random.Generator, duration: float, per_hour: float, median: float, sigma: float):
    if per_hour <= 0:
        return []
    spans = []
    t = 0.0
    while t < duration:
        t += float(rng.exponential(3600.0 / per_hour))
        if t >= duration:
            break
        dur = float(rng.lognormal(math.log(median), sigma))
        spans.append((t, dur))
    return spans


def _uniform_episodes(rng: np.random.Generator, duration: float, per_hour: float, lo: float, hi: float):
    if per_hour <= 0:
        return []
    spans = []
    t = 0.0
    while t < duration:
        t += float(rng.exponential(3600.0 / per_hour))
        if t >= duration:
            break
        spans.append((t, t + float(rng.uniform(lo, hi))))
    return spans


def _retries(rng: np.random.Generator, fidelity: Fidelity) -> tuple[int, int]:
    def draw() -> int:
        n = 0
        while n < fidelity.max_dock_retries and float(rng.random()) < fidelity.dock_fail_p:
            n += 1
        return n

    return draw(), draw()
