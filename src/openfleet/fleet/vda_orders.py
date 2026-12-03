"""Builds the VDA 5050 `order` messages of a robot job: nodes with their actions and
station heading, edges with zone speed limits, and the released (base) / horizon split
decided by traffic control."""

from __future__ import annotations

from openfleet.fleet.model import Job
from openfleet.vda5050 import messages as vda
from openfleet.world.layout import Layout


def in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


class OrderBuilder:
    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        self.graph = layout.graph

    def edge_speed(self, a: str, b: str) -> float | None:
        """Lowest zone speed limit at the middle of the edge (None = robot's own limit)."""
        (xa, ya), (xb, yb) = self.graph.nodes[a], self.graph.nodes[b]
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        lim = None
        for z in self.layout.zones:
            if z.max_speed is not None and in_poly(mx, my, z.polygon):
                lim = z.max_speed if lim is None else min(lim, z.max_speed)
        return lim

    def node(self, job: Job, i: int, released: bool) -> dict:
        nid = job.route[i]
        x, y = self.graph.nodes[nid]
        theta = None
        if i in job.actions:
            for sid, st in self.layout.stations.items():
                if st.node == nid and st.load_pose:
                    theta = self.layout.station_node_pose(sid).theta
        return vda.node(nid, 2 * i, released, x, y, self.layout.map_id, theta, job.actions.get(i, []))

    def build(self, header: dict, job: Job, released: int, first: int) -> dict:
        """Order (or order update stitched at node index `first`) with nodes up to `released` in the base."""
        nodes = [self.node(job, i, i <= released) for i in range(first, len(job.route))]
        edges = []
        for i in range(first, len(job.route) - 1):
            a, b = job.route[i], job.route[i + 1]
            edges.append(
                vda.edge(
                    self.graph.edge_id(a, b),
                    2 * i + 1,
                    i + 1 <= released,
                    self.edge_speed(a, b),
                    0.5,
                    self.graph.dist(a, b),
                )
            )
        return vda.order(
            header,
            job.order_id,
            job.update_id,
            nodes,
            edges,
            f"{job.kind} {job.task_id or job.station or ''}".strip(),
        )
