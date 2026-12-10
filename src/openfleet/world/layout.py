"""Static description of the simulated warehouse ("nave").

The committed file `maps/hall_1.layout.json` is what the simulator, the robots,
the fleet manager, the dashboard and the ROS 2 bridge load. `build_hall_1` is
the editor: change it, run `export_default_layout()`, and commit the JSON.
`operations` in that file is plant configuration that used to live as constants
(demand profile, conflict-zone radius).

Frame: origin at the south-west inner corner of the hall, x east, y north, metres.

Hall 50 m x 30 m:
  * south band   docks DOCK_1..4 with inbound pallets
  * centre-west  4 rows of 6 m high racking with a cross aisle
  * east         production lines LINE_1..3 (conveyors with operators)
  * north        chargers CHG_1..3, parking PARK_1..3, floor storage STORE_1..4, kitting KIT_1..2
  * line-side    cart supermarkets SUP_1..2 between the rack block and the lines
"""

from __future__ import annotations

import copy
import heapq
import json
import math
import os
from dataclasses import asdict, dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from openfleet.common.geometry import Pose2D, polygon_segments, rect_corners

# Load geometry (EUR pallet 1200 x 800 x 144 mm, kitting cart 1000 x 800 x 900 mm)
PALLET_LENGTH, PALLET_WIDTH, PALLET_HEIGHT = 1.2, 0.8, 0.144
CART_LENGTH, CART_WIDTH, CART_HEIGHT = 1.0, 0.8, 0.9

# Distance between the pre-dock node and the final load-handling pose.
DOCKING_RUN = 2.0


@dataclass(slots=True)
class Box:
    """Static oriented box obstacle. `length` along local x, `width` along local y."""

    id: str
    kind: str  # wall | rack | column | conveyor | charger | kitting | dock_door
    x: float
    y: float
    length: float
    width: float
    theta: float = 0.0
    height: float = 1.0

    def corners(self) -> np.ndarray:
        return rect_corners(self.x, self.y, self.length, self.width, self.theta)


@dataclass(slots=True)
class Station:
    """A place where robots handle loads or charge.

    `node` is the route-graph node of the pre-dock pose (also used as the VDA 5050
    order's final node). `load_pose` is the nominal pose of the load (pallet/cart
    centre, theta = direction in which forks enter, pointing *into* the load).
    """

    id: str
    kind: str  # dock | line | store | charger | kit | lineside | park
    node: str
    label_es: str
    label_en: str
    aliases: list[str] = field(default_factory=list)
    load_kind: str = "pallet"  # pallet | cart | none
    load_pose: tuple[float, float, float] | None = None


@dataclass(slots=True)
class Zone:
    """VDA 5050 v3 style zone (polygon) with an optional speed limit."""

    id: str
    kind: str  # speed_limit | pedestrian | docking
    polygon: list[tuple[float, float]]
    max_speed: float | None = None


@dataclass
class RouteGraph:
    """Lane graph used for VDA 5050 orders and traffic control.

    Edges are two-way unless listed in `oneway` (then only a -> b), which is how the
    hall's circulation scheme rules out head-on encounters on single lanes.
    """

    nodes: dict[str, tuple[float, float]]
    edges: list[tuple[str, str]]
    oneway: set[tuple[str, str]] = field(default_factory=set)

    @cached_property
    def adjacency(self) -> dict[str, list[tuple[str, float]]]:
        adj: dict[str, list[tuple[str, float]]] = {n: [] for n in self.nodes}
        for a, b in self.edges:
            d = self.dist(a, b)
            adj[a].append((b, d))
            if (a, b) not in self.oneway:
                adj[b].append((a, d))
        return adj

    def dist(self, a: str, b: str) -> float:
        (xa, ya), (xb, yb) = self.nodes[a], self.nodes[b]
        return math.hypot(xa - xb, ya - yb)

    @staticmethod
    def edge_id(a: str, b: str) -> str:
        return f"{a}--{b}"

    def shortest_path(self, start: str, goal: str, blocked: set[str] | None = None) -> list[str] | None:
        """A* over the lane graph. `blocked` nodes are avoided (except start/goal)."""
        blocked = blocked or set()
        gx, gy = self.nodes[goal]
        open_set: list[tuple[float, float, str]] = [(0.0, 0.0, start)]
        came: dict[str, str] = {}
        g = {start: 0.0}
        while open_set:
            _, cost, n = heapq.heappop(open_set)
            if n == goal:
                path = [n]
                while n in came:
                    n = came[n]
                    path.append(n)
                return path[::-1]
            if cost > g.get(n, math.inf):
                continue
            for m, d in self.adjacency[n]:
                if m in blocked and m != goal:
                    continue
                c = cost + d
                if c < g.get(m, math.inf):
                    g[m] = c
                    came[m] = n
                    x, y = self.nodes[m]
                    heapq.heappush(open_set, (c + math.hypot(x - gx, y - gy), c, m))
        return None

    def path_length(self, path: list[str]) -> float:
        return sum(self.dist(a, b) for a, b in zip(path, path[1:], strict=False))

    def nearest_node(self, x: float, y: float, candidates: list[str] | None = None) -> str:
        names = candidates or list(self.nodes)
        return min(names, key=lambda n: math.hypot(self.nodes[n][0] - x, self.nodes[n][1] - y))

    def distance_matrix(self, names: list[str]) -> np.ndarray:
        """All-pairs shortest-path distances between the given nodes (Dijkstra from each)."""
        out = np.zeros((len(names), len(names)))
        for i, s in enumerate(names):
            dist = {s: 0.0}
            pq = [(0.0, s)]
            while pq:
                d, n = heapq.heappop(pq)
                if d > dist[n]:
                    continue
                for m, w in self.adjacency[n]:
                    if d + w < dist.get(m, math.inf):
                        dist[m] = d + w
                        heapq.heappush(pq, (d + w, m))
            out[i] = [dist.get(t, math.inf) for t in names]
        return out


@dataclass
class Layout:
    width: float
    height: float
    boxes: list[Box]
    stations: dict[str, Station]
    graph: RouteGraph
    zones: list[Zone]
    ped_nodes: dict[str, tuple[float, float]]
    ped_edges: list[tuple[str, str]]
    map_id: str = "hall_1"
    operations: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ queries
    @cached_property
    def segments(self) -> np.ndarray:
        """All static obstacle outlines as segments (N,4) — used by lidar raytracing."""
        return np.vstack([polygon_segments(b.corners()) for b in self.boxes])

    def station(self, sid: str) -> Station:
        return self.stations[sid]

    def station_node_pose(self, sid: str) -> Pose2D:
        """Pre-dock pose: on the station node, facing the load."""
        st = self.stations[sid]
        x, y = self.graph.nodes[st.node]
        if st.load_pose is None:
            return Pose2D(x, y, 0.0)
        lx, ly, _ = st.load_pose
        return Pose2D(x, y, math.atan2(ly - y, lx - x))

    def occupancy_grid(self, resolution: float = 0.05) -> np.ndarray:
        """Ground-truth occupancy (uint8, 1 = occupied), row 0 = y 0 (south). Evaluation only."""
        import cv2

        h, w = int(round(self.height / resolution)), int(round(self.width / resolution))
        grid = np.zeros((h, w), np.uint8)
        for b in self.boxes:
            pts = np.round(b.corners() / resolution).astype(np.int32)
            cv2.fillPoly(grid, [pts], 1)
        return grid

    def resolve_location(self, text: str) -> str | None:
        """Map a free-text location ("muelle 2", "line 3", "DOCK_2") to a station id."""
        t = " ".join(text.lower().replace("_", " ").replace("-", " ").split())
        for sid, st in self.stations.items():
            keys = {sid.lower().replace("_", " "), st.label_es.lower(), st.label_en.lower(), *st.aliases}
            if t in keys:
                return sid
        return None

    def to_dict(self) -> dict:
        return {
            "mapId": self.map_id,
            "width": self.width,
            "height": self.height,
            "boxes": [asdict(b) for b in self.boxes],
            "stations": {k: asdict(v) for k, v in self.stations.items()},
            "nodes": {k: list(v) for k, v in self.graph.nodes.items()},
            "edges": [list(e) for e in self.graph.edges],
            "oneway": [list(e) for e in sorted(self.graph.oneway)],
            "zones": [asdict(z) for z in self.zones],
            "pedNodes": {k: list(v) for k, v in self.ped_nodes.items()},
            "pedEdges": [list(e) for e in self.ped_edges],
            "operations": self.operations,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Layout:
        stations = {}
        for raw in data["stations"].values():
            st = dict(raw)
            if st.get("load_pose") is not None:
                st["load_pose"] = tuple(st["load_pose"])
            stations[st["id"]] = Station(**st)
        return cls(
            width=float(data["width"]),
            height=float(data["height"]),
            boxes=[Box(**b) for b in data["boxes"]],
            stations=stations,
            graph=RouteGraph(
                nodes={k: (float(v[0]), float(v[1])) for k, v in data["nodes"].items()},
                edges=[(a, b) for a, b in data["edges"]],
                oneway={(a, b) for a, b in data.get("oneway", [])},
            ),
            zones=[
                Zone(
                    z["id"],
                    z["kind"],
                    [(float(p[0]), float(p[1])) for p in z["polygon"]],
                    z.get("max_speed"),
                )
                for z in data["zones"]
            ],
            ped_nodes={k: (float(v[0]), float(v[1])) for k, v in data.get("pedNodes", {}).items()},
            ped_edges=[(a, b) for a, b in data.get("pedEdges", [])],
            map_id=data.get("mapId", "hall_1"),
            operations=copy.deepcopy(data.get("operations") or {}),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


def _num_words(n: int) -> list[str]:
    es = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis"]
    en = ["zero", "one", "two", "three", "four", "five", "six"]
    return [str(n), es[n], en[n]]


def _aliases(prefixes: list[str], n: int) -> list[str]:
    return [f"{p} {w}" for p in prefixes for w in _num_words(n)]


def _subdivide(
    nodes: dict[str, tuple[float, float]],
    edges: list[tuple[str, str]],
    max_len: float,
    keep: set[str],
    oneway: set[tuple[str, str]],
) -> None:
    """Split long lane edges with intermediate nodes (finer-grained traffic reservations)."""
    out: list[tuple[str, str]] = []
    new_oneway: set[tuple[str, str]] = set()
    for a, b in edges:
        directed = (a, b) in oneway
        (xa, ya), (xb, yb) = nodes[a], nodes[b]
        n = int(math.ceil(math.hypot(xb - xa, yb - ya) / max_len))
        if n <= 1 or a in keep or b in keep:
            out.append((a, b))
            if directed:
                new_oneway.add((a, b))
            continue
        prev = a
        for k in range(1, n):
            mid = f"{a}_{b}_{k}"
            nodes[mid] = (xa + (xb - xa) * k / n, ya + (yb - ya) * k / n)
            out.append((prev, mid))
            if directed:
                new_oneway.add((prev, mid))
            prev = mid
        out.append((prev, b))
        if directed:
            new_oneway.add((prev, b))
    edges[:] = out
    oneway.clear()
    oneway.update(new_oneway)


def hall_operations() -> dict:
    """Plant configuration for the reference hall: demand and traffic geometry.

    These numbers used to be module constants in the dispatcher and the traffic
    manager. They travel with the layout so another hall can carry its own.
    """
    return {
        "conflictRadius": 2.6,  # metres; lane nodes closer than this are one reservation
        "demand": {
            "flows": [
                {"source": "dock", "destination": "store", "perHour": 20.0},
                {"source": "dock", "destination": "line", "perHour": 10.0},
                {"source": "store", "destination": "line", "perHour": 24.0},
                {"source": "kit", "destination": "lineside", "perHour": 20.0},
                {"source": "lineside", "destination": "kit", "perHour": 20.0},
            ],
            "hourlyProfile": [0.85, 1.20, 1.15, 0.80, 0.70, 1.05, 1.30, 0.95],
        },
        # stations that hold a load at the start, stations the fleet boots on (in fleet order),
        # the aisles the manual forklifts work, and the node the commissioning (mapping) run starts on
        "initialStock": ["STORE_1", "STORE_2", "LINE_1", "KIT_1", "KIT_2", "SUP_1"],
        "robotStarts": ["CHG_1", "CHG_2", "CHG_3", "PARK_1", "PARK_2", "PARK_3"],
        "forkliftAisles": [{"y": y, "x": [6.4, 15.3]} for y in (16.9, 12.7, 21.1)],
        "mappingStart": "SW",
    }


def build_hall_1() -> Layout:
    """Generate the reference hall. The running system loads the exported JSON."""
    W, H = 50.0, 30.0
    boxes: list[Box] = []
    t = 0.3  # wall thickness
    boxes += [
        Box("wall_s", "wall", W / 2, -t / 2, W + 2 * t, t, 0, 8),
        Box("wall_n", "wall", W / 2, H + t / 2, W + 2 * t, t, 0, 8),
        Box("wall_w", "wall", -t / 2, H / 2, t, H, 0, 8),
        Box("wall_e", "wall", W + t / 2, H / 2, t, H, 0, 8),
    ]
    # Structural columns give SLAM extra features in the open areas.
    for i, (cx, cy) in enumerate([(11, 8.2), (23, 8.2), (35, 8.2), (35, 17.0), (12.0, 29.4), (35.0, 27.6)]):
        boxes.append(Box(f"column_{i + 1}", "column", cx, cy, 0.4, 0.4, 0, 8))
    # Dock doors (closed shutters, slightly recessed into the south wall)
    dock_x = [8.0, 14.0, 20.0, 26.0]
    for i, x in enumerate(dock_x):
        boxes.append(Box(f"dock_door_{i + 1}", "dock_door", x, 0.1, 3.0, 0.2, 0, 4))
    # Racking: 4 rows x 2 segments, separated by a 3 m cross aisle at x = 18
    rack_y = [10.6, 14.8, 19.0, 23.2]
    for r, y in enumerate(rack_y):
        for s, (x0, x1) in enumerate([(5.0, 16.5), (19.5, 31.0)]):
            boxes.append(Box(f"rack_{r + 1}{'ab'[s]}", "rack", (x0 + x1) / 2, y, x1 - x0, 1.2, 0, 6.0))
    # Production lines: conveyors on the east side
    line_y = [8.2, 14.0, 21.0]
    for i, y in enumerate(line_y):
        boxes.append(Box(f"conveyor_{i + 1}", "conveyor", 46.0, y, 7.0, 1.2, 0, 1.0))
    # Chargers on the north wall
    chg_x = [4.5, 7.5, 10.5]
    for i, x in enumerate(chg_x):
        boxes.append(Box(f"charger_{i + 1}", "charger", x, 29.7, 0.6, 0.4, 0, 1.2))
    # Kitting stations (benches) in the north-east corner
    kit_x = [43.0, 47.0]
    for i, x in enumerate(kit_x):
        boxes.append(Box(f"kitting_{i + 1}", "kitting", x, 29.35, 2.4, 0.9, 0, 1.0))

    # ---------------------------------------------------------------- lanes
    nodes: dict[str, tuple[float, float]] = {}
    edges: list[tuple[str, str]] = []

    oneway: set[tuple[str, str]] = set()

    def chain(names: list[str], one_way: bool = False) -> None:
        pairs = list(zip(names, names[1:], strict=False))
        edges.extend(pairs)
        if one_way:
            oneway.update(pairs)

    lane_x = {"W": 2.5, "C": 18.0, "E": 33.0, "L": 37.0}
    lane_y = {"S": 5.9, "A1": 12.7, "A2": 16.9, "A3": 21.1, "N": 25.2}
    # Rack aisles only run between racks (x 2.5..33); south & north lanes run full width.
    for ky, y in lane_y.items():
        xs = dict(lane_x) if ky in ("S", "N") else {k: v for k, v in lane_x.items() if k != "L"}
        for kx, x in xs.items():
            nodes[f"{ky}{kx}"] = (x, y)
    # Extra junction nodes (where stations attach)
    for i, x in enumerate(dock_x):
        nodes[f"S{i + 1}"] = (x, lane_y["S"])
    store_x = [21.0, 24.5, 28.0, 31.0]
    for i, x in enumerate(store_x):
        nodes[f"N{i + 1}"] = (x, lane_y["N"])
    for i, x in enumerate(chg_x):
        nodes[f"NC{i + 1}"] = (x, lane_y["N"])
    for i, y in enumerate(line_y):
        nodes[f"L{i + 1}"] = (lane_x["L"], y)
    park_x = [13.5, 16.3, 39.5]
    for i, x in enumerate(park_x):
        nodes[f"NP{i + 1}"] = (x, lane_y["N"])
    sup_y = [11.0, 19.5]
    for i, y in enumerate(sup_y):
        nodes[f"LS{i + 1}"] = (lane_x["L"], y)
    nodes["NK"] = (kit_x[0], lane_y["N"])
    nodes["NK2"] = (kit_x[1], lane_y["N"])

    def lane_sorted(prefix_filter, key) -> list[str]:
        return sorted([n for n in nodes if prefix_filter(n)], key=key)

    south = lane_sorted(lambda n: n.startswith("S"), lambda n: nodes[n][0])
    north = lane_sorted(lambda n: n.startswith("N"), lambda n: nodes[n][0])
    # Circulation scheme (one-way lanes, as usually painted in AMR plants): an outer loop
    # south lane eastbound -> line lane northbound -> north lane westbound -> west lane southbound,
    # cross aisle southbound, east lane northbound, rack aisles alternating. Station spurs and the
    # short dead-end stretch to the kitting area stay two-way.
    chain(south, one_way=True)
    nl = north.index("NL")
    chain(north[: nl + 1][::-1], one_way=True)  # NL -> ... -> NW (westbound)
    chain(north[nl:])  # NL <-> NP3 <-> NK <-> NK2 (dead end, two-way)
    # The west halves of the rack aisles are a manual-forklift zone (reach trucks serving the
    # racks): no AMR lanes there. Mixed traffic only meets at marked crossings.
    chain(["A1C", "A1E"], one_way=True)  # eastbound
    chain(["A2E", "A2C"], one_way=True)  # westbound
    chain(["A3C", "A3E"], one_way=True)  # eastbound
    chain(["NW", "A3W", "A2W", "A1W", "SW"], one_way=True)  # west lane southbound
    chain(["NC", "A3C", "A2C", "A1C", "SC"], one_way=True)  # cross aisle southbound
    chain(["SE", "A1E", "A2E", "A3E", "NE"], one_way=True)  # east lane northbound
    chain(
        sorted([n for n in nodes if n.startswith(("L", "SL", "NL")) and n != "NL"], key=lambda n: nodes[n][1])
        + ["NL"],
        one_way=True,
    )  # line lane northbound
    # Station nodes (pre-dock poses)
    stations: dict[str, Station] = {}
    for i, x in enumerate(dock_x):
        sid = f"DOCK_{i + 1}"
        nodes[sid] = (x, 4.2)  # pre-dock pose: 2 m north of the pick pose (robot centre y = 2.2)
        edges.append((f"S{i + 1}", sid))
        stations[sid] = Station(
            sid,
            "dock",
            sid,
            f"Muelle {i + 1}",
            f"Dock {i + 1}",
            _aliases(["muelle", "dock", "loading dock", "muelle de carga"], i + 1),
            "pallet",
            (x, 1.6, -math.pi / 2),
        )
    for i, y in enumerate(line_y):
        sid = f"LINE_{i + 1}"
        nodes[sid] = (38.8, y)
        edges.append((f"L{i + 1}", sid))
        stations[sid] = Station(
            sid,
            "line",
            sid,
            f"Línea {i + 1}",
            f"Line {i + 1}",
            _aliases(
                ["linea", "línea", "line", "production line", "linea de produccion", "línea de producción"],
                i + 1,
            ),
            "pallet",
            (38.8 + DOCKING_RUN + 0.6, y, 0.0),
        )
    for i, x in enumerate(store_x):
        sid = f"STORE_{i + 1}"
        nodes[sid] = (x, 26.9)  # pre-dock pose 1.7 m off the lane, 1.5 m before the pick pose
        edges.append((f"N{i + 1}", sid))
        stations[sid] = Station(
            sid,
            "store",
            sid,
            f"Almacén {i + 1}",
            f"Storage {i + 1}",
            _aliases(["almacen", "almacén", "storage", "store", "buffer", "pulmon", "pulmón"], i + 1),
            "pallet",
            (x, 26.4 + DOCKING_RUN + 0.6, math.pi / 2),
        )
    for i, x in enumerate(chg_x):
        sid = f"CHG_{i + 1}"
        nodes[sid] = (x, 27.2)
        edges.append((f"NC{i + 1}", sid))
        stations[sid] = Station(
            sid,
            "charger",
            sid,
            f"Cargador {i + 1}",
            f"Charger {i + 1}",
            _aliases(
                ["cargador", "charger", "estacion de carga", "estación de carga", "charging station"], i + 1
            ),
            "none",
            (x, 29.5, math.pi / 2),
        )
    for i, x in enumerate(kit_x):
        sid = f"KIT_{i + 1}"
        nodes[sid] = (x, 26.4)
        edges.append((["NK", "NK2"][i], sid))
        stations[sid] = Station(
            sid,
            "kit",
            sid,
            f"Kitting {i + 1}",
            f"Kitting {i + 1}",
            _aliases(
                ["kitting", "puesto de kitting", "puesto", "workstation", "estacion", "estación"], i + 1
            ),
            "cart",
            (x, 28.0, math.pi / 2),
        )

    for i, x in enumerate(park_x):
        sid = f"PARK_{i + 1}"
        nodes[sid] = (x, 27.2)
        edges.append((f"NP{i + 1}", sid))
        stations[sid] = Station(
            sid,
            "park",
            sid,
            f"Parking {i + 1}",
            f"Parking {i + 1}",
            _aliases(["parking", "aparcamiento", "zona de espera", "park"], i + 1),
            "none",
            None,
        )
    for i, y in enumerate(sup_y):
        sid = f"SUP_{i + 1}"
        stations[sid] = Station(
            sid,
            "lineside",
            f"LS{i + 1}",
            f"Supermercado {i + 1}",
            f"Line-side supermarket {i + 1}",
            _aliases(
                ["supermercado", "supermarket", "lineside", "line side", "bordo de linea", "borde de línea"],
                i + 1,
            ),
            "cart",
            (35.0, y, math.pi),
        )

    _subdivide(nodes, edges, max_len=4.5, keep=set(stations), oneway=oneway)

    zones = [
        Zone("dock_area", "speed_limit", [(3, 0), (29, 0), (29, 4.6), (3, 4.6)], 0.6),
        Zone("line_area", "pedestrian", [(40.0, 3.5), (50, 3.5), (50, 24.5), (40.0, 24.5)], 0.5),
        Zone("kitting_area", "pedestrian", [(40, 27.0), (50, 27.0), (50, 30), (40, 30)], 0.5),
        Zone("rack_aisles", "speed_limit", [(5, 10.0), (31, 10.0), (31, 23.8), (5, 23.8)], 1.0),
    ]

    # ------------------------------------------------- pedestrian waypoints
    # Walkways run beside the AMR lanes, never along them, and cross a lane only at right angles,
    # where the crossing is shortest: the south lane between the docks and the racks, the north
    # lane between the two kitting spurs. People reach the forklift aisles from the west, along
    # the rack ends; the AMR halves of the aisles and the cross aisle have no walkway.
    ped_nodes = {
        # docks -> office -> line area, south of the south lane
        "P_dock1": (11.0, 3.0),
        "P_dock2": (16.0, 3.0),  # also the south end of the south-lane crossing
        "P_dock3": (23.0, 3.0),
        "P_office": (32.0, 3.0),
        "P_walk_s": (40.0, 3.0),
        # in front of the racks, between the south lane and rack row 1, and along the rack ends
        "P_rack_x": (16.0, 7.3),  # north end of the crossing
        "P_rack_w": (4.2, 7.3),
        "P_rack_a1": (4.2, 12.7),
        "P_rack_a2": (4.2, 16.9),
        "P_rack_a3": (4.2, 21.1),
        "P_aisle1": (10.0, 12.7),
        "P_aisle2": (10.0, 16.9),
        "P_aisle3": (10.0, 21.1),
        # line area: a walkway east of the line lane, one branch per line
        "P_walk_m": (40.0, 9.5),
        "P_walk_m2": (40.0, 15.3),
        "P_walk_n": (40.0, 22.3),
        "P_line1": (45.0, 9.5),
        "P_line2": (45.0, 15.3),
        "P_line3": (45.0, 22.3),
        "P_line1b": (49.0, 9.5),
        "P_line2b": (49.0, 15.3),
        "P_line3b": (49.0, 22.3),
        # kitting: from line 3 across the north lane between the kitting spurs, and round its east end
        "P_kit1": (45.0, 28.0),
        "P_kit2": (49.0, 28.0),
    }
    ped_edges = [
        ("P_dock1", "P_dock2"),
        ("P_dock2", "P_dock3"),
        ("P_dock3", "P_office"),
        ("P_office", "P_walk_s"),
        ("P_dock2", "P_rack_x"),
        ("P_rack_x", "P_rack_w"),
        ("P_rack_w", "P_rack_a1"),
        ("P_rack_a1", "P_rack_a2"),
        ("P_rack_a2", "P_rack_a3"),
        ("P_rack_a1", "P_aisle1"),
        ("P_rack_a2", "P_aisle2"),
        ("P_rack_a3", "P_aisle3"),
        ("P_walk_s", "P_walk_m"),
        ("P_walk_m", "P_walk_m2"),
        ("P_walk_m2", "P_walk_n"),
        ("P_walk_m", "P_line1"),
        ("P_walk_m2", "P_line2"),
        ("P_walk_n", "P_line3"),
        ("P_line1", "P_line1b"),
        ("P_line2", "P_line2b"),
        ("P_line3", "P_line3b"),
        ("P_line3", "P_kit1"),
        ("P_line3b", "P_kit2"),
    ]
    return Layout(
        W,
        H,
        boxes,
        stations,
        RouteGraph(nodes, edges, oneway),
        zones,
        ped_nodes,
        ped_edges,
        operations=hall_operations(),
    )


def layout_path() -> Path:
    """Locate `maps/hall_1.layout.json` from the repo, the working directory, or OPENFLEET_LAYOUT."""
    env = os.environ.get("OPENFLEET_LAYOUT")
    if env:
        return Path(env)
    name = Path("maps") / "hall_1.layout.json"
    here = Path(__file__).resolve()
    for base in (Path.cwd(), *here.parents):
        candidate = base / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "maps/hall_1.layout.json not found. From the repo root: "
        'python -c "from openfleet.world.layout import export_default_layout; export_default_layout()"'
    )


def load_layout(path: Path | None = None) -> Layout:
    path = path or layout_path()
    return Layout.from_dict(json.loads(Path(path).read_text()))


@lru_cache(maxsize=1)
def default_layout() -> Layout:
    """The reference hall. Cached; do not mutate the returned object."""
    return load_layout()


def export_default_layout(path: Path | None = None) -> Path:
    """Write `build_hall_1()` to the layout file the rest of the system loads."""
    return export_layout("hall_1", path)


def hall_builders() -> dict:
    """Editors of the committed halls, by map id. `OPENFLEET_LAYOUT=maps/<id>.layout.json` runs one."""
    from openfleet.world.hall_2 import build_hall_2

    return {"hall_1": build_hall_1, "hall_2": build_hall_2}


def export_layout(name: str, path: Path | None = None) -> Path:
    """Write a hall's builder output to `maps/<name>.layout.json`."""
    path = path or Path(__file__).resolve().parents[3] / "maps" / f"{name}.layout.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hall_builders()[name]().to_dict(), indent=2) + "\n")
    default_layout.cache_clear()
    return path
