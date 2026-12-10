"""A second hall, laid out differently from the reference one, to check that nothing is tuned to it.

The traffic fixes, safety fields and docking were all found and tuned on `hall_1`. This hall
keeps the station kinds and names (so the plant, the dispatchers and the default fleet run
unchanged) and changes everything else:

Hall 40 m x 38 m. Frame: origin at the south-west inner corner, x east, y north, metres.
  * west wall    docks DOCK_1..3, approached heading west (hall_1: south wall, heading south)
  * centre       a single block of racks worked by manual forklifts only, no AMR lanes through it
                 (hall_1: AMR lanes run through the east halves of the rack aisles)
  * spine        a one-way lane between the rack block and the storage, joining the north and
                 south lanes at two T-junctions
  * north wall   production lines LINE_1..3 approached heading north, with the line-side cart
                 supermarkets SUP_1..2 between them (hall_1: lines on the east wall)
  * east wall    floor storage STORE_1..4 approached heading east (hall_1: north wall)
  * south wall   chargers, parking and, behind a two-way dead end, kitting KIT_1..2

Circulation is one counter-clockwise loop (south lane east, east lane north, north lane west,
west lane south) with the spine (southbound) as a shortcut.
"""

from __future__ import annotations

import math

from openfleet.world.layout import (
    DOCKING_RUN,
    Box,
    Layout,
    RouteGraph,
    Station,
    Zone,
    _aliases,
    _subdivide,
)

W, H = 40.0, 38.0
LANE_S, LANE_N = 5.0, 25.0  # y of the south and north lanes
LANE_W, LANE_E, SPINE = 5.9, 33.0, 29.0  # x of the west and east lanes and of the spine

DOCK_Y = [10.0, 16.0, 22.0]
STORE_Y = [9.0, 12.5, 16.0, 19.5]
LINE_X = [12.0, 19.0, 26.0]
SUP_X = [15.5, 22.5]
CHG_X = [9.0, 12.0, 15.0]
PARK_X = [19.0, 22.0, 25.0]
KIT_X = [35.0, 38.0]
RACK_Y = [9.0, 13.2, 17.4, 21.6]
RACK_X = (9.5, 25.0)
AISLE_Y = [11.1, 15.3, 19.5]


def hall_2_operations() -> dict:
    return {
        "conflictRadius": 2.6,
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
        "initialStock": ["STORE_1", "STORE_2", "LINE_1", "KIT_1", "KIT_2", "SUP_1"],
        "robotStarts": ["CHG_1", "CHG_2", "CHG_3", "PARK_1", "PARK_2", "PARK_3"],
        "forkliftAisles": [{"y": y, "x": [11.0, 23.5]} for y in AISLE_Y],
        "mappingStart": "SW",
    }


def build_hall_2() -> Layout:
    boxes: list[Box] = []
    t = 0.3
    boxes += [
        Box("wall_s", "wall", W / 2, -t / 2, W + 2 * t, t, 0, 8),
        Box("wall_n", "wall", W / 2, H + t / 2, W + 2 * t, t, 0, 8),
        Box("wall_w", "wall", -t / 2, H / 2, t, H, 0, 8),
        Box("wall_e", "wall", W + t / 2, H / 2, t, H, 0, 8),
    ]
    for i, (cx, cy) in enumerate(
        [(17.0, 7.2), (27.0, 7.2), (27.0, 23.6), (2.5, 30.0), (37.5, 30.0), (8.0, 31.0)]
    ):
        boxes.append(Box(f"column_{i + 1}", "column", cx, cy, 0.4, 0.4, 0, 8))
    for i, y in enumerate(DOCK_Y):  # shutters in the west wall
        boxes.append(Box(f"dock_door_{i + 1}", "dock_door", 0.1, y, 3.0, 0.2, math.pi / 2, 4))
    for r, y in enumerate(RACK_Y):
        boxes.append(
            Box(f"rack_{r + 1}", "rack", (RACK_X[0] + RACK_X[1]) / 2, y, RACK_X[1] - RACK_X[0], 1.2, 0, 6.0)
        )
    for i, x in enumerate(LINE_X):  # conveyors running north from the line's pick-up point
        boxes.append(Box(f"conveyor_{i + 1}", "conveyor", x, 34.0, 7.0, 1.2, math.pi / 2, 1.0))
    for i, x in enumerate(CHG_X):
        boxes.append(Box(f"charger_{i + 1}", "charger", x, 0.3, 0.6, 0.4, 0, 1.2))
    for i, x in enumerate(KIT_X):
        boxes.append(Box(f"kitting_{i + 1}", "kitting", x, 0.65, 2.4, 0.9, 0, 1.0))

    # ---------------------------------------------------------------- lanes
    nodes: dict[str, tuple[float, float]] = {
        "SW": (LANE_W, LANE_S),
        "SC": (SPINE, LANE_S),
        "SE": (LANE_E, LANE_S),
        "NW": (LANE_W, LANE_N),
        "NC": (SPINE, LANE_N),
        "NE": (LANE_E, LANE_N),
    }
    for i, y in enumerate(DOCK_Y):
        nodes[f"W{i + 1}"] = (LANE_W, y)
    for i, y in enumerate(STORE_Y):
        nodes[f"E{i + 1}"] = (LANE_E, y)
    for i, x in enumerate(LINE_X):
        nodes[f"NL{i + 1}"] = (x, LANE_N)
    for i, x in enumerate(CHG_X):
        nodes[f"SCH{i + 1}"] = (x, LANE_S)
    for i, x in enumerate(PARK_X):
        nodes[f"SP{i + 1}"] = (x, LANE_S)
    for i, x in enumerate(KIT_X):
        nodes[f"SK{i + 1}"] = (x, LANE_S)
    for i, x in enumerate(SUP_X):
        nodes[f"LS{i + 1}"] = (x, LANE_N)  # the supermarket's station node is on the lane

    edges: list[tuple[str, str]] = []
    oneway: set[tuple[str, str]] = set()

    def chain(names: list[str], one_way: bool = True) -> None:
        pairs = list(zip(names, names[1:], strict=False))
        edges.extend(pairs)
        if one_way:
            oneway.update(pairs)

    def by(axis: int, names: list[str], reverse: bool = False) -> list[str]:
        return sorted(names, key=lambda n: nodes[n][axis], reverse=reverse)

    south = by(0, ["SW", *(f"SCH{i + 1}" for i in range(3)), *(f"SP{i + 1}" for i in range(3)), "SC", "SE"])
    chain(south)  # eastbound
    chain(["SE", "SK1", "SK2"], one_way=False)  # two-way dead end to kitting
    chain(by(1, ["SE", *(f"E{i + 1}" for i in range(4)), "NE"]))  # east lane northbound
    north = ["NE", "NC", *(f"NL{i + 1}" for i in range(3)), *(f"LS{i + 1}" for i in range(2)), "NW"]
    chain(by(0, north, reverse=True))  # westbound
    chain(by(1, ["NW", *(f"W{i + 1}" for i in range(3)), "SW"], reverse=True))  # west lane southbound
    chain(["NC", "SC"])  # spine southbound

    stations: dict[str, Station] = {}
    for i, y in enumerate(DOCK_Y):
        sid = f"DOCK_{i + 1}"
        nodes[sid] = (4.2, y)
        edges.append((f"W{i + 1}", sid))
        stations[sid] = Station(
            sid, "dock", sid, f"Muelle {i + 1}", f"Dock {i + 1}",
            _aliases(["muelle", "dock", "loading dock", "muelle de carga"], i + 1),
            "pallet", (1.6, y, math.pi),
        )  # fmt: skip
    for i, x in enumerate(LINE_X):
        sid = f"LINE_{i + 1}"
        nodes[sid] = (x, 26.8)
        edges.append((f"NL{i + 1}", sid))
        stations[sid] = Station(
            sid, "line", sid, f"Línea {i + 1}", f"Line {i + 1}",
            _aliases(["linea", "línea", "line", "production line"], i + 1),
            "pallet", (x, 26.8 + DOCKING_RUN + 0.6, math.pi / 2),
        )  # fmt: skip
    for i, y in enumerate(STORE_Y):
        sid = f"STORE_{i + 1}"
        nodes[sid] = (34.7, y)
        edges.append((f"E{i + 1}", sid))
        stations[sid] = Station(
            sid, "store", sid, f"Almacén {i + 1}", f"Storage {i + 1}",
            _aliases(["almacen", "almacén", "storage", "store", "buffer"], i + 1),
            "pallet", (36.8, y, 0.0),
        )  # fmt: skip
    for i, x in enumerate(CHG_X):
        sid = f"CHG_{i + 1}"
        nodes[sid] = (x, 2.8)
        edges.append((f"SCH{i + 1}", sid))
        stations[sid] = Station(
            sid, "charger", sid, f"Cargador {i + 1}", f"Charger {i + 1}",
            _aliases(["cargador", "charger", "charging station"], i + 1),
            "none", (x, 0.5, -math.pi / 2),
        )  # fmt: skip
    for i, x in enumerate(KIT_X):
        sid = f"KIT_{i + 1}"
        nodes[sid] = (x, 3.6)
        edges.append((f"SK{i + 1}", sid))
        stations[sid] = Station(
            sid, "kit", sid, f"Kitting {i + 1}", f"Kitting {i + 1}",
            _aliases(["kitting", "puesto de kitting", "workstation"], i + 1),
            "cart", (x, 2.0, -math.pi / 2),
        )  # fmt: skip
    for i, x in enumerate(PARK_X):
        sid = f"PARK_{i + 1}"
        nodes[sid] = (x, 3.0)
        edges.append((f"SP{i + 1}", sid))
        stations[sid] = Station(
            sid, "park", sid, f"Parking {i + 1}", f"Parking {i + 1}",
            _aliases(["parking", "aparcamiento", "park"], i + 1), "none", None,
        )  # fmt: skip
    for i, x in enumerate(SUP_X):
        sid = f"SUP_{i + 1}"
        stations[sid] = Station(
            sid, "lineside", f"LS{i + 1}", f"Supermercado {i + 1}", f"Line-side supermarket {i + 1}",
            _aliases(["supermercado", "supermarket", "lineside", "line side"], i + 1),
            "cart", (x, 27.0, math.pi / 2),
        )  # fmt: skip

    _subdivide(nodes, edges, max_len=4.5, keep=set(stations), oneway=oneway)

    zones = [
        Zone("dock_area", "speed_limit", [(0, 7.5), (5.0, 7.5), (5.0, 24.5), (0, 24.5)], 0.6),
        Zone("line_area", "pedestrian", [(8.0, 26.0), (32.0, 26.0), (32.0, 38.0), (8.0, 38.0)], 0.5),
        Zone("kitting_area", "pedestrian", [(33.5, 0), (40, 0), (40, 4.4), (33.5, 4.4)], 0.5),
    ]

    # ------------------------------------------------- pedestrian waypoints
    # A walkway along the docks (between the pallets and the pre-dock poses, as in hall_1), one
    # right-angle crossing of the west lane into the rack-end walkway, the line walkway between the
    # line pre-dock poses and the pallets, a walkway along the east wall behind the storage, and a
    # right-angle crossing of the dead end to the kitting benches.
    ped_nodes = {
        "P_dock_s": (3.0, 7.0),
        "P_dock1": (3.0, 13.0),
        "P_dock2": (3.0, 19.0),
        "P_dock_n": (3.0, 28.3),
        "P_rack_s": (8.0, 7.0),
        "P_rack_a1": (8.0, AISLE_Y[0]),
        "P_rack_a2": (8.0, AISLE_Y[1]),
        "P_rack_a3": (8.0, AISLE_Y[2]),
        "P_aisle1": (12.0, AISLE_Y[0]),
        "P_aisle2": (12.0, AISLE_Y[1]),
        "P_aisle3": (12.0, AISLE_Y[2]),
        "P_walk_w": (9.0, 28.3),
        "P_walk_1": (13.6, 28.3),
        "P_walk_2": (20.6, 28.3),
        "P_walk_3": (27.6, 28.3),
        "P_walk_e": (31.0, 28.3),
        "P_line1": (13.6, 33.0),
        "P_line2": (20.6, 33.0),
        "P_line3": (27.6, 33.0),
        "P_east_n": (38.8, 28.3),
        "P_east_m": (38.8, 17.0),
        "P_east_s": (38.8, 7.0),
        "P_kit_x": (36.5, 7.0),
        "P_kit": (36.5, 2.2),
    }
    ped_edges = [
        ("P_dock_s", "P_dock1"),
        ("P_dock1", "P_dock2"),
        ("P_dock2", "P_dock_n"),
        ("P_dock_s", "P_rack_s"),
        ("P_rack_s", "P_rack_a1"),
        ("P_rack_a1", "P_rack_a2"),
        ("P_rack_a2", "P_rack_a3"),
        ("P_rack_a1", "P_aisle1"),
        ("P_rack_a2", "P_aisle2"),
        ("P_rack_a3", "P_aisle3"),
        ("P_dock_n", "P_walk_w"),
        ("P_walk_w", "P_walk_1"),
        ("P_walk_1", "P_walk_2"),
        ("P_walk_2", "P_walk_3"),
        ("P_walk_3", "P_walk_e"),
        ("P_walk_1", "P_line1"),
        ("P_walk_2", "P_line2"),
        ("P_walk_3", "P_line3"),
        ("P_walk_e", "P_east_n"),
        ("P_east_n", "P_east_m"),
        ("P_east_m", "P_east_s"),
        ("P_east_s", "P_kit_x"),
        ("P_kit_x", "P_kit"),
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
        map_id="hall_2",
        operations=hall_2_operations(),
    )
