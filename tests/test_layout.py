"""Layout sanity for every committed hall: reachability under the one-way scheme, clearances,
pedestrian network, and that the committed JSON is what its builder produces."""

import collections
from pathlib import Path

import numpy as np
import pytest

from openfleet.common.geometry import point_segment_distance
from openfleet.fleet.traffic import TrafficManager
from openfleet.world.layout import build_hall_1, default_layout, hall_builders, layout_path, load_layout

MAPS = Path(__file__).resolve().parents[1] / "maps"
HALLS = ["hall_1", "hall_2"]


@pytest.fixture(params=HALLS)
def layout(request):
    return load_layout(MAPS / f"{request.param}.layout.json")


def test_runtime_layout_is_the_committed_file():
    """The builder is the editor; the process loads maps/hall_1.layout.json."""
    assert default_layout().to_dict() == build_hall_1().to_dict()
    assert layout_path().name == "hall_1.layout.json"
    ops = default_layout().operations
    assert ops["conflictRadius"] == 2.6
    assert len(ops["demand"]["flows"]) == 5
    assert len(ops["demand"]["hourlyProfile"]) == 8


@pytest.mark.parametrize("name", HALLS)
def test_every_hall_file_is_its_builder_and_has_a_commissioning_map(name):
    layout = load_layout(MAPS / f"{name}.layout.json")
    assert layout.to_dict() == hall_builders()[name]().to_dict()
    assert layout.map_id == name
    assert (MAPS / f"{name}.yaml").is_file() and (MAPS / f"{name}.pgm").is_file()
    ops = layout.operations
    for key in ("initialStock", "robotStarts", "mappingStart"):
        assert key in ops
    assert all(s in layout.stations for s in ops["initialStock"] + ops["robotStarts"])
    assert ops["mappingStart"] in layout.graph.nodes
    # forklift aisles: between racks, clear of every AMR lane node by more than a forklift's reach
    for a in ops["forkliftAisles"]:
        for x, y in layout.graph.nodes.values():
            assert not (a["x"][0] - 1.8 < x < a["x"][1] + 1.8 and abs(y - a["y"]) < 1.5), (a, x, y)


def test_every_station_reachable_from_every_other(layout):
    names = list(layout.stations)
    d = layout.graph.distance_matrix([layout.stations[s].node for s in names])
    assert np.isfinite(d).all()


def test_lanes_keep_clear_of_static_obstacles(layout):
    segs = layout.segments
    for a, b in layout.graph.edges:
        pa, pb = np.array(layout.graph.nodes[a]), np.array(layout.graph.nodes[b])
        clearance = min(
            point_segment_distance(pa * (1 - t) + pb * t, segs).min() for t in np.linspace(0, 1, 30)
        )
        assert clearance > 0.6, (a, b, clearance)


def test_station_spurs_are_off_the_lane(layout):
    for sid, st in layout.stations.items():
        if st.kind in ("store", "charger", "park", "dock"):
            x, y = layout.graph.nodes[st.node]
            for n, _ in layout.graph.adjacency[st.node]:
                assert np.hypot(x - layout.graph.nodes[n][0], y - layout.graph.nodes[n][1]) >= 1.65, sid


def test_conflict_zones_only_between_lane_nodes(layout):
    tm = TrafficManager(layout.graph)
    station_nodes = {st.node for st in layout.stations.values() if st.kind != "lineside"}
    for n in station_nodes:
        assert tm.conflicts[n] == []


def test_pedestrian_network_connected(layout):
    adj = collections.defaultdict(set)
    for a, b in layout.ped_edges:
        adj[a].add(b)
        adj[b].add(a)
    start = next(iter(layout.ped_nodes))
    seen, stack = {start}, [start]
    while stack:
        for m in adj[stack.pop()]:
            if m not in seen:
                seen.add(m)
                stack.append(m)
    assert seen == set(layout.ped_nodes)
