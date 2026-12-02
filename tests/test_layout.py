"""Layout sanity: reachability under the one-way scheme, clearances, pedestrian network."""

import collections

import numpy as np

from openfleet.common.geometry import point_segment_distance
from openfleet.fleet.traffic import TrafficManager
from openfleet.world.layout import build_hall_1, default_layout, layout_path


def test_runtime_layout_is_the_committed_file():
    """The builder is the editor; the process loads maps/hall_1.layout.json."""
    assert default_layout().to_dict() == build_hall_1().to_dict()
    assert layout_path().name == "hall_1.layout.json"
    ops = default_layout().operations
    assert ops["conflictRadius"] == 2.6
    assert len(ops["demand"]["flows"]) == 5
    assert len(ops["demand"]["hourlyProfile"]) == 8


def test_every_station_reachable_from_every_other():
    layout = default_layout()
    names = list(layout.stations)
    d = layout.graph.distance_matrix([layout.stations[s].node for s in names])
    assert np.isfinite(d).all()


def test_lanes_keep_clear_of_static_obstacles():
    layout = default_layout()
    segs = layout.segments
    for a, b in layout.graph.edges:
        pa, pb = np.array(layout.graph.nodes[a]), np.array(layout.graph.nodes[b])
        clearance = min(
            point_segment_distance(pa * (1 - t) + pb * t, segs).min() for t in np.linspace(0, 1, 30)
        )
        assert clearance > 0.6, (a, b, clearance)


def test_station_spurs_are_off_the_lane():
    layout = default_layout()
    for sid, st in layout.stations.items():
        if st.kind in ("store", "charger", "park", "dock"):
            x, y = layout.graph.nodes[st.node]
            for n, _ in layout.graph.adjacency[st.node]:
                assert np.hypot(x - layout.graph.nodes[n][0], y - layout.graph.nodes[n][1]) >= 1.65, sid


def test_conflict_zones_only_between_lane_nodes():
    layout = default_layout()
    tm = TrafficManager(layout.graph)
    station_nodes = {st.node for st in layout.stations.values()} - {f"LS{i}" for i in (1, 2)}
    for n in station_nodes:
        assert tm.conflicts[n] == []


def test_pedestrian_network_connected():
    layout = default_layout()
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
