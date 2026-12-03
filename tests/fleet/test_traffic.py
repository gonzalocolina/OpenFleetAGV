"""Unit tests of node-reservation traffic control on small hand-made lane graphs."""

from openfleet.fleet.traffic import TrafficManager
from openfleet.world.layout import RouteGraph


def line_graph(n: int, spacing: float = 3.0, oneway: bool = True) -> RouteGraph:
    nodes = {f"N{i}": (i * spacing, 0.0) for i in range(n)}
    edges = [(f"N{i}", f"N{i + 1}") for i in range(n - 1)]
    return RouteGraph(nodes, edges, set(edges) if oneway else set())


def place(tm: TrafficManager, robot: str, node: str) -> None:
    x, y = tm.graph.nodes[node]
    tm.update_position(robot, x, y)


RADII = {"A": 1.0, "B": 1.0, "C": 1.0}


def test_follower_is_not_released_into_the_leaders_node():
    tm = TrafficManager(line_graph(8), conflict_radius=0.0)
    tm.set_route("A", ["N2", "N3", "N4", "N5", "N6", "N7"])
    place(tm, "A", "N2")
    tm.set_route("B", ["N0", "N1", "N2", "N3"])
    place(tm, "B", "N0")
    tm.recompute(RADII)
    a, b = tm.routes["A"], tm.routes["B"]
    assert a.released >= 1
    # B may not get N2: A stands on it
    assert b.nodes[b.released] != "N2"
    assert b.waiting_for == "A"
    held = tm.held_by("B")
    assert not held & tm.held_by("A")


def test_node_is_freed_once_the_leader_has_cleared_it():
    tm = TrafficManager(line_graph(8), conflict_radius=0.0)
    tm.set_route("A", ["N2", "N3", "N4", "N5", "N6", "N7"])
    tm.set_route("B", ["N0", "N1", "N2", "N3"])
    place(tm, "A", "N2")
    place(tm, "B", "N0")
    tm.recompute(RADII)
    # A drives on to N5
    tm.update_position("A", *tm.graph.nodes["N5"], progress_node_idx=3)
    tm.recompute(RADII)
    assert tm.routes["B"].released == 3
    assert tm.routes["B"].waiting_for is None


def test_conflict_zone_reserves_close_nodes_together():
    # N3 and N4 are 1 m apart: a robot on N4 must keep others off N3
    g = RouteGraph(
        {"N0": (0, 0), "N1": (3, 0), "N2": (6, 0), "N3": (9, 0), "N4": (10, 0), "N5": (13, 0)},
        [("N0", "N1"), ("N1", "N2"), ("N2", "N3"), ("N3", "N4"), ("N4", "N5")],
    )
    tm = TrafficManager(g, conflict_radius=2.6)
    assert "N3" in tm.conflicts["N4"]
    tm.set_route("A", ["N4", "N5"])
    place(tm, "A", "N4")
    tm.set_route("B", ["N1", "N2", "N3", "N4", "N5"])
    place(tm, "B", "N1")
    tm.recompute(RADII)
    b = tm.routes["B"]
    assert b.nodes[b.released] == "N2"
    assert b.waiting_for == "A"


def test_release_stops_at_a_docking_node():
    tm = TrafficManager(line_graph(8), conflict_radius=0.0, lookahead_nodes=10, lookahead_m=100)
    r = tm.set_route("A", [f"N{i}" for i in range(8)])
    r.station_nodes = {3}
    place(tm, "A", "N0")
    tm.recompute(RADII)
    assert r.released == 3


def test_lookahead_limits_the_released_base():
    tm = TrafficManager(line_graph(20, spacing=3.0), conflict_radius=0.0, lookahead_nodes=4, lookahead_m=9.0)
    r = tm.set_route("A", [f"N{i}" for i in range(20)])
    place(tm, "A", "N0")
    tm.recompute(RADII)
    assert 3 <= r.released <= 5


def test_no_queueing_on_the_access_node_of_an_occupied_spur():
    # lane L0 -> L1 -> L2, dead-end spur L1 - S
    g = RouteGraph(
        {"L0": (0, 0), "L1": (3, 0), "L2": (6, 0), "S": (3, 2)},
        [("L0", "L1"), ("L1", "L2"), ("L1", "S")],
        {("L0", "L1"), ("L1", "L2")},
    )
    tm = TrafficManager(g, conflict_radius=0.0)
    tm.clear_route("A", "S")  # A stands in the spur
    tm.update_position("A", *g.nodes["S"])
    tm.set_route("B", ["L0", "L1", "S"])
    place(tm, "B", "L0")
    tm.recompute(RADII)
    b = tm.routes["B"]
    assert b.released == 0, "B must wait before L1, the only way out of the spur"
    assert b.waiting_for == "A"


def test_circular_wait_is_detected():
    # two-way corridor, A and B facing each other
    tm = TrafficManager(line_graph(4, oneway=False), conflict_radius=0.0)
    tm.set_route("A", ["N1", "N2", "N3"])
    tm.set_route("B", ["N2", "N1", "N0"])
    place(tm, "A", "N1")
    place(tm, "B", "N2")
    tm.recompute(RADII)
    tm.mark_waiting(10.0)
    cycle = tm.find_deadlock()
    assert cycle is not None and set(cycle) == {"A", "B"}


def corner_graph() -> RouteGraph:
    # one-way lane N0 -> N1 -> C1 -> C2 -> N2 -> N3, with C1/C2 a tight corner (1 m apart)
    nodes = {"N0": (0, 0), "N1": (3, 0), "C1": (6, 0), "C2": (6, 1), "N2": (6, 4), "N3": (6, 7)}
    edges = [("N0", "N1"), ("N1", "C1"), ("C1", "C2"), ("C2", "N2"), ("N2", "N3")]
    return RouteGraph(nodes, edges, set(edges))


def test_a_corner_is_granted_as_a_whole_or_not_at_all():
    tm = TrafficManager(corner_graph(), conflict_radius=2.6, lookahead_nodes=10, lookahead_m=50)
    assert "C1" not in tm.safe and "C2" not in tm.safe and "N2" in tm.safe
    tm.clear_route("B", "N2")  # B stands just after the corner
    tm.update_position("B", *tm.graph.nodes["N2"])
    a = tm.set_route("A", ["N0", "N1", "C1", "C2", "N2", "N3"])
    place(tm, "A", "N0")
    tm.recompute(RADII)
    # without the rule A would be released into C1/C2 and stop inside the corner
    assert a.nodes[a.released] == "N1"
    assert "C1" not in tm.held_by("A") and "C2" not in tm.held_by("A")
    assert a.waiting_for == "B"


def test_without_atomic_sections_the_robot_stops_inside_the_corner():
    tm = TrafficManager(corner_graph(), conflict_radius=2.6, lookahead_nodes=10, lookahead_m=50, atomic=False)
    tm.clear_route("B", "N2")
    tm.update_position("B", *tm.graph.nodes["N2"])
    a = tm.set_route("A", ["N0", "N1", "C1", "C2", "N2", "N3"])
    place(tm, "A", "N0")
    tm.recompute(RADII)
    assert a.nodes[a.released] == "C2"


def two_routes() -> RouteGraph:
    # S -> M1 -> G (short, 6 m) or S -> A1 -> A2 -> G (detour, ~10 m)
    nodes = {"S": (0, 0), "M1": (3, 0), "G": (6, 0), "A1": (1.5, 3), "A2": (4.5, 3)}
    edges = [("S", "M1"), ("M1", "G"), ("S", "A1"), ("A1", "A2"), ("A2", "G")]
    return RouteGraph(nodes, edges, set(edges))


def test_timed_planner_takes_the_short_route_when_it_is_free():
    from openfleet.fleet.traffic import TimedPlanner

    g = two_routes()
    p = TimedPlanner(g, {n: [] for n in g.nodes})
    assert p.plan("S", "G", busy={}) == ["S", "M1", "G"]


def test_timed_planner_avoids_a_node_another_robot_will_dwell_on():
    from openfleet.fleet.traffic import Route, TimedPlanner

    g = two_routes()
    p = TimedPlanner(g, {n: [] for n in g.nodes}, dwell=25.0)
    other = Route(["M1", "G"], station_nodes={0})  # another robot is docking at M1 right now
    busy = p.occupancy({"B": other}, now=0.0)
    assert busy["M1"][0][1] >= 25.0
    assert p.plan("S", "G", busy=busy) == ["S", "A1", "A2", "G"]
    # a robot merely passing through M1 a minute from now does not change the choice
    late = Route(["A1", "A2", "G", "M1"], progress=0)
    assert p.plan("S", "G", busy=p.occupancy({"B": late}, now=0.0)) == ["S", "M1", "G"]
