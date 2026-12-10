"""Whole-system test: plant → fleet manager → VDA 5050 → robots → physics, headless."""

import math
from pathlib import Path

from openfleet.sim.headless import build, run
from openfleet.world.layout import load_layout


def test_short_shift_runs_safely():
    runner, fm, _ = build(dispatcher="baseline", seed=5, use_vision=False)
    start = {rid: (r.pose.x, r.pose.y) for rid, r in runner.world.robots.items()}
    run(runner, fm, 150.0)
    w = runner.world
    assert len(fm.robots) == 6 and all(r.connection == "ONLINE" for r in fm.robots.values())
    assert any(o.status in ("assigned", "active", "done") for o in fm.orders.values())
    moved = [rid for rid, r in w.robots.items() if math.dist(start[rid], (r.pose.x, r.pose.y)) > 2.0]
    assert moved, "no robot moved"
    assert w.human_contacts == 0
    # localisation on the SLAM map stays accurate while driving
    errs = [
        math.hypot(w.robots[rid].pose.x - a.pose.x, w.robots[rid].pose.y - a.pose.y)
        for rid, a in runner.agents.items()
    ]
    assert max(errs) < 0.5, errs


def test_the_second_hall_runs_unchanged():
    """Nothing in the stack is tied to hall_1: a differently laid out hall (docks on the west wall,
    no AMR lanes through the racks, T-junctions) runs with the same code and its own SLAM map."""
    layout = load_layout(Path(__file__).resolve().parents[1] / "maps" / "hall_2.layout.json")
    runner, fm, _ = build(dispatcher="baseline", seed=3, use_vision=False, layout=layout)
    assert runner.agents["AMR-01"].localizer.name == "mcl"  # on hall_2's map, not a fallback
    run(runner, fm, 300.0)
    w = runner.world
    assert all(r.connection == "ONLINE" for r in fm.robots.values())
    assert any(o.status == "done" for o in fm.orders.values()), "no delivery in 5 minutes"
    assert w.human_contacts == 0 and w.collisions == 0
    errs = [
        math.hypot(w.robots[rid].pose.x - a.pose.x, w.robots[rid].pose.y - a.pose.y)
        for rid, a in runner.agents.items()
    ]
    assert max(errs) < 0.5, errs


def test_traffic_never_double_books_nodes():
    runner, fm, _ = build(dispatcher="baseline", seed=6, use_vision=False)
    violations = []

    def check(k: int) -> None:
        if k % 20 == 0:
            held = fm.traffic.holder
            for rid, route in fm.traffic.routes.items():
                for n in route.nodes[route.progress + 1 : route.released + 1]:
                    if held.get(n) not in (None, rid):
                        violations.append((rid, n, held.get(n)))

    run(runner, fm, 120.0, callback=check)
    assert not violations, violations[:5]


def test_predictive_maintenance_prevents_breakdown():
    """A developing battery-cell fault is predicted and the robot is serviced before it breaks down."""
    runner, fm, _ = build(dispatcher="ai", seed=2, use_vision=False)

    def inject(k: int) -> None:
        if k == 1200:  # t = 60 s: a battery-cell fault that would break the robot ~6 min later
            fm.bus.publish(
                "openfleet/sim/control",
                {"injectFault": {"robot": "AMR-02", "component": "battery", "timeToFailure": 360}},
            )

    run(runner, fm, 480.0, callback=inject)
    k = fm.kpis()
    assert k["failures"] == 0
    assert k["maintenancePrevented"] == 1
    assert any("pulled from service" in e["msg"] for e in fm.events if e["robot"] == "AMR-02")
