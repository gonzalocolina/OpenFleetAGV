"""Whole-system test: plant → fleet manager → VDA 5050 → robots → physics, headless."""

import math

from openfleet.sim.headless import build, run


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
