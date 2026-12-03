"""The whole system over an imperfect network: latency, jitter, QoS 0 loss, a robot that
drops off and comes back, and an order message that never arrives.

Headless runs normally use an ideal in-process bus; here the same bus delays and drops
messages on the simulation clock (`NetworkModel`), deterministically from its seed.
"""

import json

from openfleet.sim.headless import build, run
from openfleet.vda5050.bus import InProcessBus, NetworkModel, topic_matches


def test_bus_delays_without_reordering_and_drops_only_lossy_topics():
    now = [0.0]
    bus = InProcessBus(NetworkModel(latency=0.2, jitter=0.3, loss=0.5, seed=1), clock=lambda: now[0])
    got: list[tuple[str, int]] = []
    rx = bus.client("rx")
    rx.subscribe("#", lambda t, m: got.append((t, m["i"])))
    tx = bus.client("tx")
    for i in range(200):
        tx.publish("uagv/v3/X/R1/state" if i % 2 else "openfleet/wms/requests", {"i": i})
    assert rx.flush() == 0  # nothing has arrived yet
    now[0] = 10.0
    rx.flush()
    seq = [i for _, i in got]
    assert seq == sorted(seq)  # one connection: order preserved
    assert all(i % 2 == 0 for _, i in got if not topic_matches("uagv/#", _))
    assert sum(1 for t, _ in got if t.startswith("openfleet")) == 100  # not lossy
    assert 20 < sum(1 for t, _ in got if t.startswith("uagv")) < 80
    assert bus.lost > 0


def test_disconnect_publishes_the_will_and_reconnect_restores_retained_and_callbacks():
    bus = InProcessBus()
    fleet = bus.client("fleet")
    seen: list = []
    fleet.subscribe("conn/+", lambda t, m: seen.append(m))
    robot = bus.client("robot", will=("conn/robot", {"state": "BROKEN"}))
    announced: list = []
    robot.on_connect(
        lambda: (announced.append(1), robot.publish("conn/robot", {"state": "ONLINE"}, retain=True))
    )
    bus.disconnect("robot")
    robot.publish("conn/robot", {"state": "lost while offline"})
    fleet.flush()
    assert seen == [{"state": "BROKEN"}]
    bus.reconnect("robot")
    fleet.flush()
    assert announced == [1] and seen[-1] == {"state": "ONLINE"}


def test_shift_over_a_lossy_network_still_delivers_safely():
    net = NetworkModel(latency=0.15, jitter=0.25, loss=0.05, seed=3)
    runner, fm, bus = build(dispatcher="baseline", seed=5, use_vision=False, network=net)
    violations = []

    def check(k: int) -> None:
        if k % 40 == 0:
            for rid, route in fm.traffic.routes.items():
                for n in route.nodes[route.progress + 1 : route.released + 1]:
                    if fm.traffic.holder.get(n) not in (None, rid):
                        violations.append((rid, n))

    run(runner, fm, 300.0, callback=check)
    k = fm.kpis()
    assert bus.lost > 0
    assert k["completed"] >= 1
    assert not violations
    assert runner.world.human_contacts == 0 and runner.world.collisions == 0


def test_robot_that_drops_off_is_reported_and_works_again_after_reconnecting():
    runner, fm, bus = build(dispatcher="baseline", seed=5, use_vision=False, network=NetworkModel())
    states: dict[float, str] = {}
    available: list[bool] = []

    def script(k: int) -> None:
        t = runner.world.t
        if k == 600:  # t = 30 s
            bus.disconnect("CRT-01")
        if k == 1200:  # t = 60 s
            states[t] = fm.robots["CRT-01"].connection
            bus.reconnect("CRT-01")
        if k == 1400:
            r = fm.robots["CRT-01"]
            states[t] = r.connection
            available.append(r.job is not None or fm._is_idle(r))

    run(runner, fm, 80.0, callback=script)
    first, second = (states[t] for t in sorted(states))
    assert first == "CONNECTION_BROKEN"
    assert second == "ONLINE"
    assert any(e["robot"] == "CRT-01" and "connection restored" in e["msg"] for e in fm.events)
    assert available == [True]  # the dispatcher may give it work again


def test_a_lost_order_is_sent_again():
    runner, fm, bus = build(dispatcher="baseline", seed=5, use_vision=False)
    dropped: list[str] = []
    route = bus._route

    def lossy_route(topic, raw, retain, sender=None):
        if topic.endswith("/order") and not dropped:
            dropped.append(topic)  # the very first order of the shift never arrives
            return
        route(topic, raw, retain, sender)

    bus._route = lossy_route
    run(runner, fm, 120.0)
    serial = dropped[0].split("/")[-2]
    assert fm.resends >= 1
    agent = runner.agents[serial]
    assert agent.order is not None  # the robot did get an order in the end
    assert any(
        o.robot == serial and o.status in ("assigned", "active", "done") for o in fm.orders.values()
    ) or (fm.robots[serial].job is not None)


def test_a_lost_order_update_does_not_leave_a_gap_in_the_route():
    """Seen over the lossy network: update k was lost, update k+1 arrived and was stitched further
    along the route. The robot applied it, kept unreleased nodes in the middle of its route, reported
    the latest orderUpdateId and waited there for the rest of the shift. It must reject an update
    that does not continue its base, and the fleet manager must then re-send from where it is."""
    runner, fm, bus = build(dispatcher="baseline", seed=5, use_vision=False)
    dropped: list[tuple[str, int]] = []
    route = bus._route

    def lossy_route(topic, raw, retain, sender=None):
        if topic.endswith("/order") and not dropped:
            msg = json.loads(raw)
            if msg["orderUpdateId"] == 1:  # the first *update* of the shift never arrives
                dropped.append((msg["orderId"], msg["orderUpdateId"]))
                return
        route(topic, raw, retain, sender)

    bus._route = lossy_route
    gaps: list[tuple[float, str]] = []

    def check(k: int) -> None:
        if k % 4:
            return
        for serial, a in runner.agents.items():
            if a.order is not None:
                rel = [n["released"] for n in a.order.nodes]
                if any(not x and y for x, y in zip(rel, rel[1:], strict=False)):
                    gaps.append((runner.world.t, serial))

    fm.RESEND_AFTER = 1e9  # the next update goes out before the fleet manager notices the loss
    run(runner, fm, 90.0, callback=check)
    assert dropped
    assert not gaps, gaps[:3]
    fm.RESEND_AFTER = 3.0
    run(runner, fm, 60.0, callback=check)
    assert not gaps, gaps[:3]
    serial = dropped[0][0].rsplit("-", 1)[0]
    assert fm.resends >= 1
    a = runner.agents[serial]
    assert a.order.order_id != dropped[0][0] or a.order.update_id > 1


def test_a_base_extended_by_another_robots_new_job_is_sent():
    """Regression (seen in the full simulation): robot A waits behind a node held by parked robot B.
    When B leaves and the next reservation pass runs inside *another* robot's new job rather than
    in a fleet-manager tick, A's base grows there; that extension must still reach A, or A waits
    for nothing for the rest of the shift."""
    runner, fm, bus = build(dispatcher="baseline", seed=0, use_vision=False, n_humans=0, n_forklifts=0)
    run(runner, fm, 2.0)
    a, c = "CRT-02", "CRT-01"  # parked at the east and west ends of the parking row
    assert fm._is_idle(fm.robots[a]) and fm._is_idle(fm.robots[c])
    assert fm.send_to(a, "STORE_3")[0]  # east along the top lane, away from everybody
    route, job = fm.traffic.routes[a], fm.robots[a].job
    free_run = route.released  # how far A's base reaches with nobody in the way
    assert free_run >= 2
    # B (a stand-in, nowhere near the lanes once it leaves) stands on the last node of that base
    fm.traffic.positions["B"] = fm.graph.nodes[route.nodes[free_run]]
    fm.traffic.parked["B"] = route.nodes[free_run]
    route.released = job.sent_released = 0
    fm.traffic.recompute(fm._radii())
    assert route.released < free_run
    fm._push_releases()
    sent = job.update_id
    fm.traffic.parked.pop("B")  # B drives off ...
    fm.traffic.positions["B"] = (-100.0, -100.0)
    here = fm._robot_node(fm.robots[c])
    fm._start_job(fm.robots[c], "goto", here, {})  # ... and the next pass runs for C's new job
    assert route.released >= free_run
    assert job.update_id > sent and job.sent_released == route.released
