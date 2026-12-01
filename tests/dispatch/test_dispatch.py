"""Fast tests of the dispatch package: simulator invariants and dispatcher contracts."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from openfleet.dispatch import MODES, Decision, DispatchState, RobotInfo, TaskInfo, make_dispatcher
from openfleet.dispatch import features as ft
from openfleet.dispatch.ai import AIDispatcher
from openfleet.dispatch.fastsim import FastSim, InvalidDecision, Scenario, default_plant, standard_scenarios
from openfleet.dispatch.policy import PriorPolicy

SHORT = Scenario("test", duration=3600.0, pallet_demand=1.3, cart_demand=1.3, soc_range=(0.18, 0.6))


class Checked:
    """Wraps a dispatcher and asserts that every decision respects the contract."""

    def __init__(self, inner):
        self.inner = inner
        self.assigned: list[str] = []
        self.calls = 0

    def decide(self, state: DispatchState) -> list[Decision]:
        self.calls += 1
        decisions = self.inner.decide(state)
        robots = {r.id: r for r in state.robots}
        tasks = {t.id: t for t in state.tasks}
        ids = [d.robot_id for d in decisions]
        assert len(ids) == len(set(ids)), "robot decided twice"
        stations = [d.station for d in decisions if d.station is not None]
        assert len(stations) == len(set(stations)), "charger / parking spot given twice"
        taken = [d.task_id for d in decisions if d.action == "task"]
        assert len(taken) == len(set(taken)), "task given twice"
        for d in decisions:
            robot = robots[d.robot_id]
            assert robot.idle and robot.available
            if d.action == "task":
                assert tasks[d.task_id].kind == robot.kind
                self.assigned.append(d.task_id)
            elif d.action == "charge":
                assert d.station in state.chargers
            elif d.action == "park" and d.station is not None:
                assert d.station in state.extra["parking"]
        return decisions


def robot(rid="AMR-01", kind="pallet", node="DOCK_1", soc=0.9, idle=True, **kw) -> RobotInfo:
    return RobotInfo(rid, kind, node, idle, soc, **kw)


def task(tid="T1", source="DOCK_1", destination="STORE_1", kind="pallet", created_at=0.0, **kw) -> TaskInfo:
    return TaskInfo(tid, source, destination, kind, created_at, **kw)


def state(robots, tasks=(), chargers=("CHG_1", "CHG_2", "CHG_3"), time=100.0) -> DispatchState:
    plant = default_plant()
    return DispatchState(
        time=time,
        robots=tuple(robots),
        tasks=tuple(tasks),
        distance=plant.distance,
        station_node=plant.station_node,
        chargers=tuple(chargers),
        extra={"parking": ("PARK_1", "PARK_2", "PARK_3")},
    )


@pytest.fixture(scope="module")
def ai() -> AIDispatcher:
    return make_dispatcher("ai")


@pytest.mark.parametrize("mode", MODES)
def test_simulator_is_deterministic(mode):
    first = FastSim(SHORT, 3).run(make_dispatcher(mode))
    second = FastSim(SHORT, 3).run(make_dispatcher(mode))
    assert first == second
    assert first != FastSim(SHORT, 4).run(make_dispatcher(mode))


@pytest.mark.parametrize("mode", MODES)
def test_contract_over_a_run(mode):
    sim = FastSim(SHORT, 11)
    checked = Checked(make_dispatcher(mode))
    metrics = sim.run(checked)
    assert checked.calls > 0
    assert len(checked.assigned) == len(set(checked.assigned)), "a task was executed twice"
    delivered = [t for t in sim.all_tasks if t.delivered_at is not None]
    assert metrics["delivered"] <= len(delivered) <= len(checked.assigned) <= len(sim.all_tasks)
    assert all(t.created_at <= t.assigned_at < t.delivered_at for t in delivered)
    assert metrics["stranded"] == 0
    assert metrics["delivered"] > 0.6 * metrics["created"]


def test_workload_does_not_depend_on_the_dispatcher():
    a, b = FastSim(SHORT, 5), FastSim(SHORT, 5)
    a.run(make_dispatcher("baseline"))
    b.run(make_dispatcher("nearest"))
    assert [(t.id, t.source, t.destination, t.created_at) for t in a.all_tasks] == [
        (t.id, t.source, t.destination, t.created_at) for t in b.all_tasks
    ]


def test_cart_orders_run_between_kitting_and_supermarkets():
    sim = FastSim(standard_scenarios()["normal_4+2"], 1)
    for t in sim.all_tasks:
        ends = {t.source.split("_")[0], t.destination.split("_")[0]}
        assert (ends == {"KIT", "SUP"}) == (t.kind == "cart")


def test_simulator_rejects_invalid_decisions():
    sim = FastSim(SHORT, 1)
    while sim.next_epoch() and not any(t.kind == "pallet" for t in sim.pending.values()):
        pass
    pallet = next(t for t in sim.pending.values() if t.kind == "pallet")
    with pytest.raises(InvalidDecision):
        sim.apply(Decision("CRT-01", "task", pallet.id))
    sim.apply(Decision("AMR-01", "task", pallet.id))
    with pytest.raises(InvalidDecision):
        sim.apply(Decision("AMR-01", "task", pallet.id))
    with pytest.raises(InvalidDecision):
        sim.apply(Decision("AMR-02", "task", pallet.id))


def test_flat_battery_strands_the_robot():
    sim = FastSim(Scenario("flat", duration=3600.0, soc_range=(0.001, 0.002)), 1)

    class Idle:
        def decide(self, state):
            return []

    assert sim.run(Idle())["stranded"] == len(sim.robots)


def test_unknown_mode():
    with pytest.raises(ValueError):
        make_dispatcher("magic")


@pytest.mark.parametrize("mode", MODES)
def test_low_battery_goes_to_charge(mode):
    decisions = make_dispatcher(mode).decide(state([robot(soc=0.15)], [task()]))
    assert [d.action for d in decisions] == ["charge"]
    assert decisions[0].station.startswith("CHG_")


def test_baseline_is_fifo_to_the_nearest_robot():
    robots = [robot("AMR-01", node="STORE_4"), robot("AMR-02", node="DOCK_2")]
    tasks = [
        task("new", "STORE_4", "LINE_1", created_at=50.0),
        task("old", "DOCK_2", "STORE_1", created_at=1.0),
    ]
    decisions = {d.robot_id: d.task_id for d in make_dispatcher("baseline").decide(state(robots, tasks))}
    assert decisions == {"AMR-02": "old", "AMR-01": "new"}


def test_ai_returns_valid_decisions(ai):
    robots = [robot("AMR-01"), robot("AMR-02", node="STORE_2"), robot("CRT-01", "cart", node="KIT_1")]
    tasks = [task("T1"), task("T2", "STORE_1", "LINE_2"), task("T3", "KIT_1", "SUP_1", "cart")]
    decisions = Checked(ai).decide(state(robots, tasks))
    assert {d.robot_id for d in decisions} == {"AMR-01", "AMR-02", "CRT-01"}
    assert {d.task_id for d in decisions if d.action == "task"} == {"T1", "T2", "T3"}


def test_ai_never_leaves_the_only_robot_waiting(ai):
    """With nobody else to pick the order up, waiting is masked out."""
    far = task("T1", "LINE_3", "DOCK_1")
    assert ai.decide(state([robot(node="DOCK_4")], [far])) == [Decision("AMR-01", "task", "T1")]


def test_ai_handles_empty_and_unusable_robots(ai):
    assert ai.decide(state([], [task()])) == []
    robots = [
        robot("AMR-01", idle=False),
        robot("AMR-02", available=False),
        robot("AMR-03", soc=0.3, charging=True),  # still too low to leave the charger
    ]
    decisions = ai.decide(state(robots, [task()]))
    assert [(d.robot_id, d.action) for d in decisions] == [("AMR-03", "wait")]


def test_ai_gives_work_to_the_healthy_robot_first(ai):
    robots = [robot("AMR-01", failure_risk=0.9), robot("AMR-02", node="DOCK_2")]
    context = ft.DispatchContext(state(robots, [task()]))
    assert context.order() == ["AMR-02", "AMR-01"]


def test_idle_robot_without_work_parks_once():
    (decision,) = make_dispatcher("baseline").decide(state([robot()]))
    assert decision.action == "park" and decision.station.startswith("PARK_")
    parked = state([robot(node="PARK_1"), robot("AMR-02", node="CHG_2")])
    assert {d.action for d in make_dispatcher("baseline").decide(parked)} == {"wait"}


def test_observation_shape_and_bounds_with_a_long_queue():
    tasks = [task(f"T{i}", f"DOCK_{1 + i % 4}", "STORE_1", created_at=float(i)) for i in range(40)]
    context = ft.DispatchContext(state([robot()], tasks, time=900.0))
    obs, mask, candidates = ft.encode(context, "AMR-01")
    assert obs.shape == (ft.OBS_DIM,) and obs.dtype == np.float32
    assert mask.shape == (ft.N_ACTIONS,) and len(candidates) == ft.K
    assert "T0" in {t.id for t in candidates}, "the oldest order must stay a candidate"
    assert np.isfinite(obs).all() and np.abs(obs).max() <= 10.0
    assert PriorPolicy()(obs).shape == (ft.N_ACTIONS,)


def test_runtime_needs_no_torch():
    code = (
        "import sys; from openfleet.dispatch import make_dispatcher; make_dispatcher('ai'); "
        "assert 'torch' not in sys.modules and 'onnx' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
