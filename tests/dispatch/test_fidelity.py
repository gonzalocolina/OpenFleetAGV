"""The floor fidelity adds waits the abstract plant cannot express, without breaking it."""

from openfleet.dispatch.factory import make_dispatcher
from openfleet.dispatch.fastsim import FastSim, standard_scenarios
from openfleet.dispatch.fidelity import junction_nodes


def test_abstract_plant_has_no_stalls_and_stays_deterministic():
    scenario = standard_scenarios()["normal_4+2"].scaled(duration=3600.0)
    first = FastSim(scenario, 3, fidelity="abstract").run(make_dispatcher("baseline"))
    second = FastSim(scenario, 3, fidelity="abstract").run(make_dispatcher("baseline"))
    assert first == second
    assert first["stall_s"] == 0.0
    assert first["dock_retries"] == 0.0
    assert first["delivered"] > 0


def test_floor_stalls_are_shared_by_both_dispatchers_and_cost_time():
    scenario = standard_scenarios()["normal_4+2"].scaled(duration=8 * 3600.0)
    abstract = FastSim(scenario, 2, fidelity="abstract")
    floor_a = FastSim(scenario, 2, fidelity="floor")
    floor_b = FastSim(scenario, 2, fidelity="floor")
    assert floor_a.floor.episodes > 0
    assert floor_a.floor.by_node == floor_b.floor.by_node
    assert floor_a.floor.retries == floor_b.floor.retries
    assert junction_nodes(floor_a.plant.layout.graph)
    base = abstract.run(make_dispatcher("baseline"))
    waited = floor_a.run(make_dispatcher("baseline"))
    assert waited["stall_s"] > 0.0
    assert waited == floor_b.run(make_dispatcher("baseline"))
    assert waited["mean_lead_s"] > base["mean_lead_s"]
