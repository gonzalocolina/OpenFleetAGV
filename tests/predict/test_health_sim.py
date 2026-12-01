import math

import pytest

from openfleet.common.specs import SPECS
from openfleet.predict.duty import DutyCycle
from openfleet.predict.health_sim import COMPONENTS, TELEMETRY_CHANNELS, RobotHealthModel


def healthy(kind="pallet", **kw):
    return RobotHealthModel(SPECS[kind], seed=kw.pop("seed", 1), faults=None, **kw)


def mean_current(payload, v, seconds=60, accel=0.0, w=0.0):
    model = healthy()
    return sum(model.step(1.0, v, w, accel, payload)["current"] for _ in range(seconds)) / seconds


@pytest.mark.parametrize("kind", SPECS)
def test_energy_sanity(kind):
    spec = SPECS[kind]
    model = healthy(kind, initial_soc=0.9)
    for _ in range(3600):
        model.step(1.0, 0.0, 0.0)
    idle_wh = (0.9 - model.soc) * spec.battery_wh
    assert 0.7 * spec.idle_power < idle_wh < 1.5 * spec.idle_power  # ageing reduces capacity


def test_power_grows_with_speed_load_turning_and_acceleration():
    idle = mean_current(0.0, 0.0)
    drive = mean_current(0.0, 1.0)
    loaded = mean_current(1000.0, 1.0)
    assert idle < drive < loaded
    assert mean_current(0.0, 1.0, w=0.8) > drive
    assert mean_current(0.0, 1.0, accel=0.5) > drive


def test_voltage_sags_under_load():
    model = healthy()
    rest = model.step(1.0, 0.0, 0.0)["voltage"]
    load = model.step(1.0, 1.0, 0.0, 0.5, 1000.0)["voltage"]
    assert load < rest


def test_soc_stays_within_bounds():
    for initial in (0.0, 0.02, 1.0):
        model = healthy("cart", initial_soc=initial)
        for i in range(4000):
            charging = (i // 1000) % 2 == 1
            t = model.step(5.0, 0.0 if charging else 1.2, 0.0, 0.0, 300.0, charging)
            assert 0.0 <= t["soc"] <= 1.0


def test_charging_increases_soc_with_taper():
    model = healthy(initial_soc=0.3)
    first = model.step(1.0, 0.0, 0.0, charging=True)
    assert first["current"] < 0
    for _ in range(1800):
        last = model.step(1.0, 0.0, 0.0, charging=True)
    assert last["soc"] > 0.6
    model.soc = 0.97
    assert abs(model.step(1.0, 0.0, 0.0, charging=True)["current"]) < 0.5 * abs(first["current"])


@pytest.mark.parametrize("component", COMPONENTS)
def test_injected_fault_leads_to_failure_at_the_announced_time(component):
    model = healthy()
    assert math.isinf(model.time_to_failure)
    model.inject_fault(component, 200.0)
    assert model.time_to_failure == pytest.approx(200.0)
    steps = 0
    t = {"failed": False}
    while not t["failed"] and steps < 250:
        t = model.step(1.0, 0.8, 0.0, 0.0, 400.0)
        steps += 1
    assert steps == pytest.approx(200, abs=1)
    assert t["failed_component"] == component
    model.repair()
    assert not model.failed and model.degradation[component] == 0.0


def test_random_faults_eventually_fail():
    model = RobotHealthModel(SPECS["cart"], seed=3, mean_onset_s=600.0, ttf_range_s=(200.0, 400.0))
    assert math.isfinite(model.time_to_failure)
    for _ in range(5000):
        if model.step(1.0, 0.5, 0.0)["failed"]:
            return
    pytest.fail("no failure")


@pytest.mark.parametrize(
    "component,signal",
    [("drive_motor", "vibration"), ("wheel", "odom_slip_ratio"), ("lidar", "lidar_invalid_ratio")],
)
def test_symptoms_grow_with_degradation(component, signal):
    model = healthy()
    model.inject_fault(component, 600.0)
    values = [model.step(1.0, 1.0, 0.0)[signal] for _ in range(590)]
    assert sum(values[-60:]) > 1.5 * sum(values[:60])


def test_deterministic_with_seed():
    def run():
        model = RobotHealthModel(SPECS["pallet"], seed=11, mean_onset_s=300.0)
        duty = DutyCycle(SPECS["pallet"], seed=11)
        out = []
        for _ in range(600):
            out.append(model.step(0.5, *duty.step(0.5, model.soc)))
        return out

    assert run() == run()


def test_telemetry_keys():
    t = healthy().step(0.05, 0.0, 0.0)
    assert set(t) == {*TELEMETRY_CHANNELS, "t", "failed", "failed_component"}


def test_unknown_component_rejected():
    with pytest.raises(ValueError):
        healthy().inject_fault("gearbox", 10.0)


@pytest.mark.parametrize("faults", [None, False, []])
def test_fault_free_modes(faults):
    model = RobotHealthModel(SPECS["pallet"], seed=1, faults=faults)
    assert math.isinf(model.time_to_failure)
