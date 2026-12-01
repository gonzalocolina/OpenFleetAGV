import numpy as np
import pytest

from openfleet.common.specs import SPECS
from openfleet.predict import dataset as D
from openfleet.predict import features as F
from openfleet.predict import models as M
from openfleet.predict.duty import DutyCycle
from openfleet.predict.health_sim import RobotHealthModel
from openfleet.predict.monitor import ALARM_RISK, HealthMonitor

KEYS = {"failureRisk", "component", "anomaly", "minutesToEmpty", "chargeRecommended", "soc", "voltage"}
HAS_MODELS = (M.DEFAULT_MODEL_DIR / "failure.txt").is_file()


def drive(monitor, model, duty, seconds, dt=0.5):
    snapshots = []
    for i in range(int(seconds / dt)):
        telemetry = model.step(dt, *duty.step(dt, model.soc))
        monitor.update(model.t, telemetry)
        if i % int(5 / dt) == 0:
            snapshots.append(monitor.snapshot())
        if telemetry["failed"]:
            break
    return snapshots


def make(kind="pallet", seed=5, **kw):
    spec = SPECS[kind]
    model = RobotHealthModel(spec, seed=seed, faults=None, **kw)
    return model, DutyCycle(spec, seed=seed, busy=True)


def check(snapshot):
    assert set(snapshot) == KEYS
    assert 0.0 <= snapshot["failureRisk"] <= 1.0
    assert 0.0 <= snapshot["anomaly"] <= 1.0
    assert snapshot["minutesToEmpty"] > 0
    assert isinstance(snapshot["chargeRecommended"], bool)


def test_snapshot_before_any_update(tmp_path):
    s = HealthMonitor("cart", model_dir=tmp_path).snapshot()
    assert set(s) == KEYS and s["failureRisk"] == 0.0


@pytest.mark.parametrize("kind", SPECS)
def test_works_without_model_files(kind, tmp_path):
    model, duty = make(kind)
    monitor = HealthMonitor(kind, model_dir=tmp_path)
    assert not monitor.uses_models
    for s in drive(monitor, model, duty, 300)[1:]:
        check(s)
    model.inject_fault("lidar", 240.0)
    snapshots = drive(monitor, model, duty, 300)
    assert max(s["failureRisk"] for s in snapshots) >= ALARM_RISK
    assert snapshots[-1]["component"] == "lidar"
    assert model.failed and monitor.snapshot()["failureRisk"] == 1.0


def test_corrupt_model_directory_falls_back(tmp_path):
    (tmp_path / "meta.json").write_text("{not json")
    assert not HealthMonitor("pallet", model_dir=tmp_path).uses_models


def test_monitor_resets_after_repair(tmp_path):
    model, duty = make()
    monitor = HealthMonitor("pallet", model_dir=tmp_path)
    model.inject_fault("wheel", 60.0)
    drive(monitor, model, duty, 90)
    assert monitor.snapshot()["failureRisk"] == 1.0
    model.repair()
    drive(monitor, model, duty, 10)
    assert monitor.snapshot()["failureRisk"] < ALARM_RISK


@pytest.mark.skipif(not HAS_MODELS, reason="trained models not present")
@pytest.mark.parametrize("component", ["drive_motor", "battery", "lidar", "wheel"])
def test_trained_models_warn_before_injected_failure(component):
    model, duty = make(seed=21, initial_soc=0.8)
    monitor = HealthMonitor("pallet")
    assert monitor.uses_models
    before = drive(monitor, model, duty, 300)
    assert max(s["failureRisk"] for s in before) < ALARM_RISK
    model.inject_fault(component, 420.0)
    during = drive(monitor, model, duty, 400)
    check(during[-1])
    assert during[-1]["failureRisk"] >= ALARM_RISK
    assert during[-1]["component"] == component


def test_models_are_shared():
    assert HealthMonitor("pallet").bundle is HealthMonitor("cart").bundle


def test_runtime_features_match_training_features():
    trace = D.simulate_robot("cart", seed=2, hours=0.6)
    raw = trace["raw"].astype(float)
    spec = SPECS["cart"]
    usage = F.usage_series(raw, spec)
    end = len(raw) - 1
    full = F.compute_features(raw, spec, usage, np.array([end]))
    lo = end - F.MAX_WINDOW
    cut = F.compute_features(raw[lo:], spec, usage[lo:], np.array([end - lo]))
    np.testing.assert_allclose(full, cut, rtol=1e-4, atol=1e-6)
    assert full.shape == (1, len(F.FEATURE_NAMES))


def test_table_labels_and_targets():
    trace = D.simulate_robot("pallet", seed=4, hours=2.0)
    table = D.build_table(trace, SPECS["pallet"], robot_id=0)
    assert len(table.X) == len(table.ttf) == len(table.rules)
    assert set(np.unique(table.label)) <= {0, 1}


def test_charge_recommendation_and_mission_energy(tmp_path):
    for kind in SPECS:
        assert M.charge_recommended(0.15, kind, model_dir=tmp_path)
        assert not M.charge_recommended(0.8, kind, model_dir=tmp_path)
        short = M.energy_for_mission(20.0, False, kind, model_dir=tmp_path)
        long = M.energy_for_mission(100.0, False, kind, model_dir=tmp_path)
        heavy = M.energy_for_mission(100.0, True, kind, model_dir=tmp_path)
        assert 0 < short < long < heavy
        assert 0 < M.energy_for_mission(20.0, False, kind) < M.energy_for_mission(100.0, False, kind)


def test_remap_risk_is_monotonic_and_centred_on_threshold():
    values = [M.remap_risk(p, 0.3) for p in np.linspace(0, 1, 51)]
    assert values == sorted(values) and values[0] == 0.0 and values[-1] == 1.0
    assert M.remap_risk(0.3, 0.3) == pytest.approx(0.5)


def test_incomplete_telemetry_is_ignored(tmp_path):
    monitor = HealthMonitor("pallet", model_dir=tmp_path)
    monitor.update(0.0, {})
    monitor.update(1.0, {"soc": 0.5})
    assert monitor.snapshot()["soc"] is None


@pytest.mark.skipif(not HAS_MODELS, reason="trained models not present")
def test_one_hertz_point_samples_are_enough():
    """The fleet manager forwards one telemetry sample per second."""
    model, duty = make(seed=21, initial_soc=0.8)
    monitor = HealthMonitor("pallet")
    model.inject_fault("battery", 420.0)
    risk = 0.0
    for i in range(int(400 / 0.1)):
        telemetry = model.step(0.1, *duty.step(0.1, model.soc))
        if i % 10 == 0:
            monitor.update(model.t, telemetry)
            risk = max(risk, monitor.snapshot()["failureRisk"])
    assert risk >= ALARM_RISK
