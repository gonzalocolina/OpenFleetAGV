"""Runtime health monitor: telemetry in, dashboard / fleet-manager quantities out."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from openfleet.common.specs import SPECS
from openfleet.predict import features as F
from openfleet.predict import models as M
from openfleet.predict.dataset import DECISION_EVERY_S, MIN_HISTORY_S, SMOOTH_ALPHA
from openfleet.predict.health_sim import COMPONENTS, TELEMETRY_CHANNELS, motor_reference_current

ALARM_RISK = 0.5  # `failureRisk` at or above this means: take the robot out of service
COMPONENT_RISK = 0.25  # name a component from this risk upwards
LOW_MINUTES = 30.0
_KEEP = F.MAX_WINDOW + 1


class HealthMonitor:
    """Predictions for one robot.

    Call `update(t, telemetry)` every simulation step, or with one sample per second;
    samples are averaged into 1 s bins and predictions are refreshed every few
    seconds. `snapshot()` is cheap.

    `failureRisk` is a score in 0..1, monotonic in the model's probability of a
    failure within `models.meta["horizon_s"]` seconds and rescaled so that the alarm
    threshold chosen on validation data reads 0.5. Without model files a threshold
    rule heuristic takes over, with the same scale.
    """

    def __init__(self, kind: str, model_dir: str | Path = M.DEFAULT_MODEL_DIR):
        self.kind = kind
        self.spec = SPECS[kind]
        self.model_dir = Path(model_dir)
        self.bundle = M.load_bundle(self.model_dir)
        meta = self.bundle.meta
        self.uses_models = self.bundle.failure is not None
        rules = meta.get("baseline", {}).get("rules", {}).get(kind)
        if rules is None:
            rules = M.default_rules()
            i = [n for n, _ in F.RULE_SIGNALS].index("motor_current")
            i_ref = motor_reference_current(self.spec)
            rules["typical"][i], rules["limit"][i] = i_ref, 5.0 * i_ref
        self._rules = rules
        self.reset()

    def reset(self) -> None:
        """Forget all history (after maintenance)."""
        self._buf = np.zeros((2 * _KEEP, len(TELEMETRY_CHANNELS)))
        self._usage_buf = np.zeros(2 * _KEEP)
        self._n = 0  # rows currently in the buffer
        self.samples = 0  # 1 s samples since reset
        self._usage = F.UsageEma()
        self._acc = [0.0] * len(TELEMETRY_CHANNELS)
        self._count = 0
        self._bin: int | None = None
        self._last: dict | None = None
        self._p: float | None = None  # smoothed failure probability / rule score
        self._pc: np.ndarray | None = None
        self._drain: float | None = None  # predicted SOC per minute
        self._risk = 0.0
        self._component: str | None = None
        self._anomaly = 0.0
        self._failed: str | None = None

    def update(self, t: float, telemetry: dict) -> None:
        """Feed one `RobotHealthModel.step` dict. Incomplete samples are ignored."""
        try:
            values = [float(telemetry[name]) for name in TELEMETRY_CHANNELS]
        except (KeyError, TypeError, ValueError):
            return
        bin_ = int(t + 1e-6)
        if self._bin is not None and bin_ != self._bin:
            if bin_ < self._bin or (self._failed and not telemetry.get("failed")):
                self.reset()  # clock restarted, or the robot has been repaired
            else:
                self._flush()
        self._bin = bin_
        acc = self._acc
        for i, value in enumerate(values):
            acc[i] += value
        self._count += 1
        self._last = telemetry
        if telemetry.get("failed"):
            self._failed = telemetry.get("failed_component")

    def _flush(self) -> None:
        if not self._count:
            return
        if self._n == len(self._buf):
            self._buf[:_KEEP] = self._buf[-_KEEP:]
            self._usage_buf[:_KEEP] = self._usage_buf[-_KEEP:]
            self._n = _KEEP
        row = self._buf[self._n]
        row[:] = self._acc
        row /= self._count
        charging = row[F.CH["charging"]] > 0.5
        drain = row[F.CH["current"]] / self.spec.battery_capacity_ah / 60.0
        self._usage_buf[self._n] = self._usage.update(float(drain), bool(charging))
        self._n += 1
        self.samples += 1
        self._acc = [0.0] * len(TELEMETRY_CHANNELS)
        self._count = 0
        if self.samples % DECISION_EVERY_S == 0:
            self._predict()

    def _smooth(self, old, new):
        return new if old is None else old + SMOOTH_ALPHA * (new - old)

    def _predict(self) -> None:
        lo = max(self._n - _KEEP, 0)
        raw = self._buf[lo : self._n]
        ends = np.array([len(raw) - 1])
        X = None
        if self.bundle.meta:
            X = F.compute_features(raw, self.spec, self._usage_buf[lo : self._n], ends)
        ready = self.samples >= MIN_HISTORY_S

        if self.uses_models:
            meta = self.bundle.meta
            self._p = self._smooth(self._p, float(self.bundle.failure_probability(X)[0]))
            self._risk = M.remap_risk(self._p, meta["failure"]["threshold"]) if ready else 0.0
            if self.bundle.component is not None:
                self._pc = self._smooth(self._pc, self.bundle.component_probability(X)[0])
                self._component = COMPONENTS[int(np.argmax(self._pc))]
            self._anomaly = float(M.anomaly_score(X, meta["anomaly"][self.kind])[0]) if ready else 0.0
        else:
            scores = M.rule_scores(F.rule_signals(raw, self.spec, ends), self._rules)[0]
            self._p = self._smooth(self._p, float(scores.max()))
            self._risk = min(max(0.5 * self._p, 0.0), 1.0) if ready else 0.0
            self._component = M.RULE_COMPONENT[int(np.argmax(scores))]
            self._anomaly = self._risk

        if self.bundle.battery is not None:
            self._drain = float(self.bundle.drain_per_minute(X)[0])

    def _minutes_to_empty(self, soc: float) -> float:
        rate = self._drain
        if rate is None:
            # Coulomb counting on the running average, or a typical duty at start-up.
            rate = self._usage.s / self._usage.n if self._usage.n > 0 else 0.0
            if self.samples < 60:
                spec = self.spec
                typical_w = spec.idle_power + 0.4 * spec.drive_power_coef * spec.max_speed
                rate = typical_w / spec.battery_wh / 60.0
        return float(min(soc / max(rate, 1e-6), M.MAX_MINUTES))

    def snapshot(self) -> dict:
        if self._last is None:
            return {
                "failureRisk": 0.0,
                "component": None,
                "anomaly": 0.0,
                "minutesToEmpty": None,
                "chargeRecommended": False,
                "soc": None,
                "voltage": None,
            }
        soc = float(self._last["soc"])
        minutes = self._minutes_to_empty(soc)
        soh = M.state_of_health(float(self._last.get("battery_cycles", 0.0)))
        recommend = M.charge_recommended(soc, self.kind, soh=soh, model_dir=self.model_dir)
        risk, component = self._risk, self._component
        if self._failed:
            risk, component = 1.0, self._failed
        return {
            "failureRisk": round(float(risk), 4),
            "component": component if risk >= COMPONENT_RISK else None,
            "anomaly": round(float(self._anomaly), 4),
            "minutesToEmpty": round(minutes, 1),
            "chargeRecommended": bool(recommend or minutes < LOW_MINUTES),
            "soc": round(soc, 4),
            "voltage": round(float(self._last["voltage"]), 2),
        }
