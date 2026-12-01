"""Synthetic duty cycle of a warehouse AMR: missions, docking, handling, idling, charging.

Closed loop with the health model (it decides to charge from the reported SOC) and
usable at any time step, so the same generator drives 1 Hz dataset generation and
20 Hz end-to-end evaluation.
"""

from __future__ import annotations

import math
import random

from openfleet.common.specs import DROP_TIME, PICK_TIME, RobotSpec


class DutyCycle:
    """Produces `(v, w, accel, payload_kg, charging)` for each time step.

    `leg_id` / `leg_loaded` identify the current transport leg (driving plus
    docking); `leg_id` is -1 outside legs. They are only used to build the
    energy-per-mission data set.
    """

    def __init__(self, spec: RobotSpec, seed: int = 0, busy: bool = False):
        self.spec = spec
        self.rng = random.Random(seed ^ 0x5F5E100)
        self.v = 0.0
        self.payload = 0.0
        self.leg_id = -1
        self.leg_loaded = False
        self._legs = 0
        self._queue: list[tuple] = []
        self._phase: tuple | None = None
        self._left = 0.0
        self._turn_left = 0.0
        self._turn_w = 0.0
        self._regime_left = 0.0
        self.busy = busy
        self._charge_below = self.rng.uniform(0.12, 0.35)
        self._charge_until = self.rng.uniform(0.75, 0.99)
        self._charging = False

    def _new_regime(self) -> None:
        u = self.rng.uniform
        self._regime_left = u(1800.0, 3 * 3600.0)
        self._idle_mean = 8.0 if self.busy else math.exp(u(math.log(10.0), math.log(600.0)))
        self._load_mean = u(0.2, 0.9)
        self._speed_factor = u(0.65, 1.0)

    def _plan(self, soc: float) -> None:
        rng = self.rng
        if soc < self._charge_below or (soc < 0.55 and rng.random() < 0.04):
            self._queue = [
                ("drive", rng.uniform(10.0, 40.0), False, False),
                ("dock", 12.0, False, False),
                ("charge",),
            ]
            return
        load = self.spec.max_payload * min(max(rng.gauss(self._load_mean, 0.15), 0.05), 1.0)
        self._queue = [
            ("drive", rng.uniform(8.0, 70.0), False, True),
            ("dock", rng.uniform(10.0, 20.0), False, True),
            ("wait", PICK_TIME * rng.uniform(0.8, 1.3)),
            ("load", load),
            ("drive", rng.uniform(8.0, 70.0), True, True),
            ("dock", rng.uniform(10.0, 20.0), True, True),
            ("wait", DROP_TIME * rng.uniform(0.8, 1.3)),
            ("load", 0.0),
            ("wait", rng.expovariate(1.0 / self._idle_mean)),
        ]

    def _next_phase(self, soc: float) -> None:
        while True:
            if not self._queue:
                self._plan(soc)
            phase = self._queue.pop(0)
            kind = phase[0]
            if kind == "load":
                self.payload = phase[1]
                continue
            self._phase = phase
            if kind in ("drive", "dock"):
                _, amount, loaded, mission = phase
                self._left = amount  # metres for "drive", seconds for "dock"
                if kind == "drive":
                    self.leg_id, self.leg_loaded = (self._legs, loaded) if mission else (-1, False)
                    self._legs += 1
            elif kind == "wait":
                self.leg_id = -1
                self._left = phase[1]
            else:  # charge
                self.leg_id = -1
                self._charging = True
                self._charge_until = self.rng.uniform(0.75, 0.99)
            return

    def step(self, dt: float, soc: float) -> tuple[float, float, float, float, bool]:
        self._regime_left -= dt
        if self._regime_left <= 0.0:
            self._new_regime()
        if self._phase is None:
            self._next_phase(soc)
        spec = self.spec
        rng = self.rng
        kind = self._phase[0]
        target = 0.0
        w = 0.0
        charging = False
        done = False

        if kind == "drive":
            limit = spec.max_speed_loaded if self.payload > 0 else spec.max_speed
            target = limit * self._speed_factor
            # Brake in time for the end of the leg.
            target = min(target, max(math.sqrt(2.0 * spec.max_accel * max(self._left, 0.0)), 0.1))
            if self._turn_left <= 0.0 and rng.random() < dt / 9.0:
                self._turn_left = rng.uniform(1.5, 4.0)
                self._turn_w = rng.choice((-1.0, 1.0)) * rng.uniform(0.3, 0.8) * spec.max_yaw_rate
            if self._turn_left > 0.0:
                self._turn_left -= dt
                w = self._turn_w
                target *= 0.6
        elif kind == "dock":
            target = 0.2
        elif kind == "charge":
            charging = True

        prev = self.v
        step = spec.max_accel * dt
        self.v = prev + min(max(target - prev, -step), step)
        accel = (self.v - prev) / dt

        if kind == "drive":
            self._left -= self.v * dt
            done = self._left <= 0.0
        elif kind == "dock" or kind == "wait":
            self._left -= dt
            done = self._left <= 0.0
        elif soc >= self._charge_until:
            self._charging = False
            done = True

        out = (self.v, w, accel, self.payload, charging)
        if done:
            self._phase = None
            self._turn_left = 0.0
        return out
