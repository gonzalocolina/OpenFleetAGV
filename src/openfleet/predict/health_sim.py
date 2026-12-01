"""Telemetry and degradation simulator for one AMR.

A physically motivated, deliberately small model: an electrical load model, an LFP
battery with internal resistance and thermal lag, lumped motor temperature, and
four hidden degradation processes that leave signatures in the telemetry.

Everything here is synthetic. The constants are plausible engineering values, not
measurements of any physical machine.

Degradation severity of a component goes from 0 (healthy) to 1 (failed) as

    severity = ((t - onset) / duration) ** exponent        (exponent > 1: accelerating)

Progression is a function of operating time only, so the ground-truth time to
failure is exact. Measurement noise and external disturbances are redrawn once per
simulated second, which keeps 1 s averages statistically identical whether the
model is stepped at 20 Hz (full simulator) or 1 Hz (dataset generation).
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from openfleet.common.specs import RobotSpec

COMPONENTS: tuple[str, ...] = ("drive_motor", "battery", "lidar", "wheel")

TELEMETRY_CHANNELS: tuple[str, ...] = (
    "soc",
    "voltage",
    "current",  # A, positive = discharge
    "battery_temp",
    "motor_current_l",
    "motor_current_r",
    "motor_temp",  # hotter of the two drive motors, degC
    "vibration",  # chassis vibration RMS, g
    "odom_slip_ratio",
    "lidar_invalid_ratio",
    "v",
    "w",
    "accel",
    "payload_kg",
    "charging",
    "battery_cycles",
)

# LFP open-circuit voltage per cell, normalised by the 3.2 V nominal cell voltage.
_OCV_SOC = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0)
_OCV_PU = tuple(v / 3.2 for v in (2.80, 3.05, 3.18, 3.22, 3.25, 3.28, 3.30, 3.33, 3.35, 3.42))

ACCEL_EFFICIENCY = 0.75
REGEN_EFFICIENCY = 0.2
AGE_FADE_PER_CYCLE = 1.2e-4  # fraction of capacity lost per equivalent full cycle


def ocv(soc, v_nom: float):
    """Pack open-circuit voltage. Accepts a float or an array."""
    if isinstance(soc, np.ndarray):
        return v_nom * np.interp(soc, _OCV_SOC, _OCV_PU)
    if soc <= 0.0:
        return v_nom * _OCV_PU[0]
    for i in range(1, len(_OCV_SOC)):
        if soc <= _OCV_SOC[i]:
            x0, x1 = _OCV_SOC[i - 1], _OCV_SOC[i]
            return v_nom * (_OCV_PU[i - 1] + (_OCV_PU[i] - _OCV_PU[i - 1]) * (soc - x0) / (x1 - x0))
    return v_nom * _OCV_PU[-1]


def nominal_resistance(spec: RobotSpec) -> float:
    """Internal resistance of a new pack at 25 degC, ohm (cells plus wiring)."""
    return 0.06 * spec.battery_voltage / spec.battery_capacity_ah


def motor_reference_current(spec: RobotSpec) -> float:
    """Per-motor current of an unloaded robot cruising at full speed."""
    return spec.drive_power_coef * spec.max_speed / (2.0 * spec.battery_voltage)


def drive_power(spec: RobotSpec, v, w, accel, payload_kg):
    """Nominal drive power split: (rolling, acceleration, braking recovery, turning, L-R difference).

    Written with arithmetic only so that it works on floats and on numpy arrays.
    """
    mass = spec.mass + payload_kg
    ratio = mass / spec.mass
    speed = abs(v)
    direction = (v > 0) * 1.0 - (v < 0) * 1.0
    along = accel * direction  # positive when speeding up
    p_roll = spec.drive_power_coef * speed * ratio
    p_acc = mass * (along + abs(along)) * 0.5 * speed / ACCEL_EFFICIENCY
    p_regen = REGEN_EFFICIENCY * mass * (abs(along) - along) * 0.5 * speed
    p_turn = 0.25 * spec.drive_power_coef * abs(w) * ratio
    diff = 0.12 * spec.drive_power_coef * w * ratio  # right wheel works harder when w > 0
    return p_roll, p_acc, p_regen, p_turn, diff


def nominal_motor_currents(spec: RobotSpec, v, w, accel, payload_kg):
    """Expected (left, right) motor current of a healthy robot, A. Floats or arrays."""
    p_roll, p_acc, _, p_turn, diff = drive_power(spec, v, w, accel, payload_kg)
    common = (p_roll + p_acc + p_turn) * 0.5
    volts = spec.battery_voltage
    return abs(common - diff * 0.5) / volts, abs(common + diff * 0.5) / volts


def expected_vibration(spec: RobotSpec, v, payload_kg):
    return 0.02 + 0.10 * abs(v) / spec.max_speed * (1.0 + 0.2 * payload_kg / spec.max_payload)


def expected_slip(spec: RobotSpec, w, payload_kg):
    return 0.01 + 0.01 * abs(w) / spec.max_yaw_rate + 0.008 * payload_kg / spec.max_payload


@dataclass(slots=True)
class Fault:
    """One degradation process. `onset_s` and times are in model (operating) seconds."""

    component: str
    onset_s: float
    time_to_failure_s: float
    exponent: float = 2.0
    intensity: float = 1.0
    side: int = 0  # drive motor affected: 0 left, 1 right

    @property
    def failure_time(self) -> float:
        return self.onset_s + self.time_to_failure_s

    def severity(self, t: float) -> float:
        x = (t - self.onset_s) / self.time_to_failure_s
        if x <= 0.0:
            return 0.0
        return 1.0 if x >= 1.0 else x**self.exponent


class RobotHealthModel:
    """Telemetry and hidden health state of one robot.

    Parameters
    ----------
    spec:
        Robot specification (`openfleet.common.specs`).
    seed:
        Seeds every random quantity; identical seeds and inputs give identical output.
    initial_soc:
        State of charge at t = 0, in [0, 1].
    faults:
        ``"random"`` (default): each component starts degrading at a random time,
        on average `mean_onset_s` of operation from now. ``None``, ``False`` or ``[]``:
        healthy until `inject_fault` is called. A list of `Fault` or
        ``(component, onset_s, time_to_failure_s)`` tuples: exactly those.
    mean_onset_s, ttf_range_s:
        Parameters of the random processes: exponential onset, log-uniform duration.
    """

    def __init__(
        self,
        spec: RobotSpec,
        seed: int = 0,
        initial_soc: float = 0.9,
        faults: str | Iterable | bool | None = "random",
        *,
        mean_onset_s: float = 50 * 3600.0,
        ttf_range_s: tuple[float, float] = (1800.0, 6 * 3600.0),
        battery_cycles: float | None = None,
    ):
        self.spec = spec
        self.rng = random.Random(seed)
        self.t = 0.0
        self.soc = min(max(float(initial_soc), 0.0), 1.0)
        self.mean_onset_s = mean_onset_s
        self.ttf_range_s = ttf_range_s
        self._random_faults = isinstance(faults, str)
        u = self.rng.uniform

        # Unit-to-unit variability, unknown to any predictor.
        self.cycles = u(0.0, 1500.0) if battery_cycles is None else float(battery_cycles)
        self.ambient = u(16.0, 28.0)
        self._ambient_phase = u(0.0, 2.0 * math.pi)
        self._r_gain = u(0.9, 1.15)
        self._current_gain = (u(0.93, 1.07), u(0.93, 1.07))
        self._vib_gain = u(0.8, 1.25)
        self._slip_gain = u(0.8, 1.3)
        self._lidar_base = u(0.01, 0.06)
        self._idle_gain = u(0.92, 1.08)

        self.r_nominal = nominal_resistance(spec)
        self._i_ref = motor_reference_current(spec)
        self.battery_temp = self.ambient
        self.motor_temp = [self.ambient, self.ambient]

        self.faults: dict[str, Fault] = {}
        if self._random_faults:
            if faults != "random":
                raise ValueError(f"unknown fault mode {faults!r}")
            for comp in COMPONENTS:
                self._schedule_random(comp)
        elif faults:
            for f in faults:
                f = f if isinstance(f, Fault) else self._new_fault(*f)
                self._check(f.component)
                self.faults[f.component] = f

        self.failed = False
        self.failed_component: str | None = None

        self._noise_clock = 1.0
        self._z = [0.0] * 10
        self._events: dict[str, tuple[float, float]] = {}  # kind -> (end time, magnitude)

    # ------------------------------------------------------------------ faults

    @staticmethod
    def _check(component: str) -> None:
        if component not in COMPONENTS:
            raise ValueError(f"unknown component {component!r}; expected one of {COMPONENTS}")

    def _new_fault(self, component: str, onset_s: float, time_to_failure_s: float) -> Fault:
        self._check(component)
        return Fault(
            component,
            float(onset_s),
            max(float(time_to_failure_s), 1.0),
            exponent=self.rng.uniform(1.5, 3.0),
            intensity=self.rng.uniform(0.7, 1.3),
            side=self.rng.randrange(2),
        )

    def _schedule_random(self, component: str) -> None:
        onset = self.t + self.rng.expovariate(1.0 / self.mean_onset_s)
        lo, hi = self.ttf_range_s
        ttf = math.exp(self.rng.uniform(math.log(lo), math.log(hi)))
        self.faults[component] = self._new_fault(component, onset, ttf)

    def inject_fault(self, component: str, time_to_failure_s: float) -> None:
        """Start degrading `component` now; it fails after `time_to_failure_s` seconds."""
        self.faults[component] = self._new_fault(component, self.t, time_to_failure_s)

    def repair(self, component: str | None = None) -> None:
        """Replace a component (or all of them) with a healthy one."""
        for comp in COMPONENTS if component is None else (component,):
            self._check(comp)
            self.faults.pop(comp, None)
            if self._random_faults:
                self._schedule_random(comp)
        self.failed_component = next((c for c, f in self.faults.items() if self.t >= f.failure_time), None)
        self.failed = self.failed_component is not None

    @property
    def degradation(self) -> dict[str, float]:
        """Ground-truth severity per component, 0..1."""
        return {c: self.faults[c].severity(self.t) if c in self.faults else 0.0 for c in COMPONENTS}

    @property
    def next_failure(self) -> tuple[float, str] | None:
        """Ground truth: (seconds until failure, component) of the soonest scheduled failure."""
        if self.failed:
            return 0.0, self.failed_component
        if not self.faults:
            return None
        f = min(self.faults.values(), key=lambda x: x.failure_time)
        return max(f.failure_time - self.t, 0.0), f.component

    @property
    def time_to_failure(self) -> float:
        """Ground-truth seconds until the next failure (`inf` if none is scheduled)."""
        nf = self.next_failure
        return math.inf if nf is None else nf[0]

    @property
    def capacity_ah(self) -> float:
        """Usable capacity including ageing and any cell fault."""
        soh = 1.0 - AGE_FADE_PER_CYCLE * self.cycles
        f = self.faults.get("battery")
        d = f.severity(self.t) * f.intensity if f else 0.0
        return self.spec.battery_capacity_ah * soh * max(1.0 - 0.4 * d, 0.3)

    # ------------------------------------------------------------------ physics

    def _redraw_noise(self) -> None:
        g = self.rng.gauss
        self._z = [g(0.0, 1.0) for _ in range(10)]
        # External disturbances that look a bit like faults but go away.
        r = self.rng.random
        if r() < 1.0 / 900.0:
            kind = ("rough_floor", "slippery", "open_area", "ramp")[self.rng.randrange(4)]
            self._events[kind] = (self.t + self.rng.uniform(20.0, 180.0), self.rng.uniform(0.3, 1.0))
        for kind in [k for k, (end, _) in self._events.items() if self.t > end]:
            del self._events[kind]

    def _event(self, kind: str) -> float:
        e = self._events.get(kind)
        return e[1] if e else 0.0

    def advance(
        self, dt: float, v: float, w: float, accel: float, payload_kg: float, charging: bool
    ) -> tuple:
        """Fast path used by dataset generation: like `step` but returns a tuple
        ordered as `TELEMETRY_CHANNELS`."""
        spec = self.spec
        self.t += dt
        self._noise_clock += dt
        if self._noise_clock >= 1.0 - 1e-9:
            self._noise_clock %= 1.0
            if self._noise_clock > 1.0 - 1e-9:
                self._noise_clock = 0.0
            self._redraw_noise()
        z = self._z

        sev = {"drive_motor": 0.0, "battery": 0.0, "lidar": 0.0, "wheel": 0.0}
        side = 0
        for comp, f in self.faults.items():
            d = f.severity(self.t)
            sev[comp] = d * f.intensity
            if comp == "drive_motor":
                side = f.side
            if not self.failed and self.t >= f.failure_time - 1e-9:
                self.failed, self.failed_component = True, comp
        d_mot, d_bat, d_lid, d_whl = sev["drive_motor"], sev["battery"], sev["lidar"], sev["wheel"]

        speed = abs(v)
        moving = speed > 0.02 or abs(w) > 0.02
        speed_pu = speed / spec.max_speed
        load_pu = payload_kg / spec.max_payload

        # --- drive train
        p_roll, p_acc, p_regen, p_turn, diff = drive_power(spec, v, w, accel, payload_kg)
        ramp = 1.0 + 0.25 * self._event("ramp")
        common = (p_roll * ramp + p_acc + p_turn) * 0.5
        volts = spec.battery_voltage
        motor_i = [abs(common - diff * 0.5) / volts, abs(common + diff * 0.5) / volts]
        extra_w = 0.0
        for k in (0, 1):
            gain = self._current_gain[k]
            if moving:
                gain *= 1.0 + 0.06 * d_whl
                if k == side:
                    gain *= 1.0 + 0.45 * d_mot
            i_k = motor_i[k] * gain
            if moving and k == side:
                i_k += 0.15 * self._i_ref * d_mot
            extra_w += (i_k - motor_i[k]) * volts
            motor_i[k] = i_k
        p_drive = max(p_roll * ramp + p_acc + p_turn - p_regen + extra_w, 0.0)

        # --- battery
        aging = 1.0 + 2.0 * AGE_FADE_PER_CYCLE * self.cycles
        cold = 1.0 + 0.015 * max(25.0 - self.battery_temp, 0.0)
        r_int = self.r_nominal * self._r_gain * aging * cold * (1.0 + 4.0 * d_bat)
        capacity = self.capacity_ah
        v_oc = ocv(self.soc, volts) - 0.05 * volts * d_bat
        if charging:
            if self.soc >= 0.999:
                current = 0.0
            else:
                taper = 1.0 if self.soc < 0.9 else max((1.0 - self.soc) / 0.1, 0.05)
                current = -spec.charger_power / volts * taper
        else:
            power = spec.idle_power * self._idle_gain + p_drive
            disc = max(v_oc * v_oc - 4.0 * r_int * power, 0.0)
            current = (v_oc - math.sqrt(disc)) / (2.0 * r_int)
        d_ah = current * dt / 3600.0
        self.soc = min(max(self.soc - d_ah / capacity, 0.0), 1.0)
        self.cycles += abs(d_ah) / (2.0 * spec.battery_capacity_ah)
        voltage = v_oc - current * r_int

        # --- thermal
        ambient = self.ambient + 3.0 * math.sin(self.t / 14400.0 + self._ambient_phase)
        bt_target = ambient + 0.25 * current * current * r_int + 12.0 * d_bat
        self.battery_temp += (bt_target - self.battery_temp) * min(dt / (900.0 if d_bat else 1800.0), 1.0)
        for k in (0, 1):
            ratio = motor_i[k] / self._i_ref
            target = ambient + 6.0 * min(ratio * ratio, 12.0)
            if k == side:
                target += 30.0 * d_mot
            self.motor_temp[k] += (target - self.motor_temp[k]) * min(dt / 420.0, 1.0)

        # --- condition monitoring signals
        vib = expected_vibration(spec, v, payload_kg) * self._vib_gain
        if moving:
            root = math.sqrt(speed_pu)
            vib += 0.22 * d_mot * root + 0.11 * d_whl * speed_pu
            vib += 0.10 * self._event("rough_floor") * speed_pu
            vib *= max(1.0 + 0.12 * z[0] + 0.15 * z[1] * (d_mot + d_whl), 0.3)
        else:
            vib = 0.02 * self._vib_gain * (1.0 + 0.2 * abs(z[0])) + 0.01 * d_mot

        slip = 0.0
        if moving:
            slip = expected_slip(spec, w, payload_kg) * self._slip_gain
            slip += 0.11 * d_whl * (0.7 + 0.6 * load_pu + 0.6 * abs(w) / spec.max_yaw_rate)
            slip += 0.06 * self._event("slippery")
            slip = max(slip * (1.0 + 0.25 * z[2]), 0.0)

        lidar = self._lidar_base + 0.012 * z[3] + 0.18 * self._event("open_area")
        if d_lid:
            lidar += 0.45 * d_lid * max(1.0 + 0.2 * z[4], 0.0)
        lidar = min(max(lidar, 0.0), 1.0)

        noisy_i_l = max(motor_i[0] * (1.0 + 0.03 * z[5]) + (0.02 * self._i_ref * abs(z[6])), 0.0)
        noisy_i_r = max(motor_i[1] * (1.0 + 0.03 * z[6]) + (0.02 * self._i_ref * abs(z[5])), 0.0)

        return (
            self.soc,
            voltage + 0.0015 * volts * z[7],
            current * (1.0 + 0.02 * z[8]),
            self.battery_temp + 0.15 * z[9],
            noisy_i_l,
            noisy_i_r,
            max(self.motor_temp) + 0.25 * z[8],
            vib,
            slip,
            lidar,
            float(v),
            float(w),
            float(accel),
            float(payload_kg),
            bool(charging),
            self.cycles,
        )

    def step(
        self,
        dt: float,
        v: float,
        w: float,
        accel: float = 0.0,
        payload_kg: float = 0.0,
        charging: bool = False,
    ) -> dict:
        """Advance by `dt` seconds and return the telemetry the robot would report."""
        out = dict(zip(TELEMETRY_CHANNELS, self.advance(dt, v, w, accel, payload_kg, charging), strict=True))
        out["t"] = self.t
        out["failed"] = self.failed
        out["failed_component"] = self.failed_component
        return out
