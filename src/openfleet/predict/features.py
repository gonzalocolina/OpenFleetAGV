"""Rolling-window features over 1 Hz telemetry.

One implementation serves both training (many window ends over a long trace) and the
runtime monitor (one window end over a ring buffer), so there is no train/serve skew.

Raw signals are first turned into residuals against what a *healthy, nominal* robot
of the same type would show under the same speed, turn rate and load. Nothing here
uses hidden simulator state: only the telemetry and the robot spec.
"""

from __future__ import annotations

import numpy as np

from openfleet.common.specs import RobotSpec
from openfleet.predict.health_sim import (
    TELEMETRY_CHANNELS,
    expected_slip,
    expected_vibration,
    motor_reference_current,
    nominal_motor_currents,
    nominal_resistance,
    ocv,
)

CH = {name: i for i, name in enumerate(TELEMETRY_CHANNELS)}

WINDOWS = (15, 60, 300, 900)  # seconds (samples at 1 Hz)
_STD_WINDOWS = (15, 60, 300)
_TREND_WINDOWS = (60, 300, 900)
_RATIO_WINDOWS = (300, 900)
_DELTA_WINDOWS = (15, 60)  # each compared with the longest window
MAX_WINDOW = max(WINDOWS)
USAGE_TAU_S = 3600.0
_MIN_WEIGHT = 3.0

# (name, weight): "mov" = only while moving, "dis" = only while discharging.
_SIGNALS = (
    ("vib_res", "mov"),
    ("cur_res_l", "mov"),
    ("cur_res_r", "mov"),
    ("cur_res_max", "mov"),
    ("cur_asym", "mov"),
    ("slip_res", "mov"),
    ("lidar", "all"),
    ("motor_temp", "all"),
    ("motor_batt_dt", "all"),
    ("batt_temp", "all"),
    ("sag", "dis"),
    ("speed", "all"),
    ("payload", "all"),
    ("moving", "all"),
    ("drain", "dis"),  # SOC per minute at nominal capacity
)
_SIG = {name: i for i, (name, _) in enumerate(_SIGNALS)}
_STD = ("vib_res", "slip_res", "lidar", "cur_res_max")
_TREND = ("lidar", "motor_temp", "slip_res", "vib_res", "cur_res_max", "batt_temp", "sag")
_DELTA = ("vib_res", "slip_res", "lidar", "motor_temp", "cur_res_max")
_POINT = ("soc", "voltage_pu", "cycles", "is_cart", "usage_ema")


def feature_names() -> list[str]:
    names = [f"{s}_mean_{w}" for w in WINDOWS for s, _ in _SIGNALS]
    names += [f"{s}_std_{w}" for w in _STD_WINDOWS for s in _STD]
    names += [f"{s}_trend_{w}" for w in _TREND_WINDOWS for s in _TREND]
    names += [f"{s}_delta_{w}" for w in _DELTA_WINDOWS for s in _DELTA]
    names += [f"{n}_{w}" for w in _RATIO_WINDOWS for n in ("r_excess", "drain_ratio")]
    return names + list(_POINT)


FEATURE_NAMES: list[str] = feature_names()
FEATURE_INDEX: dict[str, int] = {n: i for i, n in enumerate(FEATURE_NAMES)}


class UsageEma:
    """Long-memory average discharge rate (SOC per minute), skipping charging time."""

    ALPHA = 1.0 - float(np.exp(-1.0 / USAGE_TAU_S))

    def __init__(self) -> None:
        self.s = 0.0
        self.n = 0.0

    def update(self, drain_per_min: float, charging: bool) -> float:
        if not charging:
            a = self.ALPHA
            self.s += a * (drain_per_min - self.s)
            self.n += a * (1.0 - self.n)
        return self.s / self.n if self.n > 0.0 else float("nan")


def usage_series(raw: np.ndarray, spec: RobotSpec) -> np.ndarray:
    """`UsageEma` applied to a whole trace."""
    ema = UsageEma()
    drain = (raw[:, CH["current"]] / spec.battery_capacity_ah / 60.0).tolist()
    charging = (raw[:, CH["charging"]] > 0.5).tolist()
    return np.array([ema.update(d, c) for d, c in zip(drain, charging, strict=True)])


def _signals(raw: np.ndarray, spec: RobotSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample signals, their weights, and numerator/denominator pairs for the ratios."""
    col = {name: raw[:, i] for name, i in CH.items()}
    v, w, accel, payload = col["v"], col["w"], col["accel"], col["payload_kg"]
    dis = (col["charging"] <= 0.5).astype(float)
    mov = ((np.abs(v) > 0.05) | (np.abs(w) > 0.05)).astype(float)
    i_ref = motor_reference_current(spec)
    exp_l, exp_r = nominal_motor_currents(spec, v, w, accel, payload)
    res_l = (col["motor_current_l"] - exp_l) / i_ref
    res_r = (col["motor_current_r"] - exp_r) / i_ref

    current = col["current"]
    volts = spec.battery_voltage
    cold = 1.0 + 0.015 * np.maximum(25.0 - col["battery_temp"], 0.0)
    r_nom = nominal_resistance(spec) * cold
    v_err = col["voltage"] - (ocv(col["soc"], volts) - current * r_nom)

    n = len(raw)
    x = np.empty((n, len(_SIGNALS)))
    x[:, _SIG["vib_res"]] = col["vibration"] - expected_vibration(spec, v, payload)
    x[:, _SIG["cur_res_l"]] = res_l
    x[:, _SIG["cur_res_r"]] = res_r
    x[:, _SIG["cur_res_max"]] = np.maximum(res_l, res_r)
    x[:, _SIG["cur_asym"]] = np.abs(res_l - res_r)
    x[:, _SIG["slip_res"]] = col["odom_slip_ratio"] - expected_slip(spec, w, payload)
    x[:, _SIG["lidar"]] = col["lidar_invalid_ratio"]
    x[:, _SIG["motor_temp"]] = col["motor_temp"]
    x[:, _SIG["motor_batt_dt"]] = col["motor_temp"] - col["battery_temp"]
    x[:, _SIG["batt_temp"]] = col["battery_temp"]
    x[:, _SIG["sag"]] = v_err / volts
    x[:, _SIG["speed"]] = np.abs(v) / spec.max_speed
    x[:, _SIG["payload"]] = payload / spec.max_payload
    x[:, _SIG["moving"]] = mov
    x[:, _SIG["drain"]] = current / spec.battery_capacity_ah / 60.0

    weights = {"mov": mov, "dis": dis, "all": np.ones(n)}
    wt = np.stack([weights[k] for _, k in _SIGNALS], axis=1)

    # Resistance excess: least-squares dR/R_nom from the voltage error under load.
    load = np.maximum(current, 0.0) * dis
    r_num = -v_err * load
    r_den = load * load * r_nom
    # Observed SOC drop over the drop expected from coulomb counting (capacity fade).
    dsoc = np.zeros(n)
    dsoc[1:] = col["soc"][:-1] - col["soc"][1:]
    dsoc *= dis
    expected = current / (spec.battery_capacity_ah * 3600.0) * dis
    expected[0] = 0.0
    num = np.stack([r_num, dsoc], axis=1)
    den = np.stack([r_den, expected], axis=1)
    return x, wt, num, den


def _cumsum0(a: np.ndarray) -> np.ndarray:
    out = np.zeros((a.shape[0] + 1,) + a.shape[1:])
    np.cumsum(a, axis=0, out=out[1:])
    return out


def compute_features(raw: np.ndarray, spec: RobotSpec, usage: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Feature matrix `(len(ends), len(FEATURE_NAMES))`.

    `raw` is `(T, len(TELEMETRY_CHANNELS))` at 1 Hz, `usage` the matching `usage_series`,
    and each window covers the samples up to and including `ends[k]` (shorter at the
    start of a trace).
    """
    raw = np.asarray(raw, dtype=float)
    ends = np.asarray(ends, dtype=np.int64)
    x, wt, num, den = _signals(raw, spec)
    cw = _cumsum0(wt)
    cx = _cumsum0(x * wt)
    cxx = _cumsum0(x * x * wt)
    cn = _cumsum0(num)
    cd = _cumsum0(den)
    stop = ends + 1

    def mean(start: np.ndarray, end: np.ndarray, c: np.ndarray) -> np.ndarray:
        total = cw[end] - cw[start]
        out = np.full_like(total, np.nan)
        np.divide(c[end] - c[start], total, out=out, where=total >= _MIN_WEIGHT)
        return out

    means, stds, trends = {}, {}, {}
    for width in WINDOWS:
        start = np.maximum(stop - width, 0)
        mid = (start + stop) // 2
        means[width] = mean(start, stop, cx)
        stds[width] = np.sqrt(np.maximum(mean(start, stop, cxx) - means[width] ** 2, 0.0))
        trends[width] = mean(mid, stop, cx) - mean(start, mid, cx)

    blocks = [means[w] for w in WINDOWS]
    blocks += [stds[w][:, [_SIG[s] for s in _STD]] for w in _STD_WINDOWS]
    blocks += [trends[w][:, [_SIG[s] for s in _TREND]] for w in _TREND_WINDOWS]
    delta = [_SIG[s] for s in _DELTA]
    blocks += [means[w][:, delta] - means[MAX_WINDOW][:, delta] for w in _DELTA_WINDOWS]
    for width in _RATIO_WINDOWS:
        start = np.maximum(stop - width, 0)
        n_sum, d_sum = cn[stop] - cn[start], cd[stop] - cd[start]
        ratio = np.full_like(n_sum, np.nan)
        # Require enough discharge/load in the window for the ratio to mean anything.
        enough = np.stack([d_sum[:, 0] > 1e-6, d_sum[:, 1] > 0.003], axis=1)
        np.divide(n_sum, d_sum, out=ratio, where=enough)
        blocks.append(ratio)

    point = np.stack(
        [
            raw[ends, CH["soc"]],
            raw[ends, CH["voltage"]] / spec.battery_voltage,
            raw[ends, CH["battery_cycles"]],
            np.full(len(ends), float(spec.kind == "cart")),
            np.asarray(usage, dtype=float)[ends],
        ],
        axis=1,
    )
    blocks.append(point)
    return np.concatenate(blocks, axis=1).astype(np.float32)


# Raw signals watched by the threshold-rule baseline; +1 = high is bad, -1 = low is bad.
RULE_SIGNALS = (
    ("vibration", 1),
    ("motor_current", 1),
    ("motor_temp", 1),
    ("slip_ratio", 1),
    ("lidar_invalid_ratio", 1),
    ("battery_temp", 1),
    ("voltage_pu", -1),
)


def rule_signals(raw: np.ndarray, spec: RobotSpec, ends: np.ndarray, window: int = 60) -> np.ndarray:
    """Plain 1 min averages of raw signals (minimum for voltage), `(len(ends), 7)`."""
    raw = np.asarray(raw, dtype=float)
    ends = np.asarray(ends, dtype=np.int64)
    values = np.stack(
        [
            raw[:, CH["vibration"]],
            np.maximum(raw[:, CH["motor_current_l"]], raw[:, CH["motor_current_r"]]),
            raw[:, CH["motor_temp"]],
            raw[:, CH["odom_slip_ratio"]],
            raw[:, CH["lidar_invalid_ratio"]],
            raw[:, CH["battery_temp"]],
        ],
        axis=1,
    )
    c = _cumsum0(values)
    start = np.maximum(ends + 1 - window, 0)
    means = (c[ends + 1] - c[start]) / (ends + 1 - start)[:, None]
    # Voltage dips matter, so take the minimum over the window.
    volt = raw[:, CH["voltage"]] / spec.battery_voltage
    padded = np.concatenate([np.full(window - 1, np.inf), volt])
    v_min = np.lib.stride_tricks.sliding_window_view(padded, window)[ends].min(axis=1)
    return np.concatenate([means, v_min[:, None]], axis=1).astype(np.float32)
