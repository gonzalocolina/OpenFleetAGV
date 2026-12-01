"""Predictive models: failure risk, failing component, anomaly score, battery, baselines.

`load_bundle` returns whatever is available on disk; every consumer must cope with
missing parts (LightGBM or the model files may be absent).
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from openfleet.common.specs import SPECS
from openfleet.predict import features as F
from openfleet.predict.health_sim import AGE_FADE_PER_CYCLE, COMPONENTS

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "predict"

DEFAULT_RESERVE_SOC = 0.20
DEFAULT_MISSION_M = 120.0
MAX_MINUTES = 2000.0

_BATTERY_SIGNALS = ("drain", "speed", "payload", "moving")
BATTERY_FEATURES: list[str] = [
    "soc",
    "voltage_pu",
    "batt_temp_mean_300",
    "cycles",
    "is_cart",
    "usage_ema",
    *[f"{s}_mean_{w}" for s in _BATTERY_SIGNALS for w in F.WINDOWS],
    "sag_mean_900",
    "r_excess_300",
    "r_excess_900",
    "drain_ratio_900",
]
BATTERY_COLUMNS = [F.FEATURE_INDEX[n] for n in BATTERY_FEATURES]

ANOMALY_FEATURES: list[str] = [
    "vib_res_mean_60",
    "vib_res_mean_300",
    "cur_res_max_mean_60",
    "cur_res_max_mean_300",
    "cur_asym_mean_300",
    "slip_res_mean_60",
    "slip_res_mean_300",
    "lidar_mean_60",
    "lidar_mean_300",
    "motor_temp_mean_300",
    "motor_batt_dt_mean_300",
    "sag_mean_300",
    "r_excess_300",
    "drain_ratio_900",
]
ANOMALY_COLUMNS = [F.FEATURE_INDEX[n] for n in ANOMALY_FEATURES]

# Datasheet-style limits, used by the rule baseline until thresholds are fitted and by
# the monitor when no model files exist. (healthy typical value, alarm limit)
DEFAULT_RULES = {
    "vibration": (0.07, 0.24),
    "motor_current": (None, None),  # depends on the robot kind, only fitted
    "motor_temp": (32.0, 62.0),
    "slip_ratio": (0.015, 0.07),
    "lidar_invalid_ratio": (0.05, 0.25),
    "battery_temp": (27.0, 45.0),
    "voltage_pu": (1.02, 0.90),
}


def default_rules() -> dict[str, list[float]]:
    """`(typical, limit)` per signal in `features.RULE_SIGNALS` order."""
    return {
        "typical": [DEFAULT_RULES[n][0] or 0.0 for n, _ in F.RULE_SIGNALS],
        "limit": [DEFAULT_RULES[n][1] or 1e9 for n, _ in F.RULE_SIGNALS],
    }


def rule_scores(signals: np.ndarray, rules: dict) -> np.ndarray:
    """Per-signal exceedance, `(n, 7)`: 0 = typical, 1 = at the alarm limit."""
    typical = np.asarray(rules["typical"])
    return (signals - typical) / (np.asarray(rules["limit"]) - typical)


RULE_COMPONENT = ("drive_motor", "drive_motor", "drive_motor", "wheel", "lidar", "battery", "battery")


def fit_rules(signals: np.ndarray, healthy: np.ndarray, percentile: float = 99.5) -> dict:
    ref = signals[healthy]
    limit = [
        float(np.percentile(ref[:, j], percentile if sign > 0 else 100.0 - percentile))
        for j, (_, sign) in enumerate(F.RULE_SIGNALS)
    ]
    return {"typical": np.median(ref, axis=0).astype(float).tolist(), "limit": limit}


def fit_anomaly(X: np.ndarray, healthy: np.ndarray) -> dict:
    """Robust per-feature location/scale on healthy data, plus the healthy 99th percentile score."""
    ref = X[healthy][:, ANOMALY_COLUMNS]
    median = np.nanmedian(ref, axis=0)
    scale = 1.4826 * np.nanmedian(np.abs(ref - median), axis=0)
    scale = np.maximum(scale, 1e-4)
    stats = {"median": median.tolist(), "scale": scale.tolist(), "s99": 1.0}
    stats["s99"] = float(np.percentile(raw_anomaly(ref, stats), 99.0))
    return stats


def raw_anomaly(values: np.ndarray, stats: dict) -> np.ndarray:
    """Mean of the three largest robust |z| among `ANOMALY_FEATURES` columns."""
    z = np.abs((values - np.asarray(stats["median"])) / np.asarray(stats["scale"]))
    z = np.minimum(np.nan_to_num(z, nan=0.0), 50.0)
    return np.sort(z, axis=1)[:, -3:].mean(axis=1)


def anomaly_score(X: np.ndarray, stats: dict) -> np.ndarray:
    """0..1; 0.5 sits at the healthy 99th percentile."""
    s = raw_anomaly(X[:, ANOMALY_COLUMNS], stats) / stats["s99"]
    return 1.0 - np.power(0.5, np.minimum(s, 10.0) ** 4)


def calibrate(p, negative_fraction: float):
    """Undo the effect of training on a subsample of the negative rows."""
    return negative_fraction * p / (negative_fraction * p + 1.0 - p)


@dataclass
class ModelBundle:
    """Everything loaded from `models/predict/` (any part may be missing)."""

    meta: dict = field(default_factory=dict)
    failure: object | None = None
    component: object | None = None
    battery: object | None = None

    def failure_probability(self, X: np.ndarray, cart: bool | None = None) -> np.ndarray:
        """P(a component fails within the horizon)."""
        p = self.failure.predict(X, num_threads=self.meta.get("predict_threads", 1))
        return calibrate(p, self.meta["failure"]["negative_fraction"])

    def component_probability(self, X: np.ndarray) -> np.ndarray:
        return self.component.predict(X, num_threads=self.meta.get("predict_threads", 1))

    def drain_per_minute(self, X: np.ndarray) -> np.ndarray:
        """Predicted mean SOC consumed per minute of operation until empty."""
        log_rate = self.battery.predict(
            X[:, BATTERY_COLUMNS], num_threads=self.meta.get("predict_threads", 1)
        )
        return np.exp(log_rate)

    def minutes_to_empty(self, X: np.ndarray) -> np.ndarray:
        soc = X[:, F.FEATURE_INDEX["soc"]]
        return np.clip(soc / self.drain_per_minute(X), 0.0, MAX_MINUTES)


def _load(model_dir: Path) -> ModelBundle:
    bundle = ModelBundle()
    meta_path = model_dir / "meta.json"
    try:
        bundle.meta = json.loads(meta_path.read_text())
        if bundle.meta.get("feature_names") != F.FEATURE_NAMES:
            return ModelBundle()  # trained against different features: unusable
    except (OSError, ValueError):
        return ModelBundle()
    try:
        import lightgbm as lgb
    except (ImportError, OSError):  # missing package or native library
        return bundle
    for name in ("failure", "component", "battery"):
        path = model_dir / f"{name}.txt"
        if path.is_file():
            with contextlib.suppress(lgb.basic.LightGBMError):  # unreadable file: skip it
                setattr(bundle, name, lgb.Booster(model_file=str(path)))
    return bundle


@lru_cache(maxsize=4)
def load_bundle(model_dir: str | Path = DEFAULT_MODEL_DIR) -> ModelBundle:
    """Load once per directory; the result is shared by every monitor."""
    return _load(Path(model_dir))


# ---------------------------------------------------------------------- battery


def state_of_health(cycles: float) -> float:
    """Typical capacity fraction left after `cycles` equivalent full cycles."""
    return max(1.0 - AGE_FADE_PER_CYCLE * cycles, 0.5)


def naive_minutes_to_empty(soc, current_a, capacity_ah: float):
    """Coulomb counting with nominal capacity and linear extrapolation of recent current."""
    current = np.maximum(np.asarray(current_a, dtype=float), 0.05)
    return np.clip(np.asarray(soc, dtype=float) * capacity_ah / current * 60.0, 0.0, MAX_MINUTES)


def physics_mission_energy(distance_m: float, loaded: bool, kind: str) -> float:
    """Nominal-datasheet estimate: drive at 80 % of top speed plus a short docking."""
    spec = SPECS[kind]
    speed = 0.8 * (spec.max_speed_loaded if loaded else spec.max_speed)
    payload = 0.5 * spec.max_payload if loaded else 0.0
    power = spec.idle_power + spec.drive_power_coef * speed * (spec.mass + payload) / spec.mass
    return (power * distance_m / speed + spec.idle_power * 15.0) / 3600.0


def fit_mission_energy(legs: np.ndarray) -> dict:
    """Linear `Wh = a * metres + b` per (kind, loaded) from `dataset.mission_legs` rows."""
    out: dict = {}
    for cart, kind in enumerate(("pallet", "cart")):
        out[kind] = {}
        for loaded, key in enumerate(("unloaded", "loaded")):
            m = (legs[:, 0] == cart) & (legs[:, 1] == loaded)
            A = np.stack([legs[m, 2], np.ones(m.sum())], axis=1)
            a, b = np.linalg.lstsq(A, legs[m, 3], rcond=None)[0]
            out[kind][key] = [float(a), float(b)]
    return out


def energy_for_mission(
    distance_m: float, loaded: bool, kind: str, model_dir: str | Path = DEFAULT_MODEL_DIR
) -> float:
    """Expected energy (Wh) for one transport leg (driving plus docking) of `distance_m`."""
    coefs = load_bundle(model_dir).meta.get("mission_energy")
    if not coefs:
        return physics_mission_energy(distance_m, loaded, kind)
    a, b = coefs[kind]["loaded" if loaded else "unloaded"]
    return max(a * distance_m + b, 0.0)


def charge_recommended(
    soc: float,
    kind: str,
    distance_m: float = DEFAULT_MISSION_M,
    loaded: bool = True,
    reserve_soc: float = DEFAULT_RESERVE_SOC,
    soh: float = 1.0,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> bool:
    """True if the next mission plus a reserve needs more energy than the pack holds.

    The mission is an empty approach of half `distance_m` followed by the transport.
    """
    usable_wh = SPECS[kind].battery_wh * soh
    mission = energy_for_mission(distance_m, loaded, kind, model_dir)
    approach = energy_for_mission(0.5 * distance_m, False, kind, model_dir)
    return bool(mission + approach + reserve_soc * usable_wh > soc * usable_wh)


def component_name(index: int) -> str | None:
    return COMPONENTS[index] if 0 <= index < len(COMPONENTS) else None


def remap_risk(p: float, threshold: float) -> float:
    """Monotonic rescaling of a probability so that the alarm threshold reads 0.5."""
    if p < threshold:
        return 0.5 * p / threshold
    return 0.5 + 0.5 * (p - threshold) / max(1.0 - threshold, 1e-9)


def is_finite(x: float) -> bool:
    return x is not None and math.isfinite(x)
