"""Robot-shift generation and conversion of traces into training/evaluation tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openfleet.common.specs import SPECS, RobotSpec
from openfleet.predict import features as F
from openfleet.predict.duty import DutyCycle
from openfleet.predict.health_sim import COMPONENTS, TELEMETRY_CHANNELS, RobotHealthModel

HORIZON_S = 30 * 60  # failure-prediction horizon
DECISION_EVERY_S = 5  # cadence of risk predictions, both offline and at runtime
MIN_HISTORY_S = 30  # no alarms before this much history
SMOOTH_ALPHA = 0.4  # causal EMA over successive risk predictions

# Accelerated-life settings: far more failures per hour than any real fleet.
GEN_MEAN_ONSET_S = 20 * 3600.0
GEN_TTF_RANGE_S = (180.0, 4 * 3600.0)


def simulate_robot(kind: str, seed: int, hours: float) -> dict[str, np.ndarray]:
    """Run one robot for `hours` of operation at 1 Hz.

    A failed component is repaired immediately and a new segment starts (maintenance
    downtime is not recorded). Rows carry ground truth for labelling.
    """
    spec = SPECS[kind]
    n = int(hours * 3600)
    model = RobotHealthModel(
        spec,
        seed=seed,
        initial_soc=0.4 + 0.6 * ((seed * 0.6180339887) % 1.0),
        faults="random",
        mean_onset_s=GEN_MEAN_ONSET_S,
        ttf_range_s=GEN_TTF_RANGE_S,
    )
    duty = DutyCycle(spec, seed=seed)
    raw = np.empty((n, len(TELEMETRY_CHANNELS)), dtype=np.float32)
    ttf = np.empty(n, dtype=np.float32)
    comp = np.full(n, -1, dtype=np.int8)
    degrading = np.zeros(n, dtype=bool)
    segment = np.empty(n, dtype=np.int16)
    leg = np.empty(n, dtype=np.int32)
    leg_loaded = np.zeros(n, dtype=bool)
    seg = 0
    i = 0
    while i < n:
        v, w, accel, payload, charging = duty.step(1.0, model.soc)
        if model.soc <= 0.01 and not charging:
            v = w = accel = 0.0  # a flat robot does not move; it gets towed to a charger
            model.soc = 0.05
        raw[i] = model.advance(1.0, v, w, accel, payload, charging)
        nf = model.next_failure
        ttf[i] = np.inf if nf is None else nf[0]
        comp[i] = -1 if nf is None else COMPONENTS.index(nf[1])
        degrading[i] = any(f.onset_s < model.t for f in model.faults.values())
        segment[i] = seg
        leg[i] = duty.leg_id
        leg_loaded[i] = duty.leg_loaded
        i += 1
        if model.failed:
            model.repair(model.failed_component)
            seg += 1
    return {
        "raw": raw,
        "ttf": ttf,
        "component": comp,
        "degrading": degrading,
        "segment": segment,
        "leg": leg,
        "leg_loaded": leg_loaded,
    }


@dataclass
class Table:
    """Decision-time rows (every `DECISION_EVERY_S`) of one or more robots."""

    X: np.ndarray  # features
    ttf: np.ndarray  # s to next failure (ground truth)
    component: np.ndarray  # index of the next failing component, -1 if none
    degrading: np.ndarray  # a degradation process is active
    history: np.ndarray  # s since segment start
    t: np.ndarray  # s since the start of the robot trace
    robot: np.ndarray
    segment: np.ndarray  # unique across robots
    drain_target: np.ndarray  # future mean SOC/min until empty (NaN if unknown)
    minutes_to_empty: np.ndarray  # NaN if the trace ends first
    current_5min: np.ndarray  # mean discharge current of the last 5 min of use, A
    cart: np.ndarray
    rules: np.ndarray  # raw-signal statistics for the threshold baseline

    @property
    def label(self) -> np.ndarray:
        """1 if a component fails within the horizon."""
        return (self.ttf <= HORIZON_S).astype(np.int8)

    def select(self, mask: np.ndarray) -> Table:
        return Table(**{k: v[mask] for k, v in self.__dict__.items()})

    @staticmethod
    def concat(tables: list[Table]) -> Table:
        return Table(**{k: np.concatenate([t.__dict__[k] for t in tables]) for k in tables[0].__dict__})


def future_minutes_to_empty(raw: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Minutes of *non-charging* operation until the charge held at `idx` would be used up.

    Follows the duty the robot actually performed afterwards, skipping charging
    periods (and carrying on past repairs: the robot and its workload are the same).
    NaN when the trace ends before that much charge was drawn.
    """
    soc = raw[:, F.CH["soc"]].astype(float)
    dis = raw[:, F.CH["charging"]] <= 0.5
    drop = np.zeros(len(soc))
    drop[1:] = soc[:-1] - soc[1:]
    drop = np.where(dis, np.maximum(drop, 0.0), 0.0)
    used = np.cumsum(drop)
    on_time = np.cumsum(dis)
    j = np.searchsorted(used, used[idx] + soc[idx])
    out = np.full(len(idx), np.nan)
    ok = j < len(soc)
    out[ok] = (on_time[j[ok]] - on_time[idx[ok]]) / 60.0
    return out


def build_table(trace: dict[str, np.ndarray], spec: RobotSpec, robot_id: int) -> Table:
    parts = []
    segment = trace["segment"]
    mte_all_idx, rows, seg_start = [], [], {}
    for seg in np.unique(segment):
        where = np.flatnonzero(segment == seg)
        first, last = where[0], where[-1] + 1
        raw = trace["raw"][first:last].astype(float)
        ends = np.arange(DECISION_EVERY_S - 1, len(raw), DECISION_EVERY_S)
        if not len(ends):
            continue
        usage = F.usage_series(raw, spec)
        X = F.compute_features(raw, spec, usage, ends)
        dis = raw[:, F.CH["charging"]] <= 0.5
        cur = np.concatenate([[0.0], np.cumsum(raw[:, F.CH["current"]] * dis)])
        cnt = np.concatenate([[0.0], np.cumsum(dis)])
        start = np.maximum(ends + 1 - 300, 0)
        n_dis = cnt[ends + 1] - cnt[start]
        current_5min = np.where(n_dis > 0, (cur[ends + 1] - cur[start]) / np.maximum(n_dis, 1), np.nan)
        seg_start[seg] = first
        mte_all_idx.append(first + ends)
        rows.append((seg, ends, X, first + ends, current_5min))
    mte = future_minutes_to_empty(trace["raw"], np.concatenate(mte_all_idx))
    soc = trace["raw"][:, F.CH["soc"]]
    offset = 0
    for seg, ends, X, idx, current_5min in rows:
        n = len(ends)
        m = mte[offset : offset + n]
        offset += n
        drain = np.full(n, np.nan)
        ok = np.isfinite(m) & (m > 1.0) & (soc[idx] > 0.05)
        drain[ok] = soc[idx][ok] / m[ok]
        parts.append(
            Table(
                X=X,
                ttf=trace["ttf"][idx],
                component=trace["component"][idx],
                degrading=trace["degrading"][idx],
                history=(ends + 1).astype(np.int32),
                t=idx.astype(np.int32),
                robot=np.full(n, robot_id, dtype=np.int32),
                segment=np.full(n, robot_id * 1000 + int(seg), dtype=np.int64),
                drain_target=drain.astype(np.float32),
                minutes_to_empty=m.astype(np.float32),
                current_5min=current_5min.astype(np.float32),
                cart=np.full(n, spec.kind == "cart"),
                rules=F.rule_signals(
                    trace["raw"][seg_start[seg] : seg_start[seg] + ends[-1] + 1], spec, ends
                ),
            )
        )
    return Table.concat(parts)


def mission_legs(trace: dict[str, np.ndarray], spec: RobotSpec) -> np.ndarray:
    """One row per complete transport leg: (is_cart, loaded, distance_m, energy_wh)."""
    leg = trace["leg"]
    raw = trace["raw"].astype(float)
    idx = np.flatnonzero((leg >= 0) & (trace["degrading"] == 0))
    if not len(idx):
        return np.empty((0, 4))
    ids, first, inverse = np.unique(leg[idx], return_index=True, return_inverse=True)
    distance = np.bincount(inverse, weights=np.abs(raw[idx, F.CH["v"]]))
    energy = np.bincount(inverse, weights=raw[idx, F.CH["voltage"]] * raw[idx, F.CH["current"]] / 3600.0)
    loaded = trace["leg_loaded"][idx][first]
    out = np.stack([np.full(len(ids), spec.kind == "cart"), loaded, distance, energy], axis=1)
    return out[distance > 5.0]


def robot_files(data_dir: Path) -> list[Path]:
    files = sorted(Path(data_dir).glob("robot_*.npz"))
    if not files:
        raise FileNotFoundError(f"no robot_*.npz in {data_dir}; run scripts/gen_telemetry.py first")
    return files


def load_robot(path: Path) -> tuple[dict[str, np.ndarray], str, int]:
    with np.load(path) as z:
        trace = {k: z[k] for k in z.files if k not in ("kind", "robot_id")}
        return trace, str(z["kind"]), int(z["robot_id"])


def split_of(robot_id: int) -> str:
    """Split by robot. Ids alternate pallet/cart, so work on pairs to keep both kinds in each."""
    bucket = (robot_id // 2) % 20
    if bucket < 12:
        return "train"
    return "val" if bucket < 15 else "test"
