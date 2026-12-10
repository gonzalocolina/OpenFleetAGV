"""Fast event-driven abstract simulator of the warehouse, for dispatcher training and benchmarks.

It keeps what matters for *who does what, when* and drops everything else:

* travel time = shortest path on the route graph, driven at the loaded/unloaded speed of
  the robot type (capped by speed-limit zones), plus a turn/acceleration overhead per
  heading change and a congestion delay for lanes shared with other moving robots;
* stochastic pick, drop and travel durations;
* battery: drive energy per metre (loaded/unloaded) plus idle power, 3 chargers with a
  constant-power phase and a taper above 80 %; a robot that reaches 0 % is stranded;
* time-varying Poisson transport demand with priorities and optional due times.

`fidelity="floor"` (see `dispatch/fidelity.py`) adds junction waits, a queue behind a
long stall, a replan delay and docking retries on top of the same plant. The schedule
is drawn from the seed before any decision, so paired comparisons still hold.
`fidelity="abstract"` is the plant the checked-in policy was trained on.

All randomness (demand, handling-time noise, initial robot state) is drawn up front from
the seed, so two dispatchers run on the same (scenario, seed) see exactly the same
workload (common random numbers → paired comparisons).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from openfleet.common.specs import DROP_TIME, PICK_TIME, SPECS
from openfleet.dispatch.fidelity import Fidelity, FloorModel
from openfleet.dispatch.interface import Decision, Dispatcher, DispatchState, RobotInfo, TaskInfo
from openfleet.world.layout import Layout, default_layout, hall_operations

SHIFT_SECONDS = 8 * 3600.0
TICK_SECONDS = 20.0  # periodic decision epoch (the fleet manager also re-evaluates on its own)

# Battery / charging model
LOAD_MASS = {"pallet": 500.0, "cart": 150.0}  # typical carried mass, kg
LOAD_ENERGY_SHARE = 0.6  # fraction of the drive losses that scales with mass
CHARGE_TAPER_SOC = 0.8
CHARGE_TAPER_FACTOR = 0.5
CHARGE_TARGET_SOC = 0.95
CHARGE_INTERRUPT_SOC = 0.4  # a charging robot can be pulled off the charger above this
CHARGER_DOCK_TIME = 15.0

# Traffic model
CONGESTION_DELAY = 4.0  # s per other moving robot sharing at least one lane
CRUISE_OVERHEAD = 1.08  # straight-line time factor (reservations, localisation, zone ramps)


# Demand model, shared with the layout file. Kept here as the fallback for a layout
# that carries no `operations.demand`, and as the default hourly profile of a Scenario.
def _demand_from_code() -> tuple[tuple[tuple[str, str, float], ...], tuple[float, ...]]:
    demand = hall_operations()["demand"]
    flows = tuple((f["source"], f["destination"], float(f["perHour"])) for f in demand["flows"])
    return flows, tuple(float(x) for x in demand["hourlyProfile"])


FLOWS, HOURLY_PROFILE = _demand_from_code()

# Shift cost, one term of the evolution strategy's fitness (scripts/train_dispatch.py)
PRIORITY_WEIGHT = {1: 1.0, 2: 1.5, 3: 2.5}
COST_TIME_UNIT = 100.0  # s of one open normal-priority task = 1 cost unit
COST_SLA_MISS = 2.0
COST_STRANDED = 200.0
COST_EMPTY_SECOND = 0.002


def drive_energy_per_metre(kind: str, loaded: bool) -> float:
    """Drive energy in Wh per metre. `drive_power_coef` W/(m/s) is J/m."""
    spec = SPECS[kind]
    factor = 1.0 + (LOAD_ENERGY_SHARE * LOAD_MASS[kind] / spec.mass if loaded else 0.0)
    return spec.drive_power_coef * factor / 3600.0


@dataclass(frozen=True)
class Scenario:
    name: str = "normal"
    n_pallet: int = 4
    n_cart: int = 2
    pallet_demand: float = 1.0  # multiplier on pallet flows
    cart_demand: float = 1.0  # multiplier on cart flows
    duration: float = SHIFT_SECONDS
    n_chargers: int = 3
    soc_range: tuple[float, float] = (0.35, 0.95)
    profile: tuple[float, ...] = HOURLY_PROFILE
    profile_jitter: float = 0.15
    start_time: float = 0.0  # offset into the demand profile (training episodes)

    def scaled(self, **kw) -> Scenario:
        return replace(self, **kw)


def standard_scenarios() -> dict[str, Scenario]:
    """Benchmark scenarios. Demand 1.0 loads the default 4+2 fleet to roughly 60-70 %."""
    return {
        "light_4+2": Scenario("light_4+2", pallet_demand=0.7, cart_demand=0.7),
        "normal_4+2": Scenario("normal_4+2"),
        "peak_4+2": Scenario("peak_4+2", pallet_demand=1.4, cart_demand=1.4),
        "overload_4+2": Scenario("overload_4+2", pallet_demand=1.8, cart_demand=1.8),
        "normal_3+1": Scenario("normal_3+1", n_pallet=3, n_cart=1, pallet_demand=0.7, cart_demand=0.6),
        "normal_6+2": Scenario("normal_6+2", n_pallet=6, pallet_demand=1.55),
        "peak_8+3": Scenario("peak_8+3", n_pallet=8, n_cart=3, pallet_demand=2.4, cart_demand=1.9),
        "lowbatt_4+2": Scenario("lowbatt_4+2", soc_range=(0.2, 0.5), pallet_demand=1.2, cart_demand=1.2),
    }


class Plant:
    """Pre-computed distances and travel times of a layout."""

    def __init__(self, layout: Layout | None = None):
        self.layout = layout or default_layout()
        graph = self.layout.graph
        names = list(graph.nodes)
        matrix = graph.distance_matrix(names).tolist()
        self._dist = {a: dict(zip(names, matrix[i], strict=True)) for i, a in enumerate(names)}
        self._station_node = {sid: st.node for sid, st in self.layout.stations.items()}
        for sid, node in self._station_node.items():
            if sid != node:  # allow station ids as distance() arguments
                self._dist[sid] = self._dist[node]
                for row in self._dist.values():
                    row[sid] = row[node]
        self.stations_by_kind: dict[str, list[str]] = {}
        for sid, st in self.layout.stations.items():
            self.stations_by_kind.setdefault(st.kind, []).append(sid)
        self.chargers = tuple(self.stations_by_kind["charger"])
        self._speed_zones = [z for z in self.layout.zones if z.max_speed is not None]
        demand = self.layout.operations.get("demand")
        if demand:
            self.flows = tuple((f["source"], f["destination"], float(f["perHour"])) for f in demand["flows"])
            self.hourly_profile = tuple(float(x) for x in demand["hourlyProfile"])
        else:
            self.flows = FLOWS
            self.hourly_profile = HOURLY_PROFILE
        self._legs: dict[tuple[str, str, str, bool], tuple[float, float, frozenset, tuple]] = {}

    def distance(self, a: str, b: str) -> float:
        return self._dist[a][b]

    def station_node(self, sid: str) -> str:
        return self._station_node[sid]

    def _zone_limit(self, x: float, y: float) -> float:
        limit = math.inf
        for z in self._speed_zones:
            xs = [p[0] for p in z.polygon]
            ys = [p[1] for p in z.polygon]
            if min(xs) <= x <= max(xs) and min(ys) <= y <= max(ys):  # zones are rectangles
                limit = min(limit, z.max_speed)
        return limit

    def leg(self, a: str, b: str, kind: str, loaded: bool) -> tuple[float, float, frozenset, tuple]:
        """(nominal seconds, metres, lanes used, node path) to drive from node a to node b."""
        key = (a, b, kind, loaded)
        cached = self._legs.get(key)
        if cached is not None:
            return cached
        if a == b:
            result = (0.0, 0.0, frozenset(), ())
        else:
            spec = SPECS[kind]
            graph = self.layout.graph
            path = graph.shortest_path(a, b)
            v_max = spec.max_speed_loaded if loaded else spec.max_speed
            seconds, metres = v_max / spec.max_accel, 0.0
            heading = None
            lanes = set()
            for u, v in zip(path, path[1:], strict=False):
                (x0, y0), (x1, y1) = graph.nodes[u], graph.nodes[v]
                length = math.hypot(x1 - x0, y1 - y0)
                speed = min(v_max, self._zone_limit((x0 + x1) / 2, (y0 + y1) / 2))
                seconds += CRUISE_OVERHEAD * length / speed
                metres += length
                new_heading = math.atan2(y1 - y0, x1 - x0)
                if heading is not None:
                    turn = abs((new_heading - heading + math.pi) % (2 * math.pi) - math.pi)
                    if turn > 0.1:
                        seconds += turn / spec.max_yaw_rate + speed / spec.max_accel
                heading = new_heading
                lanes.add((u, v) if u < v else (v, u))
            result = (seconds, metres, frozenset(lanes), tuple(path))
        self._legs[key] = result
        return result


@lru_cache(maxsize=1)
def default_plant() -> Plant:
    return Plant()


@dataclass(slots=True)
class Task:
    id: str
    source: str
    destination: str
    kind: str
    created_at: float
    priority: int
    due_at: float | None
    pick_time: float
    drop_time: float
    travel_noise: float
    assigned_at: float | None = None
    delivered_at: float | None = None
    robot_id: str | None = None
    info: TaskInfo | None = None


@dataclass(slots=True)
class Robot:
    id: str
    kind: str
    node: str
    energy: float  # Wh
    capacity: float  # Wh
    mode: str = "idle"  # idle | task | to_charger | charging | to_park | stranded
    updated_at: float = 0.0
    version: int = 0
    charger: str | None = None
    task: Task | None = None
    lanes: frozenset = field(default_factory=frozenset)
    hold_until: float = 0.0  # while > now, this robot is stuck and blocks `lanes` (floor fidelity)
    busy_time: float = 0.0
    charge_sessions: int = 0

    @property
    def soc(self) -> float:
        return max(0.0, min(1.0, self.energy / self.capacity))


class InvalidDecision(ValueError):
    """A dispatcher returned a decision that the plant cannot execute."""


def generate_tasks(scenario: Scenario, rng: np.random.Generator, plant: Plant) -> list[Task]:
    """Draw the whole shift of transport orders (independent of any dispatcher)."""
    profile_values = plant.hourly_profile if scenario.profile == HOURLY_PROFILE else scenario.profile
    hours = len(profile_values)
    jitter = rng.uniform(1 - scenario.profile_jitter, 1 + scenario.profile_jitter, size=hours)
    profile = np.asarray(profile_values) * jitter
    peak = float(profile.max())
    horizon = scenario.duration
    raw: list[tuple[float, str, str]] = []
    for src_kind, dst_kind, rate in plant.flows:
        kind = "cart" if "kit" in (src_kind, dst_kind) else "pallet"
        scale = scenario.cart_demand if kind == "cart" else scenario.pallet_demand
        lam = rate * scale * peak / 3600.0
        if lam <= 0:
            continue
        t = 0.0
        while True:  # thinning of a homogeneous Poisson process
            t += rng.exponential(1.0 / lam)
            if t >= horizon:
                break
            hour = int((t + scenario.start_time) // 3600) % hours
            if rng.random() * peak <= profile[hour]:
                raw.append((t, src_kind, dst_kind))
    raw.sort()

    tasks: list[Task] = []
    for i, (t, src_kind, dst_kind) in enumerate(raw):
        sources = plant.stations_by_kind[src_kind]
        destinations = plant.stations_by_kind[dst_kind]
        kind = "cart" if "kit" in (src_kind, dst_kind) else "pallet"
        u = rng.random()
        to_line = dst_kind in ("line", "lineside")
        urgent_p, high_p = (0.10, 0.20) if to_line else (0.02, 0.10)
        priority = 3 if u < urgent_p else (2 if u < urgent_p + high_p else 1)
        if priority == 3:
            due = t + 360.0
        elif priority == 2:
            due = t + 600.0
        elif to_line and rng.random() < 0.5:
            due = t + 900.0
        else:
            due = None
        tasks.append(
            Task(
                id=f"T{i:05d}",
                source=sources[rng.integers(len(sources))],
                destination=destinations[rng.integers(len(destinations))],
                kind=kind,
                created_at=float(t),
                priority=priority,
                due_at=due,
                pick_time=PICK_TIME * float(rng.uniform(0.8, 1.3)),
                drop_time=DROP_TIME * float(rng.uniform(0.8, 1.3)),
                travel_noise=float(rng.uniform(0.95, 1.2)),
            )
        )
    return tasks


class FastSim:
    """Event-driven plant. Drive it with `next_epoch()` / `state()` / `apply()` or `run()`."""

    def __init__(
        self,
        scenario: Scenario,
        seed: int,
        plant: Plant | None = None,
        fidelity: Fidelity | str = "abstract",
    ):
        self.scenario = scenario
        self.seed = seed
        self.plant = plant or default_plant()
        self.fidelity = Fidelity.resolve(fidelity)
        rng = np.random.default_rng(seed)
        self.all_tasks = generate_tasks(scenario, rng, self.plant)
        self.time = 0.0
        self.done = False
        self.pending: dict[str, Task] = {}
        self.chargers = self.plant.chargers[: scenario.n_chargers]
        self.charger_owner: dict[str, str] = {}
        self.parking = tuple(self.plant.stations_by_kind.get("park", ()))
        self._rest_nodes = {self.plant.station_node(s) for s in (*self.plant.chargers, *self.parking)}
        self.cost = 0.0
        self._open_weight = 0.0
        self._cost_time = 0.0
        self.empty_distance = 0.0
        self.loaded_distance = 0.0
        self.stranded = 0
        self.stall_seconds = 0.0
        self.dock_retries = 0

        start_nodes = [
            s
            for kind in ("dock", "store", "line", "kit", "lineside")
            for s in self.plant.stations_by_kind[kind]
        ]
        self.robots: dict[str, Robot] = {}
        for kind, count, prefix in (("pallet", scenario.n_pallet, "AMR"), ("cart", scenario.n_cart, "CRT")):
            capacity = SPECS[kind].battery_wh
            for i in range(count):
                rid = f"{prefix}-{i + 1:02d}"
                node = self.plant.station_node(start_nodes[rng.integers(len(start_nodes))])
                soc = float(rng.uniform(*scenario.soc_range))
                self.robots[rid] = Robot(rid, kind, node, soc * capacity, capacity)

        self.floor = FloorModel(
            self.fidelity, self.plant.layout.graph, scenario.duration, seed, len(self.all_tasks)
        )
        self._events: list[tuple[float, int, str, object, int]] = []
        self._seq = 0
        self._next_task = 0
        if self.all_tasks:
            self._push(self.all_tasks[0].created_at, "arrival", None)
        self._push(0.0, "tick", None)

    # ------------------------------------------------------------------ events
    def _push(self, t: float, etype: str, obj: object, version: int = 0) -> None:
        self._seq += 1
        heapq.heappush(self._events, (t, self._seq, etype, obj, version))

    def _accrue_cost(self, t: float) -> None:
        self.cost += self._open_weight * (t - self._cost_time) / COST_TIME_UNIT
        self._cost_time = t

    def _sync_battery(self, robot: Robot) -> None:
        """Integrate idle consumption / charging since the last update."""
        dt = self.time - robot.updated_at
        robot.updated_at = self.time
        if dt <= 0 or robot.mode == "stranded":
            return
        spec = SPECS[robot.kind]
        if robot.mode == "charging":
            robot.energy = _charge(robot.energy, robot.capacity, spec.charger_power, dt)
        elif robot.mode == "idle":
            robot.energy -= spec.idle_power * dt / 3600.0
            self._check_stranded(robot)

    def _check_stranded(self, robot: Robot) -> None:
        if robot.energy <= 0 and robot.mode != "stranded":
            robot.energy = 0.0
            robot.mode = "stranded"
            robot.version += 1
            self.stranded += 1
            self.cost += COST_STRANDED

    def _handle(self, etype: str, obj: object, version: int) -> None:
        if etype == "arrival":
            task = self.all_tasks[self._next_task]
            task.info = TaskInfo(
                task.id, task.source, task.destination, task.kind, task.created_at, task.priority, task.due_at
            )
            self.pending[task.id] = task
            self._open_weight += PRIORITY_WEIGHT[task.priority]
            self._next_task += 1
            if self._next_task < len(self.all_tasks):
                self._push(self.all_tasks[self._next_task].created_at, "arrival", None)
        elif etype == "tick":
            for robot in self.robots.values():
                if robot.mode == "idle":
                    self._sync_battery(robot)
            self._push(self.time + TICK_SECONDS, "tick", None)
        else:
            robot = self.robots[obj]
            if robot.version != version:
                return
            if etype == "task_done":
                self._finish_task(robot)
            elif etype == "at_charger":
                self._start_charging(robot)
            elif etype == "charge_done":
                self._sync_battery(robot)
                self._release_charger(robot)
                robot.mode = "idle"
                spots = self.free_parking()
                if spots:  # clear the charger for the next robot
                    self._drive_to_park(robot, spots[0])
            elif etype == "parked":
                robot.lanes = frozenset()
                self._clear_hold(robot)
                robot.mode = "idle"
            # "charge_ready" needs no action: it only creates a decision epoch

    def next_epoch(self) -> bool:
        """Advance to the next instant at which at least one robot can receive a decision."""
        events = self._events
        while events:
            t = events[0][0]
            if t >= self.scenario.duration:
                break
            self._accrue_cost(t)
            self.time = t
            while events and events[0][0] <= t:
                _, _, etype, obj, version = heapq.heappop(events)
                self._handle(etype, obj, version)
            if any(self.is_idle(r) for r in self.robots.values()):
                return True
        if not self.done:
            self._finalise()
        return False

    # ------------------------------------------------------------------ state
    def is_idle(self, robot: Robot) -> bool:
        if robot.mode == "idle":
            return True
        if robot.mode == "charging":
            self._sync_battery(robot)
            return robot.soc >= CHARGE_INTERRUPT_SOC - 1e-9
        return False

    def free_chargers(self) -> tuple[str, ...]:
        return tuple(c for c in self.chargers if c not in self.charger_owner)

    def free_parking(self) -> tuple[str, ...]:
        """Parking spots that no robot occupies or is driving to."""
        used = {r.node for r in self.robots.values()}
        return tuple(p for p in self.parking if self.plant.station_node(p) not in used)

    def state(self) -> DispatchState:
        robots = []
        for r in self.robots.values():
            if r.mode in ("idle", "charging"):
                self._sync_battery(r)
            robots.append(
                RobotInfo(
                    r.id,
                    r.kind,
                    r.node,
                    self.is_idle(r),
                    r.soc,
                    charging=r.mode in ("charging", "to_charger"),
                    available=r.mode != "stranded",
                )
            )
        return DispatchState(
            time=self.time,
            robots=tuple(robots),
            tasks=tuple(t.info for t in self.pending.values()),
            distance=self.plant.distance,
            station_node=self.plant.station_node,
            chargers=self.free_chargers(),
            extra={"parking": self.free_parking()},
        )

    # ---------------------------------------------------------------- actions
    def apply(self, decision: Decision) -> None:
        robot = self.robots.get(decision.robot_id)
        if robot is None:
            raise InvalidDecision(f"unknown robot {decision.robot_id}")
        if decision.action == "wait":
            return
        if not self.is_idle(robot):
            raise InvalidDecision(f"{robot.id} is not idle ({robot.mode})")
        self._sync_battery(robot)
        if robot.mode == "stranded":
            return
        if decision.action == "task":
            self._start_task(robot, decision.task_id)
        elif decision.action == "charge":
            self._go_charge(robot, decision.station)
        elif decision.action == "park":
            if decision.station is not None:
                self._park(robot, decision.station)
        else:
            raise InvalidDecision(f"unknown action {decision.action}")

    def _release_charger(self, robot: Robot) -> None:
        if robot.charger is not None:
            self.charger_owner.pop(robot.charger, None)
            robot.charger = None

    def _travel_time(
        self, robot: Robot, a: str, b: str, loaded: bool, noise: float, depart: float | None = None
    ) -> tuple:
        seconds, metres, lanes, path = self.plant.leg(a, b, robot.kind, loaded)
        shared = sum(
            1 for r in self.robots.values() if r is not robot and r.lanes and not lanes.isdisjoint(r.lanes)
        )
        base = seconds * noise + CONGESTION_DELAY * min(shared, 4)
        depart = self.time if depart is None else depart
        extra, hold = self.floor.travel_extra(
            path, depart, base, self.plant.layout.graph, lanes, self.robots, robot.id
        )
        if hold > depart:
            robot.hold_until = max(robot.hold_until, hold)
        self.stall_seconds += extra
        return base + extra, metres, lanes

    def _clear_hold(self, robot: Robot) -> None:
        robot.hold_until = 0.0

    def _consume(self, robot: Robot, wh: float) -> None:
        robot.energy -= wh
        self._check_stranded(robot)

    def _start_task(self, robot: Robot, task_id: str | None) -> None:
        task = self.pending.get(task_id)
        if task is None:
            raise InvalidDecision(f"task {task_id} is not pending")
        if task.kind != robot.kind:
            raise InvalidDecision(f"{robot.id} ({robot.kind}) cannot carry a {task.kind}")
        del self.pending[task_id]
        self._release_charger(robot)
        robot.version += 1
        self._clear_hold(robot)
        task.assigned_at = self.time
        task.robot_id = robot.id
        source = self.plant.station_node(task.source)
        destination = self.plant.station_node(task.destination)
        t_empty, d_empty, lanes_empty = self._travel_time(
            robot, robot.node, source, False, task.travel_noise, self.time
        )
        pick_retries, drop_retries = self.floor.retries[int(task.id[1:])]
        self.dock_retries += pick_retries + drop_retries
        pick = task.pick_time + pick_retries * self.fidelity.dock_retry_s
        drop = task.drop_time + drop_retries * self.fidelity.dock_retry_s
        t_loaded, d_loaded, lanes_loaded = self._travel_time(
            robot, source, destination, True, task.travel_noise, self.time + t_empty + pick
        )
        duration = t_empty + pick + t_loaded + drop
        robot.mode = "task"
        robot.task = task
        robot.node = destination
        robot.lanes = lanes_empty | lanes_loaded
        self.empty_distance += d_empty
        self.loaded_distance += d_loaded
        self.cost += COST_EMPTY_SECOND * t_empty
        robot.busy_time += min(duration, self.scenario.duration - self.time)
        self._push(self.time + duration, "task_done", robot.id, robot.version)
        wh = (
            d_empty * drive_energy_per_metre(robot.kind, False)
            + d_loaded * drive_energy_per_metre(robot.kind, True)
            + SPECS[robot.kind].idle_power * duration / 3600.0
        )
        robot.updated_at = self.time + duration
        self._consume(robot, wh)

    def _finish_task(self, robot: Robot) -> None:
        task = robot.task
        task.delivered_at = self.time
        self._open_weight -= PRIORITY_WEIGHT[task.priority]
        if task.due_at is not None and self.time > task.due_at:
            self.cost += COST_SLA_MISS * PRIORITY_WEIGHT[task.priority]
        robot.task = None
        robot.lanes = frozenset()
        self._clear_hold(robot)
        robot.mode = "idle"
        robot.updated_at = self.time

    def _drive_empty(self, robot: Robot, destination: str) -> float:
        self._clear_hold(robot)
        seconds, metres, lanes = self._travel_time(robot, robot.node, destination, False, 1.05, self.time)
        self.empty_distance += metres
        self.cost += COST_EMPTY_SECOND * seconds
        robot.node = destination
        robot.lanes = lanes
        robot.version += 1
        wh = metres * drive_energy_per_metre(robot.kind, False)
        self._consume(robot, wh + SPECS[robot.kind].idle_power * seconds / 3600.0)
        return seconds

    def _go_charge(self, robot: Robot, charger: str | None) -> None:
        if charger not in self.chargers:
            raise InvalidDecision(f"{charger} is not a charger")
        if self.charger_owner.get(charger, robot.id) != robot.id:
            raise InvalidDecision(f"{charger} is occupied")
        if robot.mode == "charging":
            return
        self.charger_owner[charger] = robot.id
        robot.charger = charger
        seconds = self._drive_empty(robot, self.plant.station_node(charger)) + CHARGER_DOCK_TIME
        if robot.mode == "stranded":
            return
        robot.mode = "to_charger"
        robot.charge_sessions += 1
        robot.updated_at = self.time + seconds
        self._push(self.time + seconds, "at_charger", robot.id, robot.version)

    def _start_charging(self, robot: Robot) -> None:
        robot.mode = "charging"
        robot.lanes = frozenset()
        self._clear_hold(robot)
        robot.updated_at = self.time
        power = SPECS[robot.kind].charger_power
        done = _time_to_charge(robot.energy, robot.capacity, power, CHARGE_TARGET_SOC)
        self._push(self.time + done, "charge_done", robot.id, robot.version)
        if robot.soc < CHARGE_INTERRUPT_SOC:
            ready = _time_to_charge(robot.energy, robot.capacity, power, CHARGE_INTERRUPT_SOC)
            self._push(self.time + ready + 1e-3, "charge_ready", robot.id, robot.version)

    def _park(self, robot: Robot, station: str) -> None:
        """Reposition an idle robot (it is unavailable while driving there)."""
        if robot.mode != "idle" or robot.node in self._rest_nodes:
            return  # already out of the way (the fleet manager ignores these too)
        self._drive_to_park(robot, station)

    def _drive_to_park(self, robot: Robot, station: str) -> None:
        seconds = self._drive_empty(robot, self.plant.station_node(station))
        if robot.mode == "stranded":
            return
        robot.mode = "to_park"
        robot.updated_at = self.time + seconds
        self._push(self.time + seconds, "parked", robot.id, robot.version)

    # ---------------------------------------------------------------- results
    def _finalise(self) -> None:
        self._accrue_cost(self.scenario.duration)
        self.time = self.scenario.duration
        for robot in self.robots.values():
            if robot.mode in ("idle", "charging"):
                self._sync_battery(robot)
        self.done = True

    def metrics(self) -> dict[str, float]:
        """KPIs of the shift. Unfinished orders count with their age at the end (censored)."""
        end = self.scenario.duration
        tasks = [t for t in self.all_tasks if t.created_at < end]
        delivered = [t for t in tasks if t.delivered_at is not None and t.delivered_at <= end]
        lead = np.array(
            [
                (t.delivered_at if t.delivered_at is not None and t.delivered_at <= end else end)
                - t.created_at
                for t in tasks
            ]
        )
        wait = np.array([(t.assigned_at if t.assigned_at is not None else end) - t.created_at for t in tasks])
        urgent = np.array([v for v, t in zip(lead, tasks, strict=True) if t.priority == 3])
        misses = 0
        with_due = 0
        for t in tasks:
            if t.due_at is None:
                continue
            finished = t.delivered_at if t.delivered_at is not None and t.delivered_at <= end else None
            if finished is None and t.due_at >= end:
                continue  # still within its deadline when the shift ends
            with_due += 1
            if finished is None or finished > t.due_at:
                misses += 1
        travelled = self.empty_distance + self.loaded_distance
        return {
            "created": float(len(tasks)),
            "delivered": float(len(delivered)),
            "throughput_per_h": len(delivered) / (end / 3600.0),
            "mean_lead_s": float(lead.mean()) if len(lead) else 0.0,
            "p95_lead_s": float(np.percentile(lead, 95)) if len(lead) else 0.0,
            "urgent_mean_lead_s": float(urgent.mean()) if len(urgent) else 0.0,
            "mean_wait_s": float(wait.mean()) if len(wait) else 0.0,
            "empty_travel_ratio": self.empty_distance / travelled if travelled else 0.0,
            "utilisation": sum(r.busy_time for r in self.robots.values()) / (len(self.robots) * end),
            "stranded": float(self.stranded),
            "sla_misses": float(misses),
            "sla_miss_rate": misses / with_due if with_due else 0.0,
            "charge_sessions": float(sum(r.charge_sessions for r in self.robots.values())),
            "min_final_soc": min(r.soc for r in self.robots.values()),
            "mean_final_soc": float(np.mean([r.soc for r in self.robots.values()])),
            "cost": self.cost,
            "stall_s": self.stall_seconds,
            "dock_retries": float(self.dock_retries),
        }

    def run(self, dispatcher: Dispatcher) -> dict[str, float]:
        reset = getattr(dispatcher, "reset", None)
        if reset is not None:
            reset()
        while self.next_epoch():
            for decision in dispatcher.decide(self.state()):
                self.apply(decision)
        return self.metrics()


def _charge(energy: float, capacity: float, power: float, dt: float) -> float:
    """Energy after charging for dt seconds (constant power, then tapered above 80 %)."""
    knee = CHARGE_TAPER_SOC * capacity
    if energy < knee:
        t_knee = (knee - energy) / power * 3600.0
        if dt <= t_knee:
            return energy + power * dt / 3600.0
        energy, dt = knee, dt - t_knee
    return min(capacity, energy + CHARGE_TAPER_FACTOR * power * dt / 3600.0)


def _time_to_charge(energy: float, capacity: float, power: float, target_soc: float) -> float:
    """Seconds needed to charge from `energy` to `target_soc`."""
    target = target_soc * capacity
    knee = CHARGE_TAPER_SOC * capacity
    seconds = max(0.0, min(target, knee) - energy) / power * 3600.0
    if target > knee:
        seconds += max(0.0, target - max(energy, knee)) / (CHARGE_TAPER_FACTOR * power) * 3600.0
    return seconds


def run_shift(
    dispatcher: Dispatcher, scenario: Scenario, seed: int, fidelity: Fidelity | str = "abstract"
) -> dict[str, float]:
    return FastSim(scenario, seed, fidelity=fidelity).run(dispatcher)
