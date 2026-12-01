"""Dispatcher contract shared by the fleet manager and the offline dispatch simulator.

A dispatcher is called every time the fleet situation changes (a robot becomes
idle, a task is created, a charge finishes...). It receives an immutable snapshot
and returns decisions for *idle* robots only. The same dispatcher object runs in:

  * `openfleet.dispatch.fastsim` — event-driven abstract simulator used for RL
    training and large statistical benchmarks (thousands of tasks per second);
  * `openfleet.fleet.manager` — the real fleet manager driving the full simulation
    over VDA 5050.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

LoadKind = Literal["pallet", "cart"]


@dataclass(frozen=True, slots=True)
class RobotInfo:
    id: str
    kind: LoadKind  # which load type this robot can carry
    node: str  # current route-graph node (or the node it will be at when it frees up)
    idle: bool  # True if the robot can receive a decision now
    soc: float  # state of charge 0..1
    charging: bool = False
    failure_risk: float = 0.0  # predicted probability of failure within the horizon (0..1)
    available: bool = True  # False when paused / in maintenance / error


@dataclass(frozen=True, slots=True)
class TaskInfo:
    id: str
    source: str  # station id (e.g. "DOCK_2")
    destination: str  # station id (e.g. "LINE_3")
    kind: LoadKind
    created_at: float  # seconds (simulation clock)
    priority: int = 1  # 1 normal, 2 high, 3 urgent
    due_at: float | None = None


@dataclass(frozen=True)
class DispatchState:
    time: float
    robots: tuple[RobotInfo, ...]
    tasks: tuple[TaskInfo, ...]  # pending (unassigned) tasks
    # station/node id -> station/node id -> metres along the route graph
    distance: Callable[[str, str], float]
    station_node: Callable[[str], str]  # station id -> its route-graph node
    chargers: tuple[str, ...] = ()  # charger station ids currently free
    speed: float = 1.0  # nominal cruise speed m/s used for ETA estimates
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Decision:
    robot_id: str
    action: Literal["task", "charge", "park", "wait"]
    task_id: str | None = None
    station: str | None = None  # charger or parking station for charge/park


class Dispatcher(Protocol):
    name: str

    def decide(self, state: DispatchState) -> list[Decision]: ...
