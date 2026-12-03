"""Records the fleet manager keeps: transport orders, robot jobs and per-robot state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PRIORITY = {"normal": 1, "high": 2, "urgent": 3}
OPEN = ("pending", "assigned", "active")


@dataclass
class TransportOrder:
    id: str
    source: str
    destination: str
    kind: str
    priority: str = "normal"
    status: str = "pending"  # pending | assigned | active | done | failed | cancelled
    robot: str | None = None
    created_at: float = 0.0
    assigned_at: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    origin: str = "api"
    vda_order_id: str | None = None
    load_id: str | None = None
    attempts: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "destination": self.destination,
            "kind": self.kind,
            "priority": self.priority,
            "status": self.status,
            "robot": self.robot,
            "createdAt": round(self.created_at, 1),
            "assignedAt": self.assigned_at,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "origin": self.origin,
            "vdaOrderId": self.vda_order_id,
            "loadId": self.load_id,
            "note": self.note,
        }


@dataclass
class Job:
    kind: str  # task | charge | park | goto
    order_id: str  # VDA order id
    route: list[str]
    actions: dict[int, list[dict]]
    task_id: str | None = None
    station: str | None = None
    update_id: int = 0
    sent_released: int = -1
    started: float = 0.0
    last_sent: float = 0.0  # when the last order / order update went out
    resends: int = 0


@dataclass
class RobotRecord:
    serial: str
    kind: str = "pallet"
    connection: str = "ONLINE"
    state: dict = field(default_factory=dict)
    factsheet: dict = field(default_factory=dict)
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: tuple[float, float] = (0.0, 0.0)
    mode: str = "IDLE"
    soc: float = 1.0
    charging: bool = False
    last_node: str | None = None
    job: Job | None = None
    telemetry: dict = field(default_factory=dict)
    perception: dict = field(default_factory=dict)
    camera: bytes | None = None
    health: Any = None
    health_snapshot: dict = field(default_factory=dict)
    maintenance: str | None = None  # None | "pending" | "in_service"
    maintenance_since: float = 0.0
    idle_since: float = 0.0
    dist_loaded: float = 0.0
    dist_empty: float = 0.0
    dist_task: float = 0.0
    busy_time: float = 0.0
    last_xy: tuple[float, float] | None = None
    last_update: float = 0.0
    failed: bool = False

    @property
    def loaded(self) -> bool:
        return bool(self.state.get("loads"))
