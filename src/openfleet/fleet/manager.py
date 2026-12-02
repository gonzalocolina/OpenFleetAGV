"""Fleet manager ("master control"): transport orders, dispatching, traffic control,
charging/parking, predictive maintenance and KPIs. Talks to robots exclusively
through VDA 5050 v3 over the bus.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openfleet.dispatch.interface import Decision, DispatchState, RobotInfo, TaskInfo
from openfleet.fleet.traffic import TrafficManager
from openfleet.vda5050 import messages as vda
from openfleet.world.layout import Layout

log = logging.getLogger(__name__)

PRIORITY = {"normal": 1, "high": 2, "urgent": 3}
EXT = "openfleet/v1"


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


class FleetManager:
    MAINTENANCE_RISK = 0.6
    REPAIR_TIME = 45.0
    CRITICAL_RISK = 0.85

    def __init__(self, bus, layout: Layout, dispatcher: str = "ai", maintenance: bool = True) -> None:
        self.bus, self.layout = bus, layout
        self.graph = layout.graph
        self.traffic = TrafficManager(
            layout.graph, conflict_radius=float(layout.operations.get("conflictRadius", 2.6))
        )
        self.robots: dict[str, RobotRecord] = {}
        self.orders: dict[str, TransportOrder] = {}
        self._order_seq = itertools.count(1)
        self._vda_seq = itertools.count(1)
        self._action_seq = itertools.count(1)
        self.headers: dict[str, vda.HeaderFactory] = {}
        self.t = 0.0
        self.events: deque[dict] = deque(maxlen=200)
        self.vda_log: deque[dict] = deque(maxlen=200)
        self._vis_counter = 0
        self.stations_state: dict[str, str | None] = {}
        self.twin: dict = {}
        self.maintenance_enabled = maintenance
        self._t_dispatch = -1e9
        self._last_tick = None
        self.loc_errors: deque[float] = deque(maxlen=2000)
        self.failures = 0
        self.prevented = 0
        self._dist = self._all_pairs()
        self.dispatcher_mode = dispatcher
        self.dispatcher = self._make_dispatcher(dispatcher)
        self.sim_speed = 1.0
        bus.subscribe(f"{vda.INTERFACE}/{vda.MAJOR}/+/+/state", self._on_state)
        bus.subscribe(f"{vda.INTERFACE}/{vda.MAJOR}/+/+/connection", self._on_connection)
        bus.subscribe(f"{vda.INTERFACE}/{vda.MAJOR}/+/+/factsheet", self._on_factsheet)
        bus.subscribe(f"{vda.INTERFACE}/{vda.MAJOR}/+/+/visualization", self._on_visualization)
        bus.subscribe(f"{EXT}/+/telemetry", self._on_telemetry)
        bus.subscribe(f"{EXT}/+/perception", self._on_perception)
        bus.subscribe(f"{EXT}/+/camera", self._on_camera)
        bus.subscribe("openfleet/wms/requests", self._on_wms_request)
        bus.subscribe("openfleet/wms/stations", self._on_stations)
        bus.subscribe("openfleet/twin/snapshot", self._on_twin)

    # ================================================================ setup
    def _make_dispatcher(self, mode: str):
        try:
            from openfleet.dispatch import make_dispatcher

            return make_dispatcher(mode)
        except Exception as exc:
            log.warning("dispatcher %s unavailable (%s); using built-in FIFO", mode, exc)
            return _FallbackFifo()

    def set_dispatcher(self, mode: str) -> None:
        self.dispatcher = self._make_dispatcher(mode)
        self.dispatcher_mode = mode
        self._event("info", None, f"Dispatcher switched to {mode}")

    def _all_pairs(self) -> dict[str, dict[str, float]]:
        names = list(self.graph.nodes)
        mat = self.graph.distance_matrix(names)
        return {a: {b: float(mat[i, j]) for j, b in enumerate(names)} for i, a in enumerate(names)}

    def dist(self, a: str, b: str) -> float:
        a = self.layout.stations[a].node if a in self.layout.stations else a
        b = self.layout.stations[b].node if b in self.layout.stations else b
        return self._dist[a][b]

    def _event(self, level: str, robot: str | None, msg: str) -> None:
        self.events.append({"t": round(self.t, 1), "level": level, "robot": robot, "msg": msg})
        log.info("[%s] %s %s", level, robot or "-", msg)

    def _log_vda(self, topic: str, direction: str, payload: dict) -> None:
        self.vda_log.append(
            {"t": round(self.t, 2), "topic": topic, "direction": direction, "payload": payload}
        )

    # ================================================================ inbound
    def _robot(self, serial: str) -> RobotRecord:
        if serial not in self.robots:
            kind = "cart" if serial.startswith("CRT") else "pallet"
            rec = RobotRecord(serial, kind, idle_since=self.t)
            try:
                from openfleet.predict.monitor import HealthMonitor

                rec.health = HealthMonitor(kind)
            except Exception:
                rec.health = None
            self.robots[serial] = rec
            self.headers[serial] = vda.HeaderFactory(serial)
            self._event("info", serial, "robot registered")
        return self.robots[serial]

    def _on_connection(self, topic: str, msg: dict) -> None:
        _, serial, _ = vda.parse_topic(topic)
        r = self._robot(serial)
        r.connection = msg.get("connectionState", "ONLINE")
        self._log_vda(topic, "robot->fleet", msg)

    def _on_factsheet(self, topic: str, msg: dict) -> None:
        _, serial, _ = vda.parse_topic(topic)
        r = self._robot(serial)
        r.factsheet = msg
        cls = msg.get("typeSpecification", {}).get("mobileRobotClass")
        r.kind = "pallet" if cls == "FORKLIFT" else "cart"
        self._log_vda(topic, "robot->fleet", msg)

    def _on_visualization(self, topic: str, msg: dict) -> None:
        _, serial, _ = vda.parse_topic(topic)
        r = self._robot(serial)
        p = msg.get("mobileRobotPosition")
        if p:
            self._update_pose(r, p)
        vel = msg.get("velocity") or {}
        r.velocity = (vel.get("vx", 0.0), vel.get("omega", 0.0))
        self._vis_counter += 1
        if self._vis_counter % 25 == 0:
            self._log_vda(topic, "robot->fleet", msg)

    def _update_pose(self, r: RobotRecord, p: dict) -> None:
        x, y = p["x"], p["y"]
        if r.last_xy is not None:
            d = math.hypot(x - r.last_xy[0], y - r.last_xy[1])
            if d < 2.0 and r.job is not None and r.job.kind == "task":
                r.dist_task += d
                if r.loaded:
                    r.dist_loaded += d
                else:
                    r.dist_empty += d
        r.last_xy = (x, y)
        r.pose = (x, y, p.get("theta", 0.0))

    def _on_state(self, topic: str, msg: dict) -> None:
        _, serial, _ = vda.parse_topic(topic)
        r = self._robot(serial)
        r.state = msg
        r.last_update = self.t
        if msg.get("mobileRobotPosition"):
            self._update_pose(r, msg["mobileRobotPosition"])
        ps = msg.get("powerSupply", {})
        r.soc = ps.get("stateOfCharge", 100.0) / 100.0
        r.charging = bool(ps.get("charging"))
        info = {i.get("infoType"): i.get("infoDescriptor") for i in msg.get("information", [])}
        r.mode = info.get("mode", r.mode)
        r.last_node = msg.get("lastNodeId") or r.last_node
        if any(e["errorLevel"] == "FATAL" for e in msg.get("errors", [])) and not r.failed:
            r.failed = True
            self.failures += 1
            self._event("error", serial, f"robot failure: {msg['errors'][-1].get('errorDescription')}")
            self._abort_job(r, "robot failure")
        self._log_vda(topic, "robot->fleet", msg)
        self._progress_job(r, msg)
        blocked = [e for e in msg.get("errors", []) if e.get("errorType") == "pathBlocked"]
        if blocked and r.job is not None and self.t - r.job.started > 5.0:
            refs = {x["referenceKey"]: x["referenceValue"] for x in blocked[0].get("errorReferences", [])}
            self._replan_around(r, refs.get("nodeId"), msg)

    def _on_telemetry(self, topic: str, msg: dict) -> None:
        serial = topic.split("/")[2]
        r = self._robot(serial)
        r.telemetry = msg
        if r.health is not None:
            try:
                r.health.update(msg["t"], msg.get("telemetry", {}))
                r.health_snapshot = r.health.snapshot()
            except Exception as exc:  # predictive layer must never break dispatching
                log.debug("health monitor error %s", exc)

    def _on_perception(self, topic: str, msg: dict) -> None:
        self._robot(topic.split("/")[2]).perception = msg

    def _on_camera(self, topic: str, payload: Any) -> None:
        if isinstance(payload, bytes | bytearray):
            self._robot(topic.split("/")[2]).camera = bytes(payload)

    def _on_twin(self, topic: str, msg: dict) -> None:
        # surface physical contacts reported by the simulator (ground truth) in the event log
        seen = getattr(self, "_seen_world_events", set())
        for ev in msg.get("worldEvents", []):
            if ev["kind"] in ("collision", "human_contact", "fork_impact"):
                key = (ev["t"], ev["robot"], ev["detail"])
                if key not in seen:
                    seen.add(key)
                    level = "warn" if ev["kind"] == "fork_impact" else "error"
                    self._event(
                        level,
                        ev["robot"],
                        f"{ev['kind'].replace('_', ' ')}: {ev['detail']} (sim t={ev['t']})",
                    )
        self._seen_world_events = seen
        self.twin = msg
        self.sim_speed = msg.get("simSpeed", self.sim_speed)
        for rid, tp in msg.get("truePoses", {}).items():
            r = self.robots.get(rid)
            if r is not None:
                self.loc_errors.append(math.hypot(tp[0] - r.pose[0], tp[1] - r.pose[1]))

    def _on_stations(self, topic: str, msg: dict) -> None:
        self.stations_state = msg.get("stations", {})

    def _on_wms_request(self, topic: str, msg: dict) -> None:
        self.create_order(
            msg["source"],
            msg["destination"],
            msg.get("priority", "normal"),
            origin="wms",
            load_id=msg.get("loadId"),
            validate_occupancy=False,
        )

    # ================================================================ orders API
    def create_order(
        self,
        source: str,
        destination: str,
        priority: str = "normal",
        origin: str = "api",
        robot: str | None = None,
        load_id: str | None = None,
        validate_occupancy: bool = True,
    ) -> tuple[TransportOrder | None, str]:
        st = self.layout.stations
        if source not in st or destination not in st:
            return None, "unknown station"
        if source == destination:
            return None, "source and destination are the same"
        ks, kd = st[source].load_kind, st[destination].load_kind
        if ks not in ("pallet", "cart") or ks != kd:
            return None, f"incompatible stations ({st[source].kind} → {st[destination].kind})"
        if priority not in PRIORITY:
            priority = "normal"
        if validate_occupancy and self.stations_state:
            if not self.stations_state.get(source):
                return None, f"no {ks} at {source}"
            if self.stations_state.get(destination):
                return None, f"{destination} is occupied"
            for o in self.orders.values():
                if o.status in ("pending", "assigned", "active") and (
                    o.source == source or o.destination == destination
                ):
                    return None, f"station already used by {o.id}"
        oid = f"ORD-{next(self._order_seq):04d}"
        o = TransportOrder(
            oid, source, destination, ks, priority, created_at=self.t, origin=origin, load_id=load_id
        )
        self.orders[oid] = o
        self._event("info", None, f"{oid} created ({origin}): {source} → {destination}")
        if robot:
            r = self.robots.get(robot)
            if r is None or not self._is_idle(r) or r.kind != ks:
                o.note = f"requested robot {robot} not available; dispatcher will choose"
            else:
                self._assign_task(r, o)
        self._publish_wms_orders()
        return o, "ok"

    def cancel_order(self, oid: str) -> tuple[bool, str]:
        o = self.orders.get(oid)
        if o is None:
            return False, "unknown order"
        if o.status in ("done", "failed", "cancelled"):
            return False, f"order already {o.status}"
        if o.status == "active":
            return False, "load already picked up; cannot cancel safely"
        if o.robot:
            r = self.robots[o.robot]
            self._send_instant(r, "cancelOrder")
            self._finish_job(r)
        o.status = "cancelled"
        o.finished_at = self.t
        self._event("info", None, f"{oid} cancelled")
        self._publish_wms_orders()
        return True, "ok"

    def _publish_wms_orders(self) -> None:
        active = [o.to_dict() for o in self.orders.values() if o.status in ("pending", "assigned", "active")]
        self.bus.publish("openfleet/wms/orders", {"orders": active}, retain=True)

    # ================================================================ robot commands
    def _send_instant(self, r: RobotRecord, action_type: str, params: dict | None = None) -> None:
        a = vda.action(action_type, f"ia-{next(self._action_seq)}", "NONE", params)
        msg = vda.instant_actions(self.headers[r.serial]("instantActions", self.t), [a])
        t = vda.topic(r.serial, "instantActions")
        self.bus.publish(t, msg)
        self._log_vda(t, "fleet->robot", msg)

    def pause(self, serial: str) -> None:
        self._send_instant(self.robots[serial], "startPause")

    def resume(self, serial: str) -> None:
        self._send_instant(self.robots[serial], "stopPause")

    def send_to(self, serial: str, station: str) -> tuple[bool, str]:
        r = self.robots.get(serial)
        if r is None or station not in self.layout.stations:
            return False, "unknown robot or station"
        if not self._is_idle(r, allow_charging=True):
            return False, f"{serial} is busy ({r.job.kind if r.job else r.mode})"
        st = self.layout.stations[station]
        if st.kind == "charger":
            return self._start_charge(r, station)
        return self._start_job(r, "goto", st.node, {}, station=station)

    def send_to_charge(self, serial: str) -> tuple[bool, str]:
        r = self.robots.get(serial)
        if r is None:
            return False, "unknown robot"
        if r.charging:
            return True, "already charging"
        if not self._is_idle(r, allow_charging=True):
            return False, f"{serial} is busy"
        free = self._free_stations("charger")
        if not free:
            return False, "no free charger"
        ch = min(free, key=lambda s: self.dist(self._robot_node(r), s))
        return self._start_charge(r, ch)

    # ================================================================ jobs
    def _robot_node(self, r: RobotRecord) -> str:
        if r.last_node and r.last_node in self.graph.nodes:
            return r.last_node
        return self.graph.nearest_node(r.pose[0], r.pose[1])

    def _is_idle(self, r: RobotRecord, allow_charging: bool = True) -> bool:
        return (
            r.job is None
            and r.connection == "ONLINE"
            and not r.failed
            and r.mode not in ("ERROR", "PAUSED")
            and r.maintenance is None
            and (allow_charging or not r.charging)
            and bool(r.state)
            and not r.loaded  # a robot still holding a load first puts it down (see _rescue_loaded)
        )

    def _rescue_loaded(self, t: float) -> None:
        """A robot left with a load (e.g. after a failed drop) puts it down at the nearest free station."""
        for r in self.robots.values():
            if (
                r.job is not None
                or not r.loaded
                or r.failed
                or r.connection != "ONLINE"
                or r.mode in ("PAUSED", "ERROR")
            ):
                continue
            booked = {
                o.destination for o in self.orders.values() if o.status in ("pending", "assigned", "active")
            }
            booked |= {
                o.source for o in self.orders.values() if o.status in ("pending", "assigned", "active")
            }
            kinds = ("store", "dock") if r.kind == "pallet" else ("kit", "lineside")
            free = [
                sid
                for sid, st in self.layout.stations.items()
                if st.kind in kinds and not self.stations_state.get(sid) and sid not in booked
            ]
            if not free:
                continue
            sid = min(free, key=lambda x: self.dist(self._robot_node(r), x))
            st = self.layout.stations[sid]
            x, y, th = st.load_pose
            drop = vda.action(
                "drop",
                f"a-{next(self._action_seq)}",
                "HARD",
                {
                    "loadType": r.kind,
                    "stationId": sid,
                    "loadPose": {"x": x, "y": y, "theta": th},
                },
            )
            ok, _ = self._start_job(r, "putdown", st.node, {"__end__": [drop]}, station=sid)
            if ok:
                self._event("warn", r.serial, f"still holding a load: putting it down at {sid}")

    def _free_stations(self, kind: str) -> list[str]:
        used = {r.job.station for r in self.robots.values() if r.job and r.job.station}
        stand = {self._station_of_node(r.last_node) for r in self.robots.values() if r.job is None}
        return [
            s
            for s, st in self.layout.stations.items()
            if st.kind == kind and s not in used and s not in stand
        ]

    def _station_of_node(self, node: str | None) -> str | None:
        for sid, st in self.layout.stations.items():
            if st.node == node and st.kind in ("charger", "park"):
                return sid
        return None

    def _start_charge(self, r: RobotRecord, charger: str) -> tuple[bool, str]:
        st = self.layout.stations[charger]
        x, y, th = st.load_pose
        act = vda.action(
            "startCharging",
            f"a-{next(self._action_seq)}",
            "HARD",
            {"contactPose": {"x": x, "y": y, "theta": th}},
        )
        return self._start_job(r, "charge", st.node, {"__end__": [act]}, station=charger)

    def _assign_task(self, r: RobotRecord, o: TransportOrder) -> bool:
        src, dst = self.layout.stations[o.source], self.layout.stations[o.destination]
        start = self._robot_node(r)
        p1 = self.graph.shortest_path(start, src.node)
        p2 = self.graph.shortest_path(src.node, dst.node)
        if p1 is None or p2 is None:
            return False
        route = p1 + p2[1:]
        sx, sy, sth = src.load_pose
        dx, dy, dth = dst.load_pose
        pick = vda.action(
            "pick",
            f"a-{next(self._action_seq)}",
            "HARD",
            {
                "loadType": o.kind,
                "stationId": o.source,
                "loadPose": {"x": sx, "y": sy, "theta": sth},
                **({"loadId": o.load_id} if o.load_id else {}),
            },
        )
        drop = vda.action(
            "drop",
            f"a-{next(self._action_seq)}",
            "HARD",
            {
                "loadType": o.kind,
                "stationId": o.destination,
                "loadPose": {"x": dx, "y": dy, "theta": dth},
            },
        )
        actions = {len(p1) - 1: [pick], len(route) - 1: [drop]}
        ok, _ = self._start_job(r, "task", None, actions, route=route, task_id=o.id)
        if ok:
            o.status, o.robot, o.assigned_at = "assigned", r.serial, self.t
            o.attempts += 1
            o.vda_order_id = r.job.order_id
            self._event("info", r.serial, f"assigned {o.id} ({o.source} → {o.destination})")
        return ok

    def _start_job(
        self,
        r: RobotRecord,
        kind: str,
        goal_node: str | None,
        actions: dict,
        station: str | None = None,
        route: list[str] | None = None,
        task_id: str | None = None,
    ) -> tuple[bool, str]:
        start = self._robot_node(r)
        if route is None:
            route = self.graph.shortest_path(start, goal_node) if goal_node else None
            if route is None:
                return False, "no route"
        if "__end__" in actions:
            actions = {len(route) - 1: actions.pop("__end__")}
        oid = f"{r.serial}-{next(self._vda_seq):05d}"
        r.job = Job(kind, oid, route, actions, task_id=task_id, station=station, started=self.t)
        tr = self.traffic.set_route(r.serial, route)
        tr.station_nodes = {i for i in actions}
        self.traffic.recompute(self._radii())
        self._send_order(r)
        return True, oid

    def _radii(self) -> dict[str, float]:
        return {s: (1.0 if r.kind == "pallet" else 0.6) for s, r in self.robots.items()}

    def _node_msg(self, r: RobotRecord, i: int, released: bool) -> dict:
        job = r.job
        nid = job.route[i]
        x, y = self.graph.nodes[nid]
        theta = None
        for sid, st in self.layout.stations.items():
            if st.node == nid and st.load_pose and i in job.actions:
                theta = self.layout.station_node_pose(sid).theta
        return vda.node(nid, 2 * i, released, x, y, self.layout.map_id, theta, job.actions.get(i, []))

    def _edge_speed(self, a: str, b: str) -> float | None:
        (xa, ya), (xb, yb) = self.graph.nodes[a], self.graph.nodes[b]
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        lim = None
        for z in self.layout.zones:
            if z.max_speed is not None and _in_poly(mx, my, z.polygon):
                lim = z.max_speed if lim is None else min(lim, z.max_speed)
        return lim

    def _send_order(self, r: RobotRecord) -> None:
        job = r.job
        tr = self.traffic.routes.get(r.serial)
        released = tr.released if tr else 0
        first = 0 if job.sent_released < 0 else job.sent_released
        nodes = [self._node_msg(r, i, i <= released) for i in range(first, len(job.route))]
        edges = []
        for i in range(first, len(job.route) - 1):
            a, b = job.route[i], job.route[i + 1]
            edges.append(
                vda.edge(
                    self.graph.edge_id(a, b),
                    2 * i + 1,
                    i + 1 <= released,
                    self._edge_speed(a, b),
                    0.5,
                    self.graph.dist(a, b),
                )
            )
        if job.sent_released >= 0:
            job.update_id += 1
        msg = vda.order(
            self.headers[r.serial]("order", self.t),
            job.order_id,
            job.update_id,
            nodes,
            edges,
            f"{job.kind} {job.task_id or job.station or ''}".strip(),
        )
        t = vda.topic(r.serial, "order")
        self.bus.publish(t, msg)
        self._log_vda(t, "fleet->robot", msg)
        job.sent_released = released

    def _progress_job(self, r: RobotRecord, st: dict) -> None:
        job = r.job
        if job is None or st.get("orderId") != job.order_id:
            return
        seq = st.get("lastNodeSequenceId", 0)
        idx = seq // 2
        self.traffic.update_position(r.serial, r.pose[0], r.pose[1], idx)
        actions = {a["actionId"]: a for a in st.get("actionStates", [])}
        o = self.orders.get(job.task_id) if job.task_id else None
        failed = [a for a in actions.values() if a["actionStatus"] == "FAILED"]
        if failed:
            msg = failed[0].get("actionResult", "action failed")
            self._event("warn", r.serial, f"{job.kind} failed: {msg}")
            if o is not None and o.status in ("assigned", "active"):
                if o.status == "assigned" and o.attempts < 2:
                    o.status, o.robot = "pending", None
                    o.note = f"retry after: {msg}"
                else:
                    o.status, o.finished_at, o.note = "failed", self.t, msg
            self._send_instant(r, "clearErrors")
            self._finish_job(r)
            self._publish_wms_orders()
            return
        if o is not None:
            pick_ids = [
                a["actionId"] for i, acts in job.actions.items() for a in acts if a["actionType"] == "pick"
            ]
            if o.status == "assigned" and any(
                actions.get(p, {}).get("actionStatus") == "FINISHED" for p in pick_ids
            ):
                o.status, o.started_at = "active", self.t
                loads = st.get("loads") or []
                o.load_id = loads[0].get("loadId") if loads else o.load_id
        done = (
            idx >= len(job.route) - 1
            and actions
            and all(a["actionStatus"] == "FINISHED" for a in actions.values())
        )
        done = done or (idx >= len(job.route) - 1 and not job.actions and not st.get("driving"))
        if done:
            if o is not None:
                o.status, o.finished_at = "done", self.t
                self._event(
                    "info", r.serial, f"{o.id} delivered to {o.destination} in {self.t - o.created_at:.0f} s"
                )
                self._publish_wms_orders()
            elif job.kind == "charge":
                self._event("info", r.serial, f"charging at {job.station}")
            self._finish_job(r)

    def _replan_around(self, r: RobotRecord, blocked_node: str | None, st: dict) -> None:
        """The robot reports a blocked path: cancel its order and send a new one around the obstacle."""
        job = r.job
        assert job is not None
        done = {
            a["actionId"] for a in st.get("actionStates", []) if a["actionStatus"] in ("FINISHED", "FAILED")
        }
        here = st.get("lastNodeSequenceId", 0) // 2
        remaining = [
            (job.route[i], acts)
            for i, acts in sorted(job.actions.items())
            if i > here or any(a["actionId"] not in done for a in acts)
        ]
        goals = [n for n, _ in remaining] or [job.route[-1]]
        start = self._robot_node(r)
        avoid = {blocked_node} if blocked_node and blocked_node not in goals else set()
        route, actions = [start], {}
        for node, acts in remaining or [(job.route[-1], [])]:
            seg = self.graph.shortest_path(route[-1], node, blocked=avoid)
            if seg is None:
                return  # no way around: keep waiting
            route += seg[1:]
            fresh = [a for a in acts if a["actionId"] not in done]
            if fresh:
                actions[len(route) - 1] = [{**a, "actionId": f"a-{next(self._action_seq)}"} for a in fresh]
        if route == job.route[here:]:
            return
        self._send_instant(r, "cancelOrder")
        kind, task_id, station = job.kind, job.task_id, job.station
        self.traffic.clear_route(r.serial, None)
        r.job = None
        self._start_job(r, kind, None, actions, station=station, route=route, task_id=task_id)
        if task_id and task_id in self.orders:
            self.orders[task_id].vda_order_id = r.job.order_id if r.job else None
        self._event("warn", r.serial, f"path blocked before {blocked_node}: re-planned around it")

    def _finish_job(self, r: RobotRecord) -> None:
        if r.job is not None:
            r.busy_time += self.t - r.job.started if r.job.kind == "task" else 0.0
        stand = r.job.route[-1] if r.job and r.last_node == r.job.route[-1] else r.last_node
        r.job = None
        r.idle_since = self.t
        self.traffic.clear_route(r.serial, stand)

    def _abort_job(self, r: RobotRecord, why: str) -> None:
        if r.job and r.job.task_id:
            o = self.orders[r.job.task_id]
            if o.status == "assigned":
                o.status, o.robot, o.note = "pending", None, f"re-queued: {why}"
            elif o.status == "active":
                o.status, o.finished_at, o.note = "failed", self.t, why
        self._finish_job(r)

    # ================================================================ main loop
    def tick(self, t: float) -> None:
        self.t = t
        self.bus.flush()
        # traffic releases
        for serial, r in self.robots.items():
            self.traffic.update_position(serial, r.pose[0], r.pose[1])
        grown = self.traffic.recompute(self._radii())
        for serial in grown:
            r = self.robots[serial]
            if r.job is not None:
                self._send_order(r)
        self.traffic.mark_waiting(t)
        self._resolve_deadlocks(t)
        self._maintenance(t)
        if t - self._t_dispatch >= 1.0:
            self._t_dispatch = t
            self._dispatch(t)
            self._rescue_loaded(t)

    def _resolve_deadlocks(self, t: float) -> None:
        cycle = self.traffic.find_deadlock()
        if not cycle:
            # also handle robots blocked for too long by a robot that is not moving
            for serial, tr in self.traffic.routes.items():
                if tr.waiting_since and t - tr.waiting_since > 20.0:
                    self._reroute(serial, t)
            return
        victim = min(cycle, key=lambda s: (self.traffic.routes[s].waiting_since or t, s))
        self._reroute(victim, t)

    def _reroute(self, serial: str, t: float) -> None:
        r = self.robots[serial]
        tr = self.traffic.routes.get(serial)
        if r.job is None or tr is None:
            return
        here = tr.released
        blocked = {n for n, h in self.traffic.holder.items() if h != serial}
        # keep remaining actions: find target indices
        remaining = tr.nodes[here:]
        targets = [i for i in sorted(r.job.actions) if i > here]
        waypoints = [tr.nodes[i] for i in targets] or [remaining[-1]]
        new = [tr.nodes[here]]
        for wp in waypoints:
            seg = self.graph.shortest_path(new[-1], wp, blocked=blocked)
            if seg is None:
                tr.waiting_since = t  # no way around yet: try again later
                return
            new += seg[1:]
        if new == remaining:
            tr.waiting_since = t
            return
        old_actions = {tr.nodes[i]: acts for i, acts in r.job.actions.items() if i > here}
        prefix = tr.nodes[:here]
        r.job.route = prefix + new
        acts = {i: a for i, a in r.job.actions.items() if i <= here}
        for j, n in enumerate(new[1:], start=here + 1):
            if n in old_actions and n in waypoints:
                acts[j] = old_actions.pop(n)
        r.job.actions = acts
        tr.nodes = r.job.route
        tr.station_nodes = set(acts)
        tr.waiting_since = None
        r.job.sent_released = here
        self._send_order(r)
        self._event("warn", serial, "re-routed to resolve a traffic conflict")

    def _maintenance(self, t: float) -> None:
        if not self.maintenance_enabled:
            return
        for r in self.robots.values():
            risk = float(r.health_snapshot.get("failureRisk", 0.0) or 0.0)
            if r.maintenance is None and not r.failed and risk >= self.MAINTENANCE_RISK:
                r.maintenance = "pending"
                r.maintenance_since = t
                comp = r.health_snapshot.get("component") or "unknown"
                self._event(
                    "warn", r.serial, f"predicted failure risk {risk:.0%} ({comp}): pulled from service"
                )
            if r.maintenance in ("pending", "in_service") and risk >= self.CRITICAL_RISK and not r.failed:
                # failure imminent and the robot is not at the workshop yet: controlled stop where it
                # is (a breakdown in the middle of an aisle or with a load is what we want to avoid)
                self._send_instant(r, "startPause")
                self.bus.publish("openfleet/sim/control", {"repair": r.serial})
                r.maintenance, r.maintenance_since = "on_site", t
                self.prevented += 1
                self._event(
                    "warn", r.serial, f"failure imminent ({risk:.0%}): controlled stop, technician on site"
                )
            if r.maintenance == "on_site" and t - r.maintenance_since > self.REPAIR_TIME:
                self._send_instant(r, "stopPause")
                r.maintenance = None
                if r.health is not None and hasattr(r.health, "reset"):
                    r.health.reset()
                r.health_snapshot = {}
                self._event("info", r.serial, "serviced on site, back in operation")
                continue
            if r.maintenance == "pending" and r.job is not None and not r.failed:
                self._interrupt_for_maintenance(r)
            if r.maintenance == "pending" and r.job is None and not r.failed:
                free = self._free_stations("park")
                if free:
                    st = min(free, key=lambda s: self.dist(self._robot_node(r), s))
                    ok, _ = self._start_job(r, "park", self.layout.stations[st].node, {}, station=st)
                    if ok:
                        r.maintenance = "in_service"
                        r.maintenance_since = t
            if r.maintenance == "in_service" and r.job is None:
                # robot powered down at the maintenance spot: the worn part is replaced
                r.maintenance, r.maintenance_since = "repairing", t
                self.bus.publish("openfleet/sim/control", {"repair": r.serial})
                if not r.failed:
                    self.prevented += 1
                self._event("info", r.serial, "at the maintenance spot: part replaced before it broke down")
            if r.maintenance == "repairing" and t - r.maintenance_since > self.REPAIR_TIME:
                r.maintenance = None
                r.failed = False
                if r.health is not None and hasattr(r.health, "reset"):
                    r.health.reset()
                r.health_snapshot = {}
                self._event("info", r.serial, "preventive maintenance done, back in service")

    def _interrupt_for_maintenance(self, r: RobotRecord) -> None:
        """Stop what the robot is doing unless it carries a load or is in the middle of a docking."""
        job = r.job
        if r.loaded or r.mode == "DOCKING":
            return  # deliver / finish the manoeuvre first
        o = self.orders.get(job.task_id) if job.task_id else None
        if o is not None and o.status != "assigned":
            return
        self._send_instant(r, "cancelOrder")
        if o is not None:
            o.status, o.robot, o.note = "pending", None, f"re-queued: {r.serial} pulled for maintenance"
            self._publish_wms_orders()
        self._finish_job(r)

    def _dispatch(self, t: float) -> None:
        idle = [r for r in self.robots.values() if self._is_idle(r)]
        if not idle:
            return
        pending = [o for o in self.orders.values() if o.status == "pending"]
        state = DispatchState(
            time=t,
            robots=tuple(
                RobotInfo(
                    r.serial,
                    r.kind,
                    self._robot_node(r),
                    self._is_idle(r),
                    r.soc,
                    r.charging,
                    float(r.health_snapshot.get("failureRisk", 0.0) or 0.0),
                    not r.failed and r.maintenance is None,
                )
                for r in self.robots.values()
            ),
            tasks=tuple(
                TaskInfo(o.id, o.source, o.destination, o.kind, o.created_at, PRIORITY[o.priority])
                for o in pending
            ),
            distance=self.dist,
            station_node=lambda s: self.layout.stations[s].node,
            chargers=tuple(self._free_stations("charger")),
            speed=1.0,
            extra={"parking": tuple(self._free_stations("park"))},
        )
        try:
            decisions = self.dispatcher.decide(state)
        except Exception as exc:
            log.exception("dispatcher failed: %s", exc)
            decisions = _FallbackFifo().decide(state)
        taken: set[str] = set()
        for d in decisions:
            r = self.robots.get(d.robot_id)
            if r is None or not self._is_idle(r) or d.robot_id in taken:
                continue
            if d.action == "task" and d.task_id in self.orders and self.orders[d.task_id].status == "pending":
                o = self.orders[d.task_id]
                if o.kind == r.kind and self._assign_task(r, o):
                    taken.add(d.robot_id)
            elif d.action == "charge" and not r.charging:
                free = self._free_stations("charger")
                ch = (
                    d.station
                    if d.station in free
                    else (min(free, key=lambda s: self.dist(self._robot_node(r), s)) if free else None)
                )
                if ch and self._start_charge(r, ch)[0]:
                    taken.add(d.robot_id)
                    self._event("info", r.serial, f"going to charge at {ch} (SOC {r.soc:.0%})")
            elif d.action == "park":
                if self._station_of_node(r.last_node) is not None:
                    continue
                free = self._free_stations("park") + self._free_stations("charger")
                st = (
                    d.station
                    if d.station in free
                    else (min(free, key=lambda s: self.dist(self._robot_node(r), s)) if free else None)
                )
                if st:
                    kind = "charge" if self.layout.stations[st].kind == "charger" else "park"
                    ok = (
                        self._start_charge(r, st)[0]
                        if kind == "charge"
                        else self._start_job(r, "park", self.layout.stations[st].node, {}, station=st)[0]
                    )
                    if ok:
                        taken.add(d.robot_id)
        # hygiene: robots idling on a lane block traffic -> park them
        for r in idle:
            if r.serial in taken or r.job is not None:
                continue
            if (
                self._station_of_node(r.last_node) is None
                and t - r.idle_since > 8.0
                and r.last_node in self.graph.nodes
            ):
                free = self._free_stations("park") + self._free_stations("charger")
                if free:
                    st = min(free, key=lambda s: self.dist(self._robot_node(r), s))
                    if self.layout.stations[st].kind == "charger":
                        self._start_charge(r, st)
                    else:
                        self._start_job(r, "park", self.layout.stations[st].node, {}, station=st)

    # ================================================================ views
    def kpis(self) -> dict[str, Any]:
        done = [o for o in self.orders.values() if o.status == "done"]
        lead = [o.finished_at - o.created_at for o in done if o.finished_at is not None]
        window = min(max(self.t, 1.0), 3600.0)
        recent = [o for o in done if o.finished_at and o.finished_at >= self.t - 3600.0]
        dist_task = sum(r.dist_task for r in self.robots.values())
        dist_empty = sum(r.dist_empty for r in self.robots.values())
        busy = sum(
            r.busy_time + (self.t - r.job.started if r.job and r.job.kind == "task" else 0.0)
            for r in self.robots.values()
        )
        stops = sum(
            int(r.telemetry.get("safety", {}).get("protectiveStops", 0)) for r in self.robots.values()
        )
        return {
            "throughputPerHour": round(len(recent) * 3600.0 / window, 1),
            "completed": len(done),
            "failed": sum(o.status == "failed" for o in self.orders.values()),
            "pending": sum(o.status == "pending" for o in self.orders.values()),
            "meanLeadTime": round(float(np.mean(lead)), 1) if lead else 0.0,
            "p95LeadTime": round(float(np.percentile(lead, 95)), 1) if lead else 0.0,
            "utilization": round(busy / max(self.t * max(len(self.robots), 1), 1e-6), 3),
            "emptyTravelRatio": round(dist_empty / dist_task, 3) if dist_task > 0 else 0.0,
            "protectiveStops": stops,
            "collisions": int(self.twin.get("collisions", 0)),
            "meanLocalizationError": round(float(np.mean(self.loc_errors)), 3) if self.loc_errors else 0.0,
            "failures": self.failures,
            "maintenancePrevented": self.prevented,
            "dispatcher": self.dispatcher_mode,
        }

    def robot_view(self, r: RobotRecord) -> dict[str, Any]:
        st = r.state
        hs = r.health_snapshot
        tel = r.telemetry
        true_pose = self.twin.get("truePoses", {}).get(r.serial)
        err = math.hypot(true_pose[0] - r.pose[0], true_pose[1] - r.pose[1]) if true_pose else None
        mode = r.mode
        if r.maintenance == "in_service" and r.job is None:
            mode = "MAINTENANCE"
        spec_len, spec_w = (1.8, 0.8) if r.kind == "pallet" else (1.1, 0.5)
        return {
            "id": r.serial,
            "kind": r.kind,
            "manufacturer": vda.MANUFACTURER,
            "serialNumber": r.serial,
            "pose": {"x": r.pose[0], "y": r.pose[1], "theta": r.pose[2]},
            "truePose": {"x": true_pose[0], "y": true_pose[1], "theta": true_pose[2]} if true_pose else None,
            "velocity": {"v": r.velocity[0], "w": r.velocity[1]},
            "footprint": {"length": spec_len, "width": spec_w},
            "state": mode,
            "orderId": r.job.task_id if r.job else None,
            "job": r.job.kind if r.job else None,
            "path": r.perception.get("path", []),
            "battery": {
                "soc": round(r.soc, 3),
                "charging": r.charging,
                "voltage": st.get("powerSupply", {}).get("batteryVoltage"),
                "minutesToEmpty": hs.get("minutesToEmpty"),
                "chargeRecommended": bool(hs.get("chargeRecommended", False)),
            },
            "health": {
                "failureRisk": hs.get("failureRisk", 0.0),
                "component": hs.get("component"),
                "anomaly": hs.get("anomaly", 0.0),
                "maintenance": r.maintenance,
            },
            "safety": {
                "field": tel.get("safety", {}).get("field", "clear"),
                "protectiveLength": tel.get("safety", {}).get("protectiveLength"),
                "warningLength": tel.get("safety", {}).get("warningLength"),
                "protectiveStops": tel.get("safety", {}).get("protectiveStops", 0),
            },
            "localization": {
                "error": round(err, 3) if err is not None else None,
                "confidence": tel.get("localization", {}).get("confidence"),
                "method": tel.get("localization", {}).get("method"),
            },
            "load": (st.get("loads") or [{}])[0].get("loadId") if st.get("loads") else None,
            "detections": r.perception.get("detections", []),
            "scan": r.perception.get("scan", []),
            "errors": st.get("errors", []),
            "lastNode": r.last_node,
            "docking": tel.get("docking", []),
        }

    def snapshot(self) -> dict[str, Any]:
        orders = sorted(self.orders.values(), key=lambda o: o.created_at, reverse=True)
        active = [o for o in orders if o.status in ("pending", "assigned", "active")]
        finished = [o for o in orders if o.status not in ("pending", "assigned", "active")][:30]
        return {
            "type": "snapshot",
            "t": round(self.t, 2),
            "simSpeed": self.sim_speed,
            "robots": [self.robot_view(r) for r in sorted(self.robots.values(), key=lambda r: r.serial)],
            "humans": self.twin.get("humans", []),
            "forklifts": self.twin.get("forklifts", []),
            "loads": self.twin.get("loads", []),
            "orders": [o.to_dict() for o in active + finished],
            "kpis": self.kpis(),
            "events": list(self.events)[-40:],
            "wallTime": time.time(),
        }


def _in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


class _FallbackFifo:
    name = "fifo-fallback"

    def decide(self, state: DispatchState) -> list[Decision]:
        out, used = [], set()
        for task in sorted(state.tasks, key=lambda t: (-t.priority, t.created_at)):
            cands = [
                r
                for r in state.robots
                if r.idle and r.available and r.kind == task.kind and r.id not in used and r.soc > 0.25
            ]
            if not cands:
                continue
            best = min(cands, key=lambda r: state.distance(r.node, task.source))
            used.add(best.id)
            out.append(Decision(best.id, "task", task.id))
        for r in state.robots:
            if r.idle and r.id not in used and r.soc < 0.3 and not r.charging and state.chargers:
                out.append(Decision(r.id, "charge", station=state.chargers[0]))
        return out
