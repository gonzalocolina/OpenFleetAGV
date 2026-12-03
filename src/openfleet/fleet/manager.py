"""Fleet manager ("master control"): transport orders, dispatching, traffic control,
charging/parking and KPIs. Talks to robots exclusively through VDA 5050 v3 over the bus.

The pieces it coordinates live in their own modules:

* `model`       — TransportOrder, Job, RobotRecord
* `traffic`     — node reservation (base/horizon), atomic critical sections, deadlock
                  detection, time-aware route choice (`TimedPlanner`)
* `vda_orders`  — VDA 5050 order messages for a job
* `maintenance` — predictive-maintenance policy
* `kpi`         — lead times including open orders, stall monitor
* `views`       — dashboard / API views

Messages can be lost or late (QoS 0 over a real network): an order or order update the
robot's `state` does not acknowledge within `RESEND_AFTER` seconds is sent again, and a
stale order the robot still runs is cancelled first.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import deque
from typing import Any

from openfleet.dispatch.interface import Decision, DispatchState, RobotInfo, TaskInfo
from openfleet.fleet import views
from openfleet.fleet.kpi import StallMonitor, order_kpis
from openfleet.fleet.maintenance import MaintenancePlanner
from openfleet.fleet.model import OPEN, PRIORITY, Job, RobotRecord, TransportOrder
from openfleet.fleet.traffic import TimedPlanner, TrafficManager
from openfleet.fleet.vda_orders import OrderBuilder
from openfleet.vda5050 import messages as vda
from openfleet.world.layout import Layout

log = logging.getLogger(__name__)

EXT = "openfleet/v1"

__all__ = ["FleetManager", "Job", "RobotRecord", "TransportOrder", "PRIORITY"]


class FleetManager:
    RESEND_AFTER = 3.0  # s without the robot acknowledging an order (update) before resending it
    MAX_RESENDS = 6
    REROUTE_AFTER = 20.0  # s waiting behind a robot that does not move before re-routing

    def __init__(
        self,
        bus,
        layout: Layout,
        dispatcher: str = "ai",
        maintenance: bool = True,
        routing: str = "timed",
        atomic_sections: bool = True,
    ) -> None:
        if routing not in ("timed", "shortest"):
            raise ValueError(f"routing must be 'timed' or 'shortest', not {routing!r}")
        self.bus, self.layout = bus, layout
        self.graph = layout.graph
        self.traffic = TrafficManager(
            layout.graph,
            conflict_radius=float(layout.operations.get("conflictRadius", 2.6)),
            atomic=atomic_sections,
        )
        self.routing = routing
        self.planner = TimedPlanner(layout.graph, self.traffic.conflicts)
        self.builder = OrderBuilder(layout)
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
        self.maintenance = MaintenancePlanner(self)
        self.stalls = StallMonitor()
        self._t_dispatch = -1e9
        self.loc_errors: deque[float] = deque(maxlen=2000)
        self.failures = 0
        self.resends = 0
        self._seen_world_events: set = set()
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

    @property
    def prevented(self) -> int:
        return self.maintenance.prevented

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
        state = msg.get("connectionState", "ONLINE")
        if state != r.connection:
            if state == "ONLINE" and r.connection != "ONLINE":
                self._event("info", serial, "connection restored")
            elif state != "ONLINE":
                # the robot keeps driving its released base on its own; nothing new is released
                self._event("warn", serial, f"connection {state.lower().replace('_', ' ')}")
        r.connection = state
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
        self._resync(r, msg)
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
        for ev in msg.get("worldEvents", []):
            if ev["kind"] in ("collision", "human_contact", "fork_impact"):
                key = (ev["t"], ev["robot"], ev["detail"])
                if key not in self._seen_world_events:
                    self._seen_world_events.add(key)
                    level = "warn" if ev["kind"] == "fork_impact" else "error"
                    self._event(
                        level,
                        ev["robot"],
                        f"{ev['kind'].replace('_', ' ')}: {ev['detail']} (sim t={ev['t']})",
                    )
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
                if o.status in OPEN and (o.source == source or o.destination == destination):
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
        active = [o.to_dict() for o in self.orders.values() if o.status in OPEN]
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

    def _path(self, serial: str, start: str, goal: str, depart: float | None = None) -> list[str] | None:
        """Route for a robot: earliest arrival given the other robots' routes (or plain shortest path)."""
        if self.routing == "timed" and start != goal:
            busy = self.planner.occupancy(self.traffic.routes, self.t, skip=serial)
            route = self.planner.plan(start, goal, busy, self.t if depart is None else depart)
            if route is not None:
                return route
        return self.graph.shortest_path(start, goal)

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
            booked = {o.destination for o in self.orders.values() if o.status in OPEN}
            booked |= {o.source for o in self.orders.values() if o.status in OPEN}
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
                {"loadType": r.kind, "stationId": sid, "loadPose": {"x": x, "y": y, "theta": th}},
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
        p1 = self._path(r.serial, start, src.node) if start != src.node else [start]
        if p1 is None:
            return False
        # the second leg starts once the pick-up is done
        depart = self.t + self.graph.path_length(p1) / self.planner.speed + self.planner.dwell
        p2 = self._path(r.serial, src.node, dst.node, depart=depart)
        if p2 is None:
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
            {"loadType": o.kind, "stationId": o.destination, "loadPose": {"x": dx, "y": dy, "theta": dth}},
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
            route = self._path(r.serial, start, goal_node) if goal_node else None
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
        self._push_releases()  # the recompute may also have extended other robots' bases
        return True, oid

    def _push_releases(self) -> None:
        """Send an order update to every robot whose released base is ahead of what it was sent.

        Compared with the job's last sent base rather than with what one `recompute` call reports
        as grown: any recompute (a new job, a tick) can extend any robot's base, and a release
        that is granted but never sent leaves that robot waiting for nothing."""
        for serial, r in self.robots.items():
            tr = self.traffic.routes.get(serial)
            if (
                r.job is not None
                and tr is not None
                and r.job.sent_released >= 0
                and tr.released > r.job.sent_released
            ):
                self._send_order(r)

    def _radii(self) -> dict[str, float]:
        return {s: (1.0 if r.kind == "pallet" else 0.6) for s, r in self.robots.items()}

    def _send_order(self, r: RobotRecord, resend_from: int | None = None) -> None:
        """Send the job's order (first time), an update stitched at the previous base end, or —
        with `resend_from` — the current version again from that node index (lost message)."""
        job = r.job
        tr = self.traffic.routes.get(r.serial)
        released = tr.released if tr else 0
        if resend_from is not None:
            first = max(0, min(resend_from, len(job.route) - 1))
        else:
            first = 0 if job.sent_released < 0 else job.sent_released
            if job.sent_released >= 0:
                job.update_id += 1
        msg = self.builder.build(self.headers[r.serial]("order", self.t), job, released, first)
        t = vda.topic(r.serial, "order")
        self.bus.publish(t, msg)
        self._log_vda(t, "fleet->robot", msg)
        job.sent_released = released
        job.last_sent = self.t

    def _resync(self, r: RobotRecord, st: dict) -> None:
        """Resend what the robot's state shows it has not received (VDA 5050 over QoS 0 loses messages)."""
        job = r.job
        if job is None or r.connection != "ONLINE" or self.t - job.last_sent < self.RESEND_AFTER:
            return
        if st.get("orderId") != job.order_id:
            running = st.get("nodeStates") or any(
                a.get("actionStatus") in ("WAITING", "INITIALIZING", "RUNNING", "PAUSED")
                for a in st.get("actionStates", [])
            )
            if running:
                self._send_instant(r, "cancelOrder")  # the cancellation of its previous order was lost
            self._send_order(r, resend_from=0)
        elif st.get("orderUpdateId", 0) < job.update_id:
            self._send_order(r, resend_from=st.get("lastNodeSequenceId", 0) // 2)
        else:
            return
        job.resends += 1
        self.resends += 1
        if job.resends > self.MAX_RESENDS:
            self._event("error", r.serial, f"order {job.order_id} not accepted after {job.resends} attempts")
            self._send_instant(r, "cancelOrder")
            self._abort_job(r, "robot did not accept the order")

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
                a["actionId"] for acts in job.actions.values() for a in acts if a["actionType"] == "pick"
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
                self.stalls.delivered(self.t)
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
        self.traffic.recompute(self._radii())
        self._push_releases()
        self.traffic.mark_waiting(t)
        self._resolve_deadlocks(t)
        if self.maintenance_enabled:
            self.maintenance.step(t)
        open_orders = sum(o.status in OPEN for o in self.orders.values())
        for serial in self.stalls.update(
            t,
            {s: (r.pose[0], r.pose[1], r.job is not None, r.mode) for s, r in self.robots.items()},
            open_orders,
        ):
            self._event(
                "warn", serial, f"has not moved for {self.stalls.threshold:.0f} s although it has a job"
            )
        if t - self._t_dispatch >= 1.0:
            self._t_dispatch = t
            self._dispatch(t)
            self._rescue_loaded(t)

    def _resolve_deadlocks(self, t: float) -> None:
        cycle = self.traffic.find_deadlock()
        if not cycle:
            # also handle robots blocked for too long by a robot that is not moving
            for serial, tr in self.traffic.routes.items():
                if tr.waiting_since and t - tr.waiting_since > self.REROUTE_AFTER:
                    self._reroute(serial, t)
            return
        victim = min(cycle, key=lambda s: (self.traffic.routes[s].waiting_since or t, s))
        self._event("warn", victim, f"circular wait {' → '.join(cycle)}: re-routing")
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
                if st and self._park_or_charge(r, st):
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
                    self._park_or_charge(r, min(free, key=lambda s: self.dist(self._robot_node(r), s)))

    def _park_or_charge(self, r: RobotRecord, station: str) -> bool:
        if self.layout.stations[station].kind == "charger":
            return self._start_charge(r, station)[0]
        return self._start_job(r, "park", self.layout.stations[station].node, {}, station=station)[0]

    # ================================================================ views
    def kpis(self) -> dict[str, Any]:
        orders = list(self.orders.values())
        k = order_kpis(orders, self.t)
        window = min(max(self.t, 1.0), 3600.0)
        recent = [
            o for o in orders if o.status == "done" and o.finished_at and o.finished_at >= self.t - 3600.0
        ]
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
            **k,
            "utilization": round(busy / max(self.t * max(len(self.robots), 1), 1e-6), 3),
            "emptyTravelRatio": round(dist_empty / dist_task, 3) if dist_task > 0 else 0.0,
            "protectiveStops": stops,
            "collisions": int(self.twin.get("collisions", 0)),
            "meanLocalizationError": round(sum(self.loc_errors) / len(self.loc_errors), 3)
            if self.loc_errors
            else 0.0,
            "failures": self.failures,
            "maintenancePrevented": self.prevented,
            "orderResends": self.resends,
            **self.stalls.summary(self.t),
            "dispatcher": self.dispatcher_mode,
        }

    def robot_view(self, r: RobotRecord) -> dict[str, Any]:
        return views.robot_view(self, r)

    def snapshot(self) -> dict[str, Any]:
        return views.snapshot(self)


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
