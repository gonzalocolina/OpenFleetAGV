"""Thread-safe facade over the FleetManager implementing the FleetAPI tool surface
(used by the REST API)."""

from __future__ import annotations

import math
import threading
from typing import Any

from openfleet.fleet.manager import FleetManager


class FleetService:
    def __init__(self, manager: FleetManager, lock: threading.RLock | None = None) -> None:
        self.m = manager
        self.lock = lock or threading.RLock()

    # -------------------------------------------------------------- helpers
    def _robot_id(self, robot_id: str) -> str | None:
        rid = robot_id.strip().upper()
        if rid in self.m.robots:
            return rid
        digits = "".join(c for c in rid if c.isdigit())
        if digits:
            for cand in (f"AMR-{int(digits):02d}", f"CRT-{int(digits):02d}"):
                if cand in self.m.robots and (cand[:3] in rid or not any(p in rid for p in ("AMR", "CRT"))):
                    return cand
        return None

    def _station(self, s: str) -> str | None:
        if s in self.m.layout.stations:
            return s
        return self.m.layout.resolve_location(s)

    # -------------------------------------------------------------- FleetAPI
    def list_robots(self) -> dict[str, Any]:
        with self.lock:
            robots = []
            for r in sorted(self.m.robots.values(), key=lambda r: r.serial):
                v = self.m.robot_view(r)
                robots.append(
                    {
                        "id": r.serial,
                        "kind": r.kind,
                        "state": v["state"],
                        "station": self.m._station_of_node(r.last_node),
                        "lastNode": r.last_node,
                        "soc": round(r.soc, 3),
                        "charging": r.charging,
                        "orderId": r.job.task_id if r.job else None,
                        "job": r.job.kind if r.job else None,
                        "failureRisk": round(float(v["health"]["failureRisk"] or 0.0), 3),
                        "load": v["load"],
                    }
                )
            return {"ok": True, "robots": robots}

    def get_robot(self, robot_id: str) -> dict[str, Any]:
        with self.lock:
            rid = self._robot_id(robot_id)
            if rid is None:
                return {"ok": False, "error": f"unknown robot {robot_id}"}
            v = self.m.robot_view(self.m.robots[rid])
            for k in ("scan", "scanUnmapped", "scanPose", "path"):
                v.pop(k, None)
            return {"ok": True, "robot": v}

    def list_stations(self, kind: str | None = None) -> dict[str, Any]:
        with self.lock:
            out = []
            for sid, st in self.m.layout.stations.items():
                if kind and st.kind != kind:
                    continue
                out.append(
                    {
                        "id": sid,
                        "kind": st.kind,
                        "label": st.label_es,
                        "labelEn": st.label_en,
                        "loadKind": st.load_kind,
                        "hasLoad": bool(self.m.stations_state.get(sid)),
                    }
                )
            return {"ok": True, "stations": out}

    def create_transport_order(
        self,
        source: str,
        destination: str,
        priority: str = "normal",
        robot_id: str | None = None,
        origin: str = "api",
    ) -> dict[str, Any]:
        with self.lock:
            s, d = self._station(source), self._station(destination)
            if s is None or d is None:
                return {"ok": False, "error": f"unknown station: {source if s is None else destination}"}
            rid = self._robot_id(robot_id) if robot_id else None
            o, msg = self.m.create_order(s, d, priority, origin=origin, robot=rid)
            if o is None:
                return {"ok": False, "error": msg}
            return {"ok": True, "order": o.to_dict()}

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        with self.lock:
            ok, msg = self.m.cancel_order(order_id.strip().upper())
            return {"ok": ok} if ok else {"ok": False, "error": msg}

    def list_orders(self, status: str | None = None) -> dict[str, Any]:
        with self.lock:
            orders = sorted(self.m.orders.values(), key=lambda o: o.created_at, reverse=True)
            if status:
                orders = [o for o in orders if o.status == status]
            return {"ok": True, "orders": [o.to_dict() for o in orders[:200]]}

    def send_robot_to(self, robot_id: str, station: str) -> dict[str, Any]:
        with self.lock:
            rid, st = self._robot_id(robot_id), self._station(station)
            if rid is None or st is None:
                return {"ok": False, "error": "unknown robot or station"}
            ok, msg = self.m.send_to(rid, st)
            return {"ok": ok, "vdaOrderId": msg} if ok else {"ok": False, "error": msg}

    def pause_robot(self, robot_id: str) -> dict[str, Any]:
        with self.lock:
            rid = self._robot_id(robot_id)
            if rid is None:
                return {"ok": False, "error": f"unknown robot {robot_id}"}
            self.m.pause(rid)
            return {"ok": True}

    def resume_robot(self, robot_id: str) -> dict[str, Any]:
        with self.lock:
            rid = self._robot_id(robot_id)
            if rid is None:
                return {"ok": False, "error": f"unknown robot {robot_id}"}
            self.m.resume(rid)
            return {"ok": True}

    def send_to_charge(self, robot_id: str) -> dict[str, Any]:
        with self.lock:
            rid = self._robot_id(robot_id)
            if rid is None:
                return {"ok": False, "error": f"unknown robot {robot_id}"}
            ok, msg = self.m.send_to_charge(rid)
            return {"ok": ok, "detail": msg} if ok else {"ok": False, "error": msg}

    def get_fleet_kpis(self) -> dict[str, Any]:
        with self.lock:
            return {"ok": True, "kpis": self.m.kpis()}

    def set_dispatcher(self, mode: str) -> dict[str, Any]:
        mode = mode.strip().lower()
        if mode not in ("baseline", "ai"):
            return {"ok": False, "error": "mode must be 'baseline' or 'ai'"}
        with self.lock:
            self.m.set_dispatcher(mode)
            return {"ok": True, "mode": mode}

    # -------------------------------------------------------------- simulation extras
    def inject_fault(
        self, robot_id: str, component: str = "drive_motor", time_to_failure: float = 300.0
    ) -> dict:
        if not math.isfinite(time_to_failure) or time_to_failure <= 0:
            return {"ok": False, "error": "timeToFailure must be a positive finite number"}
        with self.lock:
            rid = self._robot_id(robot_id)
            if rid is None:
                return {"ok": False, "error": "unknown robot"}
            self.m.bus.publish(
                "openfleet/sim/control",
                {"injectFault": {"robot": rid, "component": component, "timeToFailure": time_to_failure}},
            )
            self.m._event(
                "warn", rid, f"fault injected for demo: {component} (fails in ~{time_to_failure:.0f} s)"
            )
        return {"ok": True}

    def set_sim_speed(self, factor: float) -> dict:
        if not math.isfinite(factor) or factor <= 0:
            return {"ok": False, "error": "factor must be a positive finite number"}
        factor = float(min(max(factor, 0.25), 20.0))
        self.m.bus.publish("openfleet/sim/control", {"speed": factor})
        return {"ok": True, "factor": factor}
