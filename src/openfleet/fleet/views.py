"""Read-only views of the fleet manager state for the REST/WebSocket API and the dashboard."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

from openfleet.common.specs import SPECS
from openfleet.fleet.model import OPEN
from openfleet.fleet.sysload import cpu
from openfleet.fleet.vda_orders import in_poly
from openfleet.vda5050 import messages as vda

if TYPE_CHECKING:
    from openfleet.fleet.manager import FleetManager
    from openfleet.fleet.model import RobotRecord


def robot_view(fm: FleetManager, r: RobotRecord) -> dict[str, Any]:
    st = r.state
    hs = r.health_snapshot
    tel = r.telemetry
    true_pose = fm.twin.get("truePoses", {}).get(r.serial)
    err = math.hypot(true_pose[0] - r.pose[0], true_pose[1] - r.pose[1]) if true_pose else None
    mode = r.mode
    if r.maintenance == "in_service" and r.job is None:
        mode = "MAINTENANCE"
    spec = SPECS.get(r.kind)
    spec_len, spec_w = (spec.length, spec.width) if spec else (1.8, 0.8)
    safety = tel.get("safety", {})
    field = safety.get("field", "clear")
    speed_limit = (spec.max_speed_loaded if r.loaded else spec.max_speed) if spec else 1.2
    for z in fm.layout.zones:
        if z.max_speed is not None and in_poly(r.pose[0], r.pose[1], z.polygon):
            speed_limit = min(speed_limit, z.max_speed)
    if field == "protective":
        speed_limit = 0.0
    elif field == "warning":
        speed_limit = min(speed_limit, 0.3)
    humans = fm.twin.get("humans", [])
    nearest_human = (
        round(min(math.hypot(h["x"] - r.pose[0], h["y"] - r.pose[1]) for h in humans), 2) if humans else None
    )
    return {
        "id": r.serial,
        "kind": r.kind,
        "manufacturer": vda.MANUFACTURER,
        "serialNumber": r.serial,
        "connection": r.connection,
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
            "field": field,
            "speedLimit": round(speed_limit, 2),
            "nearestHuman": nearest_human,
            "protectiveLength": safety.get("protectiveLength"),
            "warningLength": safety.get("warningLength"),
            "protectiveStops": safety.get("protectiveStops", 0),
        },
        "localization": {
            "error": round(err, 3) if err is not None else None,
            "confidence": tel.get("localization", {}).get("confidence"),
            "method": tel.get("localization", {}).get("method"),
        },
        "load": (st.get("loads") or [{}])[0].get("loadId") if st.get("loads") else None,
        "detections": r.perception.get("detections", []),
        "scan": r.perception.get("scan", []),
        "scanUnmapped": r.perception.get("scanUnmapped", []),
        "scanPose": r.perception.get("scanPose"),
        "errors": st.get("errors", []),
        "lastNode": r.last_node,
        "docking": tel.get("docking", []),
    }


def snapshot(fm: FleetManager) -> dict[str, Any]:
    orders = sorted(fm.orders.values(), key=lambda o: o.created_at, reverse=True)
    active = [o for o in orders if o.status in OPEN]
    finished = [o for o in orders if o.status not in OPEN][:30]
    return {
        "type": "snapshot",
        "t": round(fm.t, 2),
        "simSpeed": fm.sim_speed,
        "robots": [robot_view(fm, r) for r in sorted(fm.robots.values(), key=lambda r: r.serial)],
        "humans": fm.twin.get("humans", []),
        "forklifts": fm.twin.get("forklifts", []),
        "loads": fm.twin.get("loads", []),
        "orders": [o.to_dict() for o in active + finished],
        "kpis": fm.kpis(),
        "events": list(fm.events)[-40:],
        "wallTime": time.time(),
        "cpu": None if (load := cpu.value()) is None else round(load, 3),
    }
