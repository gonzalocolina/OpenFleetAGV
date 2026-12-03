"""Predictive maintenance policy of the fleet manager.

A robot whose predicted failure risk crosses `MAINTENANCE_RISK` is pulled from service:
it finishes a load it is carrying, then drives to a free parking spot where the worn part
is replaced. If the risk becomes critical before it gets there, it stops where it is and
a technician comes to it (a controlled stop, not a breakdown in an aisle with a load).

States of `RobotRecord.maintenance`:
None → "pending" → "in_service" → "repairing" → None, or → "on_site" → None.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openfleet.fleet.manager import FleetManager
    from openfleet.fleet.model import RobotRecord


class MaintenancePlanner:
    MAINTENANCE_RISK = 0.6
    CRITICAL_RISK = 0.85
    REPAIR_TIME = 45.0

    def __init__(self, fm: FleetManager) -> None:
        self.fm = fm
        self.prevented = 0

    def step(self, t: float) -> None:
        fm = self.fm
        for r in fm.robots.values():
            risk = float(r.health_snapshot.get("failureRisk", 0.0) or 0.0)
            if r.maintenance is None and not r.failed and risk >= self.MAINTENANCE_RISK:
                r.maintenance = "pending"
                r.maintenance_since = t
                comp = r.health_snapshot.get("component") or "unknown"
                fm._event(
                    "warn", r.serial, f"predicted failure risk {risk:.0%} ({comp}): pulled from service"
                )
            if r.maintenance in ("pending", "in_service") and risk >= self.CRITICAL_RISK and not r.failed:
                # failure imminent and the robot is not at the workshop yet: controlled stop where it is
                fm._send_instant(r, "startPause")
                fm.bus.publish("openfleet/sim/control", {"repair": r.serial})
                r.maintenance, r.maintenance_since = "on_site", t
                self.prevented += 1
                fm._event(
                    "warn", r.serial, f"failure imminent ({risk:.0%}): controlled stop, technician on site"
                )
            if r.maintenance == "on_site" and t - r.maintenance_since > self.REPAIR_TIME:
                fm._send_instant(r, "stopPause")
                r.maintenance = None
                self._reset(r)
                fm._event("info", r.serial, "serviced on site, back in operation")
                continue
            if r.maintenance == "pending" and r.job is not None and not r.failed:
                self._interrupt(r)
            if r.maintenance == "pending" and r.job is None and not r.failed:
                free = fm._free_stations("park")
                if free:
                    st = min(free, key=lambda s: fm.dist(fm._robot_node(r), s))
                    ok, _ = fm._start_job(r, "park", fm.layout.stations[st].node, {}, station=st)
                    if ok:
                        r.maintenance = "in_service"
                        r.maintenance_since = t
            if r.maintenance == "in_service" and r.job is None:
                # robot powered down at the maintenance spot: the worn part is replaced
                r.maintenance, r.maintenance_since = "repairing", t
                fm.bus.publish("openfleet/sim/control", {"repair": r.serial})
                if not r.failed:
                    self.prevented += 1
                fm._event("info", r.serial, "at the maintenance spot: part replaced before it broke down")
            if r.maintenance == "repairing" and t - r.maintenance_since > self.REPAIR_TIME:
                r.maintenance = None
                r.failed = False
                self._reset(r)
                fm._event("info", r.serial, "preventive maintenance done, back in service")

    @staticmethod
    def _reset(r: RobotRecord) -> None:
        if r.health is not None and hasattr(r.health, "reset"):
            r.health.reset()
        r.health_snapshot = {}

    def _interrupt(self, r: RobotRecord) -> None:
        """Stop what the robot is doing unless it carries a load or is in the middle of a docking."""
        fm = self.fm
        job = r.job
        if r.loaded or r.mode == "DOCKING":
            return  # deliver / finish the manoeuvre first
        o = fm.orders.get(job.task_id) if job.task_id else None
        if o is not None and o.status != "assigned":
            return
        fm._send_instant(r, "cancelOrder")
        if o is not None:
            o.status, o.robot, o.note = "pending", None, f"re-queued: {r.serial} pulled for maintenance"
            fm._publish_wms_orders()
        fm._finish_job(r)
