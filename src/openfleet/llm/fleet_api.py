"""The surface of the fleet manager that the natural-language agent may use.

Every method maps 1:1 to an LLM tool. Implementations:
  * `openfleet.fleet.service.FleetService` — the real fleet manager;
  * `openfleet.llm.fake_fleet.FakeFleet` — deterministic in-memory fake for tests/evals.

All methods return JSON-serialisable dicts. Errors are returned as
{"ok": False, "error": "..."} rather than raised, so the LLM can recover.
"""

from __future__ import annotations

from typing import Any, Protocol


class FleetAPI(Protocol):
    def list_robots(self) -> dict[str, Any]:
        """{"ok": True, "robots": [{"id", "kind", "state", "station"|None, "soc", "orderId"|None,
        "failureRisk"}]}"""

    def get_robot(self, robot_id: str) -> dict[str, Any]: ...

    def list_stations(self, kind: str | None = None) -> dict[str, Any]:
        """kind in {dock, line, store, charger, kit}. {"ok": True, "stations": [{"id","kind","label","hasLoad"}]}"""

    def create_transport_order(
        self, source: str, destination: str, priority: str = "normal", robot_id: str | None = None
    ) -> dict[str, Any]:
        """source/destination are station ids (DOCK_2, LINE_3...). priority: normal|high|urgent.
        Optional robot_id forces the assignment. Returns {"ok": True, "order": {...}}."""

    def cancel_order(self, order_id: str) -> dict[str, Any]: ...

    def list_orders(self, status: str | None = None) -> dict[str, Any]:
        """status in {pending, assigned, active, done, failed, cancelled}."""

    def send_robot_to(self, robot_id: str, station: str) -> dict[str, Any]: ...

    def pause_robot(self, robot_id: str) -> dict[str, Any]: ...

    def resume_robot(self, robot_id: str) -> dict[str, Any]: ...

    def send_to_charge(self, robot_id: str) -> dict[str, Any]: ...

    def get_fleet_kpis(self) -> dict[str, Any]: ...

    def set_dispatcher(self, mode: str) -> dict[str, Any]:
        """mode in {baseline, ai}."""
