"""Plant process emulation (the WMS/MES side of the integration).

* Trucks unload pallets at the docks; each pallet is requested either directly
  to a line that needs material or to floor storage.
* Lines consume a pallet after a cycle time and then request replenishment
  from storage.
* Kitting stations fill carts that go to the line-side supermarkets; empty
  carts come back to kitting.

Requests are published on `openfleet/wms/requests`; the fleet manager turns
them into transport orders. Station occupancy is published (retained) on
`openfleet/wms/stations`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openfleet.sim.world import World


@dataclass
class PlantConfig:
    truck_interval: tuple[float, float] = (90.0, 200.0)  # s between pallets at a free dock
    line_cycle: tuple[float, float] = (150.0, 320.0)  # s a line needs to consume a pallet
    kitting_time: tuple[float, float] = (120.0, 260.0)
    supermarket_time: tuple[float, float] = (140.0, 300.0)
    rate_scale: float = 1.0  # >1 = more demand


class Plant:
    def __init__(self, world: World, bus, seed: int = 0, cfg: PlantConfig | None = None) -> None:
        self.world, self.bus = world, bus
        self.layout = world.layout
        self.cfg = cfg or PlantConfig()
        self.rng = np.random.default_rng(seed + 1000)
        self.st = self.layout.stations
        self.timers: dict[str, float] = {}
        self.targeted: dict[str, float] = {}  # station -> time until which it is considered booked
        self.active_orders: list[dict] = []
        self._t_pub = -1e9
        self.consumed = 0
        self.requests = 0
        bus.subscribe("openfleet/wms/orders", self._on_orders)
        # initial stock
        for sid in ("STORE_1", "STORE_2", "LINE_1", "KIT_1", "KIT_2", "SUP_1"):
            world.spawn_load(sid, jitter=True)
        for sid in self.st:
            self._reset_timer(sid, 0.0, first=True)

    def _on_orders(self, topic: str, msg: dict) -> None:
        self.active_orders = msg.get("orders", [])

    def _u(self, lo_hi: tuple[float, float]) -> float:
        return float(self.rng.uniform(*lo_hi)) / self.cfg.rate_scale

    def _reset_timer(self, sid: str, t: float, first: bool = False) -> None:
        kind = self.st[sid].kind
        span = {
            "dock": self.cfg.truck_interval,
            "line": self.cfg.line_cycle,
            "kit": self.cfg.kitting_time,
            "lineside": self.cfg.supermarket_time,
        }.get(kind)
        if span is not None:
            self.timers[sid] = t + (self._u(span) * (0.3 if first else 1.0))

    def _busy(self, sid: str, t: float) -> bool:
        if self.targeted.get(sid, -1) > t:
            return True
        return any(o["source"] == sid or o["destination"] == sid for o in self.active_orders)

    def _request(self, src: str, dst: str, t: float, priority: str = "normal") -> None:
        ld = self.world.load_at(src)
        self.bus.publish(
            "openfleet/wms/requests",
            {"source": src, "destination": dst, "priority": priority, "loadId": ld.id if ld else None},
        )
        self.targeted[src] = self.targeted[dst] = t + 3.0
        self.requests += 1

    def _free(self, kind: str, t: float) -> list[str]:
        return [
            s
            for s, st in self.st.items()
            if st.kind == kind and self.world.load_at(s) is None and not self._busy(s, t)
        ]

    def tick(self, t: float) -> None:
        w = self.world
        for sid, st in self.st.items():
            due = self.timers.get(sid)
            load = w.load_at(sid)
            if st.kind == "dock":
                if load is None and due is not None and t >= due and not self._busy(sid, t):
                    w.spawn_load(sid)
                    self._reset_timer(sid, t)
                elif load is not None and not self._busy(sid, t):
                    lines = self._free("line", t)
                    stores = self._free("store", t)
                    if lines and self.rng.random() < 0.5:
                        self._request(sid, lines[int(self.rng.integers(len(lines)))], t, "high")
                    elif stores:
                        self._request(sid, stores[0], t)
                    elif lines:
                        self._request(sid, lines[0], t, "high")
            elif st.kind == "line":
                if load is not None and not self._busy(sid, t):
                    if due is None:
                        self._reset_timer(sid, t)
                    elif t >= due:
                        w.remove_load(load.id)
                        self.consumed += 1
                        self.timers[sid] = None
                elif load is None and not self._busy(sid, t):
                    self.timers[sid] = None
                    stocked = [
                        s
                        for s, x in self.st.items()
                        if x.kind == "store" and w.load_at(s) and not self._busy(s, t)
                    ]
                    if stocked:
                        self._request(stocked[0], sid, t, "high")
            elif st.kind == "kit":
                if load is not None and not self._busy(sid, t):
                    if due is None:
                        self._reset_timer(sid, t)
                    elif t >= due:
                        sups = self._free("lineside", t)
                        if sups:
                            self._request(sid, sups[0], t)
                            self.timers[sid] = None
            elif st.kind == "lineside" and load is not None and not self._busy(sid, t):
                if due is None:
                    self._reset_timer(sid, t)
                elif t >= due:
                    kits = self._free("kit", t)
                    if kits:
                        self._request(sid, kits[0], t)
                        self.timers[sid] = None
        if t - self._t_pub >= 2.0:
            self._t_pub = t
            self.bus.publish(
                "openfleet/wms/stations",
                {
                    "t": t,
                    "stations": {
                        s: (ld.id if (ld := w.load_at(s)) else None)
                        for s in self.st
                        if self.st[s].load_kind != "none"
                    },
                },
                retain=True,
            )
