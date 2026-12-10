"""Simulation side of the system: world physics + onboard software of every robot
+ plant process + digital-twin publisher.

`SimRunner.step(dt)` advances everything by one physics step; `run_realtime`
paces it against the wall clock (with an adjustable speed factor).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

from openfleet.common.specs import DEFAULT_FLEET, DEFAULT_START
from openfleet.robot.agent import RobotAgent
from openfleet.robot.hardware import SimHardware
from openfleet.sim.plant import Plant, PlantConfig
from openfleet.sim.world import CMD_TIMEOUT, World
from openfleet.vda5050 import messages as vda
from openfleet.world.layout import Layout, default_layout

log = logging.getLogger(__name__)


def load_perception():
    try:
        from openfleet.vision.perception import Perception

        p = Perception()
        p.detect  # noqa: B018 - attribute check
        return p
    except Exception as exc:  # vision is optional at runtime
        log.warning("vision unavailable: %s", exc)
        return None


class SimRunner:
    TWIN_PERIOD = 0.2

    def __init__(
        self,
        bus_factory: Callable[[str, tuple[str, Any] | None], Any],
        layout: Layout | None = None,
        fleet: list[tuple[str, str]] | None = None,
        seed: int = 0,
        n_humans: int = 8,
        n_forklifts: int = 2,
        use_vision: bool = True,
        plant_cfg: PlantConfig | None = None,
        health: bool = True,
        initial_soc: dict[str, float] | None = None,
        publish_camera: bool = True,
        onboard: str = "inprocess",
    ) -> None:
        if onboard not in ("inprocess", "remote"):
            raise ValueError(f"onboard must be 'inprocess' or 'remote', not {onboard!r}")
        self.onboard = onboard
        self.layout = layout or default_layout()
        fleet = fleet or DEFAULT_FLEET
        starts = list(self.layout.operations.get("robotStarts", DEFAULT_START))
        start_nodes = [self.layout.stations[s].node for s in starts]
        self.world = World(
            self.layout, fleet, seed=seed, n_humans=n_humans, n_forklifts=n_forklifts, start_nodes=start_nodes
        )
        self.speed = 1.0
        self.perception = load_perception() if use_vision and onboard == "inprocess" else None
        self.agents: dict[str, RobotAgent] = {}
        self.hardware = None
        if health:
            self._attach_health(seed, initial_soc or {})
        if onboard == "remote":
            from openfleet.robot.hwlink import HardwareService

            self.hardware = HardwareService(self.world, bus_factory("hardware", None))
            log.info("hardware bus up for %d robots; onboard software runs in another process", len(fleet))
        else:
            for i, (rid, _kind) in enumerate(fleet):
                will = (
                    vda.topic(rid, "connection"),
                    {**vda.HeaderFactory(rid)("connection"), "connectionState": "CONNECTION_BROKEN"},
                )
                bus = bus_factory(rid, will)
                hw = SimHardware(self.world, rid)
                self.agents[rid] = RobotAgent(
                    rid,
                    hw,
                    bus,
                    self.layout,
                    start_nodes[i % len(start_nodes)],
                    perception=self.perception,
                    seed=seed + i,
                    use_vision=use_vision,
                    publish_camera=publish_camera,
                )
        self.plant_bus = bus_factory("plant", None)
        self.plant = Plant(self.world, self.plant_bus, seed=seed, cfg=plant_cfg)
        self.twin_bus = self.plant_bus
        self.twin_bus.subscribe("openfleet/sim/control", self._on_control)
        self._t_twin = -1e9
        self.wall_step_ms = 0.0

    def _attach_health(self, seed: int, initial_soc: dict[str, float]) -> None:
        try:
            from openfleet.predict.health_sim import RobotHealthModel
        except Exception as exc:
            log.warning("health model unavailable: %s", exc)
            return
        for i, r in enumerate(self.world.robots.values()):
            soc = initial_soc.get(r.id, 0.35 + 0.6 * ((i * 37) % 10) / 10)
            try:
                r.health = RobotHealthModel(r.spec, seed=seed * 100 + i, initial_soc=soc, faults=False)
            except TypeError:
                r.health = RobotHealthModel(r.spec, seed=seed * 100 + i, initial_soc=soc)

    # ------------------------------------------------------------------ control
    def _on_control(self, topic: str, msg: dict) -> None:
        if "speed" in msg:
            self.speed = float(min(max(msg["speed"], 0.25), 20.0))
        if "injectFault" in msg:
            f = msg["injectFault"]
            r = self.world.robots.get(f.get("robot"))
            if r is not None and r.health is not None:
                r.health.inject_fault(f.get("component", "drive_motor"), float(f.get("timeToFailure", 300.0)))
                log.info("fault injected on %s", r.id)
        if "repair" in msg:
            r = self.world.robots.get(msg["repair"])
            if r is not None:
                r.failed = False
                if r.health is not None and hasattr(r.health, "repair"):
                    r.health.repair()

    # ------------------------------------------------------------------ stepping
    def step(self, dt: float) -> None:
        t0 = time.perf_counter()
        self.plant_bus.flush()
        lock = self.hardware.lock if self.hardware is not None else nullcontext()
        with lock:
            if self.hardware is not None:
                self.hardware.apply_commands()
            self.world.step(dt)
            t = self.world.t
            for a in self.agents.values():
                a.tick(t, dt)
            self.plant.tick(t)
            if t - self._t_twin >= self.TWIN_PERIOD:
                self._t_twin = t
                self.twin_bus.publish("openfleet/twin/snapshot", self.twin_snapshot())
            if self.hardware is not None:
                self.hardware.publish_sensors()
        self.wall_step_ms = 0.9 * self.wall_step_ms + 0.1 * (time.perf_counter() - t0) * 1000

    def twin_snapshot(self) -> dict:
        w = self.world
        snap = w.snapshot()
        snap.update(
            {
                "truePoses": {rid: [r.pose.x, r.pose.y, r.pose.theta] for rid, r in w.robots.items()},
                "collisions": w.collisions,
                "humanContacts": w.human_contacts,
                "forkImpacts": w.fork_impacts,
                "worldEvents": [
                    {"t": round(e.t, 1), "kind": e.kind, "robot": e.robot, "detail": e.detail}
                    for e in w.events[-20:]
                ],
                "simSpeed": self.speed,
                "stepMs": round(self.wall_step_ms, 2),
                "watchdogSteps": w.watchdog_steps,
                "cmdAgeMax": round(self._take_cmd_age(), 3),
                "consumed": self.plant.consumed,
            }
        )
        return snap

    def _take_cmd_age(self) -> float:
        """Oldest stamped command applied since the last call (0 without remote robots)."""
        if self.hardware is None:
            return 0.0
        age, self.hardware.cmd_age_max = self.hardware.cmd_age_max, 0.0
        return age

    def run_realtime(self, dt: float = 0.05, stop: Callable[[], bool] | None = None) -> None:
        next_wall = time.perf_counter()
        while not (stop and stop()):
            # The onboard software answers in wall-clock time, so at a speed factor k its commands
            # are k times older in simulator time; the drive watchdog allows for that (0.25 s wall).
            self.world.cmd_timeout = max(CMD_TIMEOUT, 0.25 * self.speed)
            # at high speed factors several physics steps are executed per wall-clock tick
            self.step(dt)
            next_wall += dt / max(self.speed, 1e-3)
            sleep = next_wall - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -1.0:
                next_wall = time.perf_counter()  # falling behind: don't try to catch up forever
