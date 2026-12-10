"""Onboard software as its own process.

The simulator publishes hardware samples and applies actuator RPCs. This module
runs `RobotAgent` against `RemoteHardware` and nothing else: no world object, no
ground truth. The demo starts it next to `openfleet sim --remote-robots`. Headless
benchmarks keep the agent in-process so a run stays deterministic and fast; they
use the same `SimHardware` methods the service wraps.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from openfleet.common.specs import DEFAULT_FLEET, DEFAULT_START
from openfleet.robot.agent import RobotAgent
from openfleet.robot.hwlink import RemoteHardware
from openfleet.vda5050 import messages as vda
from openfleet.world.layout import Layout, default_layout

log = logging.getLogger(__name__)


def _load_perception():
    try:
        from openfleet.vision.perception import Perception

        perception = Perception()
        perception.detect  # noqa: B018
        return perception
    except Exception as exc:
        log.warning("vision unavailable: %s", exc)
        return None


class RobotFleet:
    def __init__(self, agents: dict[str, RobotAgent], hardware: dict[str, RemoteHardware]) -> None:
        self.agents = agents
        self.hardware = hardware

    @classmethod
    def connect(
        cls,
        bus_factory: Callable[[str, tuple[str, Any] | None], Any],
        layout: Layout | None = None,
        fleet: list[tuple[str, str]] | None = None,
        seed: int = 0,
        use_vision: bool = True,
        publish_camera: bool = True,
        sample_timeout: float = 30.0,
    ) -> RobotFleet:
        layout = layout or default_layout()
        fleet = fleet or DEFAULT_FLEET
        start_nodes = [layout.stations[s].node for s in layout.operations.get("robotStarts", DEFAULT_START)]
        perception = _load_perception() if use_vision else None
        agents: dict[str, RobotAgent] = {}
        hardware: dict[str, RemoteHardware] = {}
        for i, (rid, kind) in enumerate(fleet):
            will = (
                vda.topic(rid, "connection"),
                {**vda.HeaderFactory(rid)("connection"), "connectionState": "CONNECTION_BROKEN"},
            )
            bus = bus_factory(rid, will)
            hw = RemoteHardware(bus, rid, kind, use_vision=use_vision)
            hw.wait_for_sample(sample_timeout)
            agents[rid] = RobotAgent(
                rid,
                hw,
                bus,
                layout,
                start_nodes[i % len(start_nodes)],
                perception=perception,
                seed=seed + i,
                use_vision=use_vision,
                publish_camera=publish_camera,
            )
            hardware[rid] = hw
            log.info("%s onboard software connected", rid)
        return cls(agents, hardware)

    def spin(self) -> None:
        """Tick each robot once on the newest hardware sample in its inbox."""
        for rid, agent in self.agents.items():
            hw = self.hardware[rid]
            t = hw.poll()
            if t is None:
                continue
            dt = t - hw.applied_t
            hw.applied_t = t
            if dt > 1e-6:
                agent.tick(t, min(dt, 0.25))

    def run(self, stop: Callable[[], bool] | None = None) -> None:
        while not (stop and stop()):
            self.spin()
            time.sleep(0.005)
