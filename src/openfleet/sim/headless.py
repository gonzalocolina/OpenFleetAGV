"""Run the complete system (sim + robots + fleet manager) in one process, faster
than real time, over the deterministic in-process bus. Used by tests and by the
full-system benchmark scripts."""

from __future__ import annotations

from openfleet.fleet.manager import FleetManager
from openfleet.sim.plant import PlantConfig
from openfleet.sim.runner import SimRunner
from openfleet.vda5050.bus import InProcessBus


def build(
    dispatcher: str = "ai",
    seed: int = 0,
    use_vision: bool = False,
    n_humans: int = 8,
    n_forklifts: int = 2,
    plant_cfg: PlantConfig | None = None,
    fleet: list[tuple[str, str]] | None = None,
    initial_soc: dict[str, float] | None = None,
) -> tuple[SimRunner, FleetManager, InProcessBus]:
    bus = InProcessBus()
    runner = SimRunner(
        lambda name, will: bus.client(name, will),
        seed=seed,
        use_vision=use_vision,
        n_humans=n_humans,
        n_forklifts=n_forklifts,
        plant_cfg=plant_cfg,
        fleet=fleet,
        initial_soc=initial_soc,
        publish_camera=False,
    )
    fm = FleetManager(bus.client("fleet"), runner.layout, dispatcher)
    return runner, fm, bus


def run(
    runner: SimRunner,
    fm: FleetManager,
    duration: float,
    dt: float = 0.05,
    fleet_period: float = 0.1,
    callback=None,
) -> None:
    steps = int(round(duration / dt))
    every = max(1, int(round(fleet_period / dt)))
    for k in range(steps):
        runner.step(dt)
        if k % every == 0:
            fm.tick(runner.world.t)
        if callback is not None:
            callback(k)
