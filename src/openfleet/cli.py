"""`openfleet` command line.

openfleet demo        # broker + simulator + onboard process + fleet manager + dashboard
openfleet broker      # MQTT broker only (amqtt)
openfleet sim         # simulator. --remote-robots leaves the onboard software to `openfleet robots`
openfleet robots      # onboard software, talking to the simulator only through the hardware bus
openfleet fleet       # fleet manager + REST/WebSocket API + dashboard
openfleet headless    # whole system in one process, faster than real time; prints KPIs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
import webbrowser
from typing import Any


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()), format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    for noisy in ("amqtt", "transitions", "uvicorn.access", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_broker(a: argparse.Namespace) -> None:
    from amqtt.broker import Broker

    cfg = {
        "listeners": {"default": {"type": "tcp", "bind": f"{a.host}:{a.mqtt_port}"}},
        "plugins": {"amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}},
    }

    async def run() -> None:
        b = Broker(cfg)
        await b.start()
        logging.getLogger("openfleet").info("MQTT broker listening on %s:%s", a.host, a.mqtt_port)
        while True:
            await asyncio.sleep(3600)

    asyncio.run(run())


LOAD_HELP = (
    "plant load: 1.0 = 30 inbound pallets/h arriving on their own clock, with line and kitting "
    "cycles scaled alike; 0.7 is the nominal load of the full-system benchmark"
)


def cmd_sim(a: argparse.Namespace) -> None:
    from openfleet.sim.plant import PlantConfig
    from openfleet.sim.runner import SimRunner
    from openfleet.vda5050.bus import MqttBus

    def factory(name: str, will):
        return MqttBus(f"sim-{name}", a.host, a.mqtt_port, will=will)

    runner = SimRunner(
        factory,
        seed=a.seed,
        use_vision=not a.no_vision,
        n_humans=a.humans,
        n_forklifts=a.forklifts,
        onboard="remote" if a.remote_robots else "inprocess",
        plant_cfg=PlantConfig(rate_scale=a.load),
    )
    runner.speed = a.speed
    logging.getLogger("openfleet").info("simulation running (speed x%.1f)", a.speed)
    runner.run_realtime()


def cmd_robots(a: argparse.Namespace) -> None:
    from openfleet.robot.process import RobotFleet
    from openfleet.vda5050.bus import MqttBus

    def factory(name: str, will):
        return MqttBus(f"robot-{name}", a.host, a.mqtt_port, will=will)

    fleet = RobotFleet.connect(
        factory, seed=a.seed, use_vision=not a.no_vision, publish_camera=not a.no_vision
    )
    logging.getLogger("openfleet").info("onboard software running for %d robots", len(fleet.agents))
    fleet.run()


def cmd_fleet(a: argparse.Namespace) -> None:
    import uvicorn

    from openfleet.fleet.manager import FleetManager
    from openfleet.fleet.server import create_app
    from openfleet.vda5050.bus import MqttBus
    from openfleet.world.layout import default_layout

    bus = MqttBus("fleet-manager", a.host, a.mqtt_port)
    manager = FleetManager(bus, default_layout(), dispatcher=a.dispatcher)
    app = create_app(manager)
    uvicorn.run(app, host=a.http_host, port=a.http_port, log_level="warning")


def cmd_headless(a: argparse.Namespace) -> None:
    from openfleet.sim.headless import build, run
    from openfleet.sim.plant import PlantConfig

    runner, fm, _ = build(
        dispatcher=a.dispatcher,
        seed=a.seed,
        use_vision=not a.no_vision,
        plant_cfg=PlantConfig(rate_scale=a.load),
    )
    t0 = time.time()
    run(runner, fm, a.duration)
    out = {"simSeconds": a.duration, "wallSeconds": round(time.time() - t0, 1), "kpis": fm.kpis()}
    print(json.dumps(out, indent=2))


def _wait_port(port: int, timeout: float = 30.0) -> bool:
    import socket

    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.2)
    return False


def cmd_demo(a: argparse.Namespace) -> None:
    log = logging.getLogger("openfleet")
    py = [sys.executable, "-m", "openfleet.cli"]
    # Parent --host must be forwarded: the children parse it, and they are separate processes.
    common = ["--host", a.host, "--mqtt-port", str(a.mqtt_port), "--log-level", a.log_level]
    procs: list[subprocess.Popen] = []
    env = dict(os.environ)

    def stop(*_):
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    procs.append(subprocess.Popen([*py, *common, "broker"], env=env))
    core = [procs[-1]]
    if not _wait_port(a.mqtt_port):
        log.error("broker did not start")
        stop()
    procs.append(
        subprocess.Popen(
            [
                *py,
                *common,
                "fleet",
                "--http-host",
                a.http_host,
                "--http-port",
                str(a.http_port),
                "--dispatcher",
                a.dispatcher,
            ],
            env=env,
        )
    )
    core.append(procs[-1])
    sim_args = [
        *py,
        *common,
        "sim",
        "--remote-robots",
        "--speed",
        str(a.speed),
        "--seed",
        str(a.seed),
        "--load",
        str(a.load),
    ]
    robot_args = [*py, *common, "robots", "--seed", str(a.seed)]
    if a.no_vision:
        sim_args.append("--no-vision")
        robot_args.append("--no-vision")
    procs.append(subprocess.Popen(sim_args, env=env))
    core.append(procs[-1])
    procs.append(subprocess.Popen(robot_args, env=env))
    core.append(procs[-1])
    if not _wait_port(a.http_port, 60):
        log.error("fleet manager did not start")
        stop()
    url = f"http://localhost:{a.http_port}"
    print(f"\n  OpenFleetAGV is running → {url}\n  (Ctrl+C to stop)\n", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    while True:
        for p in core:
            if p.poll() is not None:
                log.error("process %s exited with code %s", " ".join(map(str, p.args[-6:])), p.returncode)
                stop()
        time.sleep(1.0)


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Show defaults, and keep the module docstring's line breaks."""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="openfleet", description=__doc__, formatter_class=_HelpFormatter)
    ap.add_argument("--log-level", default=os.environ.get("OPENFLEET_LOG", "info"))
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="MQTT broker bind/connect address (anonymous; do not use a public interface)",
    )
    ap.add_argument("--mqtt-port", type=int, default=int(os.environ.get("OPENFLEET_MQTT_PORT", 1883)))
    ap.add_argument(
        "--layout",
        default=os.environ.get("OPENFLEET_LAYOUT"),
        help="hall layout JSON (default: maps/hall_1.layout.json; e.g. maps/hall_2.layout.json)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def command(name: str, **kwargs: Any) -> argparse.ArgumentParser:
        # Subparsers do not inherit the parent's formatter.
        kwargs.setdefault("formatter_class", _HelpFormatter)
        return sub.add_parser(name, **kwargs)

    command("broker")
    s = command("sim")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--humans", type=int, default=8)
    s.add_argument("--forklifts", type=int, default=2)
    s.add_argument("--no-vision", action="store_true")
    s.add_argument("--load", type=float, default=0.7, help=LOAD_HELP)
    s.add_argument(
        "--remote-robots",
        action="store_true",
        help="do not run onboard software here; wait for `openfleet robots`",
    )
    r = command("robots")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--no-vision", action="store_true")
    f = command("fleet")
    f.add_argument(
        "--http-host",
        default="127.0.0.1",
        help="dashboard and API bind address (no authentication; 0.0.0.0 only on a trusted network)",
    )
    f.add_argument("--http-port", type=int, default=8000)
    f.add_argument("--dispatcher", default="ai", choices=["ai", "baseline"])
    h = command("headless")
    h.add_argument("--duration", type=float, default=600.0)
    h.add_argument("--dispatcher", default="ai", choices=["ai", "baseline"])
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--no-vision", action="store_true")
    h.add_argument("--load", type=float, default=0.7, help=LOAD_HELP)
    d = command("demo")
    d.add_argument(
        "--http-host",
        default="127.0.0.1",
        help="passed through to `fleet --http-host`",
    )
    d.add_argument("--http-port", type=int, default=8000)
    d.add_argument("--speed", type=float, default=1.0)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--dispatcher", default="ai", choices=["ai", "baseline"])
    d.add_argument("--no-vision", action="store_true")
    d.add_argument("--load", type=float, default=0.7, help=LOAD_HELP)
    d.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    if a.layout:  # every process of the demo inherits it (`default_layout()` reads it)
        from pathlib import Path

        os.environ["OPENFLEET_LAYOUT"] = str(Path(a.layout).resolve())
    # common flags may also be given after the sub-command
    _setup_logging(a.log_level)
    {
        "broker": cmd_broker,
        "sim": cmd_sim,
        "robots": cmd_robots,
        "fleet": cmd_fleet,
        "headless": cmd_headless,
        "demo": cmd_demo,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
