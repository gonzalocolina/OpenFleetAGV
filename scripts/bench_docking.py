"""Docking benchmark (ablation): blind (nominal station pose), lidar only (pallet face or cart legs), camera only and
camera + lidar, for pallet and cart pick-up.

Each trial: a load is placed at a station with realistic manual-placement error
(σ = 6 cm, 3°), a robot starts at the station's pre-dock node with a small
localisation error, receives a VDA 5050 order with a `pick` action and docks.
Success = the physics accepts the lift (fork/under-ride alignment within
tolerance) without any fork impact.

    uv run python scripts/bench_docking.py --trials 30
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.robot.agent import RobotAgent
from openfleet.robot.hardware import SimHardware
from openfleet.sim.runner import load_perception
from openfleet.sim.world import World
from openfleet.vda5050 import messages as vda
from openfleet.vda5050.bus import InProcessBus
from openfleet.world.layout import default_layout

ROOT = Path(__file__).resolve().parents[1]
STATIONS = {"pallet": ["DOCK_1", "DOCK_3", "STORE_2", "STORE_4"], "cart": ["KIT_1", "KIT_2", "SUP_1"]}


def trial(layout, perception, kind: str, station: str, seed: int, mode: str) -> dict:
    use_vision, use_lidar = mode in ("camera", "camera+lidar"), mode in ("lidar", "camera+lidar")
    rng = np.random.default_rng(seed)
    rid = "AMR-01" if kind == "pallet" else "CRT-01"
    st = layout.stations[station]
    world = World(layout, [(rid, kind)], seed=seed, n_humans=0, n_forklifts=0, start_nodes=[st.node])
    node_pose = layout.station_node_pose(station)
    r = world.robots[rid]
    # robot stands at the pre-dock node with the usual small localisation/positioning error
    r.pose = Pose2D(
        node_pose.x + rng.normal(0, 0.03),
        node_pose.y + rng.normal(0, 0.03),
        node_pose.theta + rng.normal(0, math.radians(1.5)),
    )
    r.odom = r.pose
    load = world.spawn_load(station, kind)
    bus = InProcessBus()
    agent = RobotAgent(
        rid,
        SimHardware(world, rid),
        bus.client(rid),
        layout,
        st.node,
        perception=perception,
        seed=seed,
        use_vision=use_vision,
        publish_camera=False,
        use_lidar_docking=use_lidar,
    )
    agent._reset_localization(Pose2D(node_pose.x, node_pose.y, node_pose.theta))
    fleet = bus.client("fleet")
    lx, ly, lth = st.load_pose
    pick = vda.action(
        "pick",
        "a1",
        "HARD",
        {"loadType": kind, "stationId": station, "loadPose": {"x": lx, "y": ly, "theta": lth}},
    )
    n = vda.node(st.node, 0, True, node_pose.x, node_pose.y, layout.map_id, node_pose.theta, [pick])
    fleet.publish(vda.topic(rid, "order"), vda.order(vda.HeaderFactory(rid)("order"), "o1", 0, [n], []))
    t0 = time.perf_counter()
    dt = 0.05
    for _ in range(int(90 / dt)):
        world.step(dt)
        agent.tick(world.t, dt)
        if (
            agent.order
            and all(a.status in ("FINISHED", "FAILED") for a in agent.order.actions)
            and agent.docking is None
        ):
            break
    picks = [e for e in world.events if e.kind in ("pick", "pick_failed", "fork_impact")]
    ok = r.load_id == load.id and not any(e.kind == "fork_impact" for e in world.events)
    lat_mm = yaw_deg = None
    for e in world.events:
        if e.kind == "pick":  # "lateral 17 mm, yaw 2.9 deg" measured by the physics at lift time
            parts = e.detail.replace(",", "").split()
            lat_mm, yaw_deg = float(parts[1]), float(parts[4])
    log = agent.dock_log[-1] if agent.dock_log else {}
    return {
        "station": station,
        "kind": kind,
        "mode": mode,
        "seed": seed,
        "success": bool(ok),
        "visionUsed": bool(log.get("vision", False)),
        "measurements": log.get("n", 0),
        "lateral_mm": lat_mm if ok else None,
        "yaw_deg": yaw_deg if ok else None,
        "duration_s": round(world.t, 1),
        "wall_s": round(time.perf_counter() - t0, 2),
        "events": [f"{e.kind}: {e.detail}" for e in picks][-2:],
    }


MODES = {
    "pallet": ["blind", "lidar", "camera", "camera+lidar"],
    "cart": ["blind", "lidar", "camera", "camera+lidar"],
}


def summarise(rows: list[dict]) -> dict:
    out = {}
    for kind, modes in MODES.items():
        for mode in modes:
            sel = [r for r in rows if r["kind"] == kind and r["mode"] == mode]
            if not sel:
                continue
            succ = [r for r in sel if r["success"]]
            lat = [r["lateral_mm"] for r in succ]
            yaw = [r["yaw_deg"] for r in succ]
            out[f"{kind}/{mode}"] = {
                "trials": len(sel),
                "success_rate": round(len(succ) / len(sel), 3),
                "lateral_error_mm_median": round(float(np.median(lat)), 1) if lat else None,
                "lateral_error_mm_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
                "yaw_error_deg_median": round(float(np.median(yaw)), 2) if yaw else None,
                "mean_duration_s": round(float(np.mean([r["duration_s"] for r in sel])), 1),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30, help="trials per (load kind, condition)")
    ap.add_argument("--out", default=str(ROOT / "results" / "docking_benchmark.json"))
    a = ap.parse_args()
    layout = default_layout()
    perception = load_perception()
    if perception is None:
        raise SystemExit("vision model not available (models/vision/detector.onnx)")
    rows = []
    for kind, stations in STATIONS.items():
        for i in range(a.trials):
            st = stations[i % len(stations)]
            for mode in MODES[kind]:
                r = trial(layout, perception, kind, st, seed=1000 + i, mode=mode)
                rows.append(r)
                print(
                    f"{kind:6s} {st:8s} {mode:13s} ok={r['success']!s:5s} lat={r['lateral_mm']} yaw={r['yaw_deg']} {r['events']}",
                    flush=True,
                )
    res = {
        "trials_per_condition": a.trials,
        "placement_noise": {"xy_sigma_m": 0.06, "yaw_sigma_deg": 3.0},
        "summary": summarise(rows),
        "rows": rows,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
