"""Full-system benchmark: the complete stack (physics, lidar MCL localisation, vision
docking, safety fields, VDA 5050 traffic control, plant demand) for a simulated shift,
comparing the baseline heuristic dispatcher with the AI dispatcher on identical seeds.

Also reports safety (minimum robot–person distance while moving, contacts,
protective stops), localisation error vs ground truth and docking success.

    uv run python scripts/bench_fullsim.py --duration 3600 --seeds 0 1 2 --workers 6
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def one_run(args: tuple[str, int, float, bool, float]) -> dict:
    mode, seed, duration, vision, rate_scale = args
    from openfleet.sim.headless import build, run
    from openfleet.sim.plant import PlantConfig
    from openfleet.sim.world import _point_in_poly_dist

    runner, fm, _ = build(
        dispatcher=mode, seed=seed, use_vision=vision, plant_cfg=PlantConfig(rate_scale=rate_scale)
    )
    w = runner.world
    loc_err: list[float] = []
    min_h = [math.inf]
    close_passes = [0]

    def cb(k: int) -> None:
        if k % 10:
            return
        for rid, a in runner.agents.items():
            r = w.robots[rid]
            loc_err.append(math.hypot(r.pose.x - a.pose.x, r.pose.y - a.pose.y))
            if abs(r.v) > 0.05:
                fp = r.footprint()
                for h in w.humans:
                    if math.hypot(h.x - r.pose.x, h.y - r.pose.y) < 4.0:
                        d = _point_in_poly_dist(fp, h.x, h.y) - 0.25
                        min_h[0] = min(min_h[0], d)
                        if d < 0.3:
                            close_passes[0] += 1

    t0 = time.time()
    run(runner, fm, duration, callback=cb)
    k = fm.kpis()
    docks = [e for a in runner.agents.values() for e in a.dock_log]
    picks = [e for e in w.events if e.kind in ("pick", "pick_failed", "fork_impact")]
    return {
        "mode": mode,
        "seed": seed,
        "duration": duration,
        "vision": vision,
        "wall_s": round(time.time() - t0, 1),
        "kpis": k,
        "safety": {
            "collisions_moving": w.collisions,
            "fork_impacts": w.fork_impacts,
            "human_contacts": w.human_contacts,
            "min_human_clearance_m": round(min_h[0], 3) if math.isfinite(min_h[0]) else None,
            "protective_stops": k["protectiveStops"],
        },
        "localization": {
            "mean_m": round(float(np.mean(loc_err)), 4),
            "p95_m": round(float(np.percentile(loc_err, 95)), 4),
            "max_m": round(float(np.max(loc_err)), 3),
        },
        "docking": {
            "attempts": len(docks),
            "success": sum(d["ok"] for d in docks),
            "vision_used": sum(bool(d.get("vision")) for d in docks),
            "pick_events": sum(e.kind == "pick" for e in picks),
            "fork_impacts": sum(e.kind == "fork_impact" for e in picks),
        },
        "plant": {"requests": runner.plant.requests, "consumed": runner.plant.consumed},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", default=["baseline", "ai"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rate-scale", type=float, default=1.0)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "fullsim_benchmark.json"))
    a = ap.parse_args()
    jobs = [(m, s, a.duration, not a.no_vision, a.rate_scale) for s in a.seeds for m in a.modes]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one_run, jobs))
    summary = {}
    for m in a.modes:
        sel = [r for r in rows if r["mode"] == m]
        summary[m] = {
            key: round(float(np.mean([r["kpis"][key] for r in sel])), 3)
            for key in (
                "completed",
                "throughputPerHour",
                "meanLeadTime",
                "p95LeadTime",
                "emptyTravelRatio",
                "utilization",
            )
        }
        summary[m]["collisions_moving"] = sum(r["safety"]["collisions_moving"] for r in sel)
        summary[m]["human_contacts"] = sum(r["safety"]["human_contacts"] for r in sel)
        mins = [
            r["safety"]["min_human_clearance_m"]
            for r in sel
            if r["safety"]["min_human_clearance_m"] is not None
        ]
        summary[m]["min_human_clearance_m"] = min(mins) if mins else None
        summary[m]["loc_error_mean_m"] = round(float(np.mean([r["localization"]["mean_m"] for r in sel])), 4)
        summary[m]["loc_error_p95_m"] = round(float(np.mean([r["localization"]["p95_m"] for r in sel])), 4)
        att = sum(r["docking"]["attempts"] for r in sel)
        summary[m]["docking_success_rate"] = (
            round(sum(r["docking"]["success"] for r in sel) / att, 3) if att else None
        )
    out = {
        "duration_s": a.duration,
        "seeds": a.seeds,
        "vision": not a.no_vision,
        "rate_scale": a.rate_scale,
        "summary": summary,
        "runs": rows,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
