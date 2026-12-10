"""Full-system benchmark: the complete stack (physics, lidar MCL localisation, vision
docking, safety fields, VDA 5050 traffic control, plant demand) for simulated hours,
comparing dispatchers (and optionally traffic-control variants) on paired seeds.

What it measures, and why:

* **Open-loop demand.** Trucks arrive on their own Poisson clock and queue at the gate
  when the docks are full (`PlantConfig(inbound="open")`). A fleet that falls behind or
  stalls builds a backlog instead of silently suppressing demand.
* **Stalls are visible.** Lead time is reported both over completed orders and
  *including* orders still open at the end (their age so far), together with the
  oldest open order, the longest gap without a delivery, the time robots spent stuck
  with a job (`StallMonitor`), and the inbound backlog. Every stuck episode is
  diagnosed from ground truth (what was around the robot) so the causes can be counted.
* **Paired seeds and confidence intervals.** Every configuration runs on the same
  seeds; the summary gives the mean with a 95 % t-interval per configuration and the
  mean paired difference with a 95 % bootstrap interval.

    uv run python scripts/bench_fullsim.py --seeds 0-15 --workers 6                # load 0.7
    uv run python scripts/bench_fullsim.py --seeds 0-15 --configs baseline:timed ai:timed baseline:legacy
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

FAST = 0.3  # m/s: the warning speed; passes closer than 0.5 m above it (not behind the robot) are counted


def fleet_from_spec(spec: str) -> list[tuple[str, str]]:
    """'4+2' -> four pallet robots and two cart robots (the default fleet is 4+2)."""
    n_pallet, n_cart = (int(x) for x in spec.split("+"))
    return [(f"AMR-{i + 1:02d}", "pallet") for i in range(n_pallet)] + [
        (f"CRT-{i + 1:02d}", "cart") for i in range(n_cart)
    ]


TRAFFIC = {
    # name: (routing, atomic critical sections)
    "timed": ("timed", True),
    "legacy": ("shortest", False),  # traffic control before the time-aware / atomic-section changes
}

METRICS = (
    ("deliveriesPerHour", "Deliveries / h", 1),
    ("meanLeadTime", "Mean lead time, completed (s)", -1),
    ("p95LeadTime", "p95 lead time, completed (s)", -1),
    ("meanLeadTimeInclOpen", "Mean lead time incl. open (s)", -1),
    ("p95LeadTimeInclOpen", "p95 lead time incl. open (s)", -1),
    ("oldestOpen", "Oldest open order at end (s)", -1),
    ("inboundBacklog", "Inbound pallets waiting at end", -1),
    ("inboundWaitP95", "p95 truck-to-pickup wait (s)", -1),
    ("stuckSeconds", "Robot-seconds stuck with a job", -1),
    ("longestStuck", "Longest single stall (s)", -1),
    ("longestNoDelivery", "Longest gap without a delivery (s)", -1),
)


def _diagnose(runner, fm, serial: str) -> dict:
    """Ground-truth context of a robot that has just been flagged as stuck."""
    w = runner.world
    r = w.robots[serial]
    a = runner.agents[serial]
    tr = fm.traffic.routes.get(serial)
    humans = [h for h in w.humans if math.hypot(h.x - r.pose.x, h.y - r.pose.y) < r.radius + 1.0]
    robots = [
        o.id
        for o in w.robots.values()
        if o.id != serial and math.hypot(o.pose.x - r.pose.x, o.pose.y - r.pose.y) < 4.0
    ]
    if a.mode == "DOCKING":
        cause = "docking blocked" if a.safety.state == "protective" else "docking"
    elif tr is not None and tr.waiting_for and tr.released <= tr.progress:
        cause = "waiting for a robot"
    elif a.safety.state == "protective" and humans:
        cause = "person in protective field"
    elif a.safety.state == "protective":
        cause = "object in protective field"
    elif a.mode == "MOVING" and a.follower.obstacle_dist < 1.2:
        # not a safety stop: the path follower will not drive into something in its corridor
        cause = "robot in driving corridor" if robots else "object in driving corridor"
    else:
        cause = "other"
    return {
        "t": round(w.t, 1),
        "robot": serial,
        "cause": cause,
        "mode": a.mode,
        "safety": a.safety.state,
        "waitingFor": tr.waiting_for if tr else None,
        "lastNode": a.last_node_id,
        "humansNear": len(humans),
        "robotsNear": robots,
        "docking": a.docking.phase if a.docking else None,
        "obstacleAhead": round(a.follower.obstacle_dist, 2)
        if math.isfinite(a.follower.obstacle_dist)
        else None,
    }


def one_run(job: dict) -> dict:
    from openfleet.sim.headless import build, run
    from openfleet.sim.plant import PlantConfig
    from openfleet.sim.world import _point_in_poly_dist
    from openfleet.vda5050.bus import NetworkModel
    from openfleet.world.layout import load_layout

    routing, atomic = TRAFFIC[job["traffic"]]
    net = NetworkModel(**job["network"], seed=job["seed"]) if job["network"] else None
    runner, fm, bus = build(
        dispatcher=job["mode"],
        layout=load_layout(Path(job["layout"])) if job.get("layout") else None,
        fleet=fleet_from_spec(job["fleet"]) if job.get("fleet") else None,
        seed=job["seed"],
        use_vision=job["vision"],
        plant_cfg=PlantConfig(rate_scale=job["rate"], inbound=job["inbound"]),
        network=net,
        routing=routing,
        atomic_sections=atomic,
    )
    w = runner.world
    loc_err: list[float] = []
    min_h = [math.inf]
    min_h_fast = [math.inf]  # closest pass while faster than the warning speed
    fast_near = [0.0]  # robot-seconds faster than the warning speed within 0.5 m of a person
    stalls: list[dict] = []
    flagged: set[str] = set()
    contacts: list[dict] = []
    seen_events = [0]

    def cb(k: int) -> None:
        # every collision while moving, with the robot's own view at that instant
        for e in w.events[seen_events[0] :]:
            if e.kind in ("collision", "human_contact"):
                a = runner.agents[e.robot]
                contacts.append(
                    {
                        "t": round(e.t, 1),
                        "robot": e.robot,
                        "kind": e.kind,
                        "other": e.other,
                        "detail": e.detail,
                        "mode": a.mode,
                        "safety": a.safety.state,
                        "lastNode": a.last_node_id,
                        "docking": a.docking.phase if a.docking else None,
                    }
                )
        seen_events[0] = len(w.events)
        if k % 10:
            return
        for rid, a in runner.agents.items():
            r = w.robots[rid]
            loc_err.append(math.hypot(r.pose.x - a.pose.x, r.pose.y - a.pose.y))
            if abs(r.v) > 0.05:
                fp = r.footprint()
                near = False
                for h in w.humans:
                    if math.hypot(h.x - r.pose.x, h.y - r.pose.y) < 4.0:
                        d = _point_in_poly_dist(fp, h.x, h.y) - 0.25
                        min_h[0] = min(min_h[0], d)
                        # people that cross right behind a robot driving away from them are not
                        # passes it could have slowed down for
                        lon = (h.x - r.pose.x) * math.cos(r.pose.theta) + (h.y - r.pose.y) * math.sin(
                            r.pose.theta
                        )
                        if abs(r.v) > FAST and lon * math.copysign(1.0, r.v) > -r.spec.length / 2:
                            min_h_fast[0] = min(min_h_fast[0], d)
                            near = near or d < 0.5
                if near:
                    fast_near[0] += 10 * 0.05
        if k % 20 == 0:
            for serial, s in fm.stalls.robots.items():
                if s.stuck and serial not in flagged:
                    flagged.add(serial)
                    stalls.append(_diagnose(runner, fm, serial))
                elif not s.stuck:
                    flagged.discard(serial)

    t0 = time.time()
    run(runner, fm, job["duration"], callback=cb)
    k = fm.kpis()
    docks = [e for a in runner.agents.values() for e in a.dock_log]
    backlog = runner.plant.inbound_backlog(w.t)
    for s in stalls:  # how long each diagnosed episode lasted
        ends = [
            d
            for (t0_, rid, d) in fm.stalls.log
            if rid == s["robot"] and abs(t0_ - (s["t"] - fm.stalls.threshold)) < 2.0
        ]
        s["duration"] = ends[0] if ends else round(w.t - (s["t"] - fm.stalls.threshold), 1)
    waits = backlog["waits"] + backlog["waitingAges"]  # waiting pallets count with their age so far
    return {
        **{key: job[key] for key in ("mode", "traffic", "seed", "rate", "duration", "vision", "inbound")},
        "wall_s": round(time.time() - t0, 1),
        "kpis": k,
        "metrics": {
            "deliveriesPerHour": k["completed"] * 3600.0 / job["duration"],
            "meanLeadTime": k["meanLeadTime"],
            "p95LeadTime": k["p95LeadTime"],
            "meanLeadTimeInclOpen": k["meanLeadTimeInclOpen"],
            "p95LeadTimeInclOpen": k["p95LeadTimeInclOpen"],
            "oldestOpen": k["oldestOpen"],
            "inboundBacklog": backlog["onTrucks"] + backlog["onDocks"],
            "inboundWaitP95": float(np.percentile(waits, 95)) if waits else 0.0,
            "stuckSeconds": k["stuckSeconds"],
            "longestStuck": k["longestStuck"],
            "longestNoDelivery": k["longestNoDelivery"],
        },
        "safety": {
            "collisions_moving": w.collisions,
            "fork_impacts": w.fork_impacts,
            "human_contacts": w.human_contacts,
            "min_human_clearance_m": round(min_h[0], 3) if math.isfinite(min_h[0]) else None,
            "min_human_clearance_fast_m": round(min_h_fast[0], 3) if math.isfinite(min_h_fast[0]) else None,
            "fast_near_human_s": round(fast_near[0], 1),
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
        },
        "plant": {
            "requests": runner.plant.requests,
            "consumed": runner.plant.consumed,
            "lineStarvedSeconds": round(runner.plant.line_starved_s, 1),
            "inbound": {k_: v for k_, v in backlog.items() if k_ not in ("waits", "waitingAges")},
        },
        "network": {"lost": bus.lost, "orderResends": k["orderResends"]},
        "stalls": stalls,
        "contacts": contacts,
    }


# ---------------------------------------------------------------------------- statistics
def t_interval(x: list[float]) -> tuple[float, float, float]:
    """Mean and 95 % t-interval."""
    from scipy import stats

    a = np.asarray(x, float)
    m = float(a.mean())
    if len(a) < 2:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a)))
    return m, m - h, m + h


def bootstrap_mean(x: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95 % percentile-bootstrap interval (paired differences are skewed by stalls)."""
    a = np.asarray(x, float)
    if len(a) < 2:
        m = float(a.mean())
        return m, m, m
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), (n, len(a)))].mean(axis=1)
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict]) -> dict:
    # the reference configuration first (baseline dispatcher, legacy traffic), so that every paired
    # difference reads "variant - reference"
    configs = sorted(
        {(r["mode"], r["traffic"], r["rate"]) for r in rows},
        key=lambda c: (c[0] != "baseline", c[0], c[1] != "legacy", c[1], c[2]),
    )
    out: dict = {"configs": [], "paired": []}
    for mode, traffic, rate in configs:
        sel = [r for r in rows if (r["mode"], r["traffic"], r["rate"]) == (mode, traffic, rate)]
        c = {"mode": mode, "traffic": traffic, "rate": rate, "n": len(sel), "metrics": {}}
        for key, _, _ in METRICS:
            m, lo, hi = t_interval([r["metrics"][key] for r in sel])
            c["metrics"][key] = {"mean": round(m, 2), "lo": round(lo, 2), "hi": round(hi, 2)}
        c["runsWithStallOver5min"] = sum(r["metrics"]["longestStuck"] >= 300 for r in sel)
        c["stuckEpisodes"] = sum(r["kpis"]["stuckEpisodes"] for r in sel)
        causes: dict[str, int] = {}
        for r in sel:
            for s in r["stalls"]:
                causes[s["cause"]] = causes.get(s["cause"], 0) + 1
        c["stallCauses"] = dict(sorted(causes.items(), key=lambda kv: -kv[1]))
        c["collisions_moving"] = sum(r["safety"]["collisions_moving"] for r in sel)
        c["human_contacts"] = sum(r["safety"]["human_contacts"] for r in sel)
        mins = [
            r["safety"]["min_human_clearance_m"]
            for r in sel
            if r["safety"]["min_human_clearance_m"] is not None
        ]
        c["min_human_clearance_m"] = min(mins) if mins else None
        fast = [
            r["safety"].get("min_human_clearance_fast_m")
            for r in sel
            if r["safety"].get("min_human_clearance_fast_m") is not None
        ]
        c["min_human_clearance_fast_m"] = min(fast) if fast else None
        c["fast_near_human_s_per_h"] = round(
            sum(r["safety"].get("fast_near_human_s", 0.0) for r in sel)
            * 3600.0
            / max(sum(r["duration"] for r in sel), 1.0),
            1,
        )
        att = sum(r["docking"]["attempts"] for r in sel)
        c["docking"] = {"attempts": att, "success": sum(r["docking"]["success"] for r in sel)}
        c["loc_error_mean_m"] = round(float(np.mean([r["localization"]["mean_m"] for r in sel])), 4)
        c["loc_error_p95_m"] = round(float(np.mean([r["localization"]["p95_m"] for r in sel])), 4)
        out["configs"].append(c)
    # paired differences: every pair of configurations that differ in exactly one factor
    for i, a in enumerate(configs):
        for b in configs[i + 1 :]:
            if sum(x != y for x, y in zip(a, b, strict=True)) != 1:
                continue
            ra = {r["seed"]: r for r in rows if (r["mode"], r["traffic"], r["rate"]) == a}
            rb = {r["seed"]: r for r in rows if (r["mode"], r["traffic"], r["rate"]) == b}
            seeds = sorted(set(ra) & set(rb))
            if len(seeds) < 2:
                continue
            p = {
                "a": dict(zip(("mode", "traffic", "rate"), a, strict=True)),
                "b": dict(zip(("mode", "traffic", "rate"), b, strict=True)),
                "n": len(seeds),
                "diff": {},
            }
            for key, _, _ in METRICS:
                m, lo, hi = bootstrap_mean([rb[s]["metrics"][key] - ra[s]["metrics"][key] for s in seeds])
                p["diff"][key] = {"mean": round(m, 2), "lo": round(lo, 2), "hi": round(hi, 2)}
            out["paired"].append(p)
    return out


def parse_seeds(spec: list[str]) -> list[int]:
    seeds: list[int] = []
    for s in spec:
        if "-" in s:
            a, b = s.split("-")
            seeds += list(range(int(a), int(b) + 1))
        else:
            seeds.append(int(s))
    return seeds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--seeds", nargs="+", default=["0-15"], help="e.g. 0-15 or 0 1 2")
    ap.add_argument("--modes", nargs="+", default=["baseline", "ai"])
    ap.add_argument("--traffic", nargs="+", default=["timed"], choices=list(TRAFFIC))
    ap.add_argument(
        "--configs",
        nargs="+",
        help="explicit dispatcher:traffic pairs (e.g. baseline:timed ai:timed baseline:legacy) instead of "
        "the cross product of --modes and --traffic",
    )
    ap.add_argument(
        "--rate-scales", type=float, nargs="+", default=[0.7], help="load (1.0 = 30 inbound pallets / h)"
    )
    ap.add_argument("--inbound", default="open", choices=["open", "closed"])
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--latency", type=float, default=0.0)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--loss", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--fleet", default=None, help="pallet+cart robots, e.g. 3+1 (default: the 4+2 demo fleet)"
    )
    ap.add_argument("--layout", default=None, help="layout JSON (default: maps/hall_1.layout.json)")
    ap.add_argument("--out", default=str(ROOT / "results" / "fullsim_benchmark.json"))
    ap.add_argument(
        "--merge", nargs="+", help="combine the runs of earlier result files into --out (no new runs)"
    )
    a = ap.parse_args()
    if a.merge:
        parts = [json.loads(Path(f).read_text()) for f in a.merge]
        rows = [r for d in parts for r in d["runs"]]
        out = {k: parts[0][k] for k in ("duration_s", "vision", "inbound", "network")}
        out["seeds"] = sorted({r["seed"] for r in rows})
        out["summary"] = summarize(rows)
        out["runs"] = rows
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"merged {len(rows)} runs into {a.out}")
        return
    seeds = parse_seeds(a.seeds)
    network = (
        {"latency": a.latency, "jitter": a.jitter, "loss": a.loss}
        if (a.latency or a.jitter or a.loss)
        else None
    )
    pairs = (
        [tuple(c.split(":")) for c in a.configs]
        if a.configs
        else [(m, tr) for tr in a.traffic for m in a.modes]
    )
    jobs = [
        {
            "mode": m,
            "traffic": tr,
            "seed": s,
            "rate": rate,
            "duration": a.duration,
            "vision": not a.no_vision,
            "inbound": a.inbound,
            "network": network,
            "fleet": a.fleet,
            "layout": a.layout,
        }
        for rate in a.rate_scales
        for s in seeds
        for m, tr in pairs
    ]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for row in ex.map(one_run, jobs):
            rows.append(row)
            m = row["metrics"]
            print(
                f"[{time.time() - t0:6.0f}s] {row['mode']:>8} {row['traffic']:>6} rate={row['rate']} seed={row['seed']:>2}"
                f"  {m['deliveriesPerHour']:5.1f}/h  lead {m['meanLeadTime']:5.0f}s  incl.open {m['meanLeadTimeInclOpen']:5.0f}s"
                f"  stuck {m['stuckSeconds']:6.0f}s  backlog {m['inboundBacklog']}",
                flush=True,
            )
    out = {
        "duration_s": a.duration,
        "seeds": seeds,
        "vision": not a.no_vision,
        "inbound": a.inbound,
        "network": network,
        "fleet": a.fleet or "4+2",
        "layout": a.layout or "maps/hall_1.layout.json",
        "summary": summarize(rows),
        "runs": rows,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for c in out["summary"]["configs"]:
        print(c["mode"], c["traffic"], c["rate"], json.dumps({k: v["mean"] for k, v in c["metrics"].items()}))
        print("   stalls>5min:", c["runsWithStallOver5min"], "causes:", c["stallCauses"])
        print(
            "   contacts:",
            c["human_contacts"],
            "/",
            c["collisions_moving"],
            " closest pass:",
            c["min_human_clearance_m"],
            " closest above 0.3 m/s:",
            c["min_human_clearance_fast_m"],
            " s/h within 0.5 m above 0.3 m/s:",
            c["fast_near_human_s_per_h"],
        )


if __name__ == "__main__":
    main()
