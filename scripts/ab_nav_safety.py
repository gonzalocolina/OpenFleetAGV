"""A/B of two navigation/safety options on paired seeds of the full system.

* corridor: what the path follower checks for obstacles ahead, `heading` (the straight band
  along the robot's heading, the default) or `path` (the band the footprint sweeps along the
  commanded arc, then along the path; `NavConfig.corridor`).
* clearance: whether anything not on the map within 0.5 m beside the body caps the speed at the
  warning speed (`SafetyConfig.side_clearance`, on by default).

Variants are named `<corridor>` or `<corridor>+clearance`. Each run is its own process, so a
variant's settings never leak into another run.

    uv run python scripts/ab_nav_safety.py --variants heading heading+clearance path path+clearance \\
        --seeds 0-7 --out results/nav_safety_ab.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _configure(variant: str) -> None:
    from openfleet.robot.navigation import PathFollower
    from openfleet.robot.safety import SafetyScanner

    corridor, _, extra = variant.partition("+")
    clearance = 0.5 if extra == "clearance" else 0.0
    follower_init, scanner_init = PathFollower.__init__, SafetyScanner.__init__

    def follower(self, *a, **k):
        follower_init(self, *a, **k)
        self.cfg.corridor = corridor

    def scanner(self, *a, **k):
        scanner_init(self, *a, **k)
        self.cfg.side_clearance = clearance

    PathFollower.__init__, SafetyScanner.__init__ = follower, scanner


def job(j: dict) -> dict:
    import bench_fullsim

    variant = j.pop("variant")
    _configure(variant)
    row = bench_fullsim.one_run(j)
    row["mode"] = variant  # summarize() pairs configurations by "mode"
    return row


def main() -> None:
    import bench_fullsim

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", nargs="+", default=["heading", "heading+clearance"])
    ap.add_argument("--seeds", nargs="+", default=["0-7"])
    ap.add_argument("--duration", type=float, default=3600.0)
    ap.add_argument("--rate", type=float, default=0.7)
    ap.add_argument("--dispatcher", default="baseline")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "results" / "nav_safety_ab.json"))
    a = ap.parse_args()
    jobs = [
        {
            "variant": v,
            "mode": a.dispatcher,
            "traffic": "timed",
            "seed": s,
            "rate": a.rate,
            "duration": a.duration,
            "vision": False,
            "inbound": "open",
            "network": None,
        }
        for s in bench_fullsim.parse_seeds(a.seeds)
        for v in a.variants
    ]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        rows = list(ex.map(job, jobs))
    out = {
        "duration_s": a.duration,
        "rate": a.rate,
        "dispatcher": a.dispatcher,
        "vision": False,
        "summary": bench_fullsim.summarize(rows),
        "runs": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=1))
    for c in out["summary"]["configs"]:
        m = {k: v["mean"] for k, v in c["metrics"].items()}
        print(
            f"{c['mode']:>18}  {m['deliveriesPerHour']:5.1f}/h  stuck {m['stuckSeconds']:5.0f} s"
            f"  longest {m['longestStuck']:4.0f} s  stalls>5min {c['runsWithStallOver5min']}"
            f"  s/h within 0.5 m above 0.3 m/s {c['fast_near_human_s_per_h']}"
        )


if __name__ == "__main__":
    main()
