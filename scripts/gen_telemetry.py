#!/usr/bin/env python
"""Generate synthetic robot telemetry (1 Hz) into data/telemetry/robot_XXXX.npz.

    uv run python scripts/gen_telemetry.py            # 240 robots x 48 h of operation
    uv run python scripts/gen_telemetry.py --robots 40 --hours 12

Even robot ids are pallet AMRs, odd ids are carts. Fully determined by --seed.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openfleet.predict import dataset as D
from openfleet.predict.health_sim import TELEMETRY_CHANNELS

ROOT = Path(__file__).resolve().parents[1]


def _one(job: tuple[int, int, float, str]) -> tuple[int, int, int]:
    robot_id, seed, hours, out = job
    kind = "pallet" if robot_id % 2 == 0 else "cart"
    trace = D.simulate_robot(kind, seed * 100_000 + robot_id, hours)
    np.savez(Path(out) / f"robot_{robot_id:04d}.npz", kind=kind, robot_id=robot_id, **trace)
    return robot_id, len(trace["raw"]), int(trace["segment"][-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robots", type=int, default=240)
    ap.add_argument("--hours", type=float, default=48.0, help="operating hours per robot")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "telemetry")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("robot_*.npz"):
        old.unlink()
    start = time.time()
    jobs = [(i, args.seed, args.hours, str(args.out)) for i in range(args.robots)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_one, jobs))
    rows = sum(r[1] for r in results)
    failures = sum(r[2] for r in results)
    meta = {
        "robots": args.robots,
        "hours_per_robot": args.hours,
        "seed": args.seed,
        "rows": rows,
        "failures": failures,
        "mean_onset_s": D.GEN_MEAN_ONSET_S,
        "ttf_range_s": D.GEN_TTF_RANGE_S,
        "channels": TELEMETRY_CHANNELS,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"{args.robots} robots, {rows:,} rows, {failures} failures in {time.time() - start:.0f} s -> {args.out}"
    )


if __name__ == "__main__":
    main()
