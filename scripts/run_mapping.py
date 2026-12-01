#!/usr/bin/env python
"""Commissioning mapping run: drive the hall, run SLAM online, save the map.

    uv run python scripts/run_mapping.py [--seed 1]

Writes `maps/hall_1.pgm` + `.yaml` (ROS map_server format) and `docs/img/slam_map.png`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from openfleet.robot.slam.map_io import map_to_png, save_map  # noqa: E402
from openfleet.robot.slam.mapping_run import run_mapping  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--humans", type=int, default=8)
    parser.add_argument("--forklifts", type=int, default=2)
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=ROOT / "maps" / "hall_1")
    parser.add_argument("--png", type=Path, default=ROOT / "docs" / "img" / "slam_map.png")
    args = parser.parse_args()

    run = run_mapping(seed=args.seed, n_humans=args.humans, n_forklifts=args.forklifts, progress=True)
    grid = run.slam.render_map(args.resolution)
    pgm, meta = save_map(grid, args.out)
    trajectory = run.slam.trajectory()
    map_to_png(grid, args.png, [(trajectory, (214, 39, 40))])

    error = np.hypot(*(trajectory[:, :2] - run.truth[:, :2]).T)
    print(
        f"drove {run.distance:.0f} m in {run.sim_duration:.0f} s sim ({run.wall_time:.0f} s wall), "
        f"lanes {run.lanes_covered}/{run.lanes_total}\n"
        f"keyframes {len(run.slam.keyframes)}, loop closures {len(run.slam.loop_closures)}, "
        f"position RMSE vs ground truth (unaligned) {100 * np.sqrt(np.mean(error**2)):.1f} cm\n"
        f"map {grid.shape[1]} x {grid.shape[0]} cells -> {pgm}, {meta}\n"
        f"overlay -> {args.png}"
    )


if __name__ == "__main__":
    main()
