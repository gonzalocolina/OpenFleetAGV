#!/usr/bin/env python
"""Evaluate SLAM and localisation against simulator ground truth.

    uv run python scripts/eval_slam.py            # full run, about 10 minutes
    uv run python scripts/eval_slam.py --quick    # smoke test, results not written

Writes `results/slam_eval.json`, `docs/img/slam_trajectory.png` and
`docs/img/slam_localization_error.png`. Localisation is evaluated on the saved map
`maps/hall_1.yaml`, so run `scripts/run_mapping.py` first. Ground truth is used to
drive the robots and to score, never as an input to SLAM or localisation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from openfleet.common.geometry import Pose2D, wrap_angle  # noqa: E402
from openfleet.common.specs import DEFAULT_FLEET  # noqa: E402
from openfleet.robot.slam.localization import Localizer, LocalizerConfig  # noqa: E402
from openfleet.robot.slam.map_io import GridMap, load_map  # noqa: E402
from openfleet.robot.slam.mapping_run import run_mapping  # noqa: E402
from openfleet.robot.slam.scripted import RandomGoals, RouteDriver  # noqa: E402
from openfleet.robot.slam.slam import render_scans  # noqa: E402
from openfleet.sim.agents import Human  # noqa: E402
from openfleet.sim.world import Load, World  # noqa: E402
from openfleet.world.layout import Layout, default_layout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DT = 0.05
SCAN_EVERY = 2  # 10 Hz
POS_TOL, YAW_TOL = 0.3, math.radians(10.0)  # "localised"
LOADED_STATIONS = ["DOCK_1", "DOCK_2", "DOCK_3", "DOCK_4", "STORE_1", "STORE_3"]  # unmapped pallets
BLUE, ORANGE, GREEN, VIOLET = "#257de0", "#f47230", "#008a17", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


# ---------------------------------------------------------------------- metrics
def align_se2(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Positions of `estimate` after the least-squares rigid alignment onto `truth`."""
    a, b = estimate[:, :2], truth[:, :2]
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(u @ vt))
    rot = (u @ np.diag([1.0, d]) @ vt).T
    return (a - ca) @ rot.T + cb


def trajectory_errors(estimate: np.ndarray, truth: np.ndarray) -> dict:
    aligned = np.linalg.norm(align_se2(estimate, truth) - truth[:, :2], axis=1)
    raw = np.linalg.norm(estimate[:, :2] - truth[:, :2], axis=1)
    yaw = np.degrees(np.abs(wrap_angle(estimate[:, 2] - truth[:, 2])))
    return {
        "ate_rmse_m": float(np.sqrt(np.mean(aligned**2))),
        "ate_max_m": float(aligned.max()),
        "unaligned_rmse_m": float(np.sqrt(np.mean(raw**2))),
        "unaligned_max_m": float(raw.max()),
        "yaw_rmse_deg": float(np.sqrt(np.mean(yaw**2))),
    }


class MapReference:
    """Ground-truth occupancy including the outer walls, in the layout frame."""

    def __init__(self, layout: Layout, resolution: float = 0.05) -> None:
        self.resolution = resolution
        inner = layout.occupancy_grid(resolution).astype(bool)
        wall = int(round(0.3 / resolution))
        self.margin = int(round(5.0 / resolution))
        occ = np.pad(np.pad(inner, wall, constant_values=True), self.margin - wall, constant_values=False)
        self.occupied = occ
        free = np.pad(~inner, self.margin, constant_values=False)
        near_free = cv2.dilate(free.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        rows, cols = np.nonzero(occ & near_free.astype(bool))
        self.surface = (np.stack([cols, rows], axis=1) - self.margin + 0.5) * resolution
        self.distance = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    def score(self, grid: GridMap, tolerance_cells: int) -> dict:
        """Precision of mapped obstacle cells and recall of true obstacle surfaces."""
        rows, cols = np.nonzero(grid.occupied)
        xy = grid.cell_to_world(rows, cols)
        idx = np.floor(xy / self.resolution).astype(int) + self.margin
        h, w = self.occupied.shape
        inside = (idx[:, 0] >= 0) & (idx[:, 0] < w) & (idx[:, 1] >= 0) & (idx[:, 1] < h)
        d = np.full(len(xy), np.inf)
        d[inside] = self.distance[idx[inside, 1], idx[inside, 0]]
        precision = float(np.mean(d <= tolerance_cells + 1e-6))

        mapped = cv2.distanceTransform((~grid.occupied).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        row, col = grid.world_to_cell(self.surface)
        ok = (row >= 0) & (row < grid.shape[0]) & (col >= 0) & (col < grid.shape[1])
        found = np.zeros(len(self.surface), bool)
        found[ok] = mapped[row[ok], col[ok]] <= tolerance_cells + 1e-6
        recall = float(found.mean())
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        return {"precision": precision, "recall": recall, "f1": f1}


def eval_slam(seeds: list[int], max_time: float) -> tuple[dict, dict]:
    layout = default_layout()
    reference = MapReference(layout)
    saved = load_map(ROOT / "maps" / "hall_1.yaml")
    runs, first = [], {}
    for seed in seeds:
        run = run_mapping(seed=seed, max_time=max_time)
        t0 = time.perf_counter()
        slam_map = run.slam.render_map(0.05)
        render_time = time.perf_counter() - t0
        trajectory = run.slam.trajectory()
        odo_map = render_scans(
            [Pose2D.from_array(p) for p in run.odometry[::5]],
            [(run.angles, r) for r in run.ranges[::5]],
        )
        entry = {
            "seed": seed,
            "sim_duration_s": run.sim_duration,
            "wall_time_s": run.wall_time,
            "map_render_time_s": render_time,
            "distance_m": run.distance,
            "lanes_covered": run.lanes_covered,
            "lanes_total": run.lanes_total,
            "scans": len(run.times),
            "keyframes": len(run.slam.keyframes),
            "loop_closures": len(run.slam.loop_closures),
            "loop_candidates_rejected": run.slam.rejected_loops,
            "trajectory": {
                "slam": trajectory_errors(trajectory, run.truth),
                "slam_online": trajectory_errors(run.online, run.truth),
                "odometry": trajectory_errors(run.odometry, run.truth),
            },
            "map": {
                name: {f"tolerance_{k}_cell": reference.score(grid, k) for k in (1, 2)}
                for name, grid in (("slam", slam_map), ("odometry", odo_map))
            },
        }
        runs.append(entry)
        print(
            f"slam seed {seed}: ATE {100 * entry['trajectory']['slam']['ate_rmse_m']:.1f} cm "
            f"(odometry {entry['trajectory']['odometry']['ate_rmse_m']:.2f} m), "
            f"F1@1 {entry['map']['slam']['tolerance_1_cell']['f1']:.3f}, loops {entry['loop_closures']}",
            flush=True,
        )
        if not first:
            first = {"run": run, "trajectory": trajectory, "layout": layout}
            entry["identical_to_saved_map"] = bool(
                saved.shape == slam_map.shape and np.array_equal(saved.data, slam_map.data)
            )
    saved_scores = {f"tolerance_{k}_cell": reference.score(saved, k) for k in (1, 2)}
    return {"resolution_m": 0.05, "saved_map": saved_scores, "runs": runs}, first


# ---------------------------------------------------------------- localisation
def error_of(pose: Pose2D, truth: Pose2D) -> tuple[float, float]:
    return pose.distance_to(truth), abs(float(wrap_angle(pose.theta - truth.theta)))


def spawn_unmapped_pallets(world: World) -> None:
    for station in LOADED_STATIONS:
        world.spawn_load(station)


def stats(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def eval_tracking(grid: GridMap, seeds: list[int], duration: float) -> tuple[dict, dict]:
    """The whole default fleet localising at once, each from a perturbed initial pose."""
    layout = default_layout()
    errors, odo_errors, times, ticks, confidences, driven = [], [], [], [], [], []
    recoveries = relocations = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        world = World(layout, DEFAULT_FLEET, seed=seed, n_humans=8, n_forklifts=2)
        spawn_unmapped_pallets(world)
        drivers, localizers, origin = {}, {}, {}
        for i, (rid, _) in enumerate(DEFAULT_FLEET):
            drivers[rid] = RouteDriver(world, rid, RandomGoals(world, np.random.default_rng([seed, i])))
            p = world.robots[rid].pose
            guess = Pose2D(
                p.x + float(rng.normal(0, 0.1)),
                p.y + float(rng.normal(0, 0.1)),
                p.theta + float(rng.normal(0, math.radians(3))),
            )
            localizers[rid] = Localizer(grid, initial_pose=guess, seed=seed * 10 + i)
            origin[rid] = (world.odometry(rid), p)
        step = 0
        while world.t < duration:
            if step % SCAN_EVERY == 0:
                tick = 0.0
                for rid, loc in localizers.items():
                    angles, ranges = world.lidar_scan(rid)
                    odom = world.odometry(rid)
                    t0 = time.perf_counter()
                    pose, _, confidence = loc.update(odom, angles, ranges, world.t)
                    elapsed = time.perf_counter() - t0
                    tick += elapsed
                    times.append(elapsed)
                    truth = world.robots[rid].pose
                    errors.append(error_of(pose, truth))
                    odom0, pose0 = origin[rid]
                    odo_errors.append(error_of(pose0.compose(odom.relative_to(odom0)), truth))
                    confidences.append(confidence)
                ticks.append(tick)
            for driver in drivers.values():
                driver.step(DT)
            world.step(DT)
            step += 1
        recoveries += sum(loc.recoveries for loc in localizers.values())
        relocations += sum(loc.relocations for loc in localizers.values())
        driven += [r.distance_travelled for r in world.robots.values()]
        done = np.array(errors)
        print(
            f"tracking seed {seed}: mean {100 * done[:, 0].mean():.1f} cm, "
            f"max {100 * done[:, 0].max():.1f} cm so far",
            flush=True,
        )
    e, o = np.array(errors), np.array(odo_errors)
    result = {
        "seeds": seeds,
        "robots_per_run": len(DEFAULT_FLEET),
        "duration_s": duration,
        "update_rate_hz": 1 / (DT * SCAN_EVERY),
        "unmapped_pallets": len(LOADED_STATIONS),
        "people": 8,
        "forklifts": 2,
        "updates": len(e),
        "distance_per_robot_m": {"mean": float(np.mean(driven)), "min": float(np.min(driven))},
        "position_error_cm": stats(100 * e[:, 0]),
        "yaw_error_deg": stats(np.degrees(e[:, 1])),
        "fraction_over_30cm": float(np.mean(e[:, 0] > POS_TOL)),
        "fraction_confident": float(np.mean(np.array(confidences) > 0.5)),
        "global_searches_triggered": recoveries,
        "relocations": relocations,
        "update_time_ms": stats(1000 * np.array(times)),
        "fleet_tick_time_ms": stats(1000 * np.array(ticks)),
        "odometry_only_position_error_cm": stats(100 * o[:, 0]),
        "odometry_only_yaw_error_deg": stats(np.degrees(o[:, 1])),
    }
    return result, {"errors_cm": 100 * e[:, 0], "odometry_cm": 100 * o[:, 0]}


def teleport(world: World, driver: RouteDriver, rng: np.random.Generator) -> None:
    """Move the robot by hand to a random collision-free lane position and heading."""
    robot = world.robots[driver.robot_id]
    nodes = list(world.layout.graph.nodes.values())
    while True:
        x, y = nodes[int(rng.integers(len(nodes)))]
        pose = Pose2D(x, y, float(rng.uniform(-math.pi, math.pi)))
        if math.hypot(x - robot.pose.x, y - robot.pose.y) > 8.0 and world._collides(robot, pose) is None:
            break
    robot.pose = pose
    robot.v = robot.w = 0.0
    driver.reset()


def eval_recovery(
    grid: GridMap, kind: str, trials: int, window: float = 40.0, limit: float = 30.0
) -> tuple[dict, list]:
    """`kind` = "global" (unknown initial pose) or "kidnapped" (moved at t = 10 s).

    A trial succeeds if the error drops below 30 cm / 10 deg within `limit` seconds
    and stays there until the end of the window.
    """
    layout = default_layout()
    rng = np.random.default_rng(100 if kind == "global" else 200)
    start_time = 0.0 if kind == "global" else 10.0
    nodes = list(layout.graph.nodes)
    convergence, residual, searches, steady, transition = [], [], [], [], []
    wrong_confident = total = 0
    for trial in range(trials):
        robot_kind = ("pallet", "cart")[trial % 2]
        world = World(
            layout,
            [("R", robot_kind)],
            seed=1000 + trial + (0 if kind == "global" else 500),
            start_nodes=[nodes[int(rng.integers(len(nodes)))]],
        )
        spawn_unmapped_pallets(world)
        robot = world.robots["R"]
        if kind == "global":
            heading = float(rng.uniform(-math.pi, math.pi))
            candidate = Pose2D(robot.pose.x, robot.pose.y, heading)
            if world._collides(robot, candidate) is None:
                robot.pose = candidate
        driver = RouteDriver(world, "R", RandomGoals(world, np.random.default_rng(trial)))
        loc = Localizer(grid, initial_pose=None if kind == "global" else robot.pose, seed=trial)
        moved = kind == "global"
        good, errs, step = [], [], 0
        while world.t < start_time + window:
            if not moved and world.t >= start_time:
                teleport(world, driver, rng)
                moved = True
            if step % SCAN_EVERY == 0:
                angles, ranges = world.lidar_scan("R")
                odom = world.odometry("R")
                t0 = time.perf_counter()
                pose, _, confidence = loc.update(odom, angles, ranges, world.t)
                elapsed = time.perf_counter() - t0
                (transition if loc.searching else steady).append(elapsed)
                if moved:
                    ep, ey = error_of(pose, robot.pose)
                    ok = ep < POS_TOL and ey < YAW_TOL and confidence > 0.0
                    good.append(ok)
                    errs.append(ep)
                    total += 1
                    wrong_confident += (not ok) and confidence > 0.5
            driver.step(DT)
            world.step(DT)
            step += 1
        bad = np.flatnonzero(~np.array(good))
        first_stable = int(bad[-1]) + 1 if len(bad) else 0
        t_conv = first_stable * DT * SCAN_EVERY
        success = first_stable < len(good) and t_conv <= limit
        convergence.append(t_conv if success else None)
        if success:
            residual += errs[first_stable:]
        searches.append(loc.recoveries)
    times = np.array([t for t in convergence if t is not None])
    result = {
        "trials": trials,
        "window_s": window,
        "success_limit_s": limit,
        "successes": len(times),
        "success_rate": len(times) / trials,
        "convergence_time_s": {
            "median": float(np.median(times)),
            "p90": float(np.percentile(times, 90)),
            "max": float(times.max()),
        },
        "position_error_after_convergence_cm": stats(100 * np.array(residual)),
        "wrong_but_confident_fraction": wrong_confident / total,
        "update_time_ms_while_searching": stats(1000 * np.array(transition)),
    }
    print(
        f"{kind}: {len(times)}/{trials} ok, median {result['convergence_time_s']['median']:.1f} s",
        flush=True,
    )
    return result, convergence


# ------------------------------------------------------------------ robustness
def block_robot(world: World, layout: Layout, rng: np.random.Generator) -> None:
    """An unmapped pallet just ahead of the lidar and five people standing around."""
    pose = world.robots["R"].pose
    face = float(rng.uniform(0.3, 0.7))  # distance to the pallet's near side
    centre = pose.compose(Pose2D(face + 0.4, float(rng.uniform(-0.2, 0.2)), math.pi / 2))
    world.loads["BLOCK"] = Load("BLOCK", "pallet", centre)
    for i in range(5):
        person = Human(f"B{i}", layout, next(iter(layout.ped_nodes)), rng)
        bearing = pose.theta + math.radians(60 + 60 * i)
        distance = float(rng.uniform(0.45, 1.0))
        person.x = pose.x + distance * math.cos(bearing)
        person.y = pose.y + distance * math.sin(bearing)
        person.wait = 1e9
        world.humans.append(person)


def eval_occlusion(grid: GridMap, trials: int) -> dict:
    """Stand still next to unmapped objects for 10 s, then back away for 12 s."""
    layout = default_layout()
    rng = np.random.default_rng(300)
    nodes = list(layout.graph.nodes.values())
    worst, searches, relocations = [], 0, 0
    for trial in range(trials):
        world = World(layout, [("R", "cart")], seed=trial, n_humans=0, n_forklifts=0)
        robot = world.robots["R"]
        x, y = nodes[int(rng.integers(len(nodes)))]
        robot.pose = robot.odom = Pose2D(x, y, float(rng.uniform(-math.pi, math.pi)))
        loc = Localizer(grid, initial_pose=robot.pose, seed=trial)
        error = 0.0
        for k in range(250):
            if k == 30:
                block_robot(world, layout, rng)
            world.set_cmd("R", -0.15 if k > 130 else 0.0, 0.0)
            world.step(0.1)
            angles, ranges = world.lidar_scan("R")
            pose, _, _ = loc.update(world.odometry("R"), angles, ranges, world.t)
            error = max(error, pose.distance_to(robot.pose))
        worst.append(error)
        searches += loc.recoveries
        relocations += loc.relocations
    worst_cm = 100 * np.array(worst)
    return {
        "trials": trials,
        "worst_error_per_trial_cm": stats(worst_cm),
        "trials_over_30cm": int(np.sum(worst_cm > 30)),
        "searches_started": searches,
        "relocations": relocations,
    }


def eval_corrupted_scans(grid: GridMap, trials: int) -> dict:
    """While driving, replace a 216 deg sector by random 0.2-3 m returns for 10 s."""
    layout = default_layout()
    errors, after, searches, relocations = [], [], 0, 0
    for trial in range(trials):
        rng = np.random.default_rng([400, trial])
        nodes = list(layout.graph.nodes)
        world = World(layout, [("R", "cart")], seed=trial, start_nodes=[nodes[int(rng.integers(len(nodes)))]])
        driver = RouteDriver(world, "R", RandomGoals(world, rng))
        loc = Localizer(grid, initial_pose=world.robots["R"].pose, seed=trial)
        step = 0
        while world.t < 18.0:
            if step % SCAN_EVERY == 0:
                angles, ranges = world.lidar_scan("R")
                blocked = 3.0 <= world.t < 13.0
                if blocked:
                    sector = np.abs(angles) < 0.6 * math.pi
                    ranges = ranges.copy()
                    ranges[sector] = rng.uniform(0.2, 3.0, int(sector.sum()))
                pose, _, _ = loc.update(world.odometry("R"), angles, ranges, world.t)
                error = pose.distance_to(world.robots["R"].pose)
                if blocked:
                    errors.append(error)
                elif world.t >= 15.0:
                    after.append(error)
            driver.step(DT)
            world.step(DT)
            step += 1
        searches += loc.recoveries
        relocations += loc.relocations
    return {
        "trials": trials,
        "position_error_while_blocked_cm": stats(100 * np.array(errors)),
        "position_error_after_cm": stats(100 * np.array(after)),
        "searches_started": searches,
        "relocations": relocations,
    }


def eval_slip(grid: GridMap, metres: float, degrees: float, trials: int) -> dict:
    """At t = 3 s odometry jumps (wheel slip, a push); is the error back under 10 cm by t = 25 s?"""
    layout = default_layout()
    final = []
    for trial in range(trials):
        rng = np.random.default_rng([500, trial])
        nodes = list(layout.graph.nodes)
        world = World(layout, [("R", "cart")], seed=trial, start_nodes=[nodes[int(rng.integers(len(nodes)))]])
        driver = RouteDriver(world, "R", RandomGoals(world, rng))
        loc = Localizer(grid, initial_pose=world.robots["R"].pose, seed=trial)
        offset, slipped, error, step = Pose2D(), False, 0.0, 0
        while world.t < 25.0:
            if step % SCAN_EVERY == 0:
                angles, ranges = world.lidar_scan("R")
                reading = world.odometry("R")
                if not slipped and world.t >= 3.0:
                    bearing = float(rng.uniform(-math.pi, math.pi))
                    jump = Pose2D(
                        metres * math.cos(bearing), metres * math.sin(bearing), math.radians(degrees)
                    )
                    offset, slipped = reading.compose(jump).compose(reading.inverse()), True
                pose, _, _ = loc.update(offset.compose(reading), angles, ranges, world.t)
                error = pose.distance_to(world.robots["R"].pose)
            driver.step(DT)
            world.step(DT)
            step += 1
        final.append(error)
    return {
        "slip_m": metres,
        "slip_deg": degrees,
        "trials": trials,
        "recovered_under_10cm": int(np.sum(np.array(final) < 0.1)),
        "final_error_max_cm": float(100 * max(final)),
    }


# ----------------------------------------------------------------------- plots
def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def plot_trajectory(first: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    run, trajectory, layout = first["run"], first["trajectory"], first["layout"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for box in layout.boxes:
        left.add_patch(Polygon(box.corners(), closed=True, color="#d9d9d9", lw=0))
    left.plot(*run.odometry[:, :2].T, color=ORANGE, lw=0.9, label="odometry only")
    left.plot(*run.truth[:, :2].T, color=INK, lw=2.6, alpha=0.45, label="ground truth")
    left.plot(*trajectory[:, :2].T, color=BLUE, lw=1.0, label="SLAM")
    left.set_aspect("equal")
    left.set_title("Mapping run trajectory", fontsize=11, loc="left")
    left.set_xlabel("x (m)")
    left.set_ylabel("y (m)")
    left.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3)
    style(left)
    for estimate, colour, name in ((run.odometry, ORANGE, "odometry only"), (trajectory, BLUE, "SLAM")):
        err = np.linalg.norm(align_se2(estimate, run.truth) - run.truth[:, :2], axis=1)
        rmse = float(np.sqrt(np.mean(err**2)))
        label = f"{name}: RMSE {rmse:.2f} m" if rmse > 0.5 else f"{name}: RMSE {100 * rmse:.1f} cm"
        right.plot(run.times, np.maximum(err, 1e-3), color=colour, lw=1.4, label=label)
    right.set_yscale("log")
    right.set_ylim(1e-3, 30)
    right.set_title("Position error after SE(2) alignment", fontsize=11, loc="left")
    right.set_xlabel("time (s)")
    right.set_ylabel("error (m, log)")
    right.grid(axis="y", color=GRID, lw=0.6)
    right.legend(frameon=False, fontsize=8, loc="upper right")
    style(right)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_localization(tracking: dict, recovery: dict[str, tuple[int, list]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, colour, name in (
        ("errors_cm", BLUE, "lidar localiser"),
        ("odometry_cm", ORANGE, "odometry only"),
    ):
        values = np.sort(tracking[key])
        share = np.arange(1, len(values) + 1) / len(values)
        left.plot(np.maximum(values, 0.1), share, color=colour, lw=2, label=name)
        median = float(np.median(values))
        left.plot([median], [0.5], "o", color=colour, ms=8, mec="white", mew=2)
        text = f"median {median:.1f} cm" if median < 100 else f"median {median / 100:.1f} m"
        left.annotate(text, (median, 0.5), xytext=(8, -12), textcoords="offset points", fontsize=8, color=INK)
    left.set_xscale("log")
    left.set_title("Tracking: cumulative position error", fontsize=11, loc="left")
    left.set_xlabel("position error (cm, log)")
    left.set_ylabel("share of updates")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    for (name, (trials, times)), colour in zip(recovery.items(), (VIOLET, GREEN), strict=True):
        done = np.sort([t for t in times if t is not None])
        x = np.concatenate([[0.0], done, [30.0]])
        y = np.concatenate([[0], np.arange(1, len(done) + 1), [len(done)]]) / trials
        right.step(x, y, where="post", color=colour, lw=2, label=f"{name}: {len(done)}/{trials}")
    right.set_xlim(0, 30)
    right.set_ylim(0, 1.03)
    right.set_title("Recovery: share of trials localised", fontsize=11, loc="left")
    right.set_xlabel("time since start / since the robot was moved (s)")
    right.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in (left, right):
        ax.grid(axis="y", color=GRID, lw=0.6)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short smoke test, writes nothing")
    parser.add_argument("--trials", type=int, default=50, help="global / kidnapped trials each")
    args = parser.parse_args()
    t0 = time.perf_counter()
    load_before = os.getloadavg()[0]
    quick = args.quick

    slam_result, first = eval_slam([1] if quick else [1, 2, 3], 60.0 if quick else 1800.0)
    grid = load_map(ROOT / "maps" / "hall_1.yaml")
    tracking, tracking_raw = eval_tracking(
        grid, [11] if quick else [11, 12, 13, 14, 15], 15.0 if quick else 120.0
    )
    trials = 3 if quick else args.trials
    global_result, global_times = eval_recovery(grid, "global", trials)
    kidnap_result, kidnap_times = eval_recovery(grid, "kidnapped", trials)
    occlusion = eval_occlusion(grid, 3 if quick else 50)
    corrupted = eval_corrupted_scans(grid, 3 if quick else 40)
    slips = [eval_slip(grid, m, d, 3 if quick else 30) for m, d in ((0.25, 3.0), (0.8, 8.0), (1.5, 15.0))]
    print(f"slip: {slips}", flush=True)
    print(f"occlusion: {occlusion}\ncorrupted: {corrupted}", flush=True)
    if quick:
        print("quick run: nothing written")
        return

    cfg = LocalizerConfig()
    results = {
        "generated_by": "scripts/eval_slam.py",
        "machine": {
            "processor": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "load_average_start_end": [load_before, os.getloadavg()[0]],
        },
        "runtime_s": time.perf_counter() - t0,
        "mapping": slam_result,
        "localization_tracking": tracking,
        "global_localization": global_result,
        "kidnapped_robot": kidnap_result,
        "occlusion_near_robot": occlusion,
        "corrupted_scans_while_moving": corrupted,
        "odometry_slip": slips,
        "localizer_config": asdict(cfg),
    }
    out = ROOT / "results" / "slam_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    images = ROOT / "docs" / "img"
    images.mkdir(parents=True, exist_ok=True)
    plot_trajectory(first, images / "slam_trajectory.png")
    plot_localization(
        tracking_raw,
        {"global localisation": (trials, global_times), "kidnapped robot": (trials, kidnap_times)},
        images / "slam_localization_error.png",
    )
    print(f"wrote {out} ({results['runtime_s']:.0f} s)")


if __name__ == "__main__":
    main()
