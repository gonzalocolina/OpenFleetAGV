#!/usr/bin/env python
"""Score a saved occupancy map against the simulator's ground-truth layout.

    pixi run python tools/eval_map.py maps/hall_1_slam_toolbox.yaml

The SLAM map frame is the robot's start pose (odometry starts at zero), so the only
alignment applied is that known start pose ("nominal"). A best rigid alignment is
also searched and reported separately, to tell frame offset from map distortion.

Metrics (same definitions as scripts/eval_slam.py of the main project):
  precision  occupied map cells within N cells of a true obstacle (walls included)
  recall     true obstacle surface cells (the ones a sensor can see) within N cells
             of an occupied map cell
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from openfleet.common.geometry import Pose2D
from openfleet.robot.slam.map_io import GridMap, load_map
from openfleet.world.layout import Layout, default_layout
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]


class Reference:
    def __init__(self, layout: Layout, resolution: float = 0.05) -> None:
        self.resolution = resolution
        inner = layout.occupancy_grid(resolution).astype(bool)
        self.inner = inner
        wall = int(round(0.3 / resolution))
        self.margin = int(round(5.0 / resolution))
        # occupancy_grid() covers the inside of the hall only: add the outer walls around it.
        occ = np.pad(np.pad(inner, wall, constant_values=True), self.margin - wall, constant_values=False)
        free = np.pad(~inner, self.margin, constant_values=False)
        near_free = cv2.dilate(free.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        rows, cols = np.nonzero(occ & near_free.astype(bool))
        self.surface = (np.stack([cols, rows], axis=1) - self.margin + 0.5) * resolution
        self.occupied = occ
        self.distance = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    def distances(self, xy: np.ndarray) -> np.ndarray:
        """Distance, in cells, from world points to the nearest ground-truth obstacle."""
        idx = np.floor(xy / self.resolution).astype(int) + self.margin
        h, w = self.occupied.shape
        inside = (idx[:, 0] >= 0) & (idx[:, 0] < w) & (idx[:, 1] >= 0) & (idx[:, 1] < h)
        d = np.full(len(xy), np.inf)
        d[inside] = self.distance[idx[inside, 1], idx[inside, 0]]
        return d


class MapCloud:
    """Occupied cell centres of a map, plus its distance field for recall queries."""

    def __init__(self, grid: GridMap) -> None:
        rows, cols = np.nonzero(grid.occupied)
        self.grid = grid
        self.xy = grid.cell_to_world(rows, cols)  # in the map frame
        self.distance = cv2.distanceTransform(
            (~grid.occupied).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )

    def hits(self, map_xy: np.ndarray, tolerance: float) -> np.ndarray:
        row, col = self.grid.world_to_cell(map_xy)
        ok = (row >= 0) & (row < self.grid.shape[0]) & (col >= 0) & (col < self.grid.shape[1])
        found = np.zeros(len(map_xy), bool)
        found[ok] = self.distance[row[ok], col[ok]] <= tolerance + 1e-6
        return found


def score(ref: Reference, cloud: MapCloud, world_from_map: Pose2D, tolerance: int) -> dict:
    precision = float(np.mean(ref.distances(world_from_map.transform_points(cloud.xy)) <= tolerance + 1e-6))
    surface_in_map = world_from_map.inverse().transform_points(ref.surface)
    recall = float(cloud.hits(surface_in_map, tolerance).mean())
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def refine(ref: Reference, cloud: MapCloud, start: Pose2D) -> Pose2D:
    """Coarse-to-fine search of the rigid correction that maximises F1 at 1 cell."""
    best = np.zeros(3)  # dx, dy (world), dtheta about the start pose
    value = score(ref, cloud, start, 1)["f1"]
    for step_xy, step_th in ((0.1, 0.5), (0.05, 0.25), (0.02, 0.1), (0.01, 0.05)):
        improved = True
        while improved:
            improved = False
            for axis, step in enumerate((step_xy, step_xy, math.radians(step_th))):
                for sign in (-1, 1):
                    cand = best.copy()
                    cand[axis] += sign * step
                    pose = Pose2D(start.x + cand[0], start.y + cand[1], start.theta + cand[2])
                    f1 = score(ref, cloud, pose, 1)["f1"]
                    if f1 > value:
                        best, value, improved = cand, f1, True
    return Pose2D(start.x + best[0], start.y + best[1], start.theta + best[2])


def literal_filled_scores(ref: Reference, cloud: MapCloud, world_from_map: Pose2D, tolerance: int) -> dict:
    """Against `Layout.occupancy_grid` as is: filled obstacle interiors, no north/east walls."""
    res = ref.resolution
    gt = ref.inner
    h, w = gt.shape
    idx = np.floor(world_from_map.transform_points(cloud.xy) / res).astype(int)
    inside = (idx[:, 0] >= 0) & (idx[:, 0] < w) & (idx[:, 1] >= 0) & (idx[:, 1] < h)
    gt_distance = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    precision = float(np.mean(gt_distance[idx[inside, 1], idx[inside, 0]] <= tolerance + 1e-6))
    rows, cols = np.nonzero(gt)
    xy = (np.stack([cols, rows], axis=1) + 0.5) * res
    recall = float(cloud.hits(world_from_map.inverse().transform_points(xy), tolerance).mean())
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def render(ref: Reference, grid: GridMap, world_from_map: Pose2D, path: Path, note: str) -> None:
    """Top: the saved map resampled into the hall frame. Bottom: errors against ground truth."""
    res, pad = ref.resolution, 0.6
    layout_w, layout_h = ref.inner.shape[1] * res, ref.inner.shape[0] * res
    width, height = int((layout_w + 2 * pad) / res), int((layout_h + 2 * pad) / res)
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    world = np.stack([(cols + 0.5) * res - pad, (rows + 0.5) * res - pad], axis=-1).reshape(-1, 2)
    r, c = grid.world_to_cell(world_from_map.inverse().transform_points(world))
    ok = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
    values = np.full(len(world), -1, np.int16)
    values[ok] = grid.data[r[ok], c[ok]]
    values = values.reshape(height, width)

    top = np.full((height, width, 3), 190, np.uint8)
    top[values == 0] = 255
    top[values == 100] = 20

    bottom = np.full((height, width, 3), 255, np.uint8)
    occ_rows, occ_cols = np.nonzero(values == 100)
    occ_world = np.stack([(occ_cols + 0.5) * res - pad, (occ_rows + 0.5) * res - pad], axis=1)
    good = ref.distances(occ_world) <= 2
    mapped = cv2.distanceTransform((values != 100).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    s = np.floor((ref.surface + pad) / res).astype(int)
    missed = s[mapped[s[:, 1], s[:, 0]] > 2]
    gt_rows, gt_cols = np.nonzero(ref.inner)
    bottom[gt_rows + int(pad / res), gt_cols + int(pad / res)] = (225, 225, 225)
    for pts, colour in (
        (missed, (244, 114, 48)),
        (np.stack([occ_cols[good], occ_rows[good]], axis=1), (37, 125, 224)),
        (np.stack([occ_cols[~good], occ_rows[~good]], axis=1), (214, 30, 60)),
    ):
        for dx in (0, 1):
            for dy in (0, 1):
                x = np.clip(pts[:, 0] + dx, 0, width - 1)
                y = np.clip(pts[:, 1] + dy, 0, height - 1)
                bottom[y, x] = colour

    title = 44
    canvas = Image.new("RGB", (width, 2 * height + 2 * title), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)
    draw.text((12, 10), f"slam_toolbox map, ROS 2 Lyrical. {note}", "black", font)
    canvas.paste(Image.fromarray(np.flipud(top)), (0, title))
    x = 12
    for colour, text in (
        ((37, 125, 224), "mapped, within 10 cm of truth"),
        ((214, 30, 60), "mapped, nothing there"),
        ((244, 114, 48), "surface not mapped"),
    ):
        draw.rectangle([x, height + title + 14, x + 18, height + title + 32], fill=colour)
        draw.text((x + 26, height + title + 10), text, "black", font)
        x += 48 + int(draw.textlength(text, font))
    canvas.paste(Image.fromarray(np.flipud(bottom)), (0, height + 2 * title))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("map", type=Path, help="map_server YAML")
    parser.add_argument("--start-node", default="SW", help="route-graph node where mapping started")
    parser.add_argument("--start-yaw", type=float, default=0.0)
    parser.add_argument("--image", type=Path, default=ROOT / "docs" / "img" / "ros2_slam_toolbox_map.png")
    parser.add_argument("--output", type=Path, default=ROOT / "ros2" / "results.json")
    args = parser.parse_args()

    layout = default_layout()
    grid = load_map(args.map)
    ref = Reference(layout, grid.resolution)
    cloud = MapCloud(grid)
    start = Pose2D(*layout.graph.nodes[args.start_node], args.start_yaw)
    best = refine(ref, cloud, start)
    result = {
        "map": args.map.name,
        "resolution_m": grid.resolution,
        "size_cells": [int(grid.shape[1]), int(grid.shape[0])],
        "origin_m": [round(float(v), 3) for v in grid.origin],
        "occupied_cells": int(grid.occupied.sum()),
        "nominal_alignment": {f"tolerance_{k}_cell": score(ref, cloud, start, k) for k in (1, 2)},
        "best_rigid_alignment": {
            "correction": {
                "dx_m": round(best.x - start.x, 3),
                "dy_m": round(best.y - start.y, 3),
                "dyaw_deg": round(math.degrees(best.theta - start.theta), 3),
            },
            **{f"tolerance_{k}_cell": score(ref, cloud, best, k) for k in (1, 2)},
        },
        "against_filled_occupancy_grid_nominal": {
            "tolerance_2_cell": literal_filled_scores(ref, cloud, start, 2)
        },
    }
    nominal = result["nominal_alignment"]["tolerance_2_cell"]
    note = f"F1 {nominal['f1']:.3f} at 10 cm, aligned by start pose"
    render(ref, grid, start, args.image, note)
    previous = json.loads(args.output.read_text()) if args.output.exists() else {}
    previous["map_evaluation"] = result
    args.output.write_text(json.dumps(previous, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
