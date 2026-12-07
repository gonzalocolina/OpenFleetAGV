"""The compiled kernels (openfleet.common.jit) give bit-identical results to the NumPy code
they replace, so a simulation gives the same numbers with or without numba."""

import math

import cv2
import numpy as np
import pytest

from openfleet.common import geometry, jit
from openfleet.common.geometry import Pose2D, rect_corners
from openfleet.common.specs import DEFAULT_FLEET
from openfleet.robot import safety
from openfleet.robot.slam import grid as grid_mod
from openfleet.robot.slam.grid import LikelihoodField
from openfleet.robot.slam.scan_matcher import refine
from openfleet.sim import lidar
from openfleet.sim import world as world_mod
from openfleet.sim.world import World
from openfleet.vision import raster, render
from openfleet.vision.render import render_view
from openfleet.world.layout import default_layout

pytestmark = pytest.mark.skipif(not jit.ENABLED, reason="numba not installed")


def test_raycast_matches_numpy(monkeypatch):
    rng = np.random.default_rng(0)
    cases = []
    for i in range(400):
        n = (360, 90, 7, 100)[i % 4]
        full = i % 5 != 0
        theta = rng.uniform(-4, 4)
        angles = (
            np.linspace(-np.pi, np.pi, n, endpoint=False) if full else np.sort(rng.uniform(-3, 3, n))
        ) + theta
        cases.append(
            (
                rng.uniform(0, 40, 2),
                angles,
                rng.uniform(0, 40, (60, 4)),
                rng.uniform(0, 40, (6, 3)) * [1, 1, 0.03],
            )
        )
    compiled = [lidar.raycast(o, a, s, c, 20.0) for o, a, s, c in cases]
    monkeypatch.setattr(lidar, "_segment_hits", None)
    monkeypatch.setattr(lidar, "_circle_hits", None)
    for (o, a, s, c), got in zip(cases, compiled, strict=True):
        assert np.array_equal(got, lidar.raycast(o, a, s, c, 20.0))


def test_geometry_kernels_match_numpy(monkeypatch):
    rng = np.random.default_rng(1)
    polys = [
        rect_corners(*rng.uniform(0, 5, 2), rng.uniform(0.5, 2.5), rng.uniform(0.5, 1.5), rng.uniform(-4, 4))
        for _ in range(3000)
    ]
    points = rng.uniform(-1, 6, (3000, 2))
    overlap = [geometry.polygons_overlap(a, b) for a, b in zip(polys, polys[1:], strict=False)]
    dist = [world_mod._point_in_poly_dist(p, x, y) for p, (x, y) in zip(polys, points, strict=True)]
    assert overlap == [geometry._polygons_overlap_numpy(a, b) for a, b in zip(polys, polys[1:], strict=False)]
    monkeypatch.setattr(world_mod, "_poly_dist", None)
    assert dist == [world_mod._point_in_poly_dist(p, x, y) for p, (x, y) in zip(polys, points, strict=True)]


def test_likelihood_field_kernels_match_numpy(monkeypatch):
    rng = np.random.default_rng(2)
    occ = np.zeros((120, 160), bool)
    occ[10, 5:150] = occ[100, 5:150] = occ[10:100, 5] = occ[30:70, 80] = True
    field = LikelihoodField(occ, 0.05, (-1.0, -0.5), max_dist=1.0)
    points = rng.uniform(-3, 3, (180, 2))
    poses = np.column_stack([rng.uniform(0, 7, 50), rng.uniform(0, 5, 50), rng.uniform(-3, 3, 50)])
    c, s = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
    near = field.distance_nearest_posed(c, s, poses[:, 0:1], poses[:, 1:2], points)
    fits = [refine(field, points * 0.5, Pose2D(3.0 + dx, 2.5, 0.1), iterations=6) for dx in (0.0, 0.05, -0.1)]
    monkeypatch.setattr(grid_mod, "_nearest_posed", None)
    monkeypatch.setattr(grid_mod, "_match_terms", None)
    assert np.array_equal(near, field.distance_nearest_posed(c, s, poses[:, 0:1], poses[:, 1:2], points))
    for dx, fit in zip((0.0, 0.05, -0.1), fits, strict=True):
        ref = refine(field, points * 0.5, Pose2D(3.0 + dx, 2.5, 0.1), iterations=6)
        assert fit.pose == ref.pose and fit.score == ref.score
        assert np.array_equal(fit.information, ref.information)


def test_fill_convex_matches_opencv():
    assert raster.fill_convex_checked is not None, "the port disagreed with cv2 when it loaded"
    rng = np.random.default_rng(3)
    for trial in range(4000):
        h, w = int(rng.integers(1, 60)), int(rng.integers(1, 60))
        n = int(rng.integers(3, 8))
        centre = rng.uniform(-15, 70, 2)
        ang = np.sort(rng.uniform(0, 2 * math.pi, n))
        rad = rng.uniform(0.0, 40.0) * rng.uniform(0.3, 1.0, n)
        pts = np.stack([centre[0] + rad * np.cos(ang), centre[1] + rad * np.sin(ang)], 1)
        shift = 4 if trial % 3 else int(rng.integers(1, 12))
        v = np.rint(pts * (1 << shift)).astype(np.int32)
        ref = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(ref, v, 1, cv2.LINE_8, shift)
        out = np.zeros((h, w), np.uint8)
        raster.fill_convex(out, v, n, shift, 1)
        assert np.array_equal(ref, out), (trial, v.tolist(), shift)


def test_render_matches_numpy(monkeypatch):
    world = World(default_layout(), DEFAULT_FLEET, seed=0, n_humans=4, n_forklifts=1)
    world.spawn_load("DOCK_2", "pallet", jitter=False)
    world.spawn_load("KIT_1", "cart", jitter=False)
    frames = [render_view(world, rid, rng=np.random.default_rng(7)) for rid in world.robots]
    monkeypatch.setattr(render, "raster_faces", None)
    monkeypatch.setattr(render, "compose", None)
    monkeypatch.setattr(render, "to_camera", None)
    for rid, (img, gt) in zip(world.robots, frames, strict=True):
        ref, ref_gt = render_view(world, rid, rng=np.random.default_rng(7))
        assert np.array_equal(img, ref)
        assert [a.bbox for a in gt.annotations] == [a.bbox for a in ref_gt.annotations]


def test_safety_fields_match_numpy():
    rng = np.random.default_rng(4)
    for i in range(3000):
        pts = rng.uniform(-3, 3, (int(rng.integers(0, 40)), 2))
        args = (pts, (1.0, -1.0)[i % 2], *rng.uniform(0.1, 1.0, 2), *rng.uniform(0.0, 2.5, 2), 0.6)
        mask = rng.random(len(pts)) < 0.5 if i % 3 else None
        got = safety._fields(*args, safety._NO_MASK if mask is None else mask, mask is not None)
        assert got == safety._fields_numpy(*args, mask)
