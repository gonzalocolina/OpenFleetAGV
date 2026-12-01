import math

import numpy as np
import pytest

from openfleet.common.geometry import Pose2D, polygon_segments, rect_corners, wrap_angle
from openfleet.robot.slam.grid import LikelihoodField, scan_to_points, voxel_downsample
from openfleet.robot.slam.scan_matcher import PointTarget, correlative_search, refine
from openfleet.sim.lidar import raycast

ANGLES = np.linspace(-math.pi, math.pi, 360, endpoint=False)
ROOM = np.vstack(
    [
        polygon_segments(rect_corners(0.0, 0.0, 12.0, 8.0, 0.0)),
        polygon_segments(rect_corners(2.0, 1.5, 1.5, 0.8, 0.3)),
        polygon_segments(rect_corners(-3.5, -2.0, 0.5, 0.5, 0.0)),
    ]
)


def scan(pose: Pose2D, rng: np.random.Generator, people: list | None = None) -> np.ndarray:
    circles = None if people is None else np.array(people)
    ranges = raycast(np.array([pose.x, pose.y]), ANGLES + pose.theta, ROOM, circles, 20.0)
    return scan_to_points(ANGLES, ranges + rng.normal(0, 0.01, len(ANGLES)), 19.9)


def reference_points(rng: np.random.Generator) -> np.ndarray:
    poses = [Pose2D(0, 0, 0), Pose2D(-1, 0.5, 1.0), Pose2D(0.5, -1, -2.0)]
    return voxel_downsample(np.vstack([p.transform_points(scan(p, rng)) for p in poses]), 0.04)


@pytest.mark.parametrize("people", [None, [[1.0, -0.5, 0.25], [-1.0, 1.0, 0.25], [0.5, 1.2, 0.25]]])
def test_recovers_known_offset(people):
    rng = np.random.default_rng(0)
    reference = reference_points(rng)
    truth = Pose2D(0.37, -0.22, math.radians(7.0))
    points = scan(truth, rng, people)  # people are not part of the reference
    field = LikelihoodField.from_points(reference, 0.05)

    coarse, score = correlative_search(
        field, points, Pose2D(), linear_window=0.6, angular_window=math.radians(15)
    )
    assert coarse.distance_to(truth) < 0.1
    assert abs(wrap_angle(coarse.theta - truth.theta)) < math.radians(1.5)
    assert score > 0.5

    for target in (field, PointTarget(reference)):
        result = refine(target, points, coarse)
        tolerance = 0.03 if target is field else 0.01  # the grid field is quantised
        assert result.pose.distance_to(truth) < tolerance
        assert abs(wrap_angle(result.pose.theta - truth.theta)) < math.radians(0.5)
        assert result.inlier_ratio > 0.7
        assert np.all(np.linalg.eigvalsh(result.information) > 0)


def test_corridor_is_weakly_observable_along_its_axis():
    xs = np.arange(-10, 10, 0.04)
    walls = np.vstack([np.stack([xs, np.full_like(xs, y)], axis=1) for y in (-1.5, 1.5)])
    result = refine(PointTarget(walls), walls[(np.abs(walls[:, 0]) < 4)][::3], Pose2D(0.0, 0.05, 0.0))
    assert abs(result.pose.y) < 0.005
    assert result.information[1, 1] > 100 * max(result.information[0, 0], 1.0)
