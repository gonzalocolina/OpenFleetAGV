import math

import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.robot.slam.pose_graph import PoseGraph


def square_loop() -> list[Pose2D]:
    """40 poses along a 5 m square, ending where it started."""
    poses = [Pose2D()]
    for i in range(40):
        turn = math.pi / 2 if i % 10 == 9 else 0.0
        poses.append(poses[-1].compose(Pose2D(0.5, 0.0, turn)))
    return poses


def build(outlier: bool = False) -> tuple[PoseGraph, list[Pose2D]]:
    rng = np.random.default_rng(3)
    truth = square_loop()
    graph = PoseGraph()
    estimate = truth[0]
    graph.add_node(estimate)
    info = np.diag([400.0, 400.0, 1000.0])
    for a, b in zip(truth, truth[1:], strict=False):
        z = b.relative_to(a)
        noisy = Pose2D(z.x + rng.normal(0, 0.02), z.y + rng.normal(0, 0.02), z.theta + 0.012)
        estimate = estimate.compose(noisy)
        i = graph.add_node(estimate) - 1
        graph.add_edge(i, i + 1, noisy, info)
    graph.add_edge(0, 40, truth[40].relative_to(truth[0]), np.diag([1e4, 1e4, 1e4]), robust=True)
    if outlier:
        graph.add_edge(5, 25, Pose2D(0.3, 0.0, 0.0), np.diag([1e4, 1e4, 1e4]), robust=True)
    return graph, truth


def rmse(graph: PoseGraph, truth: list[Pose2D]) -> float:
    return math.sqrt(np.mean([graph.pose(i).distance_to(p) ** 2 for i, p in enumerate(truth)]))


def test_loop_closure_removes_drift():
    graph, truth = build()
    before = rmse(graph, truth)
    assert graph.pose(40).distance_to(truth[40]) > 0.5
    graph.optimize(iterations=50)
    assert graph.pose(40).distance_to(truth[40]) < 0.05
    assert rmse(graph, truth) < 0.4 * before
    assert graph.pose(0).distance_to(truth[0]) < 1e-6


def test_wrong_loop_closure_is_down_weighted():
    clean, truth = build()
    clean.optimize(iterations=50)
    dirty, _ = build(outlier=True)
    dirty.optimize(iterations=50)
    assert rmse(dirty, truth) < rmse(clean, truth) + 0.1
    assert dirty.chi2()[-1] > 100  # the outlier is left unexplained
