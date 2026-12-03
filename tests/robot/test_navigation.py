"""Unit tests of the path follower (regulated pure pursuit, in-place rotation, obstacle slowdown)."""

import math

import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.robot.navigation import PathFollower


def drive(f: PathFollower, pose: Pose2D, vmax=1.0, scan=None, dt=0.05, steps=2000):
    v_now = 0.0
    scan = np.zeros((0, 2)) if scan is None else scan
    for _ in range(steps):
        v, w, done = f.compute(pose, v_now, vmax, scan)
        if done:
            return pose, True
        th = pose.theta + w * dt
        pose = Pose2D(pose.x + v * math.cos(th) * dt, pose.y + v * math.sin(th) * dt, th)
        v_now = v
    return pose, False


def test_reaches_the_goal_with_the_requested_heading():
    f = PathFollower(1.8, 0.8)
    f.set_path([(0, 0), (5, 0), (5, 4)], final_theta=math.pi / 2)
    pose, done = drive(f, Pose2D(0, 0, 0))
    assert done
    assert math.hypot(pose.x - 5, pose.y - 4) < 0.15
    assert abs(pose.theta - math.pi / 2) < 0.06


def test_rotates_in_place_when_the_path_starts_behind():
    f = PathFollower(1.8, 0.8)
    f.set_path([(0, 0), (-4, 0)], final_theta=None)
    v, w, _ = f.compute(Pose2D(0, 0, 0), 0.0, 1.0, np.zeros((0, 2)))
    assert v == 0.0 and abs(w) > 0.5


def test_slows_and_stops_before_an_obstacle_ahead():
    f = PathFollower(1.8, 0.8)
    f.set_path([(0, 0), (10, 0)], final_theta=None)
    far, _, _ = f.compute(Pose2D(0, 0, 0), 1.0, 1.0, np.array([[6.0, 0.0]]))
    near, _, _ = f.compute(Pose2D(0, 0, 0), 1.0, 1.0, np.array([[0.9 + 0.4, 0.0]]))
    assert far > near
    assert near == 0.0
    assert f.obstacle_dist < 1.2


def test_ignores_obstacles_outside_the_corridor():
    f = PathFollower(1.8, 0.8)
    f.set_path([(0, 0), (10, 0)], final_theta=None)
    v_free, _, _ = f.compute(Pose2D(0, 0, 0), 1.0, 1.0, np.zeros((0, 2)))
    v_side, _, _ = f.compute(Pose2D(0, 0, 0), 1.0, 1.0, np.array([[2.0, 1.5]]))
    assert v_side == v_free
