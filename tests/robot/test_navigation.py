"""Unit tests of the path follower (regulated pure pursuit, in-place rotation, obstacle slowdown)."""

import math

import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.robot.navigation import NavConfig, PathFollower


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


def _to_robot(pose: Pose2D, pts: np.ndarray) -> np.ndarray:
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    d = pts - np.array([pose.x, pose.y])
    return np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c], axis=1)


def _parked_robot_outline() -> np.ndarray:
    """A pallet robot standing in a station spur north of the lane (y = 25.2), facing north:
    its rear edge is 0.75 m from the lane centre line."""
    xs = np.linspace(30.57, 31.37, 9)
    rear = np.stack([xs, np.full_like(xs, 25.95)], axis=1)
    ys = np.linspace(25.95, 27.0, 8)
    sides = np.concatenate(
        [np.stack([np.full_like(ys, 30.57), ys], 1), np.stack([np.full_like(ys, 31.37), ys], 1)]
    )
    return np.concatenate([rear, sides])


def test_straightens_up_when_a_corner_was_cut_short_beside_a_parked_robot():
    # Regression (full-system seeds 0 and 8): a robot braked half-way through the corner onto the
    # westbound lane, at 164 deg instead of 180 deg. The rear of a robot parked in the spur next to
    # the lane fell inside its straight-ahead corridor, so it stopped, could not turn while
    # "blocked", and both robots waited for each other for the rest of the shift.
    f = PathFollower(1.8, 0.8)
    pose = Pose2D(32.47, 25.05, math.radians(164))
    f.set_path([(32.6, 25.1), (31.0, 25.2), (28.0, 25.2)], final_theta=None)
    world = _parked_robot_outline()
    v, w, _ = f.compute(pose, 0.0, 1.0, _to_robot(pose, world))
    assert v == 0.0 and w > 0.1  # blocked: turn towards the lane instead of freezing
    # driven in closed loop it gets past the parked robot without touching its outline
    v_now, passed = 0.0, False
    for _ in range(600):
        scan = _to_robot(pose, world)
        v, w, _ = f.compute(pose, v_now, 1.0, scan)
        th = pose.theta + w * 0.05
        pose = Pose2D(pose.x + v * math.cos(th) * 0.05, pose.y + v * math.sin(th) * 0.05, th)
        v_now = v
        assert np.min(np.abs(_to_robot(pose, world)[:, 1])) > 0.4 or np.all(
            np.abs(_to_robot(pose, world)[:, 0]) > 0.9
        )
        if pose.x < 29.5:
            passed = True
            break
    assert passed


PATH = NavConfig(corridor="path")


def test_path_corridor_drives_out_of_a_cut_corner_when_a_person_rules_out_turning_in_place():
    # Along the heading, at 164 deg the rear of the parked robot is "on the path": the robot stops,
    # and with a person standing beside it, it cannot turn in place towards the lane either. The
    # path corridor (the arc it is commanded to drive, then the path) has the parked robot beside it.
    f = PathFollower(1.8, 0.8, PATH)
    pose = Pose2D(32.47, 25.05, math.radians(164))
    f.set_path([(32.6, 25.1), (31.0, 25.2), (28.0, 25.2)], final_theta=None)
    person = np.array([[33.2, 24.3]])  # behind its right shoulder, inside the circle it would sweep
    world = np.concatenate([_parked_robot_outline(), person])
    v, w, _ = f.compute(pose, 0.0, 1.0, _to_robot(pose, world))
    assert v > 0.1
    assert f.obstacle_ahead(_to_robot(pose, world), 1.0) < 1.2  # the heading corridor alone saw it


def test_the_path_corridor_widens_only_on_the_side_the_robot_is_off_the_path():
    # Regression (A/B of the path corridor, seed 4): a loaded robot 10 cm south of its path on the
    # north lane stopped for the rear of a robot standing at the STORE_3 pre-dock node, 0.7 m north
    # of the lane. The corridor had been widened by the offset on both sides; the robot in the spur
    # waited for the lane node the other held, for 29 minutes.
    f = PathFollower(2.4, 0.8, PATH)  # carrying a pallet
    pose = Pose2D(30.0, 25.34, -3.06)
    f.set_path([(30.88, 25.57), (28.0, 25.2), (24.5, 25.2)], final_theta=None)
    xs = np.linspace(27.6, 28.4, 9)
    parked = np.stack([xs, np.full_like(xs, 25.96)], axis=1)
    v, _, _ = f.compute(pose, 0.0, 1.0, _to_robot(pose, parked))
    assert v > 0.1


def test_path_corridor_still_stops_for_an_obstacle_on_the_path_round_a_bend():
    f = PathFollower(1.8, 0.8, PATH)
    pose = Pose2D(32.47, 25.05, math.radians(164))
    f.set_path([(32.6, 25.1), (31.0, 25.2), (28.0, 25.2)], final_theta=None)
    box = np.array([[31.0, 25.2], [31.0, 25.0], [31.0, 25.4]])  # on the lane, 0.6 m past the front
    v, _, _ = f.compute(pose, 0.6, 1.0, _to_robot(pose, box))
    assert f.obstacle_dist < 2.5
    v_free, _, _ = f.compute(pose, 0.6, 1.0, np.zeros((0, 2)))
    assert v < v_free


def test_does_not_turn_in_place_into_a_nearby_obstacle():
    f = PathFollower(1.8, 0.8)
    pose = Pose2D(0.0, 0.0, math.radians(15))
    f.set_path([(0, 0), (10, 0)], final_theta=None)
    # something right ahead and close beside: blocked, and too close to swing the footprint round
    scan = _to_robot(pose, np.array([[1.3, 0.35], [0.4, -0.75]]))
    v, w, _ = f.compute(pose, 0.0, 1.0, scan)
    assert v == 0.0 and w == 0.0


def test_remaining_length_counts_from_the_robot_not_from_the_segment_start():
    f = PathFollower(1.8, 0.8)
    f.set_path([(7.66, 5.73), (8.0, 4.2)], final_theta=None)
    rem = f.remaining_length(Pose2D(8.0, 4.66, -math.pi / 2))
    assert abs(rem - 0.46) < 0.02


def test_a_cut_corner_moves_on_to_the_next_segment():
    # Regression (lossy network, seeds 2 and 5): a cart robot leaving the kitting station cut the
    # corner at NK2 and stood 0.6 m past it on the westbound lane, still "on" the segment into NK2.
    # The lookahead point was 12 cm away and the robot turned on the spot for the rest of the hour.
    f = PathFollower(1.1, 0.5)
    f.set_path([(46.89, 26.04), (47.0, 25.2), (43.0, 25.2)], final_theta=None)
    pose = Pose2D(46.38, 25.22, math.radians(-118))
    f.compute(pose, 0.0, 1.0, np.zeros((0, 2)))
    assert f.progress_idx == 1
    pose, _ = drive(f, pose, steps=400)
    assert pose.x < 43.5  # it drove on along the lane
