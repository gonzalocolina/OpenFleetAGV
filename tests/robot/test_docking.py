"""Unit tests of the docking controller on an ideal kinematic robot (no world, no sensors)."""

import math

import numpy as np

from openfleet.common.geometry import Pose2D, polygon_segments, rect_corners, wrap_angle
from openfleet.common.specs import CART_AMR, PALLET_AMR
from openfleet.robot.docking import CART_LEG_RADIUS, CART_LEGS, DockingController, DockingTask
from openfleet.sim.lidar import raycast


def run(ctrl: DockingController, task: DockingTask, odom: Pose2D, dt=0.05, steps=4000):
    events, t = [], 0.0
    ctrl.start(task, odom, t)
    for _ in range(steps):
        v, w, ev = ctrl.step(task, odom, t)
        if ev:
            events.append(ev)
            if ev == "done":
                break
        th = odom.theta + w * dt
        odom = Pose2D(odom.x + v * math.cos(th) * dt, odom.y + v * math.sin(th) * dt, th)
        t += dt
    return odom, events, task


def test_blind_drop_reaches_the_nominal_pose_lowers_and_backs_out():
    ctrl = DockingController(PALLET_AMR)
    start = Pose2D(0.0, 0.0, 0.0)
    target = Pose2D(3.0, 0.4, math.radians(10))
    task = DockingTask("drop", "pallet", target, start, use_vision=False, use_lidar=False)
    end, events, task = run(ctrl, task, start)
    assert events == ["lower", "done"]
    # retreats roughly back to where it started the manoeuvre
    assert end.distance_to(start) < 0.6


def test_insertion_ends_on_the_target_axis():
    ctrl = DockingController(CART_AMR)
    start = Pose2D(0.0, 0.0, 0.0)
    target = Pose2D(2.5, -0.3, math.radians(-5))
    task = DockingTask("drop", "cart", target, start, use_vision=False, use_lidar=False)
    ctrl.start(task, start, 0.0)
    odom, t = start, 0.0
    for _ in range(4000):
        v, w, ev = ctrl.step(task, odom, t)
        if task.phase == "ACT":
            break
        th = odom.theta + w * 0.05
        odom = Pose2D(odom.x + v * math.cos(th) * 0.05, odom.y + v * math.sin(th) * 0.05, th)
        t += 0.05
    rel = odom.relative_to(task.target_odom)
    assert abs(rel.y) < 0.01 and abs(rel.x) < 0.01
    assert abs(rel.theta) < math.radians(0.5)


def test_camera_measurement_moves_the_target_and_outliers_are_rejected():
    ctrl = DockingController(PALLET_AMR)
    odom = Pose2D(0.0, 0.0, 0.0)
    nominal = Pose2D(3.0, 0.0, 0.0)
    task = DockingTask("pick", "pallet", nominal, odom)
    ctrl.start(task, odom, 0.0)
    # the pallet really sits 5 cm to the left of its nominal place
    face_dist = 3.0 - (1.2 / 2 - PALLET_AMR.load_offset)
    seen = Pose2D(face_dist + 0.6, 0.05, 0.0)  # load centre in the robot frame
    for _ in range(3):
        ctrl.add_measurement(task, seen, odom)
    assert task.vision_used
    assert abs(task.target_odom.y - 0.05) < 0.01
    # an object 2 m off is not the load
    before = task.target_odom
    ctrl.add_measurement(task, Pose2D(face_dist + 0.6, 2.0, 0.0), odom)
    assert task.target_odom == before


ROOM = polygon_segments(np.array([[-4.0, -4.0], [6.0, -4.0], [6.0, 4.0], [-4.0, 4.0]]))


def _scan(odom: Pose2D, segments=None, circles=None) -> np.ndarray:
    """Noise-free 360-beam scan (robot frame points, beam order) of the given outlines in a room."""
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    segs = ROOM if segments is None else np.vstack([ROOM, segments])
    ranges = raycast(np.array([odom.x, odom.y]), angles + odom.theta, segs, circles, 20.0)
    ok = ranges < 20.0
    return np.stack([ranges[ok] * np.cos(angles[ok]), ranges[ok] * np.sin(angles[ok])], axis=1)


def test_lidar_finds_a_pallet_well_off_its_nominal_place():
    ctrl = DockingController(PALLET_AMR)
    odom = Pose2D(0.0, 0.0, 0.0)
    nominal = Pose2D(3.0, 0.0, 0.0)  # robot target: load centre 0.6 m ahead of it
    task = DockingTask("pick", "pallet", nominal, odom)
    ctrl.start(task, odom, 0.0)
    # put down by hand 13 cm short of its place and turned 8 degrees
    load = Pose2D(3.6 - 0.13, 0.04, math.radians(8))
    scan = _scan(odom, polygon_segments(rect_corners(load.x, load.y, 1.2, 0.8, load.theta)))
    assert ctrl.refine_with_lidar(task, scan, odom)
    expected = load.compose(Pose2D(-PALLET_AMR.load_offset, 0.0, 0.0))
    assert task.target_odom.distance_to(expected) < 0.02
    assert abs(wrap_angle(task.target_odom.theta - expected.theta)) < math.radians(1)
    # a straight surface turned well away from the expected face is not the pallet
    task = DockingTask("pick", "pallet", nominal, odom)
    ctrl.start(task, odom, 0.0)
    slanted = Pose2D(2.4, 0.0, math.radians(30))
    wall = polygon_segments(rect_corners(slanted.x, slanted.y, 0.05, 2.0, slanted.theta))
    assert not ctrl.refine_with_lidar(task, _scan(odom, wall), odom)


def test_cart_legs_correct_a_wrong_depth_and_yaw():
    ctrl = DockingController(CART_AMR)
    odom = Pose2D(0.0, 0.0, 0.0)
    cart = Pose2D(1.7, -0.05, math.radians(16))
    legs = np.hstack([cart.transform_points(CART_LEGS), np.full((4, 1), CART_LEG_RADIUS)])
    scan = _scan(odom, circles=legs)
    # expected half a cart too deep and straight (a camera depth error): front and rear legs swap
    task = DockingTask("pick", "cart", Pose2D(2.15, 0.0, 0.0), odom)
    ctrl.start(task, odom, 0.0)
    task.measurements.append(task.target_odom)
    assert ctrl.refine_with_lidar(task, scan, odom)
    assert task.target_odom.distance_to(cart) < 0.02
    assert abs(wrap_angle(task.target_odom.theta - cart.theta)) < math.radians(1)
    # a wall is not a cart
    wall = np.array([[1.2, -1.0, 1.2, 1.0]])
    task = DockingTask("pick", "cart", Pose2D(1.7, 0.0, 0.0), odom)
    ctrl.start(task, odom, 0.0)
    assert not ctrl.refine_with_lidar(task, _scan(odom, wall), odom)
