"""Unit tests of the docking controller on an ideal kinematic robot (no world, no sensors)."""

import math

from openfleet.common.geometry import Pose2D
from openfleet.common.specs import CART_AMR, PALLET_AMR
from openfleet.robot.docking import DockingController, DockingTask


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
