"""Unit tests of the emulated safety scanner (speed-dependent fields, stops, muting)."""

import math

import numpy as np
import pytest

from openfleet.robot.safety import SafetyConfig, SafetyScanner

L, W = 1.8, 0.8  # pallet AMR footprint


def pts(*xy):
    return np.array(xy, dtype=float).reshape(-1, 2)


def test_fields_grow_with_speed_and_follow_the_stopping_distance():
    s = SafetyScanner(L, W)
    c = s.cfg
    p0, w0 = s.fields_for(0.0)
    p1, w1 = s.fields_for(1.2)
    assert p0 == pytest.approx(c.margin)
    assert p1 == pytest.approx(1.2 * c.t_response + 1.2**2 / (2 * c.a_brake) + c.margin)
    assert p1 > p0 and w1 > w0 and w1 > p1
    _, w_person = s.fields_for(1.2, person_ahead=True)
    assert w_person == pytest.approx(w1 + c.person_extra)


def test_object_in_protective_field_stops_and_counts_once():
    s = SafetyScanner(L, W)
    obstacle = pts((L / 2 + 0.3, 0.0))  # 30 cm ahead of the bumper
    assert s.apply(0.0, obstacle, 1.0, 0.0, 1.0) == (0.0, 0.0)
    assert s.apply(0.1, obstacle, 1.0, 0.0, 0.0) == (0.0, 0.0)
    assert s.state == "protective" and s.protective_stops == 1


def test_restart_waits_for_the_field_to_stay_clear():
    s = SafetyScanner(L, W, SafetyConfig(clear_time=0.5))
    s.apply(0.0, pts((L / 2 + 0.1, 0.0)), 0.5, 0.0, 0.5)
    empty = np.zeros((0, 2))
    assert s.apply(0.2, empty, 0.5, 0.0, 0.0) == (0.0, 0.0)
    assert s.apply(0.7, empty, 0.5, 0.0, 0.0) == (0.5, 0.0)


def test_warning_field_limits_speed():
    s = SafetyScanner(L, W)
    prot, warn = s.fields_for(1.0)
    obstacle = pts((L / 2 + (prot + warn) / 2, 0.0))
    v, _ = s.apply(0.0, obstacle, 1.0, 0.0, 1.0)
    assert s.state == "warning" and v == pytest.approx(s.cfg.warning_speed)


def test_side_warning_only_for_unmapped_points():
    s = SafetyScanner(L, W)
    beside = pts((L / 2 + 0.8, W / 2 + s.cfg.side_margin + 0.4))
    v_map, _ = s.apply(0.0, beside, 1.0, 0.0, 1.0, unmapped=np.array([False]))
    assert v_map == 1.0  # a rack beside the aisle does not slow the robot
    v_person, _ = s.apply(1.0, beside, 1.0, 0.0, 1.0, unmapped=np.array([True]))
    assert v_person == pytest.approx(s.cfg.warning_speed)


def test_reversing_watches_behind():
    s = SafetyScanner(L, W)
    behind = pts((-(L / 2 + 0.2), 0.0))
    assert s.apply(0.0, behind, -0.3, 0.0, -0.3) == (0.0, 0.0)
    s2 = SafetyScanner(L, W)
    assert s2.apply(0.0, behind, 0.3, 0.0, 0.3) == (0.3, 0.0)


def test_turning_on_the_spot_uses_the_swept_circle():
    s = SafetyScanner(L, W)
    beside = pts((0.0, W / 2 + 0.3))  # inside the swept circle, outside the straight-ahead field
    assert s.apply(0.0, beside, 0.0, 0.6, 0.0) == (0.0, 0.0)


def test_muting_ignores_only_the_docking_target():
    s = SafetyScanner(L, W)
    target = pts((L / 2 + 0.1, 0.0))
    person = pts((L / 2 + 0.1, 0.2))
    s.mute = lambda p: np.abs(p[:, 1]) < 0.05
    assert s.apply(0.0, target, 0.2, 0.0, 0.2) == (0.2, 0.0)
    assert s.apply(0.1, np.vstack([target, person]), 0.2, 0.0, 0.2) == (0.0, 0.0)


def test_carried_pallet_extends_the_front_field():
    s = SafetyScanner(L, W)
    obstacle = pts((L / 2 + 0.5, 0.0))
    assert s.apply(0.0, obstacle, 0.1, 0.0, 0.1) != (0.0, 0.0)
    s2 = SafetyScanner(L, W)
    s2.front_extra = 0.45
    assert s2.apply(0.0, obstacle, 0.1, 0.0, 0.1) == (0.0, 0.0)


def test_turning_while_driving_watches_where_the_rear_swings():
    """Seen at higher load: a robot turning left at 0.4 m/s and 0.36 rad/s (radius 1.1 m) swung its
    rear to the right into a person standing there; the straight field never looked there."""
    s = SafetyScanner(L, W)
    person = pts((-0.7, -0.55))  # beside the rear, on the right, where the corner will pass
    unmapped = np.array([True])
    # driving straight: slowed to the warning speed for a person this close beside it, not stopped
    assert s.apply(0.0, person, 0.4, 0.0, 0.4, unmapped=unmapped) == (0.3, 0.0)
    assert s.apply(1.0, person, 0.4, 0.36, 0.4, unmapped=unmapped) == (0.0, 0.0)  # turning left
    assert s.state == "protective"


def test_a_gentle_bend_does_not_stop_for_objects_the_rear_cannot_reach():
    """Regression: a loaded robot leaving a dock curved right at 0.8 m/s and 0.1 rad/s (radius 7.5 m)
    and stopped for good for a robot 1.4 m to its left: a fixed circle round the rear saw it, but
    on that radius the rear swings out by 5 cm."""
    s = SafetyScanner(L, W)
    s.front_extra = 0.3
    other = pts((-0.19, 1.39), (-0.32, 1.37), (0.03, 1.45))
    assert s.apply(0.0, other, 0.79, -0.105, 0.0, unmapped=np.ones(3, bool)) == (0.79, -0.105)


def test_the_inside_of_a_bend_and_racks_do_not_stop_a_turning_robot():
    s = SafetyScanner(L, W)
    left_rear = pts((-0.7, 0.75))  # inside of a left turn: the rear moves away from it
    # not stopped; slowed, as for anything unmapped within 0.5 m beside the body
    assert s.apply(0.0, left_rear, 0.4, 0.36, 0.4, unmapped=np.array([True])) == (0.3, 0.36)
    rack = pts((-0.7, -0.75))
    assert s.apply(1.0, rack, 0.4, 0.36, 0.4, unmapped=np.array([False])) == (0.4, 0.36)


def _person(cx, cy, r=0.25, n=12):
    """Lidar endpoints on the side of a standing person facing the robot."""
    a0 = math.atan2(-cy, -cx)
    a = a0 + np.linspace(-1.2, 1.2, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def _rotate_about(px, py, cx, cy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return cx + (px - cx) * c - (py - cy) * s, cy + (px - cx) * s + (py - cy) * c


def test_front_corner_on_the_inside_of_a_tight_bend_stops_for_a_person():
    """The contact left in the 16-seed benchmark (twice, same geometry): a robot turning left at
    0.3 m/s and 0.41 rad/s (radius 0.73 m) drove its front-left corner into a person standing
    beside its straight protective field. Recorded at contact: person at (0.73, 0.67) in the robot
    frame. Half a second earlier (the person seen from where the robot was) it must already stop."""
    v, w = 0.3, 0.41
    r = v / w
    # in the robot frame a standing person circles the turning centre (0, r) at -w: half a second
    # before the contact they were w * 0.5 further round
    px, py = _rotate_about(0.73, 0.67, 0.0, r, w * 0.5)
    scan = _person(px, py)
    s = SafetyScanner(L, W)
    assert s.apply(0.0, scan, v, 0.0, v, unmapped=np.ones(len(scan), bool)) == (v, 0.0)  # straight: not seen
    assert s.apply(1.0, scan, v, w, v, unmapped=np.ones(len(scan), bool)) == (0.0, 0.0)
    assert s.state == "protective"


def test_bend_field_ignores_people_the_body_will_clear_and_mapped_structure():
    v, w = 0.3, 0.41
    s = SafetyScanner(L, W)
    outside = _person(0.5, -1.6)  # well outside the bend, ahead-right
    assert s.apply(0.0, outside, v, w, v, unmapped=np.ones(len(outside), bool)) == (v, w)
    later = _person(*_rotate_about(0.73, 0.67, 0.0, v / w, w * 3.0))  # 3 s away along the bend
    assert s.apply(1.0, later, v, w, v, unmapped=np.ones(len(later), bool))[0] > 0.0
    rack = _person(*_rotate_about(0.73, 0.67, 0.0, v / w, w * 0.5))
    assert s.apply(2.0, rack, v, w, v, unmapped=np.zeros(len(rack), bool))[0] > 0.0


def test_a_stopped_robot_does_not_sweep_at_the_commanded_speed():
    """Regression (30 min runs, seed 7): a robot standing 0.46 m before its pre-dock node was
    commanded 0.98 m/s with a slight turn. Swept at that speed the footprint reached the pallet
    waiting at the dock 1.5 m ahead, so it never started again. Straight ahead is the straight
    field's job, sized with the current speed."""
    s = SafetyScanner(L, W)
    pallet_face = pts(*[(2.45, y) for y in np.linspace(-0.45, 0.2, 8)])
    assert s.apply(0.0, pallet_face, 0.98, -0.108, 0.0, unmapped=np.ones(8, bool))[0] > 0.0


def test_a_person_on_the_drop_spot_is_not_muted():
    """Regression (16-seed run, seed 10): while putting a pallet down at a line, the robot muted the
    outline of the place where the pallet would go, and drove the pallet into a person standing
    there. For a drop only mapped structure on that spot is muted; for a pick the pallet is."""
    from openfleet.common.geometry import Pose2D
    from openfleet.robot.agent import pallet_target_mute

    target = Pose2D(1.5, 0.0, 0.0)  # pallet centre 1.5 m ahead
    pts_ = pts((1.2, 0.1), (1.3, -0.2))  # a person (unmapped) and the conveyor end (mapped)
    unmapped = np.array([True, False])
    drop = pallet_target_mute(target, "drop", lambda: unmapped)(pts_)
    assert list(drop) == [False, True]
    pick = pallet_target_mute(target, "pick", lambda: unmapped)(pts_)
    assert list(pick) == [True, True]
    s = SafetyScanner(L, W)
    s.front_extra = 0.3
    s.mute = pallet_target_mute(target, "drop", lambda: unmapped)
    assert s.apply(0.0, pts_, 0.12, 0.0, 0.12, unmapped=unmapped) == (0.0, 0.0)


def test_a_person_beside_the_body_caps_the_speed_until_the_robot_has_passed():
    """Regression (close-pass diagnosis): people who had stepped aside for a robot were passed at
    1 m/s, 15-20 cm from its side. Ahead they slowed it down; once level with it, nothing did."""
    s = SafetyScanner(L, W)
    beside = _person(-0.3, W / 2 + 0.45)  # level with the body, 0.2 m from its side
    assert s.apply(0.0, beside, 1.0, 0.0, 1.0, unmapped=np.ones(len(beside), bool)) == (0.3, 0.0)
    assert s.state == "warning"
    # a rack at the same distance does not slow it down; neither does a person 0.6 m away
    assert s.apply(1.0, beside, 1.0, 0.0, 1.0, unmapped=np.zeros(len(beside), bool)) == (1.0, 0.0)
    far = _person(-0.3, W / 2 + 0.6 + 0.25)
    assert s.apply(2.0, far, 1.0, 0.0, 1.0, unmapped=np.ones(len(far), bool)) == (1.0, 0.0)
    # passed: behind the rear it no longer matters
    behind = _person(-L / 2 - 0.4, W / 2 + 0.3)
    assert s.apply(3.0, behind, 1.0, 0.0, 1.0, unmapped=np.ones(len(behind), bool)) == (1.0, 0.0)
