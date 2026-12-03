"""Unit tests of the emulated safety scanner (speed-dependent fields, stops, muting)."""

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
    """Seen at higher load: a robot turning left at 0.4 m/s and 0.36 rad/s swung its rear to the
    right into a person standing there; the straight field never looked there."""
    s = SafetyScanner(L, W)
    person = pts((-0.7, -0.75))  # beside the rear, on the right
    unmapped = np.array([True])
    assert s.apply(0.0, person, 0.4, 0.0, 0.4, unmapped=unmapped) == (0.4, 0.0)  # driving straight
    assert s.apply(1.0, person, 0.4, 0.36, 0.4, unmapped=unmapped) == (0.0, 0.0)  # turning left
    assert s.state == "protective"


def test_the_inside_of_a_bend_and_racks_do_not_stop_a_turning_robot():
    s = SafetyScanner(L, W)
    left_rear = pts((-0.7, 0.75))  # inside of a left turn: the rear moves away from it
    assert s.apply(0.0, left_rear, 0.4, 0.36, 0.4, unmapped=np.array([True])) == (0.4, 0.36)
    rack = pts((-0.7, -0.75))
    assert s.apply(1.0, rack, 0.4, 0.36, 0.4, unmapped=np.array([False])) == (0.4, 0.36)
