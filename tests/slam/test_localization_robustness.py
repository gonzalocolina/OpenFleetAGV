"""Unmapped objects around the robot must not make the pose jump."""

import math

import numpy as np
import pytest

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.robot.slam.localization import Localizer
from openfleet.robot.slam.map_io import FREE, OCCUPIED, GridMap
from openfleet.sim.agents import Human
from openfleet.sim.world import Load, World
from openfleet.world.layout import default_layout

RES = 0.05
DT = 0.1


@pytest.fixture(scope="module")
def layout():
    return default_layout()


@pytest.fixture(scope="module")
def layout_map(layout):
    margin = int(0.3 / RES)
    occupied = np.pad(layout.occupancy_grid(RES).astype(bool), margin, constant_values=True)
    return GridMap(np.where(occupied, OCCUPIED, FREE).astype(np.int8), RES, (-margin * RES, -margin * RES))


class Run:
    """One robot in an otherwise empty hall, localising from a known start."""

    def __init__(self, layout, grid, node="S2", seed=0):
        self.world = World(layout, [("R", "cart")], seed=seed, n_humans=0, n_forklifts=0, start_nodes=[node])
        self.robot = self.world.robots["R"]
        self.localizer = Localizer(grid, initial_pose=self.robot.pose, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.pose = self.robot.pose
        self.offset = Pose2D()

    def slip(self, jump: Pose2D):
        """From the next step on, odometry claims the robot also moved by `jump`."""
        now = self.world.odometry("R")
        self.offset = now.compose(jump).compose(now.inverse())

    def step(self, seconds, v=0.0, corrupt=None):
        """Returns the largest position error seen."""
        worst = 0.0
        for _ in range(int(round(seconds / DT))):
            self.world.set_cmd("R", v, 0.0)
            self.world.step(DT)
            angles, ranges = self.world.lidar_scan("R")
            if corrupt is not None:
                ranges = corrupt(angles, ranges, self.rng)
            odom = self.offset.compose(self.world.odometry("R"))
            self.pose, _, self.confidence = self.localizer.update(odom, angles, ranges, self.world.t)
            worst = max(worst, self.error())
        return worst

    def error(self):
        return self.pose.distance_to(self.robot.pose)


def blocked(fraction, low, high):
    """Replace a front sector holding `fraction` of the beams by returns off unmapped things."""

    def corrupt(angles, ranges, rng):
        out = ranges.copy()
        sector = np.abs(angles) < math.pi * fraction
        out[sector] = rng.uniform(low, high, sector.sum())
        return out

    return corrupt


def test_occluded_scan_near_the_robot_does_not_make_the_pose_jump(layout, layout_map):
    run = Run(layout, layout_map)
    assert run.step(3.0, v=0.5) < 0.08

    # a pallet 0.3 m in front of the lidar and people all around, robot standing still
    here = run.robot.pose
    face = here.compose(Pose2D(0.3 + 0.4, 0.0, math.pi / 2))
    run.world.loads["P"] = Load("P", "pallet", face)
    for i in range(5):
        person = Human(f"H{i}", layout, next(iter(layout.ped_nodes)), run.rng)
        bearing = here.theta + math.radians(70 + 55 * i)
        person.x, person.y = here.x + 0.9 * math.cos(bearing), here.y + 0.9 * math.sin(bearing)
        person.wait = 1e9
        run.world.humans.append(person)
    before = run.step(DT)
    frozen = run.pose
    assert run.step(8.0) < 0.08 and before < 0.08
    assert run.pose.distance_to(frozen) < 1e-6  # standing still: nothing moves the estimate

    # backing away with the pallet and the people still in view
    assert run.step(5.0, v=-0.2) < 0.1
    assert run.localizer.relocations == 0
    assert run.localizer.mode == "tracking"


@pytest.mark.parametrize(("fraction", "low", "high"), [(0.6, 0.2, 0.9), (0.95, 0.6, 3.0)])
def test_mostly_blocked_scans_while_moving_never_relocate(layout, layout_map, fraction, low, high):
    run = Run(layout, layout_map)
    run.step(2.0, v=0.6)
    assert run.step(9.0, v=0.6, corrupt=blocked(fraction, low, high)) < 0.3
    assert run.localizer.relocations == 0
    run.step(3.0, v=0.6)  # clean scans again
    assert run.error() < 0.08


def test_kidnapped_robot_is_only_searched_for_once_it_moves(layout, layout_map):
    run = Run(layout, layout_map)
    run.step(2.0, v=0.5)
    run.robot.pose = Pose2D(37.0, 7.0, math.pi / 2)  # carried to the line-side corridor
    run.robot.v = 0.0
    run.step(6.0)
    assert run.localizer.recoveries == 0  # standing still is never a reason to relocalise

    run.step(14.0, v=0.7)
    assert run.localizer.relocations >= 1
    assert run.error() < 0.1
    assert abs(wrap_angle(run.pose.theta - run.robot.pose.theta)) < math.radians(2)
    assert run.confidence > 0.7


@pytest.mark.parametrize(("metres", "degrees"), [(0.3, 4.0), (1.5, 15.0)])
def test_odometry_slip_is_corrected_while_driving(layout, layout_map, metres, degrees):
    run = Run(layout, layout_map)
    run.step(2.0, v=0.6)
    run.slip(Pose2D(metres * 0.8, metres * 0.6, math.radians(degrees)))
    run.step(DT, v=0.6)
    assert run.error() > 0.8 * metres
    run.step(14.0, v=0.6)
    assert run.error() < 0.08


def test_offset_initial_pose_is_corrected_before_driving_off(layout, layout_map):
    run = Run(layout, layout_map, node="N1")
    truth = run.robot.pose
    run.localizer.reset(Pose2D(truth.x + 0.25, truth.y, truth.theta))
    run.step(0.5)
    assert run.error() < 0.08
