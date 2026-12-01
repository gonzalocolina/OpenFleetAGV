import math

import numpy as np
import pytest

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.robot.slam.localization import Localizer
from openfleet.robot.slam.map_io import FREE, OCCUPIED, GridMap
from openfleet.sim.world import World
from openfleet.world.layout import default_layout

RES = 0.05


@pytest.fixture(scope="module")
def layout():
    return default_layout()


@pytest.fixture(scope="module")
def layout_map(layout):
    """Map drawn from the layout itself, so the test does not depend on a mapping run."""
    margin = int(0.3 / RES)
    occupied = np.pad(layout.occupancy_grid(RES).astype(bool), margin, constant_values=True)
    return GridMap(np.where(occupied, OCCUPIED, FREE).astype(np.int8), RES, (-margin * RES, -margin * RES))


def drive(layout, localizer, world, steps, v=0.8, w=0.1):
    errors = []
    for step in range(steps):
        world.set_cmd("R", v, w if step > 40 else 0.0)
        world.step(0.05)
        if step % 2 == 0:
            angles, ranges = world.lidar_scan("R")
            pose, cov, confidence = localizer.update(world.odometry("R"), angles, ranges, world.t)
            truth = world.robots["R"].pose
            errors.append((pose.distance_to(truth), abs(wrap_angle(pose.theta - truth.theta))))
    return np.array(errors), cov, confidence


def test_converges_from_a_close_initial_guess(layout, layout_map):
    world = World(layout, [("R", "cart")], seed=4, n_humans=6, n_forklifts=1, start_nodes=["SW"])
    truth = world.robots["R"].pose
    guess = Pose2D(truth.x + 0.25, truth.y - 0.2, truth.theta + math.radians(6))
    localizer = Localizer(layout_map, initial_pose=guess, seed=0)
    errors, cov, confidence = drive(layout, localizer, world, 160, w=0.0)
    assert errors[-30:, 0].max() < 0.08
    assert errors[-30:, 1].max() < math.radians(1.0)
    assert confidence > 0.7
    assert cov.shape == (3, 3) and np.all(np.linalg.eigvalsh(cov) > 0)


def test_global_localisation(layout, layout_map):
    world = World(layout, [("R", "cart")], seed=7, n_humans=4, n_forklifts=1, start_nodes=["NK"])
    localizer = Localizer(layout_map, initial_pose=None, seed=0)
    errors, _, confidence = drive(layout, localizer, world, 160, v=0.5, w=0.0)
    assert localizer.mode == "tracking"
    assert errors[-20:, 0].max() < 0.1
    assert confidence > 0.7
