"""Regression scenarios for the ways the full simulation used to get stuck.

Each one rebuilds, in isolation, a situation found by diagnosing a stalled benchmark run.
"""

import math

import pytest

from openfleet.common.geometry import Pose2D
from openfleet.sim.world import World
from openfleet.world.layout import default_layout


def dock_world() -> tuple[World, object]:
    layout = default_layout()
    w = World(layout, [("AMR-03", "pallet")], seed=0, n_humans=2, n_forklifts=0, start_nodes=["DOCK_2"])
    r = w.robots["AMR-03"]
    r.pose = Pose2D(14.0, 4.24, math.radians(-149))  # turning on the spot at the dock
    w.spawn_load("DOCK_2", jitter=False)
    return w, r


@pytest.mark.parametrize("goal", [(14.2, 5.6), (11.0, 3.0), (14.0, 6.5), (12.0, 5.5), (16.0, 5.5)])
def test_people_pinned_between_a_robot_and_a_pallet_walk_away(goal):
    """Seed 1 of the old benchmark: two people walking along the docks met a pallet robot turning
    on the spot at DOCK_2 and ended up between it and the pallet, inside its turning circle. They
    waited for it while its protective field waited for them; nothing moved for the rest of the hour."""
    w, r = dock_world()
    for h, (x, y) in zip(w.humans, [(13.82, 3.11), (13.83, 3.13)], strict=True):
        h.x, h.y, h.wait, h.path, h.yield_to = x, y, 0.0, [goal], None
        h.theta = math.atan2(goal[1] - y, goal[0] - x)
    for _ in range(int(30 / 0.05)):  # the robot does not move: its protective field is occupied
        for h in w.humans:
            h.step(0.05, w)
    gaps = [math.hypot(h.x - r.pose.x, h.y - r.pose.y) - r.radius for h in w.humans]
    assert min(gaps) > 0.2, gaps  # out of the turning circle: the robot can turn again


def test_people_do_not_leave_a_robot_that_is_driving_past():
    """The escape rule is for robots standing still; next to a moving robot people keep yielding."""
    w, r = dock_world()
    h = w.humans[0]
    h.x, h.y, h.wait, h.path = 13.82, 3.11, 5.0, []
    r.v = 0.3
    x0, y0 = h.x, h.y
    for _ in range(int(8 / 0.05)):
        h.step(0.05, w)
    assert h.pinned_for == 0.0
    assert math.hypot(h.x - x0, h.y - y0) < 1e-9 or h.yield_to is not None


@pytest.mark.parametrize(
    "start,goal",
    [((17.68, 4.87), (17.6, 7.3)), ((17.53, 5.51), (17.6, 8.1)), ((18.7, 7.4), (17.0, 4.6))],
)
def test_people_walk_around_a_robot_standing_in_their_way(start, goal):
    """Seed 3 of the 16-seed benchmark: a pallet robot stopped on the crossing at SC because people
    were in its protective field; their walkway led straight through it. They stopped in front of it,
    stepped aside to let it pass and tried again, for 48 minutes. People walk round a parked vehicle."""
    layout = default_layout()
    w = World(layout, [("AMR-02", "pallet")], seed=0, n_humans=1, n_forklifts=0, start_nodes=["SC"])
    r = w.robots["AMR-02"]
    r.pose = Pose2D(18.13, 6.23, -1.11)
    h = w.humans[0]
    h.x, h.y = start
    h.wait, h.path, h.yield_to = 0.0, [goal], None
    from openfleet.sim.world import _point_in_poly_dist

    ux, uy = goal[0] - start[0], goal[1] - start[1]
    closest = math.inf
    for _ in range(int(30 / 0.05)):  # the robot does not move: its protective field is occupied
        h.step(0.05, w)
        closest = min(closest, _point_in_poly_dist(r.footprint(), h.x, h.y))
        if not h.path:
            break
    assert not h.path, (h.x, h.y)  # walked on instead of waiting
    # ... and ended up past the robot, without ever touching it
    assert (h.x - r.pose.x) * ux + (h.y - r.pose.y) * uy > 0
    assert closest > 0.3


def test_people_stop_yielding_to_a_robot_that_waits_for_them():
    """Seed 11 (30 min runs): a loaded pallet robot stopped at the NC corner for a person standing in
    front-left of it, inside the area its body would sweep through the bend. The person had stepped
    aside to let it pass and kept waiting; after 25 s they tried to walk on, met the robot again and
    stepped aside again, for 17 minutes. A machine that stays put for a while is walked round."""
    layout = default_layout()
    w = World(layout, [("AMR-02", "pallet")], seed=0, n_humans=1, n_forklifts=0, start_nodes=["NC"])
    r = w.robots["AMR-02"]
    r.pose = Pose2D(18.30, 24.96, math.radians(-98))
    h = w.humans[0]
    h.x, h.y = 18.43, 23.03
    h.wait, h.path = 0.0, [(18.0, 23.9)]
    h.yield_to, h.arrived_aside = "AMR-02", True
    from openfleet.sim.world import _point_in_poly_dist

    cleared_at = None
    for k in range(int(60 / 0.05)):  # the robot does not move: the person is in its way
        h.step(0.05, w)
        if _point_in_poly_dist(r.footprint(), h.x, h.y) > 1.5:
            cleared_at = k * 0.05
            break
    assert cleared_at is not None and cleared_at < 40.0, (h.x, h.y, h.yield_to)


def test_a_person_boxed_in_behind_a_reversing_robot_steps_back_out_of_its_way():
    """Seed 14 (16-seed run): a cart robot backing out of the line-side supermarket stopped for a
    person behind it. The person wanted to walk south past its rear, had a pallet robot waiting at
    the line on the other side, found no way round, and stepped "aside" onto the same spot again
    and again, 0.45 m from the robot: it waited for them for the rest of the hour.
    Poses taken from that run at t = 305 s. In isolation the person sometimes finds a way out even
    without the fix (the exact lock depended on the rest of that run's state, and was checked by
    replaying a snapshot of it); this test pins down that they do get out of the robot's field."""
    layout = default_layout()
    w = World(
        layout,
        [("CRT-02", "cart"), ("AMR-02", "pallet")],
        seed=0,
        n_humans=1,
        n_forklifts=0,
        start_nodes=["LS2", "L3"],
    )
    w.spawn_load("SUP_2", jitter=False).pose = Pose2D(34.97884, 19.49763, -3.13910)
    w.spawn_load("LINE_3", jitter=False).pose = Pose2D(41.41601, 21.00923, 0.00123)
    cart, amr = w.robots["CRT-02"], w.robots["AMR-02"]
    cart.pose = Pose2D(36.76933, 19.50209, -3.13910)
    amr.pose = Pose2D(38.72226, 21.00590, 0.00123)
    h = w.humans[0]
    h.x, h.y, h.theta = 37.69289, 20.00068, -1.56830
    h.speed, h.wait, h.v = 0.98, 0.0, 0.0
    h.path = [(37.69724, 18.25440), (35.62198, 21.65650), (36.76576, 22.78490), (40.27665, 24.83624)]
    h.yield_to, h.blocked_for, h.pinned_for = "CRT-02", 0.86, 3.95
    h.no_yield_to, h.no_yield_for = "AMR-02", 0.95
    from openfleet.sim.world import _point_in_poly_dist

    gaps = []
    for _ in range(int(20 / 0.05)):  # neither robot moves
        h.step(0.05, w)
        gaps.append(_point_in_poly_dist(cart.footprint(), h.x, h.y))
    assert max(gaps) > 0.8, (h.x, h.y, h.path[:3])  # out of the reversing robot's field
