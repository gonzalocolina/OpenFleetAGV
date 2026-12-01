import math

import numpy as np
import pytest

from openfleet.common.geometry import Pose2D
from openfleet.common.specs import DEFAULT_FLEET
from openfleet.sim.world import World
from openfleet.vision.camera import RobotCamera, draw_detections, encode_jpeg
from openfleet.vision.camera_model import CameraIntrinsics, load_points, project_points
from openfleet.vision.perception import Detection, estimate_load_pose
from openfleet.vision.render import Renderer, WorldScene, render_view
from openfleet.world.layout import default_layout


def make_world(seed: int = 0) -> World:
    """World with no moving actors in the way and one robot in front of each load."""
    world = World(default_layout(), DEFAULT_FLEET, seed=seed, n_humans=1, n_forklifts=0)
    world.humans[0].x, world.humans[0].y = 48.0, 2.0
    world.spawn_load("DOCK_2", "pallet", jitter=False)
    world.spawn_load("KIT_1", "cart", jitter=False)
    return world


def place(
    world: World,
    robot_id: str,
    station: str,
    face_distance: float,
    lateral: float = 0.0,
    yaw_deg: float = 0.0,
):
    load = world.load_at(station)
    half = 0.6 if load.kind == "pallet" else 0.5
    cam_x = world.robots[robot_id].spec.camera_x
    approach = Pose2D(load.pose.x, load.pose.y, load.pose.theta)
    cam = approach.compose(Pose2D(-(half + face_distance), lateral, math.radians(yaw_deg)))
    world.robots[robot_id].pose = cam.compose(Pose2D(-cam_x, 0.0, 0.0))
    return load


CASES = [("AMR-01", "DOCK_2"), ("CRT-01", "KIT_1")]


def test_output_shape_and_determinism():
    world = make_world()
    place(world, "AMR-01", "DOCK_2", 2.0)
    a, gt = render_view(world, "AMR-01", rng=np.random.default_rng(1))
    b, _ = render_view(world, "AMR-01", rng=np.random.default_rng(1))
    assert a.shape == (240, 320, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert a.std() > 5
    assert {ann.cls for ann in gt.annotations} >= {"pallet"}


def test_custom_resolution():
    world = make_world()
    intr = CameraIntrinsics.from_hfov(160, 120, 90.0)
    img, _ = render_view(world, "AMR-01", intr)
    assert img.shape == (120, 160, 3)


@pytest.mark.parametrize("robot_id,station", CASES)
def test_pose_from_ground_truth_keypoints(robot_id, station):
    world = make_world()
    scene, renderer = WorldScene(world), Renderer()
    for dist, lateral, yaw in [(1.4, 0.0, 0.0), (2.5, 0.35, -8.0), (3.5, -0.5, 6.0)]:
        load = place(world, robot_id, station, dist, lateral, yaw)
        _, gt = render_view(world, robot_id, scene_cache=scene, renderer=renderer)
        ann = next(a for a in gt.annotations if a.id == load.id)
        visible = ann.kp_vis > 0
        assert visible.sum() >= 4

        # annotated pixels are the projection of the 3D keypoints under the ground-truth pose
        x, y, th = ann.pose
        uv, depth = project_points(load_points(ann.cls, x, y, th), gt.intrinsics, gt.true_mount)
        assert np.all(depth > 0)
        assert np.allclose(uv, ann.keypoints, atol=0.05)

        det = Detection(ann.cls, 1.0, ann.bbox, ann.keypoints, visible.astype(float))
        pose, quality = estimate_load_pose(det, gt.intrinsics, gt.true_mount)
        truth = load.pose.relative_to(world.robots[robot_id].pose)
        assert math.hypot(pose.x - truth.x, pose.y - truth.y) < 0.01
        assert abs(math.remainder(pose.theta - th, 2 * math.pi)) < math.radians(0.5)
        assert quality > 0.5


def test_pallet_ambiguity_resolved_towards_camera():
    world = make_world()
    load = place(world, "AMR-01", "DOCK_2", 2.0)
    load.pose = Pose2D(load.pose.x, load.pose.y, load.pose.theta + math.pi)  # same wood, other way round
    _, gt = render_view(world, "AMR-01")
    ann = next(a for a in gt.annotations if a.id == load.id)
    assert abs(ann.pose[2]) < math.radians(5)


def test_visibility_drops_when_occluded_and_truncated():
    world = make_world()
    load = place(world, "AMR-01", "DOCK_2", 3.0)
    robot = world.robots["AMR-01"].pose

    def visibility() -> tuple[float, int]:
        _, gt = render_view(world, "AMR-01")
        ann = next((a for a in gt.annotations if a.id == load.id), None)
        return (0.0, 0) if ann is None else (ann.visibility, int((ann.kp_vis == 2).sum()))

    clear, kp_clear = visibility()
    blocker = world.robots["AMR-02"]
    blocker.pose = robot.compose(Pose2D(1.6, 0.35, 0.0))  # partially in the way
    partial, kp_partial = visibility()
    blocker.pose = Pose2D(2.0, 20.0, 0.0)
    world.robots["AMR-01"].pose = Pose2D(robot.x, robot.y, robot.theta + math.radians(35))
    turned, _ = visibility()
    assert partial < clear
    assert kp_partial < kp_clear
    assert turned < clear


def test_robot_camera_and_overlay():
    world = make_world()
    place(world, "CRT-01", "KIT_1", 2.0)
    camera = RobotCamera(world, "CRT-01")
    img, gt = camera.capture()
    assert img.shape == (240, 320, 3)
    ann = next(a for a in gt.annotations if a.cls == "cart")
    det = Detection("cart", 0.9, ann.bbox, ann.keypoints, (ann.kp_vis > 0).astype(float))
    pose = estimate_load_pose(det, camera.intrinsics, camera.mount)
    drawn = draw_detections(img, [det], {0: pose}, camera.intrinsics, camera.mount)
    assert drawn.shape == img.shape and not np.array_equal(drawn, img)
    assert encode_jpeg(drawn)[:2] == b"\xff\xd8"


def test_own_carried_load_is_hidden():
    world = make_world()
    load = place(world, "AMR-01", "DOCK_2", 2.0)
    load.carried_by = "AMR-01"
    _, gt = render_view(world, "AMR-01")
    assert load.id not in {a.id for a in gt.annotations}
