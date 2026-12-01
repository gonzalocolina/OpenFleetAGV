import json
import math
import subprocess
import sys

import numpy as np
import pytest

from openfleet.vision.camera import encode_jpeg_with_detections
from openfleet.vision.camera_model import (
    CLASSES,
    DEFAULT_INTRINSICS,
    KEYPOINT_FLIP,
    KEYPOINTS_3D,
    CameraMount,
    load_points,
    project_points,
)
from openfleet.vision.perception import (
    DEFAULT_MODEL,
    Detection,
    Perception,
    decode,
    estimate_load_pose,
    ground_position,
)
from openfleet.vision.targets import encode

MOUNT = CameraMount(0.0, 0.35)


def synthetic_object(cls: str, pose: tuple[float, float, float]) -> dict:
    uv, _ = project_points(load_points(cls, *pose), DEFAULT_INTRINSICS, MOUNT)
    lo, hi = uv.min(0), uv.max(0)
    box = [float(max(lo[0], 0)), float(max(lo[1], 0)), float(min(hi[0], 319)), float(min(hi[1], 239))]
    return {"cls": CLASSES.index(cls), "bbox": box, "vis": 1.0, "kp": uv, "kpv": [2] * len(uv)}


def as_network_output(targets: dict) -> dict:
    """Turn training targets into the maps a perfect network would produce."""
    out = {k: targets[k] for k in ("heat", "wh", "off", "kps", "kpvis", "kpheat")}
    out["kpoff"] = targets["kpoff"]
    return out


def test_decode_recovers_encoded_objects():
    objects = [
        synthetic_object("pallet", (2.5, 0.4, 0.15)),
        synthetic_object("cart", (3.0, -0.9, -0.3)),
        {"cls": CLASSES.index("person"), "bbox": [20.0, 60.0, 50.0, 170.0], "vis": 1.0},
    ]
    dets = decode(as_network_output(encode(objects, 320, 240)), conf_threshold=0.9)
    assert sorted(d.cls for d in dets) == ["cart", "pallet", "person"]
    for obj in objects:
        det = next(d for d in dets if d.cls == CLASSES[obj["cls"]])
        assert np.allclose(det.bbox, obj["bbox"], atol=0.1)
        if "kp" in obj:
            assert np.allclose(det.keypoints, obj["kp"], atol=0.1)
            assert det.kp_conf.min() > 0.9
        else:
            assert det.keypoints is None


def test_decode_ignores_barely_visible_objects():
    obj = {"cls": 2, "bbox": [10.0, 10.0, 60.0, 90.0], "vis": 0.05}
    targets = encode([obj], 320, 240)
    assert targets["heat"].max() == 0 and targets["heat_ignore"].sum() > 0
    assert decode(as_network_output(targets), conf_threshold=0.3) == []


@pytest.mark.parametrize("cls", ["pallet", "cart"])
def test_pose_is_robust_to_pixel_noise_and_one_outlier(cls):
    truth = (2.2, 0.3, 0.2)
    uv, _ = project_points(load_points(cls, *truth), DEFAULT_INTRINSICS, MOUNT)
    rng = np.random.default_rng(3)
    noisy = uv + rng.normal(0, 0.4, uv.shape)
    noisy[2] += (25.0, -18.0)
    conf = np.ones(len(uv))
    conf[2] = 0.4
    pose, quality = estimate_load_pose(
        Detection(cls, 1.0, (0, 0, 10, 10), noisy, conf), DEFAULT_INTRINSICS, MOUNT
    )
    assert math.hypot(pose.x - truth[0], pose.y - truth[1]) < 0.12
    assert abs(pose.theta - truth[2]) < math.radians(8)
    assert 0 < quality <= 1


def test_pose_without_usable_keypoints_has_zero_quality():
    n = len(KEYPOINTS_3D["pallet"])
    det = Detection("pallet", 0.5, (150, 150, 190, 170), np.zeros((n, 2)), np.zeros(n))
    _, quality = estimate_load_pose(det, DEFAULT_INTRINSICS, MOUNT)
    assert quality == 0.0
    with pytest.raises(ValueError):
        estimate_load_pose(Detection("person", 1.0, (0, 0, 1, 1)), DEFAULT_INTRINSICS, MOUNT)


def test_ground_position():
    uv, _ = project_points(np.array([[3.0, -0.8, 0.0]]), DEFAULT_INTRINSICS, MOUNT)
    u, v = uv[0]
    x, y = ground_position(Detection("person", 1.0, (u - 10, v - 80, u + 10, v)), DEFAULT_INTRINSICS, MOUNT)
    assert (x, y) == pytest.approx((3.0, -0.8), abs=1e-6)
    assert ground_position(Detection("person", 1.0, (0, 0, 10, 20)), DEFAULT_INTRINSICS, MOUNT) is None


def test_robot_facing_api():
    """The calls made by the onboard agent: methods on `Perception` with None conventions."""
    perception = Perception("does-not-exist.onnx")  # geometry needs no model
    truth = (2.0, 0.1, 0.05)
    obj = synthetic_object("pallet", truth)
    det = Detection("pallet", 0.9, tuple(obj["bbox"]), obj["kp"], np.ones(len(obj["kp"])))
    pose, quality = perception.estimate_load_pose(det, DEFAULT_INTRINSICS, MOUNT)
    assert (pose.x, pose.y, pose.theta) == pytest.approx(truth, abs=1e-3)
    assert quality > 0.5
    n = len(KEYPOINTS_3D["pallet"])
    blind = Detection("pallet", 0.5, (150, 150, 190, 170), np.zeros((n, 2)), np.zeros(n))
    assert perception.estimate_load_pose(blind, DEFAULT_INTRINSICS, MOUNT) == (None, 0.0)
    person = Detection("person", 0.9, (0, 0, 10, 20))  # box entirely above the horizon
    assert perception.ground_position(person, DEFAULT_INTRINSICS, MOUNT) == (None, None)
    image = np.zeros((240, 320, 3), np.uint8)
    assert encode_jpeg_with_detections(image, [det, person])[:2] == b"\xff\xd8"


def test_flip_permutation_matches_mirrored_geometry():
    for cls, perm in KEYPOINT_FLIP.items():
        mirrored = KEYPOINTS_3D[cls] * np.array([1.0, -1.0, 1.0])
        assert np.allclose(mirrored[list(perm)], KEYPOINTS_3D[cls])


def test_runtime_does_not_import_torch():
    code = "import sys, openfleet.vision.perception, openfleet.vision.camera; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_missing_model_is_reported(tmp_path):
    perception = Perception(tmp_path / "nope.onnx")
    assert not perception.available
    with pytest.raises(FileNotFoundError):
        perception.detect(np.zeros((240, 320, 3), np.uint8))


needs_model = pytest.mark.skipif(
    not DEFAULT_MODEL.is_file(), reason="models/vision/detector.onnx not present"
)


@needs_model
def test_model_metadata_matches_code():
    meta = json.loads(DEFAULT_MODEL.with_suffix(".json").read_text())
    assert meta["classes"] == list(CLASSES)
    assert meta["input"]["width"] == DEFAULT_INTRINSICS.width
    assert DEFAULT_MODEL.stat().st_size < 20e6


@needs_model
def test_model_finds_a_pallet_and_docks_to_it():
    from test_render import make_world, place

    from openfleet.vision.camera import RobotCamera

    world = make_world()
    load = place(world, "AMR-01", "DOCK_2", 1.5, 0.15, 3.0)
    camera = RobotCamera(world, "AMR-01")
    img, _ = camera.capture(ground_truth=False)
    dets = [d for d in Perception().detect(img) if d.cls == "pallet"]
    assert dets
    pose, quality = estimate_load_pose(max(dets, key=lambda d: d.conf), camera.intrinsics, camera.mount)
    truth = load.pose.relative_to(world.robots["AMR-01"].pose)
    assert math.hypot(pose.x - truth.x, pose.y - truth.y) < 0.15
    assert quality > 0.1
