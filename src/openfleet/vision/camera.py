"""Onboard camera of a simulated robot, plus drawing/JPEG helpers for the dashboard."""

from __future__ import annotations

import math
import weakref
import zlib
from collections.abc import Iterable

import cv2
import numpy as np

from openfleet.vision.camera_model import (
    DEFAULT_INTRINSICS,
    CameraIntrinsics,
    CameraMount,
    project_points,
)
from openfleet.vision.render import (
    DomainParams,
    Effects,
    FrameGT,
    Renderer,
    WorldScene,
    mount_for,
    render_scene,
)

_SCENES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # world -> {seed: WorldScene}

CLASS_COLORS = {  # BGR
    "pallet": (0, 200, 255),
    "cart": (255, 180, 0),
    "person": (60, 60, 255),
    "forklift": (255, 60, 200),
    "robot": (80, 220, 80),
}


def shared_scene(world, appearance_seed: int = 0) -> WorldScene:
    """One cached `WorldScene` per world, shared by every robot camera."""
    per_world = _SCENES.setdefault(world, {})
    if appearance_seed not in per_world:
        # the cache must not keep the world alive, otherwise the weak key never expires
        per_world[appearance_seed] = WorldScene(weakref.proxy(world), appearance_seed)
    return per_world[appearance_seed]


class RobotCamera:
    """`capture()` -> (BGR image, ground truth) of what robot `robot_id` sees right now.

    The ground truth is for evaluation only; the onboard stack must use the image,
    `intrinsics` and the nominal `mount`. Each robot gets a small fixed calibration
    error (pitch, roll, height) like a real installation.
    """

    def __init__(
        self,
        world,
        robot_id: str,
        intrinsics: CameraIntrinsics = DEFAULT_INTRINSICS,
        appearance_seed: int = 0,
        seed: int = 0,
        params: DomainParams | None = None,
    ) -> None:
        self.world = world
        self.robot_id = robot_id
        self.intrinsics = intrinsics
        self.scene = shared_scene(world, appearance_seed)
        self.renderer = Renderer(intrinsics)
        self.rng = np.random.default_rng((seed, zlib.crc32(robot_id.encode())))
        if params is None:
            params = DomainParams(
                effects=Effects(noise_sigma=1.0),  # a clean view: no camera processing
                pitch=float(self.rng.normal(0, 0.003)),
                roll=float(self.rng.normal(0, 0.002)),
                height_offset=float(self.rng.normal(0, 0.004)),
            )
        self.params = params
        self.last_full: np.ndarray | None = None

    @property
    def mount(self) -> CameraMount:
        return mount_for(self.world.robots[self.robot_id].spec.kind)

    def capture(self, ground_truth: bool = True) -> tuple[np.ndarray, FrameGT]:
        """Image at `intrinsics` resolution (what perception runs on) and the ground truth.

        The full sensor frame (twice the resolution with the shaded renderer) is kept in
        `last_full` for display."""
        robot = self.world.robots[self.robot_id]
        scene = self.scene.build(self.robot_id)
        img, gt, self.last_full = render_scene(
            self.renderer,
            scene,
            robot.pose,
            self.mount,
            self.params,
            self.rng,
            ground_truth=ground_truth,
            sensor=True,
        )
        return img, gt


def draw_detections(
    image: np.ndarray,
    detections: Iterable,
    poses: dict[int, tuple] | None = None,
    intrinsics: CameraIntrinsics = DEFAULT_INTRINSICS,
    mount: CameraMount | None = None,
    scale: int = 1,
) -> np.ndarray:
    """Copy of `image` with boxes, labels and keypoints.

    `detections` are `perception.Detection`-like objects in `intrinsics` pixels. `poses`
    maps a detection index to (Pose2D, quality) from `estimate_load_pose`; with `mount`
    given, the estimated footprint and heading are projected onto the floor as well.
    The output is `scale` times the detection frame: an image at that size (the full
    sensor frame) is drawn on as it is, a smaller one is enlarged first.
    """
    out = image.copy()
    if scale == 1 and out.shape[1] > intrinsics.width:  # full sensor frame
        scale = round(out.shape[1] / intrinsics.width)
    if out.shape[1] != intrinsics.width * scale:
        out = cv2.resize(
            out, (intrinsics.width * scale, intrinsics.height * scale), interpolation=cv2.INTER_LINEAR
        )
    for i, det in enumerate(detections):
        color = CLASS_COLORS.get(det.cls, (255, 255, 255))
        x0, y0, x1, y1 = (int(round(v * scale)) for v in det.bbox)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        label = f"{det.cls} {det.conf:.2f}"
        if det.keypoints is not None and det.kp_conf is not None:
            for (u, v), c in zip(det.keypoints, det.kp_conf, strict=False):
                if c > 0.3:
                    cv2.circle(
                        out, (int(round(u * scale)), int(round(v * scale))), 2 * scale, color, -1, cv2.LINE_AA
                    )
        if poses and i in poses:
            pose, _quality = poses[i]
            label += f" {math.hypot(pose.x, pose.y):.2f}m {math.degrees(pose.theta):+.0f}deg"
            if mount is not None:
                length = 1.2 if det.cls == "pallet" else 1.0
                local = np.array(
                    [[length / 2, 0.4], [-length / 2, 0.4], [-length / 2, -0.4], [length / 2, -0.4]]
                )
                floor = np.c_[pose.transform_points(local), np.zeros(4)]
                uv, z = project_points(floor, intrinsics, mount)
                if (z > 0.1).all():
                    pts = np.rint(uv * scale).astype(np.int32)
                    cv2.polylines(out, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
        font = 0.35 if scale == 1 else 0.45
        ty = y0 - 3 if y0 > 12 else y0 + 11 + (4 if scale > 1 else 0)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        cv2.rectangle(out, (x0, ty - th - 2), (x0 + tw + 2, ty + 2), (0, 0, 0), -1)
        cv2.putText(out, label, (x0 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, font, color, 1, cv2.LINE_AA)
    return out


def encode_jpeg(image: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_jpeg_with_detections(
    image: np.ndarray, detections: Iterable, quality: int = 80, scale: int = 1
) -> bytes:
    """Dashboard camera view: boxes and keypoints drawn on `image`, JPEG-encoded."""
    return encode_jpeg(draw_detections(image, detections, scale=scale), quality)
