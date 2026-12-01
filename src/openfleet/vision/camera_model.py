"""Pinhole camera model, class list and load keypoint definitions (numpy only).

Frames
  * map: x east, y north, z up. Robot: x forward, y left, z up.
  * camera (OpenCV): x right, y down, z forward. The camera looks along robot +x.
  * load: origin on the floor under the load centre, x along the load length.

Load keypoints are defined in the *canonical* load frame: the end the camera is
looking at is at x = -length/2, so canonical +x points away from the camera (the
direction in which forks / the under-ride robot enter). "left"/"right" are as
seen in the image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CLASSES: tuple[str, ...] = ("pallet", "cart", "person", "forklift", "robot")
LOAD_CLASSES: tuple[str, ...] = ("pallet", "cart")

_PAL_X, _PAL_Y, _PAL_Z = 0.6, 0.4, 0.144
_POCKET_Y, _POCKET_Z = 0.18625, 0.05
_LEG_X, _LEG_Y, _CART_Z = 0.45, 0.35, 0.9

KEYPOINT_NAMES: dict[str, tuple[str, ...]] = {
    # the four corners of the entry face and the centres of its two fork pockets
    "pallet": ("top_left", "top_right", "bottom_right", "bottom_left", "pocket_left", "pocket_right"),
    # the four legs (floor and top frame level): non-planar, spread over the whole footprint
    "cart": (
        "near_left_foot",
        "near_right_foot",
        "near_left_top",
        "near_right_top",
        "far_left_foot",
        "far_right_foot",
        "far_left_top",
        "far_right_top",
    ),
}

KEYPOINTS_3D: dict[str, np.ndarray] = {
    "pallet": np.array(
        [
            [-_PAL_X, _PAL_Y, _PAL_Z],
            [-_PAL_X, -_PAL_Y, _PAL_Z],
            [-_PAL_X, -_PAL_Y, 0.0],
            [-_PAL_X, _PAL_Y, 0.0],
            [-_PAL_X, _POCKET_Y, _POCKET_Z],
            [-_PAL_X, -_POCKET_Y, _POCKET_Z],
        ]
    ),
    "cart": np.array(
        [
            [-_LEG_X, _LEG_Y, 0.0],
            [-_LEG_X, -_LEG_Y, 0.0],
            [-_LEG_X, _LEG_Y, _CART_Z],
            [-_LEG_X, -_LEG_Y, _CART_Z],
            [_LEG_X, _LEG_Y, 0.0],
            [_LEG_X, -_LEG_Y, 0.0],
            [_LEG_X, _LEG_Y, _CART_Z],
            [_LEG_X, -_LEG_Y, _CART_Z],
        ]
    ),
}

# Index permutation under a horizontal image flip (used by training augmentation).
KEYPOINT_FLIP: dict[str, tuple[int, ...]] = {
    "pallet": (1, 0, 3, 2, 5, 4),
    "cart": (1, 0, 3, 2, 5, 4, 7, 6),
}

MAX_KEYPOINTS = max(len(v) for v in KEYPOINT_NAMES.values())


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    width: int = 320
    height: int = 240
    fx: float = 228.5
    fy: float = 228.5
    cx: float = 159.5
    cy: float = 119.5

    @staticmethod
    def from_hfov(width: int = 320, height: int = 240, hfov_deg: float = 70.0) -> CameraIntrinsics:
        f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return CameraIntrinsics(width, height, f, f, width / 2 - 0.5, height / 2 - 0.5)

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("width", "height", "fx", "fy", "cx", "cy")}


@dataclass(frozen=True, slots=True)
class CameraMount:
    """Camera position on the robot. `pitch` > 0 looks down; `roll` > 0 rolls right side down."""

    x: float = 0.0
    height: float = 0.35
    pitch: float = 0.0
    roll: float = 0.0


DEFAULT_INTRINSICS = CameraIntrinsics.from_hfov()


def camera_rotation(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """3x3 matrix whose rows are the camera axes (right, down, forward) in the parent frame."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    forward = np.array([cp * cy, cp * sy, -sp])
    right = np.array([sy, -cy, 0.0])
    down = np.array([-sp * cy, -sp * sy, -cp])
    if roll:
        cr, sr = math.cos(roll), math.sin(roll)
        right, down = cr * right + sr * down, -sr * right + cr * down
    return np.stack([right, down, forward])


def load_points(cls: str, x: float, y: float, theta: float) -> np.ndarray:
    """Keypoints (K,3) of a load whose canonical pose is (x, y, theta), in the parent frame."""
    local = KEYPOINTS_3D[cls]
    c, s = math.cos(theta), math.sin(theta)
    out = local.copy()
    out[:, 0] = x + c * local[:, 0] - s * local[:, 1]
    out[:, 1] = y + s * local[:, 0] + c * local[:, 1]
    return out


def project_points(
    pts: np.ndarray, intr: CameraIntrinsics, mount: CameraMount
) -> tuple[np.ndarray, np.ndarray]:
    """Project robot-frame points (N,3) to pixels (N,2); also return depths (N,)."""
    r = camera_rotation(0.0, mount.pitch, mount.roll)
    cam = (np.asarray(pts, float) - np.array([mount.x, 0.0, mount.height])) @ r.T
    z = cam[:, 2]
    safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    uv = np.stack([intr.fx * cam[:, 0] / safe + intr.cx, intr.fy * cam[:, 1] / safe + intr.cy], axis=1)
    return uv, z


def pixel_to_ground(
    u: float, v: float, intr: CameraIntrinsics, mount: CameraMount
) -> tuple[float, float] | None:
    """Intersect the ray through pixel (u, v) with the floor; robot-frame (x, y) or None."""
    r = camera_rotation(0.0, mount.pitch, mount.roll)
    ray = r.T @ np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0])
    if ray[2] >= -1e-4:
        return None
    t = -mount.height / ray[2]
    return float(mount.x + t * ray[0]), float(t * ray[1])
