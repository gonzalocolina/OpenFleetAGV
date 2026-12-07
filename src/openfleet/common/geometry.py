"""Small SE(2) geometry toolkit shared by every module.

Conventions (REP-103 style): metres, radians, x forward / east, y left / north,
theta counter-clockwise from +x, angles wrapped to (-pi, pi].
"""

from __future__ import annotations

import functools
import math
import struct
from dataclasses import dataclass

import numpy as np


def wrap_angle(a: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle (or array of angles) to (-pi, pi]."""
    return (
        (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi
        if isinstance(a, np.ndarray)
        else ((a + math.pi) % (2 * math.pi) - math.pi)
    )


def clamp(x: float, lo: float, hi: float) -> float:
    """Scalar `np.clip` (same result, including lo > hi giving hi) without NumPy's call overhead."""
    x = lo if x < lo else x
    return hi if x > hi else x


@dataclass(frozen=True, slots=True)
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    def compose(self, other: Pose2D) -> Pose2D:
        """self ⊕ other: express `other` (given in self's frame) in the parent frame."""
        c, s = math.cos(self.theta), math.sin(self.theta)
        return Pose2D(
            self.x + c * other.x - s * other.y,
            self.y + s * other.x + c * other.y,
            wrap_angle(self.theta + other.theta),
        )

    def inverse(self) -> Pose2D:
        c, s = math.cos(self.theta), math.sin(self.theta)
        return Pose2D(-c * self.x - s * self.y, s * self.x - c * self.y, wrap_angle(-self.theta))

    def relative_to(self, ref: Pose2D) -> Pose2D:
        """Pose of self expressed in the frame of `ref` (ref⁻¹ ⊕ self)."""
        return ref.inverse().compose(self)

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        """Transform (N,2) points from this pose's local frame into the parent frame."""
        c, s = math.cos(self.theta), math.sin(self.theta)
        rot = np.array([[c, -s], [s, c]])
        return pts @ rot.T + np.array([self.x, self.y])

    def distance_to(self, other: Pose2D) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.theta)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta])

    @staticmethod
    def from_array(a: np.ndarray | list[float] | tuple[float, ...]) -> Pose2D:
        return Pose2D(float(a[0]), float(a[1]), float(wrap_angle(float(a[2]))))


def rect_corners(cx: float, cy: float, length: float, width: float, theta: float) -> np.ndarray:
    """Corners (4,2) of an oriented rectangle; `length` is along the local x axis. CCW order.

    Read-only: results are memoised, as most outlines (parked loads, waiting robots and
    forklifts) are asked for again and again at the same pose."""
    # keyed on the exact bits (0.0 and -0.0 are equal as floats but not as inputs)
    return _rect_corners(struct.pack("5d", cx, cy, length, width, theta))


@functools.lru_cache(maxsize=4096)
def _rect_corners(key: bytes) -> np.ndarray:
    cx, cy, length, width, theta = struct.unpack("5d", key)
    hl, hw = length / 2, width / 2
    c, s = math.cos(theta), math.sin(theta)
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
    # same arithmetic as Pose2D.transform_points (kept bit-identical), without building a Pose2D
    out = local @ np.array([[c, -s], [s, c]]).T + np.array([cx, cy])
    out.flags.writeable = False
    return out


def polygon_segments(corners: np.ndarray) -> np.ndarray:
    """Closed polygon (N,2) -> segments (N,4) as [x1, y1, x2, y2]."""
    return np.concatenate((corners, np.concatenate((corners[1:], corners[:1]))), axis=1)


def point_segment_distance(p: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Distance from point p (2,) to each segment in seg (N,4)."""
    a, b = seg[:, :2], seg[:, 2:]
    ab = b - a
    denom = np.maximum((ab**2).sum(1), 1e-12)
    t = np.clip(((p - a) * ab).sum(1) / denom, 0.0, 1.0)
    proj = a + ab * t[:, None]
    return np.linalg.norm(proj - p, axis=1)


def polygons_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex polygons given as (N,2) corner arrays."""
    edges = np.concatenate((a[1:] - a[:-1], a[:1] - a[-1:], b[1:] - b[:-1], b[:1] - b[-1:]))
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)[:, :, None]  # (axes, 2, 1)
    # stacked matrix-vector products: the same arithmetic (and rounding) as `poly @ normal`
    pa = np.matmul(a, normals)[..., 0]  # (axes, len(a))
    pb = np.matmul(b, normals)[..., 0]
    return not bool(np.any((pa.max(1) < pb.min(1)) | (pb.max(1) < pa.min(1))))
