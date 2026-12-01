"""Vectorised 2D lidar ray casting against segments and circles."""

from __future__ import annotations

import numpy as np


def raycast(
    origin: np.ndarray,
    angles: np.ndarray,
    segments: np.ndarray,
    circles: np.ndarray | None = None,
    max_range: float = 20.0,
) -> np.ndarray:
    """Return the range along each ray (angles in the world frame).

    segments: (M,4) [x1,y1,x2,y2]; circles: (K,3) [cx,cy,r]. Rays without a hit return max_range.
    """
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (N,2)
    ranges = np.full(len(angles), max_range)
    if len(segments):
        # Keep only segments that can be within range (cheap bounding test).
        a, b = segments[:, :2], segments[:, 2:]
        near = (
            np.minimum(np.linalg.norm(a - origin, axis=1), np.linalg.norm(b - origin, axis=1))
            < max_range + 30
        )
        seg = segments[near]
        a, s = seg[:, :2], seg[:, 2:] - seg[:, :2]
        ao = a - origin  # (M,2)
        denom = d[:, 0:1] * s[None, :, 1] - d[:, 1:2] * s[None, :, 0]  # cross(d, s) (N,M)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (ao[None, :, 0] * s[None, :, 1] - ao[None, :, 1] * s[None, :, 0]) / denom
            u = (ao[None, :, 0] * d[:, 1:2] - ao[None, :, 1] * d[:, 0:1]) / denom
        valid = (np.abs(denom) > 1e-12) & (t > 1e-6) & (u >= 0.0) & (u <= 1.0)
        t = np.where(valid, t, np.inf)
        ranges = np.minimum(ranges, t.min(axis=1))
    if circles is not None and len(circles):
        oc = circles[:, :2] - origin  # (K,2)
        proj = d @ oc.T  # (N,K)
        perp2 = (oc**2).sum(1)[None, :] - proj**2
        r2 = circles[None, :, 2] ** 2
        hit = (perp2 <= r2) & (proj > 0)
        t = np.where(hit, proj - np.sqrt(np.maximum(r2 - perp2, 0.0)), np.inf)
        t = np.where(t > 1e-6, t, np.inf)
        ranges = np.minimum(ranges, t.min(axis=1))
    return ranges
