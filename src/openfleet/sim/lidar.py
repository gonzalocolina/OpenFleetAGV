"""Vectorised 2D lidar ray casting against segments and circles."""

from __future__ import annotations

import math

import numpy as np

from openfleet.common.jit import kernel


def raycast(
    origin: np.ndarray,
    angles: np.ndarray,
    segments: np.ndarray,
    circles: np.ndarray | None = None,
    max_range: float = 20.0,
    full_scan: bool | None = None,
) -> np.ndarray:
    """Return the range along each ray (angles in the world frame).

    segments: (M,4) [x1,y1,x2,y2]; circles: (K,3) [cx,cy,r]. Rays without a hit return max_range.
    `full_scan` tells that the angles are evenly spaced over 360 deg (None: check them).
    """
    n = len(angles)
    dx, dy = np.cos(angles), np.sin(angles)
    ranges = np.full(n, max_range)
    if len(segments):
        if full_scan is None:
            full_scan = _is_full_scan(angles)
        if _segment_hits is not None:
            step = (angles[-1] - angles[0]) / (n - 1) if n > 1 else 1.0
            _segment_hits(
                ranges, dx, dy, float(angles[0]), float(step), bool(full_scan and n >= 8),
                float(origin[0]), float(origin[1]), np.ascontiguousarray(segments, dtype=np.float64),
            )  # fmt: skip
        else:
            _segment_hits_numpy(ranges, angles, dx, dy, origin, segments, max_range, full_scan)
    if circles is not None and len(circles):
        # (keep this a matrix product of the same shape: BLAS rounding depends on it)
        oc = circles[:, :2] - origin  # (K,2)
        d = np.stack([dx, dy], axis=1)
        proj = d @ oc.T  # (N,K)
        if _circle_hits is not None:
            _circle_hits(ranges, proj, (oc**2).sum(1), circles[:, 2] ** 2)
            return ranges
        perp2 = (oc**2).sum(1)[None, :] - proj**2
        r2 = circles[None, :, 2] ** 2
        hit = (perp2 <= r2) & (proj > 0)
        t = np.where(hit, proj - np.sqrt(np.maximum(r2 - perp2, 0.0)), np.inf)
        t = np.where(t > 1e-6, t, np.inf)
        ranges = np.minimum(ranges, t.min(axis=1))
    return ranges


def _is_full_scan(angles: np.ndarray) -> bool:
    n = len(angles)
    if n < 8:
        return False
    step = (angles[-1] - angles[0]) / (n - 1)
    return bool(abs(step * n - 2 * np.pi) < 1e-9 and np.ptp(np.diff(angles)) < 1e-9)


def _segment_hits_numpy(
    ranges: np.ndarray,
    angles: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    origin: np.ndarray,
    segments: np.ndarray,
    max_range: float,
    full_scan: bool,
) -> None:
    """Shorten `ranges` in place to the nearest segment hit along each ray."""
    ox, oy = float(origin[0]), float(origin[1])
    ax, ay = segments[:, 0] - ox, segments[:, 1] - oy
    sx, sy = segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]
    # Only segments that come within range can shorten a ray.
    ll = sx * sx + sy * sy
    f = np.clip(-(ax * sx + ay * sy) / np.maximum(ll, 1e-12), 0.0, 1.0)
    keep = np.hypot(ax + f * sx, ay + f * sy) < max_range + 1e-3
    ax, ay, sx, sy = ax[keep], ay[keep], sx[keep], sy[keep]
    beam, seg = _candidate_pairs(angles, ax, ay, sx, sy, full_scan)
    bx, by = dx[beam], dy[beam]
    ax, ay, sx, sy = ax[seg], ay[seg], sx[seg], sy[seg]
    denom = bx * sy - by * sx  # cross(d, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ax * sy - ay * sx) / denom
        u = (ax * by - ay * bx) / denom
    valid = (np.abs(denom) > 1e-12) & (t > 1e-6) & (u >= 0.0) & (u <= 1.0)
    np.minimum.at(ranges, beam[valid], t[valid])


def _candidate_pairs(
    angles: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    full_scan: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(beam, segment) index pairs worth intersecting.

    In a full, evenly spaced 360 deg scan only the beams inside the angle a segment
    subtends (plus a margin of two beams each side) can hit it: a small fraction of all
    pairs. Any other set of angles tests every pair. The exact intersection test runs on
    the candidates afterwards, so the ranges are identical either way.
    """
    n, m = len(angles), len(ax)
    if n >= 8 and m:
        step = (angles[-1] - angles[0]) / (n - 1)
        if full_scan is None:
            full_scan = _is_full_scan(angles)
        if full_scan:
            a0 = np.arctan2(ay, ax)  # direction of the segment's first end
            span = np.arctan2(ax * (ay + sy) - ay * (ax + sx), ax * (ax + sx) + ay * (ay + sy))
            start = np.where(span >= 0, a0, a0 + span)
            first = np.floor((start - angles[0]) / step).astype(np.int64) - 2
            count = np.minimum(np.ceil(np.abs(span) / step).astype(np.int64) + 5, n)
            seg = np.repeat(np.arange(m), count)
            offset = np.arange(len(seg)) - np.repeat(np.cumsum(count) - count, count)
            return (np.repeat(first, count) + offset) % n, seg
    return np.repeat(np.arange(n), m), np.tile(np.arange(m), n)


@kernel
def _segment_hits(ranges, dx, dy, angle0, step, full_scan, ox, oy, segments):  # pragma: no cover
    """Compiled `_segment_hits_numpy`: the same candidate beams and the same arithmetic."""
    n = dx.shape[0]
    for j in range(segments.shape[0]):
        ax = segments[j, 0] - ox
        ay = segments[j, 1] - oy
        sx = segments[j, 2] - segments[j, 0]
        sy = segments[j, 3] - segments[j, 1]
        first, count = 0, n
        if full_scan:
            # beams inside the angle the segment subtends, two beams of margin each side
            a0 = math.atan2(ay, ax)
            span = math.atan2(ax * (ay + sy) - ay * (ax + sx), ax * (ax + sx) + ay * (ay + sy))
            start = a0 if span >= 0 else a0 + span
            first = int(math.floor((start - angle0) / step)) - 2
            count = min(int(math.ceil(abs(span) / step)) + 5, n)
        for k in range(count):
            i = (first + k) % n
            bx, by = dx[i], dy[i]
            denom = bx * sy - by * sx
            if abs(denom) > 1e-12:
                t = (ax * sy - ay * sx) / denom
                u = (ax * by - ay * bx) / denom
                if t > 1e-6 and u >= 0.0 and u <= 1.0 and t < ranges[i]:
                    ranges[i] = t


@kernel
def _circle_hits(ranges, proj, dist2, r2):  # pragma: no cover
    """Compiled end of the circle test in `raycast` (the projections come from NumPy)."""
    for i in range(proj.shape[0]):
        best = np.inf
        for k in range(proj.shape[1]):
            p = proj[i, k]
            perp2 = dist2[k] - p * p
            if perp2 <= r2[k] and p > 0:
                t = p - math.sqrt(max(r2[k] - perp2, 0.0))
                if t > 1e-6 and t < best:
                    best = t
        if best < ranges[i]:
            ranges[i] = best
