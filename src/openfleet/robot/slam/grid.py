"""Log-odds occupancy mapping and likelihood fields for fast scan scoring."""

from __future__ import annotations

import math

import cv2
import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.common.jit import kernel
from openfleet.robot.slam.map_io import FREE, OCCUPIED, UNKNOWN, GridMap

L_HIT = 0.9
L_MISS = -0.4
L_CLAMP = 20.0


def scan_to_points(angles: np.ndarray, ranges: np.ndarray, max_range: float = np.inf) -> np.ndarray:
    """Valid returns of a scan as (N, 2) points in the sensor frame."""
    ok = np.isfinite(ranges) & (ranges > 0.05) & (ranges < max_range)
    a, r = angles[ok], ranges[ok]
    return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def voxel_downsample(points: np.ndarray, size: float) -> np.ndarray:
    """Replace all points falling in the same `size` x `size` cell by their mean."""
    if len(points) == 0:
        return points
    keys = np.floor(points / size).astype(np.int64)
    keys -= keys.min(0)
    flat = keys[:, 0] * (keys[:, 1].max() + 1) + keys[:, 1]
    _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out = np.empty((len(counts), 2))
    out[:, 0] = np.bincount(inverse, points[:, 0]) / counts
    out[:, 1] = np.bincount(inverse, points[:, 1]) / counts
    return out


class OccupancyGrid:
    """Log-odds grid with vectorised ray tracing. Row 0 is the southern edge."""

    def __init__(self, resolution: float, x_min: float, y_min: float, x_max: float, y_max: float) -> None:
        self.resolution = resolution
        self.origin = (
            math.floor(x_min / resolution) * resolution,
            math.floor(y_min / resolution) * resolution,
        )
        w = int(math.ceil((x_max - self.origin[0]) / resolution)) + 1
        h = int(math.ceil((y_max - self.origin[1]) / resolution)) + 1
        self.log_odds = np.zeros((h, w), np.float32)
        self.observed = np.zeros((h, w), bool)

    def _flat_index(self, xy: np.ndarray) -> np.ndarray:
        h, w = self.log_odds.shape
        col = np.floor((xy[:, 0] - self.origin[0]) / self.resolution).astype(np.int64)
        row = np.floor((xy[:, 1] - self.origin[1]) / self.resolution).astype(np.int64)
        ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        return row[ok] * w + col[ok]

    def integrate(
        self, pose: Pose2D, angles: np.ndarray, ranges: np.ndarray, max_range: float = 20.0
    ) -> None:
        """Fuse one scan taken from `pose`: free space along each beam, a hit at its end.

        Beams without a return are ignored (a dropout would otherwise clear walls).
        """
        ok = np.isfinite(ranges) & (ranges > 0.05) & (ranges < max_range)
        if not ok.any():
            return
        a, r = angles[ok] + pose.theta, ranges[ok]
        direction = np.stack([np.cos(a), np.sin(a)], axis=1)
        origin = np.array([pose.x, pose.y])
        step = 0.8 * self.resolution
        # Stop the free ray short of the surface so that grazing beams do not erode it.
        counts = np.maximum(((r - 1.5 * self.resolution) / step).astype(np.int64), 0)
        beam = np.repeat(np.arange(len(r)), counts)
        k = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        free_idx = self._flat_index(origin + direction[beam] * (k * step)[:, None])
        hit_idx = self._flat_index(origin + direction * r[:, None])

        flat = self.log_odds.reshape(-1)
        before = flat[hit_idx]
        # Fancy-index "+=" applies once per distinct cell: one vote per scan, hits win over misses.
        flat[free_idx] += L_MISS
        flat[hit_idx] = before + L_HIT
        seen = self.observed.reshape(-1)
        seen[free_idx] = True
        seen[hit_idx] = True

    def to_grid_map(self, occupied_logodds: float = 0.0, min_blob: int = 3) -> GridMap:
        """Threshold into a tri-state map, dropping tiny isolated blobs (noise, passers-by)."""
        lo = np.clip(self.log_odds, -L_CLAMP, L_CLAMP)
        occ = (self.observed & (lo > occupied_logodds)).astype(np.uint8)
        if min_blob > 1:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
            if n > 1:
                small = stats[:, cv2.CC_STAT_AREA] < min_blob
                small[0] = False
                occ[small[labels]] = 0
        data = np.full(lo.shape, UNKNOWN, np.int8)
        data[self.observed] = FREE
        data[occ.astype(bool)] = OCCUPIED
        return GridMap(data, self.resolution, self.origin)


class LikelihoodField:
    """Distance to the nearest obstacle on a grid, with bilinear lookup and gradient.

    The same object serves the correlative matcher (`score_grid`), the Gauss-Newton
    refinement (`residuals`) and the particle-filter sensor model (`distance_nearest`).
    """

    def __init__(
        self,
        occupied: np.ndarray,
        resolution: float,
        origin: tuple[float, float],
        max_dist: float = 1.0,
    ) -> None:
        self.resolution = resolution
        self.origin = origin
        self.max_dist = max_dist
        src = np.where(occupied, 0, 1).astype(np.uint8)
        if occupied.any():
            d = cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * resolution
        else:
            d = np.full(occupied.shape, max_dist, np.float32)
        self.dist = np.minimum(d, max_dist).astype(np.float32)
        self._table: np.ndarray | None = None  # (cells, 3): distance, d/dx, d/dy
        self._scores: dict[tuple[float, int], np.ndarray] = {}

    @classmethod
    def from_points(
        cls, points: np.ndarray, resolution: float = 0.05, margin: float = 2.0, max_dist: float = 0.6
    ) -> LikelihoodField:
        lo, hi = points.min(0) - margin, points.max(0) + margin
        w, h = np.ceil((hi - lo) / resolution).astype(int) + 1
        occ = np.zeros((h, w), bool)
        idx = np.floor((points - lo) / resolution).astype(int)
        occ[idx[:, 1], idx[:, 0]] = True
        return cls(occ, resolution, (float(lo[0]), float(lo[1])), max_dist)

    @classmethod
    def from_map(cls, grid: GridMap, max_dist: float = 1.0) -> LikelihoodField:
        return cls(grid.occupied, grid.resolution, grid.origin, max_dist)

    def score_grid(self, sigma: float, dilate: int = 1) -> np.ndarray:
        """exp(-d^2 / 2 sigma^2) with a zero border; `dilate` max-pools for coarse searches."""
        key = (sigma, dilate)
        if key not in self._scores:
            s = np.exp(-0.5 * (self.dist / sigma) ** 2).astype(np.float32)
            s[self.dist >= self.max_dist] = 0.0
            if dilate > 1:
                s = cv2.dilate(s, np.ones((dilate, dilate), np.uint8), anchor=(0, 0))
            s[0, :] = s[-1, :] = 0.0
            s[:, 0] = s[:, -1] = 0.0
            self._scores[key] = s
        return self._scores[key]

    def cells(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Flat indices of world coordinates, clipped to the grid."""
        h, w = self.dist.shape
        col = np.clip(((x - self.origin[0]) / self.resolution).astype(np.int32), 0, w - 1)
        row = np.clip(((y - self.origin[1]) / self.resolution).astype(np.int32), 0, h - 1)
        return row * w + col

    def distance_nearest(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Nearest-cell distance lookup for arrays of any shape."""
        return self.dist.ravel().take(self.cells(x, y))

    def distance_nearest_posed(
        self, c: np.ndarray, s: np.ndarray, px: np.ndarray, py: np.ndarray, points: np.ndarray
    ) -> np.ndarray:
        """`distance_nearest` of `points` (N,2) seen from P poses, given as the columns
        c = cos(theta), s = sin(theta), px, py (each (P,1)): returns (P, N).

        Same as transforming the points with NumPy broadcasting and calling `distance_nearest`.
        """
        if _nearest_posed is not None:
            h, w = self.dist.shape
            return _nearest_posed(
                np.ascontiguousarray(c[:, 0]), np.ascontiguousarray(s[:, 0]),
                np.ascontiguousarray(px[:, 0]), np.ascontiguousarray(py[:, 0]),
                np.ascontiguousarray(points, dtype=np.float64),
                float(self.origin[0]), float(self.origin[1]), float(self.resolution), w, h, self.dist,
            )  # fmt: skip
        x = c * points[:, 0] - s * points[:, 1] + px
        y = s * points[:, 0] + c * points[:, 1] + py
        return self.distance_nearest(x, y)

    def _lookup_table(self) -> np.ndarray:
        if self._table is None:
            gy, gx = np.gradient(self.dist, self.resolution)
            self._table = np.stack(
                [self.dist.ravel(), gx.astype(np.float32).ravel(), gy.astype(np.float32).ravel()], axis=1
            )
        return self._table

    def match_terms(
        self, points: np.ndarray, x: float, y: float, c: float, s: float, kernel: float, inv_var: float
    ):
        """Per-point terms of one robust Gauss-Newton step of `scan_matcher.refine` with the
        points moved to pose (x, y, theta), c = cos(theta), s = sin(theta).

        Returns (r, rk2, jac, jw, wr): residual, (r / kernel)^2, Jacobian (N,3), Jacobian
        times the robust weight w = inv_var / (1 + rk2), and w * r. None without numba (the
        caller then computes the same terms with NumPy).
        """
        if _match_terms is None:
            return None
        h, w = self.dist.shape
        return _match_terms(
            np.ascontiguousarray(points, dtype=np.float64), float(x), float(y), float(c), float(s),
            float(self.origin[0]), float(self.origin[1]), float(self.resolution), w, h,
            self._lookup_table(), float(self.max_dist), float(kernel), float(inv_var),
        )  # fmt: skip

    def residuals(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bilinearly interpolated distance (N,) and its spatial gradient (N, 2)."""
        self._lookup_table()
        h, w = self.dist.shape
        # Cell values live at cell centres.
        u = (points[:, 0] - self.origin[0]) / self.resolution - 0.5
        v = (points[:, 1] - self.origin[1]) / self.resolution - 0.5
        inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        u = np.where(inside, u, 0.0)
        v = np.where(inside, v, 0.0)
        c, r = u.astype(np.int64), v.astype(np.int64)
        a, b = (u - c)[:, None], (v - r)[:, None]
        na, nb = 1 - a, 1 - b
        i00 = r * w + c
        table = self._table
        # bilinear blend of distance and gradient together, one gather per corner
        out = na * nb * table.take(i00, axis=0)
        i00 += 1
        out += a * nb * table.take(i00, axis=0)
        i00 += w - 1
        out += na * b * table.take(i00, axis=0)
        i00 += 1
        out += a * b * table.take(i00, axis=0)
        d = np.where(inside, out[:, 0], self.max_dist)
        grad = out[:, 1:]
        grad[~inside] = 0.0
        return d, grad


@kernel
def _nearest_posed(c, s, px, py, points, ox, oy, res, w, h, dist):  # pragma: no cover
    """Compiled `distance_nearest_posed`: the same arithmetic, element by element."""
    out = np.empty((c.shape[0], points.shape[0]), np.float32)
    for i in range(c.shape[0]):
        for j in range(points.shape[0]):
            x = c[i] * points[j, 0] - s[i] * points[j, 1] + px[i]
            y = s[i] * points[j, 0] + c[i] * points[j, 1] + py[i]
            col = min(max(np.int32((x - ox) / res), 0), w - 1)
            row = min(max(np.int32((y - oy) / res), 0), h - 1)
            out[i, j] = dist[row, col]
    return out


@kernel
def _match_terms(points, x, y, c, s, ox, oy, res, w, h, table, max_dist, kern, inv_var):  # pragma: no cover
    """Compiled `refine` terms: transform, bilinear residual and gradient, robust weights.

    Mirrors scan_matcher._transform, LikelihoodField.residuals and refine's evaluate()
    operation by operation (same order, same float32 table values)."""
    n = points.shape[0]
    r = np.empty(n)
    rk2 = np.empty(n)
    jac = np.empty((n, 3))
    jw = np.empty((n, 3))
    wr = np.empty(n)
    for k in range(n):
        p0, p1 = points[k, 0], points[k, 1]
        qx = c * p0 - s * p1 + x
        qy = s * p0 + c * p1 + y
        u = (qx - ox) / res - 0.5
        v = (qy - oy) / res - 0.5
        if u >= 0 and u < w - 1 and v >= 0 and v < h - 1:
            ci, ri = np.int64(u), np.int64(v)
            a, b = u - ci, v - ri
            na, nb = 1 - a, 1 - b
            i00 = ri * w + ci
            w00, w01, w10, w11 = na * nb, a * nb, na * b, a * b
            d = w00 * np.float64(table[i00, 0])
            gx = w00 * np.float64(table[i00, 1])
            gy = w00 * np.float64(table[i00, 2])
            d += w01 * np.float64(table[i00 + 1, 0])
            gx += w01 * np.float64(table[i00 + 1, 1])
            gy += w01 * np.float64(table[i00 + 1, 2])
            d += w10 * np.float64(table[i00 + w, 0])
            gx += w10 * np.float64(table[i00 + w, 1])
            gy += w10 * np.float64(table[i00 + w, 2])
            d += w11 * np.float64(table[i00 + w + 1, 0])
            gx += w11 * np.float64(table[i00 + w + 1, 1])
            gy += w11 * np.float64(table[i00 + w + 1, 2])
        else:
            d, gx, gy = max_dist, 0.0, 0.0
        q = d / kern
        q2 = q * q
        jt = gx * (-s * p0 - c * p1) + gy * (c * p0 - s * p1)
        wt = inv_var / (1.0 + q2)
        r[k], rk2[k], wr[k] = d, q2, wt * d
        jac[k, 0], jac[k, 1], jac[k, 2] = gx, gy, jt
        jw[k, 0], jw[k, 1], jw[k, 2] = gx * wt, gy * wt, jt * wt
    return r, rk2, jac, jw, wr
