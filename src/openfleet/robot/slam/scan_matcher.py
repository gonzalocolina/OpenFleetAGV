"""2D scan matching: real-time correlative search followed by robust Levenberg-Marquardt.

1. `correlative_search` exhaustively scores a window of (x, y, theta) offsets on a
   likelihood field, first on a coarse max-pooled grid and then at full resolution
   around the best coarse candidates (after Olson, "Real-Time Correlative Scan
   Matching", ICRA 2009).
2. `refine` polishes the winner with LM. Residuals come either from the likelihood
   field itself or from a `PointTarget` (point-to-line against the reference points,
   which is free of grid quantisation). A Cauchy kernel down-weights beams that do
   not agree with the reference, such as people, forklifts and other robots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.robot.slam.grid import LikelihoodField


class ResidualTarget(Protocol):
    def residuals(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed or unsigned distance (N,) of world points and its gradient (N, 2)."""


class PointTarget:
    """Reference point cloud with local normals, for point-to-line residuals."""

    def __init__(self, points: np.ndarray, neighbours: int = 8, max_dist: float = 0.4) -> None:
        self.points = points
        self.max_dist = max_dist
        self.tree = cKDTree(points)
        k = min(neighbours, len(points))
        dist, idx = self.tree.query(points, k=k)
        nb = points[idx.reshape(len(points), k)]
        valid = dist.reshape(len(points), k) < 0.5
        n = valid.sum(1)
        mean = (nb * valid[..., None]).sum(1) / n[:, None]
        centred = (nb - mean[:, None, :]) * valid[..., None]
        cov = np.einsum("nki,nkj->nij", centred, centred) / n[:, None, None]
        evals, evecs = np.linalg.eigh(cov)
        self.normals = evecs[:, :, 0]
        # A normal is only meaningful where the neighbourhood is elongated (a line).
        self.is_line = (n >= 4) & (evals[:, 0] < 0.1 * np.maximum(evals[:, 1], 1e-9))

    def residuals(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Point-to-line distance and normal.

        Only line-like neighbourhoods pull on the pose (zero gradient elsewhere):
        point-to-point terms on sparse returns stick to the sampling pattern and bias
        the estimate along corridors.
        """
        dist, j = self.tree.query(points, k=1, distance_upper_bound=self.max_dist)
        found = np.isfinite(dist)
        j = np.where(found, j, 0)
        normal = self.normals[j]
        to_line = ((points - self.points[j]) * normal).sum(1)
        line = found & self.is_line[j]
        r = np.where(line, to_line, np.where(found, dist, self.max_dist))
        grad = np.where(line[:, None], normal, 0.0)
        return r, grad


@dataclass
class MatchResult:
    pose: Pose2D
    score: float  # mean likelihood of the scan points, 0..1
    inlier_ratio: float  # fraction of points within the inlier distance
    information: np.ndarray  # 3x3 (x, y, theta) in the world frame

    @property
    def covariance(self) -> np.ndarray:
        return np.linalg.inv(self.information + np.diag([1.0, 1.0, 1.0]))


def _transform(points: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    out = np.empty_like(points, dtype=np.float64)
    out[:, 0] = c * points[:, 0] - s * points[:, 1] + x
    out[:, 1] = s * points[:, 0] + c * points[:, 1] + y
    return out


def _search_level(
    grid: np.ndarray,
    field: LikelihoodField,
    points: np.ndarray,
    thetas: np.ndarray,
    centre: tuple[float, float],
    offsets: np.ndarray,
) -> np.ndarray:
    """Mean score for every (theta, dy, dx); `offsets` are integer cell shifts."""
    h, w = grid.shape
    reach = int(np.abs(offsets).max())
    c, s = np.cos(thetas)[:, None], np.sin(thetas)[:, None]
    x = c * points[:, 0] - s * points[:, 1] + centre[0]
    y = s * points[:, 0] + c * points[:, 1] + centre[1]
    col = ((x - field.origin[0]) / field.resolution).astype(np.int64)
    row = ((y - field.origin[1]) / field.resolution).astype(np.int64)
    # Points that cannot reach the grid are parked on the zero border.
    col = np.clip(col, reach, max(w - 1 - reach, reach))
    row = np.clip(row, reach, max(h - 1 - reach, reach))
    base = row * w + col  # (T, N)
    shift = (offsets[:, None] * w + offsets[None, :]).ravel()  # (n*n,)
    flat = grid.ravel()
    out = np.empty((len(thetas), len(shift)), np.float32)
    for i in range(len(thetas)):
        out[i] = flat.take(base[i][None, :] + shift[:, None], mode="clip").mean(axis=1)
    return out.reshape(len(thetas), len(offsets), len(offsets))


def correlative_search(
    field: LikelihoodField,
    points: np.ndarray,
    guess: Pose2D,
    linear_window: float = 0.3,
    angular_window: float = math.radians(8.0),
    angular_step: float = math.radians(1.0),
    coarse_cells: int = 3,
    sigma: float = 0.1,
    prior_weight: float = 0.0,
    top_k: int = 8,
    max_points: int = 180,
) -> tuple[Pose2D, float]:
    """Best pose inside the window around `guess` and its mean likelihood.

    `prior_weight` penalises squared deviation from the guess (per m^2 and rad^2),
    which keeps the estimate anchored where the geometry is ambiguous (corridors).
    """
    if len(points) > max_points:
        points = points[np.linspace(0, len(points) - 1, max_points).astype(int)]
    res = field.resolution
    reach = int(round(linear_window / res))

    # coarse level: every `coarse_cells` cells on the max-pooled grid
    offsets = np.arange(-reach, reach + 1, coarse_cells)
    n_theta = int(round(angular_window / angular_step))
    thetas = guess.theta + np.arange(-n_theta, n_theta + 1) * angular_step
    coarse = _search_level(
        field.score_grid(sigma, dilate=coarse_cells), field, points, thetas, (guess.x, guess.y), offsets
    )
    d2 = (offsets * res) ** 2
    coarse = coarse - prior_weight * (
        d2[None, :, None] + d2[None, None, :] + (thetas - guess.theta)[:, None, None] ** 2
    )
    k = min(top_k, coarse.size)
    best_flat = np.argpartition(coarse.ravel(), -k)[-k:]

    # fine level: single-cell steps and half the angular step around each candidate
    fine_grid = field.score_grid(sigma)
    fine_offsets = np.arange(-1, coarse_cells + 1)
    best_score, best = -np.inf, (guess.x, guess.y, guess.theta)
    for it, iy, ix in zip(*np.unravel_index(best_flat, coarse.shape), strict=True):
        fine_thetas = thetas[it] + np.array([-0.5, 0.0, 0.5]) * angular_step
        cx, cy = guess.x + offsets[ix] * res, guess.y + offsets[iy] * res
        s = _search_level(fine_grid, field, points, fine_thetas, (cx, cy), fine_offsets)
        dx = cx - guess.x + fine_offsets * res
        dy = cy - guess.y + fine_offsets * res
        penalised = s - prior_weight * (
            dx[None, None, :] ** 2 + dy[None, :, None] ** 2 + (fine_thetas - guess.theta)[:, None, None] ** 2
        )
        j = int(np.argmax(penalised))
        if penalised.ravel()[j] > best_score:
            t, r, c = np.unravel_index(j, s.shape)
            best_score = penalised.ravel()[j]
            best = (cx + fine_offsets[c] * res, cy + fine_offsets[r] * res, fine_thetas[t])
    pose = Pose2D(float(best[0]), float(best[1]), float(wrap_angle(float(best[2]))))
    return pose, score_pose(field, points, pose, sigma)


def score_pose(field: LikelihoodField, points: np.ndarray, pose: Pose2D, sigma: float = 0.1) -> float:
    q = _transform(points, pose.x, pose.y, pose.theta)
    return float(field.score_grid(sigma).ravel().take(field.cells(q[:, 0], q[:, 1])).mean())


def refine(
    target: ResidualTarget,
    points: np.ndarray,
    pose: Pose2D,
    iterations: int = 10,
    kernel: float = 0.08,
    prior: Pose2D | None = None,
    prior_information: np.ndarray | None = None,
    inlier_dist: float = 0.08,
    sensor_sigma: float = 0.03,
) -> MatchResult:
    """Robust LM on the distance of the transformed scan points to the reference.

    The optional Gaussian prior (e.g. from odometry) fills in directions that the
    geometry does not constrain. The returned information matrix is the data term
    only, de-weighted because neighbouring beams are strongly correlated.
    """
    x = np.array([pose.x, pose.y, pose.theta])
    mu = None if prior is None else np.array([prior.x, prior.y, prior.theta])
    info0 = np.zeros((3, 3)) if prior_information is None else prior_information
    inv_var = 1.0 / sensor_sigma**2

    fused = getattr(target, "match_terms", None)

    def evaluate(state: np.ndarray):
        c, s = math.cos(state[2]), math.sin(state[2])
        terms = fused(points, state[0], state[1], c, s, kernel, inv_var) if fused is not None else None
        if terms is not None:  # compiled per-point terms, identical to the NumPy lines below
            r, rk2, jac, jw, wr = terms
        else:
            q = _transform(points, state[0], state[1], state[2])
            r, grad = target.residuals(q)
            rk2 = (r / kernel) ** 2
            px, py = points[:, 0], points[:, 1]
            jac = np.empty((len(points), 3))
            jac[:, :2] = grad
            # d(residual)/d(theta) = grad . dq/dtheta
            jac[:, 2] = grad[:, 0] * (-s * px - c * py) + grad[:, 1] * (c * px - s * py)
            w = inv_var / (1.0 + rk2)
            jw, wr = jac * w[:, None], w * r
        cost = 0.5 * inv_var * kernel**2 * np.log1p(rk2).sum()
        e = None
        if mu is not None:
            e = state - mu
            e[2] = wrap_angle(float(e[2]))
            cost += 0.5 * float(e @ info0 @ e)
        data_h = jw.T @ jac
        g = jac.T @ wr
        h = data_h.copy()
        if e is not None:
            h += info0
            g += info0 @ e
        return cost, h, g, data_h, r

    cost, h, g, data_h, r = evaluate(x)
    damping = 1e-4
    for _ in range(iterations):
        step = np.linalg.solve(h + damping * np.diag(np.diag(h) + 1.0), -g)
        candidate = x + step
        new = evaluate(candidate)
        if new[0] < cost:
            x = candidate
            cost, h, g, data_h, r = new
            damping = max(damping * 0.3, 1e-6)
            if np.abs(step[:2]).max() < 5e-4 and abs(step[2]) < 2e-4:
                break
        else:
            damping *= 10.0
            if damping > 1e3:
                break
    inliers = np.abs(r) < inlier_dist
    return MatchResult(
        pose=Pose2D(float(x[0]), float(x[1]), float(wrap_angle(float(x[2])))),
        score=float(np.exp(-0.5 * (r / 0.1) ** 2).mean()),
        inlier_ratio=float(inliers.mean()),
        information=data_h / 8.0,
    )
