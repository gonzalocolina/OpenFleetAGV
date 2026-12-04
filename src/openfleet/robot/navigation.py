"""Local navigation: regulated pure pursuit along the released VDA 5050 path,
with obstacle-aware speed regulation and in-place rotations (differential drive).

The geometric path is the polyline through the order's node positions; the
fleet manager decides the route (traffic control), the robot decides *how* to
drive it within its corridor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openfleet.common.geometry import Pose2D, wrap_angle


@dataclass
class NavConfig:
    lookahead_min: float = 0.6
    lookahead_gain: float = 0.8  # s
    rotate_threshold: float = 0.7  # rad: rotate in place above this heading error
    k_rot: float = 1.8
    goal_tolerance: float = 0.08
    yaw_tolerance: float = 0.04
    decel: float = 0.45  # comfortable deceleration for planned stops (m/s^2)
    curvature_slowdown: float = 0.9  # speed reduced at curvature 1/r > this...
    obstacle_margin: float = 0.45  # stop this far before obstacles detected ahead
    rotation_clearance: float = 0.15  # free margin around the swept circle to turn in place when blocked


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


class PathFollower:
    def __init__(self, length: float, width: float, cfg: NavConfig | None = None) -> None:
        self.length, self.width = length, width
        self.cfg = cfg or NavConfig()
        self.path = np.zeros((0, 2))
        self.final_theta: float | None = None
        self.stop_at_end = True
        self.progress_idx = 0
        self.obstacle_dist = math.inf

    def set_path(
        self, pts: list[tuple[float, float]], final_theta: float | None, stop_at_end: bool = True
    ) -> None:
        self.path = np.asarray(pts, dtype=float).reshape(-1, 2)
        self.final_theta = final_theta
        self.stop_at_end = stop_at_end
        self.progress_idx = 0

    def remaining_length(self, pose: Pose2D) -> float:
        if len(self.path) == 0:
            return 0.0
        p = np.array([pose.x, pose.y])
        seg = self.path[self.progress_idx + 1 :] if self.progress_idx + 1 < len(self.path) else self.path[-1:]
        # from the robot to the next vertex, then along the path (not back to the segment start)
        d = float(np.linalg.norm(seg[0] - p))
        return d + float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else d

    def _closest_progress(self, p: np.ndarray) -> None:
        # advance progress index while the robot is past the next vertex
        while self.progress_idx < len(self.path) - 1:
            a, b = self.path[self.progress_idx], self.path[self.progress_idx + 1]
            ab = b - a
            if np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9) >= 1.0 or np.linalg.norm(p - b) < 0.35:
                self.progress_idx += 1
            elif (
                self.progress_idx + 2 < len(self.path)
                and np.linalg.norm(p - b) < 1.0
                and _seg_dist(p, b, self.path[self.progress_idx + 2]) < _seg_dist(p, a, b)
            ):
                # the corner was cut: the robot is already on the next segment, short of the vertex.
                # Staying on this one would put the lookahead point a few cm away and the robot would
                # turn round it for ever.
                self.progress_idx += 1
            else:
                break

    def lookahead_point(self, p: np.ndarray, L: float) -> np.ndarray:
        pts = [p, *self.path[self.progress_idx + 1 :]] if self.progress_idx + 1 < len(self.path) else [p]
        # project onto current segment first
        if self.progress_idx < len(self.path) - 1:
            a, b = self.path[self.progress_idx], self.path[self.progress_idx + 1]
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            pts = [a + t * ab, *self.path[self.progress_idx + 1 :]]
        else:
            pts = [self.path[-1]]
        remaining = L
        for a, b in zip(pts, pts[1:], strict=False):
            seg = float(np.linalg.norm(b - a))
            if seg >= remaining:
                return a + (b - a) * (remaining / max(seg, 1e-9))
            remaining -= seg
        return pts[-1]

    def obstacle_ahead(self, scan_pts: np.ndarray, v: float) -> float:
        """Distance to the closest obstacle in the swept corridor ahead (robot frame points)."""
        if len(scan_pts) == 0:
            return math.inf
        hl, hw = self.length / 2, self.width / 2 + 0.2
        direction = 1.0 if v >= 0 else -1.0
        x = scan_pts[:, 0] * direction - hl
        m = (x > -0.05) & (x < 6.0) & (np.abs(scan_pts[:, 1]) < hw)
        return float(x[m].min()) if np.any(m) else math.inf

    def compute(
        self, pose: Pose2D, v_now: float, vmax: float, scan_pts: np.ndarray
    ) -> tuple[float, float, bool]:
        """Return (v, w, done)."""
        c = self.cfg
        if len(self.path) == 0:
            return 0.0, 0.0, True
        p = np.array([pose.x, pose.y])
        self._closest_progress(p)
        goal = self.path[-1]
        dist_goal = float(np.linalg.norm(goal - p))
        rem = self.remaining_length(pose)
        if self.stop_at_end and (
            dist_goal < c.goal_tolerance
            or (self.progress_idx >= len(self.path) - 1 and dist_goal < 0.25 and self._passed(p))
        ):
            if self.final_theta is not None:
                err = wrap_angle(self.final_theta - pose.theta)
                if abs(err) > c.yaw_tolerance:
                    return 0.0, float(np.clip(c.k_rot * err, -0.8, 0.8)), False
            return 0.0, 0.0, True
        if not self.stop_at_end and dist_goal < 0.35:
            return v_now, 0.0, True
        L = c.lookahead_min + c.lookahead_gain * abs(v_now)
        target = self.lookahead_point(p, L) if dist_goal > 0.05 else goal
        dx, dy = target - p
        alpha = wrap_angle(math.atan2(dy, dx) - pose.theta)
        if abs(alpha) > c.rotate_threshold:
            return 0.0, float(np.clip(c.k_rot * alpha, -1.0, 1.0)), False
        curvature = 2 * math.sin(alpha) / max(math.hypot(dx, dy), 1e-3)
        v = vmax
        v = min(v, vmax / (1 + 2.0 * abs(curvature)))
        if self.stop_at_end:
            v = min(v, math.sqrt(2 * c.decel * max(rem - c.goal_tolerance * 0.5, 0.0)) + 0.05)
        # obstacle-aware regulation (people, forklifts, other robots...)
        self.obstacle_dist = self.obstacle_ahead(scan_pts, 1.0)
        if math.isfinite(self.obstacle_dist):
            v = min(v, max(0.0, math.sqrt(2 * c.decel * max(self.obstacle_dist - c.obstacle_margin, 0.0))))
        w = v * curvature
        if v < 0.05 and abs(alpha) > 0.1 and not math.isfinite(self.obstacle_dist):
            w = float(np.clip(c.k_rot * alpha, -0.6, 0.6))
        elif v < 0.05 and math.isfinite(self.obstacle_dist):
            w = self._straighten(pose, scan_pts)
        return float(v), float(w), False

    def _straighten(self, pose: Pose2D, scan_pts: np.ndarray) -> float:
        """Stopped by an obstacle while not aligned with the lane: turn in place towards it.

        A robot that brakes for an obstacle half-way through a corner stops at whatever heading
        it had, and the corridor it checks points along that heading. An object *beside* the
        lane (the rear of a robot standing in a station spur) can then sit in the corridor only
        because the turn is unfinished, and the robot would wait for it forever. Turning to the
        direction of the current path segment is safe when nothing is within the circle the
        footprint sweeps while rotating; if the obstacle really is on the path, the corridor
        still sees it once the robot is aligned, and it waits as before.
        """
        if self.progress_idx >= len(self.path) - 1:
            return 0.0
        a, b = self.path[self.progress_idx], self.path[self.progress_idx + 1]
        if float(np.linalg.norm(b - a)) < 1e-6:
            return 0.0
        err = wrap_angle(math.atan2(b[1] - a[1], b[0] - a[0]) - pose.theta)
        if abs(err) < 0.05:
            return 0.0
        sweep = math.hypot(self.length / 2, self.width / 2) + self.cfg.rotation_clearance
        if len(scan_pts) and float(np.min(np.hypot(scan_pts[:, 0], scan_pts[:, 1]))) < sweep:
            return 0.0
        return float(np.clip(self.cfg.k_rot * err, -0.5, 0.5))

    def _passed(self, p: np.ndarray) -> bool:
        if len(self.path) < 2:
            return True
        a, b = self.path[-2], self.path[-1]
        return float(np.dot(p - b, b - a)) >= 0.0
