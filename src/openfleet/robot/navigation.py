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

from openfleet.common.geometry import Pose2D, clamp, wrap_angle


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
    # "heading": the straight band ahead. "path": along the commanded arc, then along the path.
    # The path corridor was tried and is not the default: no measurable gain (docs/decisions.md §21).
    corridor: str = "heading"
    near_heading: float = 1.0  # m ahead of the front checked along the commanded arc, then along the path
    max_offset_widening: float = 0.3  # the path corridor widens by the robot's offset from it, up to this


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(clamp(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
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

    def obstacle_ahead(
        self, scan_pts: np.ndarray, v: float, pose: Pose2D | None = None, curvature: float = 0.0
    ) -> float:
        """Distance to the closest obstacle in the corridor the robot is about to drive (robot frame points).

        Without a pose (or a path) the corridor is the straight band ahead along the heading. With
        both, it is the band along the *path* (widened by the robot's lateral offset from it), plus,
        for the first `near_heading` metres, the band the footprint sweeps along the arc it is
        commanded to drive (`curvature`). A robot half-way through a corner points at whatever
        stands beside the lane it is turning onto (the rear of a robot in a station spur, 0.75 m
        off the lane centre). Checked along the heading, that object looked like it was on the
        path: the robot braked mid-corner, and with a person beside it, it could not even turn in
        place to get out of it.
        """
        if len(scan_pts) == 0:
            return math.inf
        hl, hw = self.length / 2, self.width / 2 + 0.2
        direction = 1.0 if v >= 0 else -1.0
        x = scan_pts[:, 0] * direction - hl
        if pose is None or direction < 0 or self.progress_idx >= len(self.path) - 1:
            m = (x > -0.05) & (np.abs(scan_pts[:, 1]) < hw) & (x < self.CORRIDOR_LENGTH)
            return float(x[m].min()) if np.any(m) else math.inf
        return min(self._arc_sweep(scan_pts, hl, hw, curvature), self._path_corridor(scan_pts, pose, hl, hw))

    CORRIDOR_LENGTH = 6.0  # m checked ahead of the front of the robot
    ARC_STEP = 0.05  # m

    def _arc_sweep(self, scan_pts: np.ndarray, hl: float, hw: float, curvature: float) -> float:
        """Arc length after which the footprint (front `hl`, half-width `hw`), driven along the
        commanded arc, first covers a scan point ahead of the front. Up to `near_heading`."""
        near = self.cfg.near_heading
        pts = scan_pts[scan_pts[:, 0] > hl - 0.05]
        pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < math.hypot(hl + near, hw) + near]
        if not len(pts):
            return math.inf
        s = np.arange(0.0, near + 1e-9, self.ARC_STEP)
        th = curvature * s
        if abs(curvature) > 1e-6:
            ox, oy = np.sin(th) / curvature, (1.0 - np.cos(th)) / curvature
        else:
            ox, oy = s, np.zeros_like(s)
        dx = pts[None, :, 0] - ox[:, None]
        dy = pts[None, :, 1] - oy[:, None]
        c, sn = np.cos(th)[:, None], np.sin(th)[:, None]
        xf, yf = dx * c + dy * sn, -dx * sn + dy * c
        hit = (xf < hl) & (xf > -hl) & (np.abs(yf) < hw)  # (steps, points)
        first = np.where(hit.any(axis=1))[0]
        return float(s[first[0]]) if len(first) else math.inf

    def _path_corridor(self, scan_pts: np.ndarray, pose: Pose2D, hl: float, hw: float) -> float:
        """Closest scan point within the band along the remaining path, as distance ahead of the front."""
        p = np.array([pose.x, pose.y])
        a, b = self.path[self.progress_idx], self.path[self.progress_idx + 1]
        ab = b - a
        seg_len = float(np.linalg.norm(ab))
        if seg_len < 1e-6:
            return math.inf
        u = ab / seg_len
        t = float(np.clip(np.dot(p - a, u), 0.0, seg_len))
        offset = float(u[0] * (p - a)[1] - u[1] * (p - a)[0])  # > 0: the robot is left of the path
        verts = [a + u * t, *self.path[self.progress_idx + 1 :]]
        # the body ends half a robot length past the stop node, and needs its margin beyond that
        last = verts[-1] - verts[-2] if len(verts) > 1 else u
        n_last = float(np.linalg.norm(last))
        if n_last > 1e-6:
            verts.append(verts[-1] + last / n_last * (hl + self.cfg.obstacle_margin))
        v = np.asarray(verts, float)
        seg = np.diff(v, axis=0)
        lens = np.linalg.norm(seg, axis=1)
        keep = lens > 1e-6
        v0, seg, lens = v[:-1][keep], seg[keep], lens[keep]
        if not len(lens):
            return math.inf
        cum = np.concatenate([[0.0], np.cumsum(lens)[:-1]])
        world = pose.transform_points(scan_pts)
        d = world[:, None, :] - v0[None, :, :]  # (N, S, 2)
        proj = np.clip((d * seg[None]).sum(-1) / lens[None] ** 2, 0.0, 1.0)
        lat = np.linalg.norm(d - proj[..., None] * seg[None], axis=-1)
        left = (seg[None, :, 0] * d[..., 1] - seg[None, :, 1] * d[..., 0]) > 0
        s = cum[None] + proj * lens[None]
        # widened only on the side the robot is off the path: that is where its body is
        widen = min(abs(offset), self.cfg.max_offset_widening)
        inside = lat < hw + np.where(left == (offset > 0), widen, 0.0)
        s = np.where(inside, s, np.inf).min(axis=1) - hl
        s = s[(s > -0.05) & (s < self.CORRIDOR_LENGTH)]
        return float(s.min()) if len(s) else math.inf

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
                    return 0.0, float(clamp(c.k_rot * err, -0.8, 0.8)), False
            return 0.0, 0.0, True
        if not self.stop_at_end and dist_goal < 0.35:
            return v_now, 0.0, True
        L = c.lookahead_min + c.lookahead_gain * abs(v_now)
        target = self.lookahead_point(p, L) if dist_goal > 0.05 else goal
        dx, dy = target - p
        alpha = wrap_angle(math.atan2(dy, dx) - pose.theta)
        if abs(alpha) > c.rotate_threshold:
            return 0.0, float(clamp(c.k_rot * alpha, -1.0, 1.0)), False
        curvature = 2 * math.sin(alpha) / max(math.hypot(dx, dy), 1e-3)
        v = vmax
        v = min(v, vmax / (1 + 2.0 * abs(curvature)))
        if self.stop_at_end:
            v = min(v, math.sqrt(2 * c.decel * max(rem - c.goal_tolerance * 0.5, 0.0)) + 0.05)
        # obstacle-aware regulation (people, forklifts, other robots...)
        along_path = c.corridor == "path"
        self.obstacle_dist = self.obstacle_ahead(scan_pts, 1.0, pose if along_path else None, curvature)
        if math.isfinite(self.obstacle_dist):
            v = min(v, max(0.0, math.sqrt(2 * c.decel * max(self.obstacle_dist - c.obstacle_margin, 0.0))))
        w = v * curvature
        if v < 0.05 and abs(alpha) > 0.1 and not math.isfinite(self.obstacle_dist):
            w = float(clamp(c.k_rot * alpha, -0.6, 0.6))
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
        return float(clamp(self.cfg.k_rot * err, -0.5, 0.5))

    def _passed(self, p: np.ndarray) -> bool:
        if len(self.path) < 2:
            return True
        a, b = self.path[-2], self.path[-1]
        return float(np.dot(p - b, b - a)) >= 0.0
