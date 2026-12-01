"""Online 2D graph SLAM from a planar lidar and wheel odometry.

Front end: a keyframe every `keyframe_distance` / `keyframe_angle`, matched against
a local submap of the previous keyframes (correlative search, then point-to-line
refinement). Back end: an SE(2) pose graph with scan-matching, odometry and
loop-closure edges. Loop closures are searched among old keyframes close to the
current estimate and accepted only if the match passes several validation checks.
The map is re-rendered from the optimised keyframe poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.robot.slam.grid import LikelihoodField, OccupancyGrid, scan_to_points, voxel_downsample
from openfleet.robot.slam.map_io import GridMap
from openfleet.robot.slam.pose_graph import PoseGraph
from openfleet.robot.slam.scan_matcher import MatchResult, PointTarget, correlative_search, refine


@dataclass
class SlamConfig:
    keyframe_distance: float = 0.4  # m
    keyframe_angle: float = math.radians(15.0)
    max_range: float = 19.5  # sensor reach minus a margin: returns at the limit are biased short
    submap_keyframes: int = 15
    submap_voxel: float = 0.04
    # loop closure
    loop_min_travel: float = 12.0  # m of path between a keyframe and a loop candidate
    loop_radius: float = 3.0  # m search radius around the current estimate ...
    loop_radius_per_m: float = 0.01  # ... growing with the distance travelled in between
    loop_submap_half: int = 6
    loop_every: int = 3  # keyframes between loop searches
    loop_window: float = 1.2  # m
    loop_angular_window: float = math.radians(12.0)
    loop_min_inliers: float = 0.6
    loop_min_score: float = 0.55


@dataclass
class Keyframe:
    t: float
    odom: Pose2D
    angles: np.ndarray
    ranges: np.ndarray
    points: np.ndarray  # valid returns, sensor frame
    travelled: float


class GraphSlam:
    """Feed `add()` with every odometry/scan pair; ask for the map when done."""

    def __init__(self, initial_pose: Pose2D | None = None, config: SlamConfig | None = None) -> None:
        self.config = config or SlamConfig()
        self.initial_pose = initial_pose or Pose2D()
        self.graph = PoseGraph(kernel="cauchy", kernel_scale=2.0)
        self.keyframes: list[Keyframe] = []
        self.loop_closures: list[tuple[int, int]] = []
        self.rejected_loops = 0
        self._log: list[tuple[int, Pose2D]] = []  # per call: (keyframe, pose relative to it)
        self._last_loop_search = 0

    # ------------------------------------------------------------------ input
    def add(self, odom: Pose2D, angles: np.ndarray, ranges: np.ndarray, t: float = 0.0) -> Pose2D:
        """Process one measurement and return the current pose estimate."""
        cfg = self.config
        if not self.keyframes:
            self._new_keyframe(odom, angles, ranges, t, self.initial_pose, 0.0)
            self._log.append((0, Pose2D()))
            return self.initial_pose
        last = self.keyframes[-1]
        delta = odom.relative_to(last.odom)
        moved = math.hypot(delta.x, delta.y)
        if moved >= cfg.keyframe_distance or abs(delta.theta) >= cfg.keyframe_angle:
            self._track(odom, angles, ranges, t, delta)
            delta = Pose2D()
        k = len(self.keyframes) - 1
        self._log.append((k, delta))
        return self.graph.pose(k).compose(delta)

    def _new_keyframe(self, odom, angles, ranges, t, pose: Pose2D, travelled: float) -> int:
        points = scan_to_points(angles, ranges, self.config.max_range)
        self.keyframes.append(Keyframe(t, odom, angles.copy(), ranges.copy(), points, travelled))
        return self.graph.add_node(pose)

    def _world_points(self, indices: range | list[int]) -> np.ndarray:
        pts = [self.graph.pose(k).transform_points(self.keyframes[k].points) for k in indices]
        return voxel_downsample(np.vstack(pts), self.config.submap_voxel)

    # ------------------------------------------------------------------ front end
    def _track(self, odom, angles, ranges, t, delta: Pose2D) -> None:
        prev = len(self.keyframes) - 1
        prev_pose = self.graph.pose(prev)
        guess = prev_pose.compose(delta)
        dist = math.hypot(delta.x, delta.y)
        sigma_xy = 0.01 + 0.02 * dist
        sigma_th = math.radians(0.3) + 0.02 * abs(delta.theta) + 0.003 * dist
        odom_info = np.diag([1 / sigma_xy**2, 1 / sigma_xy**2, 1 / sigma_th**2])
        points = scan_to_points(angles, ranges, self.config.max_range)

        match: MatchResult | None = None
        submap = self._world_points(range(max(0, prev - self.config.submap_keyframes + 1), prev + 1))
        if len(points) > 30 and len(submap) > 50:
            field = LikelihoodField.from_points(submap, 0.05, margin=1.0)
            coarse, _ = correlative_search(
                field,
                points,
                guess,
                linear_window=0.2,
                angular_window=math.radians(4.0),
                angular_step=math.radians(1.0),
                sigma=0.08,
                prior_weight=0.2,
            )
            candidate = refine(
                PointTarget(submap),
                points,
                coarse,
                prior=guess,
                prior_information=odom_info * 0.2,
                kernel=0.06,
            )
            err = candidate.pose.relative_to(guess)
            if candidate.inlier_ratio > 0.3 and math.hypot(err.x, err.y) < 0.3 and abs(err.theta) < 0.1:
                match = candidate

        pose = guess if match is None else match.pose
        travelled = self.keyframes[-1].travelled + dist
        new = self._new_keyframe(odom, angles, ranges, t, pose, travelled)
        self.graph.add_edge(prev, new, delta, odom_info)
        if match is not None:
            self.graph.add_edge(
                prev, new, match.pose.relative_to(prev_pose), self._edge_information(match, prev_pose)
            )
        if new - self._last_loop_search >= self.config.loop_every:
            self._last_loop_search = new
            if self._search_loops(new):
                self.graph.optimize()

    @staticmethod
    def _edge_information(match: MatchResult, ref: Pose2D) -> np.ndarray:
        """Express the matcher's world-frame information in the reference frame, bounded."""
        c, s = math.cos(ref.theta), math.sin(ref.theta)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        info = rot.T @ match.information @ rot
        info = 0.5 * (info + info.T)
        # No single match is trusted beyond about 5 mm / 0.1 deg.
        scale = np.array([0.005, 0.005, math.radians(0.1)])
        evals, evecs = np.linalg.eigh(info * np.outer(scale, scale))
        evals = np.clip(evals, 1e-4, 1.0)
        return (evecs * evals) @ evecs.T / np.outer(scale, scale)

    # ------------------------------------------------------------------ loop closure
    def _match_against(
        self, indices: range, new: int, window: float, angular_window: float
    ) -> MatchResult | None:
        points = self.keyframes[new].points
        submap = self._world_points(indices)
        if len(points) < 60 or len(submap) < 100:
            return None
        field = LikelihoodField.from_points(submap, 0.05, margin=window + 0.5)
        coarse, _ = correlative_search(
            field,
            points,
            self.graph.pose(new),
            linear_window=window,
            angular_window=angular_window,
            angular_step=math.radians(1.5),
            coarse_cells=4,
            sigma=0.1,
        )
        return refine(PointTarget(submap), points, coarse, iterations=15)

    def _accept(self, match: MatchResult | None) -> bool:
        if match is None:
            return False
        if match.inlier_ratio < self.config.loop_min_inliers or match.score < self.config.loop_min_score:
            return False
        # Reject geometrically degenerate matches (only parallel walls in view).
        return float(np.linalg.eigvalsh(match.information[:2, :2])[0]) > 200.0

    def _add_loop(self, centre: int, new: int, match: MatchResult) -> None:
        ref = self.graph.pose(centre)
        info = self._edge_information(match, ref)
        self.graph.add_edge(centre, new, match.pose.relative_to(ref), info, robust=True)
        self.loop_closures.append((centre, new))

    def _search_loops(self, new: int) -> bool:
        cfg = self.config
        poses = np.array(self.graph.poses)
        travelled = np.array([k.travelled for k in self.keyframes])
        gap = travelled[new] - travelled
        dist = np.hypot(*(poses[:, :2] - poses[new, :2]).T)
        cand = np.flatnonzero(
            (gap > cfg.loop_min_travel) & (dist < cfg.loop_radius + cfg.loop_radius_per_m * gap)
        )
        if len(cand) == 0:
            return False
        centre = int(cand[np.argmin(dist[cand])])
        indices = range(
            max(0, centre - cfg.loop_submap_half), min(new - 1, centre + cfg.loop_submap_half + 1)
        )
        match = self._match_against(indices, new, cfg.loop_window, cfg.loop_angular_window)
        if not self._accept(match):
            self.rejected_loops += 1
            return False
        self._add_loop(centre, new, match)
        return True

    # ------------------------------------------------------------------ output
    def trajectory(self) -> np.ndarray:
        """(N, 3) optimised pose at every `add()` call."""
        return np.array([self.graph.pose(k).compose(rel).as_array() for k, rel in self._log])

    def keyframe_poses(self) -> np.ndarray:
        return np.array(self.graph.poses)

    def render_map(self, resolution: float = 0.05) -> GridMap:
        poses = [self.graph.pose(k) for k in range(len(self.keyframes))]
        return render_scans(
            poses,
            [(k.angles, k.ranges) for k in self.keyframes],
            resolution,
            self.config.max_range,
        )


def render_scans(
    poses: list[Pose2D],
    scans: list[tuple[np.ndarray, np.ndarray]],
    resolution: float = 0.05,
    max_range: float = 20.0,
) -> GridMap:
    """Occupancy map from scans taken at known poses; the extent follows the data."""
    pts = [
        p.transform_points(scan_to_points(a, r, max_range)) for p, (a, r) in zip(poses, scans, strict=True)
    ]
    cloud = np.vstack([*pts, np.array([[p.x, p.y] for p in poses])])
    lo, hi = cloud.min(0) - 0.5, cloud.max(0) + 0.5
    grid = OccupancyGrid(resolution, lo[0], lo[1], hi[0], hi[1])
    for pose, (angles, ranges) in zip(poses, scans, strict=True):
        grid.integrate(pose, angles, ranges, max_range)
    return grid.to_grid_map()
